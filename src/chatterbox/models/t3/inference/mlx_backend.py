"""Optional Metal decoder for the Llama-based T3 models on Apple silicon."""

import mlx.core as mx
import numpy as np
import torch


def _array(tensor):
    return mx.array(tensor.detach().cpu().float().numpy()).astype(mx.float16)


def _weights(*modules):
    return mx.concatenate([_array(module.weight) for module in modules], axis=0)


class MLXDecoder:
    """FP16 snapshot of a loaded T3. Only the weights are shared between calls."""

    def __init__(self, t3):
        cfg = t3.cfg
        self.head_dim = cfg.head_dim
        self.eps = cfg.rms_norm_eps
        # Reuse Transformers' scaled frequencies, including the Llama 3 adjustment.
        self.freqs = mx.array(t3.tfmr.rotary_emb.inv_freq.detach().cpu().float().numpy()) ** -1
        self.norm = _array(t3.tfmr.norm.weight)
        self.head = _array(t3.speech_head.weight)
        self.tokens = _array(t3.speech_emb.weight)
        self.positions = _array(t3.speech_pos_emb.emb.weight)
        mx.eval(self.freqs, self.norm, self.head, self.tokens, self.positions)
        self.layers = []
        for layer in t3.tfmr.layers:
            attn, mlp = layer.self_attn, layer.mlp
            # Fuse projections with a common input to reduce Metal dispatches.
            weights = (
                _array(layer.input_layernorm.weight),
                _weights(attn.q_proj, attn.k_proj, attn.v_proj),
                _array(attn.o_proj.weight),
                _array(layer.post_attention_layernorm.weight),
                _weights(mlp.gate_proj, mlp.up_proj),
                _array(mlp.down_proj.weight),
            )
            mx.eval(*weights)
            self.layers.append(weights)

    def start(self, embeds):
        return MLXSession(self, embeds)


class MLXSession:
    """One utterance's autoregressive state, including both guidance branches."""

    def __init__(self, decoder, embeds):
        self.decoder = decoder
        self.batch = embeds.size(0)
        self.offset = 0
        self.cache = [None] * len(decoder.layers)
        self.logits = self._forward(_array(embeds))

    def step(self, token, position):
        d = self.decoder
        x = d.tokens[token.item()] + d.positions[position]
        self.logits = self._forward(mx.broadcast_to(x, (self.batch, 1, x.size)))

    def _forward(self, x):
        d = self.decoder
        batch, length, width = x.shape
        for i, (norm, qkv, out, post_norm, gate_up, down) in enumerate(d.layers):
            h = mx.fast.rms_norm(x, norm, d.eps) @ qkv.T
            h = h.reshape(batch, length, -1, d.head_dim).transpose(0, 2, 1, 3)
            q, k, v = mx.split(h, 3, axis=1)
            q = mx.fast.rope(q, d.head_dim, traditional=False, base=None,
                             scale=1.0, offset=self.offset, freqs=d.freqs)
            k = mx.fast.rope(k, d.head_dim, traditional=False, base=None,
                             scale=1.0, offset=self.offset, freqs=d.freqs)
            if self.offset:
                prev_k, prev_v = self.cache[i]
                k = mx.concatenate([prev_k, k], axis=2)
                v = mx.concatenate([prev_v, v], axis=2)
            self.cache[i] = (k, v)
            h = mx.fast.scaled_dot_product_attention(
                q, k, v, scale=d.head_dim ** -0.5, mask="causal" if length > 1 else None,
            )
            x = x + h.transpose(0, 2, 1, 3).reshape(batch, length, width) @ out.T
            h = mx.fast.rms_norm(x, post_norm, d.eps) @ gate_up.T
            gate, up = mx.split(h, 2, axis=-1)
            x = x + ((gate * mx.sigmoid(gate)) * up) @ down.T

        self.offset += length
        logits = mx.fast.rms_norm(x[:, -1, :], d.norm, d.eps) @ d.head.T
        # Sync once for the shared PyTorch sampler and EOS decision.
        return torch.from_numpy(np.array(logits.astype(mx.float32)))
