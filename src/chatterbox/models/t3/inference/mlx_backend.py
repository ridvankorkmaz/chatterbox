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
        # Build variable-length prompts on CPU so MPS does not retain a
        # separate embedding graph for every text length in an audiobook.
        self.text = t3.text_emb.weight.detach().cpu()
        self.text_pos = t3.text_pos_emb.emb.weight.detach().cpu()
        self.bos = (t3.speech_emb.weight[t3.hp.start_speech_token].detach().cpu()
                    + t3.speech_pos_emb.emb.weight[0].detach().cpu())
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

    def prompt(self, conditioning, texts, cfg_weight):
        """Left-pad complete prompts so the last position always predicts speech."""
        conditioning = conditioning.cpu()[0]
        width = max(t.numel() for t in texts)
        prompts, padding = [], []
        for tokens in texts:
            ids = tokens.cpu().flatten().long()
            positions = self.text_pos[:len(ids)]
            branches = [self.text[ids] + positions]
            if cfg_weight > 0:
                branches.append(positions)
            for branch in branches:
                # Same initial speech token and extra BOS as T3.inference.
                row = torch.cat((conditioning, branch, self.bos.expand(2, -1)))
                pad = width - len(ids)
                prompts.append(torch.nn.functional.pad(row, (0, 0, pad, 0)))
                padding.append(pad)
        return MLXSession(self, torch.stack(prompts), padding if any(padding) else None)

    def start(self, embeds):
        return MLXSession(self, embeds)


class MLXSession:
    """Request-local autoregressive state, including both guidance branches."""

    def __init__(self, decoder, embeds, padding=None):
        self.padding = mx.array(padding) if padding is not None else None
        self.decoder = decoder
        self.batch = embeds.size(0)
        self.offset = 0
        self.cache = [None] * len(decoder.layers)
        self.scores = self._forward(_array(embeds))

    @property
    def logits(self):
        return torch.from_numpy(np.array(self.scores))

    def _append_kv(self, layer, keys, values):
        # Reserve blocks so that each step writes only its new keys and values.
        batch, heads, length, dim = keys.shape
        end = self.offset + length
        cache = self.cache[layer]
        if cache is None or end > cache[0].shape[2]:
            capacity = ((length + 255) // 256) * 256
            shape = (batch, heads, capacity, dim)
            extra = [mx.zeros(shape, dtype=keys.dtype) for _ in range(2)]
            if cache is not None:
                extra = [mx.concatenate([a, b], axis=2) for a, b in zip(cache, extra)]
            self.cache[layer] = cache = extra
        cache[0][:, :, self.offset:end, :] = keys
        cache[1][:, :, self.offset:end, :] = values
        return cache[0][:, :, :end, :], cache[1][:, :, :end, :]

    def step(self, token, position):
        d = self.decoder
        if torch.is_tensor(token):
            token = token.item()
        x = d.tokens[token] + d.positions[position]
        x = x.reshape(-1, 1, d.tokens.shape[1])
        self.scores = self._forward(mx.broadcast_to(x, (self.batch, 1, x.shape[-1])))

    def _forward(self, x):
        d = self.decoder
        batch, length, width = x.shape
        offset = self.offset
        mask = "causal" if length > 1 else None
        if self.padding is not None:
            offset = self.offset - self.padding
            keys = mx.arange(self.offset + length)
            mask = keys[None, None, None, :] >= self.padding[:, None, None, None]
            if length > 1:
                # Prefill. Keep the diagonal even for discarded padding queries
                # so softmax always has at least one finite input.
                queries = keys[:, None]
                mask = (mask & (keys <= queries)) | (keys == queries)
        for i, (norm, qkv, out, post_norm, gate_up, down) in enumerate(d.layers):
            h = mx.fast.rms_norm(x, norm, d.eps) @ qkv.T
            h = h.reshape(batch, length, -1, d.head_dim).transpose(0, 2, 1, 3)
            qk, v = mx.split(h, [h.shape[1] * 2 // 3], axis=1)
            qk = mx.fast.rope(qk, d.head_dim, traditional=False, base=None,
                              scale=1.0, offset=offset, freqs=d.freqs)
            q, k = mx.split(qk, 2, axis=1)
            k, v = self._append_kv(i, k, v)
            h = mx.fast.scaled_dot_product_attention(
                q, k, v, scale=d.head_dim ** -0.5, mask=mask,
            )
            x = x + h.transpose(0, 2, 1, 3).reshape(batch, length, width) @ out.T
            h = mx.fast.rms_norm(x, post_norm, d.eps) @ gate_up.T
            gate, up = mx.split(h, 2, axis=-1)
            x = x + ((gate * mx.sigmoid(gate)) * up) @ down.T

        self.offset += length
        logits = mx.fast.rms_norm(x[:, -1, :], d.norm, d.eps) @ d.head.T
        return logits.astype(mx.float32)

    def generate(self, hp, limit, cfg_weight, penalty, temperature, min_p):
        rows = self.generate_many(hp, limit, cfg_weight, penalty, temperature, min_p)
        return rows[0].unsqueeze(0)

    def generate_many(self, hp, limit, cfg_weight, penalty, temperature, min_p):
        """Overlap next-step execution with independent CPU end-of-speech checks."""
        ids = mx.arange(self.scores.shape[-1])
        seen = mx.zeros_like(ids, dtype=mx.bool_)
        branches = 2 if cfg_weight > 0 else 1
        predicted = [[] for _ in range(self.scores.shape[0] // branches)]
        for i in range(limit):
            logits = self.scores[::branches]
            if cfg_weight > 0:
                logits = logits + cfg_weight * (logits - self.scores[1::2])
            legal = ids < hp.start_speech_token
            if i:
                legal = legal | (ids == hp.stop_speech_token)
            logits = mx.where(legal, logits, -mx.inf)
            adjusted = mx.where(logits < 0, logits * penalty, logits / penalty)
            logits = mx.where(seen, adjusted, logits)
            if temperature:
                probs = mx.softmax(logits / temperature)
                probs = mx.where(probs < min_p * mx.max(probs, axis=-1, keepdims=True), 0, probs)
                # Exponential race, like torch.multinomial with one sample.
                # Draw once per step from the same seeded CPU RNG as before.
                noise = torch.empty(logits.shape, dtype=torch.float32, device="cpu").exponential_()
                token = mx.argmax(probs / mx.array(noise.numpy()), axis=-1)
            else:
                token = mx.argmax(logits, axis=-1)
            seen = seen | (ids == token[:, None])
            mx.async_eval(token, seen)
            if i + 1 < limit:
                step_tokens = mx.repeat(token, branches) if branches > 1 and len(predicted) > 1 else token
                self.step(step_tokens, i + 1)
                mx.async_eval(self.scores)
            for row, value in zip(predicted, token.tolist()):
                if not row or row[-1] != hp.stop_speech_token:
                    row.append(value)
            if all(row[-1] == hp.stop_speech_token for row in predicted):
                break
        return [torch.tensor(row, dtype=torch.long) for row in predicted]
