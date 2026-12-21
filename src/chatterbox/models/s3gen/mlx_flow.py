"""MLX flow matching for unpadded, single-resolution Chatterbox S3Gen."""

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import torch


def _array(x):
    return mx.array(x.detach().float().cpu().numpy())


def _linear(module):
    weight = _array(module.weight)
    if weight.ndim == 3:  # Pointwise Conv1d in the residual and output projections.
        weight = weight.squeeze(-1)
    bias = _array(module.bias)
    return lambda x: mx.addmm(bias, x, weight.T)


def _conv(module):
    weight = _array(module.weight).transpose(0, 2, 1)
    bias = _array(module.bias)
    mx.eval(weight)
    padding = [(0, 0), (weight.shape[1] - 1, 0), (0, 0)]
    return lambda x: mx.conv1d(mx.pad(x, padding), weight) + bias


def _norm(module):
    weight, bias, eps = _array(module.weight), _array(module.bias), module.eps
    return lambda x: mx.fast.layer_norm(x, weight, bias, eps)


def _block(module):
    conv = _conv(module.block[0])
    norm = _norm(module.block[2])
    return lambda x: nn.mish(norm(conv(x)))


class _Transformer:
    def __init__(self, block):
        attn = block.attn1
        self.heads = attn.heads
        self.scale = attn.scale
        self.norm1 = _norm(block.norm1)
        self.qkv = mx.concatenate([_array(p.weight) for p in (attn.to_q, attn.to_k, attn.to_v)])
        mx.eval(self.qkv)
        self.out = _linear(attn.to_out[0])
        self.norm3 = _norm(block.norm3)
        self.up = _linear(block.ff.net[0].proj)
        self.down = _linear(block.ff.net[2])

    def __call__(self, x):
        b, length, _ = x.shape
        qkv = self.norm1(x) @ self.qkv.T
        qkv = qkv.reshape(b, length, 3 * self.heads, -1).transpose(0, 2, 1, 3)
        q, k, v = mx.split(qkv, 3, axis=1)
        h = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale)
        x = x + self.out(h.transpose(0, 2, 1, 3).reshape(b, length, -1))
        return x + self.down(nn.gelu(self.up(self.norm3(x))))


class _Stage:
    def __init__(self, stage):
        resnet, blocks, *conv = stage
        self.first = _block(resnet.block1)
        self.second = _block(resnet.block2)
        self.residual = _linear(resnet.res_conv)
        self.time = _linear(resnet.mlp[1])
        self.blocks = [_Transformer(block) for block in blocks]
        self.conv = _conv(conv[0]) if conv else None

    def __call__(self, x, t):
        x = self.second(self.first(x) + self.time(t)) + self.residual(x)
        for block in self.blocks:
            x = block(x)
        return x


class MLXFlow:
    def __init__(self, estimator):
        if (estimator.meanflow or not estimator.causal or estimator.static_chunk_size
                or len(estimator.down_blocks) != 1 or len(estimator.up_blocks) != 1):
            raise ValueError("MLX flow requires the standard single-resolution S3Gen decoder")
        self.down = _Stage(estimator.down_blocks[0])
        self.mid = [_Stage(stage) for stage in estimator.mid_blocks]
        self.up = _Stage(estimator.up_blocks[0])
        self.final = _block(estimator.final_block)
        self.proj = _linear(estimator.final_proj)

    def _velocity(self, x, conditioning, t):
        # Both CFG branches share the same evolving noise and time embedding.
        h = mx.concatenate([mx.broadcast_to(x, (2, *x.shape[1:])), conditioning], axis=-1)
        skip = self.down(h, t)
        h = self.down.conv(skip)
        for stage in self.mid:
            h = stage(h, t)
        h = self.up(mx.concatenate([h, skip], axis=-1), t)
        return self.proj(self.final(self.up.conv(h)))

    def solve(self, estimator, z, t_span, mu, spks, cond, guidance):
        # Preserve the original noise, schedule and time embeddings. Keep the
        # full solve on Metal with channels last, including the reference frames.
        times = estimator.time_mlp(estimator.time_embeddings(t_span[:-1]))
        times = _array(torch.nn.functional.mish(times))
        dt = _array(t_span.diff())
        x = _array(z.transpose(1, 2))
        speaker = spks.unsqueeze(-1).expand_as(mu)
        conditioning = _array(torch.cat((mu, speaker, cond), dim=1).transpose(1, 2))
        conditioning = mx.concatenate([conditioning, mx.zeros_like(conditioning)])
        for i in range(len(dt)):
            v = self._velocity(x, conditioning, times[i:i + 1])
            x = x + dt[i] * ((1 + guidance) * v[:1] - guidance * v[1:])
            mx.async_eval(x)
        return torch.from_numpy(np.array(x)).transpose(1, 2).to(z)
