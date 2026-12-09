"""Pawn model entrypoint: uses MLX on Apple Silicon and PyTorch on Windows/Linux."""

import sys

if sys.platform == "darwin":
    import json
    from dataclasses import asdict, dataclass

    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_flatten

    from pawn.board import N_CASTLE, N_EP, N_PIECE

    @dataclass
    class Config:
        dim: int = 96
        layers: int = 8
        heads: int = 4
        mlp_mult: float = 2.0
        gab: bool = True
        gab_pool: int = 4
        gab_hidden: int = 32
        gab_templates: int = 16
        policy_dim: int = 32
        value_dim: int = 8

    class GAB(nn.Module):
        def __init__(self, cfg: Config):
            super().__init__()
            self.cfg = cfg
            self.compress = nn.Linear(64 * cfg.gab_pool, cfg.gab_hidden)
            self.norm1 = nn.LayerNorm(cfg.gab_hidden)
            self.mix = nn.Linear(cfg.gab_hidden, cfg.heads * cfg.gab_templates)
            self.norm2 = nn.LayerNorm(cfg.gab_templates)

        def __call__(self, x, templates):
            B = x.shape[0]
            c = self.cfg
            z = x.reshape(B, 64, c.gab_pool, -1).mean(-1).reshape(B, -1)
            z = self.norm1(nn.gelu(self.compress(z)))
            z = self.norm2(nn.gelu(self.mix(z)).reshape(B, c.heads, c.gab_templates))
            return templates(z).reshape(B, c.heads, 64, 64).astype(x.dtype)

    class Block(nn.Module):
        def __init__(self, cfg: Config):
            super().__init__()
            d, h = cfg.dim, cfg.heads
            self.h = h
            self.n1 = nn.RMSNorm(d)
            self.qkv = nn.Linear(d, 3 * d, bias=False)
            self.qn = nn.RMSNorm(d // h)
            self.kn = nn.RMSNorm(d // h)
            self.proj = nn.Linear(d, d, bias=False)
            self.gab = GAB(cfg) if cfg.gab else None
            self.n2 = nn.RMSNorm(d)
            hid = int(cfg.mlp_mult * d)
            self.up = nn.Linear(d, 2 * hid, bias=False)
            self.down = nn.Linear(hid, d, bias=False)
            self.proj.weight = mx.zeros_like(self.proj.weight)
            self.down.weight = mx.zeros_like(self.down.weight)

        def __call__(self, x, templates):
            B, T, D = x.shape
            y = self.n1(x)
            qkv = self.qkv(y).reshape(B, T, 3, self.h, D // self.h).transpose(2, 0, 3, 1, 4)
            q, k, v = self.qn(qkv[0]), self.kn(qkv[1]), qkv[2]
            bias = self.gab(y, templates) if self.gab is not None else None
            a = mx.fast.scaled_dot_product_attention(q, k, v, scale=(D // self.h) ** -0.5, mask=bias)
            x = x + self.proj(a.transpose(0, 2, 1, 3).reshape(B, T, D))
            g, u = mx.split(self.up(self.n2(x)), 2, axis=-1)
            return x + self.down(nn.silu(g) * u)

    class Pawn(nn.Module):
        def __init__(self, cfg: Config):
            super().__init__()
            self.cfg = cfg
            d = cfg.dim
            self.piece = nn.Embedding(N_PIECE, d)
            self.square = mx.random.normal((64, d)) * 0.02
            self.castle = nn.Embedding(N_CASTLE, d)
            self.ep = nn.Embedding(N_EP, d)
            if cfg.gab:
                self.templates = nn.Linear(cfg.gab_templates, 64 * 64)
                self.templates.weight = mx.random.normal(self.templates.weight.shape) * 0.02
                self.templates.bias = mx.zeros_like(self.templates.bias)
            else:
                self.templates = None
            self.blocks = [Block(cfg) for _ in range(cfg.layers)]
            self.norm = nn.RMSNorm(d)
            self.pq = nn.Linear(d, cfg.policy_dim)
            self.pk = nn.Linear(d, cfg.policy_dim)
            self.v1 = nn.Linear(d, cfg.value_dim)
            self.v2 = nn.Linear(64 * cfg.value_dim, 64)
            self.v3 = nn.Linear(64, 1)

        def __call__(self, boards, aux):
            x = self.piece(boards) + self.square
            x = x + (self.castle(aux[:, 0]) + self.ep(aux[:, 1]))[:, None]
            x = x.astype(self.blocks[0].qkv.weight.dtype)
            for b in self.blocks:
                x = b(x, self.templates)
            x = self.norm(x.astype(self.pq.weight.dtype))
            pol = self.pq(x) @ self.pk(x).transpose(0, 2, 1) * self.cfg.policy_dim**-0.5
            B = x.shape[0]
            v = nn.gelu(self.v2(nn.gelu(self.v1(x)).reshape(B, -1)))
            return pol.reshape(B, -1), self.v3(v).squeeze(-1)

    def count_params(m: nn.Module) -> int:
        return sum(v.size for _, v in tree_flatten(m.parameters()))

    def save(m: Pawn, path: str):
        m.save_weights(path + ".safetensors")
        with open(path + ".json", "w") as f:
            json.dump(asdict(m.cfg), f)

    def load(path: str) -> Pawn:
        with open(path + ".json") as f:
            m = Pawn(Config(**json.load(f)))
        m.load_weights(path + ".safetensors")
        m.eval()
        return m
else:
    from pawn.model_torch import (  # noqa: F401
        GAB,
        Block,
        Config,
        Pawn,
        count_params,
        load,
        save,
    )
