"""Pawn: PyTorch implementation supporting both 0.94M baseline weights and Pawn-5M (<=5M params)."""

import json
import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from pawn.board import N_CASTLE, N_EP, N_HALFMOVE, N_PIECE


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
    # Pawn-5M upgrades (all False by default for 100% parity with weights/pawn-1m)
    gab_learned_proj: bool = False
    rel_pos_2d: bool = False
    promo_head: bool = False
    halfmove: bool = False
    wdl: bool = False

    @classmethod
    def pawn_5m(cls) -> "Config":
        return cls(
            dim=192,
            layers=12,
            heads=6,
            mlp_mult=2.0,
            gab=True,
            gab_pool=6,
            gab_hidden=48,
            gab_templates=24,
            policy_dim=48,
            value_dim=12,
            gab_learned_proj=True,
            rel_pos_2d=True,
            promo_head=True,
            halfmove=True,
            wdl=True,
        )


def _rel_pos_2d_index() -> torch.Tensor:
    """Precompute (64, 64) index into a 15x15 (delta_rank + 7, delta_file + 7) table."""
    sq = torch.arange(64)
    r = sq // 8
    f = sq % 8
    dr = (r[:, None] - r[None, :]) + 7  # 0..14
    df = (f[:, None] - f[None, :]) + 7  # 0..14
    return dr * 15 + df


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        norm = x_f * torch.rsqrt(x_f.pow(2).mean(-1, keepdim=True) + self.eps)
        return (norm * self.weight.float()).to(x.dtype)


class GAB(nn.Module):
    """Board-conditioned attention bias: per-layer mixing weights over a shared template bank."""

    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.sq_proj = nn.Linear(cfg.dim, cfg.gab_pool, bias=False) if cfg.gab_learned_proj else None
        self.compress = nn.Linear(64 * cfg.gab_pool, cfg.gab_hidden)
        self.norm1 = nn.LayerNorm(cfg.gab_hidden)
        self.mix = nn.Linear(cfg.gab_hidden, cfg.heads * cfg.gab_templates)
        self.norm2 = nn.LayerNorm(cfg.gab_templates)

    def forward(self, x: torch.Tensor, templates: nn.Linear) -> torch.Tensor:
        B = x.shape[0]
        c = self.cfg
        if self.sq_proj is not None:
            z = self.sq_proj(x).reshape(B, -1)
        else:
            z = x.reshape(B, 64, c.gab_pool, -1).mean(-1).reshape(B, -1)
        z = self.norm1(F.gelu(self.compress(z)))
        z = self.norm2(F.gelu(self.mix(z)).reshape(B, c.heads, c.gab_templates))
        return templates(z).reshape(B, c.heads, 64, 64).to(x.dtype)


class Block(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        d, h = cfg.dim, cfg.heads
        self.h = h
        self.hd = d // h
        self.n1 = RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.qn = RMSNorm(self.hd)
        self.kn = RMSNorm(self.hd)
        self.proj = nn.Linear(d, d, bias=False)
        self.gab = GAB(cfg) if cfg.gab else None
        self.rel_pos = nn.Parameter(torch.zeros(h, 225)) if cfg.rel_pos_2d else None
        self.n2 = RMSNorm(d)
        hid = int(cfg.mlp_mult * d)
        self.up = nn.Linear(d, 2 * hid, bias=False)
        self.down = nn.Linear(hid, d, bias=False)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.down.weight)

    def forward(self, x: torch.Tensor, templates: nn.Linear | None, rel_idx: torch.Tensor | None) -> torch.Tensor:
        B, T, D = x.shape
        y = self.n1(x)
        qkv = self.qkv(y).reshape(B, T, 3, self.h, self.hd).permute(2, 0, 3, 1, 4)
        q, k, v = self.qn(qkv[0]), self.kn(qkv[1]), qkv[2]
        bias = self.gab(y, templates) if self.gab is not None else None
        if self.rel_pos is not None and rel_idx is not None:
            rp = self.rel_pos[:, rel_idx].unsqueeze(0).to(q.dtype)  # (1, H, 64, 64)
            bias = rp if bias is None else (bias + rp)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=bias, scale=self.hd**-0.5)
        x = x + self.proj(a.transpose(1, 2).reshape(B, T, D))
        g, u = self.up(self.n2(x)).chunk(2, dim=-1)
        return x + self.down(F.silu(g) * u)


class Pawn(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        d = cfg.dim
        self.piece = nn.Embedding(N_PIECE, d)
        self.square = nn.Parameter(torch.randn(64, d) * 0.02)
        self.castle = nn.Embedding(N_CASTLE, d)
        self.ep = nn.Embedding(N_EP, d)
        self.halfmove = nn.Embedding(N_HALFMOVE, d) if cfg.halfmove else None
        if cfg.gab:
            self.templates = nn.Linear(cfg.gab_templates, 64 * 64)
            nn.init.normal_(self.templates.weight, std=0.02)
            nn.init.zeros_(self.templates.bias)
        else:
            self.templates = None
        if cfg.rel_pos_2d:
            self.register_buffer("rel_idx", _rel_pos_2d_index(), persistent=False)
        else:
            self.rel_idx = None
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.layers)])
        self.norm = RMSNorm(d)
        self.pq = nn.Linear(d, cfg.policy_dim)
        self.pk = nn.Linear(d, cfg.policy_dim)
        self.promo_head = nn.Linear(2 * cfg.policy_dim, 4) if cfg.promo_head else None
        self.v1 = nn.Linear(d, cfg.value_dim)
        self.v2 = nn.Linear(64 * cfg.value_dim, 64)
        self.v3 = nn.Linear(64, 3 if cfg.wdl else 1)

    def forward(self, boards: torch.Tensor, aux: torch.Tensor, block_dtype: torch.dtype | None = None):
        """boards: (B,64) long, aux: (B,2) or (B,3) long -> policy (B,4096), value (B,) or (B,3), optional promo."""
        x = self.piece(boards) + self.square
        x = x + (self.castle(aux[:, 0]) + self.ep(aux[:, 1]))[:, None]
        if self.halfmove is not None and aux.shape[1] >= 3:
            x = x + self.halfmove(aux[:, 2])[:, None]
        if block_dtype is not None:
            x = x.to(block_dtype)
        rel_idx = self.rel_idx
        for b in self.blocks:
            x = b(x, self.templates, rel_idx)
        x = self.norm(x.float())
        pq = self.pq(x)
        pk = self.pk(x)
        pol = (pq @ pk.transpose(1, 2)) * (self.cfg.policy_dim**-0.5)
        B = x.shape[0]
        v = F.gelu(self.v2(F.gelu(self.v1(x)).reshape(B, -1)))
        val = self.v3(v)
        if not self.cfg.wdl:
            val = val.squeeze(-1)
        if self.promo_head is not None:
            # Score (Q, R, B, N) for rank-7 -> rank-8 pawn promotions: from squares 48..55, to squares 56..63
            # Return (B, 8, 8, 4) logits for (from_file, to_file, promo_piece)
            pf = pq[:, 48:56, :]  # (B, 8, P)
            pt = pk[:, 56:64, :]  # (B, 8, P)
            pair = torch.cat(
                [pf.unsqueeze(2).expand(-1, -1, 8, -1), pt.unsqueeze(1).expand(-1, 8, -1, -1)],
                dim=-1,
            )  # (B, 8, 8, 2P)
            promo = self.promo_head(pair)  # (B, 8, 8, 4)
            return pol.reshape(B, -1), val, promo
        return pol.reshape(B, -1), val


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


def save(m: Pawn, path: str):
    save_file(m.state_dict(), path + ".safetensors")
    with open(path + ".json", "w") as f:
        json.dump(asdict(m.cfg), f)


def load(path: str, device: str | torch.device = "cpu") -> Pawn:
    with open(path + ".json") as f:
        cfg = Config(**json.load(f))
    m = Pawn(cfg)
    state = load_file(path + ".safetensors", device=str(device))
    m.load_state_dict(state, strict=True)
    m.to(device)
    m.eval()
    return m
