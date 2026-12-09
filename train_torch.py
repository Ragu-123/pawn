"""Train Pawn / Pawn-5M on CUDA GPUs (supports 2x T4 DataParallel, FP16 blocks + FP32 heads, Muon + AdamW, EMA)."""

import argparse
import copy
import glob
import json
import math
import os
import time
from dataclasses import asdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from pawn.engine import Engine, puzzle_accuracy
from pawn.model_torch import Config, Pawn, count_params, save

PAD = 65535


def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Newton-Schulz orthogonalization for Muon optimizer."""
    assert G.ndim == 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.bfloat16() if G.is_cuda else G.float()
    if G.size(0) > G.size(1):
        X = X.T
    X = X / (X.norm() + 1e-7)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if G.size(0) > G.size(1):
        X = X.T
    return X.to(G.dtype)


class Muon(torch.optim.Optimizer):
    """Muon: MomentUm Orthogonalized by Newton-schulz for 2D hidden weights."""

    def __init__(self, params, lr=0.02, momentum=0.95, nesterov=True, ns_steps=5, weight_decay=0.0):
        defaults = dict(lr=lr, momentum=momentum, nesterov=nesterov, ns_steps=ns_steps, weight_decay=weight_decay)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            lr = group["lr"]
            mom = group["momentum"]
            nesterov = group["nesterov"]
            ns_steps = group["ns_steps"]
            wd = group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                state = self.state[p]
                if "buf" not in state:
                    state["buf"] = torch.zeros_like(g)
                buf = state["buf"]
                buf.mul_(mom).add_(g)
                if nesterov:
                    g = g.add(buf, alpha=mom)
                else:
                    g = buf
                g = zeropower_via_newtonschulz5(g, steps=ns_steps)
                scale = max(1.0, p.size(0) / p.size(1)) ** 0.5
                if wd != 0.0:
                    p.mul_(1.0 - lr * wd)
                p.add_(g, alpha=-lr * scale)


def load_shard(path: str):
    with np.load(path) as z:
        d = {k: z[k] for k in z.files}
    d["pol_idx"][d["pol_idx"] == PAD] = 0
    return d


RECORD_DTYPE = np.dtype(
    [
        ("boards", np.uint8, 64),
        ("aux", np.uint8, 3),
        ("pol_idx", np.uint16, 5),
        ("pol_p", np.float32, 5),
        ("value", np.float32),
    ],
    align=False,
)


def load_split(paths: list[str]):
    if paths[0].endswith(".bin"):
        sizes = [os.path.getsize(p) // RECORD_DTYPE.itemsize for p in paths]
        total = sum(sizes)
        out = {
            "boards": np.empty((total, 64), np.uint8),
            "aux": np.empty((total, 3), np.uint8),
            "pol_idx": np.empty((total, 5), np.uint16),
            "pol_p": np.empty((total, 5), np.float32),
            "value": np.empty((total,), np.float32),
        }
        pos = 0
        for p, n in zip(paths, sizes):
            arr = np.fromfile(p, dtype=RECORD_DTYPE, count=n)
            for k in out:
                out[k][pos : pos + n] = arr[k]
            pos += n
        out["pol_idx"][out["pol_idx"] == PAD] = 0
        return out

    sizes = []
    for p in paths:
        with np.load(p) as z:
            sizes.append(len(z["value"]))
    with np.load(paths[0]) as z:
        out = {k: np.empty((sum(sizes),) + z[k].shape[1:], z[k].dtype) for k in z.files}
    pos = 0
    for p, n in zip(paths, sizes):
        with np.load(p) as z:
            for k in out:
                out[k][pos : pos + n] = z[k]
        pos += n
    out["pol_idx"][out["pol_idx"] == PAD] = 0
    return out


def compute_loss(model_out, pol_idx, pol_p, value, cfg: Config, sharp_alpha: float = 0.0):
    if cfg.promo_head:
        pol, v, _ = model_out
    else:
        pol, v = model_out

    pol = pol.float()
    v = v.float()

    logp = F.log_softmax(pol, dim=-1)
    gathered = torch.gather(logp, dim=-1, index=pol_idx)
    per_sample_pl = -(gathered * pol_p).sum(dim=-1)

    if sharp_alpha > 0.0 and pol_p.shape[1] >= 2:
        # Upweight sharp tactical positions where top move dominates second move
        sharpness = (pol_p[:, 0] - pol_p[:, 1]).clamp(min=0.0)
        weights = 1.0 + sharp_alpha * sharpness
        pl = (per_sample_pl * weights).mean()
    else:
        pl = per_sample_pl.mean()

    if cfg.wdl:
        # Map scalar win_prob in [0,1] to soft WDL target (win, draw, loss)
        # Draw mass peaks at wp=0.5 (~0.5) and vanishes at 0 or 1
        wp = value.clamp(1e-4, 1.0 - 1e-4)
        draw_p = 2.0 * wp * (1.0 - wp)
        win_p = (wp - 0.5 * draw_p).clamp(min=0.0)
        loss_p = (1.0 - win_p - draw_p).clamp(min=0.0)
        wdl_target = torch.stack([win_p, draw_p, loss_p], dim=-1)
        vl = -(wdl_target * F.log_softmax(v, dim=-1)).sum(dim=-1).mean()
    else:
        vl = F.binary_cross_entropy_with_logits(v, value)

    acc = (pol.argmax(dim=-1) == pol_idx[:, 0]).float().mean()
    return pl, vl, acc


def update_ema(ema_model: nn.Module, model: nn.Module, decay: float):
    with torch.no_grad():
        for ep, p in zip(ema_model.parameters(), model.parameters()):
            ep.mul_(decay).add_(p.data, alpha=1.0 - decay)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="pawn5m")
    ap.add_argument("--config", choices=["baseline", "pawn5m"], default="pawn5m")
    ap.add_argument("--data", default="data/evals")
    ap.add_argument("--puzzles", default="data/puzzles.csv")
    ap.add_argument("--positions", type=int, default=60_000_000)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--muon-lr", type=float, default=0.02)
    ap.add_argument("--adam-lr", type=float, default=3e-3)
    ap.add_argument("--value-weight", type=float, default=0.5)
    ap.add_argument("--sharp-alpha", type=float, default=1.0)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--decay-frac", type=float, default=0.25)
    ap.add_argument("--ema-decay", type=float, default=0.9995)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--puzzles-every", type=int, default=10000)
    ap.add_argument("--resume", default=None)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = Config.pawn_5m() if args.config == "pawn5m" else Config()
    base_model = Pawn(cfg).to(device)
    n_params = count_params(base_model)
    assert n_params <= 5_000_000, f"Parameter budget exceeded: {n_params:,} > 5,000,000"
    print(f"{args.name}: {n_params:,} params on {torch.cuda.device_count()}x GPU | {asdict(cfg)}", flush=True)

    if args.resume:
        from safetensors.torch import load_file
        base_model.load_state_dict(load_file(args.resume + ".safetensors", device=str(device)), strict=True)
        print(f"Resumed weights from {args.resume}", flush=True)

    ema_model = copy.deepcopy(base_model).eval()
    model = nn.DataParallel(base_model) if torch.cuda.device_count() > 1 else base_model

    muon_params, adam_params = [], []
    for name, p in base_model.named_parameters():
        if name.startswith("blocks.") and p.ndim == 2:
            muon_params.append(p)
        else:
            adam_params.append(p)

    opt_muon = Muon(muon_params, lr=args.muon_lr, weight_decay=0.0)
    opt_adam = torch.optim.AdamW(adam_params, lr=args.adam_lr, weight_decay=0.0)

    steps = args.positions // args.batch
    decay_start = int(steps * (1.0 - args.decay_frac))

    def lr_lambda(step: int) -> float:
        if step < args.warmup:
            return max(1e-6, step / max(1, args.warmup))
        if step < decay_start:
            return 1.0
        return max(0.0, (steps - step) / max(1, steps - decay_start))

    sched_muon = torch.optim.lr_scheduler.LambdaLR(opt_muon, lr_lambda)
    sched_adam = torch.optim.lr_scheduler.LambdaLR(opt_adam, lr_lambda)

    shards = sorted(glob.glob(os.path.join(args.data, "train_*.bin"))) or sorted(glob.glob(os.path.join(args.data, "train_*.npz")))
    val_path = os.path.join(args.data, "val.bin")
    if not os.path.exists(val_path):
        val_path = os.path.join(args.data, "val.npz")
    val = load_split([val_path])
    print(f"Found {len(shards)} train shards, val {len(val['value']):,} positions", flush=True)

    train = load_split(shards)
    n_train = len(train["value"])
    print(f"Loaded {n_train:,} train positions", flush=True)

    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    block_dtype = torch.float16 if device.type == "cuda" else torch.float32

    def make_batch(data, idx):
        boards = torch.from_numpy(data["boards"][idx].astype(np.int64)).to(device, non_blocking=True)
        aux_np = data["aux"][idx].astype(np.int64)
        if cfg.halfmove and aux_np.shape[1] == 2:
            aux_np = np.pad(aux_np, ((0, 0), (0, 1)), constant_values=0)
        aux = torch.from_numpy(aux_np).to(device, non_blocking=True)
        pol_idx = torch.from_numpy(data["pol_idx"][idx].astype(np.int64)).to(device, non_blocking=True)
        pol_p = torch.from_numpy(data["pol_p"][idx].astype(np.float32)).to(device, non_blocking=True)
        value = torch.from_numpy(data["value"][idx].astype(np.float32)).to(device, non_blocking=True)
        return boards, aux, pol_idx, pol_p, value

    @torch.no_grad()
    def evaluate():
        ema_model.eval()
        tot = np.zeros(3)
        n = 0
        nv = len(val["value"])
        for i in range(0, nv, 2048):
            idx = np.arange(i, min(i + 2048, nv))
            b, a, pi, pp, v = make_batch(val, idx)
            out = ema_model(b, a, block_dtype=block_dtype)
            pl, vl, acc = compute_loss(out, pi, pp, v, cfg, sharp_alpha=0.0)
            k = len(idx)
            tot += np.array([pl.item(), vl.item(), acc.item()]) * k
            n += k
        return tot / n

    os.makedirs("checkpoints", exist_ok=True)
    log = open(f"checkpoints/{args.name}.log.jsonl", "a")
    rng = np.random.default_rng(0)
    perm = rng.permutation(n_train)
    pos = 0
    t0 = time.time()
    run = np.zeros(3)
    r = run
    best_val = float("inf")

    for it in range(1, steps + 1):
        if pos + args.batch > n_train:
            perm = rng.permutation(n_train)
            pos = 0
        idx = np.sort(perm[pos : pos + args.batch])
        pos += args.batch

        b, a, pi, pp, v = make_batch(train, idx)
        opt_muon.zero_grad(set_to_none=True)
        opt_adam.zero_grad(set_to_none=True)

        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
            out = model(b, a, block_dtype=block_dtype)
            pl, vl, acc = compute_loss(out, pi, pp, v, cfg, sharp_alpha=args.sharp_alpha)
            loss = pl + args.value_weight * vl

        scaler.scale(loss).backward()
        scaler.step(opt_muon)
        scaler.step(opt_adam)
        scaler.update()
        sched_muon.step()
        sched_adam.step()
        update_ema(ema_model, base_model, args.ema_decay)

        run += np.array([pl.item(), vl.item(), acc.item()])
        if it % 200 == 0:
            el = time.time() - t0
            r = run / 200
            run[:] = 0
            print(
                f"step {it}/{steps} pol {r[0]:.3f} val {r[1]:.4f} acc {r[2]:.3f} "
                f"{it * args.batch / el:.0f} pos/s eta {(steps - it) * el / it / 60:.0f}m",
                flush=True,
            )

        if it % args.eval_every == 0 or it == steps:
            pl_v, vl_v, acc_v = evaluate()
            rec = {
                "step": it,
                "seen": it * args.batch,
                "val_pol": float(pl_v),
                "val_value": float(vl_v),
                "val_acc": float(acc_v),
                "train": [float(x) for x in r],
            }
            if pl_v < best_val:
                best_val = pl_v
                save(ema_model, f"checkpoints/{args.name}_best")
            if (it % args.puzzles_every == 0 or it == steps) and os.path.exists(args.puzzles):
                save(ema_model, f"checkpoints/{args.name}")
                limit = None if it == steps else 1000
                rec["puzzles"], rec["puzzle_bands"] = puzzle_accuracy(Engine(ema_model, device=str(device)), path=args.puzzles, limit=limit)
            print("EVAL", json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + "\n")
            log.flush()

    save(ema_model, f"checkpoints/{args.name}")
    log.close()


if __name__ == "__main__":
    main()
