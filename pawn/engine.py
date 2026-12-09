"""Batched move selection with legal-move masking (supports MLX and PyTorch backends)."""

import sys

import chess
import numpy as np

from pawn.board import PROMO_TO_IDX, encode_fen, halfmove_bucket, uci_to_idx

IS_MLX = sys.platform == "darwin"
if IS_MLX:
    import mlx.core as mx
else:
    import torch
    import torch.nn.functional as F


def encode_boards(boards: list[chess.Board], include_halfmove: bool = False):
    enc = [encode_fen(b.fen()) for b in boards]
    pieces = np.stack([e[0] for e in enc]).astype(np.int64 if not IS_MLX else np.int32)
    if include_halfmove:
        aux = np.array(
            [(e[1], e[2], halfmove_bucket(b.halfmove_clock)) for e, b in zip(enc, boards)],
            dtype=np.int64 if not IS_MLX else np.int32,
        )
    else:
        aux = np.array([(e[1], e[2]) for e in enc], dtype=np.int64 if not IS_MLX else np.int32)
    return pieces, aux, [e[3] for e in enc]


def legal_moves(board: chess.Board, flip: bool, allow_underpromo: bool = False):
    """Returns list of (pol_idx, promo_slot_or_None, move)."""
    out = []
    for mv in board.legal_moves:
        if mv.promotion and not allow_underpromo and mv.promotion != chess.QUEEN:
            continue
        idx = uci_to_idx(mv.uci(), flip)
        promo_slot = None
        if allow_underpromo and mv.promotion:
            f_sq, t_sq = divmod(idx, 64)
            f_file, t_file = f_sq % 8, t_sq % 8
            p_idx = PROMO_TO_IDX[chess.piece_symbol(mv.promotion)]
            promo_slot = (f_file, t_file, p_idx)
        out.append((idx, promo_slot, mv))
    return out


class Engine:
    def __init__(self, model, batch: int = 512, device: str | None = None):
        self.model = model
        self.batch = batch
        if not IS_MLX:
            if device is None:
                device = "cuda" if torch.cuda.is_available() else "cpu"
            self.device = torch.device(device)
            self.model.to(self.device)
            self.model.eval()
        else:
            self.device = None

    def logits(self, boards: list[chess.Board]):
        cfg = self.model.cfg
        include_hm = getattr(cfg, "halfmove", False)
        pieces, aux, flips = encode_boards(boards, include_halfmove=include_hm)
        pol, val, promos = [], [], []
        has_promo = getattr(cfg, "promo_head", False)
        is_wdl = getattr(cfg, "wdl", False)

        for i in range(0, len(boards), self.batch):
            if IS_MLX:
                p, v = self.model(mx.array(pieces[i : i + self.batch]), mx.array(aux[i : i + self.batch]))
                pol.append(np.array(p.astype(mx.float32)))
                val.append(np.array(mx.sigmoid(v.astype(mx.float32))))
            else:
                with torch.no_grad():
                    pb = torch.from_numpy(pieces[i : i + self.batch]).to(self.device)
                    ab = torch.from_numpy(aux[i : i + self.batch]).to(self.device)
                    out = self.model(pb, ab)
                    if has_promo:
                        p, v, pr = out
                        promos.append(pr.float().cpu().numpy())
                    else:
                        p, v = out
                    pol.append(p.float().cpu().numpy())
                    if is_wdl:
                        probs = F.softmax(v.float(), dim=-1)
                        wp = probs[:, 0] + 0.5 * probs[:, 1]
                        val.append(wp.cpu().numpy())
                    else:
                        val.append(torch.sigmoid(v.float()).cpu().numpy())

        promo_arr = np.concatenate(promos) if promos else None
        self._last_promo = promo_arr
        return np.concatenate(pol), np.concatenate(val), flips

    def best_moves(self, boards: list[chess.Board], temperature: float = 0.0, rng=None, avoid_repetition=False):
        """avoid_repetition: when the value head says we're winning, skip moves that repeat a
        position (the model can't see game history, so it otherwise drifts into repetition draws)."""
        if not boards:
            return []
        pol, val, flips = self.logits(boards)
        promos = getattr(self, "_last_promo", None)
        allow_underpromo = promos is not None
        out = []
        for idx_b, (b, logits, v, flip) in enumerate(zip(boards, pol, val, flips)):
            legal = legal_moves(b, flip, allow_underpromo=allow_underpromo)
            if avoid_repetition and v > 0.6:
                fresh = []
                for i, ps, mv in legal:
                    b.push(mv)
                    if not b.is_repetition(2):
                        fresh.append((i, ps, mv))
                    b.pop()
                legal = fresh or legal
            scores = np.array(
                [
                    logits[i] + (promos[idx_b, ps[0], ps[1], ps[2]] if ps is not None else 0.0)
                    for i, ps, _ in legal
                ],
                dtype=np.float32,
            )
            if temperature > 0:
                p = np.exp((scores - scores.max()) / temperature)
                k = (rng or np.random).choice(len(legal), p=p / p.sum())
            else:
                k = int(scores.argmax())
            out.append(legal[k][2])
        return out


def puzzle_accuracy(engine: Engine, path: str = "data/puzzles.csv", limit: int | None = None):
    """DeepMind's protocol: Moves[0] is the opponent's move, the model plays every odd ply and
    must match the solution exactly, except that any mating move also counts as solved."""
    import csv

    with open(path) as f:
        rows = list(csv.DictReader(f))[:limit]
    boards = [chess.Board(r["FEN"]) for r in rows]
    moves = [r["Moves"].split() for r in rows]
    solved = [None] * len(rows)
    ply = 0
    while True:
        active = [i for i in range(len(rows)) if solved[i] is None]
        if not active:
            break
        need = []
        for i in active:
            if ply >= len(moves[i]):
                solved[i] = True
            elif ply % 2 == 0:
                boards[i].push_uci(moves[i][ply])
            else:
                need.append(i)
        for i, mv in zip(need, engine.best_moves([boards[i] for i in need])):
            if mv.uci() != moves[i][ply]:
                boards[i].push(mv)
                solved[i] = boards[i].is_checkmate()
            else:
                boards[i].push(mv)
        ply += 1
    ratings = np.array([int(r["Rating"]) for r in rows])
    solved = np.array(solved, dtype=bool)
    bands = {}
    for lo in range(0, 3200, 400):
        m = (ratings >= lo) & (ratings < lo + 400)
        if m.any():
            bands[f"{lo}-{lo + 399}"] = (float(solved[m].mean()), int(m.sum()))
    return float(solved.mean()), bands
