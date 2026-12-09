"""Multi-worker Parquet preprocessor for Lichess/chess-position-evaluations -> binary shards.

Designed for high-CPU sessions (e.g. 45 workers): processes each .parquet shard in parallel
and writes .bin shards compatible with train_torch.py.

Usage:
    python prep_parquet.py --in /kaggle/input/lichess-eval-raw-chess --out /tmp/evals_bin --puzzles /kaggle/input/lichess-eval-raw-chess/puzzles.csv --workers 45
"""

import argparse
import glob
import math
import os
import struct
from multiprocessing import Pool

import numpy as np
import pyarrow.parquet as pq

from pawn.board import encode_fen, fen_key, halfmove_bucket, uci_to_idx
from prep import CASTLE_KING_TAKES_ROOK, K, POLICY_TAU, puzzle_keys

PAD = 65535
RECORD_DTYPE = np.dtype(
    [
        ("boards", np.uint8, 64),
        ("aux", np.uint8, 3),
        ("pol_idx", np.uint16, K),
        ("pol_p", np.float32, K),
        ("value", np.float32),
    ],
    align=False,
)
EXCLUDE: set[str] = set()


def _init(keys: set[str]):
    global EXCLUDE
    EXCLUDE = keys


def _cp_to_wp(cp: float) -> float:
    return 1.0 / (1.0 + math.exp(-0.00368208 * cp))


def _process_file(args_tuple):
    pq_path, out_dir, shard_idx, val_size = args_tuple
    pf = pq.ParquetFile(pq_path)

    records = []
    cur_fen = None
    cur_depth = -1
    cur_pvs = []

    def flush_pos():
        if not cur_fen or not cur_pvs:
            return
        if fen_key(cur_fen) in EXCLUDE:
            return
        b, c, e, flip = encode_fen(cur_fen)
        parts = cur_fen.split()
        hm = halfmove_bucket(int(parts[4])) if len(parts) > 4 and parts[4].isdigit() else 0

        wps, moves = [], []
        for mv, cp, mate in cur_pvs[:K]:
            if mate is not None:
                wp = 1.0 if mate > 0 else 0.0
            elif cp is not None:
                wp = _cp_to_wp(float(cp))
            else:
                continue
            if mv in CASTLE_KING_TAKES_ROOK and b[uci_to_idx(mv, flip) // 64] == 6:
                mv = CASTLE_KING_TAKES_ROOK[mv]
            wps.append(1.0 - wp if flip else wp)
            moves.append(uci_to_idx(mv, flip))

        if not moves:
            return
        best = max(wps)
        w = [math.exp((x - best) / POLICY_TAU) for x in wps]
        s = sum(w)
        pol_idx = [PAD] * K
        pol_p = [0.0] * K
        for k, (m, x) in enumerate(zip(moves, w)):
            pol_idx[k] = m
            pol_p[k] = x / s
        records.append((b, (c, e, hm), pol_idx, pol_p, wps[0]))

    for batch in pf.iter_batches(batch_size=131072, columns=["fen", "line", "depth", "cp", "mate"]):
        fens = batch["fen"].to_pylist()
        lines = batch["line"].to_pylist()
        depths = batch["depth"].to_pylist()
        cps = batch["cp"].to_pylist()
        mates = batch["mate"].to_pylist()

        for fen, line, depth, cp, mate in zip(fens, lines, depths, cps, mates):
            if not line:
                continue
            mv = line.split(" ", 1)[0]
            if len(mv) < 4:
                continue
            if fen != cur_fen:
                flush_pos()
                cur_fen = fen
                cur_depth = depth
                cur_pvs = [(mv, cp, mate)]
            elif depth > cur_depth:
                cur_depth = depth
                cur_pvs = [(mv, cp, mate)]
            elif depth == cur_depth and len(cur_pvs) < K:
                cur_pvs.append((mv, cp, mate))
    flush_pos()

    arr = np.empty(len(records), dtype=RECORD_DTYPE)
    for i, (b, aux, pi, pp, v) in enumerate(records):
        arr["boards"][i] = b
        arr["aux"][i] = aux
        arr["pol_idx"][i] = pi
        arr["pol_p"][i] = pp
        arr["value"][i] = v

    if shard_idx == 0 and val_size > 0 and len(arr) > val_size:
        arr[:val_size].tofile(os.path.join(out_dir, "val.bin"))
        arr[val_size:].tofile(os.path.join(out_dir, f"train_{shard_idx:03d}.bin"))
        return len(arr) - val_size, val_size
    else:
        arr.tofile(os.path.join(out_dir, f"train_{shard_idx:03d}.bin"))
        return len(arr), 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="in_dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--puzzles", required=True)
    ap.add_argument("--val", type=int, default=100_000)
    ap.add_argument("--workers", type=int, default=min(45, os.cpu_count() or 4))
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    pq_files = sorted(glob.glob(os.path.join(args.in_dir, "**", "*.parquet"), recursive=True))
    assert pq_files, f"No .parquet files found in {args.in_dir}"
    keys = puzzle_keys(args.puzzles)
    print(f"Processing {len(pq_files)} parquet files with {args.workers} workers (excluding {len(keys)} puzzle keys)", flush=True)

    tasks = [(p, args.out, i, args.val) for i, p in enumerate(pq_files)]
    total_train = 0
    with Pool(args.workers, initializer=_init, initargs=(keys,)) as pool:
        for i, (tr, va) in enumerate(pool.imap_unordered(_process_file, tasks)):
            total_train += tr
            print(f"[{i+1}/{len(pq_files)}] wrote shard (+{tr:,} train, {va:,} val) | total train: {total_train:,}", flush=True)


if __name__ == "__main__":
    main()
