"""Board encoding shared by data prep, training and inference.

Everything is seen from the side to move: if black is to move, ranks are
mirrored (sq ^ 56) and colours swapped, so the model always plays "up the board".
Squares are indexed a1=0 .. h8=63.
"""

import math

import numpy as np

PIECES = "PNBRQK"
OWN = {c: i + 1 for i, c in enumerate(PIECES)}  # 1..6
OPP = {c: i + 7 for i, c in enumerate(PIECES)}  # 7..12
N_PIECE = 13
N_CASTLE = 16
N_EP = 9
N_HALFMOVE = 16
PROMO_PIECES = ("q", "r", "b", "n")
PROMO_TO_IDX = {p: i for i, p in enumerate(PROMO_PIECES)}


def halfmove_bucket(halfmove: int) -> int:
    """Bucket 50-move halfmove clock (0..100+) into 0..15."""
    if halfmove <= 0:
        return 0
    return min(15, 1 + (halfmove * 15) // 100)


def fen_key(fen: str) -> str:
    return " ".join(fen.split()[:4])


def encode_fen(fen: str):
    """Returns (pieces[64] uint8, castle int, ep int, flip bool)."""
    parts = fen.split()
    placement, stm, castling, ep = parts[0], parts[1], parts[2], parts[3]
    flip = stm == "b"
    board = np.zeros(64, dtype=np.uint8)
    rank = 7
    file = 0
    for ch in placement:
        if ch == "/":
            rank -= 1
            file = 0
        elif ch.isdigit():
            file += int(ch)
        else:
            white = ch.isupper()
            p = ch.upper()
            mine = white != flip
            sq = rank * 8 + file
            if flip:
                sq ^= 56
            board[sq] = OWN[p] if mine else OPP[p]
            file += 1
    c = 0
    if castling != "-":
        own_k, own_q, opp_k, opp_q = ("k", "q", "K", "Q") if flip else ("K", "Q", "k", "q")
        c = (own_k in castling) | (own_q in castling) << 1 | (opp_k in castling) << 2 | (opp_q in castling) << 3
    e = 0 if ep == "-" else ord(ep[0]) - ord("a") + 1
    return board, c, e, flip


def uci_to_idx(uci: str, flip: bool) -> int:
    f = (ord(uci[0]) - 97) + 8 * (ord(uci[1]) - 49)
    t = (ord(uci[2]) - 97) + 8 * (ord(uci[3]) - 49)
    if flip:
        f ^= 56
        t ^= 56
    return f * 64 + t


def idx_to_squares(idx: int, flip: bool):
    f, t = divmod(idx, 64)
    if flip:
        f ^= 56
        t ^= 56
    return f, t


def cp_to_wp(cp: float) -> float:
    """Lichess's centipawn -> win probability curve."""
    return 1.0 / (1.0 + math.exp(-0.00368208 * cp))


def pv_wp_white(pv: dict) -> float:
    if "mate" in pv:
        return 1.0 if pv["mate"] > 0 else 0.0
    return cp_to_wp(pv["cp"])
