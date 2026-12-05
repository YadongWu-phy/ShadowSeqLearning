import csv
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
N9_VALIDATION = HERE / "Data" / "N9_L4" / "validation_supports.csv"
N15_SPLIT_SEED = 150611      # seed of the validation split for N=15
N15_VALIDATION_PER_K = 32    # at most this many validation supports for each k


def other(parity):
    return "even" if parity == "odd" else "odd"


def sizes(N, parity):
    """Support sizes k of one parity."""
    return list(range(2 if parity == "even" else 3, N, 2))


def size_of(masks):
    """Number of occupied qubits of each support."""
    return np.array([bin(int(m)).count("1") for m in masks])


def all_supports(N, parity):
    """All supports whose size has the given parity, in increasing order of the mask."""
    ks = sizes(N, parity)
    return np.array([m for m in range(1 << N) if bin(m).count("1") in ks], dtype=int)


def split(N, parity):
    """Training supports and validation supports of one parity, both sorted.

    N=9:  the validation supports are listed in Data/N9_L4/validation_supports.csv
          (31 supports for odd k and 33 for even k).
    N=15: for each k, min(32, half of the supports of this k) validation supports are drawn with a
          fixed seed (192 supports for odd k and 199 for even k)."""
    masks = all_supports(N, parity)
    if N == 9:
        with open(N9_VALIDATION) as f:
            val = np.array(sorted(int(r["mask"]) for r in csv.DictReader(f) if r["parity"] == parity))
    else:
        rng = np.random.default_rng(N15_SPLIT_SEED + (parity == "odd"))
        k = size_of(masks)
        val = []
        for size in sizes(N, parity):
            group = masks[k == size]
            val.extend(rng.choice(group, min(len(group) // 2, N15_VALIDATION_PER_K), replace=False))
        val = np.sort(val)
    return np.setdiff1d(masks, val), val


def sites(mask, N):
    """Occupied qubits of a support, counted from 1."""
    return [i for i in range(1, N + 1) if mask >> (i - 1) & 1]
