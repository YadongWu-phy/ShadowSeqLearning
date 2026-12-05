import ctypes
import math
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "src" / "shadow_cost.c"
LIBRARY = HERE / "build" / ("libshadowcost.dylib" if sys.platform == "darwin" else "libshadowcost.so")
_function = None


def _load():
    """Compile the C source if necessary and return the function logcost_batch."""
    global _function
    if _function is None:
        if not LIBRARY.exists() or LIBRARY.stat().st_mtime < SOURCE.stat().st_mtime:
            LIBRARY.parent.mkdir(exist_ok=True)
            subprocess.run(["cc", "-O3", "-shared", "-fPIC", str(SOURCE), "-o", str(LIBRARY), "-lm"], check=True)
        _function = ctypes.CDLL(str(LIBRARY)).logcost_batch
        _function.argtypes = [ctypes.c_int] * 3 + [ctypes.c_void_p] * 3
        _function.restype = None
    return _function


def log_cost(N, masks, circuits):
    """log C for each pair (masks[i], circuits[i]).  circuits has shape (B, T, G) with entries 1, 2, 3."""
    masks = np.ascontiguousarray(masks, dtype=np.uint32)
    circuits = np.ascontiguousarray(circuits, dtype=np.int8)
    B, T, G = circuits.shape
    assert B == len(masks) and G == (N - 1) // 2 and 1 <= circuits.min() <= circuits.max() <= 3
    out = np.empty(B)
    _load()(N, T, B, masks.ctypes.data, circuits.ctypes.data, out.ctypes.data)
    return out


def exact_cost(N, mask, circuit):
    """C for one support and one circuit of shape (T, G), with exact rational arithmetic."""
    p = {int(mask): Fraction(1)}                      # probability of each support
    for t, sublayer in enumerate(np.asarray(circuit)):
        for g, code in enumerate(sublayer):
            if code == 1:
                continue
            a = 2 * g + t % 2                         # left qubit of the bond, counted from 0
            new = {}

            def add(occupation, w):
                s = rest | (occupation << a)
                new[s] = new.get(s, 0) + w

            for s, w in p.items():
                occ, rest = (s >> a) & 3, s & ~(3 << a)   # occ: 1 = left, 2 = right, 3 = both occupied
                if occ == 0:
                    add(0, w)
                elif code == 2:                       # SWAP
                    add({1: 2, 2: 1, 3: 3}[occ], w)
                elif occ == 3:                        # iSWAP, both occupied
                    add(1, w * Fraction(2, 9)); add(2, w * Fraction(2, 9)); add(3, w * Fraction(5, 9))
                else:                                 # iSWAP, one qubit occupied
                    add(3 - occ, w * Fraction(1, 3)); add(3, w * Fraction(2, 3))
            p = new
    return 1 / sum(w / 3 ** bin(s).count("1") for s, w in p.items())


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    for N, L in ((9, 4), (15, 6)):
        G, T = (N - 1) // 2, 2 * L
        masks = rng.integers(1, 1 << N, 20)
        circuits = rng.integers(1, 4, (20, T, G))
        fast = np.exp(log_cost(N, masks, circuits))
        for m, c, f in zip(masks, circuits, fast):
            assert math.isclose(float(exact_cost(N, m, c)), f, rel_tol=1e-12)
        print("N=%d, L=%d: the C library agrees with the exact fractions for 20 random circuits" % (N, L))
