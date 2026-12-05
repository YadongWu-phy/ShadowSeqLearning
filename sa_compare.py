import argparse
import csv
import ctypes
import hashlib
import json
import math
import subprocess
import sys
from multiprocessing import Pool
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from shadow_cost import log_cost

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "src" / "sa_search.c"
LAYERS = {9: 4, 15: 6}
T0, T1 = 0.5, 0.001            # initial and final temperature
BUDGET = 1000                  # largest number of evaluations of one SA run
TOLERANCE = 0.05               # hit when C_SA <= (1 + TOLERANCE) C_RNN
BLOCK = 256                    # supports in one block of the calculation
SEED_0 = 98434                 # the run of a support uses the seed SEED_0 + 100000 * mask

# Compiler option -ffp-contract used for the stored data.  "off" forbids fused multiply-add (FMA)
# instructions and "fast" allows them.  The moves accepted by SA depend on the last digit of log C,
# so the two settings give different runs for some supports.  The stored table for N=9 was produced
# with "fast" and the one for N=15 with "off" (GCC 11, Linux, arm64).  Both are valid SA runs; see
# the README for the size of the difference.
CONTRACT = {9: "fast", 15: "off"}

_search = {}                   # compiled functions, one for each setting of -ffp-contract


def load(contract):
    """Compile src/sa_search.c if necessary and return the function sa_search."""
    if contract not in _search:
        ext = "dylib" if sys.platform == "darwin" else "so"
        library = HERE / "build" / ("libsasearch_%s.%s" % (contract, ext))
        newest = max(SOURCE.stat().st_mtime, (SOURCE.parent / "shadow_cost.c").stat().st_mtime)
        if not library.exists() or library.stat().st_mtime < newest:
            library.parent.mkdir(exist_ok=True)
            subprocess.run(["cc", "-O3", "-ffp-contract=" + contract, "-shared", "-fPIC", str(SOURCE),
                            "-o", str(library), "-lm"], check=True)
        f = ctypes.CDLL(str(library)).sa_search
        f.argtypes = ([ctypes.c_int, ctypes.c_int, ctypes.c_uint32, ctypes.c_uint64, ctypes.c_int, ctypes.c_int]
                      + [ctypes.c_double] * 3 + [ctypes.c_void_p] * 2)
        f.restype = ctypes.c_int
        _search[contract] = f
    return _search[contract]


def anneal(N, mask, stop=-math.inf, contract=None):
    """One SA run for one support.  It ends when log C <= stop or after BUDGET evaluations.
    Returns trace (trace[q-1] = lowest log C after q evaluations) and the best circuit (T, G)."""
    T, G = 2 * LAYERS[N], (N - 1) // 2
    trace = np.empty(BUDGET)
    winner = np.zeros((T, G), np.int8)
    n = load(contract or CONTRACT[N])(N, T, int(mask), SEED_0 + 100000 * int(mask), BUDGET, BUDGET, T0, T1,
                                      stop, trace.ctypes.data, winner.ctypes.data)
    return trace[:n], winner


def first_hit(trace, log_target):
    """Number of evaluations at which the trace first reaches the target; 0 if it never does."""
    below = np.flatnonzero(trace <= log_target + 1e-12)
    return int(below[0]) + 1 if len(below) else 0


def one_support(job):
    """SA for one support, compared with the target value of every model.
    job = (N, parity used in the training, mask, {seed: C_RNN}, contract)."""
    N, parity, mask, targets, contract = job
    margin = math.log1p(TOLERANCE)
    trace, winner = anneal(N, mask, math.log(min(targets.values())) + margin + 1e-12, contract)
    # the factorized cost used inside the search must agree with the full calculation
    assert abs(log_cost(N, [mask], winner[None])[0] - trace[-1]) < 1e-9
    rows = []
    for seed, C in targets.items():
        hit = first_hit(trace, math.log(C) + margin)
        assert hit or len(trace) == BUDGET
        rows.append(dict(N=N, trained_on=parity, seed=seed, mask=mask, k=bin(mask).count("1"), rnn_C=repr(C),
                         hit_at=hit, evaluations=hit or BUDGET,
                         sa_C=repr(float(np.exp(trace[(hit or BUDGET) - 1])))))
    return rows


def one_block(block):
    """SA for a block of supports; the result is kept in a file."""
    path, jobs = block
    if path.exists():
        return json.loads(path.read_text())
    rows = [r for job in jobs for r in one_support(job)]
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(rows))
    tmp.replace(path)
    return rows


def read_models(models, N):
    """Targets and costs of the trained models.
    Returns {parity: {seed: {mask: C_RNN}}} and {(parity, seed): summary}."""
    targets, summaries = {"odd": {}, "even": {}}, {}
    size_folder = models / ("N%d_L%d" % (N, LAYERS[N]))
    folders = [f for f in size_folder.glob("*_*") if (f / "predictions.csv").exists()]
    # odd before even, then by seed
    for folder in sorted(folders, key=lambda f: (f.name.split("_")[0] != "odd", int(f.name.split("_")[1]))):
        parity, seed = folder.name.split("_")
        with open(folder / "predictions.csv") as f:
            targets[parity][int(seed)] = {int(r["mask"]): float(r["C"]) for r in csv.DictReader(f) if r["set"] == "cross"}
        summaries[parity, int(seed)] = json.loads((folder / "summary.json").read_text())
    return targets, summaries


def model_table(rows, summaries):
    """Costs of the RNN and of SA for each model."""
    table = []
    for (parity, seed), s in summaries.items():
        mine = [r for r in rows if r["trained_on"] == parity and r["seed"] == seed]
        hits = sum(r["hit_at"] > 0 for r in mine)
        table.append(dict(N=s["N"], L=s["L"], trained_on=parity, seed=seed, targets=len(mine),
                          rnn_training=s["training_evaluations"], rnn_validation=s["validation_evaluations"],
                          rnn_prediction=len(mine),
                          rnn_evaluations=s["training_evaluations"] + s["validation_evaluations"] + len(mine),
                          sa_evaluations=sum(r["evaluations"] for r in mine), sa_hits=hits,
                          sa_hit_rate=hits / len(mine)))
    return table


def summary_table(out):
    """Mean and standard deviation over the models, from all N{N}_models.csv in the folder."""
    table = []
    for path in sorted(out.glob("N*_models.csv"), key=lambda p: int(p.name[1:].split("_")[0])):
        with open(path) as f:
            models = list(csv.DictReader(f))
        for parity, direction in (("odd", "odd_to_even"), ("even", "even_to_odd")):
            mine = [r for r in models if r["trained_on"] == parity]
            rnn = [int(r["rnn_evaluations"]) for r in mine]
            sa = [int(r["sa_evaluations"]) for r in mine]
            table.append(dict(N=mine[0]["N"], L=mine[0]["L"], direction=direction, models=len(mine),
                              targets=mine[0]["targets"], rnn_mean=mean(rnn), rnn_sd=stdev(rnn),
                              sa_mean=mean(sa), sa_sd=stdev(sa),
                              sa_hit_rate=mean(float(r["sa_hit_rate"]) for r in mine)))
    return table


def write(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description="Compare the cost of the RNN generator with simulated annealing.")
    ap.add_argument("N", type=int, choices=sorted(LAYERS))
    ap.add_argument("--models", type=Path, default=HERE / "Data", help="folder with N9_L4/ and N15_L6/")
    ap.add_argument("--workers", type=int, default=4, help="number of processes")
    ap.add_argument("--contract", choices=("off", "fast"), help="-ffp-contract of the SA library (default: as in the stored data)")
    a = ap.parse_args()
    out = a.models / "SA"
    out.mkdir(exist_ok=True)
    contract = a.contract or CONTRACT[a.N]
    load(contract)                                   # compile before the processes start
    log_cost(a.N, [3], np.ones((1, 2 * LAYERS[a.N], (a.N - 1) // 2), np.int8))

    targets, summaries = read_models(a.models, a.N)
    jobs = []
    for parity, by_seed in targets.items():
        if len(by_seed) < 2:
            raise SystemExit("at least two models trained on %s k with predictions.csv are needed" % parity)
        for mask in sorted(next(iter(by_seed.values()))):
            jobs.append((a.N, parity, mask, {seed: t[mask] for seed, t in by_seed.items()}, contract))

    # The supports are processed in blocks.  A finished block is stored in build/, so that an
    # interrupted run continues from the last finished block when the command is repeated.
    tag = hashlib.sha256(repr(jobs).encode()).hexdigest()[:12]
    cache = HERE / "build" / ("sa_N%d_%s" % (a.N, tag))
    cache.mkdir(parents=True, exist_ok=True)
    blocks = [(cache / ("%04d.json" % (i // BLOCK)), jobs[i:i + BLOCK]) for i in range(0, len(jobs), BLOCK)]
    rows = []
    with Pool(a.workers) as pool:
        for i, part in enumerate(pool.imap(one_block, blocks)):
            rows += part
            if (i + 1) % 8 == 0 or i + 1 == len(blocks):
                print("SA: %d of %d supports" % (min((i + 1) * BLOCK, len(jobs)), len(jobs)), flush=True)
    rows.sort(key=lambda r: (r["trained_on"] != "odd", r["seed"], r["mask"]))
    write(out / ("N%d_targets.csv" % a.N), rows)
    write(out / ("N%d_models.csv" % a.N), model_table(rows, summaries))
    table = summary_table(out)
    write(out / "SA_summary.csv", table)

    print("wrote", out)
    for r in table:
        print("N=%-2s %-12s RNN %10.0f   SA %10.0f +- %9.0f   SA hit rate %.1f%%"
              % (r["N"], r["direction"], r["rnn_mean"], r["sa_mean"], r["sa_sd"], 100 * r["sa_hit_rate"]))


if __name__ == "__main__":
    main()
