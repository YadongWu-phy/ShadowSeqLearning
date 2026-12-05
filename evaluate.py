import argparse
import csv
import math
from pathlib import Path
from statistics import mean, stdev

import numpy as np

import model
import supports
from shadow_cost import exact_cost, log_cost

HERE = Path(__file__).resolve().parent


def predict(folder, N, L, parity, n_exact=0):
    """Write predictions.csv for one model.  Returns {(set, k): mean alpha}."""
    P = model.load(folder / "best.npz")
    train_set, val_set = supports.split(N, parity)
    cross = supports.all_supports(N, supports.other(parity))
    masks = np.concatenate([train_set, val_set, cross])
    label = np.array(["train"] * len(train_set) + ["validation"] * len(val_set) + ["cross"] * len(cross))
    order = np.argsort(masks)
    masks, label = masks[order], label[order]

    circuits = model.generate(P, N, L, masks)
    logC = log_cost(N, masks, circuits)
    k = supports.size_of(masks)
    alpha = np.exp(logC / k)
    flat = circuits.reshape(len(masks), -1)

    if n_exact:      # compare with exact rational arithmetic
        for i in np.random.default_rng(0).choice(len(masks), min(n_exact, len(masks)), replace=False):
            assert math.isclose(float(exact_cost(N, masks[i], circuits[i])), math.exp(logC[i]), rel_tol=1e-11)

    with open(folder / "predictions.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["mask", "k", "set", "C", "alpha", "n_swap", "n_iswap", "gates"])
        for i in range(len(masks)):
            w.writerow([masks[i], k[i], label[i], repr(float(np.exp(logC[i]))), repr(float(alpha[i])),
                        (flat[i] == 2).sum(), (flat[i] == 3).sum(), "".join(map(str, flat[i]))])
    return {(s, int(size)): float(alpha[(label == s) & (k == size)].mean())
            for s in ("train", "validation", "cross") for size in np.unique(k[label == s])}


def main():
    ap = argparse.ArgumentParser(description="Evaluate trained models and build Fig3_by_k.csv.")
    ap.add_argument("--models", type=Path, default=HERE / "Data", help="folder with N9_L4/ and N15_L6/")
    ap.add_argument("--exact", type=int, default=0, metavar="M", help="check M circuits per model with exact fractions")
    a = ap.parse_args()

    rows = []
    sizes = sorted(tuple(int(s[1:]) for s in f.name.split("_")) for f in a.models.glob("N*_L*"))
    for N, L in sizes:
        size_folder = a.models / ("N%d_L%d" % (N, L))
        # per_model[parity] = list over the models of {(set, k): mean alpha}
        per_model = {"odd": [], "even": []}
        for folder in sorted(size_folder.glob("*_*")):
            if not (folder / "best.npz").exists():
                continue
            parity = folder.name.split("_")[0]
            per_model[parity].append(predict(folder, N, L, parity, a.exact))
            print("N=%d  %-8s  %d supports predicted" % (N, folder.name, 2 ** N - N - 2), flush=True)
        if min(len(v) for v in per_model.values()) < 2:
            print("N=%d: at least two models of each parity are needed for Fig3_by_k.csv; skipped" % N)
            continue
        for k in range(2, N):
            same = "even" if k % 2 == 0 else "odd"
            row = dict(N=N, L=L, k=k, same_parity=same, n_models=len(per_model[same]))
            for name, parity, key in (("same_train", same, "train"), ("same_validation", same, "validation"),
                                      ("cross", supports.other(same), "cross")):
                values = [m[(key, k)] for m in per_model[parity]]
                row[name + "_mean"], row[name + "_sd"] = mean(values), stdev(values)
            rows.append(row)
    if rows:
        with open(a.models / "Fig3_by_k.csv", "w", newline="") as f:
            w = csv.DictWriter(f, rows[0])
            w.writeheader()
            w.writerows(rows)
        print("wrote", a.models / "Fig3_by_k.csv")


if __name__ == "__main__":
    main()
