import argparse
import csv
import math
from pathlib import Path

import numpy as np

import model
from shadow_cost import exact_cost, log_cost

HERE = Path(__file__).resolve().parent
N, L = 9, 4
T, G = 2 * L, (N - 1) // 2
NAMES = ("I", "SWAP", "iSWAP")
# logical operator -> occupied qubits
LOGICAL = {"Z_1": (1, 3), "Z_2": (1, 5), "Z_3": (1, 2),
           "X_1": (1, 2, 5, 6), "X_2": (1, 2, 3, 4), "X_3": (1, 3, 5, 7)}

# Gates that are set to identity: the last gate of the sublayers 2, 4, 6, 8, which is on the bond (8,9).
IDLE = np.zeros((T, G), bool)
IDLE[1::2, -1] = True


def main():
    ap = argparse.ArgumentParser(description="Predict circuits for the logical operators of the [[8,3,2]] color code.")
    ap.add_argument("--models", type=Path, default=HERE / "Data", help="folder with N9_L4/")
    ap.add_argument("--seed", type=int, default=17, help="model whose circuits are printed")
    a = ap.parse_args()

    masks = np.array([sum(1 << (q - 1) for q in sites) for sites in LOGICAL.values()])
    k = np.array([len(sites) for sites in LOGICAL.values()])
    folders = [f for f in (a.models / "N9_L4").glob("odd_*") if (f / "best.npz").exists()]
    rows = []
    for folder in sorted(folders, key=lambda f: int(f.name.split("_")[1])):
        seed = int(folder.name.split("_")[1])
        circuits = model.generate(model.load(folder / "best.npz"), N, L, masks, identity=IDLE)
        C = np.exp(log_cost(N, masks, circuits))
        for i, (name, sites) in enumerate(LOGICAL.items()):
            # check with exact fractions; qubit 9 is empty and idle, so this is the cost on eight qubits
            assert math.isclose(float(exact_cost(8, masks[i], circuits[i])), C[i], rel_tol=1e-12)
            rc = 2 ** k[i] + 1
            rows.append(dict(seed=seed, operator=name, sites="".join(map(str, sites)), mask=masks[i], k=k[i],
                             C=repr(float(C[i])), alpha=repr(float(C[i] ** (1 / k[i]))),
                             C_RC=rc, alpha_RC=repr(float(rc ** (1 / k[i]))), below_RC=int(C[i] < rc),
                             n_swap=(circuits[i] == 2).sum(), n_iswap=(circuits[i] == 3).sum(),
                             gates="".join(map(str, circuits[i].ravel()))))
    with open(a.models / "color_code.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)
    print("wrote", a.models / "color_code.csv")

    print("\nalpha for each model (* : below the random Clifford circuit)")
    print("seed  " + "  ".join("%-7s" % name for name in LOGICAL) + "  below RC")
    for seed in sorted({r["seed"] for r in rows}):
        mine = [r for r in rows if r["seed"] == seed]
        print("%4d  " % seed + "  ".join("%.3f%s " % (float(r["alpha"]), "*" if r["below_RC"] else " ") for r in mine)
              + "  %d of 6" % sum(r["below_RC"] for r in mine))
    print("random Clifford circuit: alpha = %.3f for k=2 and %.3f for k=4" % (5 ** 0.5, 17 ** 0.25))

    print("\ncircuits of the model with seed %d" % a.seed)
    for r in rows:
        if r["seed"] != a.seed:
            continue
        print("%s, qubits %s: C = %.4f, alpha = %.3f, %d SWAP, %d iSWAP"
              % (r["operator"], ",".join(r["sites"]), float(r["C"]), float(r["alpha"]), r["n_swap"], r["n_iswap"]))
        for t in range(T):
            gates = ["%s(%d,%d)" % (NAMES[int(r["gates"][G * t + j]) - 1], 2 * j + t % 2 + 1, 2 * j + t % 2 + 2)
                     for j in range(G) if r["gates"][G * t + j] != "1"]
            if gates:
                print("    sublayer %d: %s" % (t + 1, ", ".join(gates)))


if __name__ == "__main__":
    main()
