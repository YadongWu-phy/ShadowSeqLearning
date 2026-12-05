import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
YLIM = (1.97, 2.90)
BAND = (2.0, 2.28)
BLUE, RED = "#1f3a93", "#c0283c"
FONTSIZE = 13
# label, parity of k (0 even, 1 odd), columns, colour, line style, marker
CURVES = [(r"$\overline{\alpha}_{E\!-\!E}$", 0, "same", BLUE, "-", "o"),
          (r"$\overline{\alpha}_{E\!-\!O}$", 1, "cross", BLUE, "--", "s"),
          (r"$\overline{\alpha}_{O\!-\!O}$", 1, "same", RED, "-", "D"),
          (r"$\overline{\alpha}_{O\!-\!E}$", 0, "cross", RED, "--", "^")]


def main():
    ap = argparse.ArgumentParser(description="Plot Fig. 3.")
    ap.add_argument("--data", type=Path, default=HERE / "Data" / "Fig3_by_k.csv")
    ap.add_argument("--same", choices=("train", "validation"), default="train")
    ap.add_argument("--name", default="Fig3")
    a = ap.parse_args()

    panels = {}                                   # N -> rows
    with open(a.data) as f:
        for r in csv.DictReader(f):
            panels.setdefault(int(r["N"]), []).append(r)

    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
                         "mathtext.fontset": "stix", "font.size": FONTSIZE, "axes.linewidth": 0.9, "pdf.fonttype": 42,
                         "axes.labelsize": FONTSIZE + 1})
    fig, axes = plt.subplots(1, len(panels), figsize=(3.9 * len(panels), 3.9), squeeze=False)
    columns = {"same": "same_" + a.same, "cross": "cross"}
    for i, (ax, N) in enumerate(zip(axes[0], sorted(panels))):
        rows = panels[N]
        ks = sorted(int(r["k"]) for r in rows)
        ax.axhspan(*BAND, color="0.85", lw=0, zorder=0)
        for label, parity, family, colour, ls, marker in CURVES:
            sel = sorted((r for r in rows if int(r["k"]) % 2 == parity), key=lambda r: int(r["k"]))
            ax.errorbar([int(r["k"]) for r in sel], [float(r[columns[family] + "_mean"]) for r in sel],
                        yerr=[float(r[columns[family] + "_sd"]) for r in sel], color=colour, ls=ls, lw=1.6,
                        marker=marker, ms=6.5, capsize=2.5, capthick=1.4, elinewidth=1.6, label=label, zorder=3)
        ax.set_xlim(ks[0] - 0.4, ks[-1] + 0.4)
        ax.set_xticks(ks if len(ks) <= 9 else [k for k in ks if k % 2 == 0])
        ax.set_xlabel(r"$k$")
        ax.set_ylim(*YLIM)
        ax.grid(True, color="0.85", lw=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(direction="in", top=True, right=True, length=4)
        ax.text(-0.2, 1.03, "(%s)" % "abcdef"[i], transform=ax.transAxes, fontsize=FONTSIZE + 1)
        ax.text(0.5, 1.03, r"$N=%d,\ L=%s$" % (N, rows[0]["L"]), transform=ax.transAxes, ha="center")
        ax.legend(frameon=False, loc="upper right", handlelength=2.6, fontsize=FONTSIZE)
    fig.subplots_adjust(wspace=0.32)
    for ext in ("pdf", "png"):
        fig.savefig(HERE / (a.name + "." + ext), dpi=300, bbox_inches="tight")
        print("wrote", HERE / (a.name + "." + ext))


if __name__ == "__main__":
    main()
