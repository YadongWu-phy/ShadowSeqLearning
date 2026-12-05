import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
BLUE, ORANGE = "#1f3a93", "#c96c38"
GROUPS = [("odd_to_even", r"O$\,\to\,$E"), ("even_to_odd", r"E$\,\to\,$O")]
WIDTH = 0.36                   # width of one bar
HEADROOM = 1.5                 # upper end of the axis = HEADROOM * highest bar
FONTSIZE = 12


def main():
    ap = argparse.ArgumentParser(description="Plot the comparison with simulated annealing.")
    ap.add_argument("--data", type=Path, default=HERE / "Data" / "SA" / "SA_summary.csv")
    ap.add_argument("--name", default="SA_N9_N15")
    a = ap.parse_args()

    panels = {}                                   # N -> {direction: row}
    with open(a.data) as f:
        for r in csv.DictReader(f):
            panels.setdefault(int(r["N"]), {})[r["direction"]] = r

    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
                         "mathtext.fontset": "stix", "font.size": FONTSIZE, "axes.labelsize": FONTSIZE + 1,
                         "pdf.fonttype": 42, "axes.linewidth": 0.9})
    fig, axes = plt.subplots(1, len(panels), figsize=(3.6 * len(panels), 3.5), squeeze=False)
    for i, (ax, N) in enumerate(zip(axes[0], sorted(panels))):
        rows = [panels[N][d] for d, _ in GROUPS]
        top = 0
        for column, shift, colour, label in (("rnn", -WIDTH / 2, BLUE, "RNN"), ("sa", WIDTH / 2, ORANGE, "SA")):
            y = [float(r[column + "_mean"]) / 1e6 for r in rows]
            e = [float(r[column + "_sd"]) / 1e6 for r in rows]
            x = [j + shift for j in range(len(rows))]
            ax.bar(x, y, WIDTH, yerr=e, color=colour, label=label, zorder=3,
                   error_kw={"ecolor": "#222222", "elinewidth": 1.0, "capsize": 2.5})
            top = max(top, max(yi + ei for yi, ei in zip(y, e)))
            for xi, yi, ei, r in zip(x, y, e, rows):
                text = "%.2f" % yi
                if column == "sa":                # first line: SA hit rate
                    text = "({:.1%})\n".format(float(r["sa_hit_rate"])) + text
                ax.annotate(text, (xi, yi + ei), xytext=(0, 2.5), textcoords="offset points",
                            ha="center", va="bottom", fontsize=FONTSIZE - 2, linespacing=1.15)
        ax.set_ylim(0, HEADROOM * top)
        ax.set_xlim(-0.5, len(rows) - 0.5)
        ax.set_xticks(range(len(rows)))
        ax.set_xticklabels([label for _, label in GROUPS])
        ax.tick_params(direction="in", top=True, right=True, length=4)
        ax.text(-0.2, 1.03, "(%s)" % "abcdef"[i], transform=ax.transAxes, fontsize=FONTSIZE + 1)
        ax.text(0.5, 1.03, r"$N=%d,\ L=%s$" % (N, rows[0]["L"]), transform=ax.transAxes, ha="center")
        ax.set_ylabel(r"Evaluations ($10^6$)")
        if i == 0:
            ax.legend(frameon=False, loc="upper right", handlelength=1.8)
    fig.subplots_adjust(wspace=0.30)
    for ext in ("pdf", "png"):
        fig.savefig(HERE / (a.name + "." + ext), dpi=300, bbox_inches="tight")
        print("wrote", HERE / (a.name + "." + ext))


if __name__ == "__main__":
    main()
