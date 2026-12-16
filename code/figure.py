"""Figure 1 of the paper (paper/frontiers.pdf), drawn from the closed forms; no optimization.

Panel A: the bound D_K = (1-t)(K-1)/(n+K-2) of Theorem 2 for t = 0.4 and K = 2, 10, 50,
         against the number of experiments n = 3..60 (attained for these values, t(n+K-1) >= 1).
Panel B: n = 5. Passive delivery, n*V_p = 1/sigma_4(r) (Proposition 9), and strategic
         delivery, n*V_s = 1/(2T) (Theorem 10 with the closed form of Proposition 11), against r.
         At r = 1/2 the open marker is the limit from the left (2/11), the filled marker the value (4/23);
         the inset enlarges the region 0.44 <= r <= 0.56.
Writes paper/frontiers.pdf and results/figure.out.
"""
import sys
from fractions import Fraction as F
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cycle_distances import chain_value_closed, sigma  # noqa: E402

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent / "paper"
RESULTS = HERE.parent / "results"


def main():
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "font.family": "serif"})
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.8), layout="constrained")
    t = 0.4
    n = np.arange(3, 61)
    for K, style in ((2, "-"), (10, "--"), (50, ":")):
        axes[0].plot(n, (1 - t) * (K - 1) / (n + K - 2), style, color="black", lw=1.5, label=f"K = {K}")
    axes[0].set(xlabel="Number of experiments n", ylabel="Bound $D_K$", ylim=(0, 0.62), xlim=(0, 61))
    axes[0].set_title("A. Bounded local priors, t = 0.4", loc="left", fontsize=9)
    axes[0].legend(frameon=False, fontsize=8)

    n5 = 5
    r = np.linspace(0.01, 0.99, 197)
    axes[1].plot(r, [1 / sigma(n5 - 1, x) for x in r], "--", color="0.45", lw=1.5, label="Passive delivery")
    left = [x for x in np.linspace(0.01, 0.5, 200)[:-1]]
    right = list(np.linspace(0.5, 0.99, 120))
    for j, part in enumerate((left, right)):
        vals = [float(1 / (2 * chain_value_closed(n5, F(x).limit_denominator(10 ** 9)))) for x in part]
        axes[1].plot(part, vals, "-", color="black", lw=1.5, label="Strategic delivery" if j == 0 else None)
    lim_left, at_half = 1 / (2 * chain_value_closed(n5, F(1, 2) - F(1, 10 ** 12))), 1 / (2 * chain_value_closed(n5, F(1, 2)))
    axes[1].scatter([0.5], [float(lim_left)], facecolor="white", edgecolor="black", s=22, zorder=5, linewidths=1.2)
    axes[1].scatter([0.5], [float(at_half)], color="black", s=22, zorder=5)
    ins = axes[1].inset_axes([0.62, 0.53, 0.34, 0.25])         # enlarged view around r = 1/2
    for part in (left[-60:], right[:25]):
        vals = [float(1 / (2 * chain_value_closed(n5, F(x).limit_denominator(10 ** 9)))) for x in part]
        ins.plot(part, vals, "-", color="black", lw=1.2)
    ins.scatter([0.5], [float(lim_left)], facecolor="white", edgecolor="black", s=16, zorder=5, linewidths=1)
    ins.scatter([0.5], [float(at_half)], color="black", s=16, zorder=5)
    ins.set_xlim(0.44, 0.56); ins.set_ylim(0.16, 0.20)
    ins.set_xticks([0.45, 0.5, 0.55]); ins.set_yticks([0.17, 0.18, 0.19])
    ins.tick_params(labelsize=6.5)
    for side in ("top", "right"):
        ins.spines[side].set_visible(True)
    axes[1].set(xlabel="Payoff ratio r", ylabel="Normalized distance", ylim=(0, 1.03), xlim=(0, 1))
    axes[1].set_title("B. Cycle of offers, n = 5", loc="left", fontsize=9)
    axes[1].legend(frameon=False, fontsize=8, loc="upper right")
    PAPER.mkdir(exist_ok=True)
    fig.savefig(PAPER / "frontiers.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)
    RESULTS.mkdir(exist_ok=True)
    text = ("Figure 1 written to paper/frontiers.pdf.\n"
            f"Panel B, r = 1/2: left limit {float(lim_left):.6f} (2/11 = {2 / 11:.6f}), "
            f"value {float(at_half):.6f} (4/23 = {4 / 23:.6f}).\n")
    (RESULTS / "figure.out").write_text(text)
    sys.stdout.write(text)


if __name__ == "__main__":
    main()
