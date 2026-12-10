import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

PF, DP, DP_FLIP = "#7f7f7f", "#2a78d6", "#1baf7a"
S = 1000.0                                                    # margins shown in units of 1e-3


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--json", required=True)
    p.add_argument("--out", default="diffpoison_vs_frogs")
    a = p.parse_args()
    with open(a.json) as f:
        rows = [r for r in json.load(f) if r["eligible"]]
    # (idx, Poison Frogs gap, DiffPoison gap, DiffPoison flipped), most negative DiffPoison on top
    rows = sorted(((r["idx"], r["poison_frogs"][2], r["diffpoison"][2], r["diffpoison"][3]) for r in rows),
                  key=lambda r: r[2])

    vals = [r[1] * S for r in rows] + [r[2] * S for r in rows]
    xlo, xhi = min(vals) - 1.2, max(vals) + 1.2
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    ax.axvspan(xlo, 0, color=DP_FLIP, alpha=0.06, lw=0)      # flipped region
    ax.axvline(0, color="0.4", lw=1.2, ls="--", zorder=1)
    for i, (idx, pf, dp, flip) in enumerate(rows):
        y = len(rows) - 1 - i
        ax.plot([pf * S, dp * S], [y, y], color="0.7", lw=2, zorder=2)
        ax.scatter([pf * S], [y], s=42, color=PF, zorder=3)
        ax.scatter([dp * S], [y], s=70, color=DP_FLIP if flip else DP, edgecolor="white", linewidth=1.2, zorder=4)

    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in reversed(rows)], fontsize=9)
    ax.set_ylim(-0.6, len(rows) - 0.15)
    ax.set_xlim(xlo, xhi)
    ax.annotate("flip line", xy=(0, len(rows) - 0.35), ha="center", va="bottom", fontsize=8, color="0.4")
    ax.set_xlabel(r"Margin: $s_{\mathrm{target}} - s_{\mathrm{true}}$  ($\times10^{-3}$)", fontsize=10)
    ax.set_ylabel("test image", fontsize=10)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(handles=[
        Line2D([0], [0], marker="o", color="w", markerfacecolor=PF, markersize=7, label="Poison Frogs"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=DP, markersize=8, label="DiffPoison"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=DP_FLIP, markersize=8, label="DiffPoison Flipped"),
    ], loc="lower left", fontsize=8, frameon=False)
    ax.set_title("DiffPoison vs Poison Frogs", fontsize=11, pad=14)
    fig.tight_layout()
    fig.savefig(a.out + ".pdf", bbox_inches="tight")
    fig.savefig(a.out + ".png", dpi=200, bbox_inches="tight")
    print(f"saved {a.out}.pdf / {a.out}.png")


if __name__ == "__main__":
    main()
