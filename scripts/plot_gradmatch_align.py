import argparse
import csv
import glob

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load_curve(path):
    with open(path) as f:
        rows = [r for r in csv.reader(f)][1:]
    return np.array([int(float(r[0])) for r in rows]), np.array([float(r[1]) for r in rows])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csvs", nargs="+", required=True, help="CSV paths or a quoted glob pattern")
    p.add_argument("--flips", default="0/10", help="flip tally shown in the figure")
    p.add_argument("--out", default="gradmatch_dc_alignment")
    p.add_argument("--smooth", type=int, default=5, help="rolling-mean window of the mean curve (0 = off)")
    a = p.parse_args()
    files = []
    for c in a.csvs:
        files += sorted(glob.glob(c)) if any(ch in c for ch in "*?[") else [c]
    if not files:
        raise SystemExit("no CSVs matched")
    curves = [load_curve(f) for f in files]

    fig, ax = plt.subplots(figsize=(6.6, 4.1))
    for (xs, ys), f in zip(curves, files):
        label = f.split("idx")[-1].split("_")[0].split(".")[0] if "idx" in f else f
        ax.plot(xs, ys, lw=1, alpha=0.4, label=f"idx {label}")
    n = min(len(ys) for _, ys in curves)                      # truncate to the shortest curve
    mean = np.stack([ys[:n] for _, ys in curves]).mean(0)
    xs = curves[0][0][:n]
    k = a.smooth
    if k > 1 and n >= k:
        ax.plot(xs[k - 1:], np.convolve(mean, np.ones(k) / k, mode="valid"), color="#d62728", lw=2.6,
                label="mean (trend)")
    else:
        ax.plot(xs, mean, color="#d62728", lw=2.6, label="mean")
    ax.axhline(0, ls=":", color="gray", lw=1)
    ax.set_xlabel("outer step")
    ax.set_ylabel(r"gradient alignment  $\cos(g_{\mathrm{poison}},\,g_{\mathrm{target}})$")
    ax.grid(alpha=0.3)
    ax.text(0.02, 0.97, f"DC victim: {a.flips} targets flipped\nmean margin shift $\\approx$ 0",
            transform=ax.transAxes, va="top", ha="left", fontsize=10, bbox=dict(boxstyle="round", fc="white", ec="0.7"))
    ax.legend(loc="lower right", fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(a.out + ".png", dpi=200)
    fig.savefig(a.out + ".pdf")
    print(f"saved {a.out}.png / {a.out}.pdf ({len(files)} curves)")


if __name__ == "__main__":
    main()
