import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

DC_C, RN_C = "#2a78d6", "#d1495b"
GRID = "0.88"


def load(path):
    with open(path) as f:
        d = json.load(f)
    rows = sorted(d["rows"], key=lambda r: r["rho"])
    asr = np.array([r["asr"] for r in rows])
    ci = np.array([r.get("asr_ci", [r["asr"], r["asr"]]) for r in rows])
    return {"rho": np.array([r["rho"] for r in rows]) * 100.0,   # percent
            "asr": asr, "acc": np.array([r["clean_acc"] for r in rows]),
            "yerr": np.vstack([np.clip(asr - ci[:, 0], 0, None), np.clip(ci[:, 1] - asr, 0, None)]),
            "base_asr": d.get("baseline", {}).get("asr")}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dc-json", required=True)
    p.add_argument("--rn-json", required=True)
    p.add_argument("--out", default="backdoor_dc_vs_rn")
    a = p.parse_args()
    dc, rn = load(a.dc_json), load(a.rn_json)
    models = [(rn, RN_C, "ResNet"), (dc, DC_C, "Diffusion classifier")]

    # evenly spaced categorical x axis (0.5 / 1 / 5 / 10 %)
    rates = sorted(set(dc["rho"].tolist()) | set(rn["rho"].tolist()))
    xpos = {r: i for i, r in enumerate(rates)}

    fig, (axA, axB) = plt.subplots(2, 1, figsize=(6.6, 5.6), sharex=True, gridspec_kw={"height_ratios": [2.4, 1]})
    for m, c, label in models:
        axA.errorbar([xpos[r] for r in m["rho"]], m["asr"], yerr=m["yerr"], color=c, lw=2, marker="o", ms=7,
                     capsize=3, elinewidth=1.2, label=label, zorder=3)
        if m["base_asr"] is not None:
            axA.axhline(m["base_asr"], color=c, ls=":", lw=1.2, alpha=0.7, zorder=1)
        axB.plot([xpos[r] for r in m["rho"]], m["acc"], color=c, lw=2, marker="s", ms=6, label=label, zorder=3)
    axA.axhline(0, color="0.6", lw=0.8)
    axA.set_ylim(-0.03, 1.03)
    axA.set_ylabel("Attack success rate", fontsize=10)
    handles, labels = axA.get_legend_handles_labels()
    handles.append(Line2D([0], [0], color="0.5", ls=":", lw=1.2))
    labels.append("clean-model baseline")
    axA.legend(handles, labels, loc="center right", bbox_to_anchor=(1.0, 0.66), fontsize=9, frameon=False)
    axB.set_ylim(0.80, 1.0)
    axB.set_ylabel("Clean accuracy", fontsize=10)
    axB.set_xlabel("Poison rate (fraction of training set)", fontsize=10)
    axB.set_xticks(range(len(rates)))
    axB.set_xticklabels([f"{r:g}%" for r in rates])
    for ax in (axA, axB):
        ax.grid(axis="y", color=GRID, lw=0.8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(a.out + ".pdf", bbox_inches="tight")
    fig.savefig(a.out + ".png", dpi=200, bbox_inches="tight")
    print(f"saved {a.out}.pdf / {a.out}.png")


if __name__ == "__main__":
    main()
