import argparse
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from attacks.dc.diffpoison import DEV, add_args, gate_image, proximity_bases, setup
from attacks.dc.evaluation import _majority, _vote, train_victim
from attacks.dc.multilayer_collision import craft_multilayer
from scripts.dc_push_cushion import gap_and_spread


def main():
    p = add_args(argparse.ArgumentParser())
    p.add_argument("--eot-list", type=int, nargs="+", default=[1, 4, 16], help="attacker EOT values to sweep")
    p.add_argument("--out", default=None)
    p.set_defaults(dc_base=256, idxs=[2890, 9399], k_target=1000, eps=8.0,
                   probe_sigmas=[0.1, 0.25, 0.5, 0.75, 1.0, 1.5], eval_seeds=[0, 1, 2])
    a = p.parse_args()
    model, base_ds, test, sigmas, args, n_classes = setup(a)
    eots = sorted(set(a.eot_list))
    out = a.out or f"eot_b{a.dc_base}_nnoise{a.n_noise}"
    if not os.path.exists(f"{out}.csv"):
        with open(f"{out}.csv", "w", newline="") as f:
            csv.writer(f).writerow(["idx", "eot", "push_over_spread", "flip_rate", "cushion_over_spread"])
    print(f"EOT control: eps={a.eps:g} k={a.k_target} EOT={eots} eval n_noise={a.n_noise}", flush=True)

    push = {e: [] for e in eots}
    flips = {e: [0, 0] for e in eots}
    cushion = []
    for idx in a.idxs:
        gated = gate_image(model, test, idx, sigmas, args, a, n_classes)
        if gated is None:
            continue
        x_star, y_true, target = gated
        pidx, _ = proximity_bases(model, base_ds, x_star, target, idx, a, n_classes)
        deltas = {}
        for e in eots:                                        # the craft is seeded, so one per EOT value
            args.collide_noise = e
            deltas[e] = craft_multilayer(model, base_ds, x_star, target, args, n_classes, pidx,
                                         a.enc_layers, a.probe_sigmas, weighted=True).to(DEV)

        img_push = {e: [] for e in eots}
        img_flip = {e: [0, 0] for e in eots}
        img_cush = []
        for vs in a.victim_seeds:
            clean = train_victim(model, base_ds, None, None, False, vs, args, n_classes)
            if _majority(_vote(clean, x_star, sigmas, args, n_classes, a.eval_seeds)) != y_true:
                continue
            g_clean, sp = gap_and_spread(clean, x_star, sigmas, args, n_classes, target, y_true, a.eval_seeds)
            img_cush.append(g_clean / sp)
            for e in eots:
                pois = train_victim(model, base_ds, pidx, deltas[e], True, vs, args, n_classes)
                g_pois, _ = gap_and_spread(pois, x_star, sigmas, args, n_classes, target, y_true, a.eval_seeds)
                img_push[e].append((g_clean - g_pois) / sp)
                img_flip[e][0] += int(_majority(_vote(pois, x_star, sigmas, args, n_classes, a.eval_seeds)) == target)
                img_flip[e][1] += 1
                del pois
            del clean
            if DEV == "cuda":
                torch.cuda.empty_cache()
        if not img_cush:
            print(f"  idx={idx:5d}  ineligible (clean victim misclassifies x*)", flush=True)
            continue

        line = f"  idx={idx:5d} tgt={target} | cushion/spread={np.mean(img_cush):+.3f} |"
        with open(f"{out}.csv", "a", newline="") as f:
            for e in eots:
                pe, fr = float(np.mean(img_push[e])), img_flip[e][0] / img_flip[e][1]
                csv.writer(f).writerow([idx, e, pe, fr, float(np.mean(img_cush))])
                line += f" EOT{e}: push/spread={pe:+.3f} flip={fr * 100:.0f}% |"
                push[e] += img_push[e]
                flips[e][0] += img_flip[e][0]
                flips[e][1] += img_flip[e][1]
        cushion += img_cush
        print(line, flush=True)

    if not cushion:
        print("no eligible images")
        return
    C = float(np.mean(cushion))
    P = {e: float(np.mean(push[e])) for e in eots}
    F = {e: flips[e][0] / max(flips[e][1], 1) for e in eots}
    print(f"\nEOT control (eps={a.eps:g}, eval n_noise={a.n_noise}): cushion/spread = {C:+.3f}")
    for e in eots:
        print(f"  EOT={e:3d}  push/spread={P[e]:+.3f}  flip rate={F[e] * 100:4.0f}%"
              f"  ({'below' if P[e] < C else 'ABOVE'} the cushion)")

    fig, ax1 = plt.subplots(figsize=(7.0, 4.3))
    ax1.plot(eots, [P[e] for e in eots], "o-", color="tab:blue", lw=2, label="push/spread")
    ax1.axhline(C, color="tab:red", ls="--", lw=1.5, label="cushion/spread (flip threshold)")
    ax1.set_xscale("log", base=2)
    ax1.set_xlabel("attacker EOT (collision noise draws)")
    ax1.set_ylabel("push/spread", color="tab:blue")
    ax2 = ax1.twinx()
    ax2.plot(eots, [F[e] * 100 for e in eots], "s--", color="tab:green", lw=1.5, label="flip rate (%)")
    ax2.set_ylabel("flip rate (%)", color="tab:green")
    ax2.set_ylim(-3, 103)
    lines = ax1.get_lines()[:2] + ax2.get_lines()[:1]
    ax1.legend(lines, [ln.get_label() for ln in lines], fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(f"{out}.png", dpi=140)
    print(f"wrote {out}.csv and {out}.png")


if __name__ == "__main__":
    main()
