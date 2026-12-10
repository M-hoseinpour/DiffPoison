import argparse
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from attacks.dc.common import DATA_MAX, DATA_MIN, SIGMA_DATA, mix
from attacks.dc.diffpoison import DEV, add_args, gate_image, proximity_bases, setup
from attacks.dc.evaluation import _majority, _vote, train_victim
from attacks.dc.multilayer_collision import craft_multilayer

GROUPS = ["poison", "base", "xstar", "rand_tgt", "rand_true"]


@torch.no_grad()
def g_gap(net, z, sigmas, target, y_true, n_noise, n_classes, seed):
    """S_target(z) - S_true(z) on one shared noise draw (scores of the two classes only)."""
    n_sig, shape = len(sigmas), tuple(z.shape[1:])
    gen = torch.Generator(device=DEV).manual_seed(seed)
    w = (sigmas.square() + SIGMA_DATA ** 2) / (sigmas * SIGMA_DATA).square()
    noise = torch.randn((n_noise, n_sig) + shape, generator=gen, device=DEV, dtype=z.dtype)
    noisy = (z.view(1, 1, *shape) + noise * sigmas.view(1, n_sig, 1, 1, 1)).reshape(n_noise * n_sig, *shape)
    sig_batch = sigmas.view(1, n_sig).expand(n_noise, n_sig).reshape(-1)
    score = {}
    for c in (target, y_true):
        labels = torch.zeros(len(noisy), n_classes, device=DEV, dtype=z.dtype)
        labels[:, c] = 1.0
        mse = (net(noisy, sig_batch, labels) - z.expand(len(noisy), *shape)).square().flatten(1).mean(1)
        score[c] = float((w * mse.view(n_noise, n_sig).mean(0)).mean())
    return score[target] - score[y_true]


def mean_delta_g(clean, pois, imgs, sigmas, target, y_true, n_noise, n_classes, seed):
    vals = [g_gap(pois, z.unsqueeze(0), sigmas, target, y_true, n_noise, n_classes, seed)
            - g_gap(clean, z.unsqueeze(0), sigmas, target, y_true, n_noise, n_classes, seed) for z in imgs]
    return float(np.mean(vals))


def main():
    p = add_args(argparse.ArgumentParser())
    p.add_argument("--n-probe", type=int, default=16, help="probe images per group")
    p.add_argument("--out", default=None)
    p.set_defaults(dc_base=256, idxs=None, num_images=3, k_target=1000, eps=8.0,
                   probe_sigmas=[0.1, 0.25, 0.5, 0.75, 1.0, 1.5], eval_seeds=[0, 1, 2])
    a = p.parse_args()
    if a.idxs:                                                # explicit --idxs win over --num-images
        a.num_images = 0
    model, base_ds, test, sigmas, args, n_classes = setup(a)
    out = a.out or f"poison_locality_b{a.dc_base}"
    print(f"Poison locality: eps={a.eps:g} k={a.k_target} n_probe={a.n_probe} images={a.idxs}", flush=True)

    agg = {g: [] for g in GROUPS}
    for idx in a.idxs:
        gated = gate_image(model, test, idx, sigmas, args, a, n_classes)
        if gated is None:
            continue
        x_star, y_true, target = gated
        pidx, _ = proximity_bases(model, base_ds, x_star, target, idx, a, n_classes)
        delta = craft_multilayer(model, base_ds, x_star, target, args, n_classes, pidx,
                                 a.enc_layers, a.probe_sigmas, weighted=True).to(DEV)

        # probe images
        rng = np.random.default_rng(mix(101, idx))
        pj = rng.choice(len(pidx), size=min(a.n_probe, len(pidx)), replace=False)
        bases = [base_ds[int(pidx[j])][0].to(DEV) for j in pj]
        poisons = [(b + delta[int(j)]).clamp(DATA_MIN, DATA_MAX) for b, j in zip(bases, pj)]
        in_poison = set(pidx.tolist())
        tgt_pool = [i for i in range(len(base_ds)) if int(base_ds[i][1]) == target and i not in in_poison]
        true_pool = [i for i in range(len(base_ds)) if int(base_ds[i][1]) == y_true]
        rt = rng.choice(len(tgt_pool), size=min(a.n_probe, len(tgt_pool)), replace=False)
        ru = rng.choice(len(true_pool), size=min(a.n_probe, len(true_pool)), replace=False)
        probes = {"poison": poisons, "base": bases, "xstar": [x_star[0]],
                  "rand_tgt": [base_ds[tgt_pool[int(j)]][0].to(DEV) for j in rt],
                  "rand_true": [base_ds[true_pool[int(j)]][0].to(DEV) for j in ru]}

        per = {g: [] for g in GROUPS}
        for vs in a.victim_seeds:
            clean = train_victim(model, base_ds, None, None, False, vs, args, n_classes)
            if _majority(_vote(clean, x_star, sigmas, args, n_classes, a.eval_seeds)) != y_true:
                continue
            pois = train_victim(model, base_ds, pidx, delta, True, vs, args, n_classes)
            for es in a.eval_seeds:
                for g in GROUPS:
                    per[g].append(mean_delta_g(clean, pois, probes[g], sigmas, target, y_true,
                                               a.n_noise, n_classes, mix(vs, es)))
            del clean, pois
            if DEV == "cuda":
                torch.cuda.empty_cache()
        if not per["poison"]:
            print(f"  idx={idx:5d}  ineligible (clean victim misclassifies x*)", flush=True)
            continue

        means = {g: float(np.mean(per[g])) for g in GROUPS}
        for g in GROUPS:
            agg[g].append(means[g])
        rho = means["xstar"] / means["poison"] if abs(means["poison"]) > 1e-9 else float("nan")
        print(f"  idx={idx:5d} tgt={target} | " + " ".join(f"{g}={means[g]:+.5f}" for g in GROUPS)
              + f" | rho={rho:+.3f}", flush=True)

    if not agg["poison"]:
        print("no eligible images")
        return
    M = {g: float(np.mean(agg[g])) for g in GROUPS}
    rho = M["xstar"] / M["poison"] if abs(M["poison"]) > 1e-9 else float("nan")
    floor = abs(M["rand_true"])
    print(f"\nPoison locality (eps={a.eps:g}, images={len(agg['poison'])})")
    for g in GROUPS:
        print(f"  mean Delta g [{g:9s}] = {M[g]:+.5f}")
    print(f"  rho = Delta g(x*) / Delta g(poison) = {rho:+.3f}   noise floor |rand_true| = {floor:.5f}")

    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    for i, g in enumerate(GROUPS):
        ax.scatter([i] * len(agg[g]), agg[g], color="tab:blue", alpha=0.6, zorder=3)
        ax.bar(i, M[g], color="tab:gray", alpha=0.35, width=0.6, zorder=1)
    ax.axhline(0, color="k", lw=0.8)
    ax.axhline(-floor, color="tab:green", ls=":", alpha=0.7, label="noise floor (+/- |rand_true|)")
    ax.axhline(floor, color="tab:green", ls=":", alpha=0.7)
    ax.set_xticks(range(len(GROUPS)))
    ax.set_xticklabels(GROUPS)
    ax.set_ylabel(r"$\Delta g$  (< 0 = toward the target)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{out}.png", dpi=140)
    with open(f"{out}.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["group", "mean_delta_g", "per_image_values"])
        for g in GROUPS:
            wr.writerow([g, M[g]] + agg[g])
    print(f"wrote {out}.csv and {out}.png")


if __name__ == "__main__":
    main()
