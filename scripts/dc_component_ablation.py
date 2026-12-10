import argparse

import numpy as np
import torch

from attacks.dc.diffpoison import add_args, gate_image, proximity_bases, setup
from attacks.dc.evaluation import attack_over_seeds, eligible_seeds
from attacks.dc.multilayer_collision import craft_multilayer

# variant -> (proximity bases, all encoder layers, all probe sigmas, decision weighting)
VARIANTS = {
    "full":         (True, True, True, True),
    "no_select":    (False, True, True, True),
    "single_layer": (True, False, True, True),
    "single_sigma": (True, True, False, True),
    "no_weight":    (True, True, True, False),
}


def main():
    p = add_args(argparse.ArgumentParser())
    p.add_argument("--variants", nargs="+", choices=list(VARIANTS), default=list(VARIANTS))
    p.add_argument("--single-sigma", type=float, default=1.0, help="noise level of the single_sigma variant")
    p.set_defaults(dc_base=256, idxs=[5845, 4470, 9002, 5321, 1463, 8065, 2043, 6415, 7851, 8238],
                   k_target=1000, collide_noise=2, eval_seeds=[0], victim_seeds=[0])
    a = p.parse_args()
    model, base_ds, test, sigmas, args, n_classes = setup(a)
    rng = np.random.default_rng(0)                            # random bases of the no_select variant

    print(f"DiffPoison component ablation: eps={a.eps:g} k={a.k_target} variants={a.variants}", flush=True)
    res = {v: {"flips": 0, "n": 0, "gaps": []} for v in a.variants}
    for idx in a.idxs:
        gated = gate_image(model, test, idx, sigmas, args, a, n_classes)
        if gated is None:
            continue
        x_star, y_true, target = gated
        elig = eligible_seeds(model, base_ds, x_star, y_true, sigmas, args, a, n_classes)
        if not elig:
            print(f"  idx={idx:5d}  ineligible (clean victim misclassifies x*)", flush=True)
            continue
        prox, cand = proximity_bases(model, base_ds, x_star, target, idx, a, n_classes)
        rand = torch.tensor([cand[i] for i in rng.choice(len(cand), size=len(prox), replace=False)])

        line = f"  idx={idx:5d} tgt={target}"
        for v in a.variants:
            use_prox, all_layers, all_sigmas, weighted = VARIANTS[v]
            pidx = prox if use_prox else rand
            layers = a.enc_layers if all_layers else a.enc_layers[-1:]
            probe = a.probe_sigmas if all_sigmas else [a.single_sigma]
            delta = craft_multilayer(model, base_ds, x_star, target, args, n_classes, pidx, layers, probe, weighted)
            hits, tot, gap = attack_over_seeds(model, base_ds, pidx, delta, x_star, target, y_true,
                                               sigmas, args, a, n_classes, elig)
            flip = hits * 2 > tot
            res[v]["flips"] += int(flip)
            res[v]["n"] += 1
            res[v]["gaps"].append(gap)
            line += f" | {v}: {'F' if flip else '-'} ({gap:+.4f})"
        print(line, flush=True)

    print(f"\nDiffPoison component ablation, CIFAR-10 (eps={a.eps:g}, k={a.k_target})")
    full_gap = np.mean(res["full"]["gaps"]) if "full" in res and res["full"]["gaps"] else float("nan")
    for v in a.variants:
        r = res[v]
        gap = np.mean(r["gaps"]) if r["gaps"] else float("nan")
        diff = "" if v == "full" else f"   vs full {gap - full_gap:+.4f} (> 0 = weaker)"
        print(f"  {v:13s} flips {r['flips']}/{r['n']}   mean gap {gap:+.5f}{diff}")


if __name__ == "__main__":
    main()
