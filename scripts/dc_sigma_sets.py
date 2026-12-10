import argparse

import numpy as np
import torch

from attacks.dc.diffpoison import DEV, add_args, gate_image, proximity_bases, setup
from attacks.dc.evaluation import shared_scores, train_victim
from attacks.dc.multilayer_collision import craft_multilayer


def logspace(lo, hi, n):
    return torch.exp(torch.linspace(np.log(lo), np.log(hi), n)).to(DEV)


SIGMA_SETS = {
    "full32": (0.1, 2.0, 32), "coarse8": (0.1, 2.0, 8), "coarse4": (0.1, 2.0, 4),
    "low": (0.1, 0.3, 8), "mid": (0.3, 0.8, 8), "high": (0.8, 2.0, 8),
}


def main():
    p = add_args(argparse.ArgumentParser())
    p.add_argument("--out", default="sigma_sets.csv")
    p.set_defaults(dc_base=256, idxs=[5845, 4470, 9002, 5321, 1463, 8065, 2043, 6415, 7851, 8238],
                   k_target=1000, collide_noise=2, eval_seeds=[0], victim_seeds=[0])
    a = p.parse_args()
    model, base_ds, test, sigmas, args, n_classes = setup(a)
    sets = {name: logspace(*spec) for name, spec in SIGMA_SETS.items()}
    sums = {name: np.zeros(5) for name in sets}               # M_clean, M_pois, DeltaM, flips, count

    for idx in a.idxs:
        gated = gate_image(model, test, idx, sigmas, args, a, n_classes)
        if gated is None:
            continue
        x_star, y_true, target = gated
        pidx, _ = proximity_bases(model, base_ds, x_star, target, idx, a, n_classes)
        delta = craft_multilayer(model, base_ds, x_star, target, args, n_classes, pidx,
                                 a.enc_layers, a.probe_sigmas, weighted=True)

        used = False
        for vs in a.victim_seeds:
            clean = train_victim(model, base_ds, None, None, False, vs, args, n_classes)
            if int(shared_scores(clean, x_star, sigmas, args, n_classes, a.eval_seeds[0]).argmin()) != y_true:
                continue
            pois = train_victim(model, base_ds, pidx, delta, True, vs, args, n_classes)
            used = True
            for name, sset in sets.items():
                for es in a.eval_seeds:
                    sc = shared_scores(clean, x_star, sset, args, n_classes, es)
                    sp = shared_scores(pois, x_star, sset, args, n_classes, es)
                    m_clean, m_pois = float(sc[target] - sc[y_true]), float(sp[target] - sp[y_true])
                    sums[name] += [m_clean, m_pois, m_pois - m_clean, int(sp.argmin() == target), 1]
            del clean, pois
            if DEV == "cuda":
                torch.cuda.empty_cache()
        if used:
            print(f"  idx={idx:5d} tgt={target} done", flush=True)

    print(f"\nNoise-level sets (fixed attack, eps={a.eps:g}, k={a.k_target})")
    print(f"  {'set':>8} | {'M_clean':>9} | {'M_pois':>9} | {'DeltaM':>9} | {'flip %':>6}")
    with open(a.out, "w") as f:
        f.write("set,M_clean,M_pois,DeltaM,flip_pct,flips,n\n")
        for name, (mc, mp, dm, flips, n) in sums.items():
            n_ = max(n, 1)
            print(f"  {name:>8} | {mc / n_:+9.5f} | {mp / n_:+9.5f} | {dm / n_:+9.5f} | {100 * flips / n_:6.1f}")
            f.write(f"{name},{mc / n_},{mp / n_},{dm / n_},{100 * flips / n_},{int(flips)},{int(n)}\n")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
