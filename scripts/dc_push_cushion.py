import argparse

import numpy as np
import torch

from attacks.dc.diffpoison import DEV, add_args, gate_image, proximity_bases, setup
from attacks.dc.evaluation import _majority, _vote, shared_scores, train_victim
from attacks.dc.multilayer_collision import craft_multilayer


def gap_and_spread(net, x_star, sigmas, args, n_classes, target, y_true, eval_seeds):
    """Mean over eval seeds of S_target - S_true and of the std over class scores."""
    gaps, spreads = [], []
    for s in eval_seeds:
        S = shared_scores(net, x_star, sigmas, args, n_classes, s)
        gaps.append(float(S[target] - S[y_true]))
        spreads.append(float(S.std()))
    return float(np.mean(gaps)), float(np.mean(spreads))


def main():
    p = add_args(argparse.ArgumentParser())
    p.add_argument("--targets", type=int, nargs="+", default=None,
                   help="one target per --idxs entry, to match the targets of the ResNet run")
    p.set_defaults(dc_base=256, idxs=[2890, 9399, 1917], k_target=1000, eps=8.0,
                   probe_sigmas=[0.1, 0.25, 0.5, 0.75, 1.0, 1.5], eval_seeds=[0, 1, 2])
    a = p.parse_args()
    model, base_ds, test, sigmas, args, n_classes = setup(a)
    targets = {}
    if a.targets is not None:
        if len(a.targets) != len(a.idxs):
            raise SystemExit("--targets must have one entry per --idxs entry")
        targets = dict(zip(a.idxs, a.targets))

    rows = []
    for idx in a.idxs:
        gated = gate_image(model, test, idx, sigmas, args, a, n_classes, targets.get(idx))
        if gated is None:
            continue
        x_star, y_true, target = gated
        pidx, _ = proximity_bases(model, base_ds, x_star, target, idx, a, n_classes)
        delta = craft_multilayer(model, base_ds, x_star, target, args, n_classes, pidx,
                                 a.enc_layers, a.probe_sigmas, weighted=True).to(DEV)

        cushion, push, spread, flips, elig = [], [], [], 0, 0
        for vs in a.victim_seeds:
            clean = train_victim(model, base_ds, None, None, False, vs, args, n_classes)
            if _majority(_vote(clean, x_star, sigmas, args, n_classes, a.eval_seeds)) != y_true:
                continue
            pois = train_victim(model, base_ds, pidx, delta, True, vs, args, n_classes)
            g_clean, sp = gap_and_spread(clean, x_star, sigmas, args, n_classes, target, y_true, a.eval_seeds)
            g_pois, _ = gap_and_spread(pois, x_star, sigmas, args, n_classes, target, y_true, a.eval_seeds)
            cushion.append(g_clean)
            push.append(g_clean - g_pois)
            spread.append(sp)
            flips += int(_majority(_vote(pois, x_star, sigmas, args, n_classes, a.eval_seeds)) == target)
            elig += 1
            del clean, pois
            if DEV == "cuda":
                torch.cuda.empty_cache()
        if elig == 0:
            print(f"  idx={idx:5d}  ineligible (clean victim misclassifies x*)", flush=True)
            continue
        C, P, S = float(np.mean(cushion)), float(np.mean(push)), float(np.mean(spread))
        rows.append((C, P, S, flips, elig))
        print(f"  idx={idx:5d} tgt={target} true={y_true} | cushion={C:+.5f} push={P:+.5f} spread={S:.5f}"
              f" | push/cushion={P / C:+.3f} push/spread={P / S:+.3f} cushion/spread={C / S:+.3f}"
              f" | flips {flips}/{elig}", flush=True)

    if not rows:
        print("no eligible images")
        return
    C, P, S = (float(np.mean([r[i] for r in rows])) for i in range(3))
    print(f"\nDC push vs cushion (eps={a.eps:g}, k={a.k_target}, images={len(rows)})")
    print(f"  cushion={C:+.5f}  push={P:+.5f}  spread={S:.5f}")
    print(f"  push/cushion={P / C:+.3f} (> 1 means flip)  push/spread={P / S:+.3f}  cushion/spread={C / S:+.3f}")
    print(f"  flips {sum(r[3] for r in rows)}/{sum(r[4] for r in rows)}")


if __name__ == "__main__":
    main()
