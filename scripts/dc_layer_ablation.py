import argparse
import itertools

import numpy as np

from attacks.dc.diffpoison import add_args, gate_image, proximity_bases, setup
from attacks.dc.evaluation import attack_over_seeds, eligible_seeds, resolve_layer
from attacks.dc.multilayer_collision import craft_multilayer


def main():
    p = add_args(argparse.ArgumentParser())
    p.add_argument("--layers", nargs="+",
                   default=["down.2.0.conv2", "down.3.0.conv2", "down.4.0.conv2", "down.5.0.op", "down.6.0.conv2"])
    p.add_argument("--pairs", action="store_true", help="also every pair of layers")
    p.add_argument("--no-stack", action="store_true", help="skip the all-layers configuration")
    p.set_defaults(num_images=50, probe_sigmas=[0.1, 0.5, 1.0], collide_steps=100, collide_noise=4,
                   dc_train_lr=1e-3, ft_epochs=12, eval_seeds=[0, 1, 2], victim_seeds=[0])
    a = p.parse_args()
    n_wanted = a.num_images
    a.num_images *= 3                                         # some candidates fail the victim gate
    model, base_ds, test, sigmas, args, n_classes = setup(a)

    layers = [resolve_layer(model, L) for L in a.layers]
    configs = [[L] for L in layers]
    if a.pairs:
        configs += [list(c) for c in itertools.combinations(layers, 2)]
    if not a.no_stack and len(layers) >= 2:
        configs.append(layers)
    res = {"+".join(c): {"hits": 0, "tot": 0, "gaps": []} for c in configs}
    print(f"Layer ablation over {n_wanted} images (eps={a.eps:g}, k={a.k_target}): {layers}", flush=True)

    used = 0
    for idx in a.idxs:
        if used >= n_wanted:
            break
        gated = gate_image(model, test, idx, sigmas, args, a, n_classes)
        if gated is None:
            continue
        x_star, y_true, target = gated
        elig = eligible_seeds(model, base_ds, x_star, y_true, sigmas, args, a, n_classes)
        if not elig:
            continue
        pidx, _ = proximity_bases(model, base_ds, x_star, target, idx, a, n_classes)
        used += 1
        print(f"[image {used}/{n_wanted}] idx={idx} tgt={target}", flush=True)
        for c in configs:
            delta = craft_multilayer(model, base_ds, x_star, target, args, n_classes, pidx, c,
                                     a.probe_sigmas, weighted=True)
            hits, tot, gap = attack_over_seeds(model, base_ds, pidx, delta, x_star, target, y_true,
                                               sigmas, args, a, n_classes, elig)
            r = res["+".join(c)]
            r["hits"] += hits
            r["tot"] += tot
            r["gaps"].append(gap)
            print(f"    {'+'.join(c):40s} {hits}/{tot} gap={gap:+.5f}", flush=True)

    if used == 0:
        print("no eligible images")
        return
    rows = sorted(((k, r["hits"] / max(r["tot"], 1), r["hits"], r["tot"], float(np.mean(r["gaps"])))
                   for k, r in res.items()), key=lambda z: (-z[1], z[4]))
    print(f"\nLayer ablation over {used} images (eps={a.eps:g}, k={a.k_target}, "
          f"{len(a.victim_seeds)}x{len(a.eval_seeds)} votes per image)")
    for key, rate, hits, tot, gap in rows:
        print(f"  {key:40s} flip rate {rate * 100:5.1f}% ({hits}/{tot})   mean gap {gap:+.5f}")


if __name__ == "__main__":
    main()
