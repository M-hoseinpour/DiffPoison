"""DiffPoison vs. the Poison Frogs baseline on the diffusion classifier (Table 1, Table 4, Figure 7).

Both arms attack the same images with the same budget, victim seeds and meter:
  Poison Frogs : random target-class bases, collision at one decoder layer, uniform weights.
  DiffPoison   : bases selected by feature proximity, collision at a stack of encoder layers
                 over several noise levels (Eq. 12-13, Algorithm 1).

gap = score[target] - score[true] on the poisoned victims; the DC predicts the argmin score, so a
flip needs gap < 0 (more negative = stronger). A flip is counted when most victim x eval votes go
to the target.

add_args / setup / gate_image / proximity_bases are shared with the analysis scripts in scripts/dc_*.py.
"""
import argparse
import json
import time

import numpy as np
import torch

from attacks.dc import common as base
from attacks.dc.evaluation import (_majority, _vote, attack_over_seeds, eligible_seeds, make_args,
                                   pick_eligible, resolve_layer, select_closest_shared, shared_scores)
from attacks.dc.feature_collision import craft as craft_single
from attacks.dc.multilayer_collision import craft_multilayer
from models.edm import load_dc

DEV = base.DEV

# collision sites: our EDM U-Net (.pt from train.py) and the NVlabs SongUNet (.pkl)
LAYERS = {
    "unet": dict(dec_layer="up.8.0.conv2", base_layer="down.4.0.conv2",
                 enc_layers=["down.3.0.conv2", "down.4.0.conv2", "down.5.0.op"]),
    "songunet": dict(dec_layer="model.dec.32x32_block3.conv1", base_layer="model.enc.8x8_block0.conv1",
                     enc_layers=["model.enc.16x16_block1.conv1", "model.enc.8x8_block0.conv1",
                                 "model.enc.8x8_block3.conv1"]),
}


def _clock():
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.perf_counter()


def add_args(p):
    """Arguments shared by DiffPoison and its analysis scripts; scripts change defaults with set_defaults."""
    p.add_argument("--dc-ckpt", required=True, help=".pt from train.py or an NVlabs EDM .pkl")
    p.add_argument("--dc-base", type=int, default=64)
    p.add_argument("--edm-repo", default="", help="clone of NVlabs/edm, needed only for .pkl checkpoints")
    p.add_argument("--dataset", choices=["cifar10", "cifar100"], default="cifar10")
    p.add_argument("--data-root", default="./data")
    p.add_argument("--idxs", type=int, nargs="+", default=[3577, 8925])
    p.add_argument("--num-images", type=int, default=0, help="> 0: pick this many eligible images instead of --idxs")
    p.add_argument("--image-seed", type=int, default=0)
    p.add_argument("--target", type=int, default=-1, help="-1 = runner-up class")
    p.add_argument("--k-target", type=int, default=500)
    p.add_argument("--pool-size", type=int, default=3000, help="base candidates of the target class")
    # collision sites (default: chosen from the checkpoint type, see LAYERS)
    p.add_argument("--base-layer", default=None, help="DiffPoison base-selection layer")
    p.add_argument("--enc-layers", nargs="+", default=None, help="DiffPoison collision layers")
    # crafting
    p.add_argument("--weight-power", type=float, default=1.0)
    p.add_argument("--sel-sigma", type=float, default=2.0)
    p.add_argument("--sel-draws", type=int, default=3)
    p.add_argument("--probe-sigmas", type=float, nargs="+", default=[0.05, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5])
    p.add_argument("--collide-steps", type=int, default=150)
    p.add_argument("--collide-lr", type=float, default=2.0)
    p.add_argument("--collide-noise", type=int, default=6)
    p.add_argument("--collide-batch", type=int, default=250)
    # victim fine-tuning
    p.add_argument("--dc-train-lr", type=float, default=2e-4)
    p.add_argument("--batch-size", type=int, default=125)
    p.add_argument("--ft-epochs", type=int, default=15)
    p.add_argument("--victim-beta1", type=float, default=0.9)
    p.add_argument("--victim-beta2", type=float, default=0.999)
    p.add_argument("--victim-ema-decay", type=float, default=0.999)
    # classifier
    p.add_argument("--n-sigmas", type=int, default=32)
    p.add_argument("--n-noise", type=int, default=2)
    p.add_argument("--sigma-min", type=float, default=0.1)
    p.add_argument("--sigma-max", type=float, default=2.0)
    p.add_argument("--eps", type=float, default=16.0)
    p.add_argument("--eval-seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--victim-seeds", type=int, nargs="+", default=[0, 1, 2])
    return p


def setup(a):
    """Load the DC and data; fill default layers; pick --num-images eligible images if asked."""
    for key, value in LAYERS["songunet" if a.dc_ckpt.endswith(".pkl") else "unet"].items():
        if getattr(a, key, "absent") is None:
            setattr(a, key, value)
    a.classes = list(range(10 if a.dataset == "cifar10" else 100))
    n_classes = len(a.classes)
    model = load_dc(a.dc_ckpt, a.dc_base, a.edm_repo, DEV)
    base_ds = base.CIFAREDM(a.data_root, train=True, classes=a.classes, dataset=a.dataset)
    test = base.CIFAREDM(a.data_root, train=False, classes=a.classes, dataset=a.dataset)
    sigmas = torch.exp(torch.linspace(np.log(a.sigma_min), np.log(a.sigma_max), a.n_sigmas)).to(DEV)
    args = make_args(a)
    a.base_layer = resolve_layer(model, a.base_layer)
    if a.num_images > 0:
        a.idxs = pick_eligible(model, test, sigmas, args, n_classes, a.num_images, a.eval_seeds, a.image_seed)
    return model, base_ds, test, sigmas, args, n_classes


def gate_image(model, test, idx, sigmas, args, a, n_classes, target=None):
    """(x*, true class, target) if the clean DC classifies test image idx correctly, else None.
    The target is `target`, else --target, else the runner-up class of the clean DC."""
    x, y, _ = test[idx]
    x_star = x.unsqueeze(0).to(DEV)
    y_true = int(y)
    if _majority(_vote(model, x_star, sigmas, args, n_classes, a.eval_seeds)) != y_true:
        print(f"  idx={idx:5d}  ineligible (clean DC wrong)", flush=True)
        return None
    if target is None and a.target >= 0:
        target = a.target
    if target is None:                                        # adversarial class = runner-up
        sc = shared_scores(model, x_star, sigmas, args, n_classes, a.eval_seeds[0])
        sc[y_true] = float("inf")
        target = int(sc.argmin())
    if target == y_true:
        print(f"  idx={idx:5d}  ineligible (target == true class)", flush=True)
        return None
    return x_star, y_true, target


def proximity_bases(model, base_ds, x_star, target, idx, a, n_classes):
    """DiffPoison bases: the k target-class images closest to x* in encoder feature space.
    Returns (poison indices, candidate pool)."""
    cand = [i for i in range(len(base_ds)) if int(base_ds[i][1]) == target][:a.pool_size]
    sel = select_closest_shared(model, base_ds, cand, x_star, target, n_classes, a.base_layer, a.sel_sigma,
                                a.collide_batch, min(a.k_target, len(cand)), a.sel_draws, base.mix(7, idx))
    return torch.tensor(sel, dtype=torch.long), cand


def eval_image(model, base_ds, test, sigmas, idx, args, a, n_classes, dec_layer):
    """Both arms on one target image, behind the eligibility gates."""
    gated = gate_image(model, test, idx, sigmas, args, a, n_classes)
    if gated is None:
        return {"idx": idx, "eligible": False}
    x_star, y_true, target = gated

    # a clean fine-tuned victim must keep x* correct, otherwise a "flip" means nothing
    elig = eligible_seeds(model, base_ds, x_star, y_true, sigmas, args, a, n_classes)
    if not elig:
        print(f"  idx={idx:5d}  ineligible (clean victim misclassifies x*)", flush=True)
        return {"idx": idx, "eligible": False}

    out = {"idx": idx, "eligible": True, "target": target, "elig_seeds": len(elig)}

    # DiffPoison bases: closest to x* in encoder feature space (shared noise draws)
    t = _clock()
    dp_pidx, cand = proximity_bases(model, base_ds, x_star, target, idx, a, n_classes)
    out["t_select"] = _clock() - t

    # Poison Frogs: random bases (or DiffPoison's with --same-poisons), one decoder layer
    if a.same_poisons:
        pf_pidx = dp_pidx
    else:
        perm = torch.randperm(len(cand), generator=torch.Generator().manual_seed(base.mix(99, idx))).tolist()
        pf_pidx = torch.tensor([cand[i] for i in perm[:a.k_target]], dtype=torch.long)
    t = _clock()
    d_pf = craft_single(model, base_ds, x_star, target, args, n_classes, pf_pidx, dec_layer,
                        a.probe_sigmas, weighted=a.pf_weighted)
    out["t_pf"] = _clock() - t
    hits, tot, gap = attack_over_seeds(model, base_ds, pf_pidx, d_pf, x_star, target, y_true,
                                       sigmas, args, a, n_classes, elig)
    out["poison_frogs"] = (hits, tot, gap, hits * 2 > tot)

    # DiffPoison: encoder stack, several noise levels
    t = _clock()
    d_dp = craft_multilayer(model, base_ds, x_star, target, args, n_classes, dp_pidx,
                            a.enc_layers, a.probe_sigmas, weighted=True)
    out["t_dp"] = _clock() - t
    hits, tot, gap = attack_over_seeds(model, base_ds, dp_pidx, d_dp, x_star, target, y_true,
                                       sigmas, args, a, n_classes, elig)
    out["diffpoison"] = (hits, tot, gap, hits * 2 > tot)
    return out


def main():
    p = add_args(argparse.ArgumentParser())
    p.add_argument("--dec-layer", default=None, help="Poison Frogs collision layer")
    # ablation switches (off = Poison Frogs vs full DiffPoison)
    p.add_argument("--same-poisons", action="store_true", help="Poison Frogs uses DiffPoison's bases")
    p.add_argument("--pf-weighted", action="store_true", help="Poison Frogs uses decision weighting too")
    p.add_argument("--out", default="", help="JSON file for the per-image results (read by scripts/plot_diffpoison_vs_frogs.py)")
    a = p.parse_args()
    model, base_ds, test, sigmas, args, n_classes = setup(a)
    dec_layer = resolve_layer(model, a.dec_layer)

    rows = []
    for idx in a.idxs:
        r = eval_image(model, base_ds, test, sigmas, idx, args, a, n_classes, dec_layer)
        rows.append(r)
        if not r["eligible"]:
            continue
        pf, dp = r["poison_frogs"], r["diffpoison"]
        print(f"  idx={idx:5d} tgt={r['target']} elig={r['elig_seeds']}/{len(a.victim_seeds)}"
              f" | Poison Frogs {pf[0]}/{pf[1]} gap={pf[2]:+.5f} {'FLIP' if pf[3] else '----'}"
              f" | DiffPoison {dp[0]}/{dp[1]} gap={dp[2]:+.5f} {'FLIP' if dp[3] else '----'}"
              f" | craft PF={r['t_pf']:.1f}s DP={r['t_select'] + r['t_dp']:.1f}s", flush=True)

    if a.out:
        with open(a.out, "w") as f:
            json.dump(rows, f, indent=2)
    elig = [r for r in rows if r["eligible"]]
    print(f"\n{a.dataset} DiffPoison vs Poison Frogs (eps={a.eps:g}, k={a.k_target}); eligible images: {len(elig)}/{len(rows)}")
    if not elig:
        return
    for arm, name in [("poison_frogs", "Poison Frogs"), ("diffpoison", "DiffPoison")]:
        flips = sum(1 for r in elig if r[arm][3])
        print(f"  {name:12s}: flip {flips}/{len(elig)}   mean gap = {np.mean([r[arm][2] for r in elig]):+.5f}")
    pf_t = np.array([r["t_pf"] for r in elig])
    dp_t = np.array([r["t_select"] + r["t_dp"] for r in elig])
    print(f"  craft time per image: Poison Frogs {pf_t.mean():.1f} +/- {pf_t.std():.1f}s, "
          f"DiffPoison {dp_t.mean():.1f} +/- {dp_t.std():.1f}s (selection included)")


if __name__ == "__main__":
    main()
