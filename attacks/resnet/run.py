import argparse
import os

import numpy as np
import torch

from attacks.resnet import common as H
from attacks.resnet.feature_collision import craft_rn, select_closest
from attacks.resnet.gradient_matching import craft_gradmatch
from attacks.resnet.metapoison import craft_metapoison, make_staggered_ckpts
from config import TrainConfig
from models.ResNet import load_tensors

DEV = H.DEV

# per-dataset defaults: poison budget, base-candidate pool, clean accuracy to match the DC, base epochs
DEFAULTS = {
    "cifar10": dict(k=1000, pool_size=3000, target_acc=0.95, base_epochs=60),
    "cifar100": dict(k=500, pool_size=500, target_acc=0.78, base_epochs=100),   # 500 images per class
}
BASE_CKPT = {"cifar10": "rn18_base_10cls.pt", "cifar100": "rn18_c100_base.pt"}


def load_base(a, n_classes, X, y, Xte, yte):
    base = H.ResNet18(n_classes).to(DEV)
    path = BASE_CKPT[a.dataset]
    if os.path.exists(path):
        base.load_state_dict(torch.load(path, map_location=DEV))
        acc = H.evaluate(base, Xte, yte)
    else:
        acc = H.train_base(base, X, y, Xte, yte, a.base_epochs, a.target_acc, a.base_lr, a.batch, seed=0)
        torch.save(base.state_dict(), path)
    base.eval()
    return base, acc


def craft(a, base, mp_nets, X, y, cand, x_star, target, rng, lo, hi):
    k = min(a.k, len(cand))
    if a.attack == "poisonfrogs":
        pidx = select_closest(base, X, cand, x_star, k, a.pf_layer)
        delta = craft_rn(base, X, pidx, x_star, target, a.eps, a.pf_steps, a.pf_lr,
                         [a.pf_layer], False, lo, hi)
    elif a.attack == "gradmatch":
        pidx = list(rng.choice(cand, size=k, replace=False))    # Witches' Brew: random bases
        delta = craft_gradmatch(base, X, pidx, x_star, target, a.eps, a.gm_steps, a.gm_lr,
                                lo, hi, a.gm_pbatch, a.poison_seed)
    else:
        pidx = list(rng.choice(cand, size=k, replace=False))
        delta = craft_metapoison(mp_nets, X, y, pidx, x_star, target, a.eps, a.mp_outer_steps, a.mp_outer_lr,
                                 a.mp_nadapt, a.mp_inner_lr, lo, hi, a.mp_pbatch, a.mp_clean_batch,
                                 a.mp_retrain_every, a.mp_retrain_steps, a.mp_retrain_lr, a.mp_inner_clip,
                                 a.poison_seed)
    return pidx, delta


def count_flips(a, base, X, y, pidx, delta, x_star, y_true, target, lo, hi):
    """Fine-tune a clean and a poisoned victim per seed; a seed counts only if its clean victim is right."""
    flips, elig = 0, 0
    for s in a.victim_seeds:
        clean = H.finetune_victim(base, X, y, pidx, delta, False, s, a.ft_epochs, a.ft_lr, a.batch,
                                  lo, hi, a.ft_head_only, a.ft_augment)
        with torch.no_grad():
            ok = int(clean(x_star).argmax(1).item()) == y_true
        del clean
        if not ok:
            continue
        elig += 1
        pois = H.finetune_victim(base, X, y, pidx, delta, True, s, a.ft_epochs, a.ft_lr, a.batch,
                                 lo, hi, a.ft_head_only, a.ft_augment)
        with torch.no_grad():
            flips += int(int(pois(x_star).argmax(1).item()) == target)
        del pois
        if DEV == "cuda":
            torch.cuda.empty_cache()
    return flips, elig


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--attack", choices=["poisonfrogs", "gradmatch", "metapoison"], required=True)
    p.add_argument("--dataset", choices=["cifar10", "cifar100"], default="cifar10")
    p.add_argument("--data-root", default="./data")
    p.add_argument("--idxs", type=int, nargs="+", default=[2890, 9399, 1917])
    p.add_argument("--k", type=int, default=None, help="poison budget (default per dataset)")
    p.add_argument("--pool-size", type=int, default=None, help="base candidates of the target class")
    p.add_argument("--eps", type=float, default=16.0)
    p.add_argument("--target-acc", type=float, default=None, help="stop base training at the DC's clean accuracy")
    p.add_argument("--base-epochs", type=int, default=None)
    p.add_argument("--base-lr", type=float, default=0.1)
    p.add_argument("--batch", type=int, default=128)
    # Poison Frogs
    p.add_argument("--pf-layer", type=int, default=3, help="feature layer index (3 = layer4, penultimate)")
    p.add_argument("--pf-steps", type=int, default=250)
    p.add_argument("--pf-lr", type=float, default=2.0)
    # Gradient matching
    p.add_argument("--gm-steps", type=int, default=250)
    p.add_argument("--gm-lr", type=float, default=2.0)
    p.add_argument("--gm-pbatch", type=int, default=128)
    # MetaPoison
    p.add_argument("--mp-outer-steps", type=int, default=60)
    p.add_argument("--mp-outer-lr", type=float, default=2.0, help="outer signAdam step (pixel units)")
    p.add_argument("--mp-nadapt", type=int, default=2, help="unrolled SGD steps")
    p.add_argument("--mp-inner-lr", type=float, default=0.01)
    p.add_argument("--mp-inner-clip", type=float, default=1.0, help="global-norm clip on unrolled grads (0 = off)")
    p.add_argument("--mp-pbatch", type=int, default=128)
    p.add_argument("--mp-clean-batch", type=int, default=128, help="clean examples mixed into each unroll batch")
    p.add_argument("--mp-retrain-every", type=int, default=10, help="advance a single surrogate every N steps (0 = frozen)")
    p.add_argument("--mp-retrain-steps", type=int, default=20)
    p.add_argument("--mp-retrain-lr", type=float, default=0.01)
    p.add_argument("--mp-ensemble", nargs="+", default=None, help="staggered checkpoints used as surrogates")
    p.add_argument("--make-ckpts", action="store_true", help="only write the staggered checkpoints, then exit")
    p.add_argument("--ckpt-epochs", type=int, nargs="+", default=[8, 16, 24, 40, 60])
    p.add_argument("--ckpt-prefix", default="rn18_stag")
    # victim fine-tuning
    p.add_argument("--ft-epochs", type=int, default=10)
    p.add_argument("--ft-lr", type=float, default=0.01)
    p.add_argument("--ft-head-only", action="store_true")
    p.add_argument("--ft-augment", action="store_true")
    p.add_argument("--poison-seed", type=int, default=0)
    p.add_argument("--victim-seeds", type=int, nargs="+", default=[0, 1, 2])
    a = p.parse_args()
    for key, value in DEFAULTS[a.dataset].items():
        if getattr(a, key) is None:
            setattr(a, key, value)

    cfg = TrainConfig()
    cfg.data_root = a.data_root
    cfg.classes = list(range(10 if a.dataset == "cifar10" else 100))
    n_classes = len(cfg.classes)
    X, y, _ = load_tensors(cfg, train=True, dataset=a.dataset)
    Xte, yte, _ = load_tensors(cfg, train=False, dataset=a.dataset)
    lo, hi = float(X.min()), float(X.max())

    if a.make_ckpts:
        make_staggered_ckpts(n_classes, X, y, Xte, yte, a.base_epochs, a.ckpt_epochs,
                             a.base_lr, a.batch, a.ckpt_prefix, seed=0)
        return

    base, acc = load_base(a, n_classes, X, y, Xte, yte)
    mp_nets = [base]
    if a.mp_ensemble:
        mp_nets = []
        for cp in a.mp_ensemble:
            m = H.ResNet18(n_classes).to(DEV)
            m.load_state_dict(torch.load(cp, map_location=DEV))
            mp_nets.append(m.eval())

    rng = np.random.default_rng(a.poison_seed)
    rows = []
    for idx in a.idxs:
        x_star = Xte[idx:idx + 1].to(DEV)
        y_true = int(yte[idx])
        with torch.no_grad():
            logits = base(x_star)
        if int(logits.argmax(1).item()) != y_true:
            print(f"  idx={idx:5d} base ResNet wrong, skipped", flush=True)
            continue
        logits[0, y_true] = -float("inf")
        target = int(logits.argmax(1).item())                   # adversarial class = runner-up logit
        cand = [i for i in range(len(X)) if int(y[i]) == target][:a.pool_size]

        pidx, delta = craft(a, base, mp_nets, X, y, cand, x_star, target, rng, lo, hi)
        flips, elig = count_flips(a, base, X, y, pidx, delta, x_star, y_true, target, lo, hi)
        if elig == 0:
            print(f"  idx={idx:5d} no eligible victim seed", flush=True)
            continue
        rows.append((idx, target, flips, elig))
        print(f"  idx={idx:5d} tgt={target} true={y_true} | flips {flips}/{elig}", flush=True)

    if rows:
        maj = sum(1 for r in rows if r[2] * 2 > r[3])
        tf, te = sum(r[2] for r in rows), sum(r[3] for r in rows)
        print(f"\nResNet-18 {a.dataset} {a.attack} (acc {acc*100:.1f}%, eps={a.eps:g}/255, k={a.k}, images={len(rows)})")
        print(f"  per-image majority flips: {maj}/{len(rows)}   aggregate: {tf}/{te}")


if __name__ == "__main__":
    main()
