import argparse

import numpy as np
import torch

from attacks.resnet import common as H
from attacks.resnet.feature_collision import craft_rn, select_closest
from attacks.resnet.run import load_base
from config import TrainConfig
from models.ResNet import load_tensors

DEV = H.DEV


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--idxs", type=int, nargs="+", default=[2890, 9399, 1917])
    p.add_argument("--dc-acc", type=float, default=0.95, help="clean accuracy of the DC, for the comparison")
    p.add_argument("--target-acc", type=float, default=0.95, help="train the ResNet until it reaches this")
    p.add_argument("--k", type=int, default=1000)
    p.add_argument("--eps", type=float, default=8.0)
    p.add_argument("--pool-size", type=int, default=3000)
    p.add_argument("--layers", type=int, nargs="+", default=[1, 2, 3], help="collision layers: 0=layer1 ... 3=layer4")
    p.add_argument("--sel-layer", type=int, default=3)
    p.add_argument("--no-weight", action="store_true")
    p.add_argument("--collide-steps", type=int, default=150)
    p.add_argument("--collide-lr", type=float, default=2.0)
    p.add_argument("--base-epochs", type=int, default=60)
    p.add_argument("--base-lr", type=float, default=0.1)
    p.add_argument("--ft-epochs", type=int, default=10)
    p.add_argument("--ft-lr", type=float, default=0.01)
    p.add_argument("--ft-head-only", action="store_true")
    p.add_argument("--ft-augment", action="store_true", help="augment during victim fine-tuning")
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--victim-seeds", type=int, nargs="+", default=[0, 1, 2])
    a = p.parse_args()
    a.dataset = "cifar10"

    cfg = TrainConfig()
    cfg.classes = list(range(10))
    X, y, _ = load_tensors(cfg, train=True)
    Xte, yte, _ = load_tensors(cfg, train=False)
    lo, hi = float(X.min()), float(X.max())
    base, rn_acc = load_base(a, 10, X, y, Xte, yte)
    print(f"ResNet-18 acc = {rn_acc * 100:.2f}%   DC acc = {a.dc_acc * 100:.2f}%   eps={a.eps:g}/255 k={a.k}", flush=True)

    def victim(pidx, delta, poisoned, seed):
        return H.finetune_victim(base, X, y, pidx, delta, poisoned, seed, a.ft_epochs, a.ft_lr, a.batch,
                                 lo, hi, a.ft_head_only, a.ft_augment)

    rows = []
    for idx in a.idxs:
        x_star = Xte[idx:idx + 1].to(DEV)
        y_true = int(yte[idx])
        with torch.no_grad():
            logits = base(x_star)
        if int(logits.argmax(1)) != y_true:
            print(f"  idx={idx:5d}  ineligible (base ResNet wrong)", flush=True)
            continue
        logits[0, y_true] = -float("inf")
        target = int(logits.argmax(1))                        # runner-up class
        cand = [i for i in range(len(X)) if int(y[i]) == target][:a.pool_size]
        pidx = select_closest(base, X, cand, x_star, a.k, a.sel_layer)
        delta = craft_rn(base, X, pidx, x_star, target, a.eps, a.collide_steps, a.collide_lr,
                         a.layers, not a.no_weight, lo, hi)

        cushion, push, spread, flips, elig = [], [], [], 0, 0
        for s in a.victim_seeds:
            clean = victim(pidx, delta, False, s)
            with torch.no_grad():
                cl = clean(x_star)
            if int(cl.argmax(1)) != y_true:
                continue
            pois = victim(pidx, delta, True, s)
            with torch.no_grad():
                pl = pois(x_star)
            c = float(H.cw_loss(cl, target))
            cushion.append(c)
            push.append(c - float(H.cw_loss(pl, target)))
            spread.append(float(cl.std()))
            flips += int(int(pl.argmax(1)) == target)
            elig += 1
            del clean, pois
            if DEV == "cuda":
                torch.cuda.empty_cache()
        if elig == 0:
            print(f"  idx={idx:5d}  ineligible (clean victim misclassifies x*)", flush=True)
            continue
        C, P, S = float(np.mean(cushion)), float(np.mean(push)), float(np.mean(spread))
        rows.append((C, P, S, flips, elig))
        print(f"  idx={idx:5d} tgt={target} true={y_true} | cushion={C:+.4f} push={P:+.4f} spread={S:.4f}"
              f" | push/cushion={P / C:+.3f} push/spread={P / S:+.3f} cushion/spread={C / S:+.3f}"
              f" | flips {flips}/{elig}", flush=True)

    if not rows:
        print("no eligible images")
        return
    C, P, S = (float(np.mean([r[i] for r in rows])) for i in range(3))
    print(f"\nResNet-18 push vs cushion (acc {rn_acc * 100:.1f}% vs DC {a.dc_acc * 100:.1f}%, eps={a.eps:g}, "
          f"k={a.k}, images={len(rows)})")
    print(f"  cushion={C:+.4f}  push={P:+.4f}  spread={S:.4f}")
    print(f"  push/cushion={P / C:+.3f} (> 1 means flip)  push/spread={P / S:+.3f}  cushion/spread={C / S:+.3f}")
    print(f"  flips {sum(r[3] for r in rows)}/{sum(r[4] for r in rows)}")


if __name__ == "__main__":
    main()
