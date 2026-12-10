import argparse

import numpy as np
import torch

from attacks.dc.common import DATA_MAX, DATA_MIN, SIGMA_DATA
from attacks.dc.diffpoison import DEV, add_args, gate_image, proximity_bases, setup
from attacks.dc.multilayer_collision import craft_multilayer


def main():
    p = add_args(argparse.ArgumentParser())
    p.add_argument("--n-probe", type=int, default=256, help="poisons used for the measurement")
    p.add_argument("--probe-batch", type=int, default=128)
    p.add_argument("--out", default="sigma_sensitivity.csv")
    p.set_defaults(dc_base=256, idxs=[5845, 4470, 9002, 5321, 1463], k_target=1000, collide_noise=2,
                   eval_seeds=[0])
    a = p.parse_args()
    model, base_ds, test, sigmas, args, n_classes = setup(a)
    for prm in model.parameters():
        prm.requires_grad_(False)

    sums = {float(s): np.zeros(4) for s in sigmas}            # sum dscore, sum |dscore|, sum drecon, count
    delta_sq, n_delta = 0.0, 0
    gen = torch.Generator(device=DEV).manual_seed(0)
    for idx in a.idxs:
        gated = gate_image(model, test, idx, sigmas, args, a, n_classes)
        if gated is None:
            continue
        x_star, y_true, target = gated
        pidx, _ = proximity_bases(model, base_ds, x_star, target, idx, a, n_classes)
        delta = craft_multilayer(model, base_ds, x_star, target, args, n_classes, pidx,
                                 a.enc_layers, a.probe_sigmas, weighted=True)

        n = min(a.n_probe, len(pidx))
        x = torch.stack([base_ds[int(i)][0] for i in pidx[:n]]).to(DEV)
        xp = (x + delta[:n].to(DEV)).clamp(DATA_MIN, DATA_MAX)
        delta_sq += float((xp - x).square().flatten(1).mean(1).sum())
        n_delta += n
        onehot = torch.zeros(n, n_classes, device=DEV)
        onehot[:, target] = 1.0
        with torch.no_grad():
            for s in sigmas:
                s = float(s)
                lam = (s ** 2 + SIGMA_DATA ** 2) / (s * SIGMA_DATA) ** 2
                for c in range(0, n, a.probe_batch):
                    r = slice(c, min(c + a.probe_batch, n))
                    eps = torch.randn(x[r].shape, generator=gen, device=DEV)
                    sv = torch.full((len(x[r]),), s, device=DEV)
                    den_clean = model(x[r] + s * eps, sv, onehot[r])
                    den_pert = model(xp[r] + s * eps, sv, onehot[r])
                    dscore = lam * ((den_pert - xp[r]).square().flatten(1).mean(1)
                                    - (den_clean - x[r]).square().flatten(1).mean(1))
                    drecon = (den_pert - den_clean).square().flatten(1).mean(1)
                    sums[s] += [float(dscore.sum()), float(dscore.abs().sum()), float(drecon.sum()), len(dscore)]
        print(f"  idx={idx:5d} tgt={target} measured", flush=True)

    d_mean = delta_sq / max(n_delta, 1)
    print(f"\nPer-sigma sensitivity of the DC score to delta (eps={a.eps:g}); mean ||delta||^2 = {d_mean:.4e}")
    print(f"  {'sigma':>7} | {'lambda':>9} | {'|dscore|':>10} | {'drecon':>10} | {'survival r':>10}")
    with open(a.out, "w") as f:
        f.write("sigma,lambda,dscore,abs_dscore_weighted,drecon,survival_r\n")
        for s, (dsc, adsc, drec, cnt) in sums.items():
            cnt = max(cnt, 1)
            lam = (s ** 2 + SIGMA_DATA ** 2) / (s * SIGMA_DATA) ** 2
            surv = (drec / cnt / d_mean) ** 0.5 if d_mean > 0 else float("nan")
            print(f"  {s:7.3f} | {lam:9.3f} | {adsc / cnt:10.3e} | {drec / cnt:10.3e} | {surv:10.4f}")
            f.write(",".join(f"{v:.6e}" for v in (s, lam, dsc / cnt, adsc / cnt, drec / cnt, surv)) + "\n")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
