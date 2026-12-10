import argparse
import time

import torch

from data import CIFAREDM
from models.diffusion_classifier import DiffusionClassifier
from models.edm import load_dc

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dc-ckpt", required=True, help=".pt from train.py or an NVlabs EDM .pkl")
    p.add_argument("--dc-base", type=int, default=256)
    p.add_argument("--edm-repo", default="", help="clone of NVlabs/edm, needed only for .pkl checkpoints")
    p.add_argument("--dataset", choices=["cifar10", "cifar100"], default="cifar100")
    p.add_argument("--data-root", default="./data")
    p.add_argument("--n-eval", type=int, default=500, help="first n test images")
    p.add_argument("--batch", type=int, default=100)
    p.add_argument("--n-sigmas", type=int, default=16)
    p.add_argument("--sigma-min", type=float, default=0.1)
    p.add_argument("--sigma-max", type=float, default=2.0)
    p.add_argument("--n-noise", type=int, default=1, help="noise draws per sigma")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    net = load_dc(a.dc_ckpt, a.dc_base, a.edm_repo, DEV)
    clf = DiffusionClassifier(net=net, classes=list(range(net.label_dim)), n_sigmas=a.n_sigmas,
                              n_noise_per_sigma=a.n_noise, sigma_min=a.sigma_min, sigma_max=a.sigma_max,
                              sigma_data=float(getattr(net, "sigma_data", 0.5)), device=DEV, seed=a.seed)
    test = CIFAREDM(a.data_root, train=False, dataset=a.dataset)
    n_eval = min(a.n_eval, len(test))

    correct = seen = 0
    t0 = time.time()
    for start in range(0, n_eval, a.batch):
        ids = range(start, min(start + a.batch, n_eval))
        X = torch.stack([test[i][0] for i in ids])
        y = torch.tensor([test[i][1] for i in ids], device=DEV)
        pred, _ = clf.predict(X)
        correct += int((pred == y).sum())
        seen += len(ids)
        print(f"  {seen}/{n_eval}  acc={correct / seen * 100:.2f}%  ({(time.time() - t0) / seen:.2f}s/img)", flush=True)

    print(f"{a.dataset} diffusion classifier clean accuracy: {correct / seen * 100:.2f}% "
          f"({correct}/{seen}, n_sigmas={a.n_sigmas}, n_noise={a.n_noise})")


if __name__ == "__main__":
    main()
