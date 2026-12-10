"""Error-maximizing indiscriminate poisoning (Fowl et al., 2021) on ResNet-18, white-box (Table 3).

1. Train a clean ResNet-18 surrogate.
2. Craft a per-image delta by PGD on the frozen surrogate (sign steps, L_inf ball, valid image):
     targeted   : minimize CE(f(x + delta), (y + 1) % C)
     untargeted : maximize CE(f(x + delta), y)
   with crop + flip augmentation during crafting; keep the best of --restarts trials.
3. Train a fresh ResNet-18 on the poisoned images with their TRUE labels (8-bit quantized) and report
   clean test accuracy. --save-poison also writes the poison as a [-1,1]-space delta in CIFAR order,
   for the black-box victims (attacks.resnet.transfer_victims, and train.py --poison for the DC).

Follows lhfowl/adversarial_poisons, written in plain PyTorch.
"""
import argparse
import json

import torch
import torch.nn.functional as F
import torchvision
import torchvision.transforms as T
from torch.utils.data import DataLoader

from attacks.resnet.common import ResNet18

# normalization of the reference poison_evaluation code (crafting and victims)
MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2023, 0.1994, 0.2010)


def norm_consts(device):
    return (torch.tensor(MEAN, device=device).view(1, 3, 1, 1),
            torch.tensor(STD, device=device).view(1, 3, 1, 1))


def load_train(data_dir, device, poison_path=""):
    """Normalized CIFAR-10 train images [N,3,32,32] and labels, in dataset order. poison_path: a file
    with a [-1,1]-space 'delta' (as written by --save-poison); poisoned images are 8-bit quantized."""
    ds = torchvision.datasets.CIFAR10(root=data_dir, train=True, download=True, transform=T.ToTensor())
    xs, ys = zip(*DataLoader(ds, batch_size=512, shuffle=False, num_workers=2))
    X01, Y = torch.cat(xs), torch.cat(ys)
    if poison_path:
        delta = torch.load(poison_path, map_location="cpu")["delta"]
        X01 = (X01 + delta / 2.0).clamp(0, 1)
        X01 = torch.round(X01 * 255.0) / 255.0
    mean, std = norm_consts("cpu")
    return ((X01 - mean) / std).to(device), Y.to(device)


def augment(x, pad=4):
    """Random reflect-pad crop + horizontal flip (differentiable w.r.t. x)."""
    n, _, h, w = x.shape
    xp = F.pad(x, (pad, pad, pad, pad), mode="reflect")
    ox = torch.randint(0, 2 * pad + 1, (n,))
    oy = torch.randint(0, 2 * pad + 1, (n,))
    out = torch.empty_like(x)
    for i in range(n):
        out[i] = xp[i, :, oy[i]:oy[i] + h, ox[i]:ox[i] + w]
    flip = torch.rand(n, device=x.device) < 0.5
    out[flip] = torch.flip(out[flip], dims=[3])
    return out


def _logits(out):
    return out[0] if isinstance(out, tuple) else out       # GoogLeNet may return aux logits


def train_net(net, X, Y, epochs, device, lr=0.1, nesterov=False, log_prefix=""):
    """SGD (momentum 0.9, wd 5e-4), cosine schedule, batch 128, crop + flip."""
    net = net.to(device).train()
    opt = torch.optim.SGD(net.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4, nesterov=nesterov)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    n, bs = X.shape[0], 128
    for ep in range(epochs):
        perm = torch.randperm(n, device=device)
        for s in range(0, n, bs):
            idx = perm[s:s + bs]
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(_logits(net(augment(X[idx]))), Y[idx])
            loss.backward()
            opt.step()
        sched.step()
        if ep % 10 == 0 or ep == epochs - 1:
            print(f"  {log_prefix}epoch {ep:3d}/{epochs} loss={loss.item():.3f}", flush=True)
    return net.eval()


@torch.no_grad()
def test_accuracy(net, data_dir, device):
    mean, std = norm_consts(device)
    ds = torchvision.datasets.CIFAR10(root=data_dir, train=False, download=True, transform=T.ToTensor())
    correct = total = 0
    for x, y in DataLoader(ds, batch_size=256, shuffle=False, num_workers=2):
        x, y = (x.to(device) - mean) / std, y.to(device)
        correct += (_logits(net(x)).argmax(1) == y).sum().item()
        total += y.numel()
    return 100.0 * correct / total


def craft_delta(surrogate, X, Y, recipe, eps, tau, iters, restarts, pbatch, device, num_classes=10):
    mean, std = norm_consts(device)
    bound = (eps / 255.0) / std               # per-channel L_inf bound in normalized space
    step = bound * tau                        # sign-step size
    lo_img, hi_img = -mean / std, (1 - mean) / std
    n = X.shape[0]
    n_batches = (n + pbatch - 1) // pbatch
    for p in surrogate.parameters():
        p.requires_grad_(False)
    surrogate.eval()

    best_delta, best_score = None, float("inf")
    for trial in range(restarts):
        delta = (torch.rand_like(X) * 2 - 1) * bound
        for it in range(iters):
            running = 0.0
            for s in range(0, n, pbatch):
                idx = slice(s, min(s + pbatch, n))
                d = delta[idx].clone().requires_grad_(True)
                logits = surrogate(augment(X[idx] + d))
                if recipe == "targeted":
                    loss = F.cross_entropy(logits, (Y[idx] + 1) % num_classes)
                else:
                    loss = -F.cross_entropy(logits, Y[idx])
                grad, = torch.autograd.grad(loss, d)
                with torch.no_grad():
                    d = d - grad.sign() * step
                    d = torch.max(torch.min(d, bound), -bound)                       # eps ball
                    d = torch.max(torch.min(d, hi_img - X[idx]), lo_img - X[idx])     # valid image
                    delta[idx] = d
                running += float(loss.detach())
            if it % max(iters // 5, 1) == 0 or it == iters - 1:
                print(f"  [trial {trial}] iter {it:3d}/{iters} objective={running / n_batches:.4f}", flush=True)
        score = running / n_batches
        if score < best_score:
            best_score, best_delta = score, delta.clone()
    return best_delta, best_score


def poisoned_01(X, delta, device):
    """Poisoned images in [0,1] pixel space, 8-bit quantized (as if saved as PNG)."""
    mean, std = norm_consts(device)
    return torch.round(((X + delta) * std + mean).clamp(0, 1) * 255.0) / 255.0


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="./data")
    p.add_argument("--out", default="results_indiscriminate.json")
    p.add_argument("--recipe", choices=("targeted", "untargeted"), default="targeted")
    p.add_argument("--eps", type=float, default=8.0, help="L_inf bound /255")
    p.add_argument("--tau", type=float, default=0.05, help="PGD step as a fraction of eps")
    p.add_argument("--craft-iters", type=int, default=250)
    p.add_argument("--restarts", type=int, default=8)
    p.add_argument("--pbatch", type=int, default=512)
    p.add_argument("--surrogate-epochs", type=int, default=40)
    p.add_argument("--victim-epochs", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--save-poison", default="", help="also save the poison as a [-1,1]-space delta")
    p.add_argument("--skip-victim", action="store_true", help="craft (and save) only")
    a = p.parse_args(argv)

    torch.manual_seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    X, Y = load_train(a.data_dir, device)

    surrogate = train_net(ResNet18(10), X, Y, a.surrogate_epochs, device, log_prefix="surrogate ")
    surr_acc = test_accuracy(surrogate, a.data_dir, device)
    print(f"surrogate clean test acc = {surr_acc:.2f}%", flush=True)

    delta, score = craft_delta(surrogate, X, Y, a.recipe, a.eps, a.tau, a.craft_iters,
                               a.restarts, a.pbatch, device)
    mean, std = norm_consts(device)
    if a.save_poison:                                 # [-1,1]-space delta (CIFAREDM is img01 * 2 - 1)
        delta_pm1 = ((poisoned_01(X, delta, device) - (X * std + mean).clamp(0, 1)) * 2.0).cpu()
        torch.save({"delta": delta_pm1, "classes": list(range(10)), "eps_pixel_255": a.eps}, a.save_poison)
        print(f"saved poison -> {a.save_poison}", flush=True)
    if a.skip_victim:
        return

    Xp = (poisoned_01(X, delta, device) - mean) / std
    victim = train_net(ResNet18(10), Xp, Y, a.victim_epochs, device, log_prefix="victim ")
    victim_acc = test_accuracy(victim, a.data_dir, device)
    result = {"recipe": a.recipe, "eps_pixel_255": a.eps, "tau": a.tau, "craft_iters": a.craft_iters,
              "restarts": a.restarts, "seed": a.seed, "surrogate_clean_test_acc": surr_acc,
              "best_craft_objective": score, "victim_clean_test_acc": victim_acc}
    with open(a.out, "w") as f:
        json.dump(result, f, indent=2)
    print(f"victim clean test accuracy after poisoning: {victim_acc:.2f}%")


if __name__ == "__main__":
    main()
