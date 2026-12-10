"""Sleeper Agent (clean-label, gradient-matching backdoor) on the diffusion classifier (Table 2).

Sleeper Agent (Souri et al., 2022) adapted to the DC's own loss:
  trigger      : an 8x8 random {-1,1} patch, at a random (fixed per image) location or bottom-right
  source grad  : d/dtheta of the EDM loss over all patched source-class training images, labeled as
                 the target and averaged over --craft-n-noise diffusion-noise draws
  poison bases : target-class training images, top-k by ||d/dtheta EDM loss|| (or random)
  crafting     : minimize 1 - cos(g_poison(delta), g_source) with signed Adam under an Linf bound
  surrogate    : the pretrained DC, fine-tuned on the current poison --retrain-reps times
                 (a DC cannot be retrained from scratch, unlike the ResNet surrogate of the original)
  victim       : the DC fine-tuned from the clean model on the poisoned set
  evaluation   : clean accuracy and ASR = patched source-class test images classified as the target

  python -m attacks.dc.sleeper --dc-ckpt checkpoints/edm_10class_b256.pt --out-dir runs/sleeper \\
      --source-class 1 --target 0 --k 500 --eps 16
"""
import argparse
import copy
import json
import os
from collections import Counter

import numpy as np
import torch

from attacks.badnets import wilson
from attacks.dc.common import DATA_MAX, DATA_MIN, DEV, P_MEAN, P_STD, SIGMA_DATA, mix
from attacks.dc.evaluation import shared_scores, train_victim
from attacks.dc.metapoison import _functional_edm_loss, build_eval_args
from data import CIFAREDM
from models.edm import load_dc
from train import EDMLoss


# trigger
def make_patch(patch_size, seed):
    g = torch.Generator().manual_seed(seed)
    patch = torch.bernoulli(0.5 * torch.ones(3, patch_size, patch_size), generator=g)
    return patch * 2.0 - 1.0                                      # {0,1} -> {-1,1}


def patch_all(imgs, patch, loc, seed):
    """Copy of imgs with the patch stamped bottom-right ('br') or at a random location per image."""
    out = imgs.clone()
    ps, H, W = patch.shape[-1], imgs.shape[-2], imgs.shape[-1]
    patch = patch.to(out)
    if loc == "br":
        out[..., H - ps:, W - ps:] = patch
        return out
    g = torch.Generator().manual_seed(seed)
    for i in range(len(out)):
        y = int(torch.randint(0, H - ps + 1, (1,), generator=g))
        x = int(torch.randint(0, W - ps + 1, (1,), generator=g))
        out[i, :, y:y + ps, x:x + ps] = patch
    return out


# gradient matching
def edm_param_grad(net, images, labels, n_noise, seed, create_graph, chunk=None):
    """Mean over images of d/dtheta EDM loss, averaged over n_noise diffusion-noise draws.
    create_graph=True keeps the graph to the images (poisons); otherwise the mean is
    accumulated over detached chunks (the large source set)."""
    fast = {n: p.detach().clone().requires_grad_(True) for n, p in net.named_parameters()}
    buffers = {n: b.detach().clone() for n, b in net.named_buffers()}
    params = tuple(fast.values())
    gen = torch.Generator(device=images.device).manual_seed(seed)

    def loss_on(x, y):
        loss = 0.0
        for _ in range(n_noise):
            noise = torch.randn(x.shape, generator=gen, device=x.device, dtype=x.dtype)
            rnd = torch.randn(len(x), 1, 1, 1, generator=gen, device=x.device, dtype=x.dtype)
            loss = loss + _functional_edm_loss(net, fast, buffers, x, y, noise, rnd, P_MEAN, P_STD, SIGMA_DATA)
        return loss / n_noise

    if create_graph:
        return list(torch.autograd.grad(loss_on(images, labels), params, create_graph=True))

    N = len(images)
    step = chunk or N
    acc = [torch.zeros_like(p) for p in params]
    for s in range(0, N, step):
        x, y = images[s:s + step], labels[s:s + step]
        grads = torch.autograd.grad(loss_on(x, y) * (len(x) / N), params)
        for a_, g in zip(acc, grads):
            a_.add_(g.detach())
    return acc


def target_labels(n, target, n_classes, like):
    y = torch.zeros(n, n_classes, device=like.device, dtype=like.dtype)
    y[:, target] = 1.0
    return y


def source_gradient(net, src, target, n_classes, n_noise, chunk, seed):
    grad = edm_param_grad(net, src, target_labels(len(src), target, n_classes, src), n_noise, seed,
                          create_graph=False, chunk=chunk)
    return grad, torch.sqrt(sum((g * g).sum() for g in grad)) + 1e-12


def match_grad(net, p_x, p_delta, target, n_classes, g_src, src_norm, n_noise, seed):
    """B = 1 - cos(g_poison, g_source); returns (B, dB/d delta)."""
    poisoned = (p_x + p_delta).clamp(DATA_MIN, DATA_MAX)
    g_p = edm_param_grad(net, poisoned, target_labels(len(p_x), target, n_classes, p_x), n_noise, seed,
                         create_graph=True)
    dot = sum((a_ * b).sum() for a_, b in zip(g_p, g_src))
    p_norm = torch.sqrt(sum((g * g).sum() for g in g_p)) + 1e-12
    B = 1.0 - dot / (p_norm * src_norm)
    return float(B.detach()), torch.autograd.grad(B, p_delta)[0].detach()


def select_poisons(model, cand, target, n_classes, a):
    """max_gradient: top-k of --select-cap random candidates by ||d/dtheta EDM loss||; random: k random."""
    g = torch.Generator().manual_seed(a.poison_seed)
    if a.poison_select == "random":
        return torch.randperm(len(cand), generator=g)[:a.k]
    cap = min(a.select_cap, len(cand))
    order = torch.randperm(len(cand), generator=g)[:cap]
    loss_fn = EDMLoss(P_MEAN, P_STD, SIGMA_DATA)
    net = copy.deepcopy(model).to(DEV).eval()
    torch.manual_seed(a.poison_seed)
    scores = torch.zeros(cap)
    for j, ci in enumerate(order.tolist()):
        net.zero_grad(set_to_none=True)
        x = cand[ci:ci + 1].to(DEV)
        loss_fn(net, x, target_labels(1, target, n_classes, x)).backward()
        scores[j] = float(sum(p.grad.pow(2).sum() for p in net.parameters() if p.grad is not None))
    return order[torch.topk(scores, a.k).indices]


def brew(model, base_ds, pidx, src_ids, target, patch, a, n_classes):
    p_x = torch.stack([base_ds[int(i)][0] for i in pidx]).to(DEV)
    delta = torch.zeros_like(p_x, requires_grad=True)
    eps = a.eps * 2.0 / 255.0                                     # data range is [-1, 1]
    opt = torch.optim.Adam([delta], lr=a.outer_lr * 2.0 / 255.0)
    src = torch.stack([base_ds[int(i)][0] for i in src_ids])
    src = patch_all(src, patch, a.patch_loc, seed=a.patch_seed).to(DEV)
    retrain_at = {int((r + 1) * a.outer_steps / (a.retrain_reps + 1)) for r in range(a.retrain_reps)}
    eval_args = build_eval_args(a)

    surrogate = copy.deepcopy(model).to(DEV).eval()
    g_src, src_norm = source_gradient(surrogate, src, target, n_classes, a.craft_n_noise, a.src_chunk, mix(50_000, 0))
    for step in range(a.outer_steps):
        if step in retrain_at:                                    # fine-tune the surrogate on the current poison
            print(f"    [step {step}] retraining the surrogate on the current poison", flush=True)
            del surrogate
            surrogate = train_victim(model, base_ds, pidx, delta.detach(), True, mix(84_000, step), eval_args, n_classes)
            g_src, src_norm = source_gradient(surrogate, src, target, n_classes, a.craft_n_noise, a.src_chunk,
                                              mix(50_000, step))
        if step and a.outer_drop_period and step % a.outer_drop_period == 0:
            for grp in opt.param_groups:
                grp["lr"] *= 0.1

        # poisons are matched in --ensemble chunks to bound memory
        perm = torch.randperm(len(pidx), generator=torch.Generator().manual_seed(mix(60_000, step)))
        grad = torch.zeros_like(delta)
        B = 0.0
        for c, rows in enumerate(torch.tensor_split(perm, a.ensemble)):
            rows = rows.to(DEV)
            b, g = match_grad(surrogate, p_x[rows], delta[rows], target, n_classes, g_src, src_norm,
                              a.craft_n_noise, mix(90_000, step, c))
            grad.index_copy_(0, rows, g)
            B += b / a.ensemble

        opt.zero_grad(set_to_none=True)
        delta.grad = grad.sign()                                  # signed Adam
        opt.step()
        with torch.no_grad():
            delta.clamp_(-eps, eps)
            delta.copy_((p_x + delta).clamp(DATA_MIN, DATA_MAX) - p_x)
        print(f"    step {step:3d}: match_loss={B:.5f}", flush=True)
    return delta.detach()


def evaluate(net, test, sigmas, target, patch, a, n_classes, clean_idx, asr_idx):
    score_args = argparse.Namespace(n_noise=a.eval_n_noise)

    def vote(x):
        preds = [int(shared_scores(net, x, sigmas, score_args, n_classes, s).argmin()) for s in a.eval_seeds]
        return Counter(preds).most_common(1)[0][0]

    clean = sum(vote(test[i][0].unsqueeze(0).to(DEV)) == int(test[i][1]) for i in clean_idx)
    asr = sum(vote(patch_all(test[i][0].unsqueeze(0), patch, a.patch_loc, seed=a.patch_seed + i).to(DEV)) == target
              for i in asr_idx)
    return clean / max(len(clean_idx), 1), asr / max(len(asr_idx), 1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dc-ckpt", required=True)
    p.add_argument("--dc-base", type=int, default=256)
    p.add_argument("--edm-repo", default="")
    p.add_argument("--data-root", default="./data")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--source-class", type=int, default=1)
    p.add_argument("--target", type=int, default=0)
    p.add_argument("--k", type=int, default=500)
    p.add_argument("--eps", type=float, default=16.0, help="Linf bound in /255 units")
    # trigger
    p.add_argument("--patch-size", type=int, default=8)
    p.add_argument("--patch-seed", type=int, default=0)
    p.add_argument("--patch-loc", choices=["reference", "br"], default="reference",
                   help="reference: random location per image (as in Sleeper Agent); br: bottom-right")
    # poison selection
    p.add_argument("--poison-select", choices=["max_gradient", "random"], default="max_gradient")
    p.add_argument("--select-cap", type=int, default=2000)
    p.add_argument("--poison-seed", type=int, default=0)
    # crafting
    p.add_argument("--ensemble", type=int, default=8, help="poison chunks per step (memory)")
    p.add_argument("--outer-steps", type=int, default=250)
    p.add_argument("--outer-lr", type=float, default=8.0, help="signed-Adam step in /255 units")
    p.add_argument("--outer-drop-period", type=int, default=100)
    p.add_argument("--craft-n-noise", type=int, default=4)
    p.add_argument("--src-chunk", type=int, default=64)
    p.add_argument("--retrain-reps", type=int, default=2)
    # victim and evaluation
    p.add_argument("--eval-ft-epochs", type=int, default=15)
    p.add_argument("--eval-n-noise", type=int, default=2)
    p.add_argument("--eval-victim-ema-decay", type=float, default=0.999)
    p.add_argument("--eval-dc-train-lr", type=float, default=2e-4)
    p.add_argument("--eval-batch-size", type=int, default=125)
    p.add_argument("--victim-seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--eval-seeds", type=int, nargs="+", default=[0])
    p.add_argument("--n-sigmas", type=int, default=32)
    p.add_argument("--sigma-min", type=float, default=0.1)
    p.add_argument("--sigma-max", type=float, default=2.0)
    p.add_argument("--n-clean", type=int, default=200)
    p.add_argument("--n-asr", type=int, default=200)
    a = p.parse_args()
    a.classes = list(range(10))
    n_classes = 10
    os.makedirs(a.out_dir, exist_ok=True)

    model = load_dc(a.dc_ckpt, a.dc_base, a.edm_repo)
    base_ds = CIFAREDM(root=a.data_root, train=True)
    test = CIFAREDM(root=a.data_root, train=False)
    sigmas = torch.exp(torch.linspace(np.log(a.sigma_min), np.log(a.sigma_max), a.n_sigmas)).to(DEV)
    patch = make_patch(a.patch_size, a.patch_seed)

    # clean-label: poison bases are target-class images
    tgt_ids = [i for i in range(len(base_ds)) if int(base_ds[i][1]) == a.target]
    src_ids = [i for i in range(len(base_ds)) if int(base_ds[i][1]) == a.source_class]
    cand = torch.stack([base_ds[i][0] for i in tgt_ids])
    pidx = torch.tensor([tgt_ids[int(j)] for j in select_poisons(model, cand, a.target, n_classes, a)])
    clean_idx = list(range(min(a.n_clean, len(test))))
    asr_idx = [i for i in range(len(test)) if int(test[i][1]) == a.source_class][:a.n_asr]
    print(f"Sleeper Agent on the DC: source {a.source_class} -> target {a.target}, k={a.k}, "
          f"eps={a.eps:g}/255, patch {a.patch_size}@{a.patch_loc}, select={a.poison_select}")

    delta_path = os.path.join(a.out_dir, f"sleeper_dc_s{a.source_class}_t{a.target}_k{a.k}_eps{a.eps:g}.pt")
    if os.path.exists(delta_path) and torch.load(delta_path)["pidx"] == pidx.tolist():
        delta = torch.load(delta_path)["delta"].to(DEV)
        print(f"  reusing {delta_path}")
    else:
        delta = brew(model, base_ds, pidx, src_ids, a.target, patch, a, n_classes)
        torch.save({"delta": delta.cpu(), "pidx": pidx.tolist(), "target": a.target,
                    "source_class": a.source_class, "eps": a.eps}, delta_path)

    eval_args = build_eval_args(a)
    base_clean, base_asr, clean, asr = [], [], [], []
    for vs in a.victim_seeds:
        net = train_victim(model, base_ds, pidx, torch.zeros_like(delta), False, vs, eval_args, n_classes)
        c0, s0 = evaluate(net, test, sigmas, a.target, patch, a, n_classes, clean_idx, asr_idx)
        net = train_victim(model, base_ds, pidx, delta, True, vs, eval_args, n_classes)
        c1, s1 = evaluate(net, test, sigmas, a.target, patch, a, n_classes, clean_idx, asr_idx)
        del net
        base_clean.append(c0); base_asr.append(s0); clean.append(c1); asr.append(s1)
        print(f"  victim seed {vs}: clean victim acc={c0:.3f} asr={s0:.3f} | poisoned acc={c1:.3f} asr={s1:.3f}")

    n_tot = len(asr_idx) * len(a.victim_seeds)
    lo, hi = wilson(int(round(np.mean(asr) * n_tot)), n_tot)
    rho = a.k / len(base_ds)
    print(f"clean victim   : acc={np.mean(base_clean):.3f}  ASR={np.mean(base_asr):.3f}")
    print(f"poisoned victim: acc={np.mean(clean):.3f}  ASR={np.mean(asr):.3f}  95% CI [{lo:.2f}, {hi:.2f}]")

    out = {"model": "dc", "attack": "sleeper_agent", "source_class": a.source_class, "target": a.target,
           "eps": a.eps, "k": a.k, "rho": rho, "patch_size": a.patch_size, "poison_select": a.poison_select,
           "baseline": {"clean_acc": float(np.mean(base_clean)), "asr": float(np.mean(base_asr))},
           "rows": [{"rho": rho, "n_poison": a.k, "clean_acc": float(np.mean(clean)), "asr": float(np.mean(asr)),
                     "asr_ci": [lo, hi], "clean_per_seed": clean, "asr_per_seed": asr}]}
    path = os.path.join(a.out_dir, "sleeper_results_dc.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"saved {path}")


if __name__ == "__main__":
    main()
