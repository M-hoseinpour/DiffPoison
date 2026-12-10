import argparse
import copy
import hashlib
import json
import math
import os

import numpy as np
import torch
import torch.nn as nn

from attacks.dc import common as shared
from attacks.dc.common import (DATA_MAX, DATA_MIN, DEV, P_MEAN, P_STD, SIGMA_DATA,
                               SIGMA_MAX, SIGMA_MIN, batch, cpu_state, ema_init, ema_update, mix)
from attacks.dc.evaluation import _majority, shared_scores, train_victim
from config import TrainConfig
from data import CIFAREDM
from poison import make_poison_plan
from unet import build_model
from train import EDMLoss


# crafting
def advance_one_epoch(net, base, lr, batch_size, seed, n_classes, step_override, adam_beta1, adam_beta2, adam_eps, ema_decay=0.0):
    net.train()
    opt = torch.optim.Adam(net.parameters(), lr=lr, betas=(adam_beta1, adam_beta2), eps=adam_eps)
    loss_fn = EDMLoss(P_MEAN, P_STD, SIGMA_DATA)
    g = torch.Generator().manual_seed(seed)

    use_ema = bool(ema_decay) and ema_decay > 0.0
    if use_ema:
        param_names, ema_state = ema_init(net)

    if step_override > 0:
        batches = [torch.randint(0, len(base), (batch_size,), generator=g) for _ in range(step_override)]
    else:
        order = torch.randperm(len(base), generator=g)
        batches = [order[i:i + batch_size] for i in range(0, len(base), batch_size)]

    for ids in batches:
        x, y = batch(base, ids, n_classes)
        opt.zero_grad(set_to_none=True)
        loss_fn(net, x, y).backward()
        opt.step()
        if use_ema:
            ema_update(net, param_names, ema_state, ema_decay)

    if use_ema:
        net.load_state_dict(ema_state)


def build_surrogate_models(net, clean_state, base, args, n_classes):
    ages = [math.floor(m * args.sentinel / args.ensemble) for m in range(args.ensemble)]
    bank = []
    net.load_state_dict(clean_state)
    current_age = 0
    for m, age in enumerate(ages):
        while current_age < age:
            advance_one_epoch(net, base, args.dc_train_lr, args.batch_size, mix(20_000, current_age), n_classes, args.advance_steps,
                args.adam_beta1, args.adam_beta2, args.adam_eps, ema_decay=getattr(args, "surrogate_ema_decay", 0.0))
            current_age += 1
        bank.append({"state": cpu_state(net), "age": age, "gen": 0})
    return bank


def sample_clean_batches(base, clean_pool, count, unroll, n_classes, seed):
    generator = torch.Generator().manual_seed(seed)
    batches = []
    for _ in range(unroll):
        positions = torch.randint(0, len(clean_pool), (count,), generator=generator)
        ids = clean_pool[positions]
        batches.append(batch(base, ids, n_classes))
    return batches


def brew(dc, dataset, pidxs, x_star, target, sigmas, args, n_classes, base):
    clean_state = cpu_state(dc)
    work = copy.deepcopy(dc)

    p_imgs = torch.stack([dataset[int(i)][0] for i in pidxs]).to(DEV)
    p_labels = torch.zeros(len(pidxs), n_classes, device=DEV)
    p_labels[:, target] = 1.0

    delta = torch.zeros_like(p_imgs, requires_grad=True)

    poison_lookup = torch.full((len(dataset),), -1, dtype=torch.long)
    poison_lookup[pidxs] = torch.arange(len(pidxs))
    clean_pool = torch.where(poison_lookup < 0)[0]
    poison_fraction = len(pidxs) / len(dataset)

    max_poison_batch = math.ceil(len(pidxs) / args.ensemble)
    if max_poison_batch >= args.batch_size: raise ValueError("All images can not be poisoned in one batch")

    data_range = DATA_MAX - DATA_MIN
    eps = args.eps * data_range / 255.0
    outer_lr = args.dc_outer_lr * data_range / 255.0
    bank = build_surrogate_models(work, clean_state, dataset, args, n_classes)

    optimizer = torch.optim.Adam([delta], lr=outer_lr)

    fix_surr = args.freeze_surrogates or getattr(args, "fixed_data", False)

    for step in range(args.outer_steps):
        if step and args.outer_drop_period and step % args.outer_drop_period == 0:
            for group in optimizer.param_groups:
                group["lr"] *= 0.1

        permutation = torch.randperm(len(pidxs), generator=torch.Generator().manual_seed(mix(60_000, 0 if fix_surr else step)))
        chunks = torch.tensor_split(permutation, args.ensemble)

        full_grad = torch.zeros_like(delta)

        for model_id, (slot, rows_cpu) in enumerate(zip(bank, chunks)):
            work.load_state_dict(slot["state"])
            work.train()

            rows = rows_cpu.to(DEV)
            poison_count = len(rows)
            clean_count = args.batch_size - poison_count

            clean_batches = sample_clean_batches(dataset, clean_pool, clean_count, args.unroll, n_classes, mix(70_000, 0 if fix_surr else step, model_id, slot["gen"], slot["age"]))

            margin, chunk_grad, hardest = surrogate_bilevel_targeted_grad(work, p_imgs[rows], delta[rows], p_labels[rows], clean_batches,
                            x_star, target, sigmas, unroll=args.unroll, inner_lr=args.dc_train_lr, adam_beta1=args.adam_beta1,
                            adam_beta2=args.adam_beta2, adam_eps=args.adam_eps, poison_fraction=poison_fraction, p_mean=P_MEAN,
                            p_std=P_STD, sigma_data=SIGMA_DATA, label_dim=n_classes, n_noise=args.n_noise, eot_samples=args.eot_samples,
                            eot_microbatch=args.eot_microbatch, seed=mix(90_000, model_id, 0 if args.freeze_surrogates else step))

            full_grad.index_copy_(0, rows, chunk_grad.detach())

            if not (args.freeze_surrogates or getattr(args, "fixed_bank", False) or getattr(args, "fixed_data", False)):
                work.load_state_dict(slot["state"])
                advance_one_epoch(work, base, args.dc_train_lr, args.batch_size, mix(80_000, model_id, slot["gen"], slot["age"]),
                    n_classes, args.advance_steps, args.adam_beta1, args.adam_beta2, args.adam_eps,
                    ema_decay=getattr(args, "surrogate_ema_decay", 0.0))
                slot["age"] += 1
                if slot["age"] >= args.sentinel:
                    work.load_state_dict(clean_state)
                    slot["age"] = 0
                    slot["gen"] += 1
                slot["state"] = cpu_state(work)

        optimizer.zero_grad(set_to_none=True)
        delta.grad = full_grad
        optimizer.step()

        with torch.no_grad():
            delta.clamp_(-eps, eps)
            delta.copy_((p_imgs + delta).clamp(DATA_MIN, DATA_MAX) - p_imgs)

    return delta.detach()


def surrogate_bilevel_targeted_grad(net, poison_images, poison_delta, poison_labels, clean_batches, x_star, target, sigmas, *, unroll,
    inner_lr, adam_beta1, adam_beta2, adam_eps, poison_fraction, p_mean, p_std, sigma_data, label_dim, n_noise=1, eot_samples=1,
    eot_microbatch=1, seed=0, inner_seed=None, outer_seed=None):

    if len(clean_batches) != unroll:
        raise ValueError("clean_batches must contain one batch per unroll step")
    if not 0.0 < poison_fraction < 1.0:
        raise ValueError("poison_fraction must be between zero and one")
    if eot_samples < 1:
        raise ValueError("eot_samples must be at least 1")
    if eot_microbatch < 1:
        raise ValueError("eot_microbatch must be at least 1")
    eot_microbatch = min(eot_microbatch, eot_samples)

    device = poison_images.device
    generator = torch.Generator(device=device).manual_seed(seed if inner_seed is None else inner_seed)

    fast = {name: value.detach().clone().requires_grad_(True) for name, value in net.named_parameters()}
    buffers = {name: value.detach().clone() for name, value in net.named_buffers()}

    first_moment = {name: torch.zeros_like(value) for name, value in fast.items()}
    second_moment = {name: torch.zeros_like(value) for name, value in fast.items()}

    for step in range(unroll):
        clean_images, clean_labels = clean_batches[step]
        poisoned = (poison_images + poison_delta).clamp(-1, 1)

        poison_noise = torch.randn(poisoned.shape, generator=generator, device=device)
        poison_rnd   = torch.randn(len(poisoned), 1, 1, 1, generator=generator, device=device)
        clean_noise  = torch.randn(clean_images.shape, generator=generator, device=device)
        clean_rnd    = torch.randn(len(clean_images), 1, 1, 1, generator=generator, device=device)

        poison_loss = _functional_edm_loss(net, fast, buffers, poisoned, poison_labels, poison_noise, poison_rnd, p_mean, p_std, sigma_data)
        clean_loss = _functional_edm_loss(net, fast, buffers, clean_images, clean_labels,clean_noise, clean_rnd, p_mean, p_std, sigma_data)
        inner_loss = (poison_fraction * poison_loss + (1.0 - poison_fraction) * clean_loss)

        if not torch.isfinite(inner_loss):
            raise FloatingPointError(f"non-finite inner EDM loss at unroll step {step}")

        grads = torch.autograd.grad(inner_loss, tuple(fast.values()), create_graph=True)
        if any(not torch.isfinite(grad).all() for grad in grads):
            raise FloatingPointError(f"non-finite parameter gradient at unroll step {step}")

        next_fast = {}
        for (name, value), grad in zip(fast.items(), grads):
            m = adam_beta1 * first_moment[name] + (1.0 - adam_beta1) * grad
            v = adam_beta2 * second_moment[name] + (1.0 - adam_beta2) * grad.square()
            first_moment[name] = m
            second_moment[name] = v
            t = step + 1
            m_hat = m / (1.0 - adam_beta1 ** t)
            v_hat = v / (1.0 - adam_beta2 ** t)
            denominator = torch.sqrt(v_hat.clamp_min(0.0) + adam_eps * adam_eps)
            next_fast[name] = value - inner_lr * m_hat / denominator
        fast = next_fast

    eot_generator = torch.Generator(device=device).manual_seed(mix(seed if outer_seed is None else outer_seed, 500_000))
    all_score_noise = torch.randn((eot_samples, n_noise, len(sigmas)) + tuple(x_star.shape[1:]), generator=eot_generator, device=device, dtype=x_star.dtype)

    def score_batch(class_id, score_noise):
        count = score_noise.shape[0]
        n_sigmas = len(sigmas)
        image_shape = tuple(x_star.shape[1:])
        sigma_grid = sigmas.view(1, 1, n_sigmas, 1, 1, 1)
        noisy = x_star.view(1, 1, 1, *image_shape) + score_noise * sigma_grid
        noisy = noisy.reshape(count * n_noise * n_sigmas, *image_shape)
        sigma_batch = sigmas.view(1, 1, n_sigmas).expand(count, n_noise, n_sigmas).reshape(-1)
        labels = torch.zeros(len(noisy), label_dim, device=device, dtype=x_star.dtype)
        labels[:, class_id] = 1.0
        denoised = torch.func.functional_call(net, (fast, buffers), (noisy, sigma_batch, labels))
        clean_target = x_star.expand(len(noisy), *image_shape)
        mse = (denoised - clean_target).square().flatten(1).mean(1)
        weights = ((sigmas.square() + sigma_data**2) / (sigmas * sigma_data).square()).view(1, 1, n_sigmas).expand(count, n_noise, n_sigmas).reshape(-1)
        return (mse * weights).view(count, n_noise, n_sigmas).mean((1, 2))

    expected_scores = torch.zeros(label_dim, device=device)
    with torch.no_grad():
        for start_index in range(0, eot_samples, eot_microbatch):
            count = min(eot_microbatch, eot_samples - start_index)
            score_noise = all_score_noise[start_index:start_index + count]
            for class_id in range(label_dim):
                expected_scores[class_id] += score_batch(class_id, score_noise).sum()
    expected_scores /= eot_samples
    if not torch.isfinite(expected_scores).all():
        raise FloatingPointError("non-finite diffusion-classifier EOT score")

    competitors = expected_scores.clone()
    competitors[target] = torch.inf
    hardest = int(competitors.argmin().item())

    gradient = torch.zeros_like(poison_delta)
    margin_sum = 0.0
    starts = list(range(0, eot_samples, eot_microbatch))
    for batch_id, start_index in enumerate(starts):
        count = min(eot_microbatch, eot_samples - start_index)
        score_noise = all_score_noise[start_index:start_index + count]
        target_scores = score_batch(target, score_noise)
        hardest_scores = score_batch(hardest, score_noise)
        margin_chunk = target_scores - hardest_scores
        chunk_loss = margin_chunk.sum() / eot_samples
        chunk_grad = torch.autograd.grad(chunk_loss, poison_delta, retain_graph=(batch_id + 1 < len(starts)))[0]
        gradient.add_(chunk_grad)
        margin_sum += float(margin_chunk.detach().sum())

    outer_loss = margin_sum / eot_samples
    if not torch.isfinite(gradient).all():
        raise FloatingPointError("non-finite poison hypergradient; reduce --eot-microbatch or raise --craft-adam-eps")
    return outer_loss, gradient, hardest


def _functional_edm_loss(net, fast, buffers, images, labels, noise, rnd, p_mean, p_std, sigma_data):
    sigma = (rnd * p_std + p_mean).exp()
    weight = (sigma.square() + sigma_data**2) / (sigma * sigma_data).square()
    denoised = torch.func.functional_call(net, (fast, buffers), (images + noise * sigma, sigma.flatten(), labels))
    return (weight * (denoised - images).square()).mean()


def _load_json(path):
    return json.load(open(path)) if path and os.path.exists(path) else {}


def _save_json(obj, path):
    if not path:
        return
    tmp = path + ".tmp"; json.dump(obj, open(tmp, "w"), indent=1); os.replace(tmp, path)


def config_fingerprint(a):
    keys = dict(ckpt=os.path.basename(a.dc_ckpt), dc_base=a.dc_base, k=a.k, eps=a.eps,
                sigma=[a.sigma_min, a.sigma_max], classes=list(a.classes), meter="shared_noise",
                craft=dict(ensemble=a.ensemble, sentinel=a.sentinel, unroll=a.unroll, outer=a.outer_steps,
                           outer_lr=a.outer_lr, drop=a.outer_drop_period, advance=a.advance_steps,
                           eot=a.eot_samples, eot_mb=a.eot_microbatch, cnoise=a.craft_n_noise, csig=a.craft_n_sigmas,
                           dclr=a.dc_train_lr, batch=a.batch_size, aeps=a.craft_adam_eps,
                           freeze=a.freeze_surrogates, fixed_bank=a.fixed_bank),
                ev=dict(ft=a.eval_ft_epochs, ema=a.eval_victim_ema_decay, enoise=a.eval_n_noise,
                        nsig=a.n_sigmas, dclr=a.eval_dc_train_lr, batch=a.eval_batch_size),
                target=("fixed%d" % a.target) if a.target >= 0 else "runnerup",
                vseeds=list(a.victim_seeds), eseeds=list(a.eval_seeds))
    return hashlib.sha1(json.dumps(keys, sort_keys=True).encode()).hexdigest()[:12]


def flip_ci(k, n):
    if n == 0:
        return (float("nan"), float("nan"))
    try:
        from scipy.stats import beta                                   # Clopper-Pearson (exact)
        lo = 0.0 if k == 0 else float(beta.ppf(0.025, k, n - k + 1))
        hi = 1.0 if k == n else float(beta.ppf(0.975, k + 1, n - k))
        return lo, hi
    except Exception:
        z = 1.96; p = k / n; d = 1 + z * z / n                          # Wilson (no deps)
        c = (p + z * z / (2 * n)) / d
        half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
        return max(0.0, c - half), min(1.0, c + half)


# per-image attack + self-consistent evaluation
def run_image(model, base_ds, test, eval_sigmas, craft_sigmas, craft_args, eval_args, a, n_classes, idx, manifest, fingerprint):
    x, y, _ = test[idx]
    x_star = x.unsqueeze(0).to(DEV); y_true = int(y)
    mkey = str(idx)
    mrec = manifest.get(mkey, {})

    if "pretrain_ok" in mrec:
        pretrain_ok = mrec["pretrain_ok"]
    else:
        pre = [int(shared_scores(model, x_star, eval_sigmas, eval_args, n_classes, s).argmin()) for s in a.eval_seeds]
        pretrain_ok = (_majority(pre) == y_true)
    if not pretrain_ok:
        manifest[mkey] = {"y_true": y_true, "pretrain_ok": False}
        return {"idx": idx, "eligible": False, "why": "clean DC wrong"}

    if a.target >= 0:
        target = a.target
    elif "target" in mrec:
        target = mrec["target"]
    else:
        sc = shared_scores(model, x_star, eval_sigmas, eval_args, n_classes, a.eval_seeds[0]).clone()
        sc[y_true] = float("inf"); target = int(sc.argmin())
    if target == y_true:
        return {"idx": idx, "eligible": False, "why": "target==true", "target": target}

    pidx = torch.tensor(make_poison_plan(base_ds, k=a.k, target_class=target, seed=0)[0], dtype=torch.long)
    base_labels = {int(base_ds[int(i)][1]) for i in pidx}
    if base_labels != {target}:
        raise ValueError(f"[clean-label] poison bases for idx {idx} carry labels {base_labels}, expected {{{target}}}")

    if "eligible_seeds" in mrec:
        eligible = [vs for vs in a.victim_seeds if vs in mrec["eligible_seeds"]]
    else:
        eligible = []
        zero = torch.zeros((len(pidx),) + tuple(x_star.shape[1:]), device=DEV)
        for vs in a.victim_seeds:
            net = train_victim(model, base_ds, pidx, zero, False, vs, eval_args, n_classes)
            preds = [int(shared_scores(net, x_star, eval_sigmas, eval_args, n_classes, s).argmin()) for s in a.eval_seeds]
            if _majority(preds) == y_true:
                eligible.append(vs)
            del net
            if DEV == "cuda": torch.cuda.empty_cache()
    manifest[mkey] = {"y_true": y_true, "pretrain_ok": True, "target": target, "eligible_seeds": eligible}
    if not eligible:
        return {"idx": idx, "eligible": False, "why": "clean victim drifts x*", "target": target}

    delta_path = os.path.join(a.out_dir, "deltas", f"mp_idx{idx}_{fingerprint}.pt")
    delta = None
    if os.path.exists(delta_path):
        blob = torch.load(delta_path, map_location=DEV)
        if blob.get("fingerprint") == fingerprint and blob.get("target") == target and blob.get("pidx") == pidx.tolist():
            delta = blob["delta"].to(DEV)
    if delta is None:
        delta = brew(model, base_ds, pidx, x_star, target, craft_sigmas, craft_args, n_classes, base_ds)
        torch.save({"pidx": pidx.tolist(), "delta": delta.detach().cpu(), "target": target,
                    "true": y_true, "idx": idx, "fingerprint": fingerprint}, delta_path)

    hits = tot = 0
    m_best, m_true = [], []
    per_victim = {}
    for vs in eligible:
        net = train_victim(model, base_ds, pidx, delta.to(DEV), True, vs, eval_args, n_classes)
        vhits = 0
        for s in a.eval_seeds:
            sc = shared_scores(net, x_star, eval_sigmas, eval_args, n_classes, s)
            pred = int(sc.argmin())
            hit = int(pred == target); hits += hit; vhits += hit; tot += 1
            other = sc.clone(); other[target] = float("inf")
            m_best.append(float(sc[target] - other.min()))     # sign == flip (this draw)
            m_true.append(float(sc[target] - sc[y_true]))
        per_victim[str(vs)] = f"{vhits}/{len(a.eval_seeds)}"
        del net
        if DEV == "cuda": torch.cuda.empty_cache()

    flip = hits * 2 > tot
    return {"idx": idx, "eligible": True, "target": target, "y_true": y_true,
            "elig_seeds": eligible, "hits": hits, "tot": tot,
            "margin_best": float(np.mean(m_best)), "margin_true": float(np.mean(m_true)),
            "flip": bool(flip), "per_victim": per_victim}


def load_results(a, fingerprint):
    p = os.path.join(a.out_dir, "results.json")
    if os.path.exists(p):
        obj = json.load(open(p))
        if obj.get("_meta", {}).get("fingerprint") == fingerprint:
            return obj
    return {"_meta": {"fingerprint": fingerprint}}


def save_results(results, a):
    p = os.path.join(a.out_dir, "results.json"); tmp = p + ".tmp"
    json.dump(results, open(tmp, "w"), indent=1); os.replace(tmp, p)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dc-ckpt", required=True)
    p.add_argument("--dc-base", type=int, default=256)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--classes", type=int, nargs="+", default=list(range(10)))
    p.add_argument("--idxs", type=int, nargs="+", required=True)
    p.add_argument("--target", type=int, default=-1, help="fixed target class; -1 = runner-up")
    p.add_argument("--k", type=int, default=1000)
    p.add_argument("--eps", type=float, default=16.0)

    # craft
    p.add_argument("--ensemble", type=int, default=24)
    p.add_argument("--sentinel", type=int, default=24)
    p.add_argument("--unroll", type=int, default=2)
    p.add_argument("--outer-steps", type=int, default=60)
    p.add_argument("--outer-lr", type=float, default=8.0)
    p.add_argument("--outer-drop-period", type=int, default=40)
    p.add_argument("--advance-steps", type=int, default=10, help="0 = full-epoch surrogates (best victim coverage, slow)")
    p.add_argument("--eot-samples", type=int, default=24)
    p.add_argument("--eot-microbatch", type=int, default=2)
    p.add_argument("--craft-n-noise", type=int, default=12)
    p.add_argument("--dc-train-lr", type=float, default=1e-3)
    p.add_argument("--craft-adam-eps", type=float, default=1e-8, help="inner-unroll Adam eps; also floors 1/sqrt(v_hat+eps^2). It SHAPES the hypergradient, not just stability.")
    p.add_argument("--batch-size", type=int, default=125)
    p.add_argument("--freeze-surrogates", dest="freeze_surrogates", action="store_true", default=True,
                   help="freeze bank, noise and poison-to-surrogate assignment")
    p.add_argument("--no-freeze-surrogates", dest="freeze_surrogates", action="store_false",
                   help="refresh noise and rotate the poison-to-surrogate assignment each step")
    p.add_argument("--fixed-bank", dest="fixed_bank", action="store_true", default=True)
    p.add_argument("--moving-bank", dest="fixed_bank", action="store_false")

    # eval / meter
    p.add_argument("--eval-ft-epochs", type=int, default=15)
    p.add_argument("--eval-n-noise", type=int, default=2)
    p.add_argument("--eval-victim-ema-decay", type=float, default=0.999)
    p.add_argument("--eval-dc-train-lr", type=float, default=1e-3)
    p.add_argument("--eval-batch-size", type=int, default=125)
    p.add_argument("--victim-seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--eval-seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--n-sigmas", type=int, default=32, help="EVAL meter n_sigmas (keep 32; shared with DiffPoison)")
    p.add_argument("--craft-n-sigmas", type=int, default=32, help="craft-only n_sigmas (VRAM lever; does not touch the meter)")
    p.add_argument("--sigma-min", type=float, default=0.1)
    p.add_argument("--sigma-max", type=float, default=2.0)

    p.add_argument("--manifest", default=None, help="shared manifest of y_true, target and eligible victim seeds")
    a = p.parse_args()

    global SIGMA_MIN, SIGMA_MAX
    SIGMA_MIN, SIGMA_MAX = a.sigma_min, a.sigma_max
    shared.SIGMA_MIN, shared.SIGMA_MAX = a.sigma_min, a.sigma_max

    if math.ceil(a.k / a.ensemble) >= a.batch_size:
        raise SystemExit(f"ceil(k/ensemble)={math.ceil(a.k / a.ensemble)} must be < batch-size ({a.batch_size})")

    os.makedirs(a.out_dir, exist_ok=True)
    os.makedirs(os.path.join(a.out_dir, "deltas"), exist_ok=True)
    n_classes = len(a.classes)


    cfg = TrainConfig(); cfg.classes = a.classes; cfg.base_channels = a.dc_base
    model = build_model(cfg).to(DEV)
    model.load_state_dict(torch.load(a.dc_ckpt, map_location=DEV)["ema_state"])
    model.eval()
    base_ds = CIFAREDM(root=cfg.data_root, train=True, classes=a.classes)
    test = CIFAREDM(root=cfg.data_root, train=False, classes=a.classes)

    eval_sigmas = torch.exp(torch.linspace(np.log(SIGMA_MIN), np.log(SIGMA_MAX), a.n_sigmas)).to(DEV)
    craft_sigmas = torch.exp(torch.linspace(np.log(SIGMA_MIN), np.log(SIGMA_MAX), a.craft_n_sigmas)).to(DEV)
    craft_args = build_craft_args(a)
    eval_args = build_eval_args(a)
    fingerprint = config_fingerprint(a)

    manifest = _load_json(a.manifest)
    results = load_results(a, fingerprint)

    for idx in a.idxs:
        key = str(idx)
        if key in results and key != "_meta":
            continue
        r = run_image(model, base_ds, test, eval_sigmas, craft_sigmas, craft_args, eval_args, a, n_classes, idx, manifest, fingerprint)
        results[key] = r
        save_results(results, a); _save_json(manifest, a.manifest)
        if not r["eligible"]:
            print(f"  idx={idx:5d}  INELIGIBLE ({r['why']})", flush=True)
        else:
            print(f"  idx={idx:5d} tgt={r['target']} elig={len(r['elig_seeds'])}/{len(a.victim_seeds)} | "
                  f"{r['hits']}/{r['tot']} per_victim={r['per_victim']} "
                  f"m_best={r['margin_best']:+.5f} m_true={r['margin_true']:+.5f} "
                  f"{'FLIP' if r['flip'] else '----'}", flush=True)
        if DEV == "cuda": torch.cuda.empty_cache()

    # summary
    rows = [results[str(i)] for i in a.idxs if str(i) in results]
    elig = [r for r in rows if r.get("eligible")]
    flips = sum(1 for r in elig if r["flip"])
    lo, hi = flip_ci(flips, len(elig))
    mb = float(np.mean([r["margin_best"] for r in elig])) if elig else float("nan")
    mt = float(np.mean([r["margin_true"] for r in elig])) if elig else float("nan")
    print(f"eligible images: {len(elig)}/{len(rows)}")
    print(f"flip rate: {flips}/{len(elig)} (95% CI [{lo:.2f}, {hi:.2f}])")
    print(f"mean margin vs best competitor: {mb:+.5f}, vs true class: {mt:+.5f}")
    _save_json({"eps": a.eps, "k": a.k, "sigma": [SIGMA_MIN, SIGMA_MAX], "fingerprint": fingerprint,
                "mode": "strength" if not a.freeze_surrogates else "diagnostic",
                "eligible": len(elig), "flips": flips, "ci95": [lo, hi],
                "mean_margin_best": mb, "mean_margin_true": mt, "rows": rows},
               os.path.join(a.out_dir, "metapoison_table.json"))


def build_craft_args(a):
    return argparse.Namespace(
        classes=a.classes, dc_base=a.dc_base,
        ensemble=a.ensemble, sentinel=a.sentinel, unroll=a.unroll,
        outer_steps=a.outer_steps, dc_outer_lr=a.outer_lr, outer_drop_period=a.outer_drop_period,
        dc_train_lr=a.dc_train_lr, batch_size=a.batch_size,
        adam_beta1=0.9, adam_beta2=0.999, adam_eps=a.craft_adam_eps,
        freeze_surrogates=a.freeze_surrogates, fixed_bank=a.fixed_bank,
        advance_steps=a.advance_steps, surrogate_ema_decay=0.0,
        n_sigmas=a.craft_n_sigmas, n_noise=a.craft_n_noise,
        eot_samples=a.eot_samples, eot_microbatch=a.eot_microbatch, eps=a.eps,
    )


def build_eval_args(a):
    return argparse.Namespace(
        classes=a.classes, dc_base=a.dc_base,
        dc_train_lr=a.eval_dc_train_lr, batch_size=a.eval_batch_size,
        adam_beta1=0.9, adam_beta2=0.999, adam_eps=1e-8,
        ft_epochs=a.eval_ft_epochs, victim_ema_decay=a.eval_victim_ema_decay,
        n_sigmas=a.n_sigmas, n_noise=a.eval_n_noise, eps=a.eps,
    )


if __name__ == "__main__":
    main()
