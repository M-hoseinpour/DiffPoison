from copy import deepcopy

import numpy as np
import torch

from config import TrainConfig
from data import CIFAREDM
from models.diffusion_classifier import DiffusionClassifier
from poison import make_poison_plan
from train import EDMLoss
from unet import build_model

DEV = "cuda" if torch.cuda.is_available() else "cpu"
SIGMA_MIN, SIGMA_MAX = 0.1, 2.0
DATA_MIN, DATA_MAX = -1.0, 1.0
P_MEAN, P_STD, SIGMA_DATA = -1.2, 1.2, 0.5

def cpu_state(net):
    return {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

def ema_init(net):
    param_names = {name for name, _ in net.named_parameters()}
    ema_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
    return param_names, ema_state

def ema_update(net, param_names, ema_state, decay):
    with torch.no_grad():
        sd = net.state_dict()
        for k in ema_state:
            if k in param_names:
                ema_state[k].mul_(decay).add_(sd[k].detach(), alpha=1.0 - decay)
            else:
                ema_state[k].copy_(sd[k].detach())

def onehot(labels_int: torch.Tensor, label_dim: int) -> torch.Tensor:
    oh = torch.zeros(labels_int.shape[0], label_dim, device=labels_int.device)
    oh[torch.arange(labels_int.shape[0]), labels_int] = 1.0
    return oh

def batch(base, ids, n_classes):
    ids = ids.cpu().tolist()
    x = torch.stack([base[i][0] for i in ids]).to(DEV)
    y = torch.tensor([base[i][1] for i in ids], device=DEV)
    return x, onehot(y, n_classes)

def edm_loss(net, imgs, labels_onehot, gen):
    device = imgs.device
    rnd = torch.randn(len(imgs), 1, 1, 1, generator=gen, device=device)
    sigma = (rnd * P_STD + P_MEAN).exp()
    noise = torch.randn(imgs.shape, generator=gen, device=device)
    weight = (sigma.square() + SIGMA_DATA ** 2) / (sigma * SIGMA_DATA).square()
    denoised = net(imgs + noise * sigma, sigma.flatten(), labels_onehot)
    return (weight * (denoised - imgs).square()).mean()

def lookup(n, pidx):
    out = torch.full((n,), -1, dtype=torch.long)
    out[pidx] = torch.arange(len(pidx))
    return out

def class_scores(net, x_star, sigmas, args, n_classes, seed=0):
    """Per-class EDM diffusion-classifier score for x_star (lower = better fit) """
    net.eval()
    device = x_star.device
    n_sig = len(sigmas)
    img_shape = tuple(x_star.shape[1:])
    gen = torch.Generator(device=device).manual_seed(seed)
    weights = (sigmas.square() + SIGMA_DATA ** 2) / (sigmas * SIGMA_DATA).square()
    scores = torch.zeros(n_classes, device=device)
    with torch.no_grad():
        for c in range(n_classes):
            noise = torch.randn((args.n_noise, n_sig) + img_shape,
                                generator=gen, device=device, dtype=x_star.dtype)
            sig = sigmas.view(1, n_sig, 1, 1, 1)
            noisy = (x_star.view(1, 1, *img_shape) + noise * sig).reshape(
                args.n_noise * n_sig, *img_shape)
            sig_batch = sigmas.view(1, n_sig).expand(args.n_noise, n_sig).reshape(-1)
            labels = torch.zeros(len(noisy), n_classes, device=device, dtype=x_star.dtype)
            labels[:, c] = 1.0
            denoised = net(noisy, sig_batch, labels)
            mse = (denoised - x_star.expand(len(noisy), *img_shape)).square().flatten(1).mean(1)
            w = weights.view(1, n_sig).expand(args.n_noise, n_sig).reshape(-1)
            scores[c] = (mse * w).mean()
    return scores

def victim_predict(dc, base, pidx, delta, x_star, seed, poisoned, args, n_classes, eval_seeds=None, return_scores=False):
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    net = deepcopy(dc).to(DEV).train()
    opt = torch.optim.Adam(net.parameters(), lr=args.dc_train_lr, betas=(args.adam_beta1, args.adam_beta2), eps=args.adam_eps)
    loss_fn = EDMLoss(P_MEAN, P_STD, SIGMA_DATA)
    poison_lookup = torch.full((len(base),), -1, dtype=torch.long)
    poison_lookup[pidx] = torch.arange(len(pidx))
    p_imgs = torch.stack([base[int(i)][0] for i in pidx]).to(DEV)

    ema_decay = getattr(args, "victim_ema_decay", 0.9999)
    use_ema = bool(ema_decay) and ema_decay > 0.0
    if use_ema:
        param_names, ema_state = ema_init(net)

    for epoch in range(args.ft_epochs):
        order = torch.randperm(len(base), generator=g)

        for start in range(0, len(base), args.batch_size):
            ids = order[start:start + args.batch_size]
            x, y = batch(base, ids, n_classes)

            if poisoned:
                rows_cpu = poison_lookup[ids.cpu()]
                mask_cpu = rows_cpu >= 0
                if mask_cpu.any():
                    rows = rows_cpu[mask_cpu].to(DEV)
                    mask = mask_cpu.to(DEV)
                    x[mask] = (p_imgs[rows] + delta[rows]).clamp(DATA_MIN, DATA_MAX)

            opt.zero_grad(set_to_none=True)
            loss_fn(net, x, y).backward()
            opt.step()
            if use_ema:
                ema_update(net, param_names, ema_state, ema_decay)

    if use_ema:
        net.load_state_dict(ema_state)
    net.eval()
    seeds_to_eval = eval_seeds if eval_seeds is not None else [0]
    preds = []
    scores_out = []
    if return_scores:
        vsigmas = torch.exp(torch.linspace(np.log(SIGMA_MIN), np.log(SIGMA_MAX), args.n_sigmas)).to(DEV)
    for _es in seeds_to_eval:
        clf = DiffusionClassifier(net=net, classes=list(range(n_classes)), n_sigmas=args.n_sigmas, n_noise_per_sigma=args.n_noise,
            sigma_min=SIGMA_MIN, sigma_max=SIGMA_MAX, sigma_data=SIGMA_DATA, device=DEV, seed=_es)

        preds.append(int(clf.predict(x_star)[0].item()))
        if return_scores:
            scores_out.append(
                class_scores(net, x_star, vsigmas, args, n_classes, seed=_es).detach().cpu())
    del net
    if return_scores:
        return (preds, scores_out) if eval_seeds is not None else (preds[0], scores_out[0])
    return preds if eval_seeds is not None else preds[0]

def mix(*parts):
    value = 0x345678
    for part in parts:
        value = (value * 1_000_003) ^ int(part)
        value &= 0x7FFF_FFFF
    return value
