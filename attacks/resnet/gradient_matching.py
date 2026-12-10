import copy

import torch
import torch.nn.functional as F

from attacks.resnet import common as H

DEV = H.DEV


def _grad_vec(net, loss, create_graph=False):
    ps = [p for p in net.parameters() if p.requires_grad]
    gs = torch.autograd.grad(loss, ps, create_graph=create_graph)
    return torch.cat([g.reshape(-1) for g in gs])


def craft_gradmatch(base_net, X, pidx, x_star, target, eps_pix, steps, lr_pix, lo, hi,
                    pbatch=128, seed=0):
    net = copy.deepcopy(base_net).to(DEV).eval()            # params keep requires_grad for d/dtheta
    scale = (hi - lo) / 255.0
    eps, lr = eps_pix * scale, lr_pix * scale
    p_imgs = X[pidx].to(DEV)
    tgt_labels = torch.full((len(pidx),), target, dtype=torch.long, device=DEV)

    lt = F.cross_entropy(net(x_star), torch.tensor([target], device=DEV))
    g_t = _grad_vec(net, lt).detach()
    g_t = g_t / (g_t.norm() + 1e-12)

    delta = torch.zeros_like(p_imgs, requires_grad=True)
    opt = torch.optim.Adam([delta], lr=lr)
    gen = torch.Generator().manual_seed(seed)
    for step in range(steps):
        ids = torch.randperm(len(pidx), generator=gen)[:pbatch]
        x = (p_imgs[ids] + delta[ids]).clamp(lo, hi)
        lp = F.cross_entropy(net(x), tgt_labels[ids])
        g_p = _grad_vec(net, lp, create_graph=True)
        cos = (g_p @ g_t) / (g_p.norm() + 1e-12)
        B = 1.0 - cos                                        # passenger loss (similarity)
        gd = torch.autograd.grad(B, delta)[0]
        opt.zero_grad(set_to_none=True)
        delta.grad = gd.sign()                               # signAdam
        opt.step()
        with torch.no_grad():
            delta.clamp_(-eps, eps)
            delta.copy_((p_imgs + delta).clamp(lo, hi) - p_imgs)
    return delta.detach()
