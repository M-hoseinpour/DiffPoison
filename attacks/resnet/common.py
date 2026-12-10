import copy

import torch
import torch.nn as nn
import torch.nn.functional as F

DEV = "cuda" if torch.cuda.is_available() else "cpu"

class BasicBlock(nn.Module):
    def __init__(self, cin, cout, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False); self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False); self.bn2 = nn.BatchNorm2d(cout)
        self.short = nn.Sequential()
        if stride != 1 or cin != cout:
            self.short = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        h = F.relu(self.bn1(self.conv1(x)))
        h = self.bn2(self.conv2(h))
        return F.relu(h + self.short(x))


class ResNet18(nn.Module):
    def __init__(self, n_classes=10):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False); self.bn1 = nn.BatchNorm2d(64)
        self.layer1 = self._make(64, 64, 2, 1)
        self.layer2 = self._make(64, 128, 2, 2)
        self.layer3 = self._make(128, 256, 2, 2)
        self.layer4 = self._make(256, 512, 2, 2)
        self.fc = nn.Linear(512, n_classes)

    def _make(self, cin, cout, n, stride):
        layers = [BasicBlock(cin, cout, stride)] + [BasicBlock(cout, cout, 1) for _ in range(n - 1)]
        return nn.Sequential(*layers)

    def feats(self, x):
        h = F.relu(self.bn1(self.conv1(x)))
        l1 = self.layer1(h); l2 = self.layer2(l1); l3 = self.layer3(l2); l4 = self.layer4(l3)
        logits = self.fc(F.adaptive_avg_pool2d(l4, 1).flatten(1))
        return [l1, l2, l3, l4], logits

    def forward(self, x):
        return self.feats(x)[1]


def cw_loss(logits, target):
    tl = logits[:, target]
    other = logits.clone(); other[:, target] = -float("inf")
    return (other.max(1).values - tl).clamp(min=-100.0).mean()


def augment(xb, gen):
    B = xb.shape[0]
    xb = xb.clone()
    fm = torch.rand(B, generator=gen) < 0.5
    xb[fm] = torch.flip(xb[fm], dims=[3])
    xp = F.pad(xb, (4, 4, 4, 4), mode="reflect")
    dx = torch.randint(0, 9, (B,), generator=gen); dy = torch.randint(0, 9, (B,), generator=gen)
    return torch.stack([xp[i, :, int(dy[i]):int(dy[i]) + 32, int(dx[i]):int(dx[i]) + 32] for i in range(B)])


@torch.no_grad()
def evaluate(net, Xte, yte, bs=512):
    net.eval()
    preds = torch.cat([net(Xte[s:s + bs].to(DEV)).argmax(1).cpu() for s in range(0, len(Xte), bs)])
    return float((preds == yte).float().mean())


def train_base(net, X, y, Xte, yte, epochs, target_acc, lr, batch, seed):
    opt = torch.optim.SGD(net.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    g = torch.Generator().manual_seed(seed); N = X.shape[0]
    acc = 0.0
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(N, generator=g)
        for s in range(0, N, batch):
            ids = perm[s:s + batch]
            opt.zero_grad(set_to_none=True)
            F.cross_entropy(net(augment(X[ids], g).to(DEV)), y[ids].to(DEV)).backward()
            opt.step()
        sched.step()
        acc = evaluate(net, Xte, yte)
        if acc >= target_acc:
            break
    return acc




def finetune_victim(base_net, X, y, pidx, delta, poisoned, seed, epochs, lr, batch, lo, hi, head_only, aug):
    torch.manual_seed(seed)
    net = copy.deepcopy(base_net).to(DEV).train()
    if head_only:
        for name, p in net.named_parameters():
            p.requires_grad_(name.startswith("layer4") or name.startswith("fc"))
    params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=5e-4)
    Xp = X.clone()
    if poisoned:
        Xp[pidx] = (X[pidx] + delta.cpu()).clamp(lo, hi)
    N = X.shape[0]
    g = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        perm = torch.randperm(N, generator=g)
        for s in range(0, N, batch):
            ids = perm[s:s + batch]
            xb = augment(Xp[ids], g) if aug else Xp[ids]
            opt.zero_grad(set_to_none=True)
            F.cross_entropy(net(xb.to(DEV)), y[ids].to(DEV)).backward()
            opt.step()
    net.eval()
    return net


