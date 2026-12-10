import torch
from torch.utils.data import DataLoader, TensorDataset
import torch.nn as nn
import torch.nn.functional as F
from data import CIFAREDM

class BasicBlock(nn.Module):
    def __init__(self, cin, cout, stride=1):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.b1 = nn.BatchNorm2d(cout)
        self.c2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.b2 = nn.BatchNorm2d(cout)
        self.sc = nn.Sequential()
        if stride != 1 or cin != cout:
            self.sc = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        h = F.relu(self.b1(self.c1(x)))
        h = self.b2(self.c2(h))
        return F.relu(h + self.sc(x))

class SmallResNet(nn.Module):
    def __init__(self, n_classes=2, width=64):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, width, 3, 1, 1, bias=False), nn.BatchNorm2d(width), nn.ReLU())
        self.l1 = BasicBlock(width, width)
        self.l2 = BasicBlock(width, width * 2, stride=2)
        self.l3 = BasicBlock(width * 2, width * 4, stride=2)
        self.head = nn.Linear(width * 4, n_classes)

    def forward(self, x):
        h = self.stem(x)
        h = self.l1(h); h = self.l2(h); h = self.l3(h)
        h = F.adaptive_avg_pool2d(h, 1).flatten(1)
        return self.head(h)
    
def load_tensors(cfg, train, dataset="cifar10"):
    ds = CIFAREDM(root=cfg.data_root, train=train, classes=cfg.classes, dataset=dataset)
    imgs, labels = [], []
    for i in range(len(ds)):
        img, orig, remap = ds[i]
        imgs.append(img); labels.append(remap)
    return torch.stack(imgs), torch.tensor(labels), ds

def train_resnet(X, y, epochs, seed, device, width=64, lr=0.1, batch=128, n_classes=None):
    torch.manual_seed(seed)
    if n_classes is None:
        n_classes = int(y.max().item()) + 1        # infer from labels

    net = SmallResNet(n_classes=n_classes, width=width).to(device).train()
    opt = torch.optim.SGD(net.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    g = torch.Generator().manual_seed(seed)
    loader = DataLoader(TensorDataset(X, y), batch_size=batch, shuffle=True, generator=g)

    for ep in range(epochs):
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            F.cross_entropy(net(xb), yb).backward()
            opt.step()
        sched.step()
    net.eval()
    return net