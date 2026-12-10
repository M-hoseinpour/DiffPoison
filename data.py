from typing import List, Optional, Tuple
import torch
from torch.utils.data import Dataset, DataLoader
import torchvision
import torchvision.transforms as T

class CIFAREDM(Dataset):
    def __init__(self, root: str, train: bool, classes: Optional[List[int]] = None, download: bool = True,
                 dataset: str = "cifar10"):
        DS = torchvision.datasets.CIFAR10 if dataset == "cifar10" else torchvision.datasets.CIFAR100
        base = DS(root=root, train=train, download=download,
                  transform=T.Compose([T.ToTensor()]))  # -> [0,1], [3,32,32]
        n_all = 10 if dataset == "cifar10" else 100
        self.classes = classes if classes is not None else list(range(n_all))
        self.remap = {orig: i for i, orig in enumerate(self.classes)}

        # filter indices to the requested classes
        targets = torch.tensor(base.targets)
        keep = torch.zeros(len(targets), dtype=torch.bool)
        for c in self.classes:
            keep |= (targets == c)
        self.indices = keep.nonzero(as_tuple=True)[0].tolist()
        self.base = base

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int) -> Tuple[torch.Tensor, int, int]:
        img01, orig_label = self.base[self.indices[i]]
        img = img01 * 2.0 - 1.0                    # [0,1] -> [-1,1]
        return img, int(orig_label), self.remap[int(orig_label)]


def get_loader(root: str, train: bool, classes: Optional[List[int]], batch_size: int, shuffle: bool, seed: int = 0) -> DataLoader:
    g = torch.Generator().manual_seed(seed)
    ds = CIFAREDM(root=root, train=train, classes=classes)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=2, generator=g)