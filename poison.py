from typing import List, Optional, Tuple
import torch
from torch.utils.data import Dataset

class PoisonedDataset(Dataset):
    """base_dataset with a fixed [-1,1]-space perturbation delta[i] added to image i."""
    def __init__(self, base_dataset, delta: torch.Tensor):
        if len(base_dataset) != delta.shape[0]:
            raise ValueError(f"delta has {delta.shape[0]} rows but the dataset has {len(base_dataset)} images")
        self.base = base_dataset
        self.delta = delta

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, i: int):
        img, orig_label, remap_label = self.base[i]
        return (img + self.delta[i]).clamp(-1, 1), orig_label, remap_label


def make_poison_plan(base_dataset, k: int, target_class: Optional[int] = None, seed: int = 0) -> Tuple[List[int], torch.Tensor]:
    g = torch.Generator().manual_seed(seed)

    if target_class is not None:
        candidates = [i for i in range(len(base_dataset)) if base_dataset[i][1] == target_class]
    else:
        candidates = list(range(len(base_dataset)))

    if k > len(candidates):
        raise ValueError(f"k={k} > available images ({len(candidates)})")

    perm = torch.randperm(len(candidates), generator=g)[:k].tolist()
    poison_indices = [candidates[p] for p in perm]

    dirs = torch.randn(k, 3, 32, 32, generator=g)
    dirs = dirs / dirs.flatten(1).norm(dim=1).reshape(-1, 1, 1, 1)

    return poison_indices, dirs