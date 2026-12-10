from typing import List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn

class DiffusionClassifier:
    def __init__(self, net: nn.Module, classes: List[int], n_sigmas: int = 32, n_noise_per_sigma: int = 1,
                 sigma_min: float = 0.02, sigma_max: float = 80.0, sigma_data: float = 0.5, sigma_schedule: str = "logspace",
                 device: str = "cpu", seed: int = 0):
        self.net = net
        self.classes = classes                 # original cifar10 ids
        self.label_dim = net.label_dim
        self.n_sigmas = n_sigmas
        self.n_noise = n_noise_per_sigma
        self.sigma_data = sigma_data     # 0.5 in original EDM paper
        self.device = device
        self.seed = seed

        if sigma_schedule == "logspace":
            sig = np.exp(np.linspace(np.log(sigma_min), np.log(sigma_max), n_sigmas))
        elif sigma_schedule == "edm":
            rng = np.random.default_rng(seed)
            sig = np.exp(rng.normal(-1.2, 1.2, size=n_sigmas))
            sig = np.clip(sig, sigma_min, sigma_max)

        self.sigmas = torch.tensor(np.sort(sig), dtype=torch.float32, device=device)

    def weight(self, sigma: torch.Tensor) -> torch.Tensor:
        return (sigma ** 2 + self.sigma_data ** 2) / (sigma * self.sigma_data) ** 2 # edm weight loss used in the paper

    def onehot(self, class_id: int, batch: int) -> torch.Tensor:
        oh = torch.zeros(batch, self.label_dim, device=self.device)
        oh[:, class_id] = 1.0
        return oh

    @torch.no_grad()
    def class_scores(self, images: torch.Tensor) -> torch.Tensor:
        B = images.shape[0]
        images = images.to(self.device)
        K = len(self.classes)
        acc = torch.zeros(B, K, device=self.device)
        total_w = 0.0

        gen = torch.Generator(device=self.device).manual_seed(self.seed)

        for s in self.sigmas:
            w = self.weight(s).item()
            sigma_b = s.repeat(B)
            for _ in range(self.n_noise):
                noise = torch.randn(images.shape, generator=gen,  device=self.device) * s
                x_noisy = images + noise                     
                for ci, class_id in enumerate(self.classes):
                    labels = self.onehot(class_id, B)
                    D = self.net(x_noisy, sigma_b, labels)
                    err = ((D - images) ** 2).flatten(1).mean(dim=1)
                    acc[:, ci] += w * err
                total_w += w
        return acc / max(total_w, 1e-12)

    @torch.no_grad()
    def predict(self, images: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        scores = self.class_scores(images)
        best = scores.argmin(dim=1)
        pred_ids = torch.tensor([self.classes[i] for i in best.tolist()], device=self.device)
        return pred_ids, scores

    @torch.no_grad()
    def margin(self, images: torch.Tensor) -> torch.Tensor:
        scores = self.class_scores(images)               # [B, K]
        sorted_s, _ = torch.sort(scores, dim=1)          # ascending
        return sorted_s[:, 1] - sorted_s[:, 0]           # 2nd best - best
    
    @torch.no_grad()
    def signed_margin(self, images: torch.Tensor, reference_classes: torch.Tensor) -> torch.Tensor:
        """
        M_y(x) = min_{c != y} D_c(x)  -  D_y(x)
        > 0  : the reference class wins (correct)
        < 0  : some other class wins (MISCLASSIFIED - a flip)
        """
        scores = self.class_scores(images)                       # [B, K]
        col = {cid: i for i, cid in enumerate(self.classes)}
        ref_cols = torch.tensor([col[int(c)] for c in reference_classes], device=scores.device)            # [B]
        ref_scores = scores.gather(1, ref_cols[:, None]).squeeze(1)   # D_y
        masked = scores.clone()
        masked.scatter_(1, ref_cols[:, None], float("inf"))      # remove y
        best_other = masked.min(dim=1).values                    # min_{c!=y} D_c
        return best_other - ref_scores