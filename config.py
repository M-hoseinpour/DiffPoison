from dataclasses import dataclass, field
from typing import List, Optional
import torch

@dataclass
class Config:
    edm_repo_path: str = "./edm"
    checkpoint_path: str = "./checkpoints/edm-cifar10-32x32-cond-vp.pkl"
    data_root: str = "./data"
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    classes: Optional[List[int]] = None
    n_sigmas: int = 20
    n_noise_per_sigma: int = 1  # Number of independent noise draws per sigma (Monte-Carlo averaging).
    sigma_min: float = 0.15
    sigma_max: float = 4
    sigma_data: float = 0.5     # EDM data std
    sigma_schedule: str = "logspace"    

    ### evaluation ### 
    n_eval_images: int = 100
    batch_images: int = 8
    seed: int = 0

    def resolved_classes(self) -> List[int]:
        return self.classes if self.classes is not None else list(range(10))
    
@dataclass
class TrainConfig:
    data_root: str = "./data"
    classes: Optional[List[int]] = field(default_factory=lambda: [3, 5])
 
    # architecture
    base_channels: int = 32
    ch_mult: List[int] = field(default_factory=lambda: [1, 2, 2])
    num_res_blocks: int = 2
    emb_dim: int = 128
    attn_resolutions: List[int] = field(default_factory=lambda: [16])
    label_dim: int = 10          # keep 10 so class ids match the classifier
    sigma_data: float = 0.5
    dropout: float = 0.13
 
    # optimization
    lr: float = 1e-3
    batch_size: int = 128
    total_kimg: int = 2000       # thousands of images to train on (2000 = 2M)
    ema_halflife_kimg: float = 200.0
    weight_decay: float = 0.0    # raise this later for the flatness experiments
    warmup_kimg: float = 0.0     # linear lr warm-up (0 = off)
    grad_clip: float = 0.0       # gradient-norm clipping (0 = off)
    P_mean: float = -1.2         # EDM sigma sampling
    P_std: float = 1.2
 
    # --- infra ---
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    seed: int = 0
    out_dir: str = "./checkpoints_scratch"
    eval_every_kimg: int = 200   # run classifier accuracy during training
    n_eval_images: int = 100