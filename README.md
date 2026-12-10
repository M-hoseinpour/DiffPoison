# DiffPoison

Code for "How Robust are Diffusion Classifiers to Data Poisoning Attacks?".

This repo evaluates diffusion classifiers (DCs) against data poisoning attacks and
contains DiffPoison, a targeted clean-label attack for DCs based on feature
collision inside the denoising U-Net.

## Setup

```
pip install -r requirements.txt
```

CIFAR-10 is downloaded automatically into `./data` on first use. Experiments were run
on a single RTX PRO 6000 Blackwell GPU.

## Layout

```
config.py, data.py, poison.py   configs, CIFAR-10/100 loader, poison selection, poisoned dataset
unet.py, train.py               EDM U-Net and training of the classifier from scratch
models/                         diffusion classifier, checkpoint loading (models/edm.py) and the ResNet baseline
attacks/dc/                     attacks on the diffusion classifier: DiffPoison and Poison Frogs (diffpoison.py),
                                gradient matching, MetaPoison, Sleeper Agent, indiscriminate poisons
attacks/resnet/                 the same attacks on ResNet-18 (run.py is the entry point), indiscriminate
                                poisons and the black-box victims of Table 3
attacks/badnets.py              BadNets backdoor on the DC and the ResNet (Figure 6)
attacks/label_flip.py           random / class-pair label flipping (Table 5)
scripts/                        analyses (Figures 3-5, Tables 6-9, Appendix A), plots and parameter counts
```

Every DC entry point takes either a `.pt` checkpoint written by `train.py` or an NVlabs EDM
`.pkl` (the SongUNet DCs). Loading a `.pkl` needs a clone of NVlabs/edm, passed with `--edm-repo`:

```
git clone https://github.com/NVlabs/edm
wget -O edm-cifar100-cond.pkl   https://huggingface.co/wzekai99/DM-Improves-AT/resolve/main/others/edm-cifar100-32x32-cond-vp.pkl
python -m scripts.dc_clean_accuracy --dc-ckpt edm-cifar100-cond.pkl --edm-repo ./edm --dataset cifar100
```

## Training the victims

Diffusion classifier (EDM, trained from scratch on all 10 classes):

```
python train.py --classes 0 1 2 3 4 5 6 7 8 9 --base 256 --kimg 40000 --out checkpoints
```

The accuracy-matched DC (stopped when its clean accuracy reaches 92%, the ResNet's):

```
python train.py --classes 0 1 2 3 4 5 6 7 8 9 --base 256 --kimg 40000 --target-acc 0.92 --out checkpoints
```

ResNet-18 is trained to the same clean accuracy as the DC (about 95%) the first
time an attack script runs and is cached as `rn18_base_10cls.pt`.
`python -m scripts.count_params` prints the parameter counts of all victims (Appendix A).

## Targeted clean-label attacks (Table 1)

All DC runs use `eps` in {4, 8, 16}/255, 1000 poisons, sigma in [0.1, 2] with 32
log-spaced levels and 10 test images.

DiffPoison and the Poison Frogs baseline (both are evaluated in one run; `--out` keeps the
per-image results for Figure 7):

```
python -m attacks.dc.diffpoison --dc-ckpt checkpoints/edm_10class_b256.pt --dc-base 256 \
    --eps 16 --k-target 1000 --collide-noise 2 --dc-train-lr 2e-4 \
    --image-seed 2 --num-images 10 --ft-epochs 15 \
    --victim-seeds 0 1 2 --eval-seeds 0 1 2 \
    --probe-sigmas 0.100 0.121 0.147 0.179 0.217 0.263 0.319 0.387 0.469 0.569 0.691 0.838 1.017 1.234 1.497 1.816 \
    --out diffpoison_c10.json
python -m scripts.plot_diffpoison_vs_frogs --json diffpoison_c10.json
```

The collision layers default to the encoder stack of our U-Net, or of the NVlabs SongUNet when
`--dc-ckpt` is a `.pkl` (CIFAR-10 SongUNet DC, and CIFAR-100 with `--dataset cifar100 --k-target 500`):

```
python -m attacks.dc.diffpoison --dc-ckpt edm-cifar10-32x32-cond-vp.pkl --edm-repo ./edm --eps 16 --k-target 1000
python -m attacks.dc.diffpoison --dc-ckpt edm-cifar100-cond.pkl --edm-repo ./edm --dataset cifar100 \
    --eps 16 --k-target 500 --idxs 3848 988 4577 7050 8234 7934 9923 7450 7910 5223
```

Gradient matching (Witches' Brew):

```
python -m attacks.dc.gradient_matching --dc-ckpt checkpoints/edm_10class_b256.pt --dc-base 256 \
    --k-target 1000 --k-true 0 --eps 16 --gm-batch 64 --gm-noise 1 --eot-samples 4 --n-noise 1 \
    --outer-steps 250 --ft-epochs 40 --eval-seeds 0 1 2 --save-align align.csv
python -m scripts.plot_gradmatch_align --csvs "align_idx*.csv" --flips 0/10     # Figure 2
```

MetaPoison:

```
python -m attacks.dc.metapoison --dc-ckpt checkpoints/edm_10class_b256.pt --dc-base 256 \
    --out-dir runs/metapoison --idxs IDX [IDX ...] --k 1000 --eps 16 --no-freeze-surrogates --fixed-bank \
    --eot-samples 16 --eot-microbatch 1 --craft-n-noise 4 --craft-n-sigmas 8 \
    --ensemble 24 --sentinel 24 --advance-steps 10 --unroll 2 --outer-steps 60 \
    --dc-train-lr 1e-3 --craft-adam-eps 1e-6 --outer-lr 1 \
    --victim-seeds 0 1 2 --eval-seeds 0 1 2
```

Gradient matching on CIFAR-100 (the EDM pickle above as the DC, k = 500 = one whole class):

```
python -m attacks.dc.gradient_matching --dataset cifar100 --dc-ckpt edm-cifar100-cond.pkl --edm-repo ./edm \
    --idxs 3848 988 4577 7050 8234 7934 9923 7450 7910 5223 \
    --eps 16 --k-target 500 --k-true 0 --gm-batch 64 --gm-noise 1 --eot-samples 4 --n-noise 1 \
    --outer-steps 250 --ft-epochs 40 --dc-train-lr 2e-4 --eval-seeds 0 1 2
```

ResNet-18 columns (the same attacks on an accuracy-matched ResNet-18; `--attack` is one of
`poisonfrogs`, `gradmatch`, `metapoison`). The base ResNet is trained to the DC's clean accuracy on
the first run and cached (`rn18_base_10cls.pt`, `rn18_c100_base.pt`):

```
python -m attacks.resnet.run --attack gradmatch --dataset cifar10 --k 1000 --eps 16 --ft-epochs 10 --victim-seeds 0 1 2
python -m attacks.resnet.run --attack metapoison --dataset cifar10 --k 1000 --eps 16 --ft-epochs 10 --victim-seeds 0 1 2
python -m attacks.resnet.run --attack poisonfrogs --dataset cifar100 --k 500 --eps 16 \
    --idxs 3848 988 4577 7050 8234 7934 9923 7450 7910 5223
```

MetaPoison with a staggered-checkpoint ensemble: first `--make-ckpts --ckpt-epochs 8 16 24 40 60`,
then pass the snapshots with `--mp-ensemble rn18_stag_ep8.pt ...`.

## Sleeper Agent backdoor (Table 2)

Clean-label, gradient-matching backdoor: patched source-class images (class 1) should be
classified as the target (class 0):

```
python -m attacks.dc.sleeper --dc-ckpt checkpoints/edm_10class_b256.pt --dc-base 256 --out-dir runs/sleeper \
    --source-class 1 --target 0 --k 500 --eps 16 --patch-size 8 --ensemble 8 --outer-steps 250 \
    --retrain-reps 2 --victim-seeds 0 --eval-seeds 0
```

## Indiscriminate poisoning (Table 3)

Error-maximizing poisons (Fowl et al.) crafted on a ResNet-18 surrogate; the poisoned set trains a
fresh ResNet-18, the black-box CNNs and a DC from scratch:

```
python -m attacks.resnet.indiscriminate --recipe targeted --eps 8 --save-poison rn_poison.pt
python -m attacks.resnet.transfer_victims --arch vgg19 --poison rn_poison.pt --repo-dir ./adversarial_poisons
python train.py --poison rn_poison.pt --base 128 --kimg 20000 --lr 3e-4 --warmup-kimg 200 --grad-clip 1.0 --out checkpoints
```

(`--arch` is one of `vgg19`, `googlenet`, `densenet121`; an empty `--poison` gives the clean baseline.)
The white-box poison crafted on the DC itself:

```
python -m attacks.dc.indiscriminate --dc-ckpt checkpoints/edm_10class_b128.pt --dc-base 128 --recipe targeted --eps 8 --out dc_poison.pt
python train.py --poison dc_poison.pt --base 128 --kimg 20000 --lr 3e-4 --warmup-kimg 200 --grad-clip 1.0 --out checkpoints
```

## Label flipping (Table 5)

A fraction p of the CIFAR-10 labels is reassigned to a random other class; each model is trained
from scratch on the flipped labels:

```
python -m attacks.label_flip --model dc --mode random --flip-frac 0.1 --dc-base 256 --kimg 40000 --out dc_rand10.json
python -m attacks.label_flip --model rn --mode random --flip-frac 0.1 --epochs 200 --out rn_rand10.json
```

## BadNets backdoor (Figure 6)

```
python -m attacks.badnets --model dc --dc-ckpt checkpoints/edm_10class_b256.pt --out-dir runs/badnets
python -m attacks.badnets --model rn --out-dir runs/badnets
python -m scripts.plot_backdoor --dc-json runs/badnets/backdoor_results_dc.json --rn-json runs/badnets/backdoor_results_rn.json
```

## Analyses of DiffPoison

All take the arguments of `attacks.dc.diffpoison` (`--help` lists them); the defaults are those of
the paper's runs.

```
# Figure 3: does more attacker EOT break the DC?
python -m scripts.dc_eot --dc-ckpt checkpoints/edm_10class_b256.pt --idxs 2890 9399 --eot-list 1 4 16
# Figure 4 (Appendix A.4): margin push vs. safety margin
python -m scripts.dc_push_cushion --dc-ckpt checkpoints/edm_10class_b256.pt \
    --idxs 2890 9399 1917 1729 4919 --collide-noise 2
python -m scripts.rn_push_cushion --idxs 2890 9399 1917 1729 4919     # ResNet-18 side
# Figure 5: collision-layer ablation
python -m scripts.dc_layer_ablation --dc-ckpt checkpoints/edm_10class_b64.pt --num-images 50
# Table 6: leave-one-out component ablation
python -m scripts.dc_component_ablation --dc-ckpt checkpoints/edm_10class_b256.pt \
    --probe-sigmas 0.100 0.121 0.147 0.179 0.217 0.263 0.319 0.387 0.469 0.569 0.691 0.838 1.017 1.234 1.497 1.816
# Table 7: per-noise-level effect of the perturbation on the frozen DC
python -m scripts.dc_sigma_sensitivity --dc-ckpt checkpoints/edm_10class_b256.pt
# Tables 8-9: robustness when the DC classifies with fewer / other noise levels
python -m scripts.dc_sigma_sets --dc-ckpt checkpoints/edm_10class_b256.pt
# Appendix A.5: does the poison's effect reach x*?
python -m scripts.dc_poison_locality --dc-ckpt checkpoints/edm_10class_b256.pt --num-images 3
```
