"""Black-box victims of the indiscriminate poison (Table 3): VGG-19, GoogLeNet, DenseNet-121.

Each victim is trained from scratch on the ResNet-crafted poison (attacks.resnet.indiscriminate
--save-poison) with true labels, or on clean data when --poison is empty. The CIFAR model definitions
come from a clone of https://github.com/lhfowl/adversarial_poisons (--repo-dir).

  python -m attacks.resnet.transfer_victims --arch vgg19 --poison rn_poison.pt --out vgg19_poisoned.json
"""
import argparse
import importlib
import json
import os
import sys

import torch

from attacks.resnet.indiscriminate import load_train, test_accuracy, train_net

ARCHS = {"vgg19": lambda m: m.VGG("VGG19"), "googlenet": lambda m: m.GoogLeNet(),
         "densenet121": lambda m: m.DenseNet121()}


def repo_models(repo_dir):
    """Import the 'models' package of the adversarial_poisons clone (it shadows this repo's models/)."""
    pe = os.path.join(os.path.expanduser(repo_dir), "poison_evaluation")
    if not os.path.isfile(os.path.join(pe, "models", "__init__.py")):
        raise FileNotFoundError(f"no CIFAR model definitions at {pe}/models; "
                                "git clone https://github.com/lhfowl/adversarial_poisons")
    sys.path.insert(0, pe)
    sys.modules.pop("models", None)
    return importlib.import_module("models")


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--arch", choices=sorted(ARCHS), required=True)
    p.add_argument("--repo-dir", default="./adversarial_poisons")
    p.add_argument("--data-dir", default="./data")
    p.add_argument("--poison", default="", help="poison file from --save-poison; empty = clean baseline")
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--lr", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="")
    a = p.parse_args(argv)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(a.seed)
    net = ARCHS[a.arch](repo_models(a.repo_dir))
    X, Y = load_train(a.data_dir, device, a.poison)
    net = train_net(net, X, Y, a.epochs, device, a.lr, nesterov=True, log_prefix=f"{a.arch} ")
    acc = test_accuracy(net, a.data_dir, device)
    mode = "poisoned" if a.poison else "clean"
    print(f"{a.arch} clean test accuracy ({mode} training): {acc:.2f}%")
    if a.out:
        with open(a.out, "w") as f:
            json.dump({"arch": a.arch, "mode": mode, "poison": a.poison, "epochs": a.epochs, "test_acc": acc}, f, indent=2)


if __name__ == "__main__":
    main()
