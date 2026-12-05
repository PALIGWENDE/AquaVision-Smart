"""Mesure la vitesse d'une itération CycleGAN pour estimer le temps d'entraînement total."""

from __future__ import annotations

import argparse
import time

import torch

from aquavision.config import load_config
from aquavision.training.trainer import CycleGANTrainer


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/C_edge_color.yaml")
    p.add_argument("--iters", type=int, default=30)
    p.add_argument("--n-train", type=int, default=325, help="images par domaine")
    args = p.parse_args()

    cfg = load_config(args.config, {"mlflow": {"enabled": False}})
    trainer = CycleGANTrainer(cfg)
    bs, size = cfg["train"]["batch_size"], cfg["data"]["image_size"]
    a = torch.rand(bs, 3, size, size, device=trainer.device) * 2 - 1
    b = torch.rand(bs, 3, size, size, device=trainer.device) * 2 - 1
    for _ in range(5):  # échauffement
        trainer.train_step(a, b)
    if trainer.device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(args.iters):
        trainer.train_step(a, b)
    if trainer.device.type == "cuda":
        torch.cuda.synchronize()
    per_iter = (time.time() - t0) / args.iters
    per_epoch = per_iter * (args.n_train // bs)
    total = per_epoch * cfg["train"]["epochs"]
    print(f"device={trainer.device} | {per_iter * 1000:.1f} ms/itération (batch {bs})")
    epochs = cfg["train"]["epochs"]
    print(f"≈ {per_epoch:.1f} s/époque | ≈ {total / 3600:.2f} h pour {epochs} époques")


if __name__ == "__main__":
    main()
