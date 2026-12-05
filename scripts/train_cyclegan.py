"""Entraîne une variante CycleGAN. Exemple :

    python scripts/train_cyclegan.py --config configs/A_baseline.yaml

Relancer la même commande après une coupure reprend au dernier checkpoint.
"""

from __future__ import annotations

import argparse

from aquavision.config import load_config
from aquavision.training.trainer import CycleGANTrainer


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True)
    p.add_argument("--epochs", type=int, help="surcharge (tests rapides)")
    p.add_argument("--no-resume", action="store_true")
    p.add_argument("--device")
    args = p.parse_args()

    overrides: dict = {}
    if args.epochs:
        overrides["train"] = {"epochs": args.epochs, "epochs_decay": max(1, args.epochs // 2)}
    cfg = load_config(args.config, overrides)
    final = CycleGANTrainer(cfg, device=args.device).fit(resume=not args.no_resume)
    print(f"Modèle final : {final}")


if __name__ == "__main__":
    main()
