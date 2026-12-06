"""Entraîne une variante CycleGAN. Exemple :

    python scripts/train_cyclegan.py --config configs/A_baseline.yaml

Relancer la même commande après une coupure reprend au dernier checkpoint.
"""

from __future__ import annotations

import argparse
import sys

from aquavision.config import load_config
from aquavision.training.trainer import CycleGANTrainer


def keep_awake() -> None:
    """Sous Windows, empêche la mise en veille tant que ce processus tourne (rien de persistant)."""
    if sys.platform == "win32":
        import ctypes

        es_continuous, es_system_required = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(es_continuous | es_system_required)


def main() -> None:
    keep_awake()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True)
    p.add_argument("--epochs", type=int, help="surcharge (tests rapides)")
    p.add_argument("--no-resume", action="store_true")
    p.add_argument("--device")
    p.add_argument("--num-workers", type=int, help="workers du DataLoader (RAM limitée : 2)")
    args = p.parse_args()

    overrides: dict = {}
    if args.epochs:
        overrides["train"] = {"epochs": args.epochs, "epochs_decay": max(1, args.epochs // 2)}
    if args.num_workers is not None:
        overrides["data"] = {"num_workers": args.num_workers}
    cfg = load_config(args.config, overrides)
    final = CycleGANTrainer(cfg, device=args.device).fit(resume=not args.no_resume)
    print(f"Modèle final : {final}")


if __name__ == "__main__":
    main()
