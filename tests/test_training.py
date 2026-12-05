"""Test d'intégration : quelques époques sur CPU avec un mini-modèle, puis reprise et inférence."""

import numpy as np

from aquavision.config import load_config
from aquavision.data.splits import list_paired_images, make_uieb_splits, save_splits
from aquavision.restorers import CycleGANRestorer
from aquavision.training.trainer import CycleGANTrainer


def _tiny_cfg(fake_uieb, lambda_edge=1.0, lambda_color=0.5):
    root = fake_uieb["root"]
    names = list_paired_images(fake_uieb["raw"], fake_uieb["ref"])
    save_splits(make_uieb_splits(names, n_test=4, n_val=4), root / "splits")
    return load_config(overrides={
        "experiment": "tiny",
        "data": {"raw_dir": str(fake_uieb["raw"]), "ref_dir": str(fake_uieb["ref"]),
                 "splits_dir": str(root / "splits"), "image_size": 32, "num_workers": 0},
        "model": {"ngf": 4, "ndf": 4, "n_blocks": 1},
        "train": {"epochs": 2, "epochs_decay": 1, "batch_size": 2, "out_dir": str(root / "out"),
                  "sample_every_epochs": 1, "amp": False},
        "loss": {"lambda_edge": lambda_edge, "lambda_color": lambda_color},
        "mlflow": {"enabled": False},
    })


def test_train_step_returns_finite_losses(fake_uieb):
    import torch

    trainer = CycleGANTrainer(_tiny_cfg(fake_uieb), device="cpu")
    a = torch.rand(2, 3, 32, 32) * 2 - 1
    logs = trainer.train_step(a, a.flip(0))
    assert all(np.isfinite(v) for v in logs.values())
    assert logs["loss_edge"] > 0 and logs["loss_color"] >= 0


def test_fit_resume_and_restore(fake_uieb):
    cfg = _tiny_cfg(fake_uieb)
    final = CycleGANTrainer(cfg, device="cpu").fit()
    assert final.exists()
    assert (final.parent / "samples").exists()

    # Reprise : un nouvel entraîneur repart après la dernière époque sauvegardée
    cfg["train"]["epochs"] = 3
    trainer = CycleGANTrainer(cfg, device="cpu")
    trainer.load_checkpoint(final.parent / "checkpoints" / "last.pt")
    assert trainer.start_epoch == 2

    restorer = CycleGANRestorer(final, device="cpu")
    img = np.random.default_rng(0).integers(0, 255, (37, 50, 3), dtype=np.uint8)
    out = restorer.restore(img)
    assert out.shape == img.shape and out.dtype == np.uint8
