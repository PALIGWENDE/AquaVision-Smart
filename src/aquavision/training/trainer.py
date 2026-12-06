"""Entraînement CycleGAN (A : standard, B : + contours, C : + couleur) avec reprise sur checkpoint.

Les trois variantes partagent exactement ce code ; seuls les poids de perte changent (config YAML).
"""

from __future__ import annotations

import json
import random
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

from aquavision.data.datasets import PairedEvalDataset, UnpairedDataset, tensor_to_uint8
from aquavision.data.splits import load_split
from aquavision.losses import LSGANLoss, color_balance_loss, edge_consistency_loss
from aquavision.metrics import psnr, ssim, uciqe
from aquavision.models import PatchDiscriminator, ResnetGenerator
from aquavision.models.generator import init_weights
from aquavision.training.image_pool import ImagePool


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class _Tracker:
    """Façade MLflow optionnelle : l'entraînement fonctionne même sans MLflow installé."""

    def __init__(self, cfg: dict) -> None:
        self.mlflow = None
        if cfg["mlflow"]["enabled"]:
            try:
                import mlflow

                mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
                mlflow.set_experiment("aquavision-cyclegan")
                mlflow.start_run(run_name=cfg["experiment"])
                mlflow.log_params(_flatten(cfg))
                self.mlflow = mlflow
            except ImportError:
                print("[info] MLflow non installé : suivi désactivé.")
            except Exception as exc:  # le suivi ne doit jamais interrompre l'entraînement
                print(f"[avertissement] MLflow indisponible ({exc}) : suivi désactivé.")

    def log(self, metrics: dict[str, float], step: int) -> None:
        if self.mlflow:
            try:
                self.mlflow.log_metrics(metrics, step=step)
            except Exception as exc:
                print(f"[avertissement] échec du log MLflow : {exc}")

    def artifact(self, path: Path) -> None:
        if self.mlflow:
            try:
                self.mlflow.log_artifact(str(path))
            except Exception as exc:
                print(f"[avertissement] échec de l'artefact MLflow : {exc}")

    def close(self) -> None:
        if self.mlflow:
            self.mlflow.end_run()


def _flatten(d: dict, prefix: str = "") -> dict[str, str]:
    out: dict[str, str] = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flatten(v, key + "."))
        else:
            out[key] = str(v)
    return out


class CycleGANTrainer:
    def __init__(self, cfg: dict, device: str | None = None) -> None:
        self.cfg = cfg
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        set_seed(cfg["seed"])

        m = cfg["model"]
        self.G_AB = ResnetGenerator(ngf=m["ngf"], n_blocks=m["n_blocks"]).to(self.device)
        self.G_BA = ResnetGenerator(ngf=m["ngf"], n_blocks=m["n_blocks"]).to(self.device)
        self.D_A = PatchDiscriminator(ndf=m["ndf"], n_layers=m["n_layers_d"]).to(self.device)
        self.D_B = PatchDiscriminator(ndf=m["ndf"], n_layers=m["n_layers_d"]).to(self.device)
        for net in (self.G_AB, self.G_BA, self.D_A, self.D_B):
            init_weights(net)

        t = cfg["train"]
        betas = (t["beta1"], 0.999)
        g_params = list(self.G_AB.parameters()) + list(self.G_BA.parameters())
        d_params = list(self.D_A.parameters()) + list(self.D_B.parameters())
        self.opt_G = torch.optim.Adam(g_params, lr=t["lr"], betas=betas)
        self.opt_D = torch.optim.Adam(d_params, lr=t["lr"], betas=betas)
        self.sched_G = torch.optim.lr_scheduler.LambdaLR(self.opt_G, self._lr_lambda)
        self.sched_D = torch.optim.lr_scheduler.LambdaLR(self.opt_D, self._lr_lambda)

        self.use_amp = bool(t["amp"]) and self.device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)
        self.gan_loss = LSGANLoss()
        self.pool_A, self.pool_B = ImagePool(t["pool_size"]), ImagePool(t["pool_size"])

        self.out_dir = Path(t["out_dir"]) / cfg["experiment"]
        self.ckpt_path = self.out_dir / "checkpoints" / "last.pt"
        self.start_epoch = 0
        self.gpu_seconds = 0.0

    # ------------------------------------------------------------------ utilitaires
    def _lr_lambda(self, epoch: int) -> float:
        t = self.cfg["train"]
        keep = t["epochs"] - t["epochs_decay"]
        return 1.0 - max(0, epoch - keep) / float(t["epochs_decay"] + 1)

    def _autocast(self):
        return torch.autocast("cuda", dtype=torch.float16) if self.use_amp else nullcontext()

    def save_checkpoint(self, epoch: int, path: Path | None = None) -> Path:
        path = path or self.ckpt_path
        path.parent.mkdir(parents=True, exist_ok=True)
        state = {
            "epoch": epoch,
            "config": self.cfg,
            "gpu_seconds": self.gpu_seconds,
            "G_AB": self.G_AB.state_dict(),
            "G_BA": self.G_BA.state_dict(),
            "D_A": self.D_A.state_dict(),
            "D_B": self.D_B.state_dict(),
            "opt_G": self.opt_G.state_dict(),
            "opt_D": self.opt_D.state_dict(),
            "sched_G": self.sched_G.state_dict(),
            "sched_D": self.sched_D.state_dict(),
            "scaler": self.scaler.state_dict(),
        }
        tmp = path.with_suffix(".tmp")
        torch.save(state, tmp)
        tmp.replace(path)  # écriture atomique : pas de checkpoint corrompu si coupure
        return path

    def load_checkpoint(self, path: Path) -> None:
        state = torch.load(path, map_location=self.device, weights_only=False)
        for key in ("G_AB", "G_BA", "D_A", "D_B"):
            getattr(self, key).load_state_dict(state[key])
        self.opt_G.load_state_dict(state["opt_G"])
        self.opt_D.load_state_dict(state["opt_D"])
        self.sched_G.load_state_dict(state["sched_G"])
        self.sched_D.load_state_dict(state["sched_D"])
        self.scaler.load_state_dict(state["scaler"])
        self.start_epoch = state["epoch"] + 1
        self.gpu_seconds = state.get("gpu_seconds", 0.0)
        hours = self.gpu_seconds / 3600
        print(f"[reprise] epoch {self.start_epoch}, {hours:.2f} h GPU déjà utilisées")

    # ------------------------------------------------------------------ une itération
    def train_step(self, real_A: torch.Tensor, real_B: torch.Tensor) -> dict[str, float]:
        lw = self.cfg["loss"]
        lam_c, lam_id = lw["lambda_cycle"], lw["lambda_identity"] * lw["lambda_cycle"]

        # ---- Générateurs
        for d in (self.D_A, self.D_B):
            d.requires_grad_(False)
        self.opt_G.zero_grad(set_to_none=True)
        with self._autocast():
            fake_B = self.G_AB(real_A)  # restauration
            fake_A = self.G_BA(real_B)  # dégradation (générateur inverse)
            rec_A = self.G_BA(fake_B)
            rec_B = self.G_AB(fake_A)
            loss_adv = self.gan_loss(self.D_B(fake_B), True) + self.gan_loss(self.D_A(fake_A), True)
            loss_cyc = (rec_A - real_A).abs().mean() + (rec_B - real_B).abs().mean()
            loss_id = torch.zeros((), device=self.device)
            if lam_id > 0:
                loss_id = (self.G_AB(real_B) - real_B).abs().mean() + (
                    self.G_BA(real_A) - real_A
                ).abs().mean()
        # Pertes B / C calculées en float32 (Sobel et moyennes : plus stables)
        loss_edge = torch.zeros((), device=self.device)
        loss_color = torch.zeros((), device=self.device)
        if lw["lambda_edge"] > 0:
            loss_edge = edge_consistency_loss(real_A, fake_B.float()) + edge_consistency_loss(
                real_B, fake_A.float()
            )
        if lw["lambda_color"] > 0:
            loss_color = color_balance_loss(fake_B.float())
        loss_G = (
            loss_adv + lam_c * loss_cyc + lam_id * loss_id
            + lw["lambda_edge"] * loss_edge + lw["lambda_color"] * loss_color
        )
        self.scaler.scale(loss_G).backward()
        self.scaler.step(self.opt_G)

        # ---- Discriminateurs
        for d in (self.D_A, self.D_B):
            d.requires_grad_(True)
        self.opt_D.zero_grad(set_to_none=True)
        fake_B_pool = self.pool_B.query(fake_B.detach())
        fake_A_pool = self.pool_A.query(fake_A.detach())
        with self._autocast():
            loss_D_B = 0.5 * (
                self.gan_loss(self.D_B(real_B), True) + self.gan_loss(self.D_B(fake_B_pool), False)
            )
            loss_D_A = 0.5 * (
                self.gan_loss(self.D_A(real_A), True) + self.gan_loss(self.D_A(fake_A_pool), False)
            )
        self.scaler.scale(loss_D_A + loss_D_B).backward()
        self.scaler.step(self.opt_D)
        self.scaler.update()

        return {
            "loss_G": loss_G.item(), "loss_adv": loss_adv.item(), "loss_cycle": loss_cyc.item(),
            "loss_identity": loss_id.item(), "loss_edge": loss_edge.item(),
            "loss_color": loss_color.item(), "loss_D_A": loss_D_A.item(),
            "loss_D_B": loss_D_B.item(),
        }

    # ------------------------------------------------------------------ validation
    @torch.no_grad()
    def validate(self, loader: DataLoader, epoch: int) -> dict[str, float]:
        """PSNR/SSIM contre les références de **validation** (jamais le test)."""
        self.G_AB.eval()
        scores: dict[str, list[float]] = {"val_psnr": [], "val_ssim": [], "val_uciqe": []}
        samples = []
        for batch in loader:
            out = self.G_AB(batch["raw"].to(self.device))
            for i in range(out.shape[0]):
                pred = tensor_to_uint8(out[i])
                ref = tensor_to_uint8(batch["ref"][i])
                scores["val_psnr"].append(psnr(pred, ref))
                scores["val_ssim"].append(ssim(pred, ref))
                scores["val_uciqe"].append(uciqe(pred))
                if len(samples) < 8:
                    samples.append(np.concatenate([tensor_to_uint8(batch["raw"][i]), pred, ref], 1))
        self.G_AB.train()
        if samples:
            grid_path = self.out_dir / "samples" / f"epoch_{epoch:03d}.png"
            grid_path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(np.concatenate(samples, 0)).save(grid_path)
        return {k: float(np.mean(v)) for k, v in scores.items()}

    # ------------------------------------------------------------------ boucle principale
    def fit(self, resume: bool = True) -> Path:
        cfg, t, d = self.cfg, self.cfg["train"], self.cfg["data"]
        splits = Path(d["splits_dir"])
        train_ds = UnpairedDataset(
            Path(d["raw_dir"]), load_split(splits / "uieb_train_A.txt"),
            Path(d["ref_dir"]), load_split(splits / "uieb_train_B.txt"),
            size=d["image_size"],
        )
        val_ds = PairedEvalDataset(
            Path(d["raw_dir"]), Path(d["ref_dir"]), load_split(splits / "uieb_val.txt"),
            size=d["image_size"],
        )
        g = torch.Generator().manual_seed(cfg["seed"])
        pin = self.device.type == "cuda"
        train_loader = DataLoader(
            train_ds, batch_size=t["batch_size"], shuffle=True, drop_last=True,
            num_workers=d["num_workers"], pin_memory=pin, generator=g,
            persistent_workers=d["num_workers"] > 0,
        )
        val_loader = DataLoader(val_ds, batch_size=8, num_workers=0)

        if resume and self.ckpt_path.exists():
            self.load_checkpoint(self.ckpt_path)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        (self.out_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

        tracker = _Tracker(cfg)
        last_ckpt = time.time()
        epoch_times: list[float] = []
        step = self.start_epoch * len(train_loader)
        try:
            for epoch in range(self.start_epoch, t["epochs"]):
                t0 = time.time()
                totals: dict[str, float] = {}
                for batch in train_loader:
                    logs = self.train_step(
                        batch["A"].to(self.device, non_blocking=True),
                        batch["B"].to(self.device, non_blocking=True),
                    )
                    for k, v in logs.items():
                        totals[k] = totals.get(k, 0.0) + v
                    step += 1
                    if time.time() - last_ckpt > t["checkpoint_minutes"] * 60:
                        self.save_checkpoint(epoch - 1)  # reprise au début de l'époque courante
                        last_ckpt = time.time()
                self.sched_G.step()
                self.sched_D.step()
                self.gpu_seconds += time.time() - t0
                epoch_times.append(time.time() - t0)

                means = {k: v / len(train_loader) for k, v in totals.items()}
                means["lr"] = self.opt_G.param_groups[0]["lr"]
                if (epoch + 1) % t["sample_every_epochs"] == 0 or epoch + 1 == t["epochs"]:
                    means.update(self.validate(val_loader, epoch + 1))
                tracker.log(means, step=epoch + 1)
                print(
                    f"[{cfg['experiment']}] epoch {epoch + 1}/{t['epochs']} "
                    f"({time.time() - t0:.1f}s) "
                    + " ".join(f"{k}={v:.4f}" for k, v in means.items())
                )
                self.save_checkpoint(epoch)
                last_ckpt = time.time()

            final = self.out_dir / "final.pt"
            self.save_checkpoint(t["epochs"] - 1, final)
            # La durée médiane d'une époque × nombre d'époques n'est pas faussée
            # par une mise en veille ou un passage sur batterie ponctuel.
            median_epoch = float(np.median(epoch_times)) if epoch_times else float("nan")
            (self.out_dir / "gpu_time.json").write_text(
                json.dumps({
                    "gpu_hours_wallclock": self.gpu_seconds / 3600,
                    "median_epoch_seconds": median_epoch,
                    "gpu_hours_estimated": median_epoch * t["epochs"] / 3600,
                    "device": torch.cuda.get_device_name() if pin else "cpu",
                }),
                encoding="utf-8",
            )
            tracker.artifact(self.out_dir / "gpu_time.json")
            return final
        finally:
            tracker.close()
