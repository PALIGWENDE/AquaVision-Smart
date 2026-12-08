"""Construit notebooks/AquaVision_results.ipynb (cellules définies ici, lisibles en revue de code).

    python scripts/build_notebook.py
    jupyter nbconvert --to notebook --execute --inplace notebooks/AquaVision_results.ipynb
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

CELLS: list[tuple[str, str]] = [
("md", r"""# AquaVision Smart — reproduction des résultats de l'article

Ce notebook **recalcule chaque tableau de l'article** à partir des poids publiés et des données
originales, puis compare les valeurs obtenues à celles du rapport.

| Partie | Ce qui est recalculé | Données nécessaires | Durée (RTX 3070) |
|---|---|---|---|
| 1 | Données originales, partitions, contrôle de fuite | UIEB | < 1 min |
| 2 | **Jeu généré** (test UIEB restauré) + PSNR, SSIM, UIQM, UCIQE, IC 95 % | UIEB | ~1 min |
| 3 | Ablation (validation) | UIEB | < 1 min |
| 4 | Détection TrashCan, protocoles (i) et (ii), 3 graines | TrashCan | ~60 min, 3 graines (~20 min avec `DETECTION_SEEDS = [0]`) ; + ~40 min si le jeu restauré doit être créé |
| 5 | Contrôle de mémorisation | UIEB | ~1 min |

**Installation** (depuis la racine du dépôt) :
```bash
pip install -r requirements.txt && pip install -e .
```
**Données originales** (licences : non redistribuées dans le dépôt) :
- UIEB : https://li-chongyi.github.io/proj_benchmark.html → `data/raw/uieb/raw-890/` et `data/raw/uieb/reference-890/`
- TrashCan 1.0 : https://conservancy.umn.edu/handle/11299/214865 → `data/raw/trashcan/dataset/instance_version/`

Les **poids** (CycleGAN A, B, C, ablation et 15 détecteurs YOLOv8n) sont téléchargés automatiquement
depuis la release GitHub `v1.0`. Les partitions figées sont versionnées dans `data/splits/`."""),
("code", r"""from pathlib import Path
import os, sys, json, csv, hashlib, subprocess, urllib.request, datetime

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
os.chdir(ROOT)
for p in (ROOT / "src", ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

# ---- options
RUN_DETECTION = True          # False : n'exécute pas YOLO, affiche les résultats enregistrés
DETECTION_SEEDS = [0, 1, 2]   # [0] pour une exécution rapide
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

pd.set_option("display.width", 200)
print("racine :", ROOT)
print("device :", DEVICE, torch.cuda.get_device_name(0) if DEVICE == "cuda" else "")
print("torch", torch.__version__)"""),
("md", "## 0. Téléchargement des poids (release GitHub v1.0)"),
("code", r"""RELEASE_URL = "https://github.com/PALIGWENDE/AquaVision-Smart/releases/download/v1.0/"
WEIGHTS = ROOT / "models" / "release"
WEIGHTS.mkdir(parents=True, exist_ok=True)
CYCLEGANS = ["A_baseline", "B_edge", "C_edge_color",
             "abl_edge0.5", "abl_edge2", "abl_color0.1", "abl_color2"]
DOMAINS = ["original", "grayworld_clahe", "A", "B", "C"]
files = [f"cyclegan_{m}_G_AB.pt" for m in CYCLEGANS]
files += [f"yolov8n_trashcan_{d}_s{s}.pt" for d in DOMAINS for s in DETECTION_SEEDS]
for f in files:
    dst = WEIGHTS / f
    if not dst.exists():
        print("téléchargement", f)
        urllib.request.urlretrieve(RELEASE_URL + f, dst)
print(len(files), "fichiers de poids prêts dans", WEIGHTS.relative_to(ROOT))

def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]"""),
("md", r"""## 1. Données originales et partitions

Les partitions ont été figées **avant tout entraînement** (graine 42). Sur UIEB, `train_A` (images
brutes) et `train_B` (références) viennent de **scènes disjointes** : l'apprentissage est réellement
non apparié."""),
("code", r"""from aquavision.data.splits import load_split, UIEBSplits, check_no_leakage
from aquavision.data.datasets import eval_transform, load_rgb

SPLITS = ROOT / "data" / "splits"
RAW, REF = ROOT / "data/raw/uieb/raw-890", ROOT / "data/raw/uieb/reference-890"
HAS_UIEB = RAW.exists() and REF.exists()
uieb = {k: load_split(SPLITS / f"uieb_{k}.txt") for k in ["train_A", "train_B", "val", "test"]}
check_no_leakage(UIEBSplits(train_a=uieb["train_A"], train_b=uieb["train_B"],
                            val=uieb["val"], test=uieb["test"]))
print("UIEB :", {k: len(v) for k, v in uieb.items()}, "— aucune scène partagée ✔")

from aquavision.detection.trashcan import load_splits as tc_load_splits, check_video_disjoint
tc = tc_load_splits(SPLITS)
check_video_disjoint(tc)
print("TrashCan :", {k: len(v) for k, v in tc.items()}, "— aucune vidéo partagée ✔")
print("UIEB présent :", HAS_UIEB)

if HAS_UIEB:
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(2, 4, figsize=(12, 6))
    for c, n in enumerate(rng.choice(uieb["train_A"], 4, replace=False)):
        ax[0, c].imshow(eval_transform(load_rgb(RAW / n), 128)); ax[0, c].set_title(f"train_A {n}")
    for c, n in enumerate(rng.choice(uieb["train_B"], 4, replace=False)):
        ax[1, c].imshow(eval_transform(load_rgb(REF / n), 128)); ax[1, c].set_title(f"train_B {n}")
    for a in ax.ravel(): a.axis("off")
    plt.suptitle("Domaines d'entraînement non appariés (scènes différentes)"); plt.show()"""),
("md", r"""## 2. Jeu généré : test UIEB restauré, et qualité d'image

Chaque méthode restaure les 150 images de test. Les sorties sont écrites dans
`data/generated/uieb_test/<méthode>/` (PNG 128 × 128) avec un fichier `metadata.json`
(poids utilisés, empreinte SHA-256, paramètres)."""),
("code", r"""from evaluate_restoration import evaluate
from aquavision.restorers import IdentityRestorer, GrayWorldClaheRestorer, CycleGANRestorer
from aquavision.metrics import bootstrap_ci

GEN = ROOT / "data" / "generated" / "uieb_test"
restorers = [IdentityRestorer(), GrayWorldClaheRestorer()]
restorers += [CycleGANRestorer(WEIGHTS / f"cyclegan_{m}_G_AB.pt", device=DEVICE, name=m)
              for m in ["A_baseline", "B_edge", "C_edge_color"]]

per_image = {}
if HAS_UIEB:
    for r in restorers:
        per_image[r.name] = evaluate(r, RAW, REF, uieb["test"], 128, GEN / r.name)
        w = WEIGHTS / f"cyclegan_{r.name}_G_AB.pt"
        meta = {"method": r.name, "source": "UIEB test split (data/splits/uieb_test.txt)",
                "n_images": len(uieb["test"]), "size": 128, "format": "PNG RGB 8 bits",
                "preprocessing": "resize + center crop (eval_transform)",
                "weights": w.name if w.exists() else None,
                "weights_sha256": sha256(w) if w.exists() else None,
                "params": {"grayworld_clahe": "clip 2.0, tiles 8x8"}.get(r.name),
                "created": datetime.datetime.now().isoformat(timespec="seconds")}
        (GEN / r.name / "metadata.json").write_text(json.dumps(meta, indent=1))
    print("jeu généré :", sorted(p.name for p in GEN.iterdir()))
else:
    print("UIEB absent : placez les images dans data/raw/uieb/ pour recalculer cette partie.")"""),
("code", r"""def parse(cell):
    m = float(cell.split(" ")[0]); lo, hi = (float(x) for x in cell.split("[")[1].rstrip("]").split(","))
    return m, lo, hi

report = {r["method"]: r for r in csv.DictReader(open(ROOT / "reports/restoration/summary.csv", encoding="utf-8"))}
rows = []
for m, scores in per_image.items():
    for k in ["psnr", "ssim", "uiqm", "uciqe"]:
        mean, lo, hi = bootstrap_ci(np.array(scores[k]))
        rows.append({"méthode": m, "métrique": k, "rapport": parse(report[m][k])[0],
                     "recalculé": round(mean, 4), "IC 95 %": f"[{lo:.3f}, {hi:.3f}]",
                     "écart": round(mean - parse(report[m][k])[0], 4)})
restoration = pd.DataFrame(rows)
display(restoration.pivot(index="méthode", columns="métrique", values="recalculé").loc[list(per_image)])
print("écart maximal |rapport - recalculé| :", restoration["écart"].abs().max() if rows else "n/a")"""),
("md", "### Écarts appariés avec le modèle retenu B (bootstrap sur les mêmes images)"),
("code", r"""from make_results_md import paired_diff
if per_image:
    out = []
    for m in per_image:
        if m == "B_edge": continue
        row = {"B − méthode": m}
        for k in ["psnr", "ssim"]:
            d, lo, hi = paired_diff(np.array(per_image["B_edge"][k]), np.array(per_image[m][k]))
            row[k] = f"{d:+.3f} [{lo:+.3f}, {hi:+.3f}]" + (" *" if lo > 0 or hi < 0 else "")
        out.append(row)
    display(pd.DataFrame(out).set_index("B − méthode"))
    print("* : significatif (0 hors de l'intervalle)")"""),
("code", r"""if per_image:
    names = uieb["test"]; idx = np.random.default_rng(7).choice(len(names), 4, replace=False)
    cols = list(per_image) + ["référence"]
    fig, ax = plt.subplots(len(idx), len(cols), figsize=(2.2 * len(cols), 2.2 * len(idx)))
    for r, i in enumerate(idx):
        stem = Path(names[i]).with_suffix(".png").name
        for c, m in enumerate(cols):
            img = eval_transform(load_rgb(REF / names[i]), 128) if m == "référence" else plt.imread(GEN / m / stem)
            ax[r, c].imshow(img); ax[r, c].axis("off")
            if r == 0: ax[r, c].set_title(m)
            if m != "référence": ax[r, c].text(2, 12, f"{per_image[m]['psnr'][i]:.1f} dB", color="yellow")
    plt.tight_layout(); plt.show()"""),
("md", "## 3. Ablation (validation UIEB, jamais le test)"),
("code", r"""abl_report = {r["method"]: r for r in csv.DictReader(open(ROOT / "reports/ablation_val/summary.csv", encoding="utf-8"))}
if HAS_UIEB:
    rows = []
    for m, label in [("abl_edge0.5", "λ_edge 0.5"), ("B_edge", "λ_edge 1 (B)"), ("abl_edge2", "λ_edge 2"),
                     ("abl_color0.1", "λ_color 0.1"), ("C_edge_color", "λ_color 0.5 (C)"), ("abl_color2", "λ_color 2")]:
        r = CycleGANRestorer(WEIGHTS / f"cyclegan_{m}_G_AB.pt", device=DEVICE, name=m)
        s = evaluate(r, RAW, REF, uieb["val"], 128, None)
        rows.append({"réglage": label, "PSNR": round(np.mean(s["psnr"]), 2), "SSIM": round(np.mean(s["ssim"]), 4),
                     "PSNR rapport": parse(abl_report[m]["psnr"])[0], "SSIM rapport": parse(abl_report[m]["ssim"])[0]})
    display(pd.DataFrame(rows).set_index("réglage"))"""),
("md", r"""## 4. Utilité pour la détection (TrashCan)

- **(i)** détecteur entraîné sur les images originales, **gelé**, évalué sur le test original et restauré ;
- **(ii)** détecteur **réentraîné** sur le train restauré, évalué sur le test restauré.

Les détecteurs entraînés sont ceux de la release (`yolov8n_trashcan_<domaine>_s<graine>.pt`). Le seuil
de confiance est choisi sur la **validation**. Si les jeux restaurés n'existent pas encore, ils sont
créés à partir de TrashCan brut (≈ 40 min)."""),
("code", r"""PROC = ROOT / "data" / "processed"
HAS_TC_RAW = (ROOT / "data/raw/trashcan/dataset/instance_version").exists()
missing = [d for d in DOMAINS if not (PROC / f"trashcan_{d}" / "data.yaml").exists()]
if RUN_DETECTION and missing and HAS_TC_RAW:
    subprocess.run([sys.executable, "scripts/prepare_trashcan.py", "--methods", *missing], check=True)
HAS_TC = all((PROC / f"trashcan_{d}" / "data.yaml").exists() for d in DOMAINS)
print("jeux TrashCan prêts :", HAS_TC)"""),
("code", r"""import detection_protocols as dp
from aquavision.detection.metrics import DetectionEvaluator
from aquavision.detection.trashcan import trash_class_ids

stored = json.loads((ROOT / "reports/detection/runs.json").read_text())
stored = {(r["protocol"], r["train"], r["test"], r["seed"]): r for r in stored}
conditions = [("i", "original", d) for d in DOMAINS] + [("ii", d, d) for d in DOMAINS[1:]]
rows = []
if RUN_DETECTION and HAS_TC:
    names = dp._class_names(); trash = trash_class_ids(names)
    for proto, tr, te in conditions:
        for seed in DETECTION_SEEDS:
            w = WEIGHTS / f"yolov8n_trashcan_{tr}_s{seed}.pt"
            conf = DetectionEvaluator(dp.predict(w, tr, "val", 480), len(names)).best_f1_conf()
            test = DetectionEvaluator(dp.predict(w, te, "test", 480), len(names))
            # valeur ponctuelle = celle du rapport (les IC bootstrap y sont déjà publiés)
            m_all = test.compute(conf=conf)
            m_tr = test.compute(conf=conf, classes=trash)
            ref = stored[(proto, tr, te, seed)]
            rows.append({"protocole": proto, "entraîné": tr, "testé": te, "graine": seed,
                         "mAP50": m_all["mAP50"], "mAP50 rapport": ref["all_mAP50"][0],
                         "rappel": m_all["recall"], "mAP50 déchets": m_tr["mAP50"]})
            print(proto, tr, "->", te, seed, f"mAP50={m_all['mAP50']:.4f} (rapport {ref['all_mAP50'][0]:.4f})")
else:
    print("Détection non recalculée : affichage des résultats enregistrés.")
    for (proto, tr, te, seed), r in stored.items():
        rows.append({"protocole": proto, "entraîné": tr, "testé": te, "graine": seed,
                     "mAP50": None, "mAP50 rapport": r["all_mAP50"][0],
                     "rappel": r["all_recall"][0], "mAP50 déchets": r["trash_mAP50"][0]})
det = pd.DataFrame(rows)"""),
("code", r"""col = "mAP50" if det["mAP50"].notna().all() else "mAP50 rapport"
summary = det.groupby(["protocole", "entraîné", "testé"], sort=False).agg(
    mAP50_moy=(col, "mean"), mAP50_std=(col, "std"), rapport=("mAP50 rapport", "mean"),
    rappel=("rappel", "mean"), dechets=("mAP50 déchets", "mean")).round(4)
display(summary)
if col == "mAP50":
    print("écart maximal par graine |recalculé - rapport| :", (det["mAP50"] - det["mAP50 rapport"]).abs().max().round(5))"""),
("md", r"""## 5. Contrôle de mémorisation

Plus proche voisin dans `train_B` (caractéristiques AlexNet), seuil de quasi-doublon fixé sur la
validation (99ᵉ centile). Le script est relancé sur le jeu généré à la partie 2."""),
("code", r"""if HAS_UIEB:
    out = ROOT / "data/generated/memorization"
    subprocess.run([sys.executable, "scripts/memorization_check.py", "--images", str(GEN),
                    "--out", str(out), "--device", DEVICE], check=True, capture_output=True)
    new = pd.read_csv(out / "summary.csv").set_index("requete")
    old = pd.read_csv(ROOT / "reports/memorization/summary.csv").set_index("requete")
    display(pd.concat({"recalculé": new[["sim_max_trainB", "taux_quasi_doublons_trainB"]],
                       "rapport": old[["sim_max_trainB", "taux_quasi_doublons_trainB"]]}, axis=1))"""),
("md", r"""## 6. Figures de l'article

Générées par `python scripts/make_showcase_figures.py --lang en` (et `--lang fr`)."""),
("code", r"""from IPython.display import Image, display as show
for f in ["results_summary.png", "uieb_success_failure.png", "trashcan_detections.jpg"]:
    p = ROOT / "reports/figures/en" / f
    if p.exists():
        show(Image(filename=str(p), width=900))"""),
]


def build() -> dict:
    cells = []
    for kind, src in CELLS:
        lines = src.strip("\n").split("\n")
        source = [ln + "\n" for ln in lines[:-1]] + [lines[-1]]
        cell = {"cell_type": "markdown" if kind == "md" else "code", "metadata": {},
                "source": source}
        if kind == "code":
            cell.update({"execution_count": None, "outputs": []})
        cells.append(cell)
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4, "nbformat_minor": 5,
    }


def main() -> None:
    out = ROOT / "notebooks" / "AquaVision_results.ipynb"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(build(), indent=1, ensure_ascii=False), encoding="utf-8")
    print("écrit", out)


if __name__ == "__main__":
    main()
