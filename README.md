# AquaVision Smart

Restauration d'images sous-marines par **CycleGAN non apparié** (128 px, poids appris depuis zéro),
puis évaluation de l'utilité des images restaurées pour la **détection de déchets marins** (TrashCan).

| Modèle | Description |
|---|---|
| A | CycleGAN standard (adversarial LSGAN + cycle + identité) |
| B | A + perte de constance des contours (Sobel) |
| C | B + régularisation colorimétrique faible (gray world) |
| Classique | Balance des blancs gray world + CLAHE |

## Livrables

| Livrable | Emplacement |
|---|---|
| **Notebook de reproduction** (exécuté, résultats comparés au rapport) | [`notebooks/AquaVision_results.ipynb`](notebooks/AquaVision_results.ipynb) |
| **Article IEEE** (anglais + version française), sources LaTeX | [`reports/ieee/`](reports/ieee/) — zip Overleaf : `reports/AquaVision_IEEE_overleaf.zip` |
| **Poids** (CycleGAN A, B, C, ablation ; 15 détecteurs YOLOv8n) | [Release v1.0](https://github.com/PALIGWENDE/AquaVision-Smart/releases/tag/v1.0) |
| **Jeu généré** (test UIEB restauré + `metadata.json`) | régénéré par le notebook dans `data/generated/uieb_test/` (licence UIEB : non redistribué) |
| Résultats chiffrés | [`reports/RESULTATS.md`](reports/RESULTATS.md), [`reports/INTERVALLES.md`](reports/INTERVALLES.md) |
| Figures | [`reports/figures/en/`](reports/figures/en/), [`reports/figures/fr/`](reports/figures/fr/) |
| Fiche de données | [`DATA_CARD.md`](DATA_CARD.md) |
| Guide d'explication simplifié | [`reports/Guide_AquaVision_explique_simplement.pdf`](reports/Guide_AquaVision_explique_simplement.pdf) |

### Lancer le notebook

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt && pip install -e .
# placer UIEB dans data/raw/uieb/ et TrashCan dans data/raw/trashcan/ (voir « Données »)
jupyter notebook notebooks/AquaVision_results.ipynb
```

Le notebook télécharge les poids, régénère le jeu restauré, recalcule PSNR/SSIM/UIQM/UCIQE avec
IC 95 %, l'ablation, la détection (protocoles i et ii, 3 graines) et le contrôle de mémorisation,
et affiche l'écart avec les valeurs de l'article. `RUN_DETECTION = False` saute la partie YOLO (≈ 1 h sur RTX 3070). Exécution enregistrée : **toutes les valeurs recalculées sont identiques à celles de l'article**.

## Structure

```
configs/            configurations YAML des modèles A / B / C
data/splits/        listes de fichiers figées (versionnées) — les images ne sont pas redistribuées
scripts/            make_splits, train_cyclegan, evaluate_restoration, benchmark_speed
src/aquavision/
  data/             partitions + datasets (non apparié pour l'entraînement, apparié pour l'éval)
  models/           générateur ResNet, discriminateur PatchGAN
  training/         boucle d'entraînement (AMP, checkpoints, reprise, MLflow)
  losses.py         LSGAN, contours (B), couleur (C)
  metrics.py        PSNR, SSIM, UIQM, UCIQE, bootstrap IC 95 %
  restorers.py      interface commune Restorer (original, classique, CycleGAN)
tests/              tests pytest (unitaires + intégration sur mini-jeu synthétique)
reports/            résultats, figures, article
```

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126   # GPU NVIDIA
pip install -e ".[dev,tracking,eval]"
```

## Données

1. **UIEB** (https://li-chongyi.github.io/proj_benchmark.html) : placer `raw-890/` et
   `reference-890/` dans `data/raw/uieb/`.
2. **TrashCan 1.0** (https://conservancy.umn.edu/handle/11299/214865) : dans `data/raw/trashcan/`
   (test applicatif uniquement).

## Utilisation

```bash
# 1. Figer les partitions (une seule fois, puis git add data/splits)
python scripts/make_splits.py

# 2. Entraîner (relancer la même commande reprend au dernier checkpoint)
python scripts/train_cyclegan.py --config configs/A_baseline.yaml
python scripts/train_cyclegan.py --config configs/B_edge.yaml
python scripts/train_cyclegan.py --config configs/C_edge_color.yaml

# 3. Évaluer sur le test UIEB (une fois les modèles figés)
python scripts/evaluate_restoration.py --checkpoints outputs/*/final.pt --save-images

# Suivi des expériences
mlflow ui --backend-store-uri sqlite:///mlflow.db

# Tests et qualité
pytest --cov=src/aquavision
ruff check src tests scripts
```

## Service d'inférence (API + Docker)

```bash
# Local
uvicorn aquavision.api.app:app --port 8000        # doc interactive : http://localhost:8000/docs
curl -F "file=@image.jpg" "http://localhost:8000/restore?method=C" -o restauree.png

# Conteneur (CPU), poids montés en lecture seule
docker compose up --build                          # API :8000, MLflow :5000
```

Endpoints : `GET /health`, `GET /methods`, `POST /restore?method=original|grayworld_clahe|A|B|C`
(l'en-tête `X-Inference-Ms` donne le temps d'inférence).

## Règles du protocole respectées dans le code

- Partitions UIEB figées par image (test 150 / val 90 / train 650) avec graine fixe.
- Domaines A et B tirés de **scènes disjointes** du train (`make_uieb_splits`, testé).
- Les références appariées ne sont **jamais** utilisées dans une perte ; seulement en
  validation (suivi) et en test (PSNR/SSIM).
- Même code, même budget pour A, B et C ; seuls les poids de perte changent.
- Temps GPU réel enregistré dans `outputs/<exp>/gpu_time.json`.

## Code repris et assistance IA (déclaration obligatoire)

- Architecture CycleGAN adaptée de https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix
  (code de départ autorisé par la fiche).
- Le squelette du dépôt, les modules et les tests ont été rédigés avec l'aide de
  l'assistant IA **Claude Code (Anthropic)**, puis relus et validés par le groupe.
