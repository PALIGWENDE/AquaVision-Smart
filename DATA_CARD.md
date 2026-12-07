# Fiche de données — AquaVision Smart

## 1. Données sources (non redistribuées)

| Jeu | Origine | Licence / usage | Rôle dans le projet |
|---|---|---|---|
| **UIEB** (Li et al., 2019) — 890 images brutes + 890 références | https://li-chongyi.github.io/proj_benchmark.html | Recherche académique uniquement, redistribution interdite | Entraînement non apparié du CycleGAN, validation, test PSNR/SSIM |
| **TrashCan 1.0** (Hong et al., 2020), version « instance » — 7 212 images, 22 classes | https://conservancy.umn.edu/handle/11299/214865 | Conditions de l'UMN Digital Conservancy, citation obligatoire | Test applicatif uniquement (détection) |

Rappel : les références UIEB sont les **meilleures sorties de méthodes d'amélioration** jugées par
des volontaires, pas une vérité terrain physique.

## 2. Partitions (figées avant toute génération, versionnées dans `data/splits/`)

**UIEB** — partition par image, graine 42 :

| Partition | Taille | Usage |
|---|---|---|
| `uieb_train_A` | 325 | domaine A (images brutes) |
| `uieb_train_B` | 325 | domaine B (références) — **scènes disjointes de train_A** |
| `uieb_val` | 90 | suivi de l'entraînement, ablation |
| `uieb_test` | 150 | évaluation finale uniquement |

**TrashCan** — re-partition **par vidéo**, graine 42 (le découpage officiel train/val partage
113 vidéos sur 115, donc des trames quasi identiques des deux côtés) :

| Partition | Images |
|---|---|
| `trashcan_train` | 5 166 |
| `trashcan_val` | 911 |
| `trashcan_test` | 1 135 |

Aucune vidéo n'est partagée entre partitions (vérifié par `check_video_disjoint`, testé).

## 3. Données produites

| Dossier | Contenu | Paramètres de génération |
|---|---|---|
| `reports/restoration/images/<méthode>/` | Test UIEB restauré (128 px) | `scripts/evaluate_restoration.py --save-images` |
| `data/processed/trashcan_<méthode>/` | TrashCan complet restauré, format YOLO (images + labels identiques) | `scripts/prepare_trashcan.py`, transfert basse résolution, côté court 128 px |

Méthodes : `original`, `grayworld_clahe` (CLAHE clip 2.0, tuiles 8×8), `A` (CycleGAN standard),
`B` (+ contours, λ_edge = 1), `C` (+ couleur, λ_edge = 1, λ_color = 0.5). Configurations exactes
dans `configs/` et dans `outputs/<modèle>/config.json`.

Ces données dérivées héritent des licences des sources : elles ne sont **pas** publiées dans le
dépôt, seuls les scripts qui les régénèrent le sont.

## 4. Biais et limites connus

- UIEB contient majoritairement des scènes côtières peu profondes et colorées ; TrashCan des
  images de ROV en eau profonde (JAMSTEC), sombres et bleu-vert : **décalage de domaine** important
  entre l'entraînement du générateur et l'application.
- Incrustations de texte (horodatage, télémétrie) sur les images TrashCan.
- Classes TrashCan très déséquilibrées (ex. `rov` 2 633 annotations, `trash_cup` 47).
- Une seule graine pour les générateurs (budget de calcul) : limite déclarée.
- **Doublons dans UIEB** : 7 paires d'images identiques au pixel près sous des noms différents
  (180/646, 550/558, 582/648, 684/815, 701/786, 708/829, 720/831). La partition étant faite par nom,
  701 (test) duplique 786 (train_B), 708 (val) duplique 829 (train_A) et 180 (train_B) duplique
  646 (train_A). Impact mesuré sur le test : < 0,05 dB de PSNR (voir `reports/memorization/`).
