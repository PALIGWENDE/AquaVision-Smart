# Données restaurées — test UIEB

Sorties des méthodes de restauration sur les **150 images du test UIEB** (`data/splits/uieb_test.txt`),
produites une seule fois avec les modèles figés.

## Organisation

```
reports/restoration/
  summary.csv            moyenne [IC 95 % bootstrap, 2000 tirages] par méthode
  per_image.json         valeur de chaque métrique pour chaque image
  images/<méthode>/<nom>.png   (non versionné : licence UIEB)
```

| Dossier | Méthode | Paramètres |
|---|---|---|
| `original` | image brute redimensionnée | — |
| `grayworld_clahe` | gray world + CLAHE sur L (Lab) | clip 2.0, tuiles 8×8 |
| `A_baseline` | CycleGAN standard | `configs/A_baseline.yaml` |
| `B_edge` | + constance des contours | `configs/B_edge.yaml` (λ_edge = 1) |
| `C_edge_color` | + régularisation couleur | `configs/C_edge_color.yaml` (λ_edge = 1, λ_color = 0,5) |

- Format : PNG RGB 8 bits, 128 × 128 px (redimensionnement + recadrage central, `eval_transform`).
- Les noms de fichier sont ceux d'UIEB : la référence correspondante est
  `data/raw/uieb/reference-890/<nom>`.
- Le générateur utilisé est `G_AB` de `outputs/<modèle>/final.pt` (époque 200, une seule graine).

## Régénérer

```bash
python scripts/evaluate_restoration.py \
  --checkpoints outputs/A_baseline/final.pt outputs/B_edge/final.pt outputs/C_edge_color/final.pt \
  --save-images
```

Les images ne sont pas redistribuées (UIEB : usage académique, redistribution interdite) ;
seuls le code et les paramètres qui les régénèrent le sont. Voir aussi [`DATA_CARD.md`](../../DATA_CARD.md).
