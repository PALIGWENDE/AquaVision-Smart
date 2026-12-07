# Résultats AquaVision Smart

## Qualité de restauration (UIEB, 150 images de test, 128 px)

| Méthode | PSNR ↑ | SSIM ↑ | UIQM ↑ | UCIQE ↑ |
|---|---|---|---|---|
| Originales | 17,64 | 0,763 | 2,763 | 21,44 |
| Gray world + CLAHE | 15,95 | **0,789** | 3,199 | 24,98 |
| A (standard) | 19,78 | 0,745 | 3,240 | 27,65 |
| B (+ contours) | **20,21** | 0,787 | 3,252 | **27,92** |
| C (+ couleur) | 20,19 | 0,787 | **3,258** | 27,91 |

PSNR et SSIM sont mesurés contre les références UIEB (meilleure amélioration choisie par des volontaires, pas une vérité physique). UIQM et UCIQE sont sans référence.

## Ablation (validation UIEB, 90 images)

| Méthode | PSNR ↑ | SSIM ↑ | UIQM ↑ | UCIQE ↑ |
|---|---|---|---|---|
| Originales | 17,23 | 0,754 | 2,758 | 20,38 |
| Gray world + CLAHE | 16,51 | 0,797 | 3,227 | 24,96 |
| B (+ contours) | 20,39 | 0,784 | 3,296 | 27,51 |
| C (+ couleur) | 20,06 | 0,775 | **3,316** | 27,51 |
| λ_color = 0,1 | 20,37 | 0,785 | 3,293 | 27,05 |
| λ_color = 2 | **20,44** | 0,783 | 3,311 | **27,57** |
| λ_edge = 0,5 | 19,99 | 0,768 | 3,291 | 27,13 |
| λ_edge = 2 | 20,42 | **0,808** | 3,285 | 27,30 |

B = λ_edge 1 ; C = λ_edge 1 + λ_color 0,5. Le SSIM monte avec le poids des contours ; le poids couleur ne change rien de mesurable.

## Utilité pour la détection (TrashCan, 1 135 images de test, YOLOv8n, 3 graines)

Moyenne ± écart-type sur les graines. (i) : détecteur entraîné sur les originales puis gelé ; (ii) : détecteur réentraîné sur le même type d'image que le test.

| Protocole | Entraîné sur | Testé sur | mAP@50 | mAP@50-95 | Rappel | mAP@50 déchets |
|---|---|---|---|---|---|---|
| (i) | Originales | Originales | 0,1607 ± 0,0323 | 0,1061 ± 0,0171 | 0,1706 ± 0,0244 | 0,0763 ± 0,0360 |
| (i) | Originales | Gray world + CLAHE | 0,1049 ± 0,0081 | 0,0684 ± 0,0078 | 0,1034 ± 0,0212 | 0,0223 ± 0,0047 |
| (i) | Originales | A | 0,0834 ± 0,0253 | 0,0476 ± 0,0135 | 0,0752 ± 0,0135 | 0,0233 ± 0,0150 |
| (i) | Originales | B | 0,1177 ± 0,0358 | 0,0754 ± 0,0240 | 0,0959 ± 0,0299 | 0,0449 ± 0,0263 |
| (i) | Originales | C | 0,1207 ± 0,0263 | 0,0809 ± 0,0187 | 0,0912 ± 0,0192 | 0,0475 ± 0,0178 |
| (ii) | Gray world + CLAHE | Gray world + CLAHE | 0,1760 ± 0,0101 | 0,1152 ± 0,0093 | 0,1875 ± 0,0160 | 0,0976 ± 0,0189 |
| (ii) | A | A | 0,1245 ± 0,0185 | 0,0759 ± 0,0166 | 0,1236 ± 0,0291 | 0,0479 ± 0,0276 |
| (ii) | B | B | 0,1188 ± 0,0088 | 0,0729 ± 0,0047 | 0,1261 ± 0,0110 | 0,0486 ± 0,0149 |
| (ii) | C | C | 0,1473 ± 0,0412 | 0,0954 ± 0,0292 | 0,1531 ± 0,0386 | 0,0718 ± 0,0594 |

### AP@50 par classe (moyenne des 3 graines)

| Classe | (i) Originales | (i) Gray world + CLAHE | (i) A | (i) B | (i) C | (ii) Gray world + CLAHE | (ii) A | (ii) B | (ii) C |
|---|---|---|---|---|---|---|---|---|---|
| animal_crab | 0,759 | 0,619 | 0,444 | 0,618 | 0,649 | 0,788 | 0,689 | 0,562 | 0,749 |
| rov | 0,576 | 0,463 | 0,429 | 0,504 | 0,514 | 0,539 | 0,548 | 0,593 | 0,548 |
| trash_container | 0,501 | 0,056 | 0,126 | 0,309 | 0,311 | 0,709 | 0,142 | 0,256 | 0,383 |
| animal_eel | 0,271 | 0,292 | 0,163 | 0,257 | 0,235 | 0,435 | 0,232 | 0,205 | 0,258 |
| plant | 0,173 | 0,021 | 0,022 | 0,007 | 0,019 | 0,052 | 0,008 | 0,027 | 0,041 |
| trash_unknown_instance | 0,121 | 0,089 | 0,071 | 0,081 | 0,083 | 0,124 | 0,144 | 0,114 | 0,121 |
| animal_fish | 0,092 | 0,083 | 0,062 | 0,087 | 0,087 | 0,103 | 0,076 | 0,071 | 0,097 |
| trash_bag | 0,058 | 0,049 | 0,007 | 0,007 | 0,013 | 0,030 | 0,053 | 0,038 | 0,027 |
| animal_starfish | 0,015 | 0,000 | 0,004 | 0,006 | 0,000 | 0,020 | 0,007 | 0,004 | 0,017 |
| trash_net | 0,004 | 0,000 | 0,000 | 0,000 | 0,000 | 0,013 | 0,001 | 0,020 | 0,003 |
| trash_tarp | 0,002 | 0,002 | 0,001 | 0,000 | 0,002 | 0,000 | 0,087 | 0,002 | 0,101 |
| trash_can | 0,000 | 0,003 | 0,005 | 0,007 | 0,019 | 0,003 | 0,000 | 0,004 | 0,006 |
| animal_shells | 0,000 | 0,000 | 0,000 | 0,000 | 0,000 | 0,000 | 0,000 | 0,000 | 0,000 |
| trash_pipe | 0,000 | 0,000 | 0,000 | 0,000 | 0,000 | 0,000 | 0,004 | 0,000 | 0,000 |
| trash_cup | 0,000 | 0,001 | 0,000 | 0,000 | 0,000 | 0,000 | 0,000 | 0,000 | 0,003 |
| trash_rope | 0,000 | 0,000 | 0,000 | 0,000 | 0,000 | 0,000 | 0,000 | 0,002 | 0,000 |

Classes absentes du test (AP non défini) : animal_etc, trash_bottle, trash_branch, trash_clothing, trash_snack_wrapper, trash_wreckage.

## Contrôle de mémorisation (plus proche voisin AlexNet, test → train_B)

| Requête | Similarité moyenne | Similarité max. | Taux de quasi-doublons |
|---|---|---|---|
| Références du test (témoin) | 0,793 | 1,000 | 2,7 % |
| Originales | 0,793 | 0,951 | 2,0 % |
| Gray world + CLAHE | 0,780 | 0,925 | 0,7 % |
| A (standard) | 0,798 | 0,942 | 1,3 % |
| B (+ contours) | 0,801 | 0,939 | 1,3 % |
| C (+ couleur) | 0,799 | 0,943 | 0,7 % |

Seuil de quasi-doublon : 99e centile des similarités validation → train_B (0,898).
