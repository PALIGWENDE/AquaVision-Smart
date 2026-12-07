"""Génère reports/RESULTATS.md et reports/INTERVALLES.md à partir des fichiers de résultats.

Aucun calcul GPU : lit reports/restoration, reports/ablation_val, reports/detection,
reports/memorization et produit des tableaux Markdown.
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REP = ROOT / "reports"
NAMES = {
    "original": "Originales",
    "grayworld_clahe": "Gray world + CLAHE",
    "A_baseline": "A (standard)",
    "B_edge": "B (+ contours)",
    "C_edge_color": "C (+ couleur)",
    "abl_edge0.5": "λ_edge = 0,5",
    "abl_edge2": "λ_edge = 2",
    "abl_color0.1": "λ_color = 0,1",
    "abl_color2": "λ_color = 2",
    "A": "A",
    "B": "B",
    "C": "C",
    "test_reference (témoin)": "Références du test (témoin)",
}
METRICS = ["psnr", "ssim", "uiqm", "uciqe"]
REF = "B_edge"


def fr(x: float, nd: int) -> str:
    return f"{x:.{nd}f}".replace(".", ",")


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def mean_only(cell: str) -> str:
    return cell.split(" ")[0]


def restoration_table(rows: list[dict]) -> list[str]:
    out = ["| Méthode | PSNR ↑ | SSIM ↑ | UIQM ↑ | UCIQE ↑ |", "|---|---|---|---|---|"]
    best = {m: max(float(mean_only(r[m])) for r in rows) for m in METRICS}
    for r in rows:
        cells = []
        for m in METRICS:
            v = float(mean_only(r[m]))
            s = fr(v, 2 if m in ("psnr", "uciqe") else 3)
            cells.append(f"**{s}**" if v == best[m] else s)
        out.append(f"| {NAMES.get(r['method'], r['method'])} | " + " | ".join(cells) + " |")
    return out


def detection_tables(runs: list[dict]) -> list[str]:
    rows = read_csv(REP / "detection" / "summary.csv")
    out = [
        "| Protocole | Entraîné sur | Testé sur | mAP@50 | mAP@50-95 | Rappel | mAP@50 déchets |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        cells = [
            r[k].split(" [")[0].replace(".", ",")
            for k in ("all_mAP50", "all_mAP50_95", "all_recall", "trash_mAP50")
        ]
        out.append(
            f"| ({r['protocol']}) | {NAMES.get(r['train'], r['train'])} | "
            f"{NAMES.get(r['test'], r['test'])} | " + " | ".join(cells) + " |"
        )
    # AP par classe (moyenne des graines)
    per = defaultdict(lambda: defaultdict(list))
    for run in runs:
        key = f"({run['protocol']}) {NAMES.get(run['test'], run['test'])}"
        for c, ap in run["ap50_per_class"].items():
            per[key][c].append(ap)
    keys = list(per)
    # classes absentes du test : AP non défini (nan), on les retire
    classes = [c for c in per[keys[0]] if not np.isnan(np.mean(per[keys[0]][c]))]
    classes.sort(key=lambda c: -np.mean(per[keys[0]][c]))
    out += [
        "",
        "### AP@50 par classe (moyenne des 3 graines)",
        "",
        "| Classe | " + " | ".join(keys) + " |",
        "|---|" + "---|" * len(keys),
    ]
    absent = sorted(c for c in per[keys[0]] if c not in classes)
    for c in classes:
        vals = [fr(float(np.mean(per[k][c])), 3) if per[k].get(c) else "–" for k in keys]
        out.append(f"| {c} | " + " | ".join(vals) + " |")
    out += ["", f"Classes absentes du test (AP non défini) : {', '.join(absent)}."]
    return out


def paired_diff(a: np.ndarray, b: np.ndarray, n_boot: int = 2000, seed: int = 0):
    rng = np.random.default_rng(seed)
    d = a - b
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    boots = d[idx].mean(axis=1)
    return d.mean(), np.percentile(boots, 2.5), np.percentile(boots, 97.5)


def intervals() -> str:
    rows = read_csv(REP / "restoration" / "summary.csv")
    per = json.loads((REP / "restoration" / "per_image.json").read_text())
    nd = {"psnr": 2, "ssim": 3, "uiqm": 3, "uciqe": 2}
    lines = [
        "# Test UIEB : intervalles de confiance à 95 %"
        " (150 images, bootstrap par image, 2000 tirages)",
        "",
        "| Méthode | PSNR | SSIM | UIQM | UCIQE |",
        "|---|---|---|---|---|",
    ]
    for r in rows:
        cells = []
        for m in METRICS:
            mean, lo, hi = (float(x) for x in r[m].replace("[", "").replace("]", "")
                            .replace(",", "").split())
            cells.append(f"{fr(mean, nd[m])} [{fr(lo, nd[m])} ; {fr(hi, nd[m])}]")
        lines.append(f"| {NAMES[r['method']]} | " + " | ".join(cells) + " |")
    lines += [
        "",
        f"## Écart avec le modèle retenu, {NAMES[REF]} (* : significatif, 0 hors de l'intervalle)",
        "",
        "Bootstrap apparié : on rééchantillonne les mêmes images pour les deux méthodes.",
        "",
        f"| {NAMES[REF]} − méthode | PSNR | SSIM | UIQM | UCIQE |",
        "|---|---|---|---|---|",
    ]
    for name in per:
        if name == REF:
            continue
        cells = []
        for m in METRICS:
            d, lo, hi = paired_diff(np.array(per[REF][m]), np.array(per[name][m]))
            star = " *" if lo > 0 or hi < 0 else ""
            cells.append(f"{fr(d, nd[m])} [{fr(lo, nd[m])} ; {fr(hi, nd[m])}]{star}")
        lines.append(f"| {NAMES[name]} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "## Détection TrashCan : IC 95 % bootstrap par image (moyenne des 3 graines)",
        "",
        "| Protocole | Testé sur | mAP@50 | Rappel | mAP@50 déchets |",
        "|---|---|---|---|---|",
    ]
    for r in read_csv(REP / "detection" / "summary.csv"):
        cells = []
        for k in ("all_mAP50", "all_recall", "trash_mAP50"):
            mean = r[k].split(" ")[0]
            ci = r[k].split("[")[1].rstrip("]").replace(", ", " ; ")
            cells.append(f"{mean} [{ci}]".replace(".", ","))
        lines.append(f"| ({r['protocol']}) | {NAMES.get(r['test'], r['test'])} | "
                     + " | ".join(cells) + " |")
    lines += [
        "",
        "Lecture : deux méthodes ne sont déclarées différentes que si leurs intervalles"
        " sont disjoints.",
        "",
    ]
    return "\n".join(lines)


def results() -> str:
    runs = json.loads((REP / "detection" / "runs.json").read_text())
    memo = read_csv(REP / "memorization" / "summary.csv")
    lines = [
        "# Résultats AquaVision Smart",
        "",
        "## Qualité de restauration (UIEB, 150 images de test, 128 px)",
        "",
        *restoration_table(read_csv(REP / "restoration" / "summary.csv")),
        "",
        "PSNR et SSIM sont mesurés contre les références UIEB (meilleure amélioration choisie "
        "par des volontaires, pas une vérité physique). UIQM et UCIQE sont sans référence.",
        "",
        "## Ablation (validation UIEB, 90 images)",
        "",
        *restoration_table(read_csv(REP / "ablation_val" / "summary.csv")),
        "",
        "B = λ_edge 1 ; C = λ_edge 1 + λ_color 0,5. Le SSIM monte avec le poids des contours ; "
        "le poids couleur ne change rien de mesurable.",
        "",
        "## Utilité pour la détection (TrashCan, 1 135 images de test, YOLOv8n, 3 graines)",
        "",
        "Moyenne ± écart-type sur les graines. (i) : détecteur entraîné sur les originales "
        "puis gelé ; (ii) : détecteur réentraîné sur le même type d'image que le test.",
        "",
        *detection_tables(runs),
        "",
        "## Contrôle de mémorisation (plus proche voisin AlexNet, test → train_B)",
        "",
        "| Requête | Similarité moyenne | Similarité max. | Taux de quasi-doublons |",
        "|---|---|---|---|",
    ]
    for r in memo:
        lines.append(
            f"| {NAMES.get(r['requete'], r['requete'])} | {fr(float(r['sim_moy_trainB']), 3)} | "
            f"{fr(float(r['sim_max_trainB']), 3)} | "
            f"{fr(100 * float(r['taux_quasi_doublons_trainB']), 1)} % |"
        )
    lines += [
        "",
        "Seuil de quasi-doublon : 99e centile des similarités validation → train_B (0,898).",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    (REP / "RESULTATS.md").write_text(results(), encoding="utf-8")
    (REP / "INTERVALLES.md").write_text(intervals(), encoding="utf-8")
    print("écrit", REP / "RESULTATS.md", REP / "INTERVALLES.md")


if __name__ == "__main__":
    main()
