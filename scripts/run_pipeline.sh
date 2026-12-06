#!/usr/bin/env bash
# File d'attente séquentielle (16 Go de RAM : une seule tâche lourde à la fois).
# Chaque étape est reprise là où elle s'est arrêtée si on relance le script.
set -u
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8
PY=./.venv/Scripts/python.exe
ABL_DONE_FLAG="${1:-}"
if [ -n "$ABL_DONE_FLAG" ]; then
  echo "[attente] fin de l'ablation…"
  until grep -qE "OK eval|ECHEC" "$ABL_DONE_FLAG" 2>/dev/null; do sleep 30; done
fi
echo "[1/3] préparation TrashCan restauré (A, B, C)"
$PY scripts/prepare_trashcan.py --methods A B C > outputs/prepare_trashcan_ABC.log 2>&1 || { echo "ECHEC préparation"; exit 1; }
echo "[2/3] entraînement des détecteurs YOLO"
$PY scripts/detection_protocols.py --stage train --workers 2 > outputs/yolo_train.log 2>&1 || { echo "ECHEC yolo"; exit 1; }
echo "[3/3] évaluation des protocoles (i) et (ii)"
$PY scripts/detection_protocols.py --stage evaluate > outputs/yolo_eval.log 2>&1 || { echo "ECHEC évaluation"; exit 1; }
echo "TERMINE"
