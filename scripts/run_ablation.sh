#!/usr/bin/env bash
# Termine l'ablation (reprise sur checkpoint) puis l'évalue sur la validation uniquement.
set -u
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8
PY=./.venv/Scripts/python.exe
WAIT_FOR="${1:-}"
if [ -n "$WAIT_FOR" ]; then
  echo "[attente] fin de la file détection…"
  until grep -qE "TERMINE|ECHEC" "$WAIT_FOR" 2>/dev/null; do sleep 60; done
fi
for c in edge0.5 edge2 color0.1 color2; do
  if [ -f "outputs/abl_$c/final.pt" ]; then echo "[skip] $c"; continue; fi
  $PY -u scripts/train_cyclegan.py --config "configs/ablation/$c.yaml" --num-workers 2 \
    >> "outputs/train_abl_$c.log" 2>&1 || { echo "ECHEC $c"; exit 1; }
  echo "OK $c"
done
$PY scripts/evaluate_restoration.py --split data/splits/uieb_val.txt --out reports/ablation_val \
  --checkpoints outputs/B_edge/final.pt outputs/C_edge_color/final.pt outputs/abl_*/final.pt \
  > outputs/eval_ablation.log 2>&1 && echo "OK eval" || echo "ECHEC eval"
