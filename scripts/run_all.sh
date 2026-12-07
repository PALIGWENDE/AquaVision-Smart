#!/usr/bin/env bash
# Enchaîne ablation puis détection, une tâche lourde à la fois, avec relance automatique.
# Chaque étape reprend à son dernier checkpoint : une relance après un plantage GPU
# (veille, erreur cuDNN) ne refait pas le travail déjà fait.
#   bash scripts/run_all.sh [fichier_a_attendre]
set -u
cd "$(dirname "$0")/.."
WAIT_FOR="${1:-}"
if [ -n "$WAIT_FOR" ]; then
  echo "[attente] fin de la tâche en cours…"
  until grep -qE "OK eval|ECHEC" "$WAIT_FOR" 2>/dev/null; do sleep 60; done
fi
for attempt in 1 2 3 4; do
  echo "=== tentative $attempt ==="
  abl=$(bash scripts/run_ablation.sh | tee /dev/stderr | tail -1)
  det=$(bash scripts/run_pipeline.sh | tee /dev/stderr | tail -1)
  if [ "$abl" = "OK eval" ] && [ "$det" = "TERMINE" ]; then
    echo "TOUT TERMINE"
    exit 0
  fi
  sleep 60  # laisse le pilote GPU libérer la mémoire avant de relancer
done
echo "ECHEC après 4 tentatives"
exit 1
