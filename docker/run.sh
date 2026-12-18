#!/usr/bin/env bash
# Esegue un comando nel container nrm-dt, con la cartella NRM montata in /workspace.
# I file creati appartengono all'utente che lancia (non a root).
# Uso (dalla cartella NRM):
#   docker/run.sh python3 Grid7/DT/experiments_dt.py           tutte le GPU
#   GPU=1 docker/run.sh python3 Grid7/DT/experiments_dt.py     solo la GPU 1 (GPU=0,1: le GPU 0 e 1)
#   docker/run.sh                                              shell nel container
# Con nohup o in background (senza terminale) il container parte senza -it.
# I container hanno l'etichetta nrm.cifani: per fermare solo i nostri (non quelli degli altri utenti)
#   docker ps --filter label=nrm.cifani        docker stop $(docker ps -q --filter label=nrm.cifani)
set -euo pipefail

NRM_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [ -n "${GPU:-}" ]; then GPUS="\"device=$GPU\""; else GPUS=all; fi
TTY=()
if [ -t 0 ] && [ -t 1 ]; then TTY=(-it); fi

exec docker run --rm "${TTY[@]}" \
    --gpus "$GPUS" \
    --ipc=host \
    --label nrm.cifani=1 \
    -u "$(id -u):$(id -g)" \
    -v "$NRM_DIR:/workspace" \
    -w /workspace \
    nrm-dt "${@:-bash}"
