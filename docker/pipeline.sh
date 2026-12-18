#!/usr/bin/env bash
# Pipeline con una coda di task: ogni worker prende un task intero, lo completa (per ogni reward:
# grounder -> DT -> DT+Oracle -> DT+NRM, su tutti i dataset e seed) e poi prende il primo task non ancora
# assegnato. Il grounder va prima perche' DT+NRM usa quello dello stesso task, dataset e seed.
# Uso (dalla cartella NRM), in background:
#   STATE=symbolic SEEDS=0,1,2,3,4,5,6,7,8,9 GPUS="0 0 1 1" nohup docker/pipeline.sh > /dev/null 2>&1 &
# Variabili: STATE (symbolic o image, obbligatoria), SEEDS (default 0,1,2), GPUS (un worker per voce,
#   default "0 1"; "0 0 1 1" = due worker per GPU), REWARDS (default "three_value distance").
# Argomenti opzionali: task e dataset, es. docker/pipeline.sh 4,9 medium,medium_replay
# Log: logs/<state>_pipeline.log (inizio/fine di ogni fase), logs/<state>_task<N>_<reward>_<fase>.log.
# Avanzamento: docker/status.sh <state> <numero di seed>. Dopo un'interruzione si rilancia con le stesse
# variabili e argomenti: i run completati vengono saltati, quelli interrotti ripartono da zero.
# Non lanciare due pipeline con lo stesso STATE in contemporanea (condividono la coda).
set -uo pipefail

NRM_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$NRM_DIR"
STATE="${STATE:?STATE=symbolic o STATE=image}"
case "$STATE" in symbolic|image) ;; *) echo "stato sconosciuto: $STATE"; exit 1 ;; esac
TASKS="${1:-1,2,3,4,5,6,7,8,9,10}"
DATASETS="${2:-medium_expert,medium,medium_replay}"
SEEDS="${SEEDS:-0,1,2}"
GPUS="${GPUS:-0 1}"
REWARDS="${REWARDS:-three_value distance}"
for r in $REWARDS; do
    case "$r" in three_value|distance) ;; *) echo "reward sconosciuto: $r"; exit 1 ;; esac
done
for ds in ${DATASETS//,/ }; do
    case "$ds" in medium_expert|medium|medium_replay) ;; *) echo "dataset sconosciuto: $ds"; exit 1 ;; esac
done
for t in ${TASKS//,/ }; do
    [[ "$t" =~ ^([1-9]|10)$ ]] || { echo "task sconosciuto: $t"; exit 1; }
done
[[ "$SEEDS" =~ ^[0-9]+(,[0-9]+)*$ ]] || { echo "seed non validi: $SEEDS (es. 0,1,2)"; exit 1; }

mkdir -p logs
QUEUE="logs/.queue_${STATE}"
tr ',' '\n' <<< "$TASKS" > "$QUEUE"
note() { echo "$(date '+%F %T') $*" >> "logs/${STATE}_pipeline.log"; }

next_task() {   # toglie il primo task dalla coda (con lock: i worker non prendono mai lo stesso task)
    (
        flock 9
        local t
        t=$(head -n 1 "$QUEUE")
        [ -n "$t" ] && sed -i '1d' "$QUEUE"
        echo "$t"
    ) 9> "$QUEUE.lock"
}

stage() {   # stage <gpu> <reward> <task> <fase> <comando...>
    local gpu=$1 reward=$2 task=$3 name=$4; shift 4
    note "GPU $gpu task $task $reward: inizio $name"
    GPU="$gpu" docker/run.sh "$@" >> "logs/${STATE}_task${task}_${reward}_${name}.log" 2>&1
    note "GPU $gpu task $task $reward: fine $name (exit $?)"
}

worker() {   # un worker su una GPU: prende task dalla coda finche' ce ne sono
    local gpu=$1 t r
    while t=$(next_task) && [ -n "$t" ]; do
        for r in $REWARDS; do
            stage "$gpu" "$r" "$t" grounder python3 Grid7/Grounding/experiments_grounding.py "$r" "$t" "$DATASETS" "$STATE" "$SEEDS"
            stage "$gpu" "$r" "$t" dt       python3 Grid7/DT/experiments_dt.py "$r" "$t" "$DATASETS" "$STATE" "$SEEDS"
            stage "$gpu" "$r" "$t" oracle   python3 Grid7/DT/experiments_dt_automaton.py true "$r" "$t" "$DATASETS" "$STATE" "$SEEDS"
            stage "$gpu" "$r" "$t" nrm      python3 Grid7/DT/experiments_dt_automaton.py grounder "$r" "$t" "$DATASETS" "$STATE" "$SEEDS"
        done
        note "=== GPU $gpu: TASK $t FINITO ==="
    done
    note "=== GPU $gpu: coda vuota, finito ==="
}

note "PIPELINE INIZIATA: stato $STATE, task $TASKS, dataset $DATASETS, seed $SEEDS, reward $REWARDS, GPU $GPUS"
for g in $GPUS; do worker "$g" & done
wait
note "PIPELINE FINITA"
