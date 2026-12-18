#!/usr/bin/env bash
# Avanzamento di una pipeline: run completati per fase e reward (su 10 task x 3 dataset x <numero di seed>),
# poi le ultime righe del log della pipeline, gli eventuali FAILED e lo stato delle GPU.
# Uso (dalla cartella NRM): docker/status.sh [symbolic|image] [numero di seed]   (default: image 3)
cd "$(dirname "${BASH_SOURCE[0]}")/.."
STATE="${1:-image}"
NSEEDS="${2:-3}"
S="${STATE^}"
G=Grid7
TOTAL=$((30 * NSEEDS))
# log con il nome dello stato; quelli della prima pipeline image si chiamavano pipeline.log e task<N>_*.log
PIPE=logs/${STATE}_pipeline.log
RUNLOGS="logs/${STATE}_task*.log"
if [ "$STATE" = image ] && [ ! -f "$PIPE" ]; then PIPE=logs/pipeline.log; RUNLOGS="logs/task*.log"; fi
echo "stato $STATE, $NSEEDS seed"
printf "%-12s %-12s %s\n" reward fase completati
for r in three_value distance; do
    n=$(grep -l "RECALL PER CLASSE SUL TEST SET" $G/Grounding/$S/$r/task*/seed*/log/log_*.txt 2>/dev/null | wc -l)
    printf "%-12s %-12s %s/%s\n" $r grounder "$n" $TOTAL
    for f in "dt:$G/DT/$S" "oracle:$G/DT/automaton_state/true/$S" "nrm:$G/DT/automaton_state/grounder/$S"; do
        n=$(ls ${f#*:}/$r/task*/seed*/epoch050/eval/eval_summary_*.txt 2>/dev/null | wc -l)
        m=$(ls ${f#*:}/$r/task*/seed*/eval/eval_summary_*.txt 2>/dev/null | wc -l)
        printf "%-12s %-12s %s/%s (valutati all'epoch 50: %s)\n" $r "${f%%:*}" "$m" $TOTAL "$n"
    done
done
echo; tail -n 6 "$PIPE" 2>/dev/null
echo; grep -H "FAILED" $RUNLOGS 2>/dev/null | sort -u | head -n 20
echo; nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total --format=csv
