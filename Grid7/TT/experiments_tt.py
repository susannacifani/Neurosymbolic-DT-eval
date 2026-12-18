"""Batteria del Trajectory Transformer: TT, TT+Oracle (stato vero dell'automa) e TT+NRM (stato dell'automa
dal grounder, che va allenato prima con Grounding/experiments_grounding.py).

Per ogni caso: training (autoencoder delle osservazioni se manca, poi TT) e valutazione del modello finale. I
modelli alle epoch SAVE_EPOCHS si salvano (in epoch<E>/tt_model/) ma non si valutano: si possono valutare dopo con
T.evaluate(..., out_dir=<run>/epoch<E>) se servono analisi. Un caso gia' completo (riassunto della valutazione
finale presente) si salta, a meno che OVERWRITE = True.
Risultati in TT/<State>/<reward>/task<N>/seed<S>/ (TT) e TT/automaton_state/<true|grounder>/... come il DT.
Uso: imposta la CONFIGURAZIONE e premi Run, oppure
    python3 TT/experiments_tt.py [none|true|grounder,...] [reward1,...] [task1,...] [dataset1,...] [state1,...]
        [seed1,...]
(gli argomenti mancanti prendono i valori della configurazione)
"""
import gc
import os
import sys
import traceback

import torch

import trajectory_transformer as T

# =====================================================================
# CONFIGURAZIONE
# =====================================================================
AUTOMATA = ["none", "grounder", "true"]
STATE_TYPES = ["symbolic"]
REWARD_TYPES = ["three_value", "distance"]
TASKS = range(1, 11)
DATASETS = ["medium_expert", "medium", "medium_replay"]
SEEDS = [0]
MAX_EPOCHS = int(os.environ.get("TT_EPOCHS", 50))   # con piu' epoch usa anche TT_RESULTS_DIR (altra cartella)
SAVE_EPOCHS = tuple(range(20, MAX_EPOCHS, 10))
OVERWRITE = False
# =====================================================================


def run_case(state_type, reward_type, task, dataset, seed, automaton):
    paths = T.output_paths(state_type, reward_type, task, dataset, seed, automaton)
    if not OVERWRITE and paths["summary"].exists():
        return None
    T.train(state_type, reward_type, task, dataset, seed, automaton, max_epochs=MAX_EPOCHS, save_epochs=SAVE_EPOCHS)
    gc.collect()                 # la memoria del training non resta occupata durante la pianificazione
    torch.cuda.empty_cache()
    df = T.evaluate(state_type, reward_type, task, dataset, seed, automaton)
    return 100.0 * df["success"].mean()


def main():
    automata = sys.argv[1].split(",") if len(sys.argv) > 1 else AUTOMATA
    reward_types = sys.argv[2].split(",") if len(sys.argv) > 2 else REWARD_TYPES
    tasks = [int(t) for t in sys.argv[3].split(",")] if len(sys.argv) > 3 else TASKS
    datasets = sys.argv[4].split(",") if len(sys.argv) > 4 else DATASETS
    state_types = sys.argv[5].split(",") if len(sys.argv) > 5 else STATE_TYPES
    seeds = [int(s) for s in sys.argv[6].split(",")] if len(sys.argv) > 6 else SEEDS
    for a in automata:
        if a not in ("none", "true", "grounder"):
            sys.exit(f"automa sconosciuto: {a} (none, true o grounder)")
    summary = []
    for state_type in state_types:
        for reward_type in reward_types:
            for task in tasks:
                for dataset in datasets:
                    for seed in seeds:
                        for a in automata:
                            aut = None if a == "none" else a
                            name = f"TT automa {a} / {state_type} / {reward_type} / task{task} / {dataset} / seed{seed}"
                            print(f"\n{'=' * 70}\n {name}\n{'=' * 70}", flush=True)
                            try:
                                sr = run_case(state_type, reward_type, task, dataset, seed, aut)
                                summary.append((name, "saltato (gia' presente)" if sr is None else f"{sr:.1f}%"))
                            except Exception:
                                traceback.print_exc()
                                summary.append((name, "ERRORE"))
                            gc.collect()
                            torch.cuda.empty_cache()
    print("\nRIEPILOGO")
    for name, res in summary:
        print(f"  {name}: {res}")


if __name__ == "__main__":
    main()
