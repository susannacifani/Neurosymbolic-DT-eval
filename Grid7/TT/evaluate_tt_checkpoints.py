"""Valutazione dei modelli intermedi del Trajectory Transformer (salvati da experiments_tt.py alle epoch
SAVE_EPOCHS in <run>/epoch<E>/tt_model/), con lo stesso protocollo del modello finale: 500 episodi di test.
Risultati in <run>/epoch<E>/eval/ (come per il DT). Un caso gia' valutato si salta; un checkpoint mancante si
segnala e si salta.
Uso: python3 TT/evaluate_tt_checkpoints.py [none|true|grounder,...] [reward1,...] [task1,...] [dataset1,...]
         [state1,...] [seed1,...] [epoch1,...]
(gli argomenti mancanti prendono i valori qui sotto)
"""
import gc
import sys
import traceback

import torch

import trajectory_transformer as T

AUTOMATA = ["none", "grounder", "true"]
REWARD_TYPES = ["three_value", "distance"]
TASKS = list(range(1, 11))
DATASETS = ["medium_expert", "medium", "medium_replay"]
STATE_TYPES = ["symbolic"]
SEEDS = [0]
EPOCHS = list(T.SAVE_EPOCHS)


def arg(i, default):
    return sys.argv[i].split(",") if len(sys.argv) > i else default


def main():
    automata = arg(1, AUTOMATA)
    reward_types = arg(2, REWARD_TYPES)
    tasks = [int(t) for t in arg(3, TASKS)]
    datasets = arg(4, DATASETS)
    state_types = arg(5, STATE_TYPES)
    seeds = [int(s) for s in arg(6, SEEDS)]
    epochs = [int(e) for e in arg(7, EPOCHS)]
    summary = []
    for st in state_types:
        for rt in reward_types:
            for task in tasks:
                for ds in datasets:
                    for seed in seeds:
                        for a in automata:
                            aut = None if a == "none" else a
                            for e in epochs:
                                out_dir = T.run_dir(st, rt, task, seed, aut) / f"epoch{e:03d}"
                                paths = T.output_paths(st, rt, task, ds, seed, aut, out_dir)
                                name = f"TT automa {a} / {st} / {rt} / task{task} / {ds} / seed{seed} / epoch {e}"
                                if paths["summary"].exists():
                                    summary.append((name, "saltato (gia' presente)"))
                                    continue
                                if not paths["model"].exists():
                                    summary.append((name, "CHECKPOINT MANCANTE"))
                                    continue
                                print(f"\n{'=' * 70}\n {name}\n{'=' * 70}", flush=True)
                                try:
                                    df = T.evaluate(st, rt, task, ds, seed, aut, out_dir=out_dir)
                                    summary.append((name, f"{100.0 * df['success'].mean():.1f}%"))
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
