"""Tabelle LaTeX della convergenza per task: success rate di DT, DT+NRM e DT+Oracle alle epoch 50, 100, 150 e
200, una tabella per reward e tipo di stato.

Righe: i task con risultati, poi (se ci sono tutti) le medie sui task 1-6 e 7-10, per ogni riga i tre metodi; colonne: per ogni dataset le 4 epoch. In ogni cella media +- deviazione standard tra i
seed; nelle medie, tra i seed delle medie sui task del gruppo.
Output: DT/latex/convergence_per_task_<reward>_<symbolic|image>.txt; servono \\usepackage{booktabs,multirow,adjustbox,rotating}.
Uso: python3 DT/latex_dt_convergence.py
"""
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

# =====================================================================
# CONFIGURAZIONE
# =====================================================================
SEEDS = {"Symbolic": list(range(10)), "Image": list(range(10))}   # seed per tipo di stato
# =====================================================================

EPOCHS = [50, 100, 150, 200]
DT_DIR = Path(__file__).resolve().parent
APPROACHES = [("DT", DT_DIR), ("DT+NRM", DT_DIR / "automaton_state" / "grounder"),
              ("DT+Oracle", DT_DIR / "automaton_state" / "true")]
REWARD_TYPES = [("three_value", "Three-Value Reward"), ("distance", "Distance Reward")]
STATE_TYPES = [("Symbolic", "Symbolic States"), ("Image", "Image States")]
DATASETS = [("medium_expert", "medium-expert"), ("medium", "medium"), ("medium_replay", "medium-replay")]
# righe di media (solo se ci sono tutti i task)
GROUPS = [("\\shortstack[l]{Mean\\\\(tasks 1--6)}", [1, 2, 3, 4, 5, 6]),
          ("\\shortstack[l]{Mean\\\\(tasks 7--10)}", [7, 8, 9, 10])]


def seed_range(seeds):
    """0--9 per seed consecutivi, altrimenti la lista"""
    seeds = sorted(seeds)
    if len(seeds) > 2 and seeds == list(range(seeds[0], seeds[-1] + 1)):
        return f"{seeds[0]}--{seeds[-1]}"
    return ", ".join(map(str, seeds))


@lru_cache(maxsize=None)
def sr(root, state_type, reward_type, task, seed, dataset, epoch):
    sub = "eval" if epoch == 200 else f"epoch{epoch:03d}/eval"
    csv = root / state_type / reward_type / f"task{task}" / f"seed{seed}" / sub / f"eval_{dataset}.csv"
    return 100.0 * pd.read_csv(csv)["success"].mean() if csv.exists() else None


def per_seed(root, state_type, reward_type, tasks, dataset, epoch):
    """per ogni seed con tutti i task, la media sui task (con un task solo: il valore del seed)"""
    out = []
    for s in SEEDS[state_type]:
        values = [sr(root, state_type, reward_type, t, s, dataset, epoch) for t in tasks]
        if None not in values:
            out.append(float(np.mean(values)))
    return out


def row_cells(state_type, reward_type, tasks):
    rows = {name: [] for name, _ in APPROACHES}
    for ds, _ in DATASETS:
        for e in EPOCHS:
            for name, root in APPROACHES:
                v = per_seed(root, state_type, reward_type, tasks, ds, e)
                if not v:
                    rows[name].append("--")
                    continue
                text = f"${np.mean(v):.1f}$"
                if len(v) > 1:
                    text += f"{{\\scriptsize$\\pm {np.std(v, ddof=1):.1f}$}}"
                rows[name].append(text)
    return rows


def tasks_with_results(state_type, reward_type):
    return [t for t in range(1, 11) if any(sr(root, state_type, reward_type, t, s, ds, 200) is not None
                                           for _, root in APPROACHES for ds, _ in DATASETS for s in SEEDS[state_type])]


def table(state_type, reward_type, reward_title, tasks):
    n_cols = 2 + len(DATASETS) * len(EPOCHS)
    complete = tasks == list(range(1, 11))   # con tutti i task anche le righe di media
    caption = (f"\\textbf{{Convergence, {state_type.lower()} states, {reward_title} ($K=20$, 500 test episodes, "
               f"{len(SEEDS[state_type])} seeds).}} Success rate (\\%) of the models saved at epochs "
               f"{', '.join(map(str, EPOCHS))} of training. Mean $\\pm$ std over seeds {seed_range(SEEDS[state_type])}"
               + ("; the last rows average over tasks 1--6 and over tasks 7--10, with the std over seeds of the "
                  "per-seed average." if complete else f"; only tasks {', '.join(map(str, tasks))}."))
    lines = [
        r"\begin{sidewaystable}", r"\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{tab:convergence_{reward_type}_{state_type.lower()}}}",
        r"\begin{adjustbox}{max width=\textwidth, max totalheight=0.62\paperwidth}",
        r"\begin{tabular}{ll " + " ".join("c" * len(EPOCHS) for _ in DATASETS) + "}",
        r"\toprule",
        "& & " + " & ".join(f"\\multicolumn{{{len(EPOCHS)}}}{{c}}{{\\textbf{{{name}}}}}" for _, name in DATASETS) + r" \\",
        "".join(f"\\cmidrule(lr){{{3 + k * len(EPOCHS)}-{2 + (k + 1) * len(EPOCHS)}}}" for k in range(len(DATASETS))),
        r"\textbf{Task} & \textbf{Method} & " + " & ".join(f"ep.\\ {e}" for _ in DATASETS for e in EPOCHS) + r" \\",
        r"\midrule",
    ]
    rows_spec = [(str(t), [t]) for t in tasks] + (GROUPS if complete else [])
    for i, (label, group) in enumerate(rows_spec):
        if i:
            lines.append(r"\midrule" if i == len(tasks) else f"\\cmidrule(lr){{1-{n_cols}}}")
        rows = row_cells(state_type, reward_type, group)
        for a, (name, _) in enumerate(APPROACHES):
            first = f"\\multirow{{{len(APPROACHES)}}}{{*}}{{{label}}}" if a == 0 else ""
            lines.append(f"{first} & {name} & " + " & ".join(rows[name]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}", r"\end{sidewaystable}"]
    return "\n".join(lines)


if __name__ == "__main__":
    (DT_DIR / "latex").mkdir(exist_ok=True)
    preamble = "% generato da DT/latex_dt_convergence.py; servono \\usepackage{booktabs,multirow,adjustbox,rotating}\n"
    for st, _ in STATE_TYPES:
        for rt, title in REWARD_TYPES:
            tasks = tasks_with_results(st, rt)
            if not tasks:
                continue
            out = DT_DIR / "latex" / f"convergence_per_task_{rt}_{st.lower()}.txt"
            out.write_text(preamble + table(st, rt, title, tasks) + "\n")
            print(f"{st}, {rt}: tabella scritta in {out}")
