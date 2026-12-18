"""Tabelle LaTeX riassuntive: DT, DT+NRM e DT+Oracle su tutti i task, una tabella (orizzontale) per tipo di stato.

Colonne: three_value e distance, per ognuno i 3 dataset, per ognuno Reward, CDR e SR. Righe: i task con
risultati, poi (se ci sono tutti) le medie sui task 1-6 e 7-10. In ogni cella media +- deviazione standard tra i seed; nelle medie, tra i seed delle medie sui
task del gruppo. Il migliore dei tre metodi e' in \\best, il secondo in \\second (a parita' al primo posto
nessun secondo).
Le tabelle vengono scritte in DT/latex/overview_epoch<E>_symbolic.txt e overview_epoch<E>_image.txt; servono
\\usepackage{booktabs,multirow,adjustbox,rotating}.
Uso: imposta la CONFIGURAZIONE e premi Run, oppure python3 DT/latex_dt_overview.py [epoch]
"""
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

# =====================================================================
# CONFIGURAZIONE
# =====================================================================
SEEDS = {"Symbolic": list(range(10)), "Image": list(range(10))}   # seed per tipo di stato
EPOCH = int(sys.argv[1]) if len(sys.argv) > 1 else 200   # 200 = modelli finali; 50, 100, 150 = intermedi
# =====================================================================

K = 20
DT_DIR = Path(__file__).resolve().parent
APPROACHES = [("DT", DT_DIR), ("DT+NRM", DT_DIR / "automaton_state" / "grounder"),
              ("DT+Oracle", DT_DIR / "automaton_state" / "true")]
REWARD_TYPES = [("three_value", "Three-Value Reward"), ("distance", "Distance Reward")]
DATASETS = [("medium_expert", "medium-expert"), ("medium", "medium"), ("medium_replay", "medium-replay")]
METRICS = [("Reward", lambda d: d["reward_puro"].mean()), ("CDR", lambda d: d["discounted_reward"].mean()),
           ("SR (\\%)", lambda d: 100.0 * d["success"].mean())]
EVAL_DIR = "eval" if EPOCH == 200 else f"epoch{EPOCH:03d}/eval"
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
def value(root, state_type, reward_type, task, seed, dataset, metric):
    csv = root / state_type / reward_type / f"task{task}" / f"seed{seed}" / EVAL_DIR / f"eval_{dataset}.csv"
    return dict(METRICS)[metric](pd.read_csv(csv)) if csv.exists() else None


def per_seed(root, state_type, reward_type, tasks, dataset, metric):
    """per ogni seed con tutti i task, la media sui task (con un task solo: il valore del seed)"""
    out = []
    for s in SEEDS[state_type]:
        values = [value(root, state_type, reward_type, t, s, dataset, metric) for t in tasks]
        if None not in values:
            out.append(float(np.mean(values)))
    return out


HIGHLIGHT = True   # False: niente \\best/\\second (lo usa TT/latex_tt_overview.py)


def cells(state_type, tasks):
    """per ogni metodo la lista delle celle LaTeX della riga, con l'evidenziazione"""
    rows = {name: [] for name, _ in APPROACHES}
    for rt, _ in REWARD_TYPES:
        for ds, _ in DATASETS:
            for metric, _ in METRICS:
                stats = {name: per_seed(root, state_type, rt, tasks, ds, metric) for name, root in APPROACHES}
                means = {n: round(float(np.mean(v)), 1) for n, v in stats.items() if v}
                best = max(means.values()) if means else None
                n_best = sum(m == best for m in means.values())
                rest = [m for m in means.values() if m != best]
                second = max(rest) if rest and n_best == 1 else None
                for name, v in stats.items():
                    if not v:
                        rows[name].append("--")
                        continue
                    text = f"${means[name]:.1f}$"
                    if len(v) > 1:
                        text += f"{{\\scriptsize$\\pm {np.std(v, ddof=1):.1f}$}}"
                    if not HIGHLIGHT:
                        pass
                    elif means[name] == best and len(means) > 1:
                        text = f"\\best{{{text}}}"
                    elif means[name] == second:
                        text = f"\\second{{{text}}}"
                    rows[name].append(text)
    return rows


def block(state_type, title, tasks, groups=()):
    n_cols = 2 + len(REWARD_TYPES) * len(DATASETS) * len(METRICS)
    lines = [f"\\multicolumn{{{n_cols}}}{{c}}{{\\textbf{{{title}}}}} \\\\", r"\midrule"]
    rows_spec = [(str(t), [t]) for t in tasks] + list(groups)
    for i, (label, group) in enumerate(rows_spec):
        if i:
            lines.append(r"\midrule" if i == len(tasks) else f"\\cmidrule(lr){{1-{n_cols}}}")
        rows = cells(state_type, group)
        for a, (name, _) in enumerate(APPROACHES):
            first = f"\\multirow{{{len(APPROACHES)}}}{{*}}{{{label}}}" if a == 0 else ""
            lines.append(f"{first} & {name} & " + " & ".join(rows[name]) + r" \\")
    return lines


def tasks_with_results(state_type):
    return [t for t in range(1, 11) if any(
        value(root, state_type, rt, t, s, ds, METRICS[-1][0]) is not None
        for _, root in APPROACHES for rt, _ in REWARD_TYPES for ds, _ in DATASETS for s in SEEDS[state_type])]


def table(state_type, tasks):
    n_data = len(DATASETS) * len(METRICS)
    complete = tasks == list(range(1, 11))   # con tutti i task anche le righe di media
    caption = (f"\\textbf{{DT vs.\\ DT+NRM vs.\\ DT+Oracle, {state_type.lower()} states ($K={K}$, epoch {EPOCH}, "
               f"500 test episodes, "
               f"{len(SEEDS[state_type])} seeds).}} Test episodes start from fixed positions on the 50 training layouts. "
               f"\\emph{{DT+NRM}}: the DT also receives the automaton state predicted by the NRM grounder, learned "
               f"from rewards only (same task, dataset and seed); \\emph{{DT+Oracle}}: the DT receives the "
               f"ground-truth automaton state (upper bound for DT+NRM). Metrics: mean undiscounted return "
               f"(\\emph{{Reward}}), cumulative discounted reward ($\\gamma=0.99$, \\emph{{CDR}}) and success rate "
               f"(\\emph{{SR}}, \\%). Mean $\\pm$ std over seeds {seed_range(SEEDS[state_type])}"
               + ("; the last rows average over tasks 1--6 and over tasks 7--10, with the std over seeds of the "
                  "per-seed average." if complete else f"; only tasks {', '.join(map(str, tasks))}.")
               + " Best of the three methods in bold, second underlined.")
    header = [
        r"\begin{sidewaystable}",
        r"\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{tab:overview_epoch{EPOCH}_{state_type.lower()}}}",
        r"\begin{adjustbox}{max width=\textwidth, max totalheight=0.62\paperwidth}",
        r"\begin{tabular}{ll " + " ".join("c" * n_data for _ in REWARD_TYPES) + "}",
        r"\toprule",
        "& & " + " & ".join(f"\\multicolumn{{{n_data}}}{{c}}{{\\textbf{{{name}}}}}" for _, name in REWARD_TYPES) + r" \\",
        "".join(f"\\cmidrule(lr){{{3 + i * n_data}-{2 + (i + 1) * n_data}}}" for i in range(len(REWARD_TYPES))),
        "& & " + " & ".join(f"\\multicolumn{{{len(METRICS)}}}{{c}}{{{name}}}" for _ in REWARD_TYPES for _, name in DATASETS) + r" \\",
        "".join(f"\\cmidrule(lr){{{3 + i * len(METRICS)}-{2 + (i + 1) * len(METRICS)}}}"
                for i in range(len(REWARD_TYPES) * len(DATASETS))),
        r"\textbf{Task} & \textbf{Method} & " + " & ".join(m for _ in range(len(REWARD_TYPES) * len(DATASETS)) for m, _ in METRICS) + r" \\",
        r"\midrule",
    ]
    # senza la riga col titolo del blocco: il tipo di stato e' gia' nella caption
    lines = header + block(state_type, "", tasks, GROUPS if complete else [])[2:]
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}", r"\end{sidewaystable}"]
    return "\n".join(lines)


if __name__ == "__main__":
    (DT_DIR / "latex").mkdir(parents=True, exist_ok=True)
    preamble = ("% generato da DT/latex_dt_overview.py; servono \\usepackage{booktabs,multirow,adjustbox,rotating}\n"
                "\\providecommand{\\best}[1]{\\textbf{#1}}\n\\providecommand{\\second}[1]{\\underline{#1}}\n")
    for state_type in ("Symbolic", "Image"):
        tasks = tasks_with_results(state_type)
        if not tasks:
            continue
        out = DT_DIR / "latex" / f"overview_epoch{EPOCH}_{state_type.lower()}.txt"
        out.write_text(preamble + table(state_type, tasks) + "\n")
        print(f"epoch {EPOCH}, {state_type}: tabella scritta in {out}")
