"""Tabelle riassuntive come latex_dt_overview.py, nel formato con le righe vuote DT+NRM+LL e DT+Oracle+LL (da
riempire a mano con i risultati LL).

Per ogni tipo di stato due tabelle (orizzontali): task 1-6 con la media sui task 1-6, poi task 7-10 con la media sui
task 7-10; la caption e' nella prima tabella di ogni tipo di stato. Numeri ed evidenziazione (\\best, \\second tra
DT, DT+NRM e DT+Oracle) sono quelli di latex_dt_overview.py: quando si aggiungono le righe LL l'evidenziazione va
rifatta.
Output: DT/latex/overview_ll_epoch<E>.txt; servono \\usepackage{booktabs,multirow,adjustbox,rotating}.
Uso: python3 DT/latex_dt_overview_ll.py [epoch]
"""
from latex_dt_overview import (APPROACHES, DATASETS, DT_DIR, EPOCH, GROUPS, K, METRICS, REWARD_TYPES, SEEDS, cells,
                               seed_range, tasks_with_results)

EXTRA_ROWS = ["DT+NRM+LL", "DT+Oracle+LL"]   # righe lasciate vuote
LABEL = f"tab:overview_logic_epoch{EPOCH}"
N_DATA = len(DATASETS) * len(METRICS)
N_COLS = 2 + len(REWARD_TYPES) * N_DATA
N_ROWS = len(APPROACHES) + len(EXTRA_ROWS)


def caption(state_type):
    seeds = SEEDS[state_type]
    return (f"\\textbf{{DT vs.\\ DT+NRM vs.\\ DT+Oracle, {state_type.lower()} states ($K={K}$, epoch {EPOCH}, "
            f"500 test episodes, {len(seeds)} seeds).}} Test episodes start from fixed positions on the 50 training "
            f"layouts. \\emph{{DT+NRM}}: the DT also receives the automaton state predicted by the NRM grounder, "
            f"learned from rewards only (same task, dataset and seed); \\emph{{DT+Oracle}}: the DT receives the "
            f"ground-truth automaton state (upper bound for DT+NRM). Metrics: mean undiscounted return "
            f"(\\emph{{Reward}}), cumulative discounted reward ($\\gamma=0.99$, \\emph{{CDR}}) and success rate "
            f"(\\emph{{SR}}, \\%). Mean $\\pm$ std over seeds {seed_range(seeds)}; tasks 1--6 here, tasks 7--10 in "
            f"the next table; the mean rows average over the tasks of the table, with the std over seeds of the per-seed "
            f"average. Best of the three methods in bold, second underlined.")


def sub_table(state_type, tasks, group, cap=None, label=None):
    lines = [r"\begin{sidewaystable}", r"\centering"]
    if cap:
        lines += [f"\\caption{{{cap}}}", f"\\label{{{label}}}"]
    lines += [
        r"\begin{adjustbox}{width=\textwidth, max totalheight=0.62\paperwidth}",
        r"\begin{tabular}{ll " + " ".join("c" * N_DATA for _ in REWARD_TYPES) + "}",
        r"\toprule",
        "& & " + " & ".join(f"\\multicolumn{{{N_DATA}}}{{c}}{{\\textbf{{{name}}}}}" for _, name in REWARD_TYPES) + r" \\",
        "".join(f"\\cmidrule(lr){{{3 + i * N_DATA}-{2 + (i + 1) * N_DATA}}}" for i in range(len(REWARD_TYPES))),
        "& & " + " & ".join(f"\\multicolumn{{{len(METRICS)}}}{{c}}{{{name}}}"
                            for _ in REWARD_TYPES for _, name in DATASETS) + r" \\",
        "".join(f"\\cmidrule(lr){{{3 + i * len(METRICS)}-{2 + (i + 1) * len(METRICS)}}}"
                for i in range(len(REWARD_TYPES) * len(DATASETS))),
        r"\textbf{Task} & \textbf{Method} & "
        + " & ".join(m for _ in range(len(REWARD_TYPES) * len(DATASETS)) for m, _ in METRICS) + r" \\",
        r"\midrule",
        f"\\multicolumn{{{N_COLS}}}{{c}}{{\\textbf{{{state_type} States}}}} \\\\",
        r"\midrule",
    ]
    rows_spec = [(str(t), [t]) for t in tasks] + [group]
    empty = " & ".join([" "] * (N_COLS - 2))
    for i, (label_row, ts) in enumerate(rows_spec):
        if i:
            lines.append(r"\midrule" if i == len(tasks) else f"\\cmidrule(lr){{1-{N_COLS}}}")
        rows = cells(state_type, ts)
        for a, (name, _) in enumerate(APPROACHES):
            first = f"\\multirow{{{N_ROWS}}}{{*}}{{{label_row}}}" if a == 0 else ""
            lines.append(f"{first} & {name} & " + " & ".join(rows[name]) + r" \\")
        for name in EXTRA_ROWS:
            lines.append(f" & {name} & {empty} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}", r"\end{sidewaystable}"]
    return "\n".join(lines)


if __name__ == "__main__":
    preamble = ("% generato da DT/latex_dt_overview_ll.py; servono \\usepackage{booktabs,multirow,adjustbox,rotating}\n"
                "\\providecommand{\\best}[1]{\\textbf{#1}}\n\\providecommand{\\second}[1]{\\underline{#1}}\n")
    parts = []
    for state_type in ("Symbolic", "Image"):
        if tasks_with_results(state_type) != list(range(1, 11)):
            print(f"{state_type}: non ci sono tutti i task, saltato")
            continue
        p = state_type.lower()[0]   # etichetta ..._s / ..._i (sulla prima tabella, che ha la caption)
        (_, tasks_a), (_, tasks_b) = GROUPS
        parts.append(sub_table(state_type, list(tasks_a), GROUPS[0], caption(state_type), f"{LABEL}_{p}"))
        parts.append(sub_table(state_type, list(tasks_b), GROUPS[1]))
    out = DT_DIR / "latex" / f"overview_ll_epoch{EPOCH}.txt"
    out.write_text(preamble + "\n\n".join(parts) + "\n")
    print(f"epoch {EPOCH}: {len(parts)} tabelle scritte in {out}")
