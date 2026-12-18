"""Tabelle LaTeX riassuntive del Trajectory Transformer: TT, TT+NRM e TT+Oracle su tutti i task, nello stesso
formato di DT/latex_dt_overview.py (stesse colonne, righe, medie ed evidenziazione; i numeri si calcolano con le
sue funzioni, cambiano solo i metodi, i seed e la caption).

Colonne: three_value e distance, per ognuno i 3 dataset, per ognuno Reward, CDR e SR. Righe: i task con
risultati, poi (se ci sono tutti) le medie sui task 1-6 e 7-10. Con piu' seed media +- deviazione standard tra
i seed; con un seed solo il valore del seed. Nessuna evidenziazione.
Output: TT/latex/overview_tt_<state>.txt; servono \\usepackage{booktabs,multirow,adjustbox,rotating}.
Uso: python3 TT/latex_tt_overview.py
"""
import sys
from pathlib import Path

TT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TT_DIR.parent / "DT"))
import latex_dt_overview as ov  # noqa: E402

# =====================================================================
# CONFIGURAZIONE
# =====================================================================
SEEDS = None             # es. [0, 1, 2]; None = i seed con risultati per tutti e tre i metodi
STATE_TYPES = ["Symbolic", "Image"]
# =====================================================================

APPROACHES = [("TT", TT_DIR), ("TT+NRM", TT_DIR / "automaton_state" / "grounder"),
              ("TT+Oracle", TT_DIR / "automaton_state" / "true")]
CONTEXT, HORIZON, BEAM, EPOCHS = 20, 5, 32, 50   # come in trajectory_transformer.py / experiments_tt.py
LATENT = {"Symbolic": 12, "Image": 32}            # come in observation_ae.py


def find_seeds(state_type):
    """seed con almeno un risultato per ognuno dei tre metodi"""
    per_approach = []
    for _, root in APPROACHES:
        found = {int(p.name[4:]) for p in (root / state_type).glob("*/task*/seed*") if (p / "eval").is_dir()}
        per_approach.append(found)
    return sorted(set.intersection(*per_approach))


def caption(state_type, tasks, seeds):
    complete = tasks == list(range(1, 11))
    seed_text = (f"Mean $\\pm$ std over seeds {ov.seed_range(seeds)}" if len(seeds) > 1
                 else f"Single seed ({seeds[0]})")
    return (f"\\textbf{{TT vs.\\ TT+NRM vs.\\ TT+Oracle, {state_type.lower()} states (context {CONTEXT}, "
            f"{EPOCHS} epochs, 500 test episodes, {len(seeds)} seed{'s' if len(seeds) > 1 else ''}).}} "
            f"Trajectory Transformer (Janner et al., 2021): the observation is encoded by a frozen autoencoder "
            f"trained offline on the training observations only (latent dimension {LATENT[state_type]}, "
            f"100 bins per dimension); actions are chosen by beam search (width {BEAM}, horizon {HORIZON}) on "
            f"the predicted rewards and values, replanning at every step. Same datasets, test episodes and "
            f"grounders as the DT. \\emph{{TT+NRM}}: the TT also receives the automaton state obtained from the "
            f"NRM grounder, learned from rewards only (same task, dataset and seed), on real and imagined "
            f"observations; \\emph{{TT+Oracle}}: the TT receives the ground-truth automaton state (upper bound "
            f"for TT+NRM). Metrics: mean undiscounted return (\\emph{{Reward}}), cumulative discounted reward "
            f"($\\gamma=0.99$, \\emph{{CDR}}) and success rate (\\emph{{SR}}, \\%). {seed_text}"
            + ("; the last rows average over tasks 1--6 and over tasks 7--10." if complete
               else f"; only tasks {', '.join(map(str, tasks))}."))


def table(state_type, tasks, seeds):
    n_data = len(ov.DATASETS) * len(ov.METRICS)
    complete = tasks == list(range(1, 11))
    header = [
        r"\begin{sidewaystable}",
        r"\centering",
        f"\\caption{{{caption(state_type, tasks, seeds)}}}",
        f"\\label{{tab:overview_tt_{state_type.lower()}}}",
        r"\begin{adjustbox}{max width=\textwidth, max totalheight=0.62\paperwidth}",
        r"\begin{tabular}{ll " + " ".join("c" * n_data for _ in ov.REWARD_TYPES) + "}",
        r"\toprule",
        "& & " + " & ".join(f"\\multicolumn{{{n_data}}}{{c}}{{\\textbf{{{name}}}}}"
                            for _, name in ov.REWARD_TYPES) + r" \\",
        "".join(f"\\cmidrule(lr){{{3 + i * n_data}-{2 + (i + 1) * n_data}}}" for i in range(len(ov.REWARD_TYPES))),
        "& & " + " & ".join(f"\\multicolumn{{{len(ov.METRICS)}}}{{c}}{{{name}}}"
                            for _ in ov.REWARD_TYPES for _, name in ov.DATASETS) + r" \\",
        "".join(f"\\cmidrule(lr){{{3 + i * len(ov.METRICS)}-{2 + (i + 1) * len(ov.METRICS)}}}"
                for i in range(len(ov.REWARD_TYPES) * len(ov.DATASETS))),
        r"\textbf{Task} & \textbf{Method} & "
        + " & ".join(m for _ in range(len(ov.REWARD_TYPES) * len(ov.DATASETS)) for m, _ in ov.METRICS) + r" \\",
        r"\midrule",
    ]
    lines = header + ov.block(state_type, "", tasks, ov.GROUPS if complete else [])[2:]
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}", r"\end{sidewaystable}"]
    return "\n".join(lines)


if __name__ == "__main__":
    # le funzioni di latex_dt_overview leggono questi nomi dal loro modulo: li si punta sul TT
    ov.APPROACHES = APPROACHES
    ov.EVAL_DIR = "eval"
    ov.HIGHLIGHT = False
    out_dir = TT_DIR / "latex"
    out_dir.mkdir(parents=True, exist_ok=True)
    preamble = "% generato da TT/latex_tt_overview.py; servono \\usepackage{booktabs,multirow,adjustbox,rotating}\n"
    for state_type in STATE_TYPES:
        seeds = SEEDS if SEEDS is not None else find_seeds(state_type)
        if not seeds:
            continue
        ov.SEEDS = {state_type: seeds}
        tasks = ov.tasks_with_results(state_type)
        out = out_dir / f"overview_tt_{state_type.lower()}.txt"
        out.write_text(preamble + table(state_type, tasks, seeds) + "\n")
        print(f"{state_type}, seed {seeds}, task {tasks}: tabella scritta in {out}")
