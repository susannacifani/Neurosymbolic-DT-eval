"""Curve di apprendimento di TT, TT+NRM e TT+Oracle: metriche dei modelli alle epoch 20, 30, 40 e 50, nello stesso
formato di DT/plot_dt_convergence.py.

I modelli intermedi si valutano con TT/evaluate_tt_checkpoints.py (risultati in <run>/epoch<E>/eval/); il modello
finale (epoch 50) e' in <run>/eval/.
Figure: per ogni gruppo di task (1-6, 7-10) e per ogni metrica in PLOT_METRICS una figura con una riga per
reward e una colonna per dataset; in ogni pannello i tre metodi (media tra i seed delle medie sui task del gruppo,
banda = +- deviazione standard tra i seed, solo con piu' di un seed). Con PER_TASK = True anche le stesse figure
per ogni singolo task, in TT/latex/convergence_tt_per_task<_image>/ (per l'analisi).
Tabella LaTeX: success rate, stessi numeri delle figure, per i due gruppi. Per le figure dei gruppi anche il codice
LaTeX con la caption.
Output in TT/latex/: convergence_tt[_image]_<gruppo>_<metrica>.png, convergence_tt_figures[_image].txt (serve
graphicx), convergence_tt_table[_image].txt (servono booktabs, multirow, graphicx).
Uso: python3 TT/plot_tt_convergence.py
"""
import os
from functools import lru_cache
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

# =====================================================================
# CONFIGURAZIONE
# =====================================================================
SEEDS = None             # es. [0, 1, 2]; None = i seed con tutti i risultati, per ogni tipo di stato
STATE_TYPES = ["Symbolic", "Image"]
GROUPS = [("tasks1-6", "tasks 1--6", [1, 2, 3, 4, 5, 6]),
          ("tasks7-10", "tasks 7--10", [7, 8, 9, 10])]
PLOT_METRICS = ["sr"]          # tra "sr", "cdr", "reward"
PER_TASK = True
# =====================================================================

EPOCHS = [20, 30, 40, 50]
FINAL_EPOCH = 50
TT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = Path(os.environ.get("TT_RESULTS_DIR", TT_DIR))   # come in trajectory_transformer.py
# stessi colori, marker e linee del DT (DT/plot_dt_convergence.py)
APPROACHES = [("TT", RESULTS_DIR, "#2a78d6", "o", "-"),
              ("TT+NRM", RESULTS_DIR / "automaton_state" / "grounder", "#eb6834", "s", "--"),
              ("TT+Oracle", RESULTS_DIR / "automaton_state" / "true", "#1baf7a", "^", ":")]
REWARD_TYPES = [("three_value", "Three-value reward"), ("distance", "Distance reward")]
DATASETS = [("medium_expert", "medium-expert"), ("medium", "medium"), ("medium_replay", "medium-replay")]
# (nome nei file, etichetta dell'asse y, colonna del csv, scala)
METRICS = [("sr", "success rate (%)", "success", 100.0),
           ("cdr", "CDR ($\\gamma=0.99$)", "discounted_reward", 1.0),
           ("reward", "reward", "reward_puro", 1.0)]

STATE_TYPE = STATE_TYPES[0]   # tipo di stato corrente (lo imposta il ciclo in fondo)
SEEDS_NOW = []                # seed del tipo di stato corrente


def suffix(state_type):
    """parte del nome dei file: niente per Symbolic, "image" per Image"""
    return "" if state_type == "Symbolic" else state_type.lower()


def seed_range(seeds):
    """0--9 per seed consecutivi, altrimenti la lista"""
    seeds = sorted(seeds)
    if len(seeds) > 2 and seeds == list(range(seeds[0], seeds[-1] + 1)):
        return f"{seeds[0]}--{seeds[-1]}"
    return ", ".join(map(str, seeds))


def csv_path(state_type, root, reward_type, task, seed, dataset, epoch):
    sub = "eval" if epoch == FINAL_EPOCH else f"epoch{epoch:03d}/eval"
    return root / state_type / reward_type / f"task{task}" / f"seed{seed}" / sub / f"eval_{dataset}.csv"


def find_seeds(state_type):
    """seed con i risultati di tutti i metodi, reward, task, dataset ed epoch"""
    candidates = {int(p.name[4:]) for p in (RESULTS_DIR / state_type).glob("*/task*/seed*")}
    return sorted(s for s in candidates if all(
        csv_path(state_type, root, rt, t, s, ds, e).exists()
        for _, root, *_ in APPROACHES for rt, _ in REWARD_TYPES for t in range(1, 11)
        for ds, _ in DATASETS for e in EPOCHS))


@lru_cache(maxsize=None)
def _load(state_type, root, reward_type, task, seed, dataset, epoch):
    return pd.read_csv(csv_path(state_type, root, reward_type, task, seed, dataset, epoch))


def curve(root, reward_type, tasks, dataset, metric):
    """(media, std) tra i seed della media sui task, per ogni epoch; std = 0 con un seed solo"""
    _, _, column, scale = metric
    per_seed = np.array([[np.mean([scale * _load(STATE_TYPE, root, reward_type, t, s, dataset, e)[column].mean()
                                   for t in tasks]) for e in EPOCHS] for s in SEEDS_NOW])
    std = per_seed.std(axis=0, ddof=1) if len(SEEDS_NOW) > 1 else np.zeros(len(EPOCHS))
    return per_seed.mean(axis=0), std


def figure(path, tasks, metric):
    key, label, *_ = metric
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(len(REWARD_TYPES), len(DATASETS), figsize=(9, 5.2), sharex=True)
    for i, (rt, rt_title) in enumerate(REWARD_TYPES):
        for j, (ds, ds_title) in enumerate(DATASETS):
            ax = axes[i, j]
            curves = {name: curve(root, rt, tasks, ds, metric) for name, root, *_ in APPROACHES}
            for name, _, color, marker, style in APPROACHES:
                mean, std = curves[name]
                if len(SEEDS_NOW) > 1:
                    ax.fill_between(EPOCHS, mean - std, mean + std, color=color, alpha=0.15, linewidth=0)
                ax.plot(EPOCHS, mean, color=color, marker=marker, markersize=5, linestyle=style,
                        linewidth=2, label=name)
            if key == "sr":
                low = min((c[0] - c[1]).min() for c in curves.values())
                ax.set_ylim(max(0, np.floor(low / 5) * 5 - 2), 100.5)
            ax.set_xticks(EPOCHS)
            ax.grid(axis="y", color="#dddddd", linewidth=0.6)
            ax.tick_params(colors="#555555")
            if i == 0:
                ax.set_title(ds_title, fontsize=10)
            if j == 0:
                ax.set_ylabel(f"{rt_title}\n{label}")
            if i == len(REWARD_TYPES) - 1:
                ax.set_xlabel("training epoch")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(APPROACHES), frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(f"{path}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def seed_text():
    if len(SEEDS_NOW) == 1:
        return f"Single seed ({SEEDS_NOW[0]})"
    return f"Mean over seeds {seed_range(SEEDS_NOW)}"


def name_of(key, metric):
    return "_".join(x for x in ("convergence_tt", suffix(STATE_TYPE), key, metric[0]) if x)


def latex_figure(key, title, metric):
    name = {"sr": "Success rate", "cdr": "Cumulative discounted reward ($\\gamma=0.99$)", "reward": "Reward"}[metric[0]]
    band = "; the shaded band is $\\pm$ one standard deviation over seeds." if len(SEEDS_NOW) > 1 else "."
    caption = (f"\\textbf{{Learning curves of the Trajectory Transformer, {STATE_TYPE.lower()} states, {title}.}} "
               f"{name} of TT, TT+NRM and TT+Oracle for the models saved at epochs {', '.join(map(str, EPOCHS))} "
               f"of training (500 test episodes). Rows: three-value and distance reward; columns: medium-expert, "
               f"medium and medium-replay datasets. {seed_text()}, average over {title}{band}")
    return "\n".join([r"\begin{figure}[t]", r"\centering",
                      f"\\includegraphics[width=\\linewidth]{{{name_of(key, metric)}.png}}",
                      f"\\caption{{{caption}}}", f"\\label{{fig:{name_of(key, metric)}}}", r"\end{figure}"])


def fmt(mean, std):
    return f"${mean:.1f}${{\\scriptsize$\\pm {std:.1f}$}}" if len(SEEDS_NOW) > 1 else f"${mean:.1f}$"


def table():
    n = len(EPOCHS)
    std_text = " of the per-seed average" if len(SEEDS_NOW) > 1 else ""
    lines = [
        r"\begin{table}[t]", r"\centering", r"\small",
        f"\\caption{{\\textbf{{Convergence of the Trajectory Transformer ({STATE_TYPE.lower()} states).}} Success "
        f"rate (\\%) of the models saved at epochs {', '.join(map(str, EPOCHS))}, averaged over the tasks of each "
        f"group; {seed_text().lower() if len(SEEDS_NOW) == 1 else seed_text()[0].lower() + seed_text()[1:]}"
        f"{std_text}.}}",
        f"\\label{{tab:convergence_tt{'_' + suffix(STATE_TYPE) if suffix(STATE_TYPE) else ''}}}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lll " + " ".join("c" * n for _ in DATASETS) + "}",
        r"\toprule",
        "& & & " + " & ".join(f"\\multicolumn{{{n}}}{{c}}{{\\textbf{{{t}}}}}" for _, t in DATASETS) + r" \\",
        "".join(f"\\cmidrule(lr){{{4 + k * n}-{3 + (k + 1) * n}}}" for k in range(len(DATASETS))),
        r"\textbf{Tasks} & \textbf{Reward} & \textbf{Method} & "
        + " & ".join(str(e) for _ in DATASETS for e in EPOCHS) + r" \\",
        r"\midrule",
    ]
    for g, (_, title, tasks) in enumerate(GROUPS):
        if g:
            lines.append(r"\midrule")
        for r, (rt, rt_title) in enumerate(REWARD_TYPES):
            if r:
                lines.append(f"\\cmidrule(lr){{2-{3 + n * len(DATASETS)}}}")
            for a, (name, root, *_) in enumerate(APPROACHES):
                first = f"\\multirow{{{len(APPROACHES) * len(REWARD_TYPES)}}}{{*}}{{{title.capitalize()}}}" \
                    if r == 0 and a == 0 else ""
                second = f"\\multirow{{{len(APPROACHES)}}}{{*}}{{{rt_title.split()[0]}}}" if a == 0 else ""
                values = []
                for ds, _ in DATASETS:
                    mean, std = curve(root, rt, tasks, ds, METRICS[0])
                    values += [fmt(m, s) for m, s in zip(mean, std)]
                lines.append(f"{first} & {second} & {name} & " + " & ".join(values) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    return "\n".join(lines)


if __name__ == "__main__":
    out_dir = RESULTS_DIR / "latex"
    out_dir.mkdir(exist_ok=True)
    for STATE_TYPE in STATE_TYPES:
        SEEDS_NOW = SEEDS if SEEDS is not None else find_seeds(STATE_TYPE)
        if not SEEDS_NOW:
            print(f"{STATE_TYPE}: nessun seed con tutte le epoch {EPOCHS} valutate, saltato "
                  f"(i modelli intermedi si valutano con TT/evaluate_tt_checkpoints.py)")
            continue
        tag = f"_{suffix(STATE_TYPE)}" if suffix(STATE_TYPE) else ""
        figures = []
        for metric in [m for m in METRICS if m[0] in PLOT_METRICS]:
            for key, title, tasks in GROUPS:
                figure(out_dir / name_of(key, metric), tasks, metric)
                figures.append(latex_figure(key, title, metric))
            if PER_TASK:
                per_task = out_dir / f"convergence_tt_per_task{tag}"
                per_task.mkdir(exist_ok=True)
                for t in range(1, 11):
                    figure(per_task / f"tt{tag}_task{t}_{metric[0]}", [t], metric)
        (out_dir / f"convergence_tt_figures{tag}.txt").write_text(
            "% generato da TT/plot_tt_convergence.py; serve \\usepackage{graphicx}\n" + "\n\n".join(figures) + "\n")
        (out_dir / f"convergence_tt_table{tag}.txt").write_text(
            "% generato da TT/plot_tt_convergence.py; servono \\usepackage{booktabs,multirow,graphicx}\n"
            + table() + "\n")
        print(f"{STATE_TYPE}, seed {SEEDS_NOW}: figure e tabella in {out_dir}")
