# Neurosymbolic Offline RL on LTL Tasks

Offline reinforcement learning on tasks specified in Linear Temporal Logic (LTL), extending [Neural Reward Machines](https://github.com/KRLGroup/NeuralRewardMachines) (NRM) to the Decision Transformer (DT). The grounder learns the LTL symbols from rewards only, and the automaton state it predicts is given to the DT as an extra input.

- `Grid7/`: 7x7 grid with a fixed set of 50 object layouts, shared by training and test (main setting).
- `Grid4/`: 4x4 grid with fixed objects (first version, see [`Grid4/README.md`](Grid4/README.md)).

## Setup

```bash
git clone https://github.com/susannacifani/Neurosymbolic-DT-eval.git
cd Neurosymbolic-DT-eval
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage (Grid7)

Setting: 50 object layouts (the same in training and test, only the start position changes), DT context K = 20, 200 training epochs without early stopping (models are also saved and evaluated at epochs 50, 100 and 150), 10 seeds (0-9). The experiment scripts run seeds 0, 1, 2 by default; other seeds are passed on the command line.

Every script has a configuration block at the top: set it and run the script. Completed runs are skipped, so an interrupted launch can be restarted.

| Step | Script |
|------|--------|
| Generate / check the datasets | `Dataset/dataset_generation.py`, `Dataset/check_datasets.py` |
| Train and evaluate the grounder | `Grounding/experiments_grounding.py` |
| Train and evaluate the DT | `DT/experiments_dt.py` |
| DT with the automaton state (from the grounder or the true one) | `DT/experiments_dt_automaton.py` |
| Trajectory Transformer baselines: TT, TT with the automaton state from the grounder or the true one | `TT/experiments_tt.py` |
| Result tables (terminal / LaTeX) and convergence plot | `print_*.py`, `latex_*.py` in `DT/`, `Grounding/` and `Dataset/`; `DT/plot_dt_convergence.py`, `DT/latex_dt_convergence.py` |
| Checks: DT correctness, automaton state recovered by the grounders | `DT/check_dt.py`, `DT/grounder_state_quality.py` |

The grounder must be trained before running the DT with the grounder's automaton state.

Datasets, trained models, logs and result tables are not on git and are written inside each folder.

## Acknowledgements

The environment, the LTL-to-automaton code and the grounder build on [KRLGroup/NeuralRewardMachines](https://github.com/KRLGroup/NeuralRewardMachines) (Umili, Argenziano and Capobianco, ECAI 2024).
