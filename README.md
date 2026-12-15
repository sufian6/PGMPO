# PGMPO reproduction (Paper 3: Preference-Guided Multi-Policy Optimization for FJSSP)

Reimplementation of PGMPO (Choi et al., IJCAI-26) on the DAN backbone, with a CP Optimizer reference
and the paper's baselines (dispatching rules, DAN, HGNN).

## Contents
| Path | What |
|---|---|
| `fjsp_env.py`, `model.py`, `train.py`, `evaluate.py` | PGMPO: environment, bit-conditioned DAN policy, training (Alg. 1), evaluation |
| `cplex_solve.py` | Reference solutions with IBM CP Optimizer |
| `data/SD1`, `data/BenchData` | Test instances (SD1 sizes; Brandimarte and Hurink benchmarks with best-known solutions) |
| `runs/pgmpo/` | Trained model (C=128, 4000 steps), training log, evaluation results |
| `cplex_sol/SD1/` | CP Optimizer results: 60 s (10x5, 20x5, 15x10), 300 s (20x10); 100 s runs of 30x10/40x10 kept for reference |
| `cplex_sol_1800/SD1/` | CP Optimizer results with 1800 s for 30x10 and 40x10 |
| `baselines/dan_run/` | DAN authors' code (github.com/wrqccc/FJSP-DRL) with pretrained models; runs FIFO/MOR/SPT/MWKR and DAN. No license: keep this repository private |
| `baselines/hgnn_run/` | HGNN authors' code (github.com/songwenas12/fjsp-drl, Apache-2.0) with pretrained models; `run_hgnn.py` runs it |

Changes to the baseline code (needed for current Python/PyTorch, behaviour unchanged):
`dan_run/test_trained_model.py` (load models on any device; `--test_mode True` enables sampling),
`hgnn_run/env/load_data.py` (`is "\n"` -> `== "\n"`), `hgnn_run/env/fjsp_env.py` (`next_time`, indexing that
newer PyTorch rejects). `hgnn_run/run_hgnn.py` is new: their test procedure with command-line options and CSV output.
Both folders contain only what is needed for testing; training scripts and data are in the authors' repositories.

## Setup (Windows, PowerShell, from this folder)
1. Python environment ([uv](https://docs.astral.sh/uv/) installs Python 3.12 itself):
   ```
   uv venv --python 3.12 .venv
   uv pip install --python .venv\Scripts\python.exe numpy tqdm docplex matplotlib "gym==0.26.2"
   uv pip install --python .venv\Scripts\python.exe torch --index-url https://download.pytorch.org/whl/cu128
   ```
   (Use the plain `torch` package instead of the last line if there is no NVIDIA GPU.)
2. Only for `cplex_solve.py`: install IBM ILOG CPLEX Optimization Studio (free academic license), then in every new terminal:
   ```
   $env:Path += ";C:\Program Files\IBM\ILOG\CPLEX_Studio222\cpoptimizer\bin\x64_win64;C:\Program Files\IBM\ILOG\CPLEX_Studio222\cplex\bin\x64_win64"
   ```

## Commands
```
# PGMPO
.venv\Scripts\python.exe train.py                                   # C=128, output runs/pgmpo
.venv\Scripts\python.exe train.py --C 16 --out runs/pgmpo_C16       # sensitivity study (also 32, 64)
.venv\Scripts\python.exe evaluate.py --sizes 10x5,20x5,15x10,20x10
.venv\Scripts\python.exe evaluate.py --sizes 30x10,40x10 --or_dir cplex_sol_1800/SD1
.venv\Scripts\python.exe evaluate.py --bench

# Reference solver
.venv\Scripts\python.exe cplex_solve.py --sizes 10x5,20x5,15x10 --time 60
.venv\Scripts\python.exe cplex_solve.py --sizes 30x10,40x10 --time 1800 --procs 3 --out cplex_sol_1800/SD1

# Baselines (from baselines\dan_run): dispatching rules and DAN, 100 samples
..\..\.venv\Scripts\python.exe test_heuristic.py --device cuda --data_source SD1 --test_data 10x5 20x5 15x10 20x10 30x10 40x10
..\..\.venv\Scripts\python.exe test_trained_model.py --device cuda --data_source SD1 --model_source SD1 --test_mode True --sample_times 100 --test_data 10x5 30x10 40x10 --test_model 10x5

# Baselines (from baselines\hgnn_run): HGNN, 100 samples
..\..\.venv\Scripts\python.exe run_hgnn.py --data ..\..\data\SD1\10x5 --model results\save_10_5.pt --out out\SD1_10x5.csv

# Figure 4 inputs
.venv\Scripts\python.exe diversity.py                                    # (b) PGMPO
..\..\.venv\Scripts\python.exe diversity_dan.py --device cuda --data_source SD1 --test_data 10x5 --model_source SD1 --test_model 10x5   # (b) DAN, from baselines\dan_run
.venv\Scripts\python.exe train.py --loss exp --out runs/pgmpo_exp_paper  # (c) the paper's Exp, loss -u (we use steps 1-2000)

# Tables and figures
.venv\Scripts\python.exe make_tables.py      # tables.md
.venv\Scripts\python.exe make_figures.py     # figures/figure4a, 4b, 4c (.png and .pdf)
```
