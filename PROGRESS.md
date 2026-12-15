# PGMPO reproduction: progress log

Status on 15 December 2026, 20:30. Authors: Sufian Kamal, Abdallah Mansour.

We are reproducing "Preference-Guided Multi-Policy Optimization for Flexible Job Shop Scheduling"
(PGMPO, Choi et al., IJCAI-26). Setup steps and commands are in [README.md](README.md), full result tables in
[tables.md](tables.md), and the write-up in the Word report (not in the repository yet).

## Where we are

| Part | Status |
|---|---|
| PGMPO training (C = 128, 4000 steps) and evaluation | Done |
| CP Optimizer reference solutions, all six sizes | Done |
| Baselines: FIFO, MOR, SPT, MWKR, DAN, HGNN | Done |
| Baselines: MCGA, ME-GNN, RS | Copied from the paper (no public code found) |
| Table 2 (SD1), Table 3 (benchmarks), Table 4 (effect of C) | Done |
| Figure 4a, improvement over DAN | Done for makespan; the paper uses total tardiness |
| Figure 4b, entropy and unique solutions | PGMPO done; DAN still to run |
| Figure 4c, BT vs Exp loss | Done, with the Exp run cut at step 2000 of 4000 for lack of time |
| Word report | Written; Figure 2 needs an update after 4b |
| GitHub | Code, data and results pushed; the Word report is not in the repository yet |

## What we did

### 1. Professor's notes

| Note | What we did |
|---|---|
| Table shows n/a for 30x10 and 40x10 | Solved both sizes with CP Optimizer at 1800 s per instance |
| State the actual solver and time limits | Stated in the report; limits are saved in `solver_info.csv` next to the solutions |
| Explain that negative gaps are not comparable | Explained in section 3 of the report |
| Default solution paths should match the folders | Default is now `cplex_sol/SD1` in `cplex_solve.py` and `evaluate.py` |
| Duplicated log rows after resuming | `train.py` now drops rows that will be run again; the old log was cleaned |
| Unused arguments | Removed from `train.py`, `model.py` and `fjsp_env.py` |
| Recreate the paper's tables with our results | `make_tables.py` builds Tables 2 to 4 |

### 2. Reference solver
- Time limits: 60 s (10x5, 20x5, 15x10), 300 s (20x10), 1800 s (30x10, 40x10).
- The 40x10 run crashed after 67 instances, probably from lack of memory with 6 solvers in parallel. We made
  `cplex_solve.py` survive a solver crash and finished the run with `--procs 3`.

### 3. Baselines
- **Dispatching rules and DAN:** the DAN authors' code in `baselines/dan_run`, with their pretrained models.
- **HGNN:** the HGNN authors' code in `baselines/hgnn_run`, with their pretrained models and our driver `run_hgnn.py`.
- Every learned method uses 100 sampled solutions per instance. We only made small compatibility fixes to the authors' code.
- The dispatching-rule results on SD1 match the published makespans exactly, so the test instances are the same.

### 4. Effect of C
Trained three more models with C = 16, 32 and 64, and evaluated them on the four benchmark sets.

### 5. Figure 4
- `diversity.py` measures PGMPO's entropy and unique solutions; `baselines/dan_run/diversity_dan.py` does the same for DAN.
- `train.py` has a `--loss` option: `bt` (the paper's loss) or `exp` (the paper's comparison, loss -u).
- **Correction:** the first Exp run used exp(-u) by mistake and was deleted. The correct run is `runs/pgmpo_exp_paper`, used up to `model_2000.pt`.
- `make_figures.py` writes the three panels to `figures/`.

### 6. Clean-up
Removed files and code that no result uses: the untouched baseline downloads, unused baseline data, models and training
scripts, intermediate training checkpoints, and the mistaken Exp run. `last.pt` in each run folder is the trained model.

## Main results

**SD1, average makespan (lower is better)**

| Size | DAN | PGMPO (ours) | PGMPO (paper) | CP Optimizer | Our gap to CP Optimizer |
|---|---|---|---|---|---|
| 10x5 | 101.64 | 99.22 | 99.03 | 96.78 | +2.54% |
| 20x5 | 192.76 | 190.15 | 189.46 | 189.32 | +0.44% |
| 15x10 | 153.64 | 149.78 | 150.12 | 144.95 | +3.33% |
| 20x10 | 193.90 | 190.91 | 189.72 | 190.90 | +0.01% |
| 30x10 | 286.83 | 276.30 | 274.02 | 276.73 | -0.15% |
| 40x10 | 379.56 | 367.27 | 363.91 | 371.10 | -1.03% |

**Benchmarks, gap to the best-known solutions**

| Data | DAN | PGMPO (ours) | PGMPO (paper) |
|---|---|---|---|
| MK | 9.45% | 6.71% | 6.40% |
| rdata | 5.27% | 4.77% | 4.36% |
| edata | 8.73% | 7.53% | 6.85% |
| vdata | 0.70% | 0.53% | 0.42% |

**Effect of C, gap to the best-known solutions**

| Data | C = 16 | C = 32 | C = 64 | C = 128 |
|---|---|---|---|---|
| MK | 6.74% | 6.64% | 7.15% | 6.71% |
| rdata | 4.87% | 4.70% | 4.77% | 4.77% |
| edata | 8.83% | 8.56% | 7.95% | 7.53% |
| vdata | 0.71% | 0.63% | 0.59% | 0.53% |

What they show:
- Our PGMPO is within 1% of the paper's makespan on every SD1 size, and its average makespan is lower than that of every baseline we ran.
- The negative gaps on 30x10 and 40x10 are partly due to our reference, which is weaker than the paper's OR-Tools there.
  Our averages do not beat the paper's OR-Tools averages (274.67 and 365.96).
- A larger C clearly helps on edata and vdata, but not on MK or rdata. The paper reports an improvement on all four.
- All 100 sampled PGMPO solutions are different on every 10x5 instance, as in the paper. Entropy is 18.3 (paper: 16.6).
- Over the first 2000 steps, the paper's Exp loss gives almost the same training curve as BT. With the models saved at
  step 2000, BT is slightly better on the test sets: 99.39 against 99.67 on 10x5, and 189.75 against 189.98 on 20x5.
  We did not see the paper's result that BT needs about 2.5 times fewer epochs, but half a run cannot rule it out.

## What is left
1. **Measure DAN's entropy and unique solutions** (a few minutes), from `baselines\dan_run`:
   ```
   ..\..\.venv\Scripts\python.exe diversity_dan.py --device cuda --data_source SD1 --test_data 10x5 --model_source SD1 --test_model 10x5
   ```
2. **Rebuild the figures** (`.venv\Scripts\python.exe make_figures.py`) and update Figure 2 and its text in the report.
3. **Finish the Word report**, then add it to the repository. Keep the repository private, because the DAN code has no license.

Optional, if there is time later:
- The second half of the Exp training: `.venv\Scripts\python.exe train.py --loss exp --out runs/pgmpo_exp_paper --resume`
- The tardiness version of Figure 4a. It needs code for the new objective and new training of both PGMPO and DAN.
