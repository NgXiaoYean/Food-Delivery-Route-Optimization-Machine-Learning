# Food Delivery Route Optimization using Reinforcement Learning

An end-to-end Reinforcement Learning system optimizing urban food delivery routes under dynamic traffic, weather, and congestion hotspots, grounded in **40,482 cleaned delivery orders** (from 45,584 raw records) from the [Kaggle Zomato Delivery Operations Analytics Dataset](https://www.kaggle.com/datasets/saurabhbadole/zomato-delivery-operations-analytics-dataset?select=Zomato+Dataset.csv).

The raw Kaggle CSV is used locally for data preparation and is not redistributed with this repository. Download it from the linked source as `data/zomato_dataset.csv` if you need to rerun cleaning. [Kaggle's dataset metadata](https://www.kaggle.com/api/v1/datasets/view/saurabhbadole/zomato-delivery-operations-analytics-dataset) currently labels its licence **“Other (specified in description)”**, but its description does not state clear redistribution terms. Do not fill a report's licence field with an assumed open licence; verify the source terms before sharing the raw or cleaned order data. The cleaned data and saved results remain in the repository so the dashboard can run.

---

## 🎬 Demo Video & How to Use

> **Walkthrough Video:** [▶ Watch Demo Video (`demo/demo.mp4`)](demo/demo.mp4)
> *(Replace `demo/demo.mp4` with your recorded MP4 file, or drag-and-drop your MP4 directly into GitHub's README editor so it embeds as an inline player.)*

### Quick Start (Run the Prototype Locally)

```bash
# 1. Install dependencies (Python 3.12 / 3.13)
python -m pip install -r requirements.txt

# 2. Launch the interactive 4-page Streamlit dashboard
streamlit run app.py
```

All trained model checkpoints (`.pt` / `.pkl`) and cleaned data (`data/dataset_clean.csv`) are already saved in the repository—**no retraining is required** to run the prototype.

### How to Use the 4-Page Dashboard

1. **🛵 Page 1 — One Delivery (`app.py`):** Follow the guided 4-step walkthrough:
   - **1 · Start Here:** Quick overview of the problem, traffic jams, and RL agents.
   - **2 · Try a Route:** Pick a preset (`Rush Hour Jam`, `Bad Weather`, `Normal Trip`), choose any held-out dataset order, or build a custom trip; watch the live animated route playback with **AI Brain policy arrows** and **4-direction Q-value bars**.
   - **3 · Compare AI:** View the controlled 5-model Part A comparison and Part B equal-tuning results (`Dueling DQN` vs. `D3QN`), and compare all five models on the same order.
   - **4 · Watch It Learn:** Drag the training-stage slider from **Before training (`0` trips)** to **Fully trained** or run a synchronized side-by-side race using saved training snapshots.
2. **📦 Page 2 — Several Deliveries (`pages/2_Multi_Order_D3QN.py`):** Test the **D3QN Voting Team** (5-model tuned D3QN ensemble) and Part A models on **1–3 customer trips** across *Normal*, *New order mid-trip*, and *Unfamiliar traffic map* scenarios, with animated multi-stop playback and an optional deterministic restaurant-pickup preview.
3. **🔬 Page 3 — Data & Experiments (`pages/3_Data_and_Experiments.py`):** Browse saved project evidence—8-step cleaning audit log, missing-data strategy study, EDA charts, 5-model Part A benchmarks, and Part B single-order & multi-order tables.
4. **🧪 Page 4 — Diagnostics & Stress Audit (`pages/4_Dev_Diagnostics.py`):** Run batch reliability audits (e.g., *Extreme Jam + Storm + 30% hotspots*), inspect worst-case trips with playback, verify milestone progression (`0 → Final`), and run a quick live mini-training sanity check.

---

## 👥 3-Algorithm Architecture (Mapped to Team Members & Assessment Rubric)

| Module / Folder | Algorithm | Methodology | Part A (Model Selection & Iteration) | Part B (Optimization, Regularization & Ensemble) |
| :--- | :--- | :--- | :--- | :--- |
| **`q_learning/`** | **1. Tabular Q-Learning** | Model-Free Tabular TD(0) | Raw 40k Discrete States (`v1`, 15.6% success) $\rightarrow$ Refined Relative + Hotspot States (`v2`, 73.8% success) | Validation search over LR ($\alpha$), Discount ($\gamma$), & L2 Q-Table Regularization (`weight_decay=1e-3`) $\rightarrow$ **92.8% delivered (same map, 64/16/20 split)** / **72.0% delivered (unseen map 202)** |
| **`dqn/`** | **2. Deep Q-Network (DQN)** | Value-Based Deep RL (MLP + Replay + Target Net) | `v1` Raw 8D (23.0%) $\rightarrow$ `v2` +Direction & Scaling (**100%**, 29.09 reward) $\rightarrow$ `v3` +Hotspot Radar (**100%**, 30.02 reward) | 12-trial random search with successive halving (`Tuned DQN`, **30.62**; `DQN Ensemble`, **30.72**), Missing-Data Handling Study, & Stress Testing across 4 extreme scenarios |
| **`d3qn/`** | **3. Dueling Double DQN (D3QN)** | Dual-Stream Value $V(s)$ + Advantage $A(s,a)$ & Double Q-Update | Controlled 4-way DQN-family comparison (`DQN`, `Double DQN`, `Dueling DQN`, `D3QN` in `compare/part_a_comparison.py` & `d3qn/ladder_multi.py`) | Multi-order (`env_multi.py`, 1–3 customers, 70/15/15 split): Validation Random Search, 5-Seed Ensemble with Paired Bootstrap 95% CIs, One-at-a-Time Ablation, 10-Rule Sensitivity, Calibrated Clock & Grid-Size Scalability |
| **`evaluate.py` & `app.py`** | **Ensembles & Streamlit Prototype** | Standardized Q-Value Fusion | Automated 8-metric single-order & multi-order benchmarks against `Random`, `Greedy`, and `Dijkstra Planner` | Historical single-seed D3QN checkpoint (**30.79 reward**, 0.52 hotspots); separate tuned Part B D3QN five-seed result: **30.40 mean reward** (vs. tuned Dueling DQN **30.94**) on the seen map (`d3qn/result_single/final_test_summary.csv`). The historical 3-family ensemble scored **30.69 reward**. The multi-order study includes a 5-seed `D3QN` ensemble and a 4-page **Streamlit Prototype UI** (`app.py`, `pages/2_Multi_Order_D3QN.py`, `pages/3_Data_and_Experiments.py`, `pages/4_Dev_Diagnostics.py`). These different runs are not a fair ranking. |

> **Note on Tabular Q-Learning on Seen vs. Unseen Maps (`92.8%` vs. `72.0%` / `57.8%`):**
> - **`92.8%` (Seen Map `map_seed=0`, `q_learning/q_learning_pipeline.py`):** Trained on `map_seed=0` (64/16/20 split, validation-selected L2 `weight_decay=1e-3`) and evaluated on the same fixed hotspot map (`map_seed=0`).
> - **`72.0%` (`evaluate_unseen_map.py`) / `57.8% ± 14.0%` (`compare/part_a_comparison.py`, 5 seeds, 60k steps):** When evaluated on an unseen test hotspot map (`map_seed=202`), Tabular Q-Learning drops sharply because new hotspot coordinates produce discrete state tuples rarely visited during training, whereas neural `D3QN` maintains **100.0% delivery (`30.65` reward)** on unseen `map_seed=202`.
>
> **Note on Single-Order vs. Multi-Order DQN-Family Results:**
> - On **Single-Order (`compare/part_a_comparison.py`, 5 seeds)**, `DQN` (`99.8%` delivered, `57.5%` on-time proxy), `Double DQN` (`100.0%`, `56.6%`), `Dueling DQN` (`100.0%`, `57.7%`), and `D3QN` (`100.0%`, `57.6%`) are statistically tied (mean rewards `32.1–32.7`).
> - On **Multi-Order (`d3qn/`, 1–3 customers, 2,000 test trips)**, the 5-seed **D3QN Ensemble** beats `Greedy` by **`+4.35`** (`95% CI [4.09, 4.61]`, normal), **`+5.25`** (`[4.67, 5.81]`, new order mid-trip), and **`+3.92`** (`[3.69, 4.16]`, unseen map), closing **74%–84%** of the gap to the full-map Dijkstra Planner.

---

## 📂 Project Structure

```text
├── data/
│   ├── zomato_dataset.csv             # Download separately from Kaggle; local only (45,584 rows)
│   ├── dataset_clean.csv              # Cleaned delivery dataset (40,482 valid orders)
│   ├── cleaning_log.csv               # Step-by-step data cleaning audit log
│   └── data_checks.csv                # Empirical verification of negative-GPS & dropped-row assumptions
├── compare/                           # Official Part A Controlled 5-Model Comparison (64/16/20 split, 5 seeds)
│   ├── part_a_comparison.py           # Runs Q-Learning, DQN, Double DQN, Dueling DQN, D3QN on identical budget
│   ├── learning_view.py               # Checkpoint replay, policy arrows, and learning-history helpers
│   ├── route_animation.py             # Single-delivery animated playback & side-by-side race player
│   ├── multi_route_animation.py       # Multi-delivery animated playback player (1-3 customers + mid-trip)
│   └── part_a_summary.json            # Portable 5-seed summary loaded by pages/3_Data_and_Experiments.py
├── d3qn/                              # Algorithm 3: Dueling Double DQN (D3QN) — Multi-Order & Single-Order
│   ├── d3qn_multi.py                  # Multi-order Stage A (arch check), Stage B (random search), Stage C (5 seeds)
│   ├── ladder_multi.py                # 4-way multi-order architecture ladder (DQN, Double DQN, Dueling DQN, D3QN)
│   ├── ensemble_multi.py              # 5-seed D3QN ensemble + 5,000-resample paired bootstrap 95% CIs
│   ├── ablation_multi.py              # One-at-a-time hyperparameter & feature ablation on validation trips
│   ├── robustness_multi.py            # 10 reward-rule variations, input-group masking & safe_argmax filter tests
│   ├── retrain_study_multi.py         # Grid-size scalability (6x6 to 15x15) & data-fitted clock retraining
│   ├── error_analysis_multi.py        # Per-trip regret vs. Dijkstra Planner by customer count, traffic & weather
│   ├── timing_multi.py                # Per-decision CPU inference latency benchmark
│   ├── split_study_multi.py           # Sensitivity across 5 train/val/test split ratios & seeds
│   ├── d3qn_pipeline.py               # Historical single-order D3QN pipeline (80/20 split, loaded by app.py)
│   ├── result/                        # Saved single-order D3QN checkpoint (.pt), curves & tuning CSVs
│   └── result_multi/                  # Saved multi-order 5-seed models (.pt), best_config.json, CSVs & PNGs
├── q_learning/                        # Algorithm 1: Tabular Q-Learning
│   ├── q_learning_pipeline.py         # Single-order Part A (v1 vs v2 states) + Part B (L2 reg & tuning)
│   └── result/                        # Saved Q-table (.pkl), curves (.png) & tuning CSVs
├── dqn/                               # Algorithm 2: Deep Q-Network (Part A v1-v3 + Part B Refinement)
│   ├── dqn_v1.py                      # Iteration 1: Raw 8D coordinates
│   ├── dqn_v2.py                      # Iteration 2: +Relative displacement & reward scaling
│   ├── dqn_v3.py                      # Iteration 3: +4 neighboring hotspot sensors (15D)
│   ├── part_b_refine.py               # Part B: Double-Q search, DQN ensemble & 4-scenario stress test
│   ├── experiments.py                 # 64/16/20 3-way split, SHA-256 manifest & distance scale helpers
│   ├── learning_demo.py               # Interactive in-app teaching animation for Tab 1 of app.py
│   └── result/                        # Saved weights (.pt), curves (.png) & Part B CSVs
├── exploration/
│   └── zomato_exploration/            # 16 EDA distributions, correlations & dataset report
├── result/
│   ├── master_all_models_results.csv  # Historical single-order 8-metric scoreboard (80/20 split, same map; mixes tuned and untuned checkpoints, so not a fair ranking)
│   ├── seen_vs_unseen_map_results.csv # Saved 80/20 models on seen map (map_seed=0) vs unseen map (map_seed=202)
│   ├── master_comparison_chart.png    # 4-panel multi-algorithm visual benchmark
│   ├── missing_data_comparison.csv    # Part B.1 missing-data strategy comparison
│   └── error_analysis/                # Single-order breakdown tables & charts by traffic, weather & distance
├── tests/
│   ├── test_core.py                   # Splits, reproducibility, rewards, Double-Q and planner
│   ├── test_dqn_part_b.py             # DQN Part B successive-halving & ensemble checks
│   ├── test_learning_models.py        # Saved-model and training-stage checks
│   ├── test_learning_view.py          # Learning replay and checkpoint checks
│   ├── test_multi_pickup_demo.py      # Several-delivery restaurant pickup checks
│   ├── test_submission_fixes.py       # Leakage, Bellman target, and protocol regression checks
│   └── test_ui_cache.py               # Bounded UI cache invalidation and isolation checks
├── pages/
│   ├── 2_Multi_Order_D3QN.py          # Page 2: Multi-order D3QN interactive simulator & 2,000-trip results
│   ├── 3_Data_and_Experiments.py      # Page 3: Saved project evidence (cleaning, 5-model Part A, benchmarks)
│   ├── 4_Dev_Diagnostics.py           # Page 4: Stress audits, milestone sanity & live mini-training check
│   ├── multi_pickup_demo.py           # Deterministic multi-restaurant pickup leg preview helper
│   └── multi_trip_setup.py            # Trip preparation helper for dataset/example/custom multi-order demos
├── multi_route_map.py                 # Multi-order projected route basemap renderer
├── ui_cache.py                        # Bounded Streamlit data/model/route caching with version invalidation
├── ui_shared.py                       # Shared CSS theme and 4-page sidebar navigation switcher
├── clean_data.py                      # 8-stage data cleaning pipeline
├── data_checks.py                     # Verification of negative-coordinate & removed-row distributions
├── missing_data_study.py              # Empirical comparison of 3 missing-value strategies
├── eda.py                             # Automated Exploratory Data Analysis
├── env.py                             # Shared 10x10 Single-Order Gymnasium Delivery Environment
├── env_multi.py                       # Extended 10x10 Multi-Order Delivery Environment (1-3 customers + dynamic arrival)
├── shared.py                          # Shared 80/20 split & 8-metric single-order evaluation protocol
├── evaluate.py                        # Historical single-order master benchmark & Cross-Algorithm Ensemble
├── evaluate_unseen_map.py             # Evaluates saved 80/20 checkpoints on map_seed=0 vs map_seed=202
├── analyze_errors.py                  # Historical single-order error & hotspot analysis
├── app.py                             # Page 1: Single-Order Interactive Route Planner Dashboard
└── requirements.txt                   # Dependencies
```

---

## 🚀 Execution Commands

```bash
# 1. Install dependencies (tested on Python 3.13.9)
python -m pip install -r requirements.txt

# 2. Data Preparation, Sanity Checks, EDA & Missing-Data Strategy Study
python clean_data.py
python data_checks.py
python eda.py
python missing_data_study.py

# 3. Official Part A (Untuned Controlled Comparisons & Shortlisting)
python run_part_a.py --report-only               # print saved Part A tables (no retraining)
python run_part_a.py --quick                     # quick smoke test
python run_part_a.py                             # full 5-seed Part A (compare/ + d3qn/ladder_multi.py)
# Note: in compare/part_a_comparison.py, Q-Learning uses safe_argmax via make_ql_policy while the
# four DQN-family models use greedy argmax; this is preserved so compare/part_a_summary.json stays reproducible.

# 4. Official Part B (Equal Tuning of Shortlisted Dueling DQN & D3QN, Ensembles & Stress Tests)
python run_part_b.py --report-only               # print saved Part B tables (no retraining)
python run_part_b.py --quick                     # quick smoke test
python run_part_b.py                             # full Part B (single-order shortlist + multi-order suite)
python d3qn/tune_single_shortlist.py --arch both # fair single-order Part B tuning -> d3qn/result_single/
python d3qn/tune_dueling_multi.py --summary      # multi-order Dueling DQN Part B -> d3qn/result_multi/dueling_part_b/
python d3qn/retrain_study_multi.py --study grid  # Grid-size scalability (6x6 to 15x15)
python d3qn/retrain_study_multi.py --study calibrated  # Data-fitted clock retrain
python d3qn/timing_multi.py                      # Per-decision CPU latency
python d3qn/split_study_multi.py --seeds 3       # Split-ratio & split-seed sensitivity

# 5. Appendix / Historical Single-Seed Pipelines (Powering app.py & result/master_all_models_results.csv)
python q_learning/q_learning_pipeline.py
python dqn/dqn_v1.py
python dqn/dqn_v2.py
python dqn/dqn_v3.py
python dqn/part_b_refine.py
python d3qn/d3qn_pipeline.py
python evaluate.py
python evaluate_unseen_map.py
python analyze_errors.py
pytest tests/ -q

# 6. Launch Interactive 4-Page Streamlit Dashboard
streamlit run app.py
```

---

## 🗺️ Stage Map: Data → Part A → Part B → Appendix

| Stage | Purpose | Official Scripts & Outputs |
| :--- | :--- | :--- |
| **1. Data** | Clean, check assumptions, EDA, missing-data study | `clean_data.py`, `data_checks.py`, `eda.py`, `missing_data_study.py` → `data/dataset_clean.csv` |
| **2. Part A (Untuned)** | State representation design (`v1`–`v3`) & fair untuned model screening | `run_part_a.py` (`compare/part_a_comparison.py`, `d3qn/ladder_multi.py`) → `compare/part_a_summary.json`, `d3qn/result_multi/ladder_default_*` |
| **3. Part B (Shortlisted)** | Equal 8-config tuning (`Dueling DQN` vs `D3QN`), 5-seed ensembles, ablation, robustness, error analysis | `run_part_b.py` (`d3qn/tune_single_shortlist.py`, `d3qn/d3qn_multi.py`, `d3qn/tune_dueling_multi.py`, `d3qn/compare_voting_teams_multi.py`, `d3qn/ensemble_multi.py`, `ablation_multi.py`, `robustness_multi.py`, `error_analysis_multi.py`) → `d3qn/result_single/`, `d3qn/result_multi/` |
| **4. Appendix (Historical Single-Seed)** | Individual single-seed checkpoints loaded by `app.py` and `evaluate.py` (labelled with `stage`) | `q_learning/`, `dqn/`, `d3qn/d3qn_pipeline.py`, `evaluate.py` → `result/master_all_models_results.csv` |


## Reproducible reruns and corrected comparisons

- `python d3qn/ensemble_multi.py --episodes 2000` now writes
  `2000trips_ensemble_summary.csv`, `2000trips_ensemble_paired_differences.csv`,
  and `2000trips_ensemble_comparison.png`. The default 500-trip outputs keep
  their existing names, so the voting-team page retains matching references.
- Single-order Part B training now checks saved checkpoint settings and a run
  protocol containing data/code hashes, candidates, training settings and the
  evaluation budget before reusing results. Historical directories without a
  protocol remain readable with `--summary`, but cannot silently resume training.
  For a fresh corrected run use:
  `python d3qn/tune_single_shortlist.py --arch both --result-dir d3qn/result_single_verified`.
  This directory is separate evidence; the existing dashboard still reads the
  historical `result_single` directory until new results are deliberately adopted.
- `python missing_data_study.py` requires the separately downloaded raw CSV.
  It now fits replacement values and regressions using only the training split,
  scores all strategies on the same complete held-out records, and reports test
  coverage separately. It writes `result/missing_data_heldout.*` and per-row
  predictions. The complete-case scores do not establish performance on missing
  test cases or improvements to routing agents. Historical in-sample results are
  preserved and labelled separately in the dashboard.
- To compare all five models with identical evaluation action rules, run
  `python -m compare.part_a_comparison --action-rule greedy` (ordinary argmax)
  or `python -m compare.part_a_comparison --action-rule safe` (the same safety
  filter for every model). Add `--smoke` for a small validation-only wiring check.
  Full runs write separate `compare/part_a_greedy_summary.json` or
  `compare/part_a_safe_summary.json`; they do not replace the historical dashboard
  summary or learning-demo checkpoints. `--action-rule legacy` is the default
  for reproducing the previously reported protocol. Matching action rules does
  not make tabular and neural representations identical.

New experiment code is not new performance evidence: rerun the full studies
before citing results from these corrected protocols. Run `python -m pytest tests/ -q`
for regression checks, including the Bellman target helper used by the actual
controlled, single-order D3QN and multi-order D3QN training loops.


## Dashboard caching

The dashboard keeps models in memory and caches completed single-delivery,
learning-replay and multi-delivery simulations. Repeating the same trip reuses
its result; changing the seed, model/stage, scenario or custom inputs calculates
a new route. Data/model file timestamps and sizes, checkpoint inventory changes,
and Python source versions invalidate the relevant caches. Saved CSV tables
refresh when their files change.

Route caching is bounded to 128 entries with a one-hour expiry and no disk
persistence. Results are copied for callers; multi-delivery simulations use
private environment copies, and shared policy execution is serialized to keep
concurrent visitors' trip tracking separate. Restarting the app clears the
in-memory caches, so the first visit still loads models and computes routes.
Map downloads and chart rendering may still take time even on a cache hit.
