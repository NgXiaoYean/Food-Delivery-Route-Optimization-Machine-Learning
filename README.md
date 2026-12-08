# Food Delivery Route Optimization using Reinforcement Learning

A Reinforcement Learning (RL) project that trains agents to plan food delivery routes around traffic, weather, and congestion hotspots on a simulated `10 × 10` city grid, grounded in **40,482 cleaned delivery orders** (from 45,584 raw records) from the [Kaggle Zomato Delivery Operations Analytics Dataset](https://www.kaggle.com/datasets/saurabhbadole/zomato-delivery-operations-analytics-dataset?select=Zomato+Dataset.csv).

The raw Kaggle CSV is not redistributed here; download it as `data/zomato_dataset.csv` only if you want to rerun cleaning or EDA. Cleaned data (`data/dataset_clean.csv`) and all trained model checkpoints are already included so the dashboard runs immediately.

---

## 🎬 Demo Video

> [▶ Watch Walkthrough Video (`demo/demo.mp4`)](demo/demo.mp4)
> *(Drop your `.mp4` at `demo/demo.mp4`, or drag-and-drop it into GitHub's README editor for an inline video player.)*

---

## 🚀 Quick Start & How to Use

```bash
# 1. Install dependencies (Python 3.12 / 3.13)
python -m pip install -r requirements.txt

# 2. Launch the 4-page Streamlit prototype (uses saved checkpoints, no retraining needed)
streamlit run app.py
```

### Dashboard Pages
1. **🛵 Page 1 — One delivery (`app.py`)**
   - **Try a Route:** Pick a dataset order or custom scenario, view routes on the street map, and play step-by-step grid animations with AI policy arrows and live Q-value bars.
   - **Compare Agents:** Compare all five Part A algorithms (`Q-Learning`, `DQN`, `Double DQN`, `Dueling DQN`, `D3QN`) and Part B equally tuned models (`Dueling DQN` vs. `D3QN`).
   - **How Agents Work:** Drag the training-stage slider (`Before training` → `Fully trained`) or watch a synchronized side-by-side race from saved checkpoints.
2. **📦 Page 2 — Several deliveries (`pages/2_Multi_Order_D3QN.py`)**
   - **Try a Route / Compare Agents / Ensemble & Learning:** Simulate **1–3 customer trips** across *Normal*, *New order mid-trip*, and *Unfamiliar traffic map* scenarios using the **D3QN Voting Team** (5-model tuned D3QN ensemble), Part A models, and baselines, with animated playback and optional restaurant-pickup preview.
3. **🔬 Page 3 — Data & experiments (`pages/3_Data_and_Experiments.py`)**
   - Saved benchmark tables, cleaning audit log, missing-data study, and EDA plots.
4. **🧪 Page 4 — Diagnostics (`pages/4_Dev_Diagnostics.py`)**
   - Batch stress audits (e.g., *Extreme Jam + Storm + 30% hotspots*), milestone sanity checks (`0 → Final`), and a live mini-training check.

---

## 📊 Algorithms & Key Results

We evaluate **five value-based RL algorithms** (`Tabular Q-Learning`, `DQN`, `Double DQN`, `Dueling DQN`, `D3QN`) against three baselines (`Random`, `Greedy`, and a full-map `Dijkstra Planner`):

- **Part A (Untuned Screening):** Improving state representation (relative direction + 4 local congestion flags) raised DQN delivery from `23.0%` to `100.0%` and Q-Learning from `15.6%` to `73.8%`. Controlled 5-seed comparisons shortlisted **`Dueling DQN`** and **`D3QN`**.
- **Part B (Single-Order Equal Tuning, 5 seeds, 500 test trips):** Both shortlisted models achieved **`100%`** delivery on seen map `0` and unseen map `202` — **`Dueling DQN`** (`30.94 ± 0.19` / `30.98 ± 0.28`, `0.50` jams) and **`D3QN`** (`30.40 ± 0.55` / `30.66 ± 0.66`, `0.58–0.64` jams) beat `Greedy` (`27.80` / `28.11`, `1.22–1.32` jams) and approached `Planner` (`31.42` / `31.87`).
- **Part B (Multi-Order 5-Model Ensemble, 2,000 test trips/scenario):** The 5-seed **`D3QN Ensemble`** outperformed `Greedy` by **`+4.35`** (normal), **`+5.25`** (mid-trip new order), and **`+3.92`** (unseen map `123`)—all 95% paired bootstrap CIs exclude zero—closing **`73.6%–84.2%`** of the gap to `Planner` at `0.842 ms`/decision. A 5-seed tuned `Dueling DQN` team tied statistically on 500 matched trips.

---

## 📂 Project Structure

```text
├── app.py                        # Page 1: Single-order Streamlit prototype
├── pages/
│   ├── 2_Multi_Order_D3QN.py     # Page 2: Multi-order prototype (1-3 customers + mid-trip)
│   ├── 3_Data_and_Experiments.py # Page 3: Saved experiments & EDA viewer
│   ├── 4_Dev_Diagnostics.py      # Page 4: Stress audits, milestone & mini-training checks
│   ├── multi_pickup_demo.py      # Optional deterministic restaurant-pickup preview
│   └── multi_trip_setup.py       # Multi-order trip setup helper
├── env.py / env_multi.py         # Single-order & multi-order 10x10 RL environments
├── shared.py                     # Shared splits & single-order evaluation protocol
├── multi_route_map.py            # Multi-order Folium basemap renderer
├── ui_cache.py / ui_shared.py    # Bounded Streamlit caching & shared UI components
├── clean_data.py                 # 8-stage data cleaning pipeline
├── data_checks.py                # Cleaning assumption verification
├── missing_data_study.py         # Missing-value strategy comparison
├── eda.py                        # Exploratory Data Analysis charts & report
├── run_part_a.py / run_part_b.py # Automated Part A & Part B orchestration runners
├── compare/                      # Controlled 5-model Part A comparison & playback players
├── q_learning/                   # Tabular Q-Learning pipeline & saved Q-table
├── dqn/                          # DQN v1-v3, successive-halving Part B tuning & stress tests
├── d3qn/                         # Single-order & multi-order Dueling/D3QN tuning, ensembles & studies
├── evaluate.py / evaluate_unseen_map.py / analyze_errors.py
├── data/                         # Cleaned dataset, cleaning log & verification CSVs
├── result/ & exploration/        # Saved benchmarks, charts & EDA outputs
├── tests/                        # Automated regression & unit test suite (pytest)
└── requirements.txt              # Python dependencies
```

---

## ⚙️ Reproducing Experiments & Tests

```bash
# Run automated verification tests
python -m pytest tests/ -q

# Data prep & EDA (requires Kaggle raw CSV at data/zomato_dataset.csv)
python clean_data.py
python data_checks.py
python eda.py
python missing_data_study.py

# Part A (untuned comparisons & shortlisting)
python run_part_a.py --report-only   # print saved tables (no retraining)
python run_part_a.py                 # full 5-seed Part A

# Part B (equal tuning, 5-seed ensembles, ablation, robustness & scalability)
python run_part_b.py --report-only   # print saved tables (no retraining)
python run_part_b.py                 # full Part B suite
python d3qn/retrain_study_multi.py --study grid        # 6x6 to 15x15 scalability
python d3qn/retrain_study_multi.py --study calibrated  # data-calibrated clock retrain
python d3qn/timing_multi.py                            # CPU inference latency
python d3qn/split_study_multi.py --seeds 3             # 5-split sensitivity
```
