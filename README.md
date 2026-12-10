# Food Delivery Route Optimization using Reinforcement Learning

A Reinforcement Learning (RL) project that trains agents to plan food delivery routes around traffic, weather, and congestion hotspots on a simulated `10 × 10` city grid, grounded in **40,482 cleaned delivery orders** (from 45,584 raw records) from the [Kaggle Zomato Delivery Operations Analytics Dataset](https://www.kaggle.com/datasets/saurabhbadole/zomato-delivery-operations-analytics-dataset?select=Zomato+Dataset.csv).

The raw Kaggle CSV is not redistributed here; download it as `data/zomato_dataset.csv` only if you want to rerun cleaning or EDA. Cleaned data (`data/dataset_clean.csv`) and all trained model checkpoints are already included so the dashboard runs immediately.

---

## 🎬 Live Demo & Video

- **🌐 Live Interactive App:** [https://food-delivery-route-optimization-rl.streamlit.app/](https://food-delivery-route-optimization-rl.streamlit.app/)
- **▶ Walkthrough Video:** [Watch Demo Video](https://github.com/user-attachments/assets/4f7153dd-33f9-4c8d-892e-1278d41dd3f9)

---

## 🚀 How to Run & Use

### 1. Run Locally
```bash
# 1. Open a terminal in the project folder
cd Food-Delivery-Route-Optimization-Machine-Learning

# 2. Install required libraries (Python 3.12 / 3.13)
python -m pip install -r requirements.txt

# 3. Start the interactive dashboard (uses saved models — no retraining needed)
streamlit run app.py
```
Then open **`http://localhost:8501`** in your browser (Streamlit usually opens it automatically).

### 2. Using the 4-Page Dashboard
Use the **left sidebar** to switch between the 4 pages:
1. **🛵 One delivery (`app.py`)**
   - **Try a Route:** Pick a preset or dataset order (or build a custom trip), inspect the street map, and click **▶ Play** on the grid player to watch live moves, AI policy arrows, and 4-action Q-value bars.
   - **Compare Agents:** Compare all 5 Part A models (`Q-Learning`, `DQN`, `Double DQN`, `Dueling DQN`, `D3QN`) and Part B equally tuned models (`Dueling DQN` vs. `D3QN`).
   - **How Agents Work:** Drag the training-stage slider (`Before training` → `Fully trained`) or run a side-by-side race from saved training snapshots.
2. **📦 Several deliveries (`pages/2_Multi_Order_D3QN.py`)**
   - **Try a Route / Compare Agents / Ensemble & Learning:** Choose 1–3 customers and a scenario (*Normal*, *New order mid-trip*, or *Unfamiliar traffic map*) to test the **D3QN Voting Team** (5-model ensemble) with animated multi-stop playback and optional restaurant-pickup preview.
3. **🔬 Data & experiments (`pages/3_Data_and_Experiments.py`)**
   - View saved cleaning logs, missing-data study, EDA charts, and all Part A / Part B benchmark tables.
4. **🧪 Diagnostics (`pages/4_Dev_Diagnostics.py`)**
   - Run stress audits (e.g., *Extreme Jam + Storm + 30% hotspots*), milestone checks (`0 → Final`), and a quick live mini-training check.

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
├── dqn/                          # DQN (8/11/15 inputs), successive-halving Part B tuning & stress tests
├── d3qn/                         # Single-order & multi-order Dueling/D3QN tuning, ensembles & studies
├── evaluate.py / evaluate_unseen_map.py / analyze_errors.py
├── data/                         # Cleaned dataset, cleaning log & verification CSVs
├── result/ & exploration/        # Saved benchmarks, charts & EDA outputs
├── tests/                        # Automated regression & unit test suite (pytest)
└── requirements.txt              # Python dependencies
```

---

## ⚙️ Tests & Reproducing Results

```bash
python -m pytest tests/ -q          # run automated checks
python run_part_a.py --report-only  # view saved Part A tables (drop --report-only to retrain)
python run_part_b.py --report-only  # view saved Part B tables (drop --report-only to retrain)
```
