"""Technical appendix: dataset cleaning, Part A comparisons, and Part B tuning."""

import json
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from ui_cache import read_csv
from ui_shared import apply_theme, html_kpi, page_hero, sidebar_header

RESULT_DIR = BASE_DIR / "result"
QL_RESULT_DIR = BASE_DIR / "q_learning" / "result"
DQN_RESULT_DIR = BASE_DIR / "dqn" / "result"
FIVE_MODEL_SUMMARY_PATH = BASE_DIR / "compare" / "part_a_summary.json"
D3QN_RESULT_DIR = BASE_DIR / "d3qn" / "result"
MULTI_RESULT_DIR = BASE_DIR / "d3qn" / "result_multi"
EXPLORATION_DIR = BASE_DIR / "exploration" / "zomato_exploration"
# Same agent order as the One delivery page.
AGENT_ORDER = ("Q-Learning", "DQN", "Double DQN", "D3QN", "Dueling DQN")
DISPLAY_RENAMES = {
    "Dueling DDQN": "D3QN",
    "Tuned DDQN": "Double DQN",
    "DQN v1": "DQN (8 raw inputs)",
    "DQN v2": "DQN (11 inputs)",
    "DQN v3": "DQN (15 inputs)",
    "baseline_v3": "DQN (15 inputs, baseline)",
}


def _clean_display_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out.columns = [DISPLAY_RENAMES.get(c, c) for c in out.columns]
    for col in ("agent", "config"):
        if col in out.columns:
            out[col] = out[col].replace(DISPLAY_RENAMES)
    return out

st.set_page_config(page_title="Delivery Route RL · Data & Experiments", page_icon="🔬", layout="wide")
apply_theme()

with st.sidebar:
    sidebar_header("pages/3_Data_and_Experiments.py")

page_hero(
    "Technical appendix · For lecturers & reviewers",
    "Data & Experiments",
    "Full dataset cleaning audit, hyperparameter search, and multi-seed statistical tables behind the interactive demo.",
)
st.markdown(
    '<div class="note"><span class="note-icon">ℹ️</span><div>'
    '<b>Technical section:</b> This page contains raw experiment tables, missing-data tests, and statistical benchmarks. '
    'For the visual route simulator, switch to <b>One delivery</b> or <b>Several deliveries</b> in the sidebar.</div></div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="kpi-grid">'
    + html_kpi("🗂️", "Cleaned orders", "40,482", "From 45,584 real Zomato records")
    + html_kpi("🤖", "RL algorithms", "5 agents", "Q-Learning, DQN, Double, Dueling, D3QN")
    + html_kpi("📦", "Delivery modes", "1–3 stops", "Single & multi-stop with live surprises")
    + "</div>",
    unsafe_allow_html=True,
)

tab_single, tab_multi, tab_data = st.tabs(
    [
        "🛵  Single-Order Evidence",
        "📦  Multi-Order Evidence",
        "🗂️  Dataset & Cleaning",
    ],
    key="p3_tabs",
    on_change="rerun",
)


# ==============================================================================
# TAB 1 · SINGLE-ORDER EVIDENCE (LAZY)
# ==============================================================================
with tab_single:
  if tab_single.open:
    with st.expander("🏁 Part A: 5-agent controlled comparison (5 seeds, unseen traffic map)", expanded=True):
        if FIVE_MODEL_SUMMARY_PATH.exists():
            summary = json.loads(FIVE_MODEL_SUMMARY_PATH.read_text(encoding="utf-8"))
            results = pd.DataFrame(summary["comparison"])
            expected_models = {"Q-Learning", "DQN", "Double DQN", "Dueling DQN", "D3QN"}
            if expected_models <= set(results["model"]):
                comparison = (
                    results.set_index("model")
                    .rename(columns={
                        "delivered_pct": "Delivered (%)",
                        "on_time_pct": "On time (%)",
                        "completed_trip_min": "Completed trip (min)",
                    })
                    .reindex(list(AGENT_ORDER))
                )
                chart_col, table_col = st.columns([1.15, 1])
                with chart_col:
                    # Side-by-side bars: the two rates are separate percentages, so they must not be stacked.
                    long = (
                        comparison[["Delivered (%)", "On time (%)"]]
                        .rename_axis("Agent").reset_index()
                        .melt("Agent", var_name="Metric", value_name="Percent")
                    )
                    metric_order = ["Delivered (%)", "On time (%)"]
                    st.altair_chart(
                        alt.Chart(long).mark_bar(cornerRadiusEnd=3, size=11).encode(
                            y=alt.Y("Agent:N", sort=list(AGENT_ORDER), title=None,
                                    axis=alt.Axis(labelLimit=150)),
                            yOffset=alt.YOffset("Metric:N", sort=metric_order),
                            x=alt.X("Percent:Q", title="%", scale=alt.Scale(domain=[0, 100])),
                            color=alt.Color("Metric:N", sort=metric_order, title=None,
                                            scale=alt.Scale(range=["#2563EB", "#93C5FD"]),
                                            legend=alt.Legend(orient="bottom")),
                            tooltip=["Agent", "Metric", alt.Tooltip("Percent:Q", format=".1f")],
                        ).properties(height=290),
                        width="stretch",
                    )
                with table_col:
                    st.dataframe(
                        comparison.rename_axis("Agent").reset_index(),
                        hide_index=True, width="stretch",
                        column_config={
                            "Delivered (%)": st.column_config.NumberColumn("Delivered", format="%.1f%%"),
                            "On time (%)": st.column_config.NumberColumn("On time", format="%.1f%%"),
                            "Completed trip (min)": st.column_config.NumberColumn("Trip (min)", format="%.1f"),
                        },
                    )
                neural = comparison.loc[[n for n in AGENT_ORDER if n != "Q-Learning"]]
                st.info(
                    f"All four neural RL agents delivered **{neural['Delivered (%)'].min():.1f}–"
                    f"{neural['Delivered (%)'].max():.1f}%** of trips "
                    f"({neural['On time (%)'].min():.1f}–{neural['On time (%)'].max():.1f}% on time), "
                    f"far ahead of tabular Q-Learning ({comparison.loc['Q-Learning', 'Delivered (%)']:.1f}%)."
                )
                with st.popover("See per-seed breakdown"):
                    per_seed = pd.DataFrame(summary["per_seed"])
                    per_seed["delivered"] = (per_seed["delivered"] * 100).round(1)
                    per_seed["on_time"] = (per_seed["on_time"] * 100).round(1)
                    st.dataframe(
                        per_seed[["model", "training_seed", "delivered", "on_time", "reward", "steps"]]
                        .rename(columns={
                            "model": "Agent", "training_seed": "Seed",
                            "delivered": "Delivered (%)", "on_time": "On time (%)",
                            "reward": "Mean reward", "steps": "Mean moves",
                        }).round(1),
                        width="stretch", hide_index=True,
                    )
            else:
                st.info("Saved Part A summary is missing one or more agents.")
        else:
            st.info("Part A five-agent experiment has not been saved yet.")

    single_part_b_summary = BASE_DIR / "d3qn" / "result_single" / "final_test_summary.csv"
    single_part_b_paired = BASE_DIR / "d3qn" / "result_single" / "paired.csv"
    with st.expander("⚖️ Part B: equal tuning (Dueling DQN vs. D3QN, 5 seeds)"):
        if single_part_b_summary.exists():
            st.dataframe(read_csv(single_part_b_summary).round(3), width="stretch", hide_index=True)
            if single_part_b_paired.exists():
                st.markdown("**Paired bootstrap (D3QN minus Dueling DQN, 5,000 resamples)**")
                st.dataframe(read_csv(single_part_b_paired), width="stretch", hide_index=True)
        else:
            st.info("Single-order Part B results have not been saved yet.")

    historical_app_csv = RESULT_DIR / "historical_app_45min_500orders.csv"
    with st.expander("🗺️ Historical 45-minute target study (500 orders)"):
        st.caption("Uses a fixed 45-minute target on historical checkpoints — do not rank directly against the recorded-duration Part A/B benchmarks above.")
        if historical_app_csv.exists():
            historical = read_csv(historical_app_csv)
            shown = historical[["Algorithm", "Delivery Rate", "SLA Adherence (<=45m)", "Avg Duration (min)"]].rename(columns={
                "Algorithm": "Agent / Baseline", "Delivery Rate": "Delivered",
                "SLA Adherence (<=45m)": "Within 45 min", "Avg Duration (min)": "Avg time (min)",
            })
            learned_names = {
                "Deep Q-Network (DQN)", "Double DQN", "Dueling DQN",
                "Dueling Double DQN (D3QN)", "Tabular Q-Learning",
            }
            st.markdown("**Learned RL agents**")
            st.dataframe(shown[shown["Agent / Baseline"].isin(learned_names)], width="stretch", hide_index=True)
            st.markdown("**Ensemble & baseline references**")
            st.dataframe(shown[~shown["Agent / Baseline"].isin(learned_names)], width="stretch", hide_index=True)
        else:
            st.info("Historical 45-minute study CSV is unavailable.")

    master_csv = RESULT_DIR / "master_all_models_results.csv"
    fallback_csv = DQN_RESULT_DIR / "results.csv"
    benchmark_csv = master_csv if master_csv.exists() else fallback_csv
    benchmark_image = RESULT_DIR / "master_comparison_chart.png"
    with st.expander("📊 Historical single-seed benchmark"):
        st.caption("Single-seed checkpoints (80/20 split, map_seed=0) — kept for reference; official rankings come from the 5-seed Part A & Part B tables above.")
        if benchmark_image.exists():
            st.image(str(benchmark_image), width="stretch")
        if benchmark_csv.exists():
            benchmark = _clean_display_df(read_csv(benchmark_csv))
            formats = {
                "success_rate": "{:.1%}", "avg_reward": "{:.2f}", "avg_steps": "{:.2f}",
                "avg_delivery_time_min": "{:.2f}", "on_time_rate": "{:.1%}",
                "std_reward": "{:.2f}", "route_efficiency": "{:.1%}", "avg_hotspot_steps": "{:.2f}",
            }
            formats = {k: v for k, v in formats.items() if k in benchmark.columns}
            learned = benchmark[~benchmark["agent"].isin(["Random", "Greedy", "Planner"])].copy()
            references = benchmark[benchmark["agent"].isin(["Random", "Greedy", "Planner"])].copy()
            st.markdown("**Historical learned agents & ensemble**")
            st.dataframe(learned.style.format(formats), width="stretch", hide_index=True)
            st.markdown("**Rule-based & oracle references**")
            st.caption("Planner = Dijkstra on the full map, minimising the simulator's reward cost (not travel minutes).")
            st.dataframe(references.style.format(formats), width="stretch", hide_index=True)
        if not benchmark_image.exists() and not benchmark_csv.exists():
            st.info("No saved one-delivery benchmark found.")

    training_curves = [
        (QL_RESULT_DIR / "ql_learning_curves.png", "Q-Learning"),
        (DQN_RESULT_DIR / "dqn_learning_curve_v1.png", "DQN (8 raw inputs)"),
        (DQN_RESULT_DIR / "dqn_learning_curve_v2.png", "DQN (11 inputs)"),
        (DQN_RESULT_DIR / "dqn_learning_curve_v3.png", "DQN (15 inputs)"),
        (D3QN_RESULT_DIR / "d3qn_learning_curves.png", "Double DQN & D3QN"),
    ]
    training_curves = [(p, lbl) for p, lbl in training_curves if p.exists()]
    with st.expander("📉 Training learning curves"):
        if training_curves:
            cols = st.columns(3)
            for idx, (path, lbl) in enumerate(training_curves):
                cols[idx % 3].image(str(path), caption=lbl, width="stretch")
        else:
            st.info("No training curves have been saved yet.")

    tuning_files = [
        (DQN_RESULT_DIR / "part_b_tuning_results.csv", "DQN tuning"),
        (DQN_RESULT_DIR / "part_b_ensemble_results.csv", "DQN & ensemble variants"),
        (QL_RESULT_DIR / "ql_part_b_tuning.csv", "Q-Learning tuning"),
        (D3QN_RESULT_DIR / "d3qn_part_b_tuning.csv", "D3QN tuning"),
    ]
    with st.expander("⚙️ Hyperparameter tuning tables"):
        analysis_image = DQN_RESULT_DIR / "part_b_analysis.png"
        if analysis_image.exists():
            st.image(str(analysis_image), width="stretch")
        found_tuning = False
        for path, lbl in tuning_files:
            if path.exists():
                found_tuning = True
                st.markdown(f"**{lbl}**")
                st.dataframe(_clean_display_df(read_csv(path)), width="stretch", hide_index=True)
        if not found_tuning and not analysis_image.exists():
            st.info("No tuning results saved yet.")

    robustness_csv = DQN_RESULT_DIR / "part_b_robustness_results.csv"
    with st.expander("🌪️ Extreme traffic & weather stress tests"):
        if robustness_csv.exists():
            robustness = _clean_display_df(read_csv(robustness_csv))
            required = {"agent", "scenario", "on_time_rate", "avg_delivery_time_min"}
            if required <= set(robustness.columns):
                robustness["scenario"] = robustness["scenario"].str.replace(r"^\d+\.\s*", "", regex=True)
                on_time_col, duration_col = st.columns(2)
                on_time_col.markdown("**On-time rate (%) — higher is better**")
                on_time_col.dataframe(
                    (robustness.pivot(index="agent", columns="scenario", values="on_time_rate") * 100).round(1),
                    width="stretch",
                )
                duration_col.markdown("**Avg completed trip (min) — lower is better**")
                duration_col.dataframe(
                    robustness.pivot(index="agent", columns="scenario", values="avg_delivery_time_min").round(1),
                    width="stretch",
                )
                with st.popover("Full stress-test table"):
                    st.dataframe(robustness, width="stretch", hide_index=True)
            else:
                st.dataframe(robustness, width="stretch", hide_index=True)
        else:
            st.info("No stress-test results saved yet.")

    error_image = RESULT_DIR / "error_analysis" / "error_analysis.png"
    hotspot_csv = RESULT_DIR / "error_analysis" / "hotspot_analysis.csv"
    with st.expander("🔍 Error & congestion breakdown"):
        if error_image.exists():
            st.image(str(error_image), width="stretch")
        if hotspot_csv.exists():
            st.markdown("**Average moves through traffic jams by traffic level**")
            st.dataframe(_clean_display_df(read_csv(hotspot_csv)), width="stretch", hide_index=True)
        if not error_image.exists() and not hotspot_csv.exists():
            st.info("No error analysis saved yet.")


# ==============================================================================
# TAB 2 · MULTI-ORDER EVIDENCE (LAZY)
# ==============================================================================
with tab_multi:
  if tab_multi.open:
    multi_tuned_comparison = MULTI_RESULT_DIR / "dueling_part_b" / "part_b_single_model_comparison.csv"
    with st.expander("⚖️ Part B: tuned Dueling DQN vs. tuned D3QN (5 seeds × 500 trips)", expanded=True):
        if multi_tuned_comparison.exists():
            tuned = read_csv(multi_tuned_comparison)
            shown = tuned[["scenario", "model", "success_rate", "on_time_order_rate", "avg_trip_time_min"]].copy()
            shown.columns = ["Situation", "Agent", "Trips completed (%)", "Orders on time (%)", "Avg trip (min)"]
            shown["Trips completed (%)"] *= 100
            shown["Orders on time (%)"] *= 100
            st.dataframe(shown.style.format({
                "Trips completed (%)": "{:.1f}%",
                "Orders on time (%)": "{:.1f}%",
                "Avg trip (min)": "{:.1f}",
            }), width="stretch", hide_index=True)
        else:
            st.info("Tuned multi-order single-agent comparison not available.")

    multi_summary = MULTI_RESULT_DIR / "2000trips_ensemble_summary.csv"
    multi_chart = MULTI_RESULT_DIR / "2000trips_ensemble_comparison.png"
    with st.expander("📦 2,000-trip D3QN Ensemble benchmark", expanded=True):
        if multi_summary.exists():
            summary = read_csv(multi_summary)
            shown = summary[summary["model"].isin(["Greedy", "Planner", "D3QN ensemble"])].copy()
            shown["model"] = shown["model"].replace({
                "Greedy": "Greedy (Nearest-first)",
                "Planner": "Dijkstra (Oracle)",
                "D3QN ensemble": "D3QN Ensemble",
            })
            shown = shown[["scenario", "model", "success_rate", "on_time_order_rate", "avg_trip_time_min"]]
            shown.columns = ["Situation", "Agent / Baseline", "Trips completed (%)", "Orders on time (%)", "Avg trip (min)"]
            shown[["Trips completed (%)", "Orders on time (%)"]] *= 100
            st.dataframe(shown.round(1), width="stretch", hide_index=True)
            st.caption("Dijkstra (Oracle) here picks the lowest-cost drop-off order and path on the full map.")
        if multi_chart.exists():
            st.image(str(multi_chart), width="stretch")
        if not multi_summary.exists() and not multi_chart.exists():
            st.info("No 2,000-trip ensemble results saved yet.")


# ==============================================================================
# TAB 3 · DATASET & CLEANING AUDIT (LAZY)
# ==============================================================================
with tab_data:
  if tab_data.open:
    clean_log = BASE_DIR / "data" / "cleaning_log.csv"
    with st.expander("📦 Dataset cleaning steps (45,584 → 40,482 valid orders)", expanded=True):
        if clean_log.exists():
            st.dataframe(read_csv(clean_log), width="stretch", hide_index=True)
        else:
            st.info("No cleaning log has been saved yet.")

    missing_csv = RESULT_DIR / "missing_data_heldout.csv"
    missing_png = RESULT_DIR / "missing_data_heldout.png"
    with st.expander("🧩 Missing-value handling study"):
        if missing_csv.exists():
            st.dataframe(read_csv(missing_csv), width="stretch", hide_index=True)
            if missing_png.exists():
                st.image(str(missing_png), width="stretch")
        else:
            st.info("Held-out missing-data comparison has not been generated yet (run `missing_data_study.py` with the raw CSV).")
        historical_missing = RESULT_DIR / "missing_data_comparison.csv"
        if historical_missing.exists():
            st.markdown("**Historical in-sample comparison**")
            st.dataframe(read_csv(historical_missing), width="stretch", hide_index=True)

    exploration_images = sorted(EXPLORATION_DIR.glob("*.png")) if EXPLORATION_DIR.exists() else []
    with st.expander("📈 Exploratory data charts"):
        if exploration_images:
            cols = st.columns(3)
            for idx, path in enumerate(exploration_images):
                cols[idx % 3].image(str(path), caption=path.stem.replace("_", " "), width="stretch")
        else:
            st.info("No exploration charts have been saved yet.")
