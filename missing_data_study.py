"""
Part B (Requirement 1): Missing & Unclear Data Handling Strategy Comparison
===========================================================================
Assignment Specification (Part B.1):
  "Try different ways of handling missing or unclear information, such as filling
   in gaps with estimated values, using common patterns in the data, or removing
   incomplete entries."

Compares three missing-data strategies on `data/zomato_dataset.csv`:
  1. Strategy A — Listwise Removal: Drop rows missing traffic, weather, or multiple_deliveries.
  2. Strategy B — Global Statistical Imputation: Fill numeric gaps with median and categorical with mode.
  3. Strategy C — Domain Pattern Imputation: Fill missing traffic using Hour-of-Day + City rush-hour
                  patterns, weather by City mode, and numeric fields by City median.

Fits imputers and duration regressions on training rows only. Evaluates all
strategies on the same complete held-out rows; reports test coverage separately.
Outputs missing_data_heldout.* without replacing historical in-sample results.

Run:  python missing_data_study.py
"""
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from env import TRAFFIC_MAP, WEATHER_MAP, haversine_km

BASE_DIR = Path(__file__).resolve().parent
RAW_PATH = BASE_DIR / "data" / "zomato_dataset.csv"
OUT_DIR = BASE_DIR / "result"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def base_clean_coordinates(df: pd.DataFrame) -> pd.DataFrame:
    """Standardize strings, extract numeric Time_taken, and validate GPS coordinates."""
    df = df.copy()
    for c in df.select_dtypes(include=["object", "string"]).columns:
        df[c] = df[c].astype(str).str.strip().replace(r"(?i)^(conditions )?nan$", np.nan, regex=True)

    tt_col = next(c for c in df.columns if c.lower().replace(" ", "").startswith("time_taken"))
    df["time_taken"] = pd.to_numeric(df[tt_col].astype(str).str.extract(r"(\d+)")[0], errors="coerce")
    df = df.dropna(subset=["time_taken"]).drop_duplicates()

    coords = ["Restaurant_latitude", "Restaurant_longitude",
              "Delivery_location_latitude", "Delivery_location_longitude"]
    for c in coords:
        df[c] = pd.to_numeric(df[c], errors="coerce").abs()
    df = df[(df[coords] > 1.0).all(axis=1)]
    df["distance_km"] = haversine_km(df[coords[0]], df[coords[1]], df[coords[2]], df[coords[3]])
    df = df[df["distance_km"] < 50.0]

    df["weather_clean"] = df["Weather_conditions"].dropna().astype(str).str.split().str[-1]
    df["multi_num"] = pd.to_numeric(df["multiple_deliveries"], errors="coerce")
    df["age_num"] = pd.to_numeric(df["Delivery_person_Age"], errors="coerce")
    df["rating_num"] = pd.to_numeric(df["Delivery_person_Ratings"], errors="coerce")
    df.loc[df["rating_num"] > 5.0, "rating_num"] = np.nan

    # Extract order hour for pattern-based traffic imputation
    if "Time_Orderd" in df.columns:
        df["order_hour"] = pd.to_numeric(df["Time_Orderd"].astype(str).str.split(":").str[0], errors="coerce")
    else:
        df["order_hour"] = 18.0
    return df


FEATURES = ["distance_km", "traffic_num", "weather_num", "multi_num", "age_num", "rating_num"]
NUMERIC = ["multi_num", "age_num", "rating_num"]


def _mode(series):
    values = series.dropna().mode()
    if values.empty:
        raise ValueError(f"Training column {series.name} has no usable values")
    return values.iloc[0]


def _prepare_groups(frame):
    out = frame.copy()
    out["city_grp"] = out["City"].fillna("Unknown") if "City" in out else "All"
    out["hour_bucket"] = pd.cut(out["order_hour"].fillna(19),
        bins=[-1, 11, 16, 21, 25], labels=["Morning", "Afternoon", "EveningRush", "LateNight"])
    return out


def transform_strategy(frame, training, strategy):
    """Fit replacement statistics on training rows only, then transform frame.

    Unseen city/hour/traffic groups fall back to training-wide statistics.
    The removal strategy deliberately cannot predict incomplete records.
    """
    if strategy not in ("remove", "global", "pattern"):
        raise ValueError(f"Unknown strategy: {strategy}")
    out, fit = _prepare_groups(frame), _prepare_groups(training)
    if strategy != "remove":
        for column in ["Road_traffic_density", "weather_clean"]:
            fallback = _mode(fit[column])
            if strategy == "pattern":
                groups = ["city_grp", "hour_bucket"] if column == "Road_traffic_density" else ["city_grp"]
                stats = fit.groupby(groups, observed=True)[column].agg(
                    lambda values: values.mode().iloc[0] if not values.mode().empty else fallback)
                keys = pd.MultiIndex.from_frame(out[groups]) if len(groups) > 1 else out[groups[0]]
                replacements = pd.Series(stats.reindex(keys).to_numpy(), index=out.index)
                out[column] = out[column].fillna(replacements)
            out[column] = out[column].fillna(fallback)
        for column in NUMERIC:
            fallback = fit[column].median()
            if not np.isfinite(fallback):
                raise ValueError(f"Training column {column} has no usable values")
            if strategy == "pattern" and column == "multi_num":
                stats = fit.groupby("Road_traffic_density", observed=True)[column].median()
                out[column] = out[column].fillna(out["Road_traffic_density"].map(stats))
            out[column] = out[column].fillna(fallback)
    out["traffic_num"] = out["Road_traffic_density"].map(TRAFFIC_MAP)
    out["weather_num"] = out["weather_clean"].map(WEATHER_MAP)
    return out.replace([np.inf, -np.inf], np.nan).dropna(subset=FEATURES + ["time_taken"])


def compare_strategies(clean, seed=42):
    """80/20 split before fitting; score all methods on identical complete test rows.

    Coverage is reported separately, since row deletion cannot serve incomplete
    cases. This duration-regression benchmark does not measure routing quality.
    """
    if len(clean) < 10 or not clean.index.is_unique:
        raise ValueError("Need at least ten uniquely indexed records")
    test = clean.sample(frac=0.2, random_state=seed)
    train = clean.drop(test.index)
    common_test = transform_strategy(test, train, "remove")
    if len(common_test) < 2:
        raise ValueError("Need at least two complete held-out rows for a shared comparison")
    rows, predictions = [], []
    labels = {"remove": "1. Remove Incomplete Rows", "global": "2. Global Median/Mode Fill",
              "pattern": "3. Rush-Hour Pattern Fill"}
    for strategy, label in labels.items():
        fitted = transform_strategy(train, train, strategy)
        available_test = transform_strategy(test, train, strategy)
        evaluated = available_test.loc[common_test.index]
        if len(fitted) < len(FEATURES) + 1:
            raise ValueError(f"Too few training rows for {label}")
        X = np.column_stack([np.ones(len(fitted)), fitted[FEATURES].to_numpy(dtype=float)])
        beta, _, _, _ = np.linalg.lstsq(X, fitted["time_taken"].to_numpy(dtype=float), rcond=None)
        test_X = np.column_stack([np.ones(len(evaluated)), evaluated[FEATURES].to_numpy(dtype=float)])
        predicted = test_X @ beta
        actual = evaluated["time_taken"].to_numpy(dtype=float)
        ss_total = float(np.sum((actual - actual.mean()) ** 2))
        rows.append(dict(strategy=label, train_rows=len(fitted),
            train_retention_pct=round(100 * len(fitted) / len(train), 2),
            test_coverage_pct=round(100 * len(available_test) / len(test), 2),
            common_test_rows=len(evaluated),
            test_R2=1 - float(np.sum((actual - predicted) ** 2)) / ss_total if ss_total else np.nan,
            test_MAE_min=float(np.mean(np.abs(actual - predicted)))))
        predictions.extend(dict(strategy=label, row_id=int(idx), actual=float(y), predicted=float(yhat))
                           for idx, y, yhat in zip(evaluated.index, actual, predicted))
    return pd.DataFrame(rows), pd.DataFrame(predictions), dict(
        protocol="heldout_common_complete_cases_v1", split_seed=seed,
        train_row_ids=[int(i) for i in train.index], test_row_ids=[int(i) for i in test.index],
        common_test_row_ids=[int(i) for i in common_test.index],
        limitation="Scores apply to complete held-out cases shared by all strategies; coverage is separate. Not routing-agent performance.")


def main():
    import json
    from dqn.experiments import dataset_hash
    if not RAW_PATH.exists():
        raise FileNotFoundError(f"Raw dataset missing at {RAW_PATH}; download it as described in README.md")
    clean = base_clean_coordinates(pd.read_csv(RAW_PATH))
    results, predictions, manifest = compare_strategies(clean)
    manifest["raw_sha256"] = dataset_hash(RAW_PATH)
    # Keep historical in-sample evidence unchanged and clearly separate.
    prefix = OUT_DIR / "missing_data_heldout"
    results.to_csv(prefix.with_suffix(".csv"), index=False)
    predictions.to_csv(OUT_DIR / "missing_data_heldout_predictions.csv", index=False)
    prefix.with_suffix(".json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(results.to_string(index=False))
    print(manifest["limitation"])
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].bar(results["strategy"], results["train_retention_pct"])
    axes[0].set_ylabel("Training rows retained (%)")
    axes[1].bar(results["strategy"], results["test_MAE_min"])
    axes[1].set_ylabel("MAE on shared held-out rows (minutes)")
    for ax in axes:
        ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(prefix.with_suffix(".png"), dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
