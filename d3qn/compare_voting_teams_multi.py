"""Compare five-model Dueling DQN and D3QN teams on identical multi-order trips.

Each team controls one rider. The five independently trained networks combine
their normalized action scores using the existing D3QN ensemble policy.

Run from the project root:
    python d3qn/compare_voting_teams_multi.py --episodes 500

The optional --episodes 2000 run matches the larger D3QN-only study.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import d3qn_multi as dm
from ensemble_multi import make_ensemble_policy
from env_multi import evaluate_multi


RESULT_DIR = Path(__file__).resolve().parent / "result_multi"
SCENARIOS = (
    ("normal test", "test_env"),
    ("new order mid-trip", "dynamic_env"),
    ("unseen hotspot map", "unseen_map_env"),
)


def load_team(paths, *, double):
    if len(paths) != 5:
        raise FileNotFoundError(f"Expected five saved models; found {len(paths)}: {paths}")
    nets = []
    for path in paths:
        net, config = dm.load_model(path)
        if config.get("dueling") is not True or config.get("double") is not double:
            raise ValueError(f"Unexpected model type in {path}")
        nets.append(net)
    return nets


def paired_interval(difference, rng, replicates=2000):
    indices = rng.integers(0, len(difference), size=(replicates, len(difference)))
    means = difference[indices].mean(axis=1)
    return float(np.mean(difference)), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=500, help="shared test trips per situation")
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be positive")

    torch.set_num_threads(1)
    paths = {
        "Dueling DQN voting team": [
            RESULT_DIR / "dueling_part_b" / f"dueling_tuned_seed{i}.pt" for i in range(5)
        ],
        "D3QN voting team": [RESULT_DIR / f"d3qn_multi_seed{i}.pt" for i in range(5)],
    }
    teams = {
        "Dueling DQN voting team": load_team(paths["Dueling DQN voting team"], double=False),
        "D3QN voting team": load_team(paths["D3QN voting team"], double=True),
    }
    context = dm.make_context(False)
    summaries = []
    paired = []
    rng = np.random.default_rng(0)

    for scenario, environment_name in SCENARIOS:
        episodes = {}
        for label, nets in teams.items():
            result, episode_rows = evaluate_multi(
                make_ensemble_policy(nets), context[environment_name], args.episodes,
                label, 0, return_episodes=True,
            )
            summaries.append({"scenario": scenario, "model": label, "test_trips": args.episodes,
                              **{key: value for key, value in result.items() if key != "agent"}})
            episodes[label] = episode_rows.sort_values("seed").reset_index(drop=True)
            print(f"{scenario}: {label}: completed {result['success_rate']:.1%}, "
                  f"orders on time {result['on_time_order_rate']:.1%}, "
                  f"completed-trip time {result['avg_trip_time_min']:.2f} min", flush=True)

        dueling = episodes["Dueling DQN voting team"]
        d3qn = episodes["D3QN voting team"]
        if not dueling["seed"].equals(d3qn["seed"]):
            raise ValueError("Teams were not evaluated on identical test-trip seeds")
        for metric in ("delivered_all", "reward", "steps", "late_min", "hotspot_steps"):
            difference = d3qn[metric].to_numpy() - dueling[metric].to_numpy()
            mean, low, high = paired_interval(difference, rng)
            paired.append({"scenario": scenario, "metric": metric,
                           "difference": "D3QN minus Dueling DQN", "mean": mean,
                           "ci95_low": low, "ci95_high": high})

    prefix = f"voting_teams_{args.episodes}"
    summary_path = RESULT_DIR / f"{prefix}_summary.csv"
    paired_path = RESULT_DIR / f"{prefix}_paired.csv"
    pd.DataFrame(summaries).to_csv(summary_path, index=False)
    pd.DataFrame(paired).to_csv(paired_path, index=False)
    print(f"Saved {summary_path.name} and {paired_path.name} in d3qn/result_multi", flush=True)


if __name__ == "__main__":
    main()
