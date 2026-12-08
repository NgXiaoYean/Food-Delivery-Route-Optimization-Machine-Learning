"""Read-only, shared scenario evaluation, Q-value inspection, and policy field for the AI grid player."""

import heapq
import json
from pathlib import Path

import numpy as np
import pandas as pd

from env import DeliveryEnv, MINUTES_PER_STEP


ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "compare" / "checkpoints"
ACTION_NAMES = ("Up", "Down", "Left", "Right")
MOVES = ((-1, 0), (1, 0), (0, -1), (0, 1))


def catalog():
    path = ARTIFACTS / "catalog.json"
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def learning_history():
    path = ARTIFACTS / "learning.csv"
    return pd.read_csv(path) if path.is_file() else pd.DataFrame()


def validation_progress():
    path = ARTIFACTS / "validation_progress.csv"
    return pd.read_csv(path) if path.is_file() else pd.DataFrame()


def load_policy(model, stage):
    """Use the original inference interfaces, also exposing genuine per-action Q-values."""
    path = ARTIFACTS / stage["file"]
    if not path.is_file():
        raise FileNotFoundError(path)
    if model == "Q-Learning":
        from q_learning.q_learning_pipeline import TabularQLearningAgent, make_ql_policy
        agent = TabularQLearningAgent.load(path)
        act = make_ql_policy(agent)

        def q_values(env):
            return np.asarray(agent.q_table[agent.extract_state(env)], dtype=np.float32).copy()

        act.q_values = q_values
        return act

    import torch
    from compare.part_a_comparison import ComparableQNetwork
    from dqn.dqn_v3 import features_v3

    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("model") != model:
        raise ValueError(f"Checkpoint model mismatch: {path}")
    settings = checkpoint["settings"]
    net = ComparableQNetwork(
        hidden=int(settings["hidden"]),
        dueling=model in ("Dueling DQN", "D3QN"),
    )
    net.load_state_dict(checkpoint["state_dict"])
    net.eval()

    def q_values(env):
        with torch.no_grad():
            features = torch.from_numpy(features_v3(env._obs(), env)).unsqueeze(0)
            return net(features).squeeze(0).numpy().astype(np.float32)

    def q_values_batch(features_np):
        with torch.no_grad():
            return net(torch.from_numpy(features_np)).numpy().astype(np.float32)

    def act(env):
        return int(np.argmax(q_values(env)))

    act.q_values = q_values
    act.q_values_batch = q_values_batch
    return act


def _copy_scenario(orders, scenario):
    source = scenario["env"]
    env = DeliveryEnv(
        orders, grid_size=source.n, max_steps=source.max_steps, max_km=source.max_km
    )
    env.reset(seed=0)
    env.hotspots = source.hotspots.copy()
    for field in ("traffic", "weather", "multi", "benchmark_min"):
        setattr(env, field, getattr(source, field))
    env.pos = tuple(scenario["start"])
    env.dest = tuple(scenario["dest"])
    env.steps = 0
    env.elapsed_min = 0.0
    return env


def _neighbor_tags(env):
    """Label each of the 4 moves (Up/Down/Left/Right) as wall, jam, customer, or clear."""
    r, c = env.pos
    tags = []
    for dr, dc in MOVES:
        nr, nc = r + dr, c + dc
        if not (0 <= nr < env.n and 0 <= nc < env.n):
            tags.append("wall")
        elif (nr, nc) == env.dest:
            tags.append("customer")
        elif env.hotspots[nr, nc]:
            tags.append("jam")
        else:
            tags.append("clear")
    return tags


def _explain_move(before, dest, action, tags, new_pos, delivered, truncated):
    """Plain-English explanation of why the rider took this move."""
    if delivered:
        return "Reached the customer!"
    if truncated:
        return "Hit the 60-move limit before arriving."
    if new_pos == before:
        return f"Bumped the map edge going {ACTION_NAMES[action]}."
    old_dist = abs(before[0] - dest[0]) + abs(before[1] - dest[1])
    new_dist = abs(new_pos[0] - dest[0]) + abs(new_pos[1] - dest[1])
    if tags[action] == "jam":
        return f"Stepped into a traffic jam ({ACTION_NAMES[action]}) — 2× slower."
    # Check whether another closer direction was blocked by a traffic jam
    blocked_closer = []
    for a, (dr, dc) in enumerate(MOVES):
        if a == action or tags[a] != "jam":
            continue
        nr, nc = before[0] + dr, before[1] + dc
        if abs(nr - dest[0]) + abs(nc - dest[1]) < old_dist:
            blocked_closer.append(ACTION_NAMES[a])
    if blocked_closer:
        return f"Dodged traffic jam ({', '.join(blocked_closer)}) — turned {ACTION_NAMES[action]} instead."
    if new_dist < old_dist:
        return f"Clear block toward customer ({ACTION_NAMES[action]})."
    return f"Detoured {ACTION_NAMES[action]} around obstacles."


def compute_policy_field(policy, orders, scenario):
    """Return a 10x10 matrix of preferred action indices (0..3, -1 at destination) for the AI Brain overlay."""
    env = _copy_scenario(orders, scenario)
    n = env.n
    dest = tuple(env.dest)
    field = [[-1] * n for _ in range(n)]

    batch_fn = getattr(policy, "q_values_batch", None)
    if batch_fn is not None:
        from dqn.dqn_v3 import features_v3

        cells = [(r, c) for r in range(n) for c in range(n) if (r, c) != dest]
        feats = []
        for r, c in cells:
            env.pos = (r, c)
            feats.append(features_v3(env._obs(), env))
        qs = batch_fn(np.asarray(feats, dtype=np.float32))
        for (r, c), q in zip(cells, qs):
            field[r][c] = int(np.argmax(q))
        return field

    q_fn = getattr(policy, "q_values", None)
    for r in range(n):
        for c in range(n):
            if (r, c) == dest:
                continue
            env.pos = (r, c)
            env.steps = 0
            if q_fn is not None:
                qs = q_fn(env)
                field[r][c] = int(np.argmax(qs)) if float(np.ptp(qs)) > 1e-6 else -2
            else:
                field[r][c] = int(policy(env))
    return field


def replay(policy, orders, scenario, include_brain: bool = False):
    """Return the exact episode used by both the static grid and player.

    When include_brain=True, also attaches genuine per-step Q-values, neighbor tags,
    plain-English move reasons, and the 10x10 policy arrow field.
    """
    env = _copy_scenario(orders, scenario)
    start, dest = tuple(env.pos), tuple(env.dest)
    q_fn = getattr(policy, "q_values", None) if include_brain else None
    points, moves = [list(start)], []
    total = 0.0
    hot_hits = 0
    while True:
        before = tuple(env.pos)
        old_distance = abs(before[0] - dest[0]) + abs(before[1] - dest[1])
        tags = _neighbor_tags(env) if include_brain else None
        qs = [round(float(v), 2) for v in q_fn(env)] if q_fn is not None else None
        action = int(policy(env))
        if action not in range(4):
            raise ValueError(f"Invalid routing action: {action}")
        _, reward, terminal, truncated, info = env.step(action)
        total += reward
        if env.hotspots[env.pos]:
            hot_hits += 1
        new_distance = abs(env.pos[0] - dest[0]) + abs(env.pos[1] - dest[1])
        feedback = (
            "Delivered" if info["delivered"] else "Time limit" if truncated else
            "Map edge" if env.pos == before else
            "Traffic jam" if env.hotspots[env.pos] else
            "Closer to customer" if new_distance < old_distance else "Moved away"
        )
        move_entry = {
            "action": ACTION_NAMES[action],
            "action_idx": action,
            "reward": round(reward, 2),
            "total": round(total, 2),
            "feedback": feedback,
            "minutes": round(info["elapsed_min"], 1),
            "hit_jam": bool(env.hotspots[env.pos]),
            "jams_so_far": hot_hits,
        }
        if include_brain:
            move_entry["neighbors"] = tags
            move_entry["why"] = _explain_move(
                before, dest, action, tags, tuple(env.pos),
                bool(info["delivered"]), bool(truncated),
            )
            if qs is not None:
                move_entry["q_values"] = qs
        moves.append(move_entry)
        points.append(list(env.pos))
        if terminal or truncated:
            break
    minimum = abs(start[0] - dest[0]) + abs(start[1] - dest[1])
    delivered = bool(info["delivered"])
    result = {
        "start": list(start),
        "dest": list(dest),
        "points": points,
        "moves": moves,
        "hotspots": np.argwhere(env.hotspots).tolist(),
        "traffic": env.traffic,
        "weather": env.weather,
        "min_steps": minimum,
        "steps": info["steps"],
        "minutes": round(info["elapsed_min"], 1),
        "reward": round(total, 2),
        "delivered": delivered,
        "hotspot_hits": hot_hits,
        "efficiency_pct": round(100 * minimum / max(1, info["steps"]), 1) if delivered else 0.0,
    }
    if include_brain and policy is not random_baseline_policy:
        result["policy_field"] = compute_policy_field(policy, orders, scenario)
    return result


def shortest_distance_policy(env):
    """Greedy straight-line route: row first then column, ignoring traffic jams."""
    r, c = env.pos
    dr, dc = env.dest
    if r != dr:
        return 1 if dr > r else 0
    return 3 if dc > c else 2


def random_baseline_policy(env):
    """Random sanity-check baseline using the environment's seeded RNG."""
    return int(env.rng.integers(4))


def fastest_time_policy(env):
    """Dijkstra with the simulator's actual per-move minute formula."""
    base = MINUTES_PER_STEP * (1 + 0.25 * env.traffic + 0.15 * env.weather)
    dist = {env.pos: 0.0}
    first = {env.pos: None}
    heap = [(0.0, env.pos)]
    while heap:
        elapsed, cell = heapq.heappop(heap)
        if elapsed > dist[cell]:
            continue
        if cell == env.dest:
            return first[cell] if first[cell] is not None else 0
        for action, (dr, dc) in enumerate(MOVES):
            nr, nc = cell[0] + dr, cell[1] + dc
            if not (0 <= nr < env.n and 0 <= nc < env.n):
                continue
            cost = base * (2 if env.hotspots[nr, nc] else 1)
            new_cost = elapsed + cost
            if new_cost < dist.get((nr, nc), float("inf")):
                dist[(nr, nc)] = new_cost
                first[(nr, nc)] = action if first[cell] is None else first[cell]
                heapq.heappush(heap, (new_cost, (nr, nc)))
    return 0


def grid_svg(result):
    """Identical responsive 10x10 geometry for every planner card."""
    hot = {tuple(cell) for cell in result["hotspots"]}
    cells = []
    for r in range(10):
        for c in range(10):
            x, y = c * 24, r * 24
            cells.append(
                f'<rect x="{x}" y="{y}" width="24" height="24" '
                f'fill="{"#fee2e2" if (r, c) in hot else "#f8fafc"}" stroke="#dce3ed"/>'
            )
            if (r, c) in hot:
                cells.append(
                    f'<text x="{x + 12}" y="{y + 17}" text-anchor="middle" '
                    'fill="#ef4444" font-size="15">×</text>'
                )
    polyline = " ".join(f"{p[1] * 24 + 12},{p[0] * 24 + 12}" for p in result["points"])
    cells.append(
        f'<polyline points="{polyline}" fill="none" stroke="#2563eb" '
        'stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>'
    )
    for point, color, label in ((result["start"], "#15803d", "R"),
                                (result["dest"], "#1d4ed8", "C")):
        x, y = point[1] * 24 + 12, point[0] * 24 + 12
        cells.append(f'<circle cx="{x}" cy="{y}" r="10" fill="{color}"/>')
        cells.append(
            f'<text x="{x}" y="{y + 4}" text-anchor="middle" fill="white" '
            f'font-size="10" font-weight="700">{label}</text>'
        )
    return (
        '<svg viewBox="0 0 240 240" role="img" aria-label="Delivery route grid" '
        'style="display:block;width:100%;max-width:260px;height:auto;margin:0 auto">'
        + "".join(cells) + "</svg>"
    )
