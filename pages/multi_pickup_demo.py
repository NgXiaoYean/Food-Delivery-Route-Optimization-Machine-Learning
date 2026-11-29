"""Deterministic restaurant pickup route for the several-delivery demo.

The trained multi-order model begins after pickup. This helper plans pickup legs
outside that model, using the simulator's same traffic and travel-time rules.
"""

import heapq

from env import MINUTES_PER_STEP
from env_multi import MOVES


def plan_pickup_leg(env, restaurant_a, restaurant_b):
    """Return the fastest simulated grid path and its cost, without moving env."""
    start, end = tuple(restaurant_a), tuple(restaurant_b)
    if start == end or not all(0 <= x < env.n for cell in (start, end) for x in cell):
        raise ValueError("Restaurant A and B need different grid squares inside the map.")

    rules = env.rules
    base_minutes = MINUTES_PER_STEP * (
        1 + rules["m_traffic"] * env.traffic + rules["m_weather"] * env.weather
    )
    base_cost = 1 + rules["c_traffic"] * env.traffic + rules["c_weather"] * env.weather
    best = {start: 0.0}
    previous = {}
    queue = [(0.0, start)]
    while queue:
        elapsed, cell = heapq.heappop(queue)
        if elapsed > best[cell]:
            continue
        if cell == end:
            break
        for dr, dc in MOVES:
            neighbour = (cell[0] + dr, cell[1] + dc)
            if not all(0 <= x < env.n for x in neighbour):
                continue
            minutes = base_minutes * (rules["hot_minutes"] if env.hotspots[neighbour] else 1)
            arrival = elapsed + minutes
            if arrival < best.get(neighbour, float("inf")):
                best[neighbour] = arrival
                previous[neighbour] = cell
                heapq.heappush(queue, (arrival, neighbour))

    path = [end]
    while path[-1] != start:
        path.append(previous[path[-1]])
    path.reverse()
    congested = sum(bool(env.hotspots[cell]) for cell in path[1:])
    reward = -(len(path) - 1) * base_cost - sum(
        rules["hot_extra"] + rules["hot_traffic"] * env.traffic
        for cell in path[1:] if env.hotspots[cell]
    )
    return {"a": start, "b": end, "path": path, "minutes": best[end],
            "steps": len(path) - 1, "hotspots": congested, "reward": reward}


def plan_pickup_route(env, restaurants):
    """Join consecutive pickup legs; arrivals are minutes since leaving A."""
    restaurants = [tuple(cell) for cell in restaurants]
    if not restaurants:
        raise ValueError("Choose at least one restaurant.")
    if len(set(restaurants)) != len(restaurants) or not all(
        0 <= x < env.n for cell in restaurants for x in cell
    ):
        raise ValueError("Restaurants need different grid squares inside the map.")
    route = {"restaurants": restaurants, "path": [restaurants[0]], "arrivals": [0.0],
             "minutes": 0.0, "steps": 0, "hotspots": 0, "reward": 0.0}
    for start, end in zip(restaurants, restaurants[1:]):
        leg = plan_pickup_leg(env, start, end)
        route["path"].extend(leg["path"][1:])
        for key in ("minutes", "steps", "hotspots", "reward"):
            route[key] += leg[key]
        route["arrivals"].append(route["minutes"])
    return route
