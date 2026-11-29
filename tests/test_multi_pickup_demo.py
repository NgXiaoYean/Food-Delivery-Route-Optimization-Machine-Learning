"""Checks for selectable restaurant counts; trained model rules are unchanged."""

import unittest

import pandas as pd

from env_multi import MultiDeliveryEnv
from pages.multi_pickup_demo import plan_pickup_route
from pages.multi_trip_setup import prepare_trip


class MultiPickupDemoTests(unittest.TestCase):
    def setUp(self):
        orders = pd.DataFrame([
            {"traffic": 0, "weather": 0, "multi": 1, "time_taken": 45, "distance_km": 2},
            {"traffic": 0, "weather": 0, "multi": 1, "time_taken": 55, "distance_km": 4},
            {"traffic": 0, "weather": 0, "multi": 1, "time_taken": 65, "distance_km": 3},
        ])
        self.env = MultiDeliveryEnv(orders, max_km=10, hotspot_frac=0)

    def test_custom_pickup_precedes_two_deliveries(self):
        setup = {"mode": "custom", "start": (4, 6),
                 "destinations": [(2, 6), (7, 3)], "deadlines": [45, 55],
                 "traffic": 0, "weather": 0,
                 "pickup": {"restaurants": [(4, 3), (4, 6)]}}
        prepare_trip(self.env, 7, setup)
        leg = plan_pickup_route(self.env, [(4, 3), (4, 6)])
        self.assertEqual(self.env.pos, (4, 6))
        self.assertEqual(self.env.k, 2)
        self.assertEqual((leg["path"][0], leg["path"][-1], leg["steps"]),
                         ((4, 3), (4, 6), 3))
        self.assertEqual(leg["minutes"], 3 * 2.0)

    def test_dataset_distance_starts_from_each_restaurant(self):
        a, b = (2, 2), (6, 6)
        prepare_trip(self.env, 7, {"mode": "dataset", "order_indices": [0, 1],
                                   "pickup": {"restaurants": [a, b]}})
        self.assertEqual(self.env.pos, b)
        self.assertEqual([sum(abs(x - y) for x, y in zip(rest, dest))
                          for rest, dest in zip((a, b), self.env.dests)], [4, 7])
        self.assertTrue(all(dest not in (a, b) for dest in self.env.dests))

    def test_restaurants_must_be_distinct(self):
        with self.assertRaisesRegex(ValueError, "different grid squares"):
            prepare_trip(self.env, 7, {"mode": "dataset", "order_indices": [0, 1],
                                       "pickup": {"restaurants": [(4, 3), (4, 3)]}})

    def test_three_restaurants_for_three_customers(self):
        restaurants = [(2, 2), (4, 4), (6, 6)]
        prepare_trip(self.env, 7, {"mode": "dataset", "order_indices": [0, 1, 2],
                                   "pickup": {"restaurants": restaurants}})
        route = plan_pickup_route(self.env, restaurants)
        self.assertEqual(self.env.pos, restaurants[-1])
        self.assertEqual(self.env.k, 3)
        self.assertEqual(route["arrivals"], [0.0, 8.0, 16.0])
        self.assertEqual((route["path"][0], route["path"][-1]),
                         (restaurants[0], restaurants[-1]))
        self.assertTrue(all(dest not in restaurants for dest in self.env.dests))

    def test_one_restaurant_has_no_pickup_travel(self):
        setup = {"mode": "custom", "start": (4, 4),
                 "destinations": [(2, 6), (7, 3)], "deadlines": [45, 55],
                 "traffic": 0, "weather": 0, "pickup": {"restaurants": [(4, 4)]}}
        prepare_trip(self.env, 7, setup)
        route = plan_pickup_route(self.env, [(4, 4)])
        self.assertEqual(route["arrivals"], [0.0])
        self.assertEqual((route["steps"], route["minutes"], route["reward"]),
                         (0, 0.0, 0.0))

    def test_one_restaurant_dataset_keeps_seeded_start(self):
        self.env.reset(seed=7)
        original_start = self.env.pos
        prepare_trip(self.env, 7, {"mode": "dataset", "order_indices": [0, 1],
                                   "pickup": {"restaurants": []}})
        self.assertEqual(self.env.pos, original_start)
        self.assertEqual(plan_pickup_route(self.env, [self.env.pos])["minutes"], 0.0)

    def test_two_restaurants_can_serve_three_customers(self):
        restaurants = [(2, 2), (6, 6)]
        prepare_trip(self.env, 7, {"mode": "dataset", "order_indices": [0, 1, 2],
                                   "pickup": {"restaurants": restaurants}})
        self.assertEqual(self.env.pos, restaurants[-1])
        self.assertEqual(self.env.k, 3)
        self.assertTrue(all(dest not in restaurants for dest in self.env.dests))
        self.assertEqual(
            abs(self.env.dests[2][0] - restaurants[1][0])
            + abs(self.env.dests[2][1] - restaurants[1][1]),
            self.env._target_cells(3),
        )


if __name__ == "__main__":
    unittest.main()
