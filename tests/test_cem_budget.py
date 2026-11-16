"""Deadline behavior and equivalence to the fixed-round CEM implementation."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import torch
import planning.cem as cem
from examples.cache_observation import tiny_world
from planning.objectives import create_objective_fn


class BudgetTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(3)
        self.wm = tiny_world(1)
        self.obs = {'visual': torch.randn(1, 1, 3, 16, 16),
                    'proprio': torch.randn(1, 1, 2)}
        self.goal = {k: torch.randn_like(v) for k, v in self.obs.items()}
        self.now = 0.
        original = self.wm.rollout_from_latent
        def rollout(*args, **kwargs):
            result = original(*args, **kwargs)
            self.now += .1
            return result
        self.wm.rollout_from_latent = rollout

    def planner(self, budget, rounds=100):
        return cem.CEMPlanner(horizon=5, topk=4, num_samples=16,
            var_scale=1, opt_steps=rounds, eval_every=1, wm=self.wm,
            action_dim=2, objective_fn=create_objective_fn(alpha=1, base=2, mode='last'),
            cache_obs=True, preprocessor=SimpleNamespace(transform_obs=lambda x: x),
            evaluator=None, wandb_run=SimpleNamespace(log=lambda *a: None),
            log_filename=None, time_budget_s=budget)

    def run_plan(self, planner):
        self.now = 0.
        torch.manual_seed(77)
        with patch.object(cem, 'time', SimpleNamespace(perf_counter=lambda: self.now)):
            return planner.plan(self.obs, self.goal)[0]

    def test_budget_stops_and_matches_same_fixed_rounds(self):
        p = self.planner(.35)
        actual = self.run_plan(p)
        self.assertEqual(p.budget_stats['rounds'], 3)
        self.assertEqual(p.budget_stats['candidates'], 48)
        self.assertEqual(p.budget_stats['predicted_chunks'], 240)
        self.assertEqual(p.budget_stats['overrun_s'], 0.)
        torch.testing.assert_close(actual, self.run_plan(self.planner(None, rounds=3)))

    def test_one_round_overrun_is_reported(self):
        p = self.planner(.01)
        self.run_plan(p)
        self.assertEqual(p.budget_stats['rounds'], 1)
        self.assertAlmostEqual(p.budget_stats['overrun_s'], .09)

    def test_stats_reset_and_round_cap_is_reported(self):
        p = self.planner(10., rounds=2)
        for _ in range(2):
            self.run_plan(p)
            self.assertEqual(len(p.budget_stats['trace']), 2)
            self.assertTrue(p.budget_stats['hit_round_cap'])

    def test_preprocessing_counts_toward_allowance(self):
        p = self.planner(.35)
        def transform(obs):
            self.now += .06
            return obs
        p.preprocessor = SimpleNamespace(transform_obs=transform)
        self.run_plan(p)
        self.assertAlmostEqual(p.budget_stats['preparation_s'], .12)
        self.assertEqual(p.budget_stats['rounds'], 2)
        self.assertAlmostEqual(p.budget_stats['elapsed_s'], .32)

    def test_unexpected_slow_round_reports_overrun(self):
        original = self.wm.rollout_from_latent
        calls = 0
        def slowdown(*args, **kwargs):
            nonlocal calls
            result = original(*args, **kwargs)
            calls += 1
            if calls == 2:
                self.now += .3
            return result
        self.wm.rollout_from_latent = slowdown
        p = self.planner(.35)
        self.run_plan(p)
        self.assertEqual(p.budget_stats['rounds'], 2)
        self.assertAlmostEqual(p.budget_stats['overrun_s'], .15)

    def test_invalid_budgets(self):
        for budget in [0., -1., float('inf'), float('nan')]:
            with self.assertRaises(ValueError):
                self.planner(budget)


if __name__ == '__main__':
    unittest.main()
