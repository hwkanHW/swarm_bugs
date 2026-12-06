"""Run with the project's Python: python -B tests/test_kill_rate_reward.py."""
import math
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from formation_ppo import hunter_rewards, kill_rate_shortfall_penalty, rolling_kill_rate


class KillRateRewardTests(unittest.TestCase):
    def test_shortfall_only_below_target_and_after_warmup(self):
        rates = torch.tensor([0., .4, 1., 2.]).repeat(8, 1).unsqueeze(-1)
        before = rates.clone()
        penalty = kill_rate_shortfall_penalty(rates, 1, 5, 1., 1.)
        self.assertEqual(torch.count_nonzero(penalty[:5]), 0)
        torch.testing.assert_close(penalty[5:, :, 0], torch.tensor([1., .6, 0., 0.]).repeat(3, 1))
        torch.testing.assert_close(rates, before)

    def test_physical_time_scaling_and_initial_grace(self):
        for hz in (1, 5, 10):
            rates = torch.full((10*hz, 2, 1), .5)
            penalty = kill_rate_shortfall_penalty(rates, hz, 5, 1., 2.)
            self.assertEqual(torch.count_nonzero(penalty[:5*hz]), 0)
            torch.testing.assert_close(penalty.sum(0), torch.full((2, 1), 5.))
            self.assertAlmostEqual(penalty[5*hz, 0, 0].item(), 1/hz, places=6)

    def test_rolling_window_and_independent_games(self):
        kills = torch.tensor([[[0.], [1.]]] * 10)
        rate = rolling_kill_rate(kills, 1, 5)
        penalty = kill_rate_shortfall_penalty(rate, 1, 5, 1., 1.)
        torch.testing.assert_close(penalty[5:, 0], torch.ones(5, 1))
        self.assertEqual(torch.count_nonzero(penalty[:, 1]), 0)
        # A fresh short episode has its own grace period.
        short = kill_rate_shortfall_penalty(rate[:3], 1, 5, 1., 1.)
        self.assertEqual(torch.count_nonzero(short), 0)

    def test_shared_deduction_keeps_other_reward_terms(self):
        kills = torch.tensor([[2.]])
        deaths = torch.tensor([[1., 0., 0.]])
        args = (kills, deaths, 15., .3, torch.tensor([[.5]]), 2.)
        kwargs = dict(combos=torch.tensor([[1.]]), combo_bonus=1.,
                      lost_upgrades=torch.tensor([[.5, 0., 0.]]), death_level_weight=1.,
                      kill_rate_bonus=torch.tensor([[.4]]))
        original = hunter_rewards(*args, **kwargs)
        changed = hunter_rewards(*args, **kwargs, kill_rate_penalty=torch.tensor([[.6]]))
        torch.testing.assert_close(changed, original-.6)

    def test_can_disable_with_zero_target_or_weight(self):
        rate = torch.zeros(10, 1, 1)
        for target, weight in ((0., 1.), (1., 0.)):
            self.assertEqual(torch.count_nonzero(kill_rate_shortfall_penalty(rate, 1, 5, target, weight)), 0)

    def test_reject_invalid_parameters(self):
        rate = torch.zeros(10, 1, 1)
        for bad in (-1., math.nan, math.inf, True):
            for target, weight in ((bad, 1.), (1., bad)):
                with self.assertRaises(ValueError):
                    kill_rate_shortfall_penalty(rate, 1, 5, target, weight)
        for hz, window in ((0, 5), (1, 0), (True, 5), (1, 1.5)):
            with self.assertRaises(ValueError):
                kill_rate_shortfall_penalty(rate, hz, window, 1., 1.)


if __name__ == '__main__':
    unittest.main()
