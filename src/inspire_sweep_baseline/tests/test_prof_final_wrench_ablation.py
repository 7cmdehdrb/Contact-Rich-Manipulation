"""Removing F/T policy inputs must preserve the exact physical reward history."""
import importlib
from types import SimpleNamespace as NS

import torch


def test_unobserved_wrench_matches_observed_reward_and_partial_reset(load_mdp, monkeypatch):
    rewards = importlib.import_module('_baseline_cpu_pkg.mdp.reward_functions.contact_sweep_clutter_fusion')
    observations = importlib.import_module('_baseline_cpu_pkg.mdp.observation_functions.contact_sweep_clutter')

    class Reader:
        def __init__(self, cfg, env):
            self.resets = []

        def __call__(self, env):
            return env.sample.clone()

        def reset(self, ids=None):
            self.resets.append(ids)

    monkeypatch.setattr(observations, 'PureWristWrench', Reader)
    observed = NS(device='cpu', num_envs=3, common_step_counter=0, _sim_step_counter=0,
                  sensor_data_fresh=torch.ones(3, dtype=torch.bool), sample=torch.zeros(3, 6))
    unobserved = NS(**vars(observed))
    observed.observation_manager = NS(cfg=NS(policy=NS(wrist_wrench=NS(func=Reader(None, None), params={}))))
    unobserved.observation_manager = NS(cfg=NS(policy=NS(wrist_wrench=None)))
    penalties = [rewards.WrenchMagnitudeChangePenalty(NS(params={}), env) for env in (observed, unobserved)]
    parameters = dict(free_force_change=5., free_moment_change=.3, max_positive_fraction=None)
    for step, magnitude in enumerate((0., 5., 8., 20., -20., 0.)):
        for env in (observed, unobserved):
            env.common_step_counter = step
            env._sim_step_counter = step * 2
            env.sample[:] = torch.tensor([magnitude, 0., 0., 0., .05 * magnitude, 0.])
        expected, actual = [penalty(env, **parameters).clone() for penalty, env in zip(penalties, (observed, unobserved))]
        assert torch.equal(expected, actual)
        if step == 3:
            for penalty in penalties:
                penalty.reset(torch.tensor([1]))
            expected, actual = [penalty(env, **parameters).clone() for penalty, env in zip(penalties, (observed, unobserved))]
            assert torch.equal(expected, actual)
            assert actual[1] == 0.
    assert unobserved.observation_manager.cfg.policy.wrist_wrench is None
    assert not hasattr(penalties[0], '_unobserved_wrench')
    assert len(penalties[1]._unobserved_wrench.resets) == 1
