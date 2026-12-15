"""Exercise the real schedule functions without starting Isaac Sim."""

import importlib
import sys
from types import SimpleNamespace

import pytest


def test_after_final_final_curriculum(load_mdp, monkeypatch):
    monkeypatch.setattr(sys.modules['isaaclab.managers'], 'CurriculumTermCfg', SimpleNamespace, raising=False)
    module = importlib.import_module('_baseline_cpu_pkg.mdp.curricula.after_final_final')
    terms = module.after_final_final_curriculum()
    limits = {
        'action_rate': (-.005, -.03),
        'obstacle_contact': (-.012, -.12),
        'obstacle_displacement': (-.15, -1.5),
    }
    assert set(terms) == {name + '_weight' for name in limits} | {'forbidden_radius_scale'}
    live = {name: SimpleNamespace(weight=final) for name, (_, final) in limits.items()}
    manager = SimpleNamespace(get_term_cfg=live.__getitem__, set_term_cfg=live.__setitem__)
    env = SimpleNamespace(reward_manager=manager, _fast_layout=SimpleNamespace())
    milestones = range(5_000, 20_001, 2_500)
    # Cover partial resets, repeated calls and checkpoint jumps in both directions.
    boundaries = [step + delta for step in milestones for delta in (-1, 0, 1)]
    for iteration in (0, 2_500, *boundaries, 30_000, 7_500, 0, 20_000):
        env.learning_iteration = iteration
        fraction = sum(iteration >= step for step in milestones) / 7
        for ids in (None, [1, 4]):
            logged = {name: term.func(env, ids, **term.params) for name, term in terms.items()}
            for name, (initial, final) in limits.items():
                assert live[name].weight == pytest.approx(initial + (final - initial) * fraction)
                assert logged[name + '_weight'] == live[name].weight
            assert env._fast_layout.forbidden_scale == pytest.approx(2. - 1.5 * fraction)
            assert logged['forbidden_radius_scale'] == env._fast_layout.forbidden_scale
