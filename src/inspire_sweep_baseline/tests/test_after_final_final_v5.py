"""CPU coverage of the shared v5 pool and the v4 shape IDs used by tilt checks."""
import ast
import importlib
import math
from pathlib import Path
import random
import re
import sys
from types import SimpleNamespace as NS
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch


def test_v5_reaching_has_no_pull_override(load_mdp, monkeypatch):
    # Keep the real term definitions and reward functions, without starting Kit.
    monkeypatch.setattr(sys.modules['isaaclab.managers'], 'RewardTermCfg', NS, raising=False)
    monkeypatch.setitem(sys.modules, '_baseline_cpu_pkg.mdp.rewards.prof_final_goal_spawn',
                        NS(ProfFinalGoalSpawnV7RewardsCfg=object))
    rewards = importlib.import_module('_baseline_cpu_pkg.mdp.rewards.after_final_final')
    base = rewards.AfterFinalFinalV4TiltRateRewardsCfg
    v5 = rewards.AfterFinalFinalV5RewardsCfg
    assert v5.finger_reaching is None and base.finger_reaching.weight == 15.
    assert v5.target_tilt_rate is base.target_tilt_rate and v5.object_tilt is base.object_tilt
    delta = torch.tensor([.01, .01, -.01, -.01])
    env = NS(step_dt=.02, _pull_episode=torch.tensor([False, True, True, False]),
             _stabilize_state=NS(reach_delta=delta))
    def payout(term):
        return term.func(env, **getattr(term, 'params', {})) * term.weight * env.step_dt

    torch.testing.assert_close(payout(v5.reaching), 9.8 * delta)
    torch.testing.assert_close(payout(base.reaching), torch.tensor([.098, .049, -.049, -.098]))


@pytest.fixture
def assets(monkeypatch):
    # Execute the real profiles and slot spawners without loading Kit or USD.
    usd = MagicMock()
    usd.MassAPI.return_value = None
    monkeypatch.setitem(sys.modules, 'carb', usd)
    metadata = {}
    parents = ['/World/envs/env_0', '/World/envs/env_7']
    sim = NS(get_current_stage=lambda: usd, find_matching_prim_paths=lambda _: parents)
    mod = NS(math=math, re=re, random=random.Random(42), sim=sim,
             UsdGeom=usd, Gf=usd, UsdShade=usd, UsdPhysics=usd, Sdf=usd)
    for filename, functions in (
        ('final_spawners.py', {'_widen_foot'}),
        ('revision_spawners.py', {'spawn_revision_objects', 'spawn_v4_objects', 'spawn_v5_objects'}),
    ):
        path = Path(__file__).parents[1] / 'inspire_sweep_baseline/assets' / filename
        tree = ast.parse(path.read_text(encoding='utf-8'))
        tree.body = [node for node in tree.body if
                     (isinstance(node, ast.Assign) and node.targets[0].id in {
                         '_TUMBLER', '_OVAL_BOTTLE', 'V4_PROFILES', 'REVISION_OBJECT_KINDS',
                         'V1_OBJECT_KINDS', 'V4_OBJECT_KINDS', 'V5_OBJECT_KINDS', '_V5_KIND_IDS'})
                     or (isinstance(node, ast.FunctionDef) and node.name in functions)]
        exec(compile(tree, str(path), 'exec'), vars(mod))

    def prototypes(stage, cfg, kinds):
        # Encode the shape identity in the mock bounds to detect incorrect indexing.
        bounds = np.array([mod.V4_OBJECT_KINDS.index(name) + 1 for name in kinds])
        return dict(roots=usd, metadata=metadata, bounds=bounds)

    def spawn(factory, slot, override=None):
        cfg = NS(kind_override=override, scale_range=(1.25, 1.25))
        factory('/World/envs/env_.*/' + slot, cfg)
        return [metadata[f'{parent}/{slot}'] for parent in parents]

    mod._prototypes = prototypes
    mod.spawn = spawn
    return mod


def test_v5_random_targets_and_obstacle_rotation(assets):
    expected = (*range(8), 10, 11, 12, 13)
    assert len(assets.V5_OBJECT_KINDS) == 12
    assert tuple(assets.V4_OBJECT_KINDS[i] for i in expected) == assets.V5_OBJECT_KINDS
    # Cover every random index once without relying on a fortunate draw.
    draws = iter(range(12))
    assets.random.randrange = lambda stop: range(stop)[next(draws)]
    targets = [row[0] for _ in range(6) for row in assets.spawn(assets.spawn_v5_objects, 'mass_cylinder')]
    assert tuple(targets) == expected
    assets.random = random.Random(42)
    slots = [assets.spawn(assets.spawn_v5_objects, f'obstacle_{i}') for i in range(16)]
    for row, env_id in enumerate((0, 7)):
        assert [s[row][0] for s in slots] == [expected[(env_id + i) % 12] for i in range(16)]


@pytest.mark.parametrize('slot', ['mass_cylinder', 'obstacle_0'])
def test_v5_named_shapes_have_matching_bounds_and_reject_hard(assets, slot):
    for name in assets.V5_OBJECT_KINDS:
        kind = assets.V4_OBJECT_KINDS.index(name)
        values = assets.spawn(assets.spawn_v5_objects, slot, name)
        assert values == [(kind, 1.25, 1.25 * (kind + 1))] * 2
    for hard in ('tumbler', 'oval_bottle'):
        with pytest.raises(ValueError):
            assets.spawn(assets.spawn_v5_objects, slot, hard)


def test_v4_still_has_fourteen_targets_and_ten_obstacle_kinds(assets):
    assert len(assets.V4_OBJECT_KINDS) == 14
    for i, name in enumerate(assets.V4_OBJECT_KINDS):
        assert assets.spawn(assets.spawn_v4_objects, 'mass_cylinder', name)[0][0] == i
    slots = [assets.spawn(assets.spawn_v4_objects, f'obstacle_{i}') for i in range(16)]
    assert [s[0][0] for s in slots] == [i % 10 for i in range(16)]
    with pytest.raises(ValueError):
        assets.spawn(assets.spawn_v4_objects, 'obstacle_0', 'tumbler_easy')
