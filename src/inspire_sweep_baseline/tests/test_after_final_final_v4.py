"""Bottom-frame motion, profile indexing and target-only penalties in Final-Final-v4."""
import ast
import importlib
import math
from pathlib import Path
import sys
from types import SimpleNamespace as NS

import numpy as np
import torch


def mdp(name):
    return importlib.import_module('_baseline_cpu_pkg.mdp.' + name)


def test_capacity_retry_preserves_truncation_and_parent(load_mdp, monkeypatch):
    observer = mdp('common.prof_final_spawn_observer')
    status = torch.arange(4, dtype=torch.int32)
    monkeypatch.setattr(observer, 'observe_goal_spawn_volume_batch',
                        lambda *args: (None, None, None, None, status))
    assert observer.observe_retryable_volume_batch(None, None)[-1].tolist() == [0, 1, 2, 1]
    assert status.tolist() == [0, 1, 2, 3]


def test_all_targets_straight_motion_and_partial_reset(load_mdp):
    mod = mdp('common.prof_revision_state')
    old = mod.AfterFinalFinalMotionState(14, 'cpu', .06, 2.)
    new = mod.BottomMotionState(14, 'cpu', .06, 2.)
    c = torch.zeros(14, 3)
    c[:, 2] = torch.linspace(.04, .13, 14)
    goal = c.clone()
    goal[:, 0] = .1
    hand = torch.zeros_like(c)
    valid = torch.ones(14, dtype=torch.bool)
    for state in (old, new):
        state.reset(slice(None), c, goal, hand, .1)
    for x in (.001, .01, .03, .058, .06, .058, .080):
        c[:, 0] = x
        new.bottom_xy = c[:, :2].clone()
        for state in (old, new):
            state.finish(c, goal, c, valid, valid, hand, .1)
        for key in ('precision_positive', 'precision_retreat', 'alignment', 'distance', 'reach_delta'):
            assert torch.equal(getattr(old, key), getattr(new, key))
    for dx in (.012, -.015, .02):
        c[:, 0] = .080 + dx
        new.finish(c, goal, c, valid, valid, hand, .1)
        assert not new.precision_positive.any() and not new.precision_retreat.any()
        torch.testing.assert_close(new.distance, (goal[:, :2]-c[:, :2]).norm(dim=1))
    before = new.history.clone()
    new.reset([0], c[:1], goal[:1], hand[:1], .1)
    assert torch.equal(new.history[:, 1:], before[:, 1:])
    assert torch.equal(new.history[:, 0], c[0, :2].expand(4, -1))


def test_target_cost_uses_same_cap_and_leaves_obstacles_alone(load_mdp, monkeypatch):
    module = mdp('reward_functions.after_final_final')
    common = mdp('common.contact_sweep_clutter')
    theta = torch.deg2rad(torch.tensor([0., 3., 5., 8., 10., 15., 60.]))
    angles = torch.stack((theta, theta, theta), dim=1)
    monkeypatch.setattr(common, 'all_object_tilt_angles', lambda env: angles)
    env = NS(_active_object_mask=torch.tensor([[True, True, False]]).repeat(len(theta), 1),
             _tilt_profiles=torch.ones_like(theta, dtype=torch.bool))
    args = (math.radians(5), .9, math.radians(3), math.radians(15), .2)
    old = ((theta-args[0])/(.9-args[0])).clamp(0, 1).square()
    result = module.early_target_tilt(env, *args)
    torch.testing.assert_close(.6*(result-old), torch.tensor(
        [0., 0., .003333, .023237, .047280, .142136, .6]), atol=1e-6, rtol=0.)
    env._tilt_profiles.zero_()
    torch.testing.assert_close(module.early_target_tilt(env, *args), 2*old)


def test_rate_excludes_yaw_spin_and_recovery(load_mdp):
    cost = mdp('reward_functions.after_final_final').increasing_tilt_rate
    n = torch.tensor([[0., 0., 1.]]).repeat(8, 1)
    u = torch.tensor([[.6, 0., .8]]).repeat(8, 1)
    u[-1] = n[-1]
    w = torch.tensor([[0., 0., 12.], [6., 0., 8.], [0., -8., 0.], [0., 1.5, 0.],
                      [0., 2.25, 0.], [0., 3., 0.], [0., 7., 0.], [0., 3., 0.]])
    expected = torch.tensor([0., 0., 0., 0., .25, 1., 1., 0.])
    for axes in ([0, 1, 2], [1, 2, 0]):
        torch.testing.assert_close(cost(n[:, axes], u[:, axes], w[:, axes], 1.5, 3.), expected)


def test_v4_foot_and_packed_minima(load_mdp, monkeypatch):
    path = Path(__file__).parents[1] / 'inspire_sweep_baseline/assets/final_spawners.py'
    tree = ast.parse(path.read_text(encoding='utf-8'))
    tree.body = [node for node in tree.body if
                 (isinstance(node, ast.Assign) and node.targets[0].id in
                  ('_TUMBLER', '_OVAL_BOTTLE', 'PROFILE_RING_SIDES', 'V4_PROFILES'))
                 or (isinstance(node, ast.FunctionDef) and node.name in
                     ('_widen_foot', '_elliptical_mesh', 'shelf_object_meshes'))]
    assets = NS(math=math)
    exec(compile(tree, str(path), 'exec'), vars(assets))
    names = (*range(8), *assets.V4_PROFILES)
    monkeypatch.setitem(sys.modules, '_baseline_cpu_pkg.assets.final_spawners', assets)
    monkeypatch.setitem(sys.modules, '_baseline_cpu_pkg.assets.revision_spawners', NS(V4_OBJECT_KINDS=names))
    term = mdp('termination_functions.prof_revision')
    env = NS(_revision_object_kinds=np.tile(np.arange(14), (3, 1)), device='cpu',
             _final_object_scales=np.repeat([[.9], [1.], [1.5]], 14, axis=1),
             _revision_bounds_t=torch.zeros(1, dtype=torch.double))
    (rows, cols, rings), = term._v4_profile_slots(env)
    assert rows.numel() == 18
    up = torch.randn(18, 3, dtype=torch.double, generator=torch.Generator().manual_seed(14))
    up /= up.norm(dim=1, keepdim=True)
    actual = term._ring_bottom(up, rings, 96)
    for col, diameter in enumerate((38, 26, 54, 46, 38, 32), 8):
        profile = assets.V4_PROFILES[names[col]]
        assert profile[0][2] == diameter and profile[-1][0] == 120
        parts = assets.shelf_object_meshes(names[col])
        assert len(parts) == (2 if names[col].startswith('oval') else 1)
        points = torch.tensor([p for mesh in parts for p in mesh[0]], dtype=torch.double)
        expected = (up[cols == col] @ points.T).amin(1)*torch.tensor([.9, 1., 1.5], dtype=torch.double)
        torch.testing.assert_close(actual[cols == col], expected)
