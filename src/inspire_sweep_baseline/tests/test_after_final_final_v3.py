"""Final-Final-v3 schedule boundaries and mesh-backed fall predicates."""

import ast
import importlib
from pathlib import Path
import sys
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch


def test_v3_schedule_and_rewind(load_mdp, monkeypatch):
    monkeypatch.setattr(sys.modules['isaaclab.managers'], 'CurriculumTermCfg', NS, raising=False)
    cfg = importlib.import_module('_baseline_cpu_pkg.mdp.curricula.after_final_final')
    fn = importlib.import_module('_baseline_cpu_pkg.mdp.curriculum_functions.after_final_final')
    terms = cfg.v3_curriculum()
    assert list(terms) == ['forbidden_radius_scale', 'lateral_spawn_phase', 'pull_spawn_phase', 'push_spawn_phase']
    env = NS(_fast_layout=NS())
    x = (0, 5000, 9000, 13000, 17000, 23000, 27000, 31000)
    y = (2., 2., 1.75, 1.50, 1.35, 1.35, 1.20, 1.)
    for t in [k+i for k in (*x, 6000, 7000, 21000) for i in (-1, 0, 1)] + [90000, 12000, 0]:
        env.learning_iteration = t
        values = [term.func(env, [2], **term.params) for term in terms.values()]
        assert values[0] == env._fast_layout.forbidden_scale == pytest.approx(np.interp(t, x, y))
        assert values[1:] == [fn.spawn_phase(min(t, 21000), start) for start in (5000, 6000, 7000)]
        if t >= 21000:
            assert values[1:] == [10., 9.5, 9.]
    assert len(cfg.motion_curriculum()) == 7
    assert fn.spawn_phase(31000, 5000) == 11.


def test_profile_bottom_matches_vertices_and_respects_masks(load_mdp, monkeypatch):
    # Read only the spawner's geometry definitions, without loading USD or starting Kit.
    path = Path(__file__).parents[1] / 'inspire_sweep_baseline/assets/final_spawners.py'
    module = ast.parse(path.read_text(encoding='utf-8'))
    module.body = [n for n in module.body if (
        isinstance(n, ast.Assign) and n.targets[0].id in ('_TUMBLER', '_OVAL_BOTTLE', 'PROFILE_RING_SIDES')
        or isinstance(n, ast.FunctionDef) and n.name == '_elliptical_mesh')]
    assets = NS(math=importlib.import_module('math'))
    exec(compile(module, str(path), 'exec'), vars(assets))
    monkeypatch.setitem(sys.modules, '_baseline_cpu_pkg.assets.final_spawners', assets)
    monkeypatch.setitem(sys.modules, '_baseline_cpu_pkg.assets.revision_spawners',
                        NS(V1_OBJECT_KINDS=(*range(8), 'tumbler', 'oval_bottle')))
    term = importlib.import_module('_baseline_cpu_pkg.mdp.termination_functions.prof_revision')
    n = 8
    positions = torch.zeros(n, 3, 3, dtype=torch.double)
    positions[..., 2] = 1.05
    quat = torch.zeros(n, 3, 4, dtype=torch.double)
    quat[..., 0] = 1.
    objects = NS(object_pos_w=positions, object_quat_w=quat)
    shelf = NS(root_pos_w=positions[:, 2].clone().zero_(), root_quat_w=quat[:, 2].clone())
    bounds = torch.tensor([[-.034, -.034, 0.], [.034, .034, .12]], dtype=torch.double).repeat(n, 3, 1, 1)
    scales = np.linspace(.9, 1.5, n)[:, None].repeat(3, axis=1)
    bounds *= torch.from_numpy(scales)[..., None, None]
    env = NS(device='cpu', _active_object_mask=torch.ones(n, 3, dtype=torch.bool),
             _revision_object_kinds=np.tile([8, 9, 1], (n, 1)), _final_object_scales=scales,
             _revision_bounds_t=bounds, scene={'object_collection': NS(data=objects), 'shelf': NS(data=shelf)})
    up = torch.randn(n, 3, dtype=torch.double, generator=torch.Generator().manual_seed(22))
    up /= up.norm(dim=1, keepdim=True)
    for (_, _, rings), profile in zip(term._profile_slots(env), [assets._TUMBLER, assets._OVAL_BOTTLE]):
        vertices = torch.tensor(assets._elliptical_mesh(profile)[0], dtype=torch.double)
        expected = (up @ vertices.T).amin(1) * torch.from_numpy(scales[:, 0])
        torch.testing.assert_close(term._ring_bottom(up, rings, assets.PROFILE_RING_SIDES), expected)
    positions[0, 0, 2] = 1.04
    positions[1, 0, 2] = 1.03999
    positions[2, 1, 2] = 1.03999
    positions[3, 1, 2] = 0.
    env._active_object_mask[3, 1] = False
    positions[4, 2, 2] = 1.03999
    positions[5, 0, 2] = float('nan')
    quat[6, 1] = torch.tensor([.8, .6, 0., 0.])
    # Tumbler rests on its narrow foot. Its box corner would lie over 10 mm below the shelf.
    angle = .8
    quat[7, 0] = torch.tensor([assets.math.cos(angle/2), assets.math.sin(angle/2), 0., 0.])
    positions[7, 0, 2] += .019 * 1.5 * assets.math.sin(angle)
    assert term.profile_object_fall_or_tilt(env).tolist() == [False, True, True, False, True, True, True, False]
