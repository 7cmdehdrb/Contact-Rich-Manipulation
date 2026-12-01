"""Whole-robot force filtering with the original IK penalty curve."""
import importlib
from types import SimpleNamespace as NS

import pytest
import torch


def contact_env():
    names = ('mass_cylinder', 'obstacle_0', 'obstacle_1', 'obstacle_2')
    scene = {'object_collection': NS(object_names=names)}
    for name in names:
        for prefix in ('robot_contact_', 'hand_contact_'):
            scene[prefix+name] = NS(data=NS(force_matrix_w=torch.zeros(6, 1, 3, 3)))
    env = NS(num_envs=6, device='cpu', scene=scene,
             target_id=torch.tensor([[0], [0], [1], [0], [0], [0]]),
             _active_object_mask=torch.ones(6, 4, dtype=torch.bool),
             sensor_data_fresh=torch.tensor([True, True, True, True, True, False]))
    return env


@pytest.mark.parametrize('friction_n,static_n,expected', [(0., 0., 16.), (3., 0., 19.), (3., 4., 23.)])
def test_v2_v3_load_kernel_keeps_opposing_contacts_and_static_residual(
        load_mdp, tmp_path, monkeypatch, friction_n, static_n, expected):
    import warp as wp
    m = importlib.import_module('_baseline_cpu_pkg.mdp.common.prof_revision_obstacle_protection')
    monkeypatch.setattr(wp.config, 'kernel_cache_dir', str(tmp_path/'warp'))
    wp.init()
    # Two different dynamic contacts apply opposing 8N normal forces. Their
    # vector resultant is zero, but v2/v3 (and v4) must retain their 16N load.
    scalar = torch.tensor([8., 8.])
    normal = torch.tensor([[1., 0., 0.], [-1., 0., 0.]])
    count, start = torch.tensor([[1, 1]]), torch.tensor([[0, 1]])
    friction = torch.tensor([[0., friction_n, 0.]])
    fcount, fstart = torch.tensor([[1, 0]]), torch.tensor([[0, 0]])
    all_normal = torch.tensor([[0., 0., static_n]])
    loads, residual = torch.zeros(1, 1), torch.zeros(1, 1)
    valid = torch.zeros(1, 1, dtype=torch.bool)
    wp.launch(m._load_points, dim=1, inputs=[
        wp.from_torch(scalar), wp.from_torch(normal, dtype=wp.vec3),
        wp.from_torch(count), wp.from_torch(start),
        wp.from_torch(friction, dtype=wp.vec3), wp.from_torch(fcount), wp.from_torch(fstart),
        wp.from_torch(all_normal, dtype=wp.vec3), wp.from_torch(loads),
        wp.from_torch(residual), wp.from_torch(valid), 0], device='cpu')
    assert valid.item() and loads.item() == expected and residual.item() == static_n


def test_original_displacement_cost_is_current_position_rate(load_mdp):
    reward = importlib.import_module('_baseline_cpu_pkg.mdp.reward_functions.contact_sweep_clutter_fusion')
    env = contact_env()
    env.target_id.zero_()
    position = torch.zeros(6, 4, 3)
    env.scene['object_collection'].data = NS(object_pos_w=position)
    env._initial_object_positions_w = position.clone()
    # Current 3D displacements: target excluded, active obstacles summed, parked ignored.
    position[:, 0] = 1.
    position[0, 1, 2] = .01
    position[1, 1, 1] = .1
    position[1, 2, 0] = .1
    position[2, 1, 0] = 1.
    position[3, 1, 0] = 1.
    env._active_object_mask[3, 1] = False
    actual = reward.active_obstacle_displacement_cost(env, displacement_max_cost=.04)
    torch.testing.assert_close(actual, torch.tensor([.0001, .02, .04, 0., 0., 0.]))
    position.zero_()  # Return removes the current cost; no maximum-excursion history.
    assert torch.equal(reward.active_obstacle_displacement_cost(env), torch.zeros(6))
