"""Prof-Final perception stays upright and supported without changing truth."""
import importlib
import math
import sys
from types import SimpleNamespace as NS

import pytest
import torch


def _module():
    return importlib.import_module('_baseline_cpu_pkg.mdp.observation_functions.prof_final')


def _environment(tensor_math, count=4, seed=13):
    root_quat = tensor_math.quat_from_euler_xyz(
        torch.full((count,), .3), torch.full((count,), -.2), torch.full((count,), .7))
    root_pos = torch.tensor([.4, -.2, .9]).expand(count, -1).clone()
    env = NS(device='cpu', cfg=NS(seed=seed), num_envs=count,
             scene={'robot': NS(data=NS(root_pos_w=root_pos, root_quat_w=root_quat)),
                    'ee_frame': NS(data=NS(target_pos_w=torch.zeros(count, 1, 3),
                                           target_quat_w=torch.tensor([1., 0., 0., 0.]).expand(count, 1, -1).clone()))})
    for kind, shape in [('target', (count,)), ('obstacle', (count, 16))]:
        local_position = torch.tensor([.2, -.1, .6]).expand(*shape, 3).clone()
        # Nonzero local roll/pitch makes a world-only yaw implementation fail.
        local_quat = tensor_math.quat_from_euler_xyz(
            torch.full(shape, .12), torch.full(shape, -.09), torch.full(shape, .4))
        base_quat = root_quat if len(shape) == 1 else root_quat[:, None].expand(-1, 16, -1)
        base_pos = root_pos if len(shape) == 1 else root_pos[:, None]
        setattr(env, f'_obb_{kind}_pos_w', base_pos+tensor_math.quat_apply(base_quat, local_position))
        setattr(env, f'_obb_{kind}_quat_w', tensor_math.quat_mul(base_quat, local_quat))
        setattr(env, f'_obb_{kind}_size', torch.tensor([.08, .12, .2]).expand(*shape, 3).clone())
    env._obb_valid = torch.tensor([[True, False]*8]).expand(count, -1).clone()
    return env


def test_bounded_yaw_size_xy_and_support_residual(load_mdp):
    m = _module()
    position = torch.tensor([.2, -.1, .6]).expand(4096, -1).clone()
    size = torch.tensor([.08, .12, .2]).expand_as(position).clone()
    quat = torch.tensor([math.cos(.2), 0., 0., math.sin(.2)]).expand(4096, -1)

    def sample():
        return m.perturb_upright_obb(position, quat, size, torch.Generator().manual_seed(7))

    p, q, s = sample()
    xy_error = p[:, :2]-position[:, :2]
    assert xy_error.abs().max() <= .00900001
    assert .0028 < float(xy_error.std()) < .0032
    assert ((s/size-1).abs() <= .090001).all()
    assert torch.equal(q[:, 1:3], torch.zeros_like(q[:, 1:3]))
    torch.testing.assert_close(q.norm(dim=-1), torch.ones(4096))
    yaw_error = 2*torch.atan2(q[:, 3], q[:, 0])-.4
    assert yaw_error.abs().max() <= math.radians(6.)+1.e-7
    assert math.radians(1.8) < float(yaw_error.std()) < math.radians(2.2)
    support_error = (p[:, 2]-s[:, 2]/2)-(position[:, 2]-size[:, 2]/2)
    assert support_error.abs().max() <= .0009001
    assert .00028 < float(support_error.std()) < .00032
    # A height error may move center Z by millimeters but cannot lift the bottom.
    assert (p[:, 2]-position[:, 2]).abs().max() > .005
    torch.testing.assert_close(p[:, 2]-position[:, 2], (s[:, 2]-size[:, 2])/2+support_error)
    for a, b in zip((p, q, s), sample()):
        assert torch.equal(a, b)
    clean = m.perturb_upright_obb(position, quat, size, torch.Generator(), 0., 0., 0., 0.)
    for a, b in zip(clean, (position, quat, size)):
        torch.testing.assert_close(a, b)


def test_base_frame_upright_support_and_seed(load_mdp, tensor_math):
    m = _module()
    env = _environment(tensor_math)
    same_seed = _environment(tensor_math)
    other_seed = _environment(tensor_math, seed=14)
    for scene in (env, same_seed, other_seed):
        m.cache_perceived_obbs(scene, torch.arange(4))
    for kind in ('target', 'obstacle'):
        root = env.scene['robot'].data
        quat = root.root_quat_w if kind == 'target' else root.root_quat_w[:, None].expand(-1, 16, -1)
        pos = root.root_pos_w if kind == 'target' else root.root_pos_w[:, None]
        observed_q = tensor_math.quat_mul(tensor_math.quat_conjugate(quat), getattr(env, f'_perceived_{kind}_quat_w'))
        torch.testing.assert_close(observed_q[..., 1:3], torch.zeros_like(observed_q[..., 1:3]), atol=2.e-7, rtol=0.)
        clean_p = tensor_math.quat_apply_inverse(quat, getattr(env, f'_obb_{kind}_pos_w')-pos)
        observed_p = tensor_math.quat_apply_inverse(quat, getattr(env, f'_perceived_{kind}_pos_w')-pos)
        gap = (observed_p[..., 2]-getattr(env, f'_perceived_{kind}_size')[..., 2]/2
               - clean_p[..., 2]+getattr(env, f'_obb_{kind}_size')[..., 2]/2)
        assert gap.abs().max() <= .0009002
        for field in ('pos_w', 'quat_w', 'size'):
            key = f'_perceived_{kind}_{field}'
            assert torch.equal(getattr(env, key), getattr(same_seed, key))
            assert not torch.equal(getattr(env, key), getattr(other_seed, key))


def test_partial_reset_preserves_truth_masks_and_unselected_rows(load_mdp, tensor_math):
    m = _module()
    env = _environment(tensor_math)
    clean = {key: value.clone() for key, value in vars(env).items() if key.startswith('_obb')}
    m.cache_perceived_obbs(env, torch.arange(4))
    snapshots = {key: value.clone() for key, value in vars(env).items() if key.startswith('_perceived')}
    m.cache_perceived_obbs(env, torch.tensor([1]))
    for key, before in snapshots.items():
        after = getattr(env, key)
        assert torch.equal(before[[0, 2, 3]], after[[0, 2, 3]])
        assert not torch.equal(before[1], after[1])
    for key, before in clean.items():
        assert torch.equal(before, getattr(env, key))
    state = env._prof_final_obb_perception_rng.get_state().clone()
    m.cache_perceived_obbs(env, [])
    assert torch.equal(state, env._prof_final_obb_perception_rng.get_state())


def test_frozen_world_snapshot_tracks_current_eef_without_rng_draws(load_mdp, tensor_math):
    m = _module()
    observations = importlib.import_module('_baseline_cpu_pkg.mdp.observation_functions.prof_revision')
    env = _environment(tensor_math)
    m.cache_perceived_obbs(env, torch.arange(4))
    position = env._perceived_target_pos_w.clone()
    rng_state = env._prof_final_obb_perception_rng.get_state().clone()
    first = observations.target_obb_in_eef(env, perceived=True)
    env.scene['ee_frame'].data.target_pos_w[:, 0, 0] += .02
    second = observations.target_obb_in_eef(env, perceived=True)
    torch.testing.assert_close(second[:, 0], first[:, 0]-.02)
    torch.testing.assert_close(second[:, 1:], first[:, 1:])
    obstacles = observations.obstacle_obbs_in_eef(env, perceived=True).reshape(4, 16, 11)
    assert torch.equal(obstacles[..., 0].bool(), env._obb_valid)
    assert not obstacles[~env._obb_valid].any()
    assert torch.equal(position, env._perceived_target_pos_w)
    assert torch.equal(rng_state, env._prof_final_obb_perception_rng.get_state())


def test_zero_noise_still_removes_roll_pitch(load_mdp, tensor_math):
    m = _module()
    p, size = torch.tensor([[.1, .2, .3]]), torch.tensor([[.05, .07, .12]])
    q = tensor_math.quat_from_euler_xyz(torch.tensor([.3]), torch.tensor([-.2]), torch.tensor([.4]))
    observed_p, observed_q, observed_size = m.perturb_upright_obb(p, q, size, torch.Generator(), 0., 0., 0., 0.)
    torch.testing.assert_close(observed_p, p)
    torch.testing.assert_close(observed_size, size)
    torch.testing.assert_close(observed_q, torch.tensor([[math.cos(.2), 0., 0., math.sin(.2)]]))


def test_reset_preserves_native_arguments_and_only_replaces_perception(load_mdp, monkeypatch):
    events = importlib.import_module('_baseline_cpu_pkg.mdp.event_functions.prof_final')
    env = NS(num_envs=3, device='cpu')
    ik_params = {'initial_pose_mode': 'shelf_area_v1'}
    native_calls, cache_calls = [], []
    monkeypatch.setitem(sys.modules, '_baseline_cpu_pkg.mdp.event_functions.prof_revision',
                        NS(reset_scene=lambda *args: native_calls.append(args)))
    monkeypatch.setattr(events, 'cache_perceived_obbs', lambda *args, **kwargs: cache_calls.append((args, kwargs)))
    events.reset_scene(env, None, ik_params, min_goal_distance=.05, max_goal_distance=None)
    assert native_calls == [(env, None, ik_params, .02, .02, 0., .05, None, .01, .35, .01, .1)]
    assert cache_calls[0][0][0] is env
    assert torch.equal(cache_calls[0][0][1], torch.arange(3))
    assert cache_calls[0][1] == dict(position_std_m=.003, size_std_fraction=.03,
                                    angle_std_deg=2., support_std_m=.0003)


@pytest.mark.parametrize('noise', [dict(position_std_m=-.001), dict(size_std_fraction=1/3),
                                   dict(angle_std_deg=float('nan')), dict(support_std_m=float('inf'))])
def test_invalid_noise_parameters_rejected(load_mdp, noise):
    with pytest.raises(ValueError):
        _module().perturb_upright_obb(torch.zeros(1, 3), torch.tensor([[1., 0., 0., 0.]]),
                                    torch.ones(1, 3), torch.Generator(), **noise)
