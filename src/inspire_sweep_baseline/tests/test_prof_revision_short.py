"""Short-call domain boundaries and event-cost accounting, without PhysX."""
import importlib
import pytest
import torch


def test_v3_internal_candidates_are_on_the_opposite_lateral_push_side(load_mdp):
    m = importlib.import_module('_baseline_cpu_pkg.mdp.common.prof_revision_initial_pose')
    n = 256
    target = torch.zeros(n, 3)
    target[:, 1] = torch.linspace(-.34, .34, n)
    goal = target[:, :2].clone()
    goal[:, 1] += torch.where(torch.arange(n) % 2 == 0, -.07, .07)
    settings = dict(initial_x_bounds=(-.2, .3), outside_x_bounds=(.28, .30),
        front_y_bounds=(-.45, .45), outside_y_min_m=.1, base_front_margin_m=.05,
        outside_reference=True, opposite_push_side=True, lateral_offset=(.1, .18))
    points = m.hand_start_candidates(torch.full((n,), .7), torch.zeros(n, dtype=torch.bool),
        torch.Generator().manual_seed(450), settings, target=target, goal=goal)
    assert (((points[..., 1]-target[:, None, 1])*(goal[:, None, 1]-target[:, None, 1])) <= 0).all()


def test_push_side_clearance_checks_entire_hand_and_exact_margin(load_mdp):
    m = importlib.import_module('_baseline_cpu_pkg.mdp.common.prof_revision_initial_pose')
    target = torch.zeros(4, 3, dtype=torch.float64)
    half = torch.full_like(target, .05)
    goal = target[:, :2].clone()
    goal[:, 1] = torch.tensor([-.07, .07, -.07, 0.])
    low = torch.tensor([[0., .053, 0.], [0., -.15, 0.], [0., -.01, 0.], [0., .06, 0.]], dtype=torch.float64)
    high = low.clone()
    high[:, 1] += torch.tensor([.1, .097, .1, .1])
    gap = m.opposite_push_side_clearance(low, high, target, half, goal)
    torch.testing.assert_close(gap, torch.tensor([.003, .003, -.06, .01], dtype=torch.float64))
    # Row 2 has an opposite-side hand CENTER, but part of the hand crosses over.
    assert ((low[2, 1]+high[2, 1])/2 > 0) and gap[2] < 0


@pytest.mark.parametrize('with_stale_scene', [False, True, 'safe'])
def test_failed_inside_hand_tries_outside_before_resampling_commands(load_mdp, monkeypatch, with_stale_scene):
    from types import SimpleNamespace as NS
    m = importlib.import_module('_baseline_cpu_pkg.mdp.common.prof_revision_initial_pose')
    target, goal = torch.tensor([[.01, -.02]]), torch.tensor([[.01, -.095]])
    layout = NS(bounds=torch.tensor([[-.04, -.04, 0.], [.04, .04, .1]]).expand(1, 17, 2, 3),
        spawn_z=torch.full((1, 17), 1.05), cell_size=.005, hand_reservation=None,
        last_refined_rows=torch.tensor([False]), last_refined_attempts=0,
        last_refined_cell_size=.005, last_retries=0,
        sample_commands=lambda *a, **k: (target.clone(), goal.clone()))
    plans = []
    def place(ids, generator, *, plan, return_complete):
        plans.append(tuple(v.clone() for v in plan))
        active = torch.zeros(1, 17, dtype=torch.bool)
        active[:, 0] = True
        active[0, plan[3][0, :int(plan[2][0])]] = True
        return torch.zeros(1, 17, 3), torch.zeros(1, 17), active, None, None, torch.tensor([True])
    layout.sample = place
    env = NS(num_envs=1, _fast_layout=layout, _revision_layout_rng=torch.Generator().manual_seed(43),
        _goal_reset_rng=torch.Generator().manual_seed(93))
    calls = []
    def hand(env, ids, current_target, current_goal, *args):
        outside = args[-1]
        calls.append((outside.clone(), current_target.clone(), current_goal.clone()))
        point = torch.tensor([[.29, .2, 1.2]])
        return dict(pose=point, angles=torch.zeros(1, 6), pe=torch.zeros(1), re=torch.zeros(1),
            condition=torch.ones(1), complete=outside.clone(), tested=8), dict(
                eef=point[:, :2], hand_center=point[:, :2], hand_half=torch.full((1, 2), .02))
    monkeypatch.setattr(m, 'select_hand_start', hand)
    if with_stale_scene:
        monkeypatch.setattr(m, 'select_reusable_hand_start', hand)
        env.cfg = NS(reset_recovery_enabled=True, reset_scene_round_budget=1)
        wrong = torch.tensor([[.1, -.2]])
        if with_stale_scene == 'safe':
            wrong[:, 1] = .2
        env._certified_hand_scene_cache = dict(valid=torch.tensor([True]),
            local=torch.zeros(1, 17, 3), yaw=torch.zeros(1, 17), active=torch.ones(1, 17, dtype=torch.bool),
            desired=torch.tensor([[.1, -.2, 1.2]]), angles=torch.zeros(1, 6), pe=torch.zeros(1), re=torch.zeros(1),
            condition=torch.ones(1), target=target.clone(), goal=goal.clone(), requested=torch.tensor([6]),
            outside=torch.tensor([False]), reservation=dict(eef=wrong.clone(), hand_center=wrong.clone(),
                hand_half=torch.full((1, 2), .02)), posture={})
        for key, width in (('_initial_pose_selected_quat_base', 4), ('_initial_pose_hand_targets', 6),
                           ('_initial_pose_hand_drive', 6), ('_initial_pose_rpy', 3)):
            setattr(env, key, torch.zeros(1, width))
            env._certified_hand_scene_cache['posture'][key] = torch.zeros(1, width)
    native = torch.randint
    monkeypatch.setattr(torch, 'randint', lambda *a, **k: native(*a, **k).fill_(6))
    position, rotation = torch.zeros(1, 3), torch.tensor([[1., 0., 0., 0.]])
    result = m.sample_hand_aware_scene(env, torch.tensor([0]), position, position, rotation,
        position, rotation, rotation, dict(outside_fraction=0., opposite_push_side=True), {})
    assert len(calls) == 2 and not calls[0][0].item() and calls[1][0].item()
    assert torch.equal(calls[0][1], calls[1][1]) and torch.equal(calls[0][2], calls[1][2])
    assert result[2].sum() == 7 and result[4].item() == 6
    assert torch.equal(result[3], goal-target)
    assert env._hand_spawn_outside.item()
    assert env._initial_pose_metrics['Reset/hand_command_resamples'] == 0
    assert env._initial_pose_metrics['Reset/hand_exterior_fallback_fraction'] == 1.
    if with_stale_scene:
        assert env._initial_pose_metrics['Reset/certified_scene_reuse_fraction'] == 0.


def test_v3_large_inactive_parking_scales_spacing_without_changing_legacy(load_mdp):
    from types import SimpleNamespace as NS
    from isaaclab.utils.math import quat_apply
    parking = importlib.import_module('_baseline_cpu_pkg.mdp.common.stabilize_sweep_layout').test_inactive_positions
    bounds = torch.tensor([[-.12, -.10, -.16], [.12, .10, .16]]).expand(2, 17, 2, 3).clone()*1.5
    shelf = torch.zeros(2, 13)
    shelf[:, 0], shelf[:, 3] = -.7, 1.
    root = torch.zeros(2, 13)
    root[:, 3] = 1.
    env = NS(_revision_bounds_t=bounds, _refactor_spawn_z=1.05-bounds[..., 0, 2],
        cfg=NS(adaptive_inactive_parking=True, scene=NS(filter_collisions=True)),
        scene={'shelf': NS(data=NS(default_root_state=shelf)), 'robot': NS(data=NS(default_root_state=root))})
    before = torch.random.get_rng_state().clone()
    local = parking(env)
    world = shelf[:, None, :3]+quat_apply(shelf[:, None, 3:7].expand(-1, 17, -1), local)
    distances = torch.cdist(world[0, 1:], world[0, 1:])
    distances.fill_diagonal_(float('inf'))
    radius = bounds.abs().amax(-2).norm(dim=-1).max()
    assert distances.min() > 2*radius+.002
    assert world[:, 1:, 0].min()-radius > 1.479+.1
    assert torch.equal(local[..., 2], env._refactor_spawn_z)
    assert parking(env) is local and torch.equal(torch.random.get_rng_state(), before)
    del env._test_inactive_positions
    env.cfg.adaptive_inactive_parking = False
    with pytest.raises(ValueError, match='radius'):
        parking(env)


def test_v3_large_scaled_bounds_keep_bottom_and_workspace_clearance(load_mdp, monkeypatch):
    import ast
    import sys
    from pathlib import Path
    from types import SimpleNamespace
    import numpy as np
    # Exercise the production metadata-to-height function without a USD stage.
    root = Path(__file__).resolve().parents[1]/'inspire_sweep_baseline'
    source = ast.parse((root/'mdp/event_functions/wrench_refactor.py').read_text())
    node = next(n for n in source.body if isinstance(n, ast.FunctionDef) and n.name == 'initialize_geometry')
    scope = dict(torch=torch, np=np, __package__='_baseline_cpu_pkg.mdp.event_functions')
    exec(compile(ast.Module(body=[node], type_ignores=[]), '<initialize_geometry>', 'exec'), scope)
    names = ('mass_cylinder', *(f'obstacle_{i}' for i in range(16)))
    scales = (.9, 1.1, 1.5)
    # Include off-center origins below/above the base and tall 15cm objects.
    bases = [np.array([[-.04, -.04, -.05], [.04, .04, .05]]),
             np.array([[-.03, -.05, .02], [.05, .04, .12]])]
    metadata = {f'/World/envs/env_{row}/{name}': (slot % 2, scale, bases[slot % 2]*scale)
                for row, scale in enumerate(scales) for slot, name in enumerate(names)}
    monkeypatch.setitem(sys.modules, '_baseline_cpu_pkg.assets.revision_spawners',
                        SimpleNamespace(_prototype_cache={'metadata': metadata}))
    env = SimpleNamespace(num_envs=3, device='cpu', sim=SimpleNamespace(is_playing=lambda: False),
        cfg=SimpleNamespace(scene=SimpleNamespace(object_collection=SimpleNamespace(rigid_objects=dict.fromkeys(names)))))
    scope['initialize_geometry'](env, None)
    torch.testing.assert_close(env._refactor_spawn_z+env._revision_bounds_t[..., 0, 2], torch.full((3, 17), 1.05))
    assert env._final_object_scales[-1].min() == 1.5
    m = importlib.import_module('_baseline_cpu_pkg.mdp.common.prof_revision_layout')
    layout = m.ProfRevisionShortLayout.__new__(m.ProfRevisionShortLayout)
    count = 10000
    layout.bounds = env._revision_bounds_t[-1:].expand(count, -1, -1, -1)
    layout.workspace_inset, layout.spawn_extra_inset = .02, .06
    start, goal = layout.sample_commands(torch.arange(count), torch.Generator().manual_seed(51))
    radius = .06  # 4cm cylinder at 1.5x.
    assert (start.abs()+radius <= torch.tensor([.10, .40])+1e-6).all()
    assert (goal.abs()+radius <= torch.tensor([.16, .46])+1e-6).all()
    assert (((goal-start).norm(dim=-1) >= .05-1e-6) & ((goal-start).norm(dim=-1) <= .10+1e-6)).all()


def test_v3_damage_is_half_v2_including_episode_ceiling(load_mdp):
    m = importlib.import_module('_baseline_cpu_pkg.mdp.common.prof_revision_obstacle_protection')
    maximum = torch.tensor([0., .001, .01, .02, .03, .1, 1.], dtype=torch.float64)[:, None]
    raw = m.displacement_potential_increment(maximum[1:], maximum[:-1], free=0., max_cost=100.)
    torch.testing.assert_close(-.5*raw, torch.tensor([-.005, -.495, -1.5, -2.5, -45.5, 0.], dtype=torch.float64))
    assert float((-.5*raw).sum()) == -50.


def test_short_100k_commands_respect_distance_and_physical_shelf(load_mdp):
    module = importlib.import_module('_baseline_cpu_pkg.mdp.common.prof_revision_layout')
    n = 100000
    layout = module.ProfRevisionShortLayout.__new__(module.ProfRevisionShortLayout)
    layout.bounds = torch.tensor([[[-.04, -.04, 0.], [.04, .04, .10]]]).expand(n, 17, 2, 3)
    layout.workspace_inset, layout.spawn_extra_inset = .02, .06
    start, goal = layout.sample_commands(torch.arange(n), torch.Generator().manual_seed(51))
    distance = (goal-start).norm(dim=-1)
    assert (distance >= .05-1e-6).all() and (distance <= .10+1e-6).all()
    # Independent shelf half-extents minus radius, edge margin and workspace inset.
    assert (goal.abs()+.04 <= torch.tensor([.16, .46])+1e-6).all()
    assert (start.abs() <= torch.tensor([.06, .36])+1e-6).all()


def test_short_boundary_rays_never_clip_below_minimum(load_mdp):
    m = importlib.import_module('_baseline_cpu_pkg.mdp.common.prof_revision_layout')
    n = 20000
    start = torch.tensor([.1199, .4199]).expand(n, 2)
    low, high = torch.tensor([-.12, -.42]).expand(n, 2), torch.tensor([.12, .42]).expand(n, 2)
    goal = m.sample_wide_goals(start, low, high, .05, torch.linspace(0., .999999, n),
                                torch.ones(n), maximum=.10)
    assert (goal >= low-1e-6).all() and (goal <= high+1e-6).all()
    assert ((goal-start).norm(dim=-1) >= .05-1e-6).all()


def test_maximum_displacement_cost_telescopes_and_never_refunds(load_mdp):
    m = importlib.import_module('_baseline_cpu_pkg.mdp.common.prof_revision_obstacle_protection')
    # Excursion, return, repetition inside the old envelope, then further damage.
    path = torch.tensor([0., .009, .015, .002, .014, .02, .01, .03], dtype=torch.float64)
    maximum = path.cummax(0).values
    costs = -8*(m.displacement_potential(maximum[1:])-m.displacement_potential(maximum[:-1]))
    torch.testing.assert_close(costs, torch.tensor([0., -2., 0., 0., -6., 0., -24.], dtype=torch.float64))
    assert abs(float(costs.sum())+32.) < 1e-10
    # Number of control steps changes neither damage nor the undiscounted sum.
    for steps in (2, 21, 201):
        potential = m.displacement_potential(torch.linspace(0., .03, steps, dtype=torch.float64))
        assert abs(float((-8*potential.diff()).sum())+32.) < 1e-10


def test_zero_free_displacement_charges_tiny_new_maxima_without_refunds(load_mdp):
    m = importlib.import_module('_baseline_cpu_pkg.mdp.common.prof_revision_obstacle_protection')
    path = torch.tensor([0., .001, .0005, .001, .01, .02], dtype=torch.float64)
    potential = m.displacement_potential(path.cummax(0).values, free=0., scale=.01)
    costs = -8*potential.diff()
    torch.testing.assert_close(costs, torch.tensor([-.08, 0., 0., -7.92, -24.], dtype=torch.float64))
    assert abs(float(costs.sum())+32.) < 1e-10
    for steps in (2, 21, 201):
        potential = m.displacement_potential(torch.linspace(0., .03, steps, dtype=torch.float64), free=0.)
        assert abs(float((-8*potential.diff()).sum())+72.) < 1e-10


def test_v2_episode_cost_cap_preserves_small_damage_and_step_independence(load_mdp):
    m = importlib.import_module('_baseline_cpu_pkg.mdp.common.prof_revision_obstacle_protection')
    path = torch.tensor([0., .001, .0005, .01, .02, .03, .1, 1., .02], dtype=torch.float64)
    maximum = path.cummax(0).values[:, None]
    costs = -m.displacement_potential_increment(maximum[1:], maximum[:-1], free=0., max_cost=100.)
    torch.testing.assert_close(costs, torch.tensor([-.01, 0., -.99, -3., -5., -91., 0., 0.], dtype=torch.float64))
    assert abs(float(costs.sum())+100.) < 1e-10
    for steps in (2, 21, 201):
        maximum = torch.linspace(0., 1., steps, dtype=torch.float64)[:, None]
        cost = m.displacement_potential_increment(maximum[1:], maximum[:-1], free=0., max_cost=100.)
        assert abs(float(cost.sum())-100.) < 1e-10
    # The budget covers all OBBs combined, rather than giving each slot 100.
    maximum = torch.full((2, 16), .03)
    cost = m.displacement_potential_increment(maximum, torch.zeros_like(maximum), free=0., max_cost=100.)
    torch.testing.assert_close(cost, torch.full((2,), 100.))


def test_pull_action_rate_scales_hand_after_independent_caps(load_mdp):
    from types import SimpleNamespace

    m = importlib.import_module('_baseline_cpu_pkg.mdp.reward_functions.prof_revision')
    prev = torch.full((4, 12), .5)
    action = prev.clone()
    action[:, 0] += torch.tensor([2., 0., 2., 12.])
    action[:, 6] -= torch.tensor([0., 3., 12., 12.])
    env = SimpleNamespace(action_manager=SimpleNamespace(action=action, prev_action=prev))
    torch.testing.assert_close(m.combined_action_rate_l2(env), torch.tensor([4., 9., 104., 200.]))
    torch.testing.assert_close(m.combined_action_rate_l2(env, hand_scale=.5),
                               torch.tensor([4., 4.5, 54., 150.]))


@pytest.mark.parametrize('dt', [.01, .02, .04])
def test_pull_shelf_cost_tracks_only_current_termination(load_mdp, dt):
    from types import SimpleNamespace

    m = importlib.import_module('_baseline_cpu_pkg.mdp.reward_functions.prof_revision')
    mask = torch.tensor([True, False])
    terms = {'shelf_failure': mask}
    env = SimpleNamespace(step_dt=dt, termination_manager=SimpleNamespace(get_term=terms.__getitem__))
    torch.testing.assert_close(-75. * m.pull_shelf_failure(env) * dt, torch.tensor([-75., 0.]))
    mask.zero_()
    torch.testing.assert_close(m.pull_shelf_failure(env), torch.zeros(2))


def test_pull_v4_displacement_uses_aggregate_tangent_and_peak_increments(load_mdp):
    m = importlib.import_module('_baseline_cpu_pkg.mdp.common.prof_revision_obstacle_protection')
    kwargs = dict(free=0., scale=.01, max_cost=100., linear_after_m=.015)
    cm = torch.tensor([0., 1., 1.499, 1.5, 1.501, 5., 2., 10., 12.], dtype=torch.float64)
    peaks = cm.cummax(0).values[:, None] / 100
    steps = m.displacement_potential_increment(peaks[1:], peaks[:-1], **kwargs)
    expected = torch.tensor([1., 1.499**2, 2.25, 2.253, 12.75, 12.75, 27.75, 27.75],
                            dtype=torch.float64)
    torch.testing.assert_close(steps.cumsum(0), expected)
    assert steps[5] == steps[-1] == 0.
    # Two simultaneous 3 and 4 cm displacements have aggregate distance 5 cm.
    both = torch.tensor([[.03, .04], [float('nan'), .01], [float('inf'), .01]])
    start = torch.zeros_like(both)
    penalty = -1.5 * m.displacement_potential_increment(both, start, **kwargs)
    torch.testing.assert_close(penalty, torch.tensor([-19.125, -41.625, -41.625]))
    original = m.displacement_potential_increment(both, start, free=0., max_cost=100.)
    torch.testing.assert_close(original, torch.tensor([25., 100., 100.]))


def test_v2_extreme_displacement_is_finite_at_reward_manager_boundary(load_mdp):
    from types import SimpleNamespace
    m = importlib.import_module('_baseline_cpu_pkg.mdp.common.prof_revision_obstacle_protection')
    rewards = importlib.import_module('_baseline_cpu_pkg.mdp.reward_functions.prof_revision')
    extreme = torch.tensor([.1, 1., 1e30, float('inf'), float('nan')])[:, None].expand(-1, 16)
    increment = m.displacement_potential_increment(extreme, torch.zeros_like(extreme), free=0., max_cost=100.)
    torch.testing.assert_close(increment, torch.full((5,), 100.))
    for dt in (.01, .02, .1):
        env = SimpleNamespace(step_dt=dt, _obstacle_protection=SimpleNamespace(displacement_increment=increment))
        actual = -1.*rewards.obstacle_obb_displacement_increment(env)*dt
        torch.testing.assert_close(actual, torch.full((5,), -100.))
        assert torch.isfinite(actual).all()
    # Further substeps/reward reads cannot charge the same saturated event again.
    repeated = m.displacement_potential_increment(extreme, extreme, free=0., max_cost=100.)
    torch.testing.assert_close(repeated, torch.zeros(5))


def test_uncapped_v1_increment_remains_bitwise_equal(load_mdp):
    m = importlib.import_module('_baseline_cpu_pkg.mdp.common.prof_revision_obstacle_protection')
    previous = torch.rand(64, 16, generator=torch.Generator().manual_seed(7))*.05
    maximum = previous + .03
    expected = (m.displacement_potential(maximum)-m.displacement_potential(previous)).sum(-1)
    actual = m.displacement_potential_increment(maximum, previous)
    assert torch.equal(actual, expected)


def test_obb_reset_uses_source_mapping_and_partial_reset(load_mdp, make_env):
    from types import SimpleNamespace
    m = importlib.import_module('_baseline_cpu_pkg.mdp.common.prof_revision_obstacle_protection')
    env = make_env(2)
    data = env.scene['object_collection'].data
    data.object_link_pos_w = torch.zeros(2, 17, 3)
    data.object_link_quat_w = torch.zeros(2, 17, 4)
    data.object_link_quat_w[..., 0] = 1
    env._obb_sources = torch.arange(1, 17).expand(2, 16).clone().flip(1)
    env._obb_valid = torch.ones(2, 16, dtype=torch.bool)
    env._obb_obstacle_pos_w = torch.zeros(2, 16, 3)
    env._obb_obstacle_pos_w[..., 0] = .02
    env._active_object_mask = torch.ones(2, 17, dtype=torch.bool)
    env.cfg = SimpleNamespace(sim=SimpleNamespace(gravity=(0., 0., -9.81)))
    objects = env.scene['object_collection']
    objects.root_physx_view = SimpleNamespace(get_masses=lambda: torch.ones(34, 1))
    objects.reshape_view_to_data = lambda x: x.reshape(17, 2, 1).transpose(0, 1)
    for i in range(16):
        env.scene[f'obstacle_load_{i}'] = SimpleNamespace(contact_physx_view=None)
    state = m.ObstacleProtection(env)
    state.reset(torch.tensor([0, 1]))
    torch.testing.assert_close(state.local[..., 0], torch.full((2, 16), .02))
    assert state.sources[0, 0] == 16
    state.maximum[1] = .03
    env._obb_valid[0, 0] = False
    state.reset(torch.tensor([0]))
    assert not state.valid[0, 0]
    torch.testing.assert_close(state.maximum[1], torch.full((16,), .03))


@pytest.mark.parametrize('reference', [False, True, 'inside_side'])
def test_reused_hand_is_rejected_when_commands_invalidate_it(load_mdp, monkeypatch, reference):
    from types import SimpleNamespace
    m = importlib.import_module('_baseline_cpu_pkg.mdp.common.prof_revision_initial_pose')
    calls = []
    env = SimpleNamespace(num_envs=2, device='cpu', _goal_reset_rng=torch.Generator().manual_seed(5))
    env._revision_bounds_t = torch.tensor([[-.04, -.04, -.04], [.04, .04, .04]]).expand(2, 17, 2, 3)
    def clear(low, high, obj_low, obj_high, active):
        return ~((high[:, :, None] > obj_low[:, None]) & (low[:, :, None] < obj_high[:, None])).all(-1).any((1, 2))
    env._initial_pose_collision = SimpleNamespace(hand_boxes=torch.tensor([True]),
        clear_boxes=clear, lane_clear=lambda *a: torch.ones(len(a[0]), dtype=torch.bool),
        shelf_low=torch.zeros(1, 3), shelf_high=torch.zeros(1, 3))
    monkeypatch.setattr(m, 'swept_hand_shelf_clear', lambda low, *a: torch.ones(len(low), dtype=torch.bool))
    def fresh(env, ids, target, *a):
        calls.append(ids.tolist())
        n = len(ids)
        pose = {key: torch.zeros(n, size) for key, size in
                [('pose', 3), ('angles', 6), ('quat', 4), ('hand', 6), ('drive', 6), ('rpy', 3)]}
        pose.update(pe=torch.zeros(n), re=torch.zeros(n), condition=torch.ones(n),
                    complete=torch.ones(n, dtype=torch.bool), tested=n,
                    collision_low=torch.full((n, 1, 3), -.02), collision_high=torch.full((n, 1, 3), .02))
        if reference is True:
            pose['pose'][:, 0] = .29
            pose['pose'][:, 1] = target[:, 1]+torch.where(a[0][:, 1] <= target[:, 1], .14, -.14)
        for attr, key in [('_initial_pose_selected_quat_base','quat'), ('_initial_pose_hand_targets','hand'),
                           ('_initial_pose_hand_drive','drive'), ('_initial_pose_rpy','rpy')]:
            setattr(env, attr, torch.zeros(2, pose[key].shape[-1]))
        return pose, {'eef': torch.zeros(n, 2)}
    monkeypatch.setattr(m, 'select_hand_start', fresh)
    ids, outside = torch.arange(2), torch.zeros(2, dtype=torch.bool)
    if reference is True:
        outside[:] = True
    settings = dict(outside_reference=True, front_clearance=(.08, .1), lateral_offset=(.1, .18)) if reference is True else {}
    if reference == 'inside_side':
        settings['opposite_push_side'] = True
    target, goal = torch.full((2, 3), .2), torch.full((2, 2), .3)
    values = (torch.zeros(2, 3),)*2+(torch.zeros(2, 4), torch.zeros(2, 3), torch.zeros(2, 4), torch.zeros(2, 4))
    m.select_reusable_hand_start(env, ids, target, goal, *values, settings, outside)
    calls.clear()
    if reference:
        goal[0, 1] = target[0, 1]-.1  # Cached exterior hand is on the wrong side.
    else:
        target[0] = 0.  # Previous hand bounds now overlap the NEW target.
    pose, _ = m.select_reusable_hand_start(env, ids, target, goal, *values, settings, outside)
    assert calls == [[0]]
    assert pose['reused'] == 1
