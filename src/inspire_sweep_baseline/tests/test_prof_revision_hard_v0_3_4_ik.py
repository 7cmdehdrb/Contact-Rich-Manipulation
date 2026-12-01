"""Wide reset geometry, real hand FK, and selected posture state propagation."""
import importlib
import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


def test_target_box_tracks_full_physical_bounds_and_current_pose(load_mdp, make_env):
    from itertools import product
    m = importlib.import_module('_baseline_cpu_pkg.mdp.command_functions.revision')
    env = make_env(3)
    env._revision_bounds_t = torch.tensor([[[-.04, -.03, .02], [.06, .08, .14]]]).repeat(3, 1, 1, 1)
    term = m.RevisionGoalCommand(SimpleNamespace(asset_name='object_collection'), env)
    captured = {}
    term._target_box_marker = SimpleNamespace(is_visible=lambda: True,
        visualize=lambda **kwargs: captured.update({k: v.clone() for k, v in kwargs.items()}))
    state = env.scene['object_collection'].data.object_link_state_w
    state[:, 0, 3:7] = torch.tensor([math.sqrt(.5), 0., 0., math.sqrt(.5)])
    term._update_target_box()
    # Independent edge midpoints from the eight expanded physical corners.
    low = env._revision_bounds_t[0, 0, 0] - .003
    high = env._revision_bounds_t[0, 0, 1] + .003
    vertices = list(product((0, 1), repeat=3))
    expected = []
    for i, a in enumerate(vertices):
        for b in vertices[i+1:]:
            if sum(x != y for x, y in zip(a, b)) == 1:
                midpoint = torch.stack([(low[j] if a[j] == 0 else high[j])
                    + (low[j] if b[j] == 0 else high[j]) for j in range(3)]) / 2
                expected.append(torch.stack((-midpoint[1], midpoint[0], midpoint[2])))
    expected = torch.stack(expected) + state[0, 0, :3]
    actual = captured['translations'].reshape(3, 12, 3)[0]
    assert torch.cdist(actual, expected).min(-1).values.max() < 1e-6
    torch.testing.assert_close(actual.mean(0), expected.mean(0))
    # Move the physical target while leaving the episode's observed proxy fixed.
    previous = actual.clone()
    delta = torch.tensor([.13, -.07, .02])
    state[0, 0, :3] += delta
    term._update_target_box([0])
    torch.testing.assert_close(captured['translations'], previous + delta)
    assert captured['orientations'].shape == (12, 4)
    lengths = (high - low).sort().values
    torch.testing.assert_close(captured['scales'].max(-1).values.sort().values,
                               lengths.repeat_interleave(4))


@pytest.mark.parametrize('enabled,rendering', [(True, False), (False, True)])
def test_target_box_not_allocated_in_headless_training_or_legacy_envs(load_mdp, make_env, enabled, rendering):
    m = importlib.import_module('_baseline_cpu_pkg.mdp.command_functions.revision')
    env = make_env(1)
    env.cfg = SimpleNamespace(target_box_debug_vis=enabled)
    env.sim = SimpleNamespace(has_gui=lambda: False,
        render_mode=SimpleNamespace(value=2 if rendering else 0),
        RenderMode=SimpleNamespace(PARTIAL_RENDERING=SimpleNamespace(value=2)))
    term = m.RevisionGoalCommand(SimpleNamespace(asset_name='object_collection'), env)
    term._goal_marker = SimpleNamespace(set_visibility=lambda visible: None)
    term._set_debug_vis_impl(True)
    assert not hasattr(term, '_target_box_marker')


@pytest.fixture
def layout(load_mdp):
    return importlib.import_module('_baseline_cpu_pkg.mdp.common.prof_revision_layout')


@pytest.fixture
def real_hand(load_mdp):
    m = importlib.import_module('_baseline_cpu_pkg.mdp.common.prof_revision_initial_pose')
    def decode(x):
        if isinstance(x, dict):
            if 'tensor' in x:
                return torch.tensor(x['tensor'], dtype=getattr(torch, x['dtype']))
            return {k: decode(v) for k, v in x.items()}
        return [decode(v) for v in x] if isinstance(x, list) else x
    d = decode(json.loads((Path(__file__).parent/'fixtures/prof_revision_ik_v1_budget.json').read_text()))
    model = m.RobotCollisionModel.__new__(m.RobotCollisionModel)
    model.__dict__.update(d['model'])
    names = [p.rsplit('/', 1)[-1] for p in model.paths]
    def find_joints(requested, preserve_order=True):
        ids = [model.frames[names.index(name.removesuffix('_joint'))-1][-1] for name in requested]
        return ids, requested
    robot = SimpleNamespace(find_joints=find_joints, data=SimpleNamespace(default_joint_pos=d['default_joint_pos']))
    env = SimpleNamespace(device='cpu', num_envs=1, scene={'robot': robot},
        _fast_default_eef=(None, d['args'][-1]), _initial_pose_collision=model,
        _initial_pose_rng=torch.Generator().manual_seed(42), _revision_bounds_t=d['bounds'],
        _fast_initial=d['initial'], _fast_limits=d['limits'], _goal_reset_arm_ids=d['arm_ids'])
    return m, env, model, d


def params():
    return dict(initial_pose_mode='shelf_area_v1', initial_x_bounds=(-.2, .3), front_y_bounds=(-.45, .45),
                front_clearance=(.08, .1), lateral_offset=(.1, .18), height_jitter=.02,
                orientation_bounds_deg=(10., 5., 15.), max_tilt_deg=10., hand_self_clearance_m=.002,
                hand_drive_bounds=((0., .3), (0., .55), (0., .55), (0., .55), (0., .5), (0., .15)))


def test_v3_real_hand_ik_with_15cm_target_keeps_safe_inside_and_reference_outside(real_hand, tmp_path):
    import warp as wp
    wp.config.kernel_cache_dir = str(tmp_path/'warp')
    m, env, model, d = real_hand
    ik = importlib.import_module('_baseline_cpu_pkg.mdp.common.wrench_refactor_ik')
    warp = importlib.import_module('_baseline_cpu_pkg.mdp.common.wrench_refactor_warp_ik')
    chain = ik.ResetArmIK.__new__(ik.ResetArmIK)
    chain.offset_pos, chain.offset_quat = torch.tensor(d['offset_pos']), torch.tensor(d['offset_quat'])
    chain.joints = [(*f, int(axis) if int(column) >= 0 else None, int(column) if int(column) >= 0 else None)
                   for f, axis, column in zip(zip(*d['ik']['frames']), d['ik']['axes'], d['ik']['columns'])]
    n = 64
    env.num_envs = n
    env.scene['robot'].data.default_joint_pos = d['default_joint_pos'].expand(n, -1).clone()
    env._fast_initial = d['initial'].expand(n, -1).clone()
    env._fast_limits = d['limits'].expand(n, -1, -1).clone()
    env._fast_ik = warp.WarpResetArmIK(chain)
    env._revision_bounds_t = torch.tensor([[-.06, -.06, -.075], [.06, .06, .075]]).expand(n, 17, 2, 3).clone()
    env._refactor_spawn_z = 1.05-env._revision_bounds_t[..., 0, 2]
    target = torch.zeros(n, 3)
    target[:, 2] = env._refactor_spawn_z[:, 0]
    goal = target[:, :2].clone()
    goal[:, 1] = torch.where(torch.arange(n) % 2 == 0, .075, -.075)
    outside = torch.arange(n) % 4 < 2
    settings = dict(params(), outside_reference=True, outside_x_bounds=(.28, .30),
        outside_y_min_m=.1, base_front_margin_m=.05, max_initial_condition=80., opposite_push_side=True)
    values = [v.expand(n, -1).clone() for v in (d['args'][5], *d['args'][7:])]
    result, reservation = m.select_hand_start(env, torch.arange(n), target, goal, *values, settings, outside)
    accepted = result['complete']
    assert (accepted & outside).any() and (accepted & ~outside).any()
    assert (result['pe'][accepted] < .0005).all() and (result['re'][accepted] < .003).all()
    assert (result['condition'][accepted] <= 80.).all()
    exterior = accepted & outside
    assert m.reference_outside_valid(result['pose'][exterior, None], target[exterior], goal[exterior], settings).all()
    assert torch.isfinite(reservation['hand_half']).all()
    center, half = reservation['hand_center'][accepted], reservation['hand_half'][accepted]
    assert (m.opposite_push_side_clearance(center-half, center+half, target[accepted],
        torch.full_like(target[accepted], .06), goal[accepted]) >= .003).all()


def test_v3_exterior_matches_reference_target_side_and_preserves_interior(load_mdp):
    pose = importlib.import_module('_baseline_cpu_pkg.mdp.common.prof_revision_initial_pose')
    n = 1024
    target = torch.zeros(n, 3)
    target[:, 1] = torch.linspace(-.34, .34, n)
    goal = target[:, :2].clone()
    goal[::3, 1] += .06
    goal[1::3, 1] -= .06  # zero delta is the reference's +Y side.
    outside = torch.arange(n) % 2 == 0
    base = torch.full((n,), .7)
    old = dict(initial_x_bounds=(-.2, .3), outside_x_bounds=(.25, .50),
        front_y_bounds=(-.45, .45), outside_y_min_m=.12, base_front_margin_m=.05)
    new = dict(old, outside_reference=True, outside_x_bounds=(.28, .30),
        outside_y_min_m=.1, front_clearance=(.08, .1), lateral_offset=(.1, .18))
    before = pose.hand_start_candidates(base, outside, torch.Generator().manual_seed(57), old)
    after = pose.hand_start_candidates(base, outside, torch.Generator().manual_seed(57), new,
                                       target=target, goal=goal)
    assert torch.equal(before[~outside], after[~outside])
    assert pose.reference_outside_valid(after[outside], target[outside], goal[outside], new).all()
    assert (after[outside, :, 1].abs() > .45).any()  # target-relative, not shelf-centered.
    # Cached poses must be rejected after changing the target or push side.
    reversed_goal = 2*target[:, :2]-goal
    changed = outside & ((goal[:, 1]-target[:, 1]).abs() > 0)
    assert not pose.reference_outside_valid(after[changed], target[changed], reversed_goal[changed], new).any()
    shifted = target.clone()
    shifted[:, 1] += .3
    assert not pose.reference_outside_valid(after[outside], shifted[outside], goal[outside], new).any()


def test_wide_100k_samples_and_independent_footprint_oracle(layout):
    n = 100000
    rng = torch.Generator().manual_seed(20261128)
    radius = .036+.008*torch.rand((n,), generator=rng)
    bounds = torch.tensor([[[-.04, -.04, 0.], [.04, .04, .1]]]).repeat(n, 17, 1, 1)
    bounds[:, 0, 0, :2], bounds[:, 0, 1, :2] = -radius[:, None], radius[:, None]
    # Construct command-only instance without a large cell grid for 100k rows.
    m = layout.ProfRevisionWideLayout.__new__(layout.ProfRevisionWideLayout)
    m.bounds, m.workspace_inset = bounds, .02
    m.spawn_extra_inset = .06
    p, g = m.sample_commands(torch.arange(n), rng)
    distance = (g-p).norm(dim=-1)
    assert distance.min() >= .06-1e-6 and distance.max() > .7
    for point in (p, g, (p+g)/2):
        assert (point.abs()+radius[:, None] <= torch.tensor([.16, .46])+1e-6).all()
    # Start XY, normalized by the actual size-dependent domain, is area uniform.
    assert (p.abs()+radius[:, None] <= torch.tensor([.10, .40])+1e-6).all()
    normalized = p/(torch.tensor([.10, .40])-radius[:, None])
    assert normalized.mean(0).abs().max() < .01
    assert ((normalized.square().mean(0)-1/3).abs() < .01).all()
    assert ((p[:, 1].abs() > .3).float().mean() > .12)
    # Goals still reach the old wider domain, beyond the reduced start area.
    assert (g[:, 0].abs()+radius > .10).any()
    assert (g[:, 1].abs()+radius > .40).any()


def test_boundary_angles_corners_offsets_and_infeasible_domain(layout):
    p = torch.tensor([[-.12, -.42], [.12, .42], [0., 0.], [-.12, .42], [.12, -.42]])
    lower, upper = torch.tensor([[-.12, -.42]]).expand(5, -1), torch.tensor([[.12, .42]]).expand(5, -1)
    for rank in (0., .25, .5, .999999):
        g = layout.sample_wide_goals(p, lower, upper, .06, torch.full((5,), rank), torch.ones(5))
        assert ((g >= lower-1e-6) & (g <= upper+1e-6)).all()
        assert ((g-p).norm(dim=-1) >= .06-1e-6).all()
    m = layout.ProfRevisionWideLayout.__new__(layout.ProfRevisionWideLayout)
    m.bounds = torch.tensor([[[[-.02, -.03, 0.], [.04, .05, .1]]]]).repeat(1, 17, 1, 1)
    m.workspace_inset = .02
    m.spawn_extra_inset = .06
    lo, hi = m.workspace_bounds(torch.tensor([0]))
    torch.testing.assert_close(lo, torch.tensor([[-.13, -.42]]))
    torch.testing.assert_close(hi, torch.tensor([[.11, .44]]))
    slo, shi = m.spawn_bounds(torch.tensor([0]))
    torch.testing.assert_close(slo, torch.tensor([[-.07, -.36]]))
    torch.testing.assert_close(shi, torch.tensor([[.05, .38]]))
    m.spawn_extra_inset = .13
    with pytest.raises(ValueError, match='no target start area'):
        m.sample_commands(torch.tensor([0]), torch.Generator().manual_seed(42))
    with pytest.raises(ValueError, match='no feasible'):
        layout.sample_wide_goals(torch.zeros(1, 2), torch.full((1, 2), -.01),
                                torch.full((1, 2), .01), .06, torch.zeros(1), torch.zeros(1))


def test_long_goals_keep_full_lane_and_initial_approach_without_convex_hull(layout, monkeypatch, tmp_path):
    import warp as wp
    wp.config.kernel_cache_dir = str(tmp_path/'warp')
    bounds = torch.tensor([[[[-.04, -.04, 0.], [.04, .04, .1]]]]).repeat(3, 17, 1, 1)
    m = layout.ProfRevisionWideLayout(bounds, torch.ones(3, 17), cell_size=.005)
    start = torch.tensor([[-.046, .401], [-.12, -.42], [-.12, .42]])
    goal = torch.tensor([[-.001, -.219], [-.12, .42], [.12, -.42]])
    monkeypatch.setattr(m, 'sample_commands', lambda *a, **k: (start, goal))
    randint = torch.randint
    def count_six(low, high, size, **kwargs):
        return randint(low, high, size, **kwargs).fill_(6)
    monkeypatch.setattr(torch, 'randint', count_six)
    local, yaw, active, delta, requested = m.sample(torch.arange(3), torch.Generator().manual_seed(42))
    assert (requested == 6).all() and (active[:, 1:].sum(-1) == 6).all()
    assert torch.equal(local[:, 0, :2], start) and torch.equal(delta, goal-start)
    # Independent scalar closest-point oracle for every active circle and pair.
    def distance(point, a, b):
        dx, dy = b[0]-a[0], b[1]-a[1]
        t = min(1., max(0., ((point[0]-a[0])*dx+(point[1]-a[1])*dy)/max(dx*dx+dy*dy, 1e-20)))
        return math.hypot(point[0]-a[0]-t*dx, point[1]-a[1]-t*dy)
    radius = math.sqrt(2)*.04
    for row in range(3):
        centers = local[row, active[row], :2].tolist()
        for i, point in enumerate(centers[1:], 1):
            assert .2-abs(point[0]) >= radius+.01-1e-6
            assert .5-abs(point[1]) >= radius+.01-1e-6
            assert distance(point, start[row].tolist(), goal[row].tolist()) >= .04+radius+.02-1e-6
            assert distance(point, start[row].tolist(), [.2, float(start[row, 1])]) >= .04+radius+.02-1e-6
            for previous in centers[1:i]:
                assert math.dist(point, previous) >= 2*radius+.02-1e-6


@pytest.mark.parametrize('device', ['cpu', pytest.param('cuda:0', marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason='CUDA unavailable'))])
def test_reported_long_lane_recovers_six_obstacles_without_redrawing_commands(layout, monkeypatch, tmp_path, device):
    """The reported geometry has no six-body solution on the old 5mm grid."""
    import warp as wp
    wp.config.kernel_cache_dir = str(tmp_path/'warp')
    n = 4
    radii = torch.tensor([.07690194249153137, .07221381366252899, .07047098875045776,
                          .07046078890562057, .0687614381313324, .06418007612228394])
    chosen = torch.tensor([6, 5, 2, 1, 14, 15])
    b = torch.tensor([[[-.03, -.03, 0.], [.03, .03, .1]]]).repeat(n, 17, 1, 1)
    b[:, 0, 0, :2], b[:, 0, 1, :2] = -.04291267873175587, .04291267873175587
    half = (radii-.01)/math.sqrt(2)
    b[:, chosen, 0, :2], b[:, chosen, 1, :2] = -half[None, :, None], half[None, :, None]
    # Asymmetric roots exercise conversion of the recovered circle centers.
    b[:, chosen, :, :2] += torch.tensor([.007, -.009])
    m = layout.ProfRevisionWideLayout(b.to(device), torch.full((n, 17), 1.05, device=device))
    start = torch.tensor([[-.05160277709364891, .3433237671852112]], device=device).expand(n, -1)
    goal = torch.tensor([[-.015125300735235214, -.40799105167388916]], device=device).expand(n, -1)
    command_calls = []
    def commands(*args, **kwargs):
        command_calls.append(1)
        return start, goal
    monkeypatch.setattr(m, 'sample_commands', commands)
    native_rand, native_randint = torch.rand, torch.randint
    def rand(size, **kwargs):
        if tuple(size) == (n, 16):
            priority = torch.ones(size, device=device)
            priority[:, chosen.to(device)-1] = torch.arange(6, device=device)/10
            return priority
        return native_rand(size, **kwargs)
    def randint(low, high, size, **kwargs):
        value = native_randint(low, high, size, **kwargs)
        return value.fill_(6) if (low, high) == (0, 7) else value
    monkeypatch.setattr(torch, 'rand', rand)
    monkeypatch.setattr(torch, 'randint', randint)
    ids = torch.tensor([3, 0, 2, 1], device=device)
    first = m.sample(ids, torch.Generator(device=device).manual_seed(42))
    assert m.last_fallback_count == n
    assert m.last_refined_attempts > 0
    assert len(command_calls) == 1
    second = m.sample(ids, torch.Generator(device=device).manual_seed(42))
    assert all(torch.equal(a, b) for a, b in zip(first, second))
    local, yaw, active, delta, counts = first
    assert torch.equal(local[:, 0, :2], start) and torch.equal(delta, goal-start)
    assert torch.equal(active[:, 1:].sum(-1), counts) and (counts == 6).all()
    assert active[:, chosen].all() and active.sum() == n*7
    def distance(p, a, z):
        d = [z[j]-a[j] for j in (0, 1)]
        t = max(0., min(1., sum((p[j]-a[j])*d[j] for j in (0, 1))/sum(v*v for v in d)))
        return math.hypot(*(p[j]-a[j]-t*d[j] for j in (0, 1)))
    for row in range(n):
        centers = []
        for slot, object_id in enumerate(chosen):
            angle = float(yaw[row, object_id])
            p = local[row, object_id, :2].tolist()
            p[0] += math.cos(angle)*.007-math.sin(angle)*(-.009)
            p[1] += math.sin(angle)*.007+math.cos(angle)*(-.009)
            r = float(radii[slot])
            assert .2-abs(p[0]) >= r-1e-6 and .5-abs(p[1]) >= r-1e-6
            assert min(distance(p, start[row], goal[row]),
                       distance(p, start[row], [.2, float(start[row, 1])])) >= .05291267873175587+r-1e-6
            for previous, radius in centers:
                assert math.dist(p, previous) >= r+radius-1e-6
            centers.append((p, r))


def test_wide_infeasible_packing_saves_replay_inputs(layout, monkeypatch, tmp_path):
    b = torch.tensor([[[-.14, -.14, 0.], [.14, .14, .1]]]).repeat(1, 17, 1, 1)
    b[:, 0, 0, :2], b[:, 0, 1, :2] = -.04, .04
    m = layout.ProfRevisionWideLayout(b, torch.ones(1, 17))
    m.failure_directory = tmp_path
    monkeypatch.setattr(m, 'sample_commands', lambda *a, **k: (torch.zeros(1, 2), torch.tensor([[0., .2]])))
    native = torch.randint
    monkeypatch.setattr(torch, 'randint', lambda *a, **k: native(*a, **k).fill_(6))
    rng = torch.Generator().manual_seed(73)
    before = rng.get_state().clone()
    with pytest.raises(RuntimeError, match='Circle reset has no certified free cell:'):
        m.sample(torch.tensor([0]), rng)
    dump = torch.load(next(tmp_path.glob('circle_layout_failure_*.pt')), weights_only=False)
    for key in ('bounds', 'offset', 'expanded', 'selected', 'requested', 'target', 'goal',
                'draws', 'rng_before', 'rng_after', 'refinement_attempts'):
        assert key in dump
    assert torch.equal(dump['rng_before'], before)
    assert torch.equal(dump['bounds'], b)


def test_wide_fast_path_preserves_results_and_rng(layout):
    b = torch.tensor([[[-.016, -.016, 0.], [.016, .016, .1]]]).repeat(12, 17, 1, 1)
    m = layout.ProfRevisionWideLayout(b, torch.ones(12, 17))
    baseline = layout.ProfRevisionWideLayout(b, torch.ones(12, 17))
    def coarse_only(*args, **kwargs):
        return baseline._retry_circle_cells(*args)
    baseline.select_cells_with_context = coarse_only
    m.sample_batch_size = baseline.sample_batch_size = 3
    for ids in (torch.arange(12), torch.tensor([10, 0, 5])):
        left, right = torch.Generator().manual_seed(14), torch.Generator().manual_seed(14)
        first, second = m.sample(ids, left), baseline.sample(ids, right)
        assert m.last_fallback_count == 0
        assert all(torch.equal(a, b) for a, b in zip(first, second))
        assert torch.equal(left.get_state(), right.get_state())


def test_refined_candidate_sets_above_warp_capacity_match_reference(layout):
    from test_stabilize_sweep import _reference_circle_cell_selection
    points = torch.cartesian_prod(torch.linspace(-.17, .17, 100), torch.linspace(-.47, .47, 200))
    boundary = torch.minimum(.2-points[:, 0].abs(), .5-points[:, 1].abs())
    args = (points, boundary, torch.ones(1, len(points)), torch.tensor([.05]),
            torch.full((1, 6), .025), torch.tensor([6]),
            torch.rand((1, 6, 4), generator=torch.Generator().manual_seed(23)), .001, .00125)
    expected = _reference_circle_cell_selection(*args)
    actual = layout.ProfRevisionWideLayout._select_refined_cells(*args)
    for name in ('indices', 'enabled', 'complete', 'failed_slot'):
        assert torch.equal(getattr(actual, name), getattr(expected, name))


def test_hand_target_goal_reservation_blocks_actual_approach(layout, monkeypatch):
    n = 32
    b = torch.tensor([[[-.012, -.012, 0.], [.012, .012, .1]]]).repeat(n, 17, 1, 1)
    b[:, 0, 0, :2], b[:, 0, 1, :2] = -.04, .04
    m = layout.ProfRevisionWideLayout(b, torch.full((n, 17), 1.05))
    start, goal = torch.zeros(n, 2), torch.tensor([[0., -.2]]).expand(n, -1)
    hand = torch.tensor([[-.10, .32]]).expand(n, -1)
    m.hand_reservation = dict(eef=hand, hand_center=hand,
        hand_half=torch.tensor([[.025, .045]]).expand(n, -1),
        robot_low=torch.zeros(n, 0, 2), robot_high=torch.zeros(n, 0, 2),
        robot_enabled=torch.zeros(n, 0, dtype=torch.bool))
    monkeypatch.setattr(m, 'sample_commands', lambda *a, **k: (start, goal))
    native = torch.randint
    monkeypatch.setattr(torch, 'randint', lambda *a, **k: native(*a, **k).fill_(6))
    local, _, active, _, count = m.sample(torch.arange(n), torch.Generator().manual_seed(341))
    assert (count == 6).all() and (active.sum(-1) == 7).all()
    for row in range(n):
        for p in local[row, active[row], :2][1:]:
            delta = start[row]-hand[row]
            t = ((p-hand[row])*delta).sum()/delta.square().sum()
            distance = (p-hand[row]-t.clamp(0, 1)*delta).norm()
            assert distance >= .025+math.sqrt(2)*.012+.01-1e-6


def test_fixed_external_hand_window_stays_before_base_and_off_center(load_mdp):
    pose = importlib.import_module('_baseline_cpu_pkg.mdp.common.prof_revision_initial_pose')
    params = dict(initial_x_bounds=(-.2, .3), outside_x_bounds=(.25, .50),
        front_y_bounds=(-.45, .45), outside_y_min_m=.12, base_front_margin_m=.05)
    base = torch.full((1000,), .7)
    outside = torch.arange(1000) % 2 == 0
    points = pose.hand_start_candidates(base, outside, torch.Generator().manual_seed(57), params)
    assert (points[..., 0] < base[:, None]-.05).all()
    assert ((points[outside, :, 0] >= .25) & (points[outside, :, 0] <= .50)).all()
    assert ((points[~outside, :, 0] >= -.2) & (points[~outside, :, 0] <= .2)).all()
    assert (points[outside, :, 1].abs() >= .12).all()
    assert points[..., 1].abs().max() <= .45
    with pytest.raises(ValueError, match='in front of the robot base'):
        pose.hand_start_candidates(torch.full((1000,), .28), outside,
                                  torch.Generator().manual_seed(57), params)


def test_triangle_reservation_includes_interior_and_degenerate_hulls(layout):
    points = torch.tensor([[.02, .02], [.15, .15], [.05, 0.], [.2, 0.]])
    a, b, c = torch.tensor([[0., 0.]]), torch.tensor([[.1, 0.]]), torch.tensor([[0., .1]])
    distance = layout.ProfRevisionWideLayout.triangle_distance(points, a, b, c)
    torch.testing.assert_close(distance[0], torch.tensor([0., math.sqrt(.02), 0., .1]))
    degenerate = layout.ProfRevisionWideLayout.triangle_distance(points, a, b, a)
    torch.testing.assert_close(degenerate[0], torch.tensor([.02, math.hypot(.05, .15), 0., .1]))


def test_exterior_hand_transit_rejects_shelf_lip_and_side_post(load_mdp):
    pose = importlib.import_module('_baseline_cpu_pkg.mdp.common.prof_revision_initial_pose')
    eef = torch.tensor([[.4, .3, 1.2], [.4, .3, 1.2], [.4, .3, 1.2]])
    half = torch.tensor([[.06, .04, .08]])
    target = torch.tensor([[0., .2]]).expand(3, -1)
    goal = torch.tensor([[0., -.2], [0., .48], [0., -.2]])
    # Row0 clears both; row1 hits a side post at its endpoint; row2 is too low
    # to cross the shelf front lip even though its initial outside pose is free.
    low, high = eef-half, eef+half
    low[2, 2], high[2, 2] = .99, 1.15
    sl = torch.tensor([[.2, -.5, 1.01], [-.2, .455, 0.]])
    sh = torch.tensor([[.204, .5, 1.05], [.2, .505, 1.8]])
    actual = pose.swept_hand_shelf_clear(low, high, eef, target, goal, sl, sh)
    assert actual.tolist() == [True, False, False]


@pytest.mark.parametrize('exhausted', [False, True])
def test_joint_scene_recovers_unreachable_hand_without_reducing_population(layout, load_mdp, monkeypatch, tmp_path, exhausted):
    pose = importlib.import_module('_baseline_cpu_pkg.mdp.common.prof_revision_initial_pose')
    b = torch.tensor([[[-.012, -.012, 0.], [.012, .012, .1]]]).repeat(1, 17, 1, 1)
    b[:, 0, 0, :2], b[:, 0, 1, :2] = -.04, .04
    m = layout.ProfRevisionWideLayout(b, torch.full((1, 17), 1.05))
    m.failure_directory = tmp_path
    env = SimpleNamespace(num_envs=1, _fast_layout=m,
        _revision_layout_rng=torch.Generator().manual_seed(43),
        _goal_reset_rng=torch.Generator().manual_seed(93))
    calls = []
    def hand(*args):
        calls.append(1)
        point = torch.tensor([[.4, .2, 1.2]])
        data = dict(pose=point, angles=torch.zeros(1, 6), pe=torch.zeros(1), re=torch.zeros(1),
            condition=torch.full((1,), 10.), complete=torch.tensor([not exhausted and len(calls) > 4]), tested=8)
        reservation = dict(eef=point[:, :2], hand_center=point[:, :2], hand_half=torch.full((1, 2), .02),
            robot_low=torch.zeros(1, 0, 2), robot_high=torch.zeros(1, 0, 2),
            robot_enabled=torch.zeros(1, 0, dtype=torch.bool))
        return data, reservation
    monkeypatch.setattr(pose, 'select_hand_start', hand)
    native = torch.randint
    monkeypatch.setattr(torch, 'randint', lambda *a, **k: native(*a, **k).fill_(6))
    position, rotation = torch.zeros(1, 3), torch.tensor([[1., 0., 0., 0.]])
    args = (env, torch.tensor([0]), position, position, rotation,
        position, rotation, rotation, {'outside_fraction': .5},
        dict(spawn_radius=None, excluded_x_half_angle=0., max_goal_distance=None))
    if exhausted:
        with pytest.raises(RuntimeError, match='budget exhausted'):
            pose.sample_hand_aware_scene(*args)
        assert len(calls) == 128
        dump = torch.load(next(tmp_path.glob('hand_scene_failure_*.pt')), weights_only=False)
        assert dump['plan'][2][0] == 6
        assert 'initial_plan' in dump and 'base_pos' in dump and 'pose' in dump
        assert m.hand_reservation is None and not hasattr(m, 'refinement_budget')
        return
    result = pose.sample_hand_aware_scene(*args)
    assert result[2][:, 1:].sum() == result[4][0] == 6
    assert env._initial_pose_metrics['Reset/hand_command_resamples'] >= 1.
    assert m.hand_reservation is None and not hasattr(m, 'refinement_budget')


def test_obb_sat_cross_axes_and_gap_margin(real_hand):
    m, *_ = real_hand
    q = torch.tensor([[1., 0, 0, 0.]])
    half = torch.tensor([[.1, .02, .03]])
    a, b = torch.zeros(1, 3), torch.tensor([[.2025, 0., 0.]])
    assert m.separated_obbs(a, q, half, b, q, half, .002).all()
    assert not m.separated_obbs(a, q, half, b, q, half, .003).any()
    b[:] = torch.tensor([.08, .08, 0.])
    qb = torch.tensor([[math.cos(math.pi/8), 0., 0., math.sin(math.pi/8)]])
    # Both long rotated boxes cross the same point.
    assert not m.separated_obbs(a, qb, half, b, qb, half).any()


def test_real_hand_mimic_wide_flexion_and_conservative_self_clear(real_hand):
    m, env, model, d = real_hand
    s = m.InitialHandRandomizer(env, model)
    assert s.self_clear(d['default_joint_pos']).all()
    n = 1024
    identity = torch.tensor([1., 0, 0, 0.]).expand(n, -1)
    result = s.sample(d['args'][-1].expand(n, -1), identity, identity, torch.Generator().manual_seed(7), params())
    q, hand, u, rpy, tilt, clear = result
    assert clear.any() and tilt.any()
    assert (u[:, 1:5] > .5).any() and u[:, 5].max() <= .15
    assert ((q.norm(dim=-1)-1).abs() < 1e-5).all()
    assert torch.allclose(hand[:, 5], hand[:, 4]*1.0843)
    # A deliberately excessive curl/opposition must exercise pair rejection.
    closed = d['default_joint_pos'].clone()
    closed[:, s.hand_ids] = (s.upper[s.mimic]*s.ratios)[None]
    assert not s.self_clear(closed).any()
    # Independently compare tip FK between open and a valid strongly curled hand.
    index = ((u[:, 1:5].max(-1).values > .5) & clear & tilt).nonzero()[0, 0]
    joints = d['default_joint_pos'].clone()
    joints[:, s.hand_ids] = hand[index]
    p0, _ = model.link_poses(d['default_joint_pos'], torch.zeros(1, 3), identity[:1])
    p1, _ = model.link_poses(joints, torch.zeros(1, 3), identity[:1])
    names = [p.rsplit('/', 1)[-1] for p in model.paths]
    tips = [names.index(f'inspire_{finger}_force_sensor_3') for finger in ('index', 'middle', 'ring', 'little')]
    assert (p1[:, tips]-p0[:, tips]).norm(dim=-1).max() > .08


def test_orientation_frame_tilt_and_zero_ranges(real_hand):
    m, env, model, d = real_hand
    s = m.InitialHandRandomizer(env, model)
    identity = torch.tensor([[1., 0, 0, 0.]])
    settings = params()
    settings['orientation_bounds_deg'] = (0., 0., 0.)
    q, *_ = s.sample(d['args'][-1], identity, identity, torch.Generator().manual_seed(8), settings)
    assert torch.allclose(q, d['args'][-1], atol=1e-6)
    # Roll10 + pitch5 exceeds the combined 10 degree tilt limit.
    assert math.degrees(math.acos(math.cos(math.radians(10))*math.cos(math.radians(5)))) > 10


def test_random_posture_repeats_and_quaternion_matches_declared_frame(real_hand):
    m, env, model, d = real_hand
    s = m.InitialHandRandomizer(env, model)
    n = 64
    base = torch.tensor([math.cos(.2), 0., 0., math.sin(.2)]).expand(n, -1)
    shelf = torch.tensor([math.cos(.3), 0., 0., math.sin(.3)]).expand(n, -1)
    args = (d['args'][-1].expand(n, -1), base, shelf)
    first = s.sample(*args, torch.Generator().manual_seed(9), params())
    second = s.sample(*args, torch.Generator().manual_seed(9), params())
    assert all(torch.equal(a, b) for a, b in zip(first, second))
    q, _, _, rpy, tilt, _ = first
    # An independent matrix rotation construction checks local R/P and shelf yaw.
    def rx(a):
        c, z = math.cos(a), math.sin(a)
        return torch.tensor([[1., 0., 0.], [0., c, -z], [0., z, c]])
    def ry(a):
        c, z = math.cos(a), math.sin(a)
        return torch.tensor([[c, 0., z], [0., 1., 0.], [-z, 0., c]])
    def rz(a):
        c, z = math.cos(a), math.sin(a)
        return torch.tensor([[c, -z, 0.], [z, c, 0.], [0., 0., 1.]])
    c = m.matrix_from_quat(s.hand_in_eef)
    default = m.matrix_from_quat(d['args'][-1][0])
    for i in range(n):
        roll, pitch, yaw = rpy[i].tolist()
        expected = rz(-.4)@rz(yaw)@rz(.4)@default@c@ry(pitch)@rx(roll)@c.T
        torch.testing.assert_close(m.matrix_from_quat(q[i]), expected, atol=1e-6, rtol=1e-5)
        assert bool(tilt[i]) == (math.cos(roll)*math.cos(pitch) >= math.cos(math.radians(10)))


@pytest.mark.parametrize('block_all', [False, True])
def test_real_warp_selector_carries_posture_through_grid_recovery(real_hand, monkeypatch, tmp_path, block_all):
    import warp as wp
    wp.config.kernel_cache_dir = str(tmp_path/'warp')
    m, env, model, d = real_hand
    warp = importlib.import_module('_baseline_cpu_pkg.mdp.common.wrench_refactor_warp_ik')
    chain = SimpleNamespace(offset_pos=torch.tensor(d['offset_pos']), offset_quat=torch.tensor(d['offset_quat']))
    chain.joints = [(*f, int(axis), int(column)) for f, axis, column in zip(zip(*d['ik']['frames']), d['ik']['axes'], d['ik']['columns'])]
    env._fast_ik = warp.WarpResetArmIK(chain)
    if block_all:
        env.cfg = SimpleNamespace(log_dir=str(tmp_path))
        monkeypatch.setattr(model, 'clear_boxes', lambda low, *args: torch.zeros(len(low), dtype=torch.bool))
        solve = env._fast_ik.solve
        attempts = []
        def counted(*a):
            attempts.append(len(a[0]))
            return solve(*a)
        monkeypatch.setattr(env._fast_ik, 'solve', counted)
        with pytest.raises(RuntimeError, match='budget exhausted'):
            m.select_initial_pose(env, *d['args'], params())
        assert sum(attempts) == 257 and len(attempts) == 5
        dump = torch.load(next(tmp_path.glob('initial_pose_failure_*.pt')), weights_only=False)
        assert dump['failed_env_ids'].tolist() == [0]
        assert 'rng_before' in dump and torch.equal(dump['local'], d['args'][1])
        return
    clear = model.clear_boxes
    calls = 0
    def delay(*a):
        nonlocal calls
        calls += 1
        answer = clear(*a)
        return torch.zeros_like(answer) if calls <= 2 else answer
    monkeypatch.setattr(model, 'clear_boxes', delay)
    selected, angles, pe, re = m.select_initial_pose(env, *d['args'], params())
    assert pe.max() < .0005 and re.max() < .003
    assert env._initial_pose_metrics['Reset/pose_grid_recovery_fraction'] == 1.
    # Reconstruct full hand FK for the exact selected finger values.
    joints = d['default_joint_pos'].clone()
    joints[:, d['arm_ids']] = angles
    joints[:, env._initial_hand_randomizer.hand_ids] = env._initial_pose_hand_targets
    assert env._initial_hand_randomizer.self_clear(joints).all()
    assert (env._initial_pose_hand_drive > .3).any()
    assert torch.isfinite(env._initial_pose_selected_quat_base).all()
    ik = importlib.import_module('_baseline_cpu_pkg.mdp.common.wrench_refactor_ik')
    # The captured Warp fixture encodes fixed columns as -1; Torch FK uses None.
    torch_chain = SimpleNamespace(offset_pos=chain.offset_pos, offset_quat=chain.offset_quat,
        joints=[(*j[:4], j[4] if j[5] >= 0 else None, j[5] if j[5] >= 0 else None) for j in chain.joints])
    actual_pos, actual_quat = ik.ResetArmIK.forward(torch_chain, angles)
    relative = m.quat_mul(m.quat_conjugate(env._initial_pose_selected_quat_base), actual_quat)
    assert (2*torch.atan2(relative[:, 1:].norm(dim=-1), relative[:, 0].abs()) < .003).all()
    desired_world = d['args'][9]+m.quat_apply(d['args'][10], selected)
    actual_world = d['args'][7]+m.quat_apply(d['args'][8], actual_pos)
    assert (actual_world-desired_world).norm(dim=-1).max() < .0005
