"""V7 direction boundaries, observable-center alignment, and fused geometry."""
import importlib
import math
from types import SimpleNamespace

import pytest
import torch


def module(name):
    return importlib.import_module('_baseline_cpu_pkg.mdp.common.'+name)


@pytest.mark.parametrize('yaw', [0., math.pi / 2, math.pi, -math.pi / 2, .37])
def test_pull_rear_sector_and_height(load_mdp, tensor_math, yaw):
    gap = module('prof_revision_geometry').pull_finger_gap
    edge = .04 * math.sqrt(3.)
    # The +/-60 degree rays intersect the rear X face before the Y faces.
    tips = torch.tensor([[-.04, 0., 0.], [-.04, edge, .06], [-.04, -edge, -.06],
                         [-.04, edge + .01, .06], [-.04, 0., -.07], [.04, 0., 0.],
                         [-.05, 0., .07], [0., 0., 0.]])
    n = len(tips)
    center = torch.tensor([.2, -.1, .4]).expand(n, 3)
    rot = torch.tensor([math.cos(yaw / 2), 0., 0., math.sin(yaw / 2)]).expand(n, 4)
    goal = center + tensor_math.quat_apply(rot, torch.tensor([.1, 0., 0.]).expand(n, 3))
    pos = center[:, None].repeat(1, 5, 1) + 1.
    pos[:, 4] = center + tensor_math.quat_apply(rot, tips)
    size = torch.tensor([.08, .20, .20]).expand(n, 3)
    torch.testing.assert_close(gap(pos, center, rot, size, goal),
        torch.tensor([0., 0., 0., .01, .01, .08, math.sqrt(2.) * .01, .04]), atol=1e-6, rtol=0.)
    torch.testing.assert_close(gap(pos, center, rot, size, center), torch.full((n,), .15))


def test_pull_sector_rotates_with_goal_and_covers_adjacent_faces(load_mdp):
    gap = module('prof_revision_geometry').pull_finger_gap
    goal = torch.tensor([[1., 0.], [-1., 0.], [0., 1.], [0., -1.], [1., 1.], [1., 1.]])
    tips = torch.tensor([[-.03, .04, 0.], [.03, -.04, 0.], [-.04, -.03, 0.],
                         [.04, .03, 0.], [-.04, 0., 0.], [0., -.04, 0.]])
    result = gap(tips[:, None].expand(-1, 5, -1), torch.zeros(6, 3),
                 torch.tensor([1., 0., 0., 0.]).expand(6, 4), torch.full((6, 3), .08), goal)
    torch.testing.assert_close(result, torch.zeros(6), atol=1e-6, rtol=0.)


def test_pull_finger_record_and_dt(load_mdp):
    rewards = importlib.import_module('_baseline_cpu_pkg.mdp.reward_functions.prof_revision')
    env = SimpleNamespace(_pull_best_gap=torch.tensor([.150, .060]), step_dt=.02)
    total = torch.zeros(2)
    for value, expected in [(.151, 0.), (.150, 0.), (.149, .001), (.01, .139),
                            (.02, 0.), (.01, 0.), (.006, .004), (.005, .001), (.004, 0.)]:
        env._pull_gap = torch.tensor([value, .06])
        delta = rewards.finger_reaching(env) * env.step_dt
        torch.testing.assert_close(delta, torch.tensor([expected, 0.]), atol=1e-7, rtol=0.)
        total += 15 * delta
    torch.testing.assert_close(total, torch.tensor([2.175, 0.]))


def test_pull_hook_requires_all_conditions_and_pays_once(load_mdp):
    rewards = importlib.import_module('_baseline_cpu_pkg.mdp.reward_functions.prof_revision')
    yes = torch.ones(8, dtype=torch.bool)
    contacts = SimpleNamespace(contact=yes.clone(), all_valid=yes.clone())
    state = SimpleNamespace(contact_recognized=yes.clone(), alignment=torch.full((8,), .3))
    fall = ~yes
    env = SimpleNamespace(_pull_gap=torch.full((8,), .010), _pull_hook_paid=~yes, step_dt=.02,
                          _stabilize_contacts=contacts, _stabilize_state=state,
                          termination_manager=SimpleNamespace(get_term=lambda name: fall))
    env._pull_gap[1] = .01001
    contacts.contact[2] = contacts.all_valid[3] = state.contact_recognized[4] = False
    state.alignment[5] = .29999
    fall[6] = True
    env._pull_gap[7] = .00999
    first = rewards.hook_formation(env) * env.step_dt * .5
    torch.testing.assert_close(first, torch.tensor([.5, 0., 0., 0., 0., 0., 0., .5]))
    assert not rewards.hook_formation(env).any()
    fall[6] = False
    assert rewards.hook_formation(env).nonzero().flatten().tolist() == [6]


@pytest.mark.parametrize('angle,rear', [(-180, True), (-165, True), (-164.99, False),
    (-15, False), (-.000001, False), (0, False), (.000001, False), (15, False),
    (164.99, False), (165, True), (180, True)])
def test_negative_x_closed_sector(load_mdp, angle, rear):
    m = module('prof_final_spawn_directions')
    a = math.radians(angle)
    assert bool(m.negative_x_goal(torch.zeros(1, 2), torch.tensor([[math.cos(a), math.sin(a)]]))) == rear


def test_dorsal_and_palm_equal_and_perpendicular_zero(load_mdp):
    m = module('prof_final_pad_alignment')
    toward = torch.tensor([[[0., 0., 1.]]]).expand(4, 12, -1)
    normal = toward.clone()
    normal[1] *= -1.
    normal[2] = torch.tensor([1., 0., 0.])
    normal[3] = 0.
    torch.testing.assert_close(m.pad_alignment_mean(normal, toward), torch.tensor([1., 1., 0., 0.]))
    assert torch.equal(m.pad_alignment_mean(normal, torch.zeros_like(toward)), torch.zeros(4))


def test_reward_tracks_clean_visible_snapshot_and_ignores_perception_noise(load_mdp):
    m = module('prof_final_pad_alignment')
    robot = SimpleNamespace(data=SimpleNamespace(body_link_pos_w=torch.zeros(3, 12, 3),
        body_link_quat_w=torch.tensor([1., 0., 0., 0.]).expand(3, 12, 4)))
    env = SimpleNamespace(scene={'robot': robot}, _alignment_pad_ids=torch.arange(12),
        _alignment_pad_offsets=torch.zeros(12, 3), _obb_target_pos_w=torch.tensor([[0., 0., 1.]]).expand(3, -1).clone(),
        _perceived_target_pos_w=torch.tensor([[1., 0., 0.]]).expand(3, -1).clone(),
        _obb_live_pos_w=torch.zeros(3, 3), _formation=torch.full((3,), -1.))
    m.update_pad_alignment(env, torch.tensor([1]))
    torch.testing.assert_close(env._formation, torch.tensor([-1., 1., -1.]))
    env._obb_live_pos_w[:] = 500.
    env._perceived_target_pos_w[:] = 600.
    m.update_pad_alignment(env, torch.tensor([1]))
    assert env._formation[1] == 1.
    env._obb_target_pos_w[1] = torch.tensor([1., 0., 0.])
    m.update_pad_alignment(env, torch.tensor([1]))
    assert env._formation[1] == 0.


def test_rear_candidates_use_both_y_sides_and_x_before_center(load_mdp):
    m = module('prof_revision_initial_pose')
    n = 128
    target = torch.tensor([[0., .05, 1.]]).expand(n, -1)
    goal = torch.tensor([[-.1, .05]]).expand(n, -1)
    p = dict(initial_x_bounds=(-.2, .3), outside_x_bounds=(.28, .3), front_y_bounds=(-.45, .45),
             base_front_margin_m=.05, outside_y_min_m=.1, opposite_push_side=True,
             four_direction_hand_start=True, outside_reference=True, lateral_offset=(.1, .18))
    xy = m.hand_start_candidates(torch.full((n,), .6), torch.zeros(n, dtype=torch.bool),
        torch.Generator().manual_seed(42), p, 8, target=target, goal=goal)
    assert (xy[..., 0] < target[:, None, 0]).all()
    assert (xy[..., 1] > .05).any() and (xy[..., 1] < .05).any()


def test_direction_rule_uses_eef_x_not_whole_hand_x_gap(load_mdp):
    m = module('prof_final_spawn_directions')
    eef = torch.tensor([[-.001, .2], [-.001, -.2], [.001, 0.]])
    center, half = torch.zeros(3, 3), torch.full((3, 3), .04)
    goal = torch.tensor([[-.1, 0.]]).expand(3, -1)
    assert m.direction_start_valid(eef, eef-.1, eef+.1, center, half, goal).tolist() == [True, True, False]


def test_fused_circle_packing_matches_torch_reference(load_mdp):
    m = module('prof_final_goal_spawn_layout')
    n = 16
    bounds = torch.zeros(n, 17, 2, 3)
    bounds[..., 0, :] = torch.tensor([-.025, -.045, 0.])
    bounds[..., 1, :] = torch.tensor([.035, .055, .09])
    layout = m.GoalSpawnV7Layout(bounds, torch.full((n, 17), 1.05), spawn_extra_inset=0.)
    rng = torch.Generator().manual_seed(137)
    start = torch.rand(n, 2, generator=rng)*torch.tensor([.1, .4])
    goal = start+torch.tensor([-.05, .07])
    reservation = dict(eef=start+torch.tensor([.1, -.15]), hand_center=start+torch.tensor([.1, -.15]),
        hand_half=torch.tensor([[.045, .065]]).expand(n, -1), robot_low=torch.full((n, 2, 2), .15),
        robot_high=torch.full((n, 2, 2), .19), robot_enabled=torch.ones(n, 2, dtype=torch.bool))
    layout.hand_reservation = reservation
    points = torch.rand(512, 2, generator=rng)*torch.tensor([.4, 1.])-torch.tensor([.2, .5])
    requested = torch.arange(n)%7
    selected = torch.arange(1, 7).expand(n, -1)
    centers, active, complete = m.pack_circles(points, start, goal, layout.radius, layout.expanded,
        requested, selected, reservation, layout.cell_margin)
    border = torch.minimum(.2-points[:, 0].abs(), .5-points[:, 1].abs())
    tr = layout.expanded[:, 0]
    red = layout.obstacle_distance(points, start, goal, tr, torch.arange(n))-tr[:, None]
    ref = torch.zeros_like(centers)
    ref[:, 0] = start
    mask = torch.zeros_like(active)
    mask[:, 0] = True
    done = torch.ones(n, dtype=torch.bool)
    rows = torch.arange(n)
    for k in range(6):
        slot = selected[:, k]
        r = layout.radius[rows, slot]
        valid = (border >= r[:, None]) & (red >= .5*r[:, None])
        for j in range(k+1):
            prev = torch.zeros_like(slot) if j == 0 else selected[:, j-1]
            distance = (points[None]-ref[rows, prev, None]).norm(dim=-1)
            required = layout.expanded[rows, slot]+layout.expanded[rows, prev]+layout.cell_margin
            valid &= ~mask[rows, prev, None] | (distance >= required[:, None])
        needed = k < requested
        found = valid.any(-1) & needed & done
        ref[rows, slot] = points[valid.long().argmax(-1)]
        mask[rows, slot] = found
        done &= found | ~needed
    assert torch.equal(active, mask)
    assert torch.equal(complete, done)
    torch.testing.assert_close(centers[active], ref[mask], atol=0., rtol=0.)
    # Exhausting every candidate is an ordinary failed row, never an exception.
    _, _, empty_done = m.pack_circles(points[:1]*0., start, goal, layout.radius, layout.expanded,
        torch.full((n,), 6), selected, reservation, layout.cell_margin)
    assert not empty_done.any()
    if torch.cuda.is_available():
        cuda = m.pack_circles(*(x.cuda() for x in (points, start, goal, layout.radius, layout.expanded,
            requested, selected)), {k:v.cuda() for k,v in reservation.items()}, layout.cell_margin)
        assert torch.equal(cuda[1].cpu(), active) and torch.equal(cuda[2].cpu(), complete)
        torch.testing.assert_close(cuda[0].cpu()[active], centers[active], atol=0., rtol=0.)


def test_pull_v5_penalties_follow_absolute_iteration(load_mdp, monkeypatch):
    import sys
    monkeypatch.setattr(sys.modules['isaaclab.managers'], 'CurriculumTermCfg', SimpleNamespace, raising=False)
    make_terms = importlib.import_module('_baseline_cpu_pkg.mdp.curricula.final').pull_obstacle_penalty_curriculum
    weights = {'obstacle_contact': -.12, 'obstacle_displacement': -1.5}
    rewards = SimpleNamespace(**{name: SimpleNamespace(weight=w) for name, w in weights.items()})
    terms = make_terms(rewards)
    assert set(terms) == {name+'_weight' for name in weights}
    live = {name: SimpleNamespace(weight=w) for name, w in weights.items()}
    manager = SimpleNamespace(get_term_cfg=live.__getitem__, set_term_cfg=live.__setitem__)
    env = SimpleNamespace(reward_manager=manager)
    # Check each side of each milestone, partial resets and checkpoint jumps.
    milestones = range(5_000, 20_001, 2_500)
    for iteration in [0, *(i+d for i in milestones for d in (-1, 0)), 30_000, 5_000, 0, 17_500]:
        env.learning_iteration = iteration
        fraction = .1+.9*sum(iteration >= i for i in milestones)/7
        for ids in (None, [1, 3]):
            for term in terms.values():
                term.func(env, ids, **term.params)
            for name, weight in weights.items():
                assert live[name].weight == pytest.approx(weight*fraction)
                assert getattr(rewards, name).weight == weight


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
def test_pull_shared_sector_union(load_mdp, device):
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    m = module('prof_final_goal_spawn_layout')
    # 20 mm target + 120 mm extension, with 20 mm obstacles.
    sine, cosine = math.sin(math.pi/3), math.cos(math.pi/3)
    sector = (.12, sine, cosine)
    start = torch.tensor([[0., -.08]], device=device)
    goal = start+start.new_tensor([[.09, .0]])
    hand = start+start.new_tensor([[0., -.17]])
    box = hand[:, None]
    reservation = dict(eef=hand, hand_center=hand, hand_half=torch.zeros_like(hand),
                       robot_low=box, robot_high=box, robot_enabled=torch.zeros(1, 1, dtype=torch.bool, device=device))
    radii = start.new_full((1, 17), .02)
    count = torch.ones(1, dtype=torch.long, device=device)

    def allowed(x, y, scale=1., shape=sector):
        point = start+start.new_tensor([[x, y]])
        return m.pack_circles(point, start, goal, radii, radii, count, count[:, None],
                              reservation, .0, scale, shape)[2].item()

    assert allowed(0., .11, shape=None) and not allowed(0., .11)
    assert allowed(-.12, -.06)  # No mirrored ban on the viewer's left.
    assert not allowed(.09, 0.)  # The original goal lane remains reserved.
    assert not allowed(0., .179, 2.) and allowed(0., .181, 2.)
    assert not allowed(0., .149, .5) and allowed(0., .151, .5)
    # Probe both finite edges and the circular cap around each edge endpoint.
    for sign in (-1, 1):
        for along, normal in ((.12, .019), (.12, .021), (.152, .012), (.157, .012)):
            x, y = sign*(along*sine+normal*cosine), along*cosine-normal*sine
            expected = math.hypot(max(0., along-.14), normal)
            distance = m.right_sector_distance(start.new_tensor([[x, y]]), radii[:, 0], sector)
            assert distance.item() == pytest.approx(expected, abs=1.e-6)
            assert allowed(x, y) == (expected >= .02)

    # Use exactly representable lengths to check equality at a tangent.
    start.zero_()
    radii[0, 0], radii[0, 1] = .03125, .015625
    arc = (.09375, sine, cosine)
    assert not allowed(0., .140624, shape=arc)
    assert allowed(0., .140625, shape=arc)
    assert allowed(0., .140626, shape=arc)


def test_pull_shared_optional_left_slot(load_mdp, monkeypatch):
    m = module('prof_final_goal_spawn_layout')
    n = 7
    bounds = torch.zeros(n, 17, 2, 3)
    bounds[..., 0, :] = torch.tensor([-.02, -.025, 0.])
    bounds[..., 1, :] = torch.tensor([.03, .025, .08])
    layout = m.GoalSpawnV7Layout(bounds, torch.ones(n, 17), spawn_extra_inset=0.)
    layout.forbidden_scale = 1.5
    layout.right_sector = (.12, math.sin(math.pi/3), math.cos(math.pi/3))
    ids = torch.arange(n)
    root = torch.zeros(n, 17, 3)
    yaw = torch.zeros(n, 17)
    yaw[:, 1:] = math.pi/2  # Off-center bounds require a rotated root correction.
    active = torch.zeros(n, 17, dtype=torch.bool)
    active[:, 0] = True
    root[1, 0, 1] = -.43  # No space on the left.
    active[2, 7] = True
    root[2, 7, 1] = -.13  # Reuse a compliant existing center.
    active[5, 1:11] = True
    root[5, 1:11, :2] = torch.cartesian_prod(torch.linspace(-.15, .15, 5), torch.tensor([.2, .35]))
    h = torch.tensor([[0., .3]]).repeat(n, 1)
    h[3, 1] = -.3  # Only the projected path is obstructed.
    h[4, 1] = -.13  # Initial hand clearance cannot be waived.
    arm = torch.zeros(n, 1, dtype=torch.bool)
    arm[6] = True
    hand = dict(eef=h, hand_center=h, hand_half=torch.full_like(h, .05),
                robot_low=torch.full((n, 1, 2), -.2), robot_high=torch.zeros(n, 1, 2),
                robot_enabled=arm)
    original, mask = root.clone(), active.clone()
    args = (layout, ids, root, yaw, active, torch.tensor([[.1, 0.]]).expand(n, -1), hand,
            torch.Generator().manual_seed(33), .02, .2)
    slot, exception = m.place_left_obstacle(*args)
    assert slot.gt(0).tolist() == [True, False, True, True, False, True, False]
    assert slot[2] == 7 and exception.nonzero().flatten().tolist() == [3]
    assert active[:, 1:].sum(1).tolist() == [1, 0, 1, 1, 0, 10, 0]
    torch.testing.assert_close(root[[1, 2, 4, 6]], original[[1, 2, 4, 6]])
    assert torch.equal(root[:, 0], original[:, 0])
    picked = ids[slot > 0]
    gap = -root[picked, slot[picked], 1]-.005-layout.radius[picked, 0]-layout.radius[picked, slot[picked]]
    assert torch.all((gap >= .029999) & (gap <= .080001))

    observer = module('prof_final_spawn_observer')
    observe = observer.observe_goal_spawn_volume_batch

    def hidden(*args):
        target, obs, valid, sources, status = observe(*args)
        return target, obs, valid.zero_(), sources, status

    monkeypatch.setattr(observer, 'observe_goal_spawn_volume_batch', hidden)
    root.copy_(original)
    active.copy_(mask)
    slot, exception = m.place_left_obstacle(*args)
    assert (slot == -1).all() and not exception.any()
    assert torch.equal(root, original) and torch.equal(active, mask)


def test_after_final_v1_pull_sector_and_parent_sampling(load_mdp):
    m = module('prof_final_goal_spawn_layout')
    bounds = torch.zeros(512, 17, 2, 3)
    bounds[..., 1, :] = torch.tensor([.04, .04, .08])
    layout = m.GoalSpawnV7Layout(bounds, torch.ones(512, 17), spawn_extra_inset=0.)
    ids = torch.arange(0, 512, 2)
    start, goal = layout.sample_commands(ids, torch.Generator().manual_seed(42), pull_half_angle_deg=15.)
    delta = goal - start
    angle = torch.atan2(delta[:, 1], delta[:, 0]).rad2deg()
    assert -15.0001 <= angle.min() < -14 and 14 < angle.max() <= 15.0001
    assert ((delta.norm(dim=1) >= .049999) & (delta.norm(dim=1) <= .150001)).all()
    low, high = layout.workspace_bounds(ids)
    assert ((goal >= low - 1e-6) & (goal <= high + 1e-6)).all()
    start, goal = layout.sample_commands(ids, torch.Generator().manual_seed(42))
    assert (goal[:, 0] < start[:, 0]).any()


def test_after_final_v1_partial_packing_preserves_valid_prefix(load_mdp, monkeypatch):
    m = module('prof_final_goal_spawn_layout')
    bounds = torch.zeros(2, 17, 2, 3)
    bounds[..., 1, :] = torch.tensor([.02, .02, .08])
    layout = m.GoalSpawnV7Layout(bounds, torch.ones(2, 17), spawn_extra_inset=0.)
    ids, rng = torch.arange(2), torch.Generator().manual_seed(42)
    target, goal = layout.sample_commands(ids, rng)
    layout.radius[0, 4] = 1.  # Cannot fit in the workspace.
    layout.hand_reservation = dict(eef=torch.ones(2, 2), hand_center=torch.ones(2, 2),
        hand_half=torch.full((2, 2), .04), robot_low=torch.ones(2, 1, 2),
        robot_high=torch.ones(2, 1, 2), robot_enabled=torch.zeros(2, 1, dtype=torch.bool))
    status = torch.zeros(2, dtype=torch.long)
    monkeypatch.setattr(module('prof_final_spawn_observer'), 'observe_goal_spawn_volume_batch',
                        lambda *args: (status,))
    args = (ids, rng, target, goal, torch.full((2,), 10), torch.arange(1, 11).expand(2, -1),
            torch.zeros(2, 10))
    layout.allow_partial_packing = True
    _, _, active, accepted = layout.pack(*args)
    assert active[:, 1:].sum(1).tolist() == [3, 10]
    assert active[0, :4].all() and accepted.all()
    status[0] = 1
    assert layout.pack(*args)[-1].tolist() == [False, True]


def test_after_final_v1_sweep_round_trip(load_mdp):
    rewards = importlib.import_module('_baseline_cpu_pkg.mdp.reward_functions.prof_revision')
    state = SimpleNamespace(precision_positive=torch.tensor([.01, .01, .01, .01, 0.]),
                            precision_retreat=torch.full((5,), .01))
    env = SimpleNamespace(_stabilize_state=state, step_dt=.02, _formation=torch.tensor([0., .5, 1., 5., 1.]))
    forward = 100 * rewards.formation_sweep_progress(env) * env.step_dt
    backward = 200 * rewards.precision_sweep_retreat(env) * env.step_dt
    torch.testing.assert_close(forward, torch.tensor([1., 1.5, 2., 2., 0.]))
    assert (forward <= backward).all()


@pytest.mark.parametrize('iteration,scale,staged', [
    (None, None, False), (0, 1.5, False), (5000, 1., False), (10000, .5, False), (90000, .5, False),
    (0, 1.5, True), (5000, 1.5, True), (7499, 1.5, True), (7500, 1.1, True),
    (9999, 1.1, True), (10000, .7, True), (12499, .7, True), (12500, .6, True),
    (14999, .6, True), (15000, .5, True), (90000, .5, True),
])
@pytest.mark.parametrize('failure', ['hand', 'packing', 'dense_visibility'])
def test_scene_search_resamples_past_old_budgets_without_losing_good_rows(
        load_mdp, monkeypatch, failure, iteration, scale, staged):
    m = module('prof_final_revision_spawn')
    calls, packed = [], []
    budgets = []
    class Layout:
        spawn_z = torch.ones(2, 17)
        target_yaw = torch.zeros(2)
        hand_reservation = None
        last_visibility_rejections = torch.tensor(0)
        def sample_commands(self, ids, generator, **kwargs):
            return torch.zeros(len(ids), 2), torch.tensor([[-.1, 0.]]).expand(len(ids), -1).clone()
        def pack(self, ids, generator, target, goal, requested, selected, yaw, *args):
            packed.append(ids.clone())
            done = torch.ones(len(ids), dtype=torch.bool)
            if failure == 'dense_visibility':
                assert selected.shape == yaw.shape == (len(ids), 10)
                budgets.append(requested.tolist())
                done[ids == 0] = requested[ids == 0] == 0
            if failure == 'packing' and len(packed) <= 40:
                done[ids == 0] = False
            return torch.zeros(len(ids), 17, 3), torch.zeros(len(ids), 17), torch.ones(len(ids), 17, dtype=torch.bool), done
    def selector(env, ids, *args, **kwargs):
        calls.append(ids.clone())
        # Negative-X retries must never switch to the impossible exterior band.
        assert not args[-2].any()
        done = torch.ones(len(ids), dtype=torch.bool)
        if failure == 'hand' and len(calls) <= 40:
            done[ids == 0] = False
        pose = dict(complete=done, tested=0, reused=0, cached_rows=torch.zeros(len(ids), dtype=torch.bool),
                    pose=torch.zeros(len(ids), 3), angles=torch.zeros(len(ids), 6),
                    pe=torch.zeros(len(ids)), re=torch.zeros(len(ids)), condition=torch.ones(len(ids)))
        return pose, {'eef':torch.zeros(len(ids), 2)}
    monkeypatch.setattr(m, '_select_shared_hand_start', selector)
    env = SimpleNamespace(_fast_layout=Layout(), _revision_layout_rng=torch.Generator().manual_seed(42),
        _goal_reset_rng=torch.Generator().manual_seed(137), num_envs=2,
        cfg=SimpleNamespace(obb_minimum_width=.02, obb_minimum_ratio=.2))
    env.learning_iteration = iteration
    if staged:
        env.cfg.forbidden_radius_schedule = ((0, 1.5), (7500, 1.1), (10000, .7), (12500, .6), (15000, .5))
        env.cfg.obstacle_cap_schedule = ((0, 10),)
    elif iteration is not None:
        env.cfg.forbidden_radius_iterations = 10000
    if failure == 'dense_visibility':
        env.cfg.max_obstacles = 10
        env.cfg.allow_partial_packing = True
        monkeypatch.setattr(torch, 'randint', lambda low, high, size, **kw: torch.full(size, high-1))
    values = [torch.zeros(2, 3), torch.zeros(2, 3), torch.zeros(2, 4),
              torch.zeros(2, 3), torch.zeros(2, 4), torch.zeros(2, 4)]
    result = m.sample_revision_spawn_scene(env, torch.arange(2), *values,
        dict(outside_fraction=.2, four_direction_hand_start=True), {})
    assert getattr(env._fast_layout, 'forbidden_scale', None) == scale
    assert env._initial_pose_metrics.get('Curriculum/forbidden_radius_scale') == scale
    assert 'Reset/forbidden_radius_scale' not in env._initial_pose_metrics
    if failure == 'dense_visibility':
        assert budgets == [[10, 10], [5], [2], [1], [0]]
        assert env._goal_spawn_requested.tolist() == [10, 10]
        assert all(x.tolist() == [0] for x in calls[1:])
        return
    assert len(calls) == 41
    assert calls[0].tolist() == [0, 1] and all(x.tolist() == [0] for x in calls[1:])
    assert env._initial_pose_metrics['Reset/hand_scene_rounds'] == 41
    assert env._fast_layout.hand_reservation is None
    assert len(result) == 9


def test_v7_goal_ray_failures_retry_only_the_failed_row(load_mdp, monkeypatch):
    base = module('prof_final_revision_spawn')
    m = module('prof_final_goal_spawn_layout')
    original = base.sample_wide_goals
    calls = []
    def delayed(start, *args, **kwargs):
        calls.append(len(start))
        goal, valid = original(start, *args, **kwargs)
        if len(calls) <= 40:
            valid[0] = False
        return goal, valid
    monkeypatch.setattr(base, 'sample_wide_goals', delayed)
    bounds = torch.zeros(4, 17, 2, 3)
    bounds[..., 0, :] = torch.tensor([-.025, -.045, 0.])
    bounds[..., 1, :] = torch.tensor([.035, .055, .09])
    layout = m.GoalSpawnV7Layout(bounds, torch.ones(4, 17), spawn_extra_inset=0.)
    start, goal = layout.sample_commands(torch.arange(4), torch.Generator().manual_seed(42))
    assert calls == [4]+[1]*40
    distance = (goal-start).norm(dim=-1)
    assert ((distance >= .05-1.e-6) & (distance <= .15+1.e-6)).all()


def test_after_final_v2_only_reserved_clearance_changes(load_mdp):
    m = module('prof_final_goal_spawn_layout')
    start, goal = torch.tensor([[0., -.15]]), torch.tensor([[0., .15]])
    radii = torch.full((1, 17), .02)
    hand = torch.tensor([[-.1, 0.]])
    box = torch.tensor([[[.1, 0.]]])
    reservation = dict(eef=hand, hand_center=hand, hand_half=torch.zeros_like(hand),
                       robot_low=box, robot_high=box, robot_enabled=torch.ones(1, 1, dtype=torch.bool))

    def allowed(x, y, *scale):
        return m.pack_circles(torch.tensor([[x, y]]), start, goal, radii, radii,
            torch.tensor([1]), torch.tensor([[1]]), reservation, .0, *scale)[2].item()

    # 25 mm from path, hand or robot exclusion boundary for a 20 mm obstacle.
    for x in (.045, -.128, .128):
        assert not allowed(x, 0., 1.5)
        assert allowed(x, 0., 1.) and allowed(x, 0., .5) and allowed(x, 0.)
    assert allowed(.035, 0., .5) and not allowed(.035, 0., 1.)
    for k in (.5, 1., 1.5):
        assert not allowed(.185, .3, k)  # Shelf boundary
        assert not allowed(.035, -.15, k)  # Target overlap
        assert allowed(.175, .3, k)
