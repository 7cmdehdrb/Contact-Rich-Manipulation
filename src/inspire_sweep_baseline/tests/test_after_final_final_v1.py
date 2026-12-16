"""Motion-only direction, continuous XY starts and recovery for Final-Final-v1."""
import importlib
import sys
from types import SimpleNamespace as NS

import pytest
import torch


def common(name):
    return importlib.import_module('_baseline_cpu_pkg.mdp.common.'+name)


PARAMS = dict(initial_x_bounds=(-.2, .3), outside_x_bounds=(.28, .30),
              front_y_bounds=(-.45, .45), lateral_offset=(.1, .18))


@pytest.mark.parametrize('window', [1, 4])
def test_motion_only_at_all_distances(load_mdp, window):
    m = common('prof_revision_state')
    angles = torch.deg2rad(torch.tensor([0., 30., 45., 90., 180.]))
    step = .002*torch.stack((angles.cos(), angles.sin(), torch.zeros_like(angles)), -1)
    state = m.AfterFinalFinalMotionState(5, 'cpu', .06, 2., window=window)
    valid = torch.ones(5, dtype=torch.bool)
    origin = torch.zeros_like(step)
    goal = origin.clone()
    for mm in (2., 9.99, 10., 10.01, 29.99, 30., 30.01, 59.99, 60., 60.01, 100.):
        goal[:, 0] = mm/1000
        state.reset(slice(None), origin, goal, origin, .10)
        state.finish(origin, goal, step, valid, valid, origin, .10)
        assert not state.positive.any()
        state.finish(step, goal, -step, valid, valid, origin, .10)
        torch.testing.assert_close(state.effective_alignment, angles.cos().clamp_min(0.).pow(8))
        expected = state.weighted_delta.clamp_min(0.)*state.effective_alignment
        torch.testing.assert_close(state.precision_positive, expected)
        assert state.precision_positive[0] > 0 and state.precision_retreat[-1] > 0
        state.finish(step, goal, step, valid, valid, origin, .10)
        assert not (state.precision_positive+state.precision_retreat).any()
        state.finish(2*step, goal, step, valid, ~valid, origin, .10)
        assert not state.precision_positive.any() and state.precision_retreat[-1] > 0


def test_partial_history_and_degenerate_vectors(load_mdp):
    m = common('prof_revision_state')
    s = m.AfterFinalFinalMotionState(3, 'cpu', .06, 2.)
    p = torch.zeros(3, 3)
    goal = torch.tensor([[.1, 0., 0.], [.1, 0., 0.], [0., 0., 0.]])
    valid = torch.ones(3, dtype=torch.bool)
    s.reset(slice(None), p, goal, p, .1)
    for i in range(1, 8):
        p[:, 0] += .001
        p[1, 0] = 1.e-6
        s.finish(p, goal, -p, valid, valid, p, .1)
        assert s.alignment.tolist() == [1., 0., 0.]
        if i == 3:
            s.reset([1], p[1:2], goal[1:2], p[1:2], .1)
            assert not s.contact_history[1].any() and s.contact_history[0].all()
        assert torch.isfinite(s.precision_positive).all()
        # After the write the cursor points to the next step's anchor.
        assert s.history[s.cursor, 0, 0].item() == pytest.approx(max(0, i+1-4)*.001)


def test_costs_freezes_and_rewind(load_mdp, monkeypatch):
    monkeypatch.setattr(sys.modules['isaaclab.managers'], 'CurriculumTermCfg', NS, raising=False)
    cfg = importlib.import_module('_baseline_cpu_pkg.mdp.curricula.after_final_final')
    fn = importlib.import_module('_baseline_cpu_pkg.mdp.curriculum_functions.after_final_final')
    terms = cfg.motion_curriculum()
    for term, start in zip(list(terms.values())[:4], (7500, 8500, 8500, 9500)):
        points = term.params['points']
        first, last = points[0][1], points[1][1]
        for j in reversed(range(7)):
            t = start+3000*j
            for i in (t-1, t, t+1):
                value = fn.scheduled_value(i, points, term.params['interval'])
                assert value == pytest.approx(first+(last-first)*(j+int(i >= t))/7)
    for start, ticks in ((5000, 11), (6000, 11), (7000, 8)):
        assert fn.spawn_phase(start-1, start) == 0
        assert fn.spawn_phase(start, start) == pytest.approx(1/ticks)
        assert fn.spawn_phase(start+18000, start) == 11
        for j, knot in enumerate(fn.SPAWN_KNOTS[1:], 1):
            assert fn.spawn_phase(start+knot, start) == j
        for t in range(7500, 27501, 1000):
            assert fn.spawn_phase(t-101, start) == fn.spawn_phase(t+100, start)
        phases = [fn.spawn_phase(i, start) for i in range(30000)]
        assert phases == sorted(phases)


def test_uniform_envelope_and_sectors(load_mdp):
    m = common('prof_final_spawn_directions')
    a = torch.deg2rad(torch.tensor([-165., -164.99, -15., -.05, .05, 15., 15.01, 164.99, 165.]))
    delta = torch.stack((a.cos(), a.sin()), -1)
    assert m.motion_direction(delta*0, delta).tolist() == [3, 1, 2, 2, 2, 2, 0, 0, 3]
    rng = torch.Generator().manual_seed(21)
    xy, ext = m.motion_candidates(torch.zeros(2, 2), torch.tensor([0, 3]), rng, PARAMS, 200000)
    assert not ext[1].any()
    assert ext[0].float().mean().item() == pytest.approx(.018*.16/(.398*.898+.018*.16), abs=.0008)
    assert xy[0, ext[0], 1].abs().min() >= .1 and xy[0, ext[0], 1].abs().max() <= .18
    inside = xy[0, ~ext[0]]
    assert ((inside > 0).all(-1)).float().mean().item() == pytest.approx(.25, abs=.004)
    y = inside[:, 1]
    ratio = ((y > 0) & (y <= .005)).sum()/((y > -.4) & (y <= .005)).sum()
    assert ratio.item() == pytest.approx(5/405, abs=.0016)


@pytest.mark.parametrize('sector', range(4))
def test_continuous_strip_and_clearance(load_mdp, sector):
    m = common('prof_final_spawn_directions')
    b = torch.tensor([-.001, .001, .00499, .00501, .00999, .01999, .1, .201], dtype=torch.double)
    center = b.new_zeros(len(b), 2)
    hand = center.clone()
    hand[:, 0] = .15
    hand[:, 1] = (b-.1)*(1 if sector == 0 else -1)
    if sector == 3:
        hand[:, 0] = -b
        hand[:, 1] = .15
        center[:, 0] = .02
        hand[:, 0] += .02
    direction = torch.full((len(b),), sector)
    def gate(phase, dot=1):
        return m.motion_boundary(hand, hand-.047, hand+.047, center, center*0+.05,
            direction, torch.full_like(b, dot), direction < 0, PARAMS,
            b.new_tensor(m.motion_coefficients(phase, phase, phase)))
    for phase, n in enumerate((1, 3, 5, 6)):
        valid, _, actual, _, _ = gate(phase)
        torch.testing.assert_close(actual, b)
        assert valid.tolist() == [i < n for i in range(len(b))]
    valid, region, _, _, _ = gate(11)
    assert valid[:-1].all() and valid[-1].item() == (sector != 2)
    if sector == 2:
        assert not gate(11, -1)[0][0] and gate(11, -1)[0][-1]
    assert region[0] == 0 and region[1] == (2 if sector == 3 else 1)
    if sector == 3:
        hand[:, 1] = .1
    else:
        hand[:, 0] = .1
    assert not gate(11)[0][1]


def test_motion_retry_never_replays_accepted_rows(load_mdp, monkeypatch):
    spawn = common('prof_final_revision_spawn')
    m = common('prof_final_spawn_directions')
    calls, draws, budgets = [], [], []

    class Layout:
        spawn_z = torch.ones(6, 17)
        target_yaw = torch.zeros(6)
        last_visibility_rejections = torch.tensor(0)
        hand_reservation = None

        def sample_commands(self, ids, rng, **kwargs):
            draws.append(ids.tolist())
            start = torch.full((len(ids), 2), len(draws)*.001)
            return start, start+torch.tensor([0., .1])

        def pack(self, ids, rng, target, goal, budget, *args):
            budgets.extend(budget[ids == 3].tolist())
            done = (ids != 3) | (budget == 0)
            return (target.new_zeros(len(ids), 17, 3), target.new_zeros(len(ids), 17),
                    torch.ones(len(ids), 17, dtype=torch.bool), done)

    def choose(env, ids, target, goal, *args, motion, **kwargs):
        calls.append(ids.tolist())
        assert len(calls) <= 42 and motion.phase == (3., 4., 5.)
        complete = (ids != 4) | (len(calls) > 40)
        n = len(ids)
        return (dict(complete=complete, pose=target.clone(), tested=64*n, angles=torch.zeros(n, 6),
                     pe=torch.zeros(n), re=torch.zeros(n), condition=torch.ones(n)),
                {'eef': target[:, :2].clone()})

    monkeypatch.setattr(spawn, 'select_hand_start', choose)
    monkeypatch.setattr(torch, 'randint', lambda low, high, size, **kw: torch.full(size, high-1))
    env = NS(num_envs=6, _motion_spawn=m.MotionSpawn(6, 'cpu'), _fast_layout=Layout(),
             lateral_spawn_phase=3., pull_spawn_phase=4., push_spawn_phase=5.,
             _revision_layout_rng=torch.Generator().manual_seed(11),
             cfg=NS(obb_minimum_width=.02, obb_minimum_ratio=.2, max_obstacles=10, allow_partial_packing=True))
    spawn.sample_motion_spawn_scene(env, torch.tensor([4, 1, 3]), *[torch.zeros(3, d) for d in (3,3,4,3,4,4)],
                                   dict(four_direction_hand_start=True), {})
    assert len(calls) == 41 and len(draws) == 21
    assert all(1 not in rows for rows in calls[1:])
    assert budgets == [10, 5, 2, 1, 0]
    assert env._motion_spawn.proposals[0, -2:].tolist() == [44, 4]
    assert env._v5_target_root[1, 0].item() == pytest.approx(.001)
    assert env._fast_layout.hand_reservation is None


def test_success_boundary_and_failures(load_mdp):
    term = importlib.import_module('_baseline_cpu_pkg.mdp.termination_functions.prof_revision')
    goal = torch.zeros(6, 3, dtype=torch.double)
    point = goal.clone()
    point[:, 0] = torch.tensor([.029999, .03, .030001, .01, .01, .01], dtype=torch.double)
    fail = torch.arange(6)
    tcp = NS(func=lambda env: fail == 5, params={})
    env = NS(_obb_live_pos_w=point, command_manager=NS(get_command=lambda name: goal),
             termination_manager=NS(get_term=lambda name: fail == (3 if name == 'shelf_failure' else 4),
                                    get_term_cfg=lambda name: tcp),
             episode_length_buf=torch.full((6,), 500), max_episode_length=500, cfg=NS(goal_success_radius=.03))
    assert term.success_at_timeout_tcp(env).tolist() == [True, True, False, False, False, False]


def test_width_clipped_before_interpolation(load_mdp):
    m = common('prof_final_spawn_directions')
    center = torch.zeros(4, 2, dtype=torch.double)
    center[:, 0] = torch.tensor([-.197, -.189, -.182, -.10], dtype=torch.double)
    eef = center.clone()
    eef[:, 1] = .2
    d = torch.full((4,), m.PUSH)
    previous = torch.zeros(4)
    for i in range(111):
        coeff = center.new_tensor(m.motion_coefficients(0., 0., i/10))
        valid, _, _, maximum, limit = m.motion_boundary(eef, eef-.03, eef+.03,
            center, center*0+.02, d, d, d < 0, PARAMS, coeff)
        assert valid.all() and (limit >= previous-1.e-12).all() and (limit <= maximum).all()
        if i == 5:
            assert limit[0].item() == pytest.approx(.001)
        previous = limit
    torch.testing.assert_close(limit, maximum)


def test_window_turn_contact_gate_and_single_credit(load_mdp):
    m = common('prof_revision_state')
    valid = torch.tensor([True])
    p = torch.zeros(1, 3)
    goal = torch.tensor([[.10, 0., 0.]])
    state = m.AfterFinalFinalMotionState(1, 'cpu', .06, 2.)
    state.reset(slice(None), p, goal, p, .10)
    for t in range(1, 5):
        p[:, 0] += .002
        state.finish(p, goal, -p, valid, valid, p, .1)
        assert state.precision_positive.item() == pytest.approx(.002 if t > 1 else 0., abs=2.e-8)
    p[:, 1] = .006
    state.finish(p, goal, p, ~valid, valid, p, .1)
    assert state.precision_positive == 0 and state.precision_retreat > 0
    assert state.effective_alignment.item() == pytest.approx(.0625, abs=1.e-6)
    p[:, 0] += .002
    state.finish(p, goal, p, ~valid, valid, p, .1)
    assert not state.contact_recognized.any() and state.precision_positive == 0
