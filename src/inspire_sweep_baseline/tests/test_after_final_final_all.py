"""Final-Final-v0-All: signed whole-hand placement, schedule and recovery."""
import importlib
import sys
from types import SimpleNamespace as NS

import pytest
import torch


def common(name):
    return importlib.import_module('_baseline_cpu_pkg.mdp.common.' + name)


def test_schedule_and_rewind(load_mdp, monkeypatch):
    monkeypatch.setattr(sys.modules['isaaclab.managers'], 'CurriculumTermCfg', NS, raising=False)
    mod = importlib.import_module('_baseline_cpu_pkg.mdp.curricula.after_final_final')
    terms = mod.lateral_spawn_curriculum()
    env = NS()
    steps = range(5000, 20001, 2500)
    boundaries = [step+shift for step in steps for shift in (-1, 0, 1)]
    for iteration in (0, *boundaries, 30000, 0, 12500):
        env.learning_iteration = iteration
        index = sum(iteration >= step for step in steps)
        for name, term in terms.items():
            assert term.func(env, [1], **term.params) == getattr(env, name)
        assert env.same_side_probability == (0., .03, .06, .10, .15, .20, .25, .30)[index]
        assert env.same_side_limit_m == (0., .12, .15, .18, .24, .32, .45, .8)[index]


def test_sectors_and_probability(load_mdp):
    m = common('prof_final_spawn_directions')
    angles = torch.deg2rad(torch.tensor([0., 15., 15.01, 90., 164.99, 165., 180.], dtype=torch.double))
    goal = torch.stack((angles.cos(), angles.sin()), -1)*.1
    for sign in (1, -1):
        end = goal * torch.tensor([1., sign])
        assert m.lateral_goals(torch.zeros_like(end), end, 15.).tolist() == [
            False, False, True, True, True, False, False]
    rows = torch.arange(10000)
    plan = m.LateralStartRequests(rows, .30, .8, 15.)
    end = torch.tensor([[0., -.1]]).expand(len(rows), 2)
    plan.draw(rows, torch.zeros_like(end), end, torch.Generator().manual_seed(21))
    assert .28 < plan.requested.float().mean() < .32


@pytest.mark.parametrize('sign', [-1., 1.])
def test_window_and_whole_hand_boundaries(load_mdp, sign):
    m = common('prof_revision_initial_pose')
    directions = common('prof_final_spawn_directions')
    params = dict(initial_x_bounds=(-.2, .3), outside_x_bounds=(.28, .30),
                  front_y_bounds=(-.45, .45), outside_y_min_m=.10, outside_reference=True,
                  lateral_offset=(.1, .18), opposite_push_side=True, four_direction_hand_start=True,
                  base_front_margin_m=.05)
    target = torch.tensor([[0., .35*sign, 1.]]).repeat(4, 1)
    goal = target[:, :2]+torch.tensor([[0., sign*.1]])
    outside = torch.tensor([False, True, False, True])
    def sample(limits):
        return m.hand_start_candidates(torch.full((4,), .7), outside, torch.Generator().manual_seed(7),
                                       params, 64, target=target, goal=goal, same_limit=limits)
    limits = torch.tensor([.12, .12, 0., 0.])
    poses = sample(limits)
    assert torch.equal(poses[2:], sample(None)[2:])
    offset = (poses[..., 1]-target[:, 1, None])*sign
    assert ((offset[0] >= 0.) & (offset[0] <= .099001)).all()
    assert ((offset[1] >= .099999) & (offset[1] <= .120001)).all()
    assert (offset[2:] < 0.).all()
    center = torch.zeros((5, 2), dtype=torch.double)
    end = center + torch.tensor([[0., sign*.1]])
    eef = center.clone()
    eef[:, 1] = sign*torch.tensor([.119, .12, .12001, .11, -.11], dtype=torch.double)
    inner = center.clone()
    inner[:, 1] = sign*torch.tensor([.003, .0031, .004, .00299, .003], dtype=torch.double)
    low, high = torch.minimum(inner, eef), torch.maximum(inner, eef)
    assert directions.direction_start_valid(eef, low, high, center, center, end,
        center.new_full((5,), .12)).tolist() == [True, True, False, False, False]


@pytest.mark.parametrize('fail', ['missing_hand', 'occluded', 'persistent'])
@pytest.mark.parametrize('exterior', [False, True])
def test_same_side_failure_keeps_goal_and_accepted_rows(load_mdp, monkeypatch, fail, exterior):
    spawn = common('prof_final_revision_spawn')
    calls, budgets, commands = [], [], []

    class Layout:
        spawn_z = torch.ones(5, 17)
        target_yaw = torch.zeros(5)
        last_visibility_rejections = torch.tensor(0)
        hand_reservation = None

        def sample_commands(self, ids, rng, **kwargs):
            commands.append(ids.tolist())
            start = torch.zeros(len(ids), 2)
            start[:, 0] = len(commands)*.001
            return start, start + torch.tensor([0., .1])

        def pack(self, ids, rng, target, goal, budget, *args):
            budgets.append(budget.tolist())
            done = torch.ones_like(ids, dtype=torch.bool)
            if fail == 'occluded':
                done &= (ids != 3) | (budget == 0)
            return (target.new_zeros(len(ids), 17, 3), target.new_zeros(len(ids), 17),
                    torch.ones(len(ids), 17, dtype=torch.bool), done)

    def selector(env, ids, target, goal, *args, same_limit, **kwargs):
        calls.append((ids.tolist(), target.clone(), args[-2].tolist(), same_limit.tolist()))
        assert len(calls) < 60
        done = ids != 3
        if fail == 'missing_hand':
            done |= same_limit == 0
        elif fail == 'occluded' or len(calls) > 40:
            done[:] = True
        n = len(ids)
        pose = dict(complete=done, pose=target.clone(), tested=0, reused=0,
                    cached_rows=torch.zeros(n, dtype=torch.bool), angles=torch.zeros(n, 6),
                    pe=torch.zeros(n), re=torch.zeros(n), condition=torch.ones(n))
        return pose, {'eef':target[:, :2].clone()}

    monkeypatch.setattr(spawn, '_select_shared_hand_start', selector)
    monkeypatch.setattr(torch, 'randint', lambda low, high, size, **kw: torch.full(size, high-1))
    env = NS(_fast_layout=Layout(), _revision_layout_rng=torch.Generator().manual_seed(9),
             _goal_reset_rng=torch.Generator().manual_seed(13), _side_rng=torch.Generator().manual_seed(12),
             _same_side_requested=torch.zeros(5, dtype=torch.bool), num_envs=5,
             same_side_probability=1., same_side_limit_m=.12,
             cfg=NS(obb_minimum_width=.02, obb_minimum_ratio=.2, max_obstacles=10,
                    allow_partial_packing=True, pull_reach_half_angle_deg=15.))
    ids = torch.tensor([3, 1])
    spawn.sample_all_spawn_scene(env, ids, *[torch.zeros(2, d) for d in (3,3,4,3,4,4)],
                                 dict(outside_fraction=float(exterior), four_direction_hand_start=True), {})
    assert calls[0][0] == [3, 1] and all(c[0] == [3] for c in calls[1:])
    assert calls[0][2][0] == exterior and calls[1][2][0] != exterior
    assert calls[0][3][0] > 0 and calls[1][3][0] > 0 and calls[2][3] == [0.]
    assert torch.equal(calls[0][1][0], calls[2][1][0])
    assert env._same_side_requested.tolist() == [False, True, False, True, False]
    assert env._fast_layout.hand_reservation is None
    if fail == 'missing_hand':
        assert len(commands) == 1 and len(calls) == 3
    if fail == 'occluded':
        assert [b[0] for b in budgets] == [10, 5, 2, 1, 0]
    if fail == 'persistent':
        assert len(calls) == 41 and len(commands) > 1
