"""V6 geometry and force shaping, with independent endpoint and gate checks."""
import importlib
import math
import pytest
import torch


def layout(load_mdp, count=256, **kwargs):
    module = importlib.import_module('_baseline_cpu_pkg.mdp.common.prof_final_revision_spawn')
    bounds = torch.zeros(count, 17, 2, 3)
    bounds[:, :, 0] = torch.tensor([-.025, -.045, 0.])
    bounds[:, :, 1] = torch.tensor([.035, .055, .09])
    return module.GoalSpawnV6Layout(bounds, torch.full((count, 17), 1.05),
                                    spawn_extra_inset=0., **kwargs)


def test_fixed_start_y_separate_goal_and_circumcircle(load_mdp):
    obj = layout(load_mdp, 361)
    ids = torch.arange(361)
    obj.target_yaw[:] = torch.linspace(-math.pi, math.pi, 361)
    shift, half = obj.target_geometry(ids)
    radius = math.hypot(.03, .05)
    sl, su = obj.spawn_bounds(ids)
    gl, gu = obj.workspace_bounds(ids)
    torch.testing.assert_close((su+shift)[:, 1], torch.full((361,), .35))
    torch.testing.assert_close((sl+shift)[:, 1], torch.full((361,), -.35))
    torch.testing.assert_close((su+shift)[:, 0], torch.full((361,), .2-radius))
    expected_y = torch.full((361,), .5-radius)
    torch.testing.assert_close((gu+shift)[:, 1], expected_y)
    assert ((gu+shift)[:, 1] > .35).all()
    # The circle can touch all four edges; the former Y inset is gone.
    torch.testing.assert_close((gu+shift)+radius, torch.tensor([.2, .5]).expand(361, -1))
    torch.testing.assert_close((gl+shift)-radius, torch.tensor([-.2, -.5]).expand(361, -1))
    assert ((gu+shift)[:, 1]+half[:, 1] > .46).any()
    enlarged_clearance = obj.workspace_bounds(ids, edge_clearance=.1)
    assert torch.equal(gl, enlarged_clearance[0]) and torch.equal(gu, enlarged_clearance[1])
    for lower, upper in ((sl, su), (gl, gu)):
        assert ((lower+shift-radius) >= torch.tensor([-.2, -.5])-1e-6).all()
        assert ((upper+shift+radius) <= torch.tensor([.2, .5])+1e-6).all()
    # A center just beyond either fixed Y boundary is invalid, regardless of yaw.
    assert not (torch.tensor([0., .35001])-shift <= su).all()
    assert not (torch.tensor([0., -.35001])-shift >= sl).all()


def test_sampled_goals_can_exceed_fixed_start_y_and_seeded_subset(load_mdp):
    obj = layout(load_mdp, 2048)
    ids = torch.arange(0, 2048, 2)
    untouched = obj.target_yaw[1::2].clone()
    rng = torch.Generator().manual_seed(1707)
    start, goal = obj.sample_commands(ids, rng)
    shift, _ = obj.target_geometry(ids)
    sl, su = obj.spawn_bounds(ids)
    gl, gu = obj.workspace_bounds(ids)
    assert ((start >= sl)&(start <= su)&(goal >= gl-1e-6)&(goal <= gu+1e-6)).all()
    assert ((goal+shift)[:, 1].abs() > .35).any()
    # Accepted goals really enter the newly available strip, rather than only
    # reporting a larger rectangle while sampling from the former one.
    _, half = obj.target_geometry(ids)
    old_limit = torch.minimum(.46-half[:, 1], .5-obj.target_circumradius[ids])
    assert ((goal+shift)[:, 1].abs() > old_limit+1e-6).any()
    distance = (goal-start).norm(dim=-1)
    assert ((distance >= .05-1e-6)&(distance <= .15+1e-6)).all()
    assert torch.equal(untouched, obj.target_yaw[1::2])
    again = layout(load_mdp, 2048)
    repeated = again.sample_commands(ids, torch.Generator().manual_seed(1707))
    assert torch.equal(start, repeated[0]) and torch.equal(goal, repeated[1])


@pytest.mark.parametrize('limit', [0., -.1, .5, float('nan'), float('inf')])
def test_invalid_fixed_domain(load_mdp, limit):
    with pytest.raises(ValueError):
        layout(load_mdp, 1, start_y_limit=limit)


def test_impossible_command_fails_instead_of_resampling_forever(load_mdp):
    obj = layout(load_mdp, 1)
    with pytest.raises(ValueError, match='cannot support'):
        obj.sample_commands(torch.tensor([0]), torch.Generator(), min_goal_distance=1., max_goal_distance=1.)


@pytest.mark.parametrize('distance', [.009999, .01, .010001, .02, .029999, .03, .030001, .08])
@pytest.mark.parametrize('angle', [0., 10., 30., 45., 90., 180.])
def test_sharpening_and_unchanged_other_state(load_mdp, distance, angle):
    module = importlib.import_module('_baseline_cpu_pkg.mdp.common.prof_revision_state')
    child = module.ProfFinalGoalSpawnV6State(1, 'cpu', .01, .03, .06, 2.)
    reference = module.ProfRevisionContactAlignedState(1, 'cpu', .01, .03, .06, 2.)
    goal = torch.zeros(1, 3)
    center = torch.tensor([[distance+.001, 0., 0.]])
    current = torch.tensor([[distance, 0., 0.]])
    force = torch.tensor([[-math.cos(math.radians(angle)), math.sin(math.radians(angle)), 0.]])
    contact = torch.ones(1, dtype=torch.bool)
    for state in (child, reference):
        state.reset(torch.tensor([0]), center, goal, center, .1)
        state.finish(center, goal, force, contact, contact, center, .1)
        state.finish(current, goal, force, contact, contact, center, .1)
    u = max(0., min(1., (distance-.01)/.02))
    alpha = u*u*(3-2*u)
    expected = 1-alpha+alpha*max(math.cos(math.radians(angle)), 0.)**8
    assert child.effective_alignment.item() == pytest.approx(expected, abs=2e-6)
    for name, value in vars(reference).items():
        if isinstance(value, torch.Tensor) and name not in ('effective_alignment', 'precision_positive'):
            torch.testing.assert_close(getattr(child, name), value, atol=0., rtol=0.)
    assert child.precision_positive.item() == pytest.approx(child.weighted_delta.item()*expected, abs=1e-8)


@pytest.mark.parametrize('contact,valid', [(False, True), (True, False), (False, False)])
def test_force_fade_keeps_current_contact_gate_and_partial_reset(load_mdp, contact, valid):
    module = importlib.import_module('_baseline_cpu_pkg.mdp.common.prof_revision_state')
    state = module.ProfFinalGoalSpawnV6State(2, 'cpu', .01, .03, .06, 2.)
    goal = torch.zeros(2, 3)
    center = torch.tensor([[.009, 0., 0.], [.08, 0., 0.]])
    ones = torch.ones(2, dtype=torch.bool)
    state.reset(torch.arange(2), center, goal, center, .1)
    state.finish(center, goal, torch.zeros(2, 3), ones, ones, center, .1)
    state.finish(center*.9, goal, torch.zeros(2, 3),
                 torch.full((2,), contact), torch.full((2,), valid), center, .1)
    assert not state.precision_positive.any()
    kept = {k:v[1:].clone() for k,v in vars(state).items() if isinstance(v, torch.Tensor)}
    state.reset(torch.tensor([0]), center[:1], goal[:1], center[:1], .1)
    for name, value in kept.items():
        torch.testing.assert_close(getattr(state, name)[1:], value, atol=0., rtol=0.)


def test_vertical_force_uses_3d_norm(load_mdp):
    module = importlib.import_module('_baseline_cpu_pkg.mdp.common.prof_revision_state')
    state = module.ProfFinalGoalSpawnV6State(1, 'cpu', .01, .03, .06, 2.)
    center = torch.tensor([[.08, 0., 0.]])
    goal = torch.zeros(1, 3)
    on = torch.ones(1, dtype=torch.bool)
    state.reset(torch.tensor([0]), center, goal, center, .1)
    state.finish(center, goal, torch.tensor([[-1., 0., 1.]]), on, on, center, .1)
    assert state.alignment.item() == pytest.approx(1/math.sqrt(2), abs=1e-7)
    assert state.effective_alignment.item() == pytest.approx(1/16, abs=1e-7)
