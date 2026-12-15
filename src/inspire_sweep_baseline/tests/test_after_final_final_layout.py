"""Conditional right-side obstacle clearance for all-direction goals."""
import importlib
import math

import pytest
import torch


def layout_module():
    return importlib.import_module('_baseline_cpu_pkg.mdp.common.prof_final_goal_spawn_layout')


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
def test_only_pull_rows_reject_right_sector_candidates(load_mdp, device):
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    m = layout_module()
    angles = torch.tensor([0., 14.999, 15., 15.001, -14.999, -15., -15.001, 90., -90., 180.],
                          device=device).deg2rad()
    start = torch.zeros(len(angles), 2, device=device)
    goal = .055*torch.stack((angles.cos(), angles.sin()), -1)
    mask = m.is_pull_direction(goal-start, 15.)
    assert mask.tolist() == [True, True, True, False, True, True, False, False, False, False]
    assert not m.is_pull_direction(start, 15.).any()
    # Both points clear the original sweep and hand paths. Only the first is in the sector.
    points = start.new_tensor([[0., .13], [0., .20]])
    hand = start+start.new_tensor([0., -.16])
    reservation = dict(eef=hand, hand_center=hand, hand_half=torch.zeros_like(hand),
                       robot_low=hand[:, None], robot_high=hand[:, None],
                       robot_enabled=torch.zeros(len(start), 1, dtype=torch.bool, device=device))
    radii = start.new_full((len(start), 17), .02)
    count = torch.ones(len(start), dtype=torch.long, device=device)
    sector = (.12, math.sin(math.pi/3), math.cos(math.pi/3))

    def place(*options):
        centers, active, done = m.pack_circles(points, start, goal, radii, radii, count,
                                               count[:, None], reservation, .0, *options)
        assert done.all() and active[:, 1].all()
        return centers[:, 1]

    torch.testing.assert_close(place(), points[0].expand_as(start))
    torch.testing.assert_close(place(2., sector), points[1].expand_as(start))
    for scale in (2., .5):
        torch.testing.assert_close(place(scale, sector, mask), points[mask.long()])
    with pytest.raises(ValueError, match='sector_mask'):
        place(2., sector, mask[:-1])


def test_layout_passes_sector_mask_in_current_batch_order(load_mdp, monkeypatch):
    m = layout_module()
    bounds = torch.zeros(5, 17, 2, 3)
    bounds[..., 0, :] = torch.tensor([-.025, -.045, 0.])
    bounds[..., 1, :] = torch.tensor([.035, .055, .09])
    layout = m.GoalSpawnV7Layout(bounds, torch.ones(5, 17), spawn_extra_inset=0.)
    layout.hand_reservation = {}
    ids = torch.tensor([4, 1, 3])
    start = torch.tensor([[.03, .15], [.01, -.1], [-.07, .03]])
    goal = start+torch.tensor([[-.1, .0], [.09, .02], [.0, .1]])
    count = torch.ones(3, dtype=torch.long)
    calls = []

    class Recorded(Exception):
        pass

    def recorder(*args):
        calls.append(args)
        raise Recorded

    def record():
        with pytest.raises(Recorded):
            layout.pack(ids, torch.Generator().manual_seed(42), start, goal, count, count[:, None],
                        torch.zeros(3, 1))
        return calls[-1]

    monkeypatch.setattr(m, 'pack_circles', recorder)
    assert len(record()) == 9
    layout.forbidden_scale = 1.75
    assert record()[9:] == (1.75,)
    layout.right_sector = (.12, math.sin(math.pi/3), math.cos(math.pi/3))
    assert record()[9:] == (1.75, layout.right_sector)
    layout.right_sector_pull_half_angle_deg = 15.
    assert record()[11].tolist() == [False, True, False]
