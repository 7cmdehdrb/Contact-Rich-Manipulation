"""The GoalSpawn observer accepts the full pool without changing its parent."""
import importlib

import torch


def test_seventeen_visible_sources_and_parent_roster_preservation(load_mdp):
    child = importlib.import_module('_baseline_cpu_pkg.mdp.common.prof_final_spawn_observer')
    parent = importlib.import_module('_baseline_cpu_pkg.mdp.common.prof_revision_obb_gpu')
    boxes = torch.zeros(2, 17, 7)
    boxes[..., 0] = -.05
    boxes[..., 1] = torch.linspace(-.4, .4, 17)
    boxes[..., 2] = 1.1
    boxes[..., 3:6] = torch.tensor([.03, .025, .10])
    active = torch.ones(2, 17, dtype=torch.bool)
    result = child.observe_goal_spawn_batch(boxes, active, minimum_width=.01)
    assert (result[-1] == 0).all()
    assert (result[2].sum(-1) == 16).all()
    assert torch.equal(result[3], torch.arange(1, 17).expand(2, -1))
    torch.testing.assert_close(result[0], boxes[:, 0])
    torch.testing.assert_close(result[1], boxes[:, 1:])
    assert 'n >= 11' in parent._HARD_OBSERVER_CODE
    assert 'n >= 17' in child._GOAL_SPAWN_OBSERVER_CODE


def test_small_roster_matches_original_hard_observer(load_mdp):
    child = importlib.import_module('_baseline_cpu_pkg.mdp.common.prof_final_spawn_observer')
    reference = importlib.import_module('_baseline_cpu_pkg.mdp.common.prof_revision_obb')
    boxes = torch.zeros(2, 17, 7)
    boxes[..., :2] = torch.rand(2, 17, 2, generator=torch.Generator().manual_seed(43)) * .2
    boxes[..., 2] = 1.1
    boxes[..., 3:6] = torch.tensor([.03, .025, .10])
    boxes[..., 6] = torch.rand(2, 17, generator=torch.Generator().manual_seed(44))
    active = torch.arange(17)[None].expand(2, -1) < 11
    result = child.observe_goal_spawn_batch(boxes, active)
    for scene in range(2):
        inputs = [reference.Box(tuple(b[:3].tolist()), tuple(b[3:6].tolist()), b[6].item())
                  for b in boxes[scene, :11]]
        observed = reference.observe(inputs)
        targets = [part for part in observed if part.source == 0]
        if not targets:
            assert result[-1][scene].item() == 1
            continue
        best = max(targets, key=lambda part: part.width)
        expected = torch.tensor([*best.box.center, *best.box.size, best.box.yaw])
        torch.testing.assert_close(result[0][scene], expected, atol=2e-6, rtol=1e-5)
        expected_sources = [part.source for part in observed if part.source != 0]
        actual_sources = result[3][scene, result[2][scene]].tolist()
        assert actual_sources == expected_sources
