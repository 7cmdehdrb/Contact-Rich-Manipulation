"""The GoalSpawn observer accepts the full pool without changing its parent."""
import importlib

import pytest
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


@pytest.mark.parametrize('device', ['cpu', 'cuda:0'] if torch.cuda.is_available() else ['cpu'])
def test_fragment_overflow_retains_largest_obb_volumes(load_mdp, device):
    child = importlib.import_module('_baseline_cpu_pkg.mdp.common.prof_final_spawn_observer')
    reference = importlib.import_module('_baseline_cpu_pkg.mdp.common.prof_revision_obb')
    # A shallow, short background object splits into two wide visible pieces.
    # Fourteen separate objects plus its occluder create 17 obstacle fragments,
    # passing the production .02m/.20 visibility filters with 17 physical slots.
    boxes = torch.zeros(1, 17, 7)
    boxes[..., 2] = 1.
    boxes[..., 3:6] = torch.tensor([.05, .025, .1])
    boxes[0, 0, 1] = -.25
    boxes[0, 1, 0] = -.15
    boxes[0, 1, 3:6] = torch.tensor([.01, .2, .01])
    boxes[0, 2, 0] = .1
    boxes[0, 2, 3:6] = torch.tensor([.05, .04, .3])
    boxes[0, 3:, 1] = torch.linspace(.2, 1.5, 14)
    inputs = [reference.Box(tuple(b[:3].tolist()), tuple(b[3:6].tolist()), b[6].item())
              for b in boxes[0]]
    fragments = [part for part in reference.observe(inputs) if part.source != 0]
    assert len(fragments) == 17
    expected_volumes = sorted([float(torch.tensor(p.box.size).prod()) for p in fragments], reverse=True)[:16]
    boxes = boxes.to(device)
    active = torch.ones(1, 17, dtype=torch.bool, device=device)
    original_boxes, original_active = boxes.clone(), active.clone()
    target, obstacles, valid, sources, status = child.observe_goal_spawn_volume_batch(boxes, active)
    assert status.tolist() == [2]  # Recorded truncation, never a reset exception.
    assert valid.sum() == 16 and valid.all()
    torch.testing.assert_close(target, boxes[:, 0], atol=0., rtol=0.)
    actual_volumes = obstacles[0, :, 3:6].prod(-1).sort(descending=True).values.cpu()
    torch.testing.assert_close(actual_volumes, torch.tensor(expected_volumes), atol=1.e-9, rtol=1.e-5)
    assert sorted(sources[0].tolist()) == list(range(1, 17))
    # Width priority used to retain both wide background pieces and lose a
    # larger-volume foreground object. Keep that legacy behavior unchanged.
    legacy = child.observe_goal_spawn_batch(boxes, active)
    assert (legacy[3] == 1).sum() == 2
    assert (sources == 1).sum() == 1
    assert torch.equal(boxes, original_boxes) and torch.equal(active, original_active)


@pytest.mark.parametrize('device', ['cpu', 'cuda:0'] if torch.cuda.is_available() else ['cpu'])
def test_volume_policy_is_exact_without_overflow(load_mdp, device):
    child = importlib.import_module('_baseline_cpu_pkg.mdp.common.prof_final_spawn_observer')
    boxes = torch.zeros(2, 17, 7, device=device)
    boxes[..., 1] = torch.linspace(-.4, .4, 17, device=device)
    boxes[..., 3:6] = boxes.new_tensor([.03, .025, .10])
    active = torch.ones(2, 17, dtype=torch.bool, device=device)
    active[1, 3:] = False
    legacy = child.observe_goal_spawn_batch(boxes, active)
    volume = child.observe_goal_spawn_volume_batch(boxes, active)
    for a, b in zip(legacy, volume):
        assert torch.equal(a, b)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires two CUDA streams')
def test_observer_scratch_reuse_across_streams(load_mdp):
    observer = importlib.import_module('_baseline_cpu_pkg.mdp.common.prof_final_spawn_observer')
    generator = torch.Generator(device='cuda:0').manual_seed(42)

    def scene(n):
        boxes = torch.rand(n, 17, 7, device='cuda:0', generator=generator)
        boxes[..., 3:6] = .02 + .10 * boxes[..., 3:6]
        active = torch.ones(n, 17, dtype=torch.bool, device='cuda:0')
        return boxes, active

    calls = [(observer.observe_goal_spawn_batch, scene(512)),
             (observer.observe_goal_spawn_volume_batch, scene(413))]
    expected = [fn(*args) for fn, args in calls]
    streams = [torch.cuda.Stream(device=0) for _ in calls]
    for stream in streams:
        stream.wait_stream(torch.cuda.current_stream(0))
    # Submit both kernels before waiting. Only K2 orders the shared scratch writes.
    for _ in range(4):
        actual = []
        for stream, (fn, args) in zip(streams, calls):
            with torch.cuda.stream(stream):
                actual.append(fn(*args))
        for stream in streams:
            torch.cuda.current_stream(0).wait_stream(stream)
        for reference, result in zip(expected, actual):
            for x, y in zip(reference, result):
                assert torch.equal(x, y)
