"""Run the fused Warp kernel on CPU against the independent Torch path."""
import importlib

import torch


def test_fused_packing_matches_torch_hundred_random_scenes(load_mdp):
    module = importlib.import_module('_baseline_cpu_pkg.mdp.common.prof_final_spawn_layout')
    fused = importlib.import_module('_baseline_cpu_pkg.mdp.common.prof_final_spawn_layout_gpu')
    n = 104
    rng = torch.Generator().manual_seed(537)
    sizes = .014 + torch.rand(n, 17, 3, generator=rng) * .07
    offsets = (torch.rand(n, 17, 3, generator=rng) - .5) * .025
    bounds = torch.stack((-sizes / 2 + offsets, sizes / 2 + offsets), -2)
    z = 1.05 - bounds[:, :, 0, 2]
    layout = module.GoalConditionedSpawnLayout(bounds, z)
    ids = torch.arange(n)
    target, goal = layout.sample_commands(ids, rng, spawn_radius=None,
        min_goal_distance=.05, max_goal_distance=.10)
    requested = torch.randint(0, 17, (n,), generator=rng)
    requested[:4] = torch.tensor([0, 16, 16, 16])
    selected = torch.rand(n, 16, generator=rng).argsort(-1) + 1
    draws = torch.rand(n, 16, 4, generator=rng)
    hand = (torch.rand(n, 2, generator=rng) - .5) * torch.tensor([.30, .8])
    hand[4::4, 0] = .29  # Exterior H->S must clip at the same front plane.
    center = hand + torch.tensor([.015, -.005])
    half = .02 + torch.rand(n, 2, generator=rng) * .04
    robot_low = (torch.rand(n, 3, 2, generator=rng) - .5) * torch.tensor([.40, .9])
    robot_high = robot_low + torch.rand(n, 3, 2, generator=rng) * .07
    robot_enabled = torch.rand(n, 3, generator=rng) > .4
    reservation = dict(eef=hand, hand_center=center, hand_half=half,
        robot_low=robot_low, robot_high=robot_high, robot_enabled=robot_enabled)
    # An entire-shelf forbidden union must remain empty with a request of16.
    target[1], goal[1], hand[1] = torch.tensor([-.2, 0.]), torch.tensor([-.2, .5]), torch.tensor([-.2, -.5])
    bounds[1, 0, :, :2] -= bounds[1, 0, :, :2].mean(0)
    # A roomy small-body scene must retain all16 physical bodies.
    bounds[2, :, 0, :2], bounds[2, :, 1, :2] = -.009, .009
    target[2], goal[2], hand[2] = torch.tensor([.12, -.35]), torch.tensor([.14, -.29]), torch.tensor([.15, -.4])
    center[2], half[2], robot_enabled[2] = torch.tensor([.16, -.4]), torch.tensor([.01, .01]), False
    plan = target, goal, requested, selected, draws
    for current_reservation in (None, {'eef': hand}, reservation):
        layout.hand_reservation = current_reservation
        reference = layout.sample(ids, torch.Generator().manual_seed(129), plan=plan)
        candidates = torch.rand(n, 16, 64, 3, generator=torch.Generator().manual_seed(129))
        actual = fused.pack_goal_spawn(bounds, z, ids, target, goal, requested, selected,
                                      draws, candidates, current_reservation, .01)
        for a, b in zip(actual[:3], reference[:3]):
            torch.testing.assert_close(a, b, atol=2e-6, rtol=1e-5)
        assert torch.equal(actual[3], reference[2][:, 1:].sum(-1))
        assert actual[3][0].item() == 0
        assert actual[3][2].item() == 16
        if current_reservation is not None:
            assert actual[3][1].item() == 0
    # Real asynchronous resets pass sparse, unsorted global environment IDs.
    subset = torch.tensor([103, 2, 0, 55])
    sub_plan = tuple(value[subset] for value in plan)
    sub_reservation = {key: value[subset] for key, value in reservation.items()}
    layout.hand_reservation = sub_reservation
    reference = layout.sample(subset, torch.Generator().manual_seed(129), plan=sub_plan)
    candidates = torch.rand(4, 16, 64, 3, generator=torch.Generator().manual_seed(129))
    actual = fused.pack_goal_spawn(bounds[subset], z, subset, *sub_plan, candidates,
                                  sub_reservation, .01)
    for a, b in zip(actual[:3], reference[:3]):
        torch.testing.assert_close(a, b, atol=2e-6, rtol=1e-5)
    # The actual child uses the post-interior rectangle and a wider edge gap.
    layout.shelf_half_extents, layout.boundary_clearance = (.2, .455), .02
    reference = layout.sample(subset, torch.Generator().manual_seed(129), plan=sub_plan)
    actual = fused.pack_goal_spawn(bounds[subset], z, subset, *sub_plan, candidates,
                                  sub_reservation, .01, shelf_half_extents=(.2, .455), boundary_clearance=.02)
    for a, b in zip(actual[:3], reference[:3]):
        torch.testing.assert_close(a, b, atol=2e-6, rtol=1e-5)
