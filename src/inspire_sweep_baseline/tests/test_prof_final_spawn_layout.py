"""Actual-footprint invariants for the derived goal-conditioned reset layout."""
import importlib
import math

import torch


def geometry(count, obstacle_half=.014):
    bounds = torch.zeros(count, 17, 2, 3)
    bounds[..., 0, :2] = -obstacle_half
    bounds[..., 1, :2] = obstacle_half
    bounds[:, 0, 0, :2] = torch.tensor([-.025, -.035])
    bounds[:, 0, 1, :2] = torch.tensor([.025, .035])
    bounds[..., 0, 2], bounds[..., 1, 2] = -.02, .08
    # The footprint centre is deliberately different from the asset root.
    bounds[..., :, :2] += torch.tensor([.011, -.007])
    return bounds, torch.full((count, 17), .02)


def load_layout():
    return importlib.import_module('_baseline_cpu_pkg.mdp.common.prof_final_spawn_layout')


def test_hand_direction_boundaries(load_mdp):
    module = load_layout()
    start = torch.zeros(7, 2)
    angles = torch.tensor([0., 15., -15., 15.01, 180., 90., -90.]) * math.pi / 180
    goal = torch.stack((angles.cos(), angles.sin()), -1) * .08
    front = goal * 2
    assert module.hand_domain_mask(front, start, goal).tolist() == [True, True, True, False, False, False, False]
    assert module.hand_domain_mask(-front, start, goal).all()
    assert module.hand_domain_mask(start, start, goal).all()
    assert not module.hand_domain_mask(start, start, start).any()


def test_parallel_projection_uses_front_boundary_and_full_obb(load_mdp):
    module = load_layout()
    a, b = torch.tensor([[-.10, -.10]]), torch.tensor([[.05, .10]])
    points = torch.tensor([[[.19, .0], [-.15, .0], [.19, .12], [.21, .0]]])
    half = torch.full_like(points, .005)
    yaw = torch.zeros(1, 4)
    clear = module.projected_region_clearance(points, half, yaw, a, b)
    assert clear[0, 0] < 0 and clear[0, 1] > 0 and clear[0, 2] > 0 and clear[0, 3] > 0
    # A thin line can cross an OBB whose corners all miss that line.
    a, b = torch.tensor([[-.1, 0.]]), torch.tensor([[.1, 0.]])
    crossing = module.projected_region_clearance(torch.zeros(1, 1, 2),
        torch.full((1, 1, 2), .03), torch.tensor([[.4]]), a, b)
    assert crossing.item() < 0


def test_commands_cover_shelf_and_all_directions(load_mdp):
    module = load_layout()
    bounds, z = geometry(2048)
    layout = module.GoalConditionedSpawnLayout(bounds, z)
    ids = torch.arange(len(bounds))
    target, goal = layout.sample_commands(ids, torch.Generator().manual_seed(12),
        spawn_radius=None, min_goal_distance=.05, max_goal_distance=.10)
    low, high = layout.workspace_bounds(ids)
    assert ((target >= low) & (target <= high)).all()
    assert ((goal >= low - 1e-6) & (goal <= high + 1e-6)).all()
    assert (target.std(0) > torch.tensor([.04, .18])).all()
    movement = goal - target
    assert (movement.norm(dim=-1) >= .05 - 1e-6).all()
    assert (movement.norm(dim=-1) <= .10 + 1e-6).all()
    angle = torch.atan2(movement[:, 1], movement[:, 0])
    counts = torch.histc(angle, bins=12, min=-math.pi, max=math.pi)
    assert (counts > 70).all()


def test_exterior_approach_projects_only_shelf_segment(load_mdp):
    module = load_layout()
    h, s = torch.tensor([[.30, .30]]), torch.tensor([[0., 0.]])
    points = torch.tensor([[[.18, .10], [.18, .26], [.10, .10]]])
    half = torch.full_like(points, .005)
    yaw = torch.zeros(1, 3)
    clearance = module.projected_region_clearance(points, half, yaw, h, s)
    # H->S enters at (.20,.20); no forbidden wedge extends to Y=.30 inside.
    assert clearance[0, 0] < 0 and clearance[0, 1] > 0 and clearance[0, 2] < 0
    reverse = module.projected_region_clearance(points, half, yaw, s, h)
    torch.testing.assert_close(clearance, reverse)


def test_seven_to_twenty_cm_goals_and_interior_post_clearance(load_mdp):
    module = load_layout()
    bounds, z = geometry(2048)
    layout = module.GoalConditionedSpawnLayout(bounds, z, shelf_half_extents=(.2, .455), boundary_clearance=.02)
    ids = torch.arange(len(bounds))
    start, goal = layout.sample_commands(ids, torch.Generator().manual_seed(17),
        min_goal_distance=.07, max_goal_distance=.20)
    distance = (goal-start).norm(dim=-1)
    assert distance.min() >= .07-1e-6 and distance.max() <= .20+1e-6
    assert (distance > .19).sum() > 50
    yaw = torch.full((len(ids),), -math.pi/2)
    half, offset = module.footprint_from_bounds(bounds[:, 0], yaw)
    extent = half.flip(-1)
    for point in (start, goal):
        assert ((point+offset).abs()+extent <= torch.tensor([.16, .415])+1e-6).all()


def polygon_sat_clear(center, half, angle, polygon, gap):
    """Scalar reference SAT independent of the production tensor calculation."""
    c, s = math.cos(angle), math.sin(angle)
    ux, uy = (c, s), (-s, c)
    vertices = [(center[0] + sx * half[0] * ux[0] + sy * half[1] * uy[0],
                 center[1] + sx * half[0] * ux[1] + sy * half[1] * uy[1])
                for sx, sy in ((-1, -1), (-1, 1), (1, 1), (1, -1))]
    for ring in (vertices, polygon):
        for i, first in enumerate(ring):
            second = ring[(i + 1) % len(ring)]
            dx, dy = second[0] - first[0], second[1] - first[1]
            norm = math.hypot(dx, dy)
            if norm < 1e-10:
                continue
            axis = -dy / norm, dx / norm
            project = lambda values: [p[0] * axis[0] + p[1] * axis[1] for p in values]
            aa, bb = project(vertices), project(polygon)
            if max(aa) + gap <= min(bb) + 2e-6 or max(bb) + gap <= min(aa) + 2e-6:
                return True
    return False


def convex_hull(points):
    points = sorted(set(map(tuple, points)))
    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    rings = []
    for sequence in (points, reversed(points)):
        ring = []
        for p in sequence:
            while len(ring) >= 2 and cross(ring[-2], ring[-1], p) <= 0:
                ring.pop()
            ring.append(p)
        rings.extend(ring[:-1])
    return rings


def test_best_effort_actual_footprints_and_reproducibility(load_mdp):
    module = load_layout()
    bounds, z = geometry(24)
    layout = module.GoalConditionedSpawnLayout(bounds, z, candidates=96)
    ids = torch.arange(len(bounds))
    generator = torch.Generator().manual_seed(44)
    target, goal = layout.sample_commands(ids, generator, spawn_radius=None,
        min_goal_distance=.05, max_goal_distance=.10)
    requested = torch.full((len(ids),), 16, dtype=torch.long)
    selected = torch.arange(1, 17).expand(len(ids), -1)
    draws = torch.rand(len(ids), 16, 4, generator=generator)
    plan = target, goal, requested, selected, draws
    hand = torch.tensor([.15, -.35]).expand(len(ids), -1)
    layout.hand_reservation = {'eef': hand}
    result = layout.sample(ids, torch.Generator().manual_seed(53), plan=plan, return_complete=True)
    repeated = layout.sample(ids, torch.Generator().manual_seed(53), plan=plan, return_complete=True)
    for a, b in zip(result, repeated):
        torch.testing.assert_close(a, b)
    local, yaw, active, delta, request, complete = result
    assert complete.all() and torch.equal(request, requested)
    assert (layout.last_actual <= 16).all() and (layout.last_actual == 16).any()
    assert (local[..., 2][~active] >= 50).all()
    assert torch.allclose(local[..., 2][active] + bounds[..., 0, 2][active], torch.zeros_like(local[..., 2][active]))
    half, offset = module.footprint_from_bounds(bounds, yaw)
    centers = local[..., :2] + offset
    for scene in range(len(ids)):
        start, end = centers[scene, 0].tolist(), (centers[scene, 0] + delta[scene]).tolist()
        h = hand[scene].tolist()
        approach = [h, start, [.2, start[1]], [.2, h[1]]]
        target_extent = half[scene, 0].flip(-1).tolist()
        lane = [start, end, [.2, end[1]], [.2, start[1]]]
        swept_target = convex_hull([(p[0] + sx * target_extent[0], p[1] + sy * target_extent[1])
                                   for p in lane for sx, sy in ((-1, -1), (-1, 1), (1, 1), (1, -1))])
        for obj in active[scene, 1:].nonzero().flatten().add(1).tolist():
            p, ext, angle = centers[scene, obj].tolist(), half[scene, obj].tolist(), yaw[scene, obj].item()
            assert polygon_sat_clear(p, ext, angle, approach, .01)
            assert polygon_sat_clear(p, ext, angle, swept_target, .01)
            # Physical footprint containment is checked from every corner.
            c, s = math.cos(angle), math.sin(angle)
            for sx, sy in ((-1, -1), (-1, 1), (1, 1), (1, -1)):
                x = p[0] + sx * ext[0] * c - sy * ext[1] * s
                y = p[1] + sx * ext[0] * s + sy * ext[1] * c
                assert abs(x) <= .190002 and abs(y) <= .490002
            for previous in range(1, obj):
                if active[scene, previous]:
                    q, hh, aa = centers[scene, previous].tolist(), half[scene, previous].tolist(), yaw[scene, previous].item()
                    cc, ss = math.cos(aa), math.sin(aa)
                    polygon = [(q[0] + sx * hh[0] * cc - sy * hh[1] * ss,
                                q[1] + sx * hh[0] * ss + sy * hh[1] * cc)
                               for sx, sy in ((-1, -1), (-1, 1), (1, 1), (1, -1))]
                    assert polygon_sat_clear(p, ext, angle, polygon, .01)


def test_full_forbidden_domain_does_not_force_sixteen(load_mdp):
    module = load_layout()
    bounds, z = geometry(1, obstacle_half=.035)
    layout = module.GoalConditionedSpawnLayout(bounds, z)
    _, offset = module.footprint_from_bounds(bounds[:, 0], torch.tensor([-math.pi / 2]))
    start, goal = torch.tensor([[-.2, 0.]]) - offset, torch.tensor([[-.2, .5]]) - offset
    plan = start, goal, torch.tensor([16]), torch.arange(1, 17)[None], torch.rand(1, 16, 4)
    layout.hand_reservation = {'eef': torch.tensor([[-.2, -.5]])}
    result = layout.sample(torch.tensor([0]), torch.Generator().manual_seed(9), plan=plan, return_complete=True)
    assert result[-1].all()
    assert result[2].sum().item() == 1
    assert result[4].item() == 16 and layout.last_actual.item() == 0
    assert layout.last_shortfall.item()


def test_initial_hand_arm_volume_exclusions_and_zero_request(load_mdp):
    module = load_layout()
    bounds, z = geometry(8)
    layout = module.GoalConditionedSpawnLayout(bounds, z)
    ids = torch.arange(8)
    rng = torch.Generator().manual_seed(17)
    target, goal = layout.sample_commands(ids, rng, spawn_radius=None,
        min_goal_distance=.05, max_goal_distance=.10)
    selected = torch.arange(1, 17).expand(8, -1)
    draws = torch.rand(8, 16, 4, generator=rng)
    center, half = torch.tensor([-.04, .32]).expand(8, -1), torch.tensor([.08, .10]).expand(8, -1)
    low = torch.tensor([[-.18, -.42], [-.2, -.5]]).expand(8, -1, -1)
    high = torch.tensor([[.0, -.22], [.2, .5]]).expand(8, -1, -1)
    layout.hand_reservation = dict(eef=torch.tensor([.15, .0]).expand(8, -1),
        hand_center=center, hand_half=half, robot_low=low, robot_high=high,
        robot_enabled=torch.tensor([[True, False]]).expand(8, -1))
    result = layout.sample(ids, rng, plan=(target, goal, torch.full((8,), 16), selected, draws))
    local, yaw, active = result[:3]
    object_half, offset = module.footprint_from_bounds(bounds, yaw)
    centers = local[..., :2] + offset
    for obstacle in range(1, 17):
        for p, h in ((center, half), ((low[:, 0] + high[:, 0]) / 2, (high[:, 0] - low[:, 0]) / 2)):
            clear = module.separated(centers[:, obstacle], object_half[:, obstacle], yaw[:, obstacle],
                                     p, h, torch.zeros(8), .01 - 1e-6)
            assert clear[active[:, obstacle]].all()
    assert active[:, 1:].any()  # Disabled full-shelf arm box must not suppress the entire layout.
    result = layout.sample(ids, rng, plan=(target, goal, torch.zeros(8, dtype=torch.long), selected, draws))
    assert result[2][:, 0].all() and not result[2][:, 1:].any()
