"""Validate GoalSpawn resets and photograph accepted, diverse physical scenes.

Use Isaac Lab Python. Photos show native reset states before policy actions;
no object, goal, or robot pose is edited to manufacture a requested example.
This script measures reset/step work, not PPO iteration time: use train.py for
the latter. Two global cameras serve every environment, avoiding 128 render
products when validating a 64-environment batch.
"""
from __future__ import annotations

import argparse
import hashlib
import html
import importlib
import itertools
import json
import math
from pathlib import Path
import sys
import time
import traceback

SCRIPT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPT_ROOT))
PARENT = "inspire_sweep_baseline/Inspire-Sweep-Prof-Final-v0"
TASK = "inspire_sweep_baseline/Inspire-Sweep-Prof-Final-GoalSpawn-v0"
CATEGORIES = ("Pull", "Push", "Right", "Left")
TOP_WIDTH_M = 1.8
TOP_CENTER_X_M = .15
PARENT_PATHS = (
    "inspire_sweep_baseline/envs/prof_final_envs.py",
    "inspire_sweep_baseline/runtime/prof_final.py",
    "inspire_sweep_baseline/mdp/events/prof_final.py",
    "inspire_sweep_baseline/mdp/event_functions/prof_final.py",
)


def normalized(value):
    if isinstance(value, dict):
        return {str(k): normalized(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [normalized(v) for v in value]
    if callable(value):
        return f"{value.__module__}:{value.__qualname__}"
    if isinstance(value, Path):
        return str(value)
    return value


def differences(before, after, path=""):
    if isinstance(before, dict) and isinstance(after, dict):
        return [change for key in sorted(before.keys() | after.keys())
                for change in differences(before.get(key), after.get(key), path + "/" + key)]
    if before == after:
        return []
    return [{"path": path, "before": before, "after": after}]


def parent_hashes():
    return {path: hashlib.sha256((SCRIPT_ROOT / path).read_bytes()).hexdigest()
            for path in PARENT_PATHS}


def category(delta):
    """Shelf coordinates: 12=-X, 3=+Y, 6=+X, 9=-Y."""
    angle = math.degrees(math.atan2(float(delta[1]), -float(delta[0]))) % 360.
    if abs(angle - 180.) <= 15. + 1.e-6:
        kind = "Pull"
    elif min(angle, 360. - angle) <= 15. + 1.e-6:
        kind = "Push"
    else:
        kind = "Right" if angle < 180. else "Left"
    return kind, angle


def hull(points):
    """Small independent monotone-chain hull; handles degenerate projections."""
    points = sorted(set(tuple(map(float, p)) for p in points))
    if len(points) <= 1:
        return points

    def cross(o, a, b):
        return (a[0]-o[0])*(b[1]-o[1]) - (a[1]-o[1])*(b[0]-o[0])

    lower, upper = [], []
    for p in points:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 1.e-12:
            lower.pop()
        lower.append(p)
    for p in reversed(points):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 1.e-12:
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]


def intersects(a, b, tolerance=1.e-6):
    """SAT overlap of two convex footprints, including line-segment extrusions."""
    axes = [(1., 0.), (0., 1.)]
    for poly in (a, b):
        for p, q in zip(poly, poly[1:] + poly[:1]):
            dx, dy = q[0]-p[0], q[1]-p[1]
            length = math.hypot(dx, dy)
            if length > 1.e-12:
                axes.append((-dy/length, dx/length))
    for x, y in axes:
        pa = [p[0]*x+p[1]*y for p in a]
        pb = [p[0]*x+p[1]*y for p in b]
        if max(pa) <= min(pb)+tolerance or max(pb) <= min(pa)+tolerance:
            return False
    return True


def extrusion(a, b, front=.2):
    if a[0] > front or b[0] > front:
        t = (front-a[0])/(b[0]-a[0])
        intersection = (front, a[1]+t*(b[1]-a[1]))
        a, b = (intersection if a[0] > front else a), (intersection if b[0] > front else b)
    return hull((a[:2], b[:2], (front, b[1]), (front, a[1])))


def compare_contracts(gym, load_cfg):
    if TASK.endswith('-v3'):
        parent_task = TASK[:-1]+'2'
        parent = load_cfg(parent_task, 'env_cfg_entry_point')
        child = load_cfg(TASK, 'env_cfg_entry_point')
        before = normalized(parent.to_dict())
        changes = differences(before, normalized(child.to_dict()))
        assert {c['path'] for c in changes} == {
            '/max_obstacles', '/goal_spawn_legacy_height_fraction',
            '/events/object_spawn/params/ik_params/hand_drive_bounds'}, changes
        assert child.max_obstacles == child._layout_capacity() == 10
        assert child.goal_spawn_legacy_height_fraction == .5
        base = load_cfg(PARENT, 'env_cfg_entry_point')
        assert child.events.object_spawn.params['ik_params']['hand_drive_bounds'] == base.events.object_spawn.params['ik_params']['hand_drive_bounds']
        assert type(child).__bases__ == (type(parent),)
        def resolve(ref):
            module, name = ref.split(':')
            return getattr(importlib.import_module(module), name)
        assert resolve(gym.spec(TASK).entry_point).__bases__ == (resolve(gym.spec(parent_task).entry_point),)
        parent_runner = load_cfg(parent_task, 'rsl_rl_cfg_entry_point')
        runner = load_cfg(TASK, 'rsl_rl_cfg_entry_point')
        runner_changes = differences(normalized(parent_runner.to_dict()), normalized(runner.to_dict()))
        assert {c['path'] for c in runner_changes} == {'/experiment_name'}, runner_changes
        assert type(runner).__bases__ == (type(parent_runner),)
        assert normalized(load_cfg(parent_task, 'env_cfg_entry_point').to_dict()) == before
        return dict(environment_changes=changes, runner_changes=runner_changes,
                    parent_config_preserved=True, direct_env_cfg_inheritance=True,
                    direct_runtime_inheritance=True)
    if TASK.endswith('-v2'):
        parent_task = 'inspire_sweep_baseline/Inspire-Sweep-Prof-Final-GoalSpawn-v1'
        parent = load_cfg(parent_task, 'env_cfg_entry_point')
        child = load_cfg(TASK, 'env_cfg_entry_point')
        before, after = normalized(parent.to_dict()), normalized(child.to_dict())
        changes = differences(before, after)
        assert {c['path'] for c in changes} == {
            '/events/object_geometry/func', '/goal_spawn_hand_segment_width_m',
            '/goal_spawn_target_segment_width_m',
            '/events/object_spawn/params/max_goal_distance',
            '/goal_spawn_hand_target_distance_m', '/goal_spawn_hand_within_shelf_strip',
            '/goal_spawn_exterior_either_side', '/goal_spawn_recovery_batches',
            '/goal_spawn_recovery_candidates'}, changes
        assert child.events.object_spawn.params['min_goal_distance'] == .07
        assert child.events.object_spawn.params['max_goal_distance'] == .15
        assert parent.events.object_spawn.params['max_goal_distance'] == .20
        assert tuple(child.goal_spawn_hand_target_distance_m) == (.10, .30)
        assert child.goal_spawn_hand_within_shelf_strip and child.goal_spawn_exterior_either_side
        assert child.goal_spawn_recovery_batches == 4 and child.goal_spawn_recovery_candidates == 64
        assert not hasattr(parent, 'goal_spawn_recovery_batches')
        assert not hasattr(parent, 'goal_spawn_hand_target_distance_m')
        assert type(child).__bases__ == (type(parent),)
        parent_runtime = gym.spec(parent_task).entry_point
        runtime = gym.spec(TASK).entry_point
        def resolve(ref):
            module, name = ref.split(':')
            return getattr(importlib.import_module(module), name)
        assert resolve(runtime).__bases__ == (resolve(parent_runtime),)
        parent_runner = load_cfg(parent_task, 'rsl_rl_cfg_entry_point')
        runner = load_cfg(TASK, 'rsl_rl_cfg_entry_point')
        runner_changes = differences(normalized(parent_runner.to_dict()), normalized(runner.to_dict()))
        assert {c['path'] for c in runner_changes} == {'/experiment_name'}, runner_changes
        assert type(runner).__bases__ == (type(parent_runner),)
        assert child.max_obstacles == child._layout_capacity() == 5
        assert child.obstacle_observation_slots == 16
        assert normalized(load_cfg(parent_task, 'env_cfg_entry_point').to_dict()) == before
        return dict(environment_changes=changes, runner_changes=runner_changes,
                    parent_config_preserved=True, direct_env_cfg_inheritance=True,
                    direct_runtime_inheritance=True, parent_runtime=parent_runtime, runtime=runtime)
    parent, child = load_cfg(PARENT, "env_cfg_entry_point"), load_cfg(TASK, "env_cfg_entry_point")
    before, after = normalized(parent.to_dict()), normalized(child.to_dict())
    changes = differences(before, after)
    for key in ("observations", "actions", "commands", "rewards", "terminations", "curriculum", "sim"):
        assert before[key] == after[key], ("Unrequested manager change", key,
                                          differences(before[key], after[key]))
    assert issubclass(type(child), type(parent)) and type(child).__bases__ == (type(parent),)
    parent_ref, child_ref = gym.spec(PARENT).entry_point, gym.spec(TASK).entry_point

    def resolve(ref):
        module, name = ref.split(":")
        return getattr(importlib.import_module(module), name)

    assert resolve(child_ref).__bases__ == (resolve(parent_ref),)
    allowed = {"/max_obstacles", "/target_spawn_extra_inset_m", "/reset_recovery_enabled",
               "/prefetch_reset_scenes", "/events/object_spawn/func", "/events/object_geometry/func",
               "/events/object_spawn/params/min_goal_distance", "/events/object_spawn/params/max_goal_distance"}
    unexpected = [c for c in changes if c["path"] not in allowed
                  and not c["path"].startswith("/events/object_spawn/params/ik_params/")
                  and not c["path"].startswith("/goal_spawn_")]
    assert not unexpected, unexpected
    parent_runner = normalized(load_cfg(PARENT, "rsl_rl_cfg_entry_point").to_dict())
    child_runner = normalized(load_cfg(TASK, "rsl_rl_cfg_entry_point").to_dict())
    runner_changes = differences(parent_runner, child_runner)
    assert {c["path"] for c in runner_changes} <= {"/experiment_name"}, runner_changes
    assert normalized(load_cfg(PARENT, "env_cfg_entry_point").to_dict()) == before
    expected_capacity = 5 if TASK.endswith('-v1') else 16
    assert child.max_obstacles == child._layout_capacity() == expected_capacity
    assert child.obstacle_observation_slots == 16
    previous_changes = None
    if TASK.endswith('-v1'):
        previous = load_cfg("inspire_sweep_baseline/Inspire-Sweep-Prof-Final-GoalSpawn-v0", "env_cfg_entry_point")
        previous_changes = differences(normalized(previous.to_dict()), after)
        assert previous_changes == [{"path": "/max_obstacles", "before": 16, "after": 5}], previous_changes
    return {"environment_changes": changes, "runner_changes": runner_changes,
            "goal_spawn_v0_to_current_changes": previous_changes,
            "parent_config_preserved": True, "direct_env_cfg_inheritance": True,
            "direct_runtime_inheritance": True, "parent_runtime": parent_ref, "runtime": child_ref}


def read_visible_geometry_bounds(raw, torch):
    """Check real mesh vertices, rather than trusting spawn bounding metadata."""
    import numpy as np
    from pxr import Usd, UsdGeom
    from isaaclab.sim.utils import get_current_stage
    stage = get_current_stage()
    transforms = UsdGeom.XformCache(Usd.TimeCode.Default())
    names = tuple(raw.cfg.scene.object_collection.rigid_objects)
    templates = {}
    for i, kinds in enumerate(raw._revision_object_kinds):
        for j, kind in enumerate(kinds):
            kind = int(kind)
            if kind in templates:
                continue
            root = stage.GetPrimAtPath(f'{raw.scene.env_prim_paths[i]}/{names[j]}')
            points = []
            for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
                if prim.IsA(UsdGeom.Mesh):
                    vertices = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), dtype=float)
                elif prim.IsA(UsdGeom.Boundable):
                    extent = UsdGeom.Boundable.ComputeExtentFromPlugins(UsdGeom.Boundable(prim), Usd.TimeCode.Default())
                    if extent is None:
                        continue
                    vertices = np.asarray(list(itertools.product(*zip(*extent))), dtype=float)
                else:
                    continue
                if not vertices.size:
                    continue
                matrix, _ = transforms.ComputeRelativeTransform(prim, root)
                points.append((np.c_[vertices, np.ones(len(vertices))]@np.asarray(matrix))[:, :3])
            assert points, ('No actual geometry', str(root.GetPath()))
            vertices = np.concatenate(points)
            templates[kind] = np.stack((vertices.min(0), vertices.max(0)))
        if len(templates) == 8:
            break
    actual = np.asarray([[templates[int(kind)]*raw._final_object_scales[i, j]
                          for j, kind in enumerate(kinds)] for i, kinds in enumerate(raw._revision_object_kinds)])
    raw._verification_geometry_bounds_t = torch.as_tensor(actual, device=raw.device, dtype=torch.float32)
    difference = raw._verification_geometry_bounds_t-raw._revision_bounds_t
    return {'kind_count': len(templates), 'max_absolute_metadata_difference_m': float(difference.abs().max())}


def scene_rows(raw, torch, quat_apply, quat_apply_inverse):
    """Read actual cooked bounds and actual FK, independently of sampler output."""
    obj = raw.scene["object_collection"].data
    shelf = raw.scene["shelf"].data
    from isaaclab.utils.math import quat_conjugate, quat_mul
    bounds = raw._verification_geometry_bounds_t
    signs = bounds.new_tensor(list(itertools.product((0, 1), repeat=3)))
    local_corners = bounds[:, :, None, 0] + signs[None, None] * (
        bounds[:, :, None, 1]-bounds[:, :, None, 0])
    rot = obj.object_link_quat_w[:, :, None].expand(-1, -1, 8, -1)
    corners_w = obj.object_link_pos_w[:, :, None] + quat_apply(rot, local_corners)
    sq = shelf.root_quat_w[:, None, None].expand_as(rot)
    corners = quat_apply_inverse(sq, corners_w-shelf.root_pos_w[:, None, None])
    centers = corners.mean(2)
    goal_delta = quat_apply_inverse(shelf.root_quat_w, raw.sweep_dir)
    goals = centers[:, 0] + goal_delta
    command_goal_w = raw.command_manager.get_command("target_goal_pos")[:, :3]
    command_goal_local = quat_apply_inverse(shelf.root_quat_w, command_goal_w-shelf.root_pos_w)
    hands_w = raw.scene["ee_frame"].data.target_pos_w[:, 0]
    hands = quat_apply_inverse(shelf.root_quat_w, hands_w-shelf.root_pos_w)
    # Check the physical wrist-to-middle-finger axis from actual joint states,
    # independently of the reference quaternion used by the reset sampler.
    robot = raw.scene["robot"].data
    model = raw._initial_pose_collision
    link_pos, link_quat = model.link_poses(robot.joint_pos, robot.root_pos_w, robot.root_quat_w)
    paths = [p.rsplit("/", 1)[-1] for p in model.paths]
    wrist_w = link_pos[:, paths.index("inspire_base_link")]
    middle_w = link_pos[:, paths.index("inspire_middle_force_sensor_3")]
    normal_w = quat_apply(link_quat[:, paths.index("inspire_palm_force_sensor")],
                          hands.new_tensor([[0., 0., 1.]]).expand(raw.num_envs, -1))
    finger_w = middle_w-wrist_w
    finger_w -= (finger_w*normal_w).sum(-1, keepdim=True)*normal_w
    finger_w /= finger_w.norm(dim=-1, keepdim=True)
    finger_local = quat_apply_inverse(shelf.root_quat_w, finger_w)
    finger_angle = torch.rad2deg(torch.acos((-finger_local[:, 0]).clamp(-1., 1.)))
    # For this vertical reference, local pitch and shelf yaw both contribute
    # to horizontal finger rotation: 5+15 degrees, plus the IK tolerance.
    assert (finger_angle <= 20.3).all(), ("Fingers must point base-to-shelf (-X)", finger_angle)
    normal_local = quat_apply_inverse(shelf.root_quat_w, normal_w)
    palm_angle = torch.rad2deg(torch.acos((-normal_local[:, 1]).clamp(-1., 1.)))
    assert (palm_angle <= 22.6).all(), ('Palm must face left (-Y)', palm_angle)
    base_local = quat_apply_inverse(shelf.root_quat_w, robot.root_pos_w-shelf.root_pos_w)
    base_rotation = quat_mul(quat_conjugate(shelf.root_quat_w), robot.root_quat_w)
    hand_low, hand_high = model.boxes(robot.joint_pos, base_local, base_rotation)
    hand_gap = hand_low[:, model.hand_boxes, 2].amin(-1)-raw._goal_spawn_floor_z
    if hasattr(raw.cfg, 'goal_spawn_legacy_height_fraction'):
        assert (hand_gap >= .003).all(), ('Hand must clear the floor', hand_gap)
    else:
        assert ((hand_gap >= .008) & (hand_gap <= .022)).all(), ('Hand floor clearance', hand_gap)
    requested = getattr(raw, "_goal_spawn_requested", raw._active_object_mask[:, 1:].sum(-1))
    data = {"corners": corners.cpu().tolist(), "centers": centers.cpu().tolist(),
            "goals": goals.cpu().tolist(), "delta": goal_delta.cpu().tolist(),
            "hands": hands.cpu().tolist(), "active": raw._active_object_mask.cpu().tolist(),
            "requested": requested.cpu().tolist(), "hands_w": hands_w.cpu().tolist(),
            "finger_direction": finger_local.cpu().tolist(), "finger_angle": finger_angle.cpu().tolist(),
            "palm_direction": normal_local.cpu().tolist(), "palm_angle": palm_angle.cpu().tolist(),
            "hand_gap": hand_gap.cpu().tolist(),
            "hand_outside": raw._hand_spawn_outside.cpu().tolist(),
            "hand_min_x": hand_low[:, model.hand_boxes, 0].amin(-1).cpu().tolist(),
            "hand_min_y": hand_low[:, model.hand_boxes, 1].amin(-1).cpu().tolist(),
            "hand_max_y": hand_high[:, model.hand_boxes, 1].amax(-1).cpu().tolist(),
            "wrist_w": wrist_w.cpu().tolist(), "middle_w": middle_w.cpu().tolist(),
            "centers_w": corners_w.mean(2).cpu().tolist(),
            "goal_w": (corners_w[:, 0].mean(1)+raw.sweep_dir).cpu().tolist(),
            "command_goal_w": command_goal_w.cpu().tolist(),
            "command_goal_local": command_goal_local.cpu().tolist()}
    result = []
    for i in range(raw.num_envs):
        kind, angle = category(data["delta"][i])
        s, g, h = data["centers"][i][0], data["goals"][i], data["hands"][i]
        d = data["delta"][i]
        distance = math.hypot(*d[:2])
        signed = sum((h[k]-s[k])*d[k]/distance for k in (0, 1))
        cross_track = abs((h[0]-s[0])*d[1]-(h[1]-s[1])*d[0])/distance
        footprints = [hull([p[:2] for p in points]) for points in data["corners"][i]]
        active = [j for j, flag in enumerate(data["active"][i]) if flag]
        a, b = extrusion(s, g), extrusion(h, s)
        collisions = [j for j in active[1:]
                      if intersects(footprints[j], a) or intersects(footprints[j], b)]
        overlaps = [(j, k) for j, k in itertools.combinations(active, 2)
                    if intersects(footprints[j], footprints[k])]
        workspace_error = max(max(abs(p[0])-.18, abs(p[1])-.435)
                              for j in active for p in data["corners"][i][j])
        goal_workspace_error = max(max(abs(p[0]+d[0])-.18, abs(p[1]+d[1])-.435)
                                   for p in data['corners'][i][0])
        bottom = min(p[2] for j in active for p in data['corners'][i][j])
        top = max(p[2] for j in active for p in data['corners'][i][j])
        requested_count = int(data["requested"][i])
        row = {"env_id": i, "category": kind, "clock_angle_deg": angle,
               "start_local_m": s, "goal_local_m": g, "hand_local_m": h,
               "goal_distance_m": distance, "hand_halfplane_signed_m": signed,
               "pull_straightness_m": cross_track if kind == "Pull" else None,
               "requested_obstacles": requested_count, "actual_obstacles": len(active)-1,
               "forbidden_obstacle_slots": collisions, "overlapping_object_pairs": overlaps,
               "workspace_violation_m": max(0., workspace_error),
               "goal_workspace_violation_m": max(0., goal_workspace_error),
               "lowest_object_bottom_local_m": bottom, "highest_object_top_local_m": top,
               "start_w": data["centers_w"][i][0], "goal_w": data["goal_w"][i],
               "command_goal_w": data["command_goal_w"][i],
               "command_goal_local_m": data["command_goal_local"][i],
               "S_G_reference": "physical full cooked-bounds center; G=S+sweep_dir",
               "finger_direction_local": data["finger_direction"][i],
               "finger_angle_from_shelf_inward_deg": data["finger_angle"][i],
               "palm_direction_local": data["palm_direction"][i],
               "palm_angle_from_left_deg": data["palm_angle"][i],
               "hand_bottom_floor_clearance_m": data["hand_gap"][i],
               "hand_outside": data["hand_outside"][i],
               "hand_min_x_local_m": data["hand_min_x"][i],
               "wrist_w": data["wrist_w"][i], "middle_finger_w": data["middle_w"][i],
               "hand_w": data["hands_w"][i], "active_slots": active}
        command_params = raw.cfg.events.object_spawn.params
        assert command_params['min_goal_distance']-1.e-5 <= distance <= command_params['max_goal_distance']+1.e-5, row
        assert 0 <= len(active)-1 <= requested_count <= raw.cfg.max_obstacles, row
        assert workspace_error <= 2.e-5, row
        assert goal_workspace_error <= 2.e-5, row
        assert bottom >= raw._goal_spawn_floor_z-2.e-5 and top <= 1.47+2.e-5, row
        # FK acceptance is millimetric. Record the exact residual rather than
        # pretending an IK target and the measured EEF are bitwise identical.
        assert kind == "Pull" or signed <= .003, row
        assert not collisions and not overlaps, row
        if hasattr(raw.cfg, 'goal_spawn_hand_target_distance_m'):
            hand_distance = math.dist(h[:2], s[:2])
            minimum, maximum = raw.cfg.goal_spawn_hand_target_distance_m
            strip = raw.cfg.goal_spawn_shelf_half_extents_m[1]-raw.cfg.goal_spawn_object_edge_clearance_m
            row['hand_target_xy_distance_m'] = hand_distance
            row['hand_shelf_strip_y_m'] = [-strip, strip]
            row['hand_y_bounds_m'] = [data['hand_min_y'][i], data['hand_max_y'][i]]
            assert minimum-2e-5 <= hand_distance <= maximum+2e-5, row
            assert data['hand_min_y'][i] >= -strip-2e-5, row
            assert data['hand_max_y'][i] <= strip+2e-5, row
        if hasattr(raw.cfg, 'goal_spawn_hand_segment_width_m'):
            def swept_projection(a, b, width):
                dx, dy = b[0]-a[0], b[1]-a[1]
                length = math.hypot(dx, dy)
                ox, oy = -dy/length*width/2, dx/length*width/2
                polygon = [(a[0]-ox, a[1]-oy), (b[0]-ox, b[1]-oy),
                           (b[0]+ox, b[1]+oy), (a[0]+ox, a[1]+oy)]
                clipped = []
                for p, q in zip(polygon, polygon[1:]+polygon[:1]):
                    if p[0] <= .2:
                        clipped.append(p)
                    if (p[0] < .2 < q[0]) or (q[0] < .2 < p[0]):
                        t = (.2-p[0])/(q[0]-p[0])
                        clipped.append((.2, p[1]+t*(q[1]-p[1])))
                return hull(clipped+[(.2, p[1]) for p in clipped])
            regions = [swept_projection(h, s, raw.cfg.goal_spawn_hand_segment_width_m),
                       swept_projection(s, g, raw.cfg.goal_spawn_target_segment_width_m)]
            violations = [j for j in active[1:] if any(region and intersects(
                footprints[j], region, tolerance=-raw.cfg.placement_clearance+3e-5) for region in regions)]
            row['segment_sweep_forbidden_xy'] = regions
            row['segment_sweep_violations'] = violations
            assert not violations, row
        if row['hand_outside']:
            params = raw.cfg.events.object_spawn.params['ik_params']
            x_bounds, lateral = params['outside_x_bounds'], params['lateral_offset']
            side = 1. if g[1] <= s[1] else -1.
            assert x_bounds[0]-1e-5 <= h[0] <= x_bounds[1]+1e-5, row
            lateral_gap = (abs(h[1]-s[1]) if getattr(raw.cfg, 'goal_spawn_exterior_either_side', False)
                           else (h[1]-s[1])*side)
            assert lateral[0]-1e-5 <= lateral_gap <= lateral[1]+1e-5, row
            assert row['hand_min_x_local_m'] >= .205-2e-5, row
        else:
            assert abs(h[0]) <= .18+1.e-5 and abs(h[1]) <= .48+1.e-5, row
        result.append(row)
    return result


def setup_cameras(args, sim_utils, Camera, CameraCfg):
    """Create singleton sensors outside the batched InteractiveScene.

    Register before the simulator's first PLAY so ordinary sensor callbacks
    initialize them. A scene-managed singleton would receive 64-row reset IDs
    despite having one timestamp row, causing a CUDA indexing assertion.
    """
    cameras = {}
    for name, focal in (("high_angle", 18.), ("inside_top_down", 7.5)):
        cameras[name] = Camera(CameraCfg(
            prim_path="/World/GoalSpawnPhoto_"+name, update_period=0.,
            update_latest_camera_pose=True,
            width=args.width, height=args.height, data_types=["rgb"],
            spawn=sim_utils.PinholeCameraCfg(focal_length=focal, horizontal_aperture=24.,
                                            clipping_range=(.01, 100.))))
    # USD orthographic projection keeps tall-object tops aligned with their
    # footprints. Keep the eye below the upper board, as in the original view.
    from pxr import UsdGeom
    from isaaclab.sim.utils import get_current_stage
    top = UsdGeom.Camera(get_current_stage().GetPrimAtPath('/World/GoalSpawnPhoto_inside_top_down'))
    top.GetProjectionAttr().Set(UsdGeom.Tokens.orthographic)
    top.GetHorizontalApertureAttr().Set(10*TOP_WIDTH_M)  # USD: tenths of a metre
    top.GetVerticalApertureAttr().Set(10*TOP_WIDTH_M*args.height/args.width)
    return cameras


def project_points(points, eye, right, up, forward, width, height, focal, aperture=24., *,
                   require_in_frame=True, orthographic_width=None):
    """Project from the exact authored view basis, with square camera pixels.

    The local Camera implementation uses fx=fy=width*focal/horizontal_aperture.
    Avoid a dependency on a lazily populated camera pose readback buffer.
    """
    dot = lambda a, b: sum(x*y for x, y in zip(a, b))
    fx = width*focal/aperture
    result = []
    for point in points:
        delta = [p-e for p, e in zip(point, eye)]
        depth = dot(delta, forward)
        if not math.isfinite(depth) or depth <= 1.e-6:
            raise ValueError(f"Point behind camera or invalid projection depth: {point}, depth={depth}")
        scale = fx/depth if orthographic_width is None else width/orthographic_width
        uv = [width/2+scale*dot(delta, right), height/2-scale*dot(delta, up)]
        if not all(math.isfinite(v) for v in uv):
            raise ValueError(f"Nonfinite camera projection: {point}, uv={uv}")
        if require_in_frame and not (0. <= uv[0] < width and 0. <= uv[1] < height):
            raise ValueError(f"S/G/H marker outside photo: {point}, uv={uv}, size={(width, height)}")
        result.append(uv)
    return result


def capture_policy_obbs(raw, observations, index, torch, quat_apply, quat_mul):
    """Decode the actual actor tensors; never substitute full physical bounds.

    Policy OBB layout is center XYZ, size XYZ, quaternion XYZW in current EEF.
    Invalid obstacle slots carry a zero mask and must not be drawn. The world
    reconstruction is checked against the frozen, noisy perception buffers.
    """
    from inspire_sweep_baseline.mdp.observation_functions.prof_revision import (
        target_obb_in_eef, obstacle_obbs_in_eef)
    offset = 0
    for name, dimensions in zip(raw.observation_manager.active_terms['policy'],
                                raw.observation_manager.group_obs_term_dim['policy']):
        count = math.prod(dimensions)
        if name == 'target_obs_state':
            assert count == 10
            break
        offset += count
    else:
        raise AssertionError('Actor target OBB term missing')
    target = observations['policy'][index, offset:offset+10]
    obstacles = observations['obstacles'][index].reshape(16, 11)
    assert torch.equal(target, target_obb_in_eef(raw, perceived=True)[index])
    assert torch.equal(obstacles.flatten(), obstacle_obbs_in_eef(raw, perceived=True)[index])
    assert torch.equal(obstacles[:, 0].bool(), raw._obb_valid[index])
    assert torch.count_nonzero(obstacles[~raw._obb_valid[index]]) == 0
    frame = raw.scene['ee_frame'].data
    epos, equat = frame.target_pos_w[index, 0], frame.target_quat_w[index, 0]
    signs = target.new_tensor(list(itertools.product((-1., 1.), repeat=3)))
    boxes = []
    for slot in [-1]+torch.where(obstacles[:, 0] == 1.)[0].cpu().tolist():
        values = target if slot == -1 else obstacles[slot, 1:]
        center = epos+quat_apply(equat, values[:3])
        rotation = quat_mul(equat, torch.cat((values[9:10], values[6:9])))
        size = values[3:6]
        assert (size > 0).all()
        kind = 'target' if slot == -1 else 'obstacle'
        def cached(field, *, perceived=True):
            prefix = '_perceived_' if perceived else '_obb_'
            value = getattr(raw, prefix+kind+'_'+field)[index]
            return value if slot == -1 else value[slot]
        torch.testing.assert_close(center, cached('pos_w'), atol=1.e-5, rtol=0.)
        torch.testing.assert_close(size, cached('size'), atol=0., rtol=0.)
        # Quaternions q and -q represent the same orientation.
        torch.testing.assert_close((rotation*cached('quat_w')).sum().abs(),
                                   target.new_tensor(1.), atol=2.e-6, rtol=0.)
        corners = center+quat_apply(rotation.expand(8, -1), signs*size/2)
        source = 0 if slot == -1 else int(raw._obb_sources[index, slot])
        assert bool(raw._active_object_mask[index, source]) and (slot == -1 or source > 0)
        boxes.append(dict(label='T' if slot == -1 else f'O{slot:02d}',
            observation_slot=None if slot == -1 else slot, source_object_slot=source,
            input_eef_xyz_size_xyzw=values.cpu().tolist(), center_w_m=center.cpu().tolist(),
            quaternion_wxyz=rotation.cpu().tolist(), size_m=size.cpu().tolist(),
            corners_w_m=corners.cpu().tolist(),
            clean_visible_size_m=cached('size', perceived=False).cpu().tolist()))
    return dict(source='env.reset() actor observations: policy.target_obs_state and obstacles',
        target_policy_slice=[offset, offset+10],
        obstacle_layout='16 x [valid, center XYZ, size XYZ, quaternion XYZW], EEF frame',
        exact_actor_tensor_match=True, noisy_world_buffer_reconstruction_passed=True,
        eef_position_w_m=epos.cpu().tolist(), eef_quaternion_wxyz=equat.cpu().tolist(),
        valid_obstacle_count=len(boxes)-1, obstacle_mask=obstacles[:, 0].cpu().tolist(),
        obstacle_tensor=obstacles.cpu().tolist(), boxes=boxes)


def photograph(raw, cameras, row, destination, torch, quat_apply, quat_mul, quat_apply_inverse):
    from PIL import Image, ImageDraw, ImageFont
    from pxr import UsdGeom
    from isaaclab.sim.utils import get_current_stage
    i = row["env_id"]
    stage = get_current_stage()
    if not hasattr(raw, '_photo_visible_env'):
        for path in raw.scene.env_prim_paths:
            UsdGeom.Imageable(stage.GetPrimAtPath(path)).MakeInvisible()
        raw._photo_visible_env = None
    if raw._photo_visible_env is not None and raw._photo_visible_env != i:
        UsdGeom.Imageable(stage.GetPrimAtPath(raw.scene.env_prim_paths[raw._photo_visible_env])).MakeInvisible()
    UsdGeom.Imageable(stage.GetPrimAtPath(raw.scene.env_prim_paths[i])).MakeVisible()
    raw._photo_visible_env = i
    for slot, name in enumerate(raw.cfg.scene.object_collection.rigid_objects):
        imageable = UsdGeom.Imageable(stage.GetPrimAtPath(f'{raw.scene.env_prim_paths[i]}/{name}'))
        if slot in row['active_slots']:
            imageable.MakeVisible()
        else:
            imageable.MakeInvisible()
    shelf = raw.scene["shelf"].data
    pos, rot = shelf.root_pos_w[i:i+1], shelf.root_quat_w[i:i+1]
    high = cameras["high_angle"]
    top = cameras["inside_top_down"]
    high_eye = pos+quat_apply(rot, pos.new_tensor([[.7, -.95, 1.50]]))
    high_target = pos+quat_apply(rot, pos.new_tensor([[-.08, .03, 1.08]]))
    high_forward = torch.nn.functional.normalize(high_target-high_eye, dim=-1)
    high_right = torch.nn.functional.normalize(torch.cross(
        high_forward, high_forward.new_tensor([[0., 0., 1.]]), dim=-1), dim=-1)
    high_up = torch.cross(high_right, high_forward, dim=-1)
    high.set_world_poses_from_view(high_eye, high_target)
    # Image up=-shelf X (12 o'clock), right=+shelf Y (3 o'clock).
    top_eye = pos+quat_apply(rot, pos.new_tensor([[TOP_CENTER_X_M, 0., 1.48]]))
    top.set_world_poses(positions=top_eye,
        orientations=quat_mul(rot, pos.new_tensor([[math.sqrt(.5), 0., 0., math.sqrt(.5)]])),
        convention="opengl")
    top_right = quat_apply(rot, pos.new_tensor([[0., 1., 0.]]))
    top_up = quat_apply(rot, pos.new_tensor([[-1., 0., 0.]]))
    top_forward = quat_apply(rot, pos.new_tensor([[0., 0., -1.]]))
    bases = {"high_angle": (high_eye, high_right, high_up, high_forward),
             "inside_top_down": (top_eye, top_right, top_up, top_forward)}
    for camera in cameras.values():
        # Singleton camera reset updates its pose only; no physics is advanced.
        camera.reset()
    for _ in range(5):
        raw.sim.render()
    destination.mkdir(parents=True, exist_ok=False)
    try:
        font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 21)
        small = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 17)
    except OSError:
        font = small = ImageFont.load_default()
    files = {}
    for name, camera in (("high_angle", high), ("inside_top_down", top)):
        camera.update(raw.step_dt, force_recompute=True)
        assert camera.data.output["rgb"].shape[0] == 1, "Photos must use two global render products"
        image = Image.fromarray(camera.data.output["rgb"][0, :, :, :3].cpu().numpy())
        image.save(destination/(name+"_clean.png"))
        annotated = image.copy()
        draw = ImageDraw.Draw(annotated)
        basis = [v[0].cpu().tolist() for v in bases[name]]
        uv = project_points([row["start_w"], row["goal_w"], row["hand_w"]], *basis,
                            image.width, image.height, camera.cfg.spawn.focal_length,
                            camera.cfg.spawn.horizontal_aperture,
                            orthographic_width=TOP_WIDTH_M if name == 'inside_top_down' else None)
        row.setdefault("camera_projection", {})[name] = dict(
            eye_w=basis[0], right_w=basis[1], up_w=basis[2], forward_w=basis[3],
            projection='orthographic' if name == 'inside_top_down' else 'perspective',
            marker_uv=dict(zip(("S", "G", "H"), uv)))
        if 'policy_obbs' in row:
            for box in row['policy_obbs']['boxes']:
                vertices = project_points(box['corners_w_m'], *basis, image.width, image.height,
                    camera.cfg.spawn.focal_length, camera.cfg.spawn.horizontal_aperture,
                    require_in_frame=False, orthographic_width=TOP_WIDTH_M if name == 'inside_top_down' else None)
                color = '#ff912e' if box['label'] == 'T' else '#53ff8a'
                for a in range(8):
                    for axis in (1, 2, 4):
                        b = a ^ axis
                        if a < b:
                            line = (*vertices[a], *vertices[b])
                            draw.line(line, fill='#102019', width=5)
                            draw.line(line, fill=color, width=3)
                # Top face of the reconstructed world OBB, labeled by policy slot.
                x = sum(v[0] for v in vertices)/8
                y = min(v[1] for v in vertices)-21
                draw.text((max(3, min(image.width-45, x)), max(87, y)), box['label'],
                          fill=color, font=small, stroke_width=2, stroke_fill='#102019')
                box.setdefault('projected_corners_uv', {})[name] = vertices
        (destination/"scene.json").write_text(json.dumps(row, indent=2)+"\n", encoding="utf-8")
        colors = ("#ff721c", "#ffe46a", "#42ddff")
        sx, sy = uv[0]
        gx, gy = uv[1]
        draw.line((sx, sy, gx, gy), fill=colors[1], width=4)
        angle = math.atan2(gy-sy, gx-sx)
        draw.polygon([(gx, gy), (gx-15*math.cos(angle-.5), gy-15*math.sin(angle-.5)),
                      (gx-15*math.cos(angle+.5), gy-15*math.sin(angle+.5))], fill=colors[1])
        for label, (x, y), color in zip(("S", "G", "H"), uv, colors):
            draw.ellipse((x-9, y-9, x+9, y+9), outline="#111111", width=4)
            draw.ellipse((x-7, y-7, x+7, y+7), fill=color)
            draw.text((x+12, y-14), label, fill=color, font=font, stroke_width=2, stroke_fill="#111111")
        (wx, wy), (fx, fy) = project_points([row["wrist_w"], row["middle_finger_w"]], *basis,
                            image.width, image.height, camera.cfg.spawn.focal_length,
                            camera.cfg.spawn.horizontal_aperture, require_in_frame=False,
                            orthographic_width=TOP_WIDTH_M if name == 'inside_top_down' else None)
        draw.line((wx, wy, fx, fy), fill="#ed80ff", width=5)
        angle = math.atan2(fy-wy, fx-wx)
        draw.polygon([(fx, fy), (fx-17*math.cos(angle-.5), fy-17*math.sin(angle-.5)),
                      (fx-17*math.cos(angle+.5), fy-17*math.sin(angle+.5))], fill="#ed80ff")
        w, h = image.size
        draw.rectangle((0, 0, w, 84), fill="#142028")
        draw.text((16, 10), f'{row["category"]} | {row["clock_angle_deg"]:.1f} deg | '
                  f'obstacles {row["actual_obstacles"]}/{row["requested_obstacles"]} | '
                  f'{"OUTSIDE" if row["hand_outside"] else "INSIDE"} | batch {row["reset_batch"]}, env {i}', fill="white", font=font)
        s, g = row["start_local_m"], row["goal_local_m"]
        draw.text((16, 45), f'S=({s[0]:+.3f}, {s[1]:+.3f}) m  '
                  f'G=({g[0]:+.3f}, {g[1]:+.3f}) m  S->G={row["goal_distance_m"]*100:.1f} cm',
                  fill="#d6e2e8", font=small)
        footer_height = 62 if 'policy_obbs' in row else 36
        draw.rectangle((0, h-footer_height, w, h), fill="#142028")
        draw.text((16, h-footer_height+7), f'Palm: left | Hand-floor: {row["hand_bottom_floor_clearance_m"]*100:.1f} cm | Pink: fingers (-X)',
                  fill="white", font=small)
        if 'policy_obbs' in row:
            draw.text((16, h-28), 'Orange T: target OBB', fill='#ff912e', font=small)
            draw.text((225, h-28), f'Green Oxx: obstacle OBBs ({row["policy_obbs"]["valid_obstacle_count"]}/16 valid)',
                      fill='#53ff8a', font=small)
            draw.text((650, h-28), 'Actor input: visible fragments + perception noise', fill='white', font=small)
        annotated.save(destination/(name+".png"))
        files[name] = str(destination.name+"/"+name+".png")
        files[name+"_clean"] = str(destination.name+"/"+name+"_clean.png")
    (destination/"scene.json").write_text(json.dumps(row, indent=2)+"\n", encoding="utf-8")
    return files


def build_gallery(output, scenes):
    from PIL import Image, ImageDraw
    tiles, cards = [], []
    for row in scenes:
        photos = row["photos"]
        image = Image.open(output/photos["inside_top_down"]).convert("RGB")
        image.thumbnail((640, 360))
        tile = Image.new("RGB", (640, 390), "#142028")
        tile.paste(image, ((640-image.width)//2, 0))
        ImageDraw.Draw(tile).text((14, 369), f'{row["scene_id"]} | S ({row["start_local_m"][0]:+.3f}, '
            f'{row["start_local_m"][1]:+.3f}) | {row["clock_angle_deg"]:.1f} deg', fill="white")
        tiles.append(tile)
        links = " ".join(f'<a href="{html.escape(path)}">{html.escape(name)}</a>'
                         for name, path in photos.items())
        cards.append(f'<article id="{html.escape(row["scene_id"])}"><h2>{html.escape(row["scene_id"])} · {"외부 시작" if row["hand_outside"] else "내부 시작"}</h2>'
            f'<a href="{html.escape(photos["inside_top_down"])}"><img src="{html.escape(photos["inside_top_down"])}"></a>'
            f'<a href="{html.escape(photos["high_angle"])}"><img src="{html.escape(photos["high_angle"])}"></a>'
            f'<p>{links}</p><p><a href="{html.escape(row["scene_id"])}/scene.json">Geometry JSON</a></p></article>')
    if tiles:
        sheet = Image.new("RGB", (4*640, math.ceil(len(tiles)/4)*390), "#142028")
        for i, tile in enumerate(tiles):
            sheet.paste(tile, ((i % 4)*640, (i//4)*390))
        sheet.save(output/"contact_sheet.png")
    page = '<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width">'
    page += '<title>Goal-conditioned spawn: actual resets</title><style>body{font:16px system-ui;background:#edf2f5;color:#172630;margin:24px}main{max-width:1600px;margin:auto}article{background:white;padding:18px;margin:24px 0;border-radius:12px}img{width:49%;height:auto}a{color:#075a9f;margin-right:10px}h2{font-size:20px}@media(max-width:800px){img{width:100%}}</style><main>'
    page += '<h1>목표 방향 기반 스폰: 실제 초기 장면</h1><p>실제 reset이 승인한 장면입니다. 물체·목표·로봇을 촬영용으로 옮기지 않았습니다. S/G는 실제 메시 전체 외곽의 시작/목표 중심, H는 실제 EEF입니다. 전역 목표 마커·경계상자·손 좌표축은 숨기고 S/G/H를 주석으로 표시했습니다. 환경의 목표 명령 원본은 scene.json의 command_goal_w에 함께 기록했습니다. 위에서 보는 사진은 12시=-X, 3시=+Y, 6시=로봇 베이스(+X), 9시=-Y입니다.</p>'
    page += '<p>손끝은 선반 안쪽(-X), 손바닥은 로봇 시점 왼쪽(-Y), 손등은 오른쪽입니다. 손 최하단은 바닥 위1~2cm입니다. 분홍 화살표는 손목→중지 방향입니다. 사진에서는 선택한 환경의 활성 물체만 표시합니다.</p>'
    page += '<p>환경은 reset마다 외부 시작 여부를 확률20%로 추첨하고 재시도 중에도 유지합니다. 외부는 실제 손 전체가 선반 정면보다 베이스 쪽으로5~25mm 여유를 갖도록 회전별 EEF X를 계산합니다. 타겟의 목표 Y 반대쪽10~18cm 규칙은 참조 환경과 같습니다. 사진의 INSIDE/OUTSIDE는 실제 시작 구분입니다.</p>'
    page += '<p>외부 시작 바로보기: '+''.join(f'<a href="#{html.escape(row["scene_id"])}">{html.escape(row["category"])}</a>'
        for row in scenes if row['hand_outside'])+'</p>'
    page += '<p>탑뷰는 직교 투영으로 물체 높이에 따른 원근 확대를 제거했습니다. 목표 거리는7~20cm이며, 실제 메시 전체가 기둥 안쪽의 안전 영역에 들어가는지 검사합니다.</p>'
    if any('policy_obbs' in row for row in scenes):
        page += '<p><strong style="color:#a64700">주황색 T = 정책에 전달되는 타겟 OBB</strong> · <strong style="color:#13713b">초록색 O00~O15 = 유효한 장애물 관측 슬롯의 OBB</strong>입니다. 정면 가림 판정으로 얻은 관측 영역에 인식 노이즈를 적용한 실제 actor 입력을 EEF 좌표에서 월드 좌표로 복원했습니다. 물체 전체의 정답 상자가 아닙니다. 완전히 가려지거나 관측 기준을 통과하지 못한 물체는 표시되지 않으며, 한 물체가 여러 관측 조각으로 나뉘어 상자가 여러 개 생길 수 있습니다. 선은 가림과 무관하게 위에 겹쳐 그립니다. O 번호는 물체 번호가 아닌 정책 슬롯 번호이며, scene.json에 원본 물체 번호와 입력값을 기록했습니다. S/G/H와 분홍 화살표는 설명용 주석입니다. *_clean은 주석 없는 원본입니다.</p>'
    page += '<p><a href="contact_sheet.png">전체 장면 모아보기</a><a href="result.json">검증 결과 JSON</a><a href="manifest.json">사진 목록 JSON</a></p>'
    page += ''.join(cards)+'</main></html>'
    (output/"index.html").write_text(page, encoding="utf-8")


def main():
    global TASK
    from isaaclab.app import AppLauncher
    from cli_args import apply_renderer_compatibility
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=(TASK, "inspire_sweep_baseline/Inspire-Sweep-Prof-Final-GoalSpawn-v1",
                                         "inspire_sweep_baseline/Inspire-Sweep-Prof-Final-GoalSpawn-v2",
                                         "inspire_sweep_baseline/Inspire-Sweep-Prof-Final-GoalSpawn-v3"),
                        default=TASK, help="Goal-spawn version to validate; v1 caps physical obstacles at five")
    parser.add_argument("--num_envs", "--num-envs", type=int, default=64)
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--reset-batches", type=int, default=8)
    parser.add_argument("--photos-per-direction", type=int, default=4)
    parser.add_argument("--outside-photos-per-direction", type=int, default=0,
                        help="Number of exterior examples within each direction's total photo quota")
    parser.add_argument("--photo-start-batch", type=int, default=0,
                        help="First zero-based reset batch eligible for photos; earlier batches are still validated")
    parser.add_argument("--skip-photos", action="store_true")
    parser.add_argument("--policy-obbs", action="store_true",
                        help="Overlay the exact noisy target/valid obstacle OBBs decoded from actor inputs")
    parser.add_argument("--config-only", action="store_true")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--seed", type=int, default=137)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/prof_final_goal_spawn_validation"))
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    TASK = args.task
    if args.num_envs < 2 or args.steps < 1 or args.reset_batches < 1 or args.photos_per_direction < 1:
        parser.error("Use at least 2 environments, 1 step, 1 reset batch and 1 photo per direction")
    if not 0 <= args.photo_start_batch < args.reset_batches:
        parser.error("--photo-start-batch must lie between 0 and --reset-batches minus 1")
    if not 0 <= args.outside_photos_per_direction <= args.photos_per_direction:
        parser.error("Exterior photo quota must be between zero and --photos-per-direction")
    if not args.skip_photos and not args.config_only:
        args.enable_cameras = True
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    hashes = parent_hashes()
    report = {"status": "running", "task": TASK, "seed": args.seed, "num_envs": args.num_envs,
              "parent_source_sha256": hashes, "reset_batches": [], "scenes": [],
              "photo_start_batch": args.photo_start_batch}
    apply_renderer_compatibility(args)
    app = AppLauncher(args).app
    env = None
    try:
        import gymnasium as gym
        import torch
        import isaaclab.sim as sim_utils
        from isaaclab.sensors import Camera, CameraCfg
        from isaaclab.utils.math import quat_apply, quat_apply_inverse, quat_mul
        from isaaclab_tasks.utils import load_cfg_from_registry, parse_env_cfg
        import inspire_sweep_baseline  # noqa: F401
        report["configuration"] = compare_contracts(gym, load_cfg_from_registry)
        if args.config_only:
            report["status"] = "passed"
            return
        cfg = parse_env_cfg(TASK, device=args.device or "cuda:0", num_envs=args.num_envs)
        cfg.seed = args.seed
        cfg.log_dir = str(output)
        if args.num_envs <= 64:
            cfg.sim.physx.gpu_found_lost_aggregate_pairs_capacity = min(
                cfg.sim.physx.gpu_found_lost_aggregate_pairs_capacity, 2**20)
        if not args.skip_photos:
            cfg.scene.ee_frame.debug_vis = False
            report["photo_visual_overrides"] = {
                "ee_frame_debug_vis": False, "native_green_goal_marker_hidden": True,
                "physical_target_orange_box_retained": False,
                "only_selected_environment_and_active_objects_visible": True,
                "top_down_orthographic_width_m": TOP_WIDTH_M,
                "goal_commands_and_physics_unchanged": True}
        cameras = {} if args.skip_photos else setup_cameras(args, sim_utils, Camera, CameraCfg)
        report["gpu_device"] = torch.cuda.get_device_name()
        started = time.perf_counter()
        env = gym.make(TASK, cfg=cfg)
        raw = env.unwrapped
        report['actual_vertex_geometry'] = read_visible_geometry_bounds(raw, torch)
        if not args.skip_photos:
            command_term = raw.command_manager.get_term("target_goal_pos")
            if hasattr(command_term, "_goal_marker"):
                command_term._goal_marker.set_visibility(False)
            if hasattr(command_term, '_target_box_marker'):
                command_term._target_box_marker.set_visibility(False)
        assert all(camera.num_instances == 1 for camera in cameras.values())
        assert all(camera not in raw.scene.sensors.values() for camera in cameras.values())
        torch.cuda.synchronize()
        report["construction_s"] = time.perf_counter()-started
        chosen = {kind: [] for kind in CATEGORIES}
        observations = None
        for batch in range(args.reset_batches):
            torch.cuda.synchronize()
            started = time.perf_counter()
            observations, _ = env.reset(seed=args.seed if batch == 0 else None)
            torch.cuda.synchronize()
            reset_s = time.perf_counter()-started
            assert observations["policy"].shape == (args.num_envs, 108)
            assert observations["obstacles"].shape == (args.num_envs, 176)
            assert all(torch.isfinite(v).all() for v in observations.values())
            rows = scene_rows(raw, torch, quat_apply, quat_apply_inverse)
            for row in rows:
                row["reset_batch"] = batch
            report["reset_batches"].append({"batch": batch, "reset_s": reset_s,
                "category_histogram": {kind: sum(r["category"] == kind for r in rows) for kind in CATEGORIES},
                "actual_obstacle_histogram": {str(n): sum(r["actual_obstacles"] == n for r in rows) for n in range(17)},
                "max_hand_halfplane_residual_m": max((r["hand_halfplane_signed_m"] for r in rows
                                                        if r["category"] != "Pull"), default=0.),
                "rows": rows, "reset_metrics": {k: float(v) for k, v in raw._reset_diagnostics.items()}})
            if not args.skip_photos and batch >= args.photo_start_batch:
                # Prefer naturally occurring straight Pull examples. Rank only
                # existing accepted scenes; never move H, S or G for a photo.
                photo_rows = sorted(rows, key=lambda row: (
                    CATEGORIES.index(row["category"]),
                    row["pull_straightness_m"] if row["category"] == "Pull" else row["env_id"]))
                for row in photo_rows:
                    existing = chosen[row["category"]]
                    if len(existing) >= args.photos_per_direction:
                        continue
                    quota = (args.outside_photos_per_direction if row['hand_outside'] else
                             args.photos_per_direction-args.outside_photos_per_direction)
                    if sum(p['hand_outside'] == row['hand_outside'] for p in existing) >= quota:
                        continue
                    # Keep actual S, G locations and angles visibly different.
                    if any(math.dist(row["start_local_m"][:2], p["start_local_m"][:2]) < .025
                           or math.dist(row["goal_local_m"][:2], p["goal_local_m"][:2]) < .025
                           or min(abs(row["clock_angle_deg"]-p["clock_angle_deg"]),
                                  360.-abs(row["clock_angle_deg"]-p["clock_angle_deg"])) < .5
                           for p in report["scenes"]):
                        continue
                    row = dict(row)
                    row["scene_id"] = f'{row["category"].lower()}_{len(existing)+1:02d}'
                    if args.policy_obbs:
                        row['policy_obbs'] = capture_policy_obbs(raw, observations, row['env_id'],
                                                               torch, quat_apply, quat_mul)
                    row["photos"] = photograph(raw, cameras, row, output/row["scene_id"], torch,
                                                quat_apply, quat_mul, quat_apply_inverse)
                    existing.append(row)
                    report["scenes"].append(row)
            print(json.dumps({"reset_batch": batch, "reset_s": reset_s,
                  "photos": {k: len(v) for k, v in chosen.items()}}), flush=True)
        # Explicit seeds must rebuild the hand reservoir reproducibly. Compare
        # actual physical/FK results, not just the requested command vectors.
        def seeded_snapshot():
            return {"objects": raw.scene["object_collection"].data.object_link_state_w.clone(),
                    "joints": raw.scene["robot"].data.joint_pos.clone(),
                    "hand_w": raw.scene["ee_frame"].data.target_pos_w[:, 0].clone(),
                    "goal": raw.command_manager.get_command("target_goal_pos").clone(),
                    "active": raw._active_object_mask.clone(),
                    "outside": raw._hand_spawn_outside.clone(),
                    "requested": raw._goal_spawn_requested.clone()}

        env.reset(seed=args.seed)
        repeated_before = seeded_snapshot()
        env.reset(seed=args.seed)
        repeated_after = seeded_snapshot()
        for key, value in repeated_before.items():
            assert torch.equal(value, repeated_after[key]), ("Explicit-seed reset is not reproducible", key)
        report["seed_reproducibility"] = {"seed": args.seed, "reset_count": 2,
            "exactly_equal_fields": list(repeated_before), "actual_S_G_H_and_physics_equal": True}
        # A partial reset must preserve every unselected physical and frozen row.
        selected = torch.tensor(sorted({0, args.num_envs//2}), device=raw.device)
        unaffected = torch.ones(args.num_envs, dtype=torch.bool, device=raw.device)
        unaffected[selected] = False
        tracked = {"objects": raw.scene["object_collection"].data.object_link_state_w,
                   "joints": raw.scene["robot"].data.joint_pos,
                   "goal": raw.command_manager.get_command("target_goal_pos"),
                   "active": raw._active_object_mask,
                   "outside": raw._hand_spawn_outside,
                   "perceived_target": raw._perceived_target_pos_w,
                   "perceived_obstacles": raw._perceived_obstacle_pos_w}
        before = {key: value.clone() for key, value in tracked.items()}
        raw.reset(env_ids=selected)
        after = {"objects": raw.scene["object_collection"].data.object_link_state_w,
                 "joints": raw.scene["robot"].data.joint_pos,
                 "goal": raw.command_manager.get_command("target_goal_pos"),
                 "active": raw._active_object_mask,
                 "outside": raw._hand_spawn_outside,
                 "perceived_target": raw._perceived_target_pos_w,
                 "perceived_obstacles": raw._perceived_obstacle_pos_w}
        for key, value in before.items():
            assert torch.equal(value[unaffected], after[key][unaffected]), key
        scene_rows(raw, torch, quat_apply, quat_apply_inverse)
        report["partial_reset_preserved_other_rows"] = True
        actions = torch.zeros((args.num_envs, raw.action_manager.total_action_dim), device=raw.device)
        started = time.perf_counter()
        completed = 0
        for _ in range(args.steps):
            observations, reward, terminated, truncated, _ = env.step(actions)
            assert torch.isfinite(reward).all()
            assert all(torch.isfinite(value).all() for value in observations.values())
            completed += int((terminated | truncated).sum())
        torch.cuda.synchronize()
        report["steps"] = {"count": args.steps, "elapsed_s": time.perf_counter()-started,
                            "completed_episodes": completed, "all_observations_rewards_finite": True}
        report["photo_counts"] = {k: len(v) for k, v in chosen.items()}
        all_rows = [r for batch in report['reset_batches'] for r in batch['rows']]
        report['hand_start_mixture'] = dict(requested_outside_probability=.2,
            outside_count=sum(r['hand_outside'] for r in all_rows), total=len(all_rows),
            outside_fraction=sum(r['hand_outside'] for r in all_rows)/len(all_rows),
            outside_photo_count=sum(r['hand_outside'] for r in report['scenes']))
        if not args.skip_photos:
            missing = {k: len(v) for k, v in chosen.items() if len(v) < args.photos_per_direction}
            assert not missing, ("Insufficient distinct native reset photos; increase --reset-batches", missing)
        report["status"] = "passed"
    except BaseException:
        report["status"] = "failed"
        report["error"] = traceback.format_exc()
        raise
    finally:
        if env is not None:
            # Stop the target-box post-update callback while its environment
            # still owns scene. App shutdown renders after env.close() removes
            # scene, so leaving that callback subscribed raises during teardown.
            env.unwrapped.command_manager.set_debug_vis(False)
            report["teardown_command_debug_callbacks_disabled"] = True
        report["parent_source_unchanged_during_validation"] = parent_hashes() == hashes
        if not report["parent_source_unchanged_during_validation"]:
            report["status"] = "failed"
        if report["scenes"]:
            report["scenes"].sort(key=lambda s: (CATEGORIES.index(s["category"]), s["scene_id"]))
            (output/"manifest.json").write_text(json.dumps({"task": TASK, "scenes": report["scenes"]}, indent=2)+"\n", encoding="utf-8")
            build_gallery(output, report["scenes"])
        (output/"result.json").write_text(json.dumps(report, indent=2, default=str)+"\n", encoding="utf-8")
        print(json.dumps({"status": report["status"], "report": str(output/"result.json"),
                          "gallery": str(output/"index.html") if report["scenes"] else None}), flush=True)
        if env is not None:
            env.close()
        app.close()


if __name__ == "__main__":
    main()
