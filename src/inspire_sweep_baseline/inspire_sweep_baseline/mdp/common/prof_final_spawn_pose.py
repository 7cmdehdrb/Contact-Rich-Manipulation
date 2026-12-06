"""Goal-conditioned hand/scene sampling, without replaying an old scene.

Only inverse-kinematic hand proposals are cached. Every proposal is checked
against the current target, goal and half-plane before it can be selected.
"""

from time import perf_counter
from itertools import count

import torch
from isaaclab.utils.math import quat_apply, quat_apply_inverse, quat_conjugate, quat_mul

from .prof_revision_initial_pose import (
    InitialHandRandomizer, RobotCollisionModel, hand_start_candidates, reference_outside_valid)
from .prof_final_spawn_layout import hand_domain_mask as _goal_domain_mask
from .wrench_refactor_ik import initial_pose_quality


def hand_domain_mask(points, target, goal, margin=.02, *, outside=False, params=None):
    """Shelf-local EEF domain; +X is the robot/base/front direction.

    Points may have shape [B,2] or [B,K,2]. Pull (+X +/-15 degrees) keeps the
    full shelf inset; all other directions use the opposite half-plane at S.
    """
    original_target, original_goal = target, goal
    if points.ndim == 3:
        target, goal = target[:, None], goal[:, None]
    inset = points.new_tensor((.2 - margin, .5 - margin))
    inside = (points.abs() <= inset + 1e-7).all(-1)
    if params is not None:
        candidates = points if points.ndim == 3 else points[:, None]
        exterior_params = params
        if 'outside_x_bounds' in params:
            exterior_params = dict(params, front_clearance=tuple(v-.2 for v in params['outside_x_bounds']))
        exterior = reference_outside_valid(candidates, original_target, original_goal, exterior_params)
        if params.get('outside_either_lateral_side', False):
            offset = (candidates[..., 1]-original_target[:, None, 1]).abs()
            front, lateral = exterior_params['front_clearance'], params['lateral_offset']
            exterior = ((candidates[..., 0] >= .2+front[0])
                        & (candidates[..., 0] <= .2+front[1])
                        & (offset >= lateral[0]) & (offset <= lateral[1]))
        if points.ndim == 2:
            exterior = exterior[:, 0]
        selector = torch.as_tensor(outside, device=points.device)
        if selector.ndim and points.ndim == 3:
            selector = selector[:, None]
        inside = torch.where(selector, exterior, inside)
    return inside & _goal_domain_mask(points, target, goal)


def front_reference_quaternion(hand_in_eef, base_quat, shelf_quat):
    """Fingers into shelf (-X), palm to robot-view left (-Y), back +Y."""
    relative = quat_conjugate(hand_in_eef).expand(len(base_quat), -1)
    inward = base_quat.new_tensor([0., 0., -2**-.5, 2**-.5]).expand_as(base_quat)
    hand_world = quat_mul(shelf_quat, inward)
    return quat_mul(quat_mul(quat_conjugate(base_quat), hand_world), relative)


def _prepare(env):
    if not hasattr(env, '_initial_pose_collision'):
        env._initial_pose_collision = RobotCollisionModel(env)
    if not hasattr(env, '_initial_hand_randomizer'):
        env._initial_hand_randomizer = InitialHandRandomizer(env, env._initial_pose_collision)
    if not hasattr(env, '_initial_pose_rng'):
        env._initial_pose_rng = torch.Generator(device=env.device).manual_seed(int(env.cfg.seed or 0) + 4319)
    if not hasattr(env, '_goal_spawn_open_hand_corners_eef'):
        model, sampler = env._initial_pose_collision, env._initial_hand_randomizer
        joints = sampler.default_joints.clone()
        joints[:, sampler.hand_ids] = 0.
        origin = joints.new_zeros(1, 3)
        identity = joints.new_tensor([[1., 0., 0., 0.]])
        position, rotation = model.link_poses(joints, origin, identity)
        mask = model.hand_boxes
        signs = joints.new_tensor([(a, b, c) for a in (-1., 1.) for b in (-1., 1.) for c in (-1., 1.)])
        local = model.center[mask, None]+signs[None]*model.half[mask, None]
        links = model.links[mask]
        points = position[:, links, None]+quat_apply(
            rotation[:, links, None].expand(-1, -1, 8, -1), local[None])
        eef_pos, eef_quat = (v[:1] for v in env._fast_default_eef)
        env._goal_spawn_open_hand_corners_eef = quat_apply_inverse(
            eef_quat[:, None, None].expand(*points.shape[:-1], 4), points-eef_pos[:, None, None]).reshape(-1, 3)
        # Match the actual support slab to the existing object support plane.
        support = (env._refactor_spawn_z[0]+env._revision_bounds_t[0, :, 0, 2]).median()
        extent = model.shelf_high-model.shelf_low
        slab = (extent[:, 0] > .35) & (extent[:, 1] > .9) & (extent[:, 2] < .05)
        surfaces = model.shelf_high[slab, 2]
        floor = surfaces[(surfaces-support).abs().argmin()]
        if abs(float(floor-support)) > .002:
            raise RuntimeError('GoalSpawn support plane does not match the shelf floor')
        env._goal_spawn_floor_z = float(floor)


def floor_aligned_eef_height(corners_eef, quaternion_shelf, floor_z, bottom_clearance):
    """Place the lowest actual open-hand collision corner just above the floor."""
    points = quat_apply(quaternion_shelf[:, None].expand(-1, len(corners_eef), -1),
                        corners_eef[None].expand(len(quaternion_shelf), -1, -1))
    return floor_z+bottom_clearance-points[..., 2].amin(-1)


def exterior_eef_x(corners_eef, quaternion_shelf, front_clearance):
    """Keep the entire inward-facing hand beyond the shelf front X=.20."""
    points = quat_apply(quaternion_shelf[:, None].expand(-1, len(corners_eef), -1),
                        corners_eef[None].expand(len(quaternion_shelf), -1, -1))
    return .2+front_clearance-points[..., 0].amin(-1)


def sampled_hand_extents(env, hand, quaternion_shelf):
    """V3 actual flexed-hand extrema relative to EEF, in the shelf frame."""
    model, sampler = env._initial_pose_collision, env._initial_hand_randomizer
    joints = sampler.default_joints[:1].expand(len(hand), -1).clone()
    joints[:, sampler.hand_ids] = hand
    origin = joints.new_zeros(len(hand), 3)
    identity = joints.new_tensor([[1., 0., 0., 0.]]).expand(len(hand), -1)
    position, rotation = model.link_poses(joints, origin, identity)
    mask = model.hand_boxes
    signs = joints.new_tensor([(a, b, c) for a in (-1., 1.) for b in (-1., 1.) for c in (-1., 1.)])
    local = model.center[mask, None]+signs[None]*model.half[mask, None]
    links = model.links[mask]
    points = position[:, links, None]+quat_apply(
        rotation[:, links, None].expand(-1, -1, 8, -1), local[None].expand(len(hand), -1, -1, -1))
    eef_pos, eef_quat = (v[:1] for v in env._fast_default_eef)
    points = quat_apply_inverse(eef_quat[:, None, None].expand(*points.shape[:-1], 4),
                                points-eef_pos[:, None, None]).flatten(1, 2)
    points = quat_apply(quaternion_shelf[:, None].expand(-1, points.shape[1], -1), points)
    return points.amin(1), points.amax(1)


def _target_boxes(env, ids, target):
    """Actual target bounds at the inherited -pi/2 target yaw."""
    bounds = env._revision_bounds_t[ids, 0]
    offset = bounds.mean(-2)
    offset = torch.stack((offset[:, 1], -offset[:, 0], offset[:, 2]), -1)
    half = ((bounds[:, 1] - bounds[:, 0]) / 2)[:, (1, 0, 2)]
    return target + offset, half, offset[:, :2]


def _eligible(env, ids, pose, target, goal, margin):
    n, k = pose['pose'].shape[:2]
    center, half, offset = _target_boxes(env, ids, target)
    model = env._initial_pose_collision
    low, high = pose['collision_low'].flatten(0, 1), pose['collision_high'].flatten(0, 1)
    repeat = lambda v: v[:, None].expand(-1, k, *v.shape[1:]).flatten(0, 1)
    clear = model.clear_boxes(low, high, repeat(center-half)[:, None], repeat(center+half)[:, None],
                              torch.ones(n*k, 1, device=target.device, dtype=torch.bool))
    return (pose['complete'] & clear.view(n, k)
            & hand_domain_mask(pose['pose'][..., :2], center[:, :2], goal+offset, margin))


@torch.no_grad()
def _fresh_proposals(env, ids, target, goal, default_local, base_pos, base_quat,
                     shelf_pos, shelf_quat, params, margin, k=8, *, outside=False):
    """One coherent GPU batch of randomized open/front-facing hand proposals."""
    model, sampler, rng = env._initial_pose_collision, env._initial_hand_randomizer, env._initial_pose_rng
    n = len(ids)
    # Rejection here is cheap XY arithmetic, before IK/FK. Keep random ranking
    # inside the allowed half-plane rather than biasing towards its boundary.
    extent = target.new_tensor((.2-margin, .5-margin))
    draws = torch.rand((n, 4*k, 2), device=target.device, generator=rng)
    xy = (2*draws-1)*extent
    center, _, offset = _target_boxes(env, ids, target)
    domain = hand_domain_mask(xy, center[:, :2], goal+offset, margin)
    order = (~domain).long().argsort(dim=-1, stable=True)[:, :k]
    xy = xy.gather(1, order[..., None].expand(-1, -1, 2))
    sampled_domain = domain.gather(1, order)
    if outside:
        # Robot-only exterior reservoir: cover all target-relative bands first,
        # then recheck the exact current target/goal before choosing a pose.
        broad = dict(params, outside_reference=False, opposite_push_side=False,
                     front_y_bounds=(-.5-params['lateral_offset'][1], .5+params['lateral_offset'][1]),
                     outside_y_min_m=0.)
        base_local = quat_apply_inverse(shelf_quat, base_pos-shelf_pos)
        xy = hand_start_candidates(base_local[:, 0], torch.ones(n, device=ids.device, dtype=torch.bool),
                                   rng, broad, k)
        sampled_domain = torch.ones((n, k), device=ids.device, dtype=torch.bool)
    poses = default_local[:, None].expand(-1, k, -1).clone()
    poses[..., :2] = xy
    height_draw = torch.rand((n, k), device=target.device, generator=rng)
    repeat = lambda v: v[:, None].expand(-1, k, *v.shape[1:]).flatten(0, 1).contiguous()
    # The hand frame's longitudinal axis follows wrist -> middle fingertip.
    # Fingers stay inward; the palm faces robot-view left. Randomization
    # retains its existing angular ranges around this new reference.
    front_quat = front_reference_quaternion(sampler.hand_in_eef, base_quat, shelf_quat)
    quat, hand, drive, rpy, tilt, self_clear = sampler.sample(
        repeat(front_quat), repeat(base_quat), repeat(shelf_quat), rng, params)
    shelf_rotation = quat_mul(quat_conjugate(repeat(shelf_quat)), quat_mul(repeat(base_quat), quat))
    low_gap, high_gap = getattr(env.cfg, 'goal_spawn_hand_bottom_clearance_m', (.01, .02))
    clearance = low_gap+(high_gap-low_gap)*height_draw.flatten()
    poses[..., 2] = floor_aligned_eef_height(env._goal_spawn_open_hand_corners_eef,
        shelf_rotation, env._goal_spawn_floor_z, clearance).view(n, k)
    legacy_fraction = getattr(env.cfg, 'goal_spawn_legacy_height_fraction', None)
    if legacy_fraction is not None:
        # Preserve both original distributions, with actual flexed-hand
        # geometry for low placement and full-hand exterior clearance.
        hand_low, _ = sampled_hand_extents(env, hand, shelf_rotation)
        low_height = env._goal_spawn_floor_z+clearance-hand_low[:, 2]
        legacy_height = repeat(default_local)[:, 2]+(2*height_draw.flatten()-1)*params['height_jitter']
        legacy = torch.rand(n*k, device=ids.device, generator=rng) < legacy_fraction
        poses[..., 2] = torch.where(legacy, legacy_height, low_height).view(n, k)
    if outside:
        lo, hi = env.cfg.goal_spawn_exterior_hand_front_clearance_m
        front_gap = lo+(hi-lo)*torch.rand(n*k, device=ids.device, generator=rng)
        poses[..., 0] = exterior_eef_x(env._goal_spawn_open_hand_corners_eef,
                                     shelf_rotation, front_gap).view(n, k)
        if legacy_fraction is not None:
            poses[..., 0] = (.2+front_gap-hand_low[:, 0]).view(n, k)
    world = repeat(shelf_pos)+quat_apply(repeat(shelf_quat), poses.flatten(0, 1))
    desired = quat_apply_inverse(repeat(base_quat), world-repeat(base_pos))
    initial = env._fast_initial[ids, None].expand(-1, k, -1).flatten(0, 1).contiguous()
    limits = env._fast_limits[ids, None].expand(-1, k, -1, -1).flatten(0, 1).contiguous()
    angles, valid, pe, re = env._fast_ik.solve(desired, quat, initial, limits)
    quality, condition, _ = initial_pose_quality(env._fast_ik.chain, angles, limits,
        max_condition=params['max_initial_condition'], joint_margin=.05)
    joints = env.scene['robot'].data.default_joint_pos[ids, None].expand(-1, k, -1).flatten(0, 1).clone()
    joints[:, env._goal_reset_arm_ids], joints[:, sampler.hand_ids] = angles, hand
    base_local = quat_apply_inverse(shelf_quat, base_pos-shelf_pos)
    rotation = quat_mul(quat_conjugate(shelf_quat), base_quat)
    low, high = model.boxes(joints, repeat(base_local), repeat(rotation))
    valid &= quality & tilt & self_clear
    if outside:
        # Same full-hand exterior criterion as the reference environment.
        valid &= low[:, model.hand_boxes, 0].amin(-1) >= .205
    values = dict(pose=poses, angles=angles, pe=pe, re=re, condition=condition,
                  quat=quat, hand=hand, drive=drive, rpy=rpy, collision_low=low, collision_high=high,
                  complete=valid & sampled_domain.flatten())
    return {key: value.reshape(n, k, *value.shape[1:]) if key != 'pose' else value
            for key, value in values.items()}


def _shared_frame(env, ids, default_local, base_pos, base_quat, shelf_pos, shelf_quat, *, outside=False):
    """Check the clone-invariant robot frame before sharing robot-only poses."""
    frame = dict(base_pos=quat_apply_inverse(shelf_quat, base_pos-shelf_pos),
        base_quat=quat_mul(quat_conjugate(shelf_quat), base_quat),
        height=default_local[:, 2:], initial=env._fast_initial[ids], limits=env._fast_limits[ids],
        joints=env.scene['robot'].data.default_joint_pos[ids])
    bank = getattr(env, '_goal_spawn_outside_hand_bank' if outside else '_goal_spawn_hand_bank', None)
    for key, value in frame.items():
        expected = value[:1] if bank is None else bank['frame'][key]
        if not torch.allclose(value, expected.expand_as(value), atol=3e-5, rtol=0.):
            raise RuntimeError('Shared goal-spawn hand bank requires identical robot/shelf '+key)
    return {key: value[:1].clone() for key, value in frame.items()}


@torch.no_grad()
def _extend_shared_bank(env, ids, default_local, base_pos, base_quat, shelf_pos, shelf_quat,
                         params, margin, *, minimum=48, candidates=16384, outside=False):
    """Certify robot-only poses once, then share them across identical clones.

    This cache contains no target, goal, object population or obstacle layout.
    Broad XY proposals retain nonzero probability everywhere in the inset.
    """
    attribute = '_goal_spawn_outside_hand_bank' if outside else '_goal_spawn_hand_bank'
    bank = getattr(env, attribute, None)
    frame = _shared_frame(env, ids, default_local, base_pos, base_quat, shelf_pos, shelf_quat, outside=outside)
    if bank is None:
        bank = dict(values=None, frame=frame, calls=0, generated=0, retained=0, build_s=0.)
        setattr(env, attribute, bank)
    started = perf_counter()
    k, capacity = 8, 256
    rows = max(1, candidates//k)
    index = ids[:1].expand(rows)
    copy = lambda value: value[:1].expand(rows, *value.shape[1:]).contiguous()
    target = default_local.new_zeros(rows, 3)
    target[:, 2] = env._fast_layout.spawn_z[index, 0]
    goal = target[:, :2].clone()
    goal[:, 0] += .1  # Pull proposals use the complete shelf inset.
    persistent = getattr(getattr(env, 'cfg', None), 'goal_spawn_retry_until_found', False)
    for bank_round in count():
        if bank_round >= 8:
            if bank['retained'] or not persistent:
                break
            bank['empty_retries'] = bank.get('empty_retries', 0)+1
            retries = bank['empty_retries']
            if retries & (retries-1) == 0:
                print(f'[GoalSpawn-v4] No certified hand poses yet; '
                      f'outside={outside}, extra_bank_batches={retries}. Retrying.', flush=True)
        extra = {'outside': True} if outside else {}
        proposals = _fresh_proposals(env, index, target, goal, copy(default_local), copy(base_pos),
            copy(base_quat), copy(shelf_pos), copy(shelf_quat), params, margin, k, **extra)
        flat = {key: value.flatten(0, 1) for key, value in proposals.items()}
        low, high = flat['collision_low'], flat['collision_high']
        dummy = low.new_zeros(len(low), 1, 3)
        shelf_clear = env._initial_pose_collision.clear_boxes(low, high, dummy, dummy,
            torch.zeros(len(low), 1, device=low.device, dtype=torch.bool), margin=.00305)
        certified = flat['complete'] & shelf_clear
        if getattr(getattr(env, 'cfg', None), 'goal_spawn_hand_within_shelf_strip', False):
            certified &= hand_shelf_strip_mask(low, high, env._initial_pose_collision.hand_boxes,
                env.cfg.goal_spawn_shelf_half_extents_m[1]-env.cfg.goal_spawn_object_edge_clearance_m)
        good = certified.nonzero().flatten()
        bank['generated'] += len(low)
        if len(good):
            accepted = {key: value[good] for key, value in flat.items()}
            # Store actual FK EEF positions, so the current half-plane test is
            # on the physical hand rather than on the IK tolerance envelope.
            actual, _ = env._fast_ik.chain.forward(accepted['angles'])
            actual_world = base_pos[:1]+quat_apply(base_quat[:1].expand(len(good), -1), actual)
            accepted['pose'] = quat_apply_inverse(shelf_quat[:1].expand(len(good), -1), actual_world-shelf_pos[:1])
            if bank['values'] is None:
                bank['values'] = accepted
            else:
                bank['values'] = {key: torch.cat((value, accepted[key])) for key, value in bank['values'].items()}
            size = len(bank['values']['pose'])
            if size > capacity:
                keep = torch.randperm(size, device=ids.device, generator=env._initial_pose_rng)[:capacity]
                bank['values'] = {key: value[keep] for key, value in bank['values'].items()}
            bank['retained'] = len(bank['values']['pose'])
        if bank['retained'] >= minimum:
            break
    bank['build_s'] += perf_counter()-started
    if not bank['retained']:
        raise RuntimeError(f'Goal-conditioned hand reservoir found no collision-free IK poses; outside={outside}')
    return bank


def _shared_eligible(env, values, target, goal, ids, margin, *, outside=False, params=None):
    """Current target/goal checks on poses already certified against the shelf."""
    center, half, offset = _target_boxes(env, ids, target)
    low, high = values['collision_low'], values['collision_high']
    overlap = ((high[None]+.00305 > (center-half)[:, None, None])
               & (low[None]-.00305 < (center+half)[:, None, None])).all(-1).any(-1)
    points = values['pose'][None, :, :2].expand(len(ids), -1, -1)
    cfg = getattr(env, 'cfg', None)
    if getattr(cfg, 'goal_spawn_exterior_either_side', False) and params is not None:
        params = dict(params, outside_either_lateral_side=True)
    legal = ~overlap & hand_domain_mask(points, center[:, :2], goal+offset, margin,
                                       outside=outside, params=params)
    distance_bounds = getattr(cfg, 'goal_spawn_hand_target_distance_m', None)
    if distance_bounds is not None:
        distance = (points-center[:, None, :2]).norm(dim=-1)
        legal &= (distance >= distance_bounds[0]+1e-4) & (distance <= distance_bounds[1]-1e-4)
    approach_angle = getattr(cfg, 'goal_spawn_hand_approach_max_angle_deg', None)
    if approach_angle is not None:
        from .prof_final_spawn_layout import aligned_hand_domain_mask
        legal &= aligned_hand_domain_mask(points, center[:, None, :2], (goal+offset)[:, None],
            approach_angle, cfg.goal_spawn_hand_approach_max_lateral_m)
    if getattr(cfg, 'goal_spawn_hand_within_shelf_strip', False):
        legal &= hand_shelf_strip_mask(low, high, env._initial_pose_collision.hand_boxes,
            cfg.goal_spawn_shelf_half_extents_m[1]-cfg.goal_spawn_object_edge_clearance_m)[None]
    return legal


def hand_shelf_strip_mask(low, high, hand_boxes, half_width):
    """Whole FK hand within the safe shelf Y strip; X is unrestricted here."""
    return ((low[:, hand_boxes, 1].amin(-1) >= -half_width+1e-4)
            & (high[:, hand_boxes, 1].amax(-1) <= half_width-1e-4))


@torch.no_grad()
def select_goal_hand_start(env, ids, target, goal, default_local, base_pos, base_quat,
                           shelf_pos, shelf_quat, params, outside=None):
    """Choose randomly from shared robot-only poses after current-scene checks."""
    _prepare(env)
    margin = getattr(env.cfg, 'goal_spawn_hand_margin_m', .02)
    rng = env._initial_pose_rng
    n = len(ids)
    if outside is None:
        outside = torch.zeros(n, device=ids.device, dtype=torch.bool)
    selected = None
    tested = 0
    for exterior, attribute in ((False, '_goal_spawn_hand_bank'), (True, '_goal_spawn_outside_hand_bank')):
        rows = (outside == exterior).nonzero().flatten()
        if not len(rows):
            continue
        inputs = [v[rows] for v in (ids, default_local, base_pos, base_quat, shelf_pos, shelf_quat)]
        bank = getattr(env, attribute, None)
        before = 0 if bank is None else bank['generated']
        if bank is None or bank['calls'] % 16 == 15:
            bank = _extend_shared_bank(env, *inputs, params, margin,
                minimum=48 if bank is None else 1, candidates=16384 if bank is None else 4096, outside=exterior)
        else:
            _shared_frame(env, *inputs, outside=exterior)
        bank['calls'] += 1
        tested += bank['generated']-before
        values = bank['values']
        score = target.new_full((len(rows),), -1.)
        choice = torch.zeros(len(rows), device=ids.device, dtype=torch.long)
        chunk_size = 256 if len(rows) <= 256 else 32
        for begin in range(0, len(values['pose']), chunk_size):
            chunk = {key: value[begin:begin+chunk_size] for key, value in values.items()}
            eligible = _shared_eligible(env, chunk, target[rows], goal[rows], ids[rows], margin,
                                        outside=exterior, params=params)
            ranks = torch.rand(eligible.shape, device=ids.device, generator=rng)
            best, index = torch.where(eligible, ranks, -1.).max(-1)
            replace = best > score
            score = torch.where(replace, best, score)
            choice = torch.where(replace, index+begin, choice)
        chosen = {key: value[choice] for key, value in values.items()}
        chosen['complete'] = score >= 0
        if selected is None:
            selected = {key: value.new_zeros(n, *value.shape[1:]) for key, value in chosen.items()}
        for key, value in chosen.items():
            selected[key][rows] = value
    selected['tested'] = tested
    selected['reused'] = int(selected['complete'].sum())
    low, high = selected['collision_low'], selected['collision_high']
    model = env._initial_pose_collision
    hand_low, hand_high = low[:, model.hand_boxes].amin(1), high[:, model.hand_boxes].amax(1)
    arm_low, arm_high = low[:, ~model.hand_boxes], high[:, ~model.hand_boxes]
    bounds = env._revision_bounds_t[ids]
    bottom = (env._refactor_spawn_z[ids]+bounds[..., 0, 2]).amin(-1)
    top = (env._refactor_spawn_z[ids]+bounds[..., 1, 2]).amax(-1)
    reservation = dict(eef=selected['pose'][:, :2], hand_center=(hand_low[:, :2]+hand_high[:, :2])/2,
        hand_half=(hand_high[:, :2]-hand_low[:, :2])/2,
        robot_low=arm_low[..., :2], robot_high=arm_high[..., :2],
        robot_enabled=(arm_high[..., 2]+.003 >= bottom[:, None]) & (arm_low[..., 2]-.003 <= top[:, None]))
    return selected, reservation


@torch.no_grad()
def _recover_goal_hand_start(env, ids, default_local, base_pos, base_quat,
                             shelf_pos, shelf_quat, params, command_params,
                             outside, candidates, *, refresh=False):
    """Batch fresh commands, retaining the first fully certified pair per row.

    This is rejection sampling in draw order, with unchanged domains and no
    scene replay. Chunk original rows to bound the eligibility tensor even if
    an unusually large reset batch reaches recovery at once.
    """
    margin = getattr(env.cfg, 'goal_spawn_hand_margin_m', .02)
    extra_tested = 0
    if refresh:
        for exterior, attribute in ((False, '_goal_spawn_hand_bank'), (True, '_goal_spawn_outside_hand_bank')):
            rows = (outside == exterior).nonzero().flatten()
            if len(rows):
                before = getattr(env, attribute)['generated']
                inputs = [v[rows] for v in (ids, default_local, base_pos, base_quat, shelf_pos, shelf_quat)]
                bank = _extend_shared_bank(env, *inputs, params, margin,
                    minimum=1, candidates=4096, outside=exterior)
                extra_tested += bank['generated']-before
    poses, reservations, targets, goals = [], [], [], []
    tested = extra_tested
    for begin in range(0, len(ids), 16):
        end = min(begin+16, len(ids))
        repeat = lambda v: v[begin:end].repeat_interleave(candidates, dim=0)
        expanded_ids = repeat(ids)
        target, goal = env._fast_layout.sample_commands(expanded_ids, env._revision_layout_rng, **command_params)
        target3 = torch.cat((target, env._fast_layout.spawn_z[expanded_ids, 0, None]), -1)
        pose, reservation = select_goal_hand_start(env, expanded_ids, target3, goal,
            *[repeat(v) for v in (default_local, base_pos, base_quat, shelf_pos, shelf_quat)],
            params, repeat(outside))
        tested += pose['tested']
        # argmax selects the first accepted independent draw, not the closest
        # target/hand. Failed groups remain incomplete and are retried normally.
        first = pose['complete'].view(end-begin, candidates).long().argmax(-1)
        index = torch.arange(end-begin, device=ids.device)*candidates+first
        poses.append({k: v[index] for k, v in pose.items() if torch.is_tensor(v)})
        reservations.append({k: v[index] for k, v in reservation.items()})
        targets.append(target[index])
        goals.append(goal[index])
    selected = {k: torch.cat([p[k] for p in poses]) for k in poses[0]}
    reservation = {k: torch.cat([r[k] for r in reservations]) for k in reservations[0]}
    selected.update(tested=tested, reused=int(selected['complete'].sum()))
    return selected, reservation, torch.cat(targets), torch.cat(goals)


@torch.no_grad()
def sample_goal_spawn_scene(env, ids, default_local, base_pos, base_quat, shelf_pos,
                            shelf_quat, default_quat, params, command_params):
    """Fresh target/goal and at most sixteen best-effort obstacles per reset."""
    layout, rng = env._fast_layout, env._revision_layout_rng
    n = len(ids)
    # Draw once and preserve the requested mixture through all scene retries.
    outside = torch.rand(n, device=ids.device, generator=env._goal_reset_rng) < params['outside_fraction']
    target, goal = layout.sample_commands(ids, rng, **command_params)
    requested = torch.randint(0, env.cfg.max_obstacles+1, (n,), device=ids.device, generator=rng)
    selected = torch.rand((n, 16), device=ids.device, generator=rng).argsort(-1)+1
    draws = torch.rand((n, 16, 4), device=ids.device, generator=rng)
    local = default_local.new_zeros(n, 17, 3)
    yaw = default_local.new_zeros(n, 17)
    active = torch.zeros((n, 17), device=ids.device, dtype=torch.bool)
    desired, angles = torch.zeros_like(default_local), default_local.new_zeros(n, 6)
    pe, re, condition = (default_local.new_zeros(n) for _ in range(3))
    posture = {'_initial_pose_selected_quat_base': 'quat', '_initial_pose_hand_targets': 'hand',
               '_initial_pose_hand_drive': 'drive', '_initial_pose_rpy': 'rpy'}
    reservation_all = None
    pending = torch.arange(n, device=ids.device)
    tested = reused = command_resamples = 0
    max_rounds = getattr(env.cfg, 'goal_spawn_scene_rounds', 32)
    recovery_batches = getattr(env.cfg, 'goal_spawn_recovery_batches', 0)
    recovery_candidates = getattr(env.cfg, 'goal_spawn_recovery_candidates', 64)
    recovery_rows = torch.zeros(n, device=ids.device, dtype=torch.bool)
    recovery_commands = 0
    persistent = getattr(env.cfg, 'goal_spawn_retry_until_found', False)
    try:
        for attempt in count():
            extra_round = attempt-(max_rounds+recovery_batches)
            if extra_round >= 0:
                if not persistent:
                    break
                if extra_round == 0 or (extra_round & (extra_round-1)) == 0:
                    print(f'[GoalSpawn-v4] Continuing spawn search for {len(pending)} rows; '
                          f'round={attempt+1}, outside_rows={int(outside[pending].sum())}. '
                          'Spawn constraints unchanged.', flush=True)
            if attempt < max_rounds:
                target3 = torch.cat((target[pending], layout.spawn_z[ids[pending], 0, None]), -1)
                pose, reservation = select_goal_hand_start(env, ids[pending], target3, goal[pending],
                    default_local[pending], base_pos[pending], base_quat[pending], shelf_pos[pending],
                    shelf_quat[pending], params, outside[pending])
            else:
                pose, reservation, target[pending], goal[pending] = _recover_goal_hand_start(
                    env, ids[pending], default_local[pending], base_pos[pending], base_quat[pending],
                    shelf_pos[pending], shelf_quat[pending], params, command_params, outside[pending],
                    recovery_candidates, refresh=attempt > max_rounds)
                recovery_commands += len(pending)*recovery_candidates
            tested += pose['tested']
            reused += pose['reused']
            ready = pose['complete'].nonzero().flatten()
            if reservation_all is None:
                reservation_all = {key: value.new_zeros(n, *value.shape[1:]) for key, value in reservation.items()}
            complete = torch.zeros(len(pending), device=ids.device, dtype=torch.bool)
            if len(ready):
                found = pending[ready]
                layout.hand_reservation = {key: value[ready] for key, value in reservation.items()}
                placed = layout.sample(ids[found], rng,
                    plan=(target[found], goal[found], requested[found], selected[found], draws[found]),
                    return_complete=True)
                roots, rotations, mask, _, _, packed = placed
                accepted = ready[packed]
                found = pending[accepted]
                complete[accepted] = True
                if attempt >= max_rounds:
                    recovery_rows[found] = True
                local[found], yaw[found], active[found] = roots[packed], rotations[packed], mask[packed]
                for output, key in ((desired, 'pose'), (angles, 'angles'), (pe, 'pe'), (re, 're'), (condition, 'condition')):
                    output[found] = pose[key][accepted]
                for attr, key in posture.items():
                    if not hasattr(env, attr):
                        with torch.inference_mode(False):
                            setattr(env, attr, pose[key].new_zeros(env.num_envs, pose[key].shape[-1]))
                    getattr(env, attr)[ids[found]] = pose[key][accepted]
                for key, value in reservation.items():
                    reservation_all[key][found] = value[accepted]
            pending = pending[~complete]
            if not len(pending):
                break
            # IK infeasibility redraws fresh commands, never old scenes or
            # obstacle counts. Each batch stays bounded; V4 keeps searching
            # only pending rows instead of aborting on unlucky finite budgets.
            target[pending], goal[pending] = layout.sample_commands(ids[pending], rng, **command_params)
            command_resamples += len(pending)
        if len(pending):
            detail = (f', outside_env_ids={ids[pending[outside[pending]]][:20].tolist()}, '
                      f'rounds={max_rounds+recovery_batches}, recovery_commands={recovery_commands}'
                      if recovery_batches else '')
            raise RuntimeError('Goal-conditioned hand IK budget exhausted: '
                f'count={len(pending)}, first_env_ids={ids[pending[:20]].tolist()}'+detail)
    finally:
        layout.hand_reservation = None
    center, _, offset = _target_boxes(env, ids, torch.cat((target, layout.spawn_z[ids, 0, None]), -1))
    for attr, value in (('_goal_spawn_requested', requested), ('_goal_spawn_start', center[:, :2]),
                        ('_goal_spawn_goal', goal+offset), ('_goal_spawn_hand', desired[:, :2])):
        if not hasattr(env, attr):
            with torch.inference_mode(False):
                setattr(env, attr, value.new_zeros(env.num_envs, *value.shape[1:]))
        getattr(env, attr)[ids] = value
    if not hasattr(env, '_hand_spawn_reservation'):
        with torch.inference_mode(False):
            env._hand_spawn_reservation = {key: value.new_zeros(env.num_envs, *value.shape[1:])
                                           for key, value in reservation_all.items()}
            env._hand_spawn_outside = torch.zeros(env.num_envs, device=ids.device, dtype=torch.bool)
    for key, value in reservation_all.items():
        env._hand_spawn_reservation[key][ids] = value
    env._hand_spawn_outside[ids] = outside
    env._initial_pose_metrics = {'Reset/pose_candidates': tested/n,
        'Reset/hand_scene_rounds': attempt+1., 'Reset/hand_outside_fraction': outside.float().mean(),
        'Reset/initial_condition_max': condition.max(), 'Reset/ik_attempts': tested/n,
        'Reset/hand_command_resamples': command_resamples/n,
        'Reset/hand_pose_reuse_fraction': reused/n, 'Reset/certified_scene_reuse_fraction': 0.,
        'Reset/hand_reservoir_size': sum(getattr(env, key)['retained'] for key in
            ('_goal_spawn_hand_bank', '_goal_spawn_outside_hand_bank') if hasattr(env, key)),
        'Reset/hand_reservoir_generated': sum(getattr(env, key)['generated'] for key in
            ('_goal_spawn_hand_bank', '_goal_spawn_outside_hand_bank') if hasattr(env, key)),
        'Reset/hand_reservoir_build_s': sum(getattr(env, key)['build_s'] for key in
            ('_goal_spawn_hand_bank', '_goal_spawn_outside_hand_bank') if hasattr(env, key))}
    if recovery_batches:
        env._initial_pose_metrics.update({'Reset/hand_recovery_rows': int(recovery_rows.sum()),
            'Reset/hand_recovery_commands': recovery_commands})
    if persistent:
        env._initial_pose_metrics.update({
            'Reset/hand_extended_recovery_rounds': max(0, attempt+1-max_rounds-recovery_batches),
            'Reset/hand_reservoir_empty_retries': sum(getattr(env, key).get('empty_retries', 0)
                for key in ('_goal_spawn_hand_bank', '_goal_spawn_outside_hand_bank') if hasattr(env, key))})
    return local, yaw, active, goal-target, requested, desired, angles, pe, re


_sample_goal_spawn_scene = sample_goal_spawn_scene
