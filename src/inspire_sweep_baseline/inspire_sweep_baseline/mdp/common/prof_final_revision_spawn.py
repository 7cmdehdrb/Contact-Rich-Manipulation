"""GoalSpawn-v5: Revision hand placement and randomized target yaw.

The interior swept region rejects a half-radius obstacle disk. Shelf edges
reject its full disk, and object-object separation retains the full clearance.
No fixed maximum-object inset and no previous-scene replay are used.
"""
import math
import torch
from .prof_revision_layout import ProfRevisionShortLayout, sample_wide_goals
from .prof_revision_initial_pose import (
    opposite_push_side_clearance, reference_outside_valid, select_hand_start,
    swept_hand_shelf_clear,
)


class RevisionRandomYawSpawnLayout(ProfRevisionShortLayout):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.target_yaw = self.bounds.new_full((len(self.bounds),), -math.pi/2)

    def target_geometry(self, ids):
        bounds = self.bounds[ids, 0]
        offset, half = bounds.mean(-2), (bounds[:, 1]-bounds[:, 0])/2
        c, s = self.target_yaw[ids].cos(), self.target_yaw[ids].sin()
        shift = torch.stack((c*offset[:, 0]-s*offset[:, 1],
                             s*offset[:, 0]+c*offset[:, 1]), -1)
        extent = torch.stack((c.abs()*half[:, 0]+s.abs()*half[:, 1],
                              s.abs()*half[:, 0]+c.abs()*half[:, 1]), -1)
        return shift, extent

    def workspace_bounds(self, ids, edge_clearance=.02):
        offset, half = self.target_geometry(ids)
        shelf = half.new_tensor([.2, .5])
        margin = edge_clearance+self.workspace_inset
        return -shelf+half+margin-offset, shelf-half-margin-offset

    def spawn_bounds(self, ids, edge_clearance=.02):
        return self.workspace_bounds(ids, edge_clearance)

    def sample_commands(self, ids, generator, spawn_radius=None, edge_clearance=.02,
                        excluded_x_half_angle=0., min_goal_distance=.05, max_goal_distance=.15):
        if (spawn_radius is not None or excluded_x_half_angle != 0
                or not all(math.isfinite(v) for v in (min_goal_distance, max_goal_distance, edge_clearance))
                or edge_clearance < 0 or not 0 < min_goal_distance <= max_goal_distance):
            raise ValueError('V5 requires full-angle rectangular commands with positive distances')
        target = self.bounds.new_empty(len(ids), 2)
        goal = torch.empty_like(target)
        pending = torch.arange(len(ids), device=ids.device)
        rounds = 0
        while len(pending):
            selected = ids[pending]
            self.target_yaw[selected] = 2*math.pi*torch.rand(len(selected), device=ids.device, generator=generator)-math.pi
            lower, upper = self.workspace_bounds(selected, edge_clearance)
            draws = torch.rand((len(selected), 4), device=ids.device, generator=generator)
            start = lower+draws[:, :2]*(upper-lower)
            end, valid = sample_wide_goals(start, lower, upper, min_goal_distance,
                draws[:, 2], draws[:, 3], max_goal_distance, return_valid=True)
            target[pending[valid]], goal[pending[valid]] = start[valid], end[valid]
            pending = pending[~valid]
            rounds += 1
            if len(pending) and rounds % 32 == 0:
                print(f'[GoalSpawn-v5] Resampling {len(pending)} goal boundary cases '
                      f'(round {rounds})', flush=True)
        return target, goal

    def pack(self, ids, generator, target, goal, requested, selected, obstacle_yaw,
             minimum_width=.02, minimum_ratio=.20):
        """Bounded random packing; unsuccessful rows retry a fresh hand/command."""
        n = len(ids)
        offset, _ = self.target_geometry(ids)
        start, end = target+offset, goal+offset
        points = self.bounds.new_tensor([-.2, -.5])+torch.rand(
            (4096, 2), device=ids.device, generator=generator)*self.bounds.new_tensor([.4, 1.])
        boundary = torch.minimum(.2-points[:, 0].abs(), .5-points[:, 1].abs())
        tr = self.expanded[ids, 0]
        rows = torch.arange(n, device=ids.device)
        # Parent convention adds target radius to all non-target distances.
        red = self.obstacle_distance(points, start, end, tr, rows)-tr[:, None]
        centers = self.bounds.new_zeros(n, 17, 2)
        centers[:, 0] = start
        active = torch.zeros((n, 17), device=ids.device, dtype=torch.bool)
        active[:, 0] = True
        complete = torch.ones(n, device=ids.device, dtype=torch.bool)
        for k in range(selected.shape[1]):
            slot = selected[:, k]
            radius, expanded = self.radius[ids, slot], self.expanded[ids, slot]
            valid = (boundary[None] >= radius[:, None]) & (red >= .5*radius[:, None])
            for j in range(k+1):
                previous = torch.zeros_like(slot) if j == 0 else selected[:, j-1]
                distance = (points[None]-centers[rows, previous, None]).norm(dim=-1)
                required = expanded+self.expanded[ids, previous]+self.cell_margin
                valid &= ~active[rows, previous, None] | (distance >= required[:, None])
            needed = k < requested
            found = valid.any(-1) & needed & complete
            # The candidate cloud itself is random; first valid is unbiased
            # within the accepted cloud and avoids another N x 4096 allocation.
            choice = valid.long().argmax(-1)
            centers[rows, slot] = points[choice]
            active[rows, slot] = found
            complete &= found | ~needed
        yaw = self.bounds.new_zeros(n, 17)
        yaw[:, 0] = self.target_yaw[ids]
        yaw.scatter_(1, selected, obstacle_yaw)
        bounds = self.bounds[ids]
        mean = bounds.mean(-2)
        c, s = yaw.cos(), yaw.sin()
        shift = torch.stack((c*mean[..., 0]-s*mean[..., 1], s*mean[..., 0]+c*mean[..., 1]), -1)
        local = self.bounds.new_zeros(n, 17, 3)
        local[..., :2] = centers-shift
        local[..., 2] = self.spawn_z[ids]
        # Clearance from the swept region does not imply frontal visibility.
        # Use the same rotated boxes and observer as the final reset snapshot.
        from isaaclab.utils.math import quat_apply
        from .prof_final_spawn_observer import observe_goal_spawn_batch
        rotation = local.new_zeros(n, 17, 4)
        rotation[..., 0], rotation[..., 3] = (yaw/2).cos(), (yaw/2).sin()
        boxes = torch.cat((local+quat_apply(rotation, mean),
                           bounds[..., 1, :]-bounds[..., 0, :], yaw[..., None]), -1)
        status = observe_goal_spawn_batch(boxes, active, minimum_width, minimum_ratio)[-1]
        if getattr(self, 'allow_partial_packing', False):
            complete.fill_(True)
        self.last_visibility_rejections = ((status == 1) & complete).sum()
        complete &= (status == 0) | (status == 2)
        return local, yaw, active, complete


class GoalSpawnV6Layout(RevisionRandomYawSpawnLayout):
    """Circumcircle-safe X, fixed start Y and independently bounded goals."""

    def __init__(self, *args, start_y_limit=.35, **kwargs):
        super().__init__(*args, **kwargs)
        if not math.isfinite(start_y_limit) or not 0 < start_y_limit < .5:
            raise ValueError('V6 start Y limit must be finite and inside the shelf')
        self.start_y_limit = start_y_limit
        half = (self.bounds[:, 0, 1, :2]-self.bounds[:, 0, 0, :2])/2
        self.target_circumradius = half.norm(dim=-1)
        if (not bool(torch.isfinite(half).all()) or bool((half <= 0).any())
                or bool((self.target_circumradius >= .2).any())
                or bool((self.target_circumradius+start_y_limit > .5).any())):
            raise ValueError('V6 target circumcircle does not fit the fixed start domain')

    def workspace_bounds(self, ids, edge_clearance=.02):
        """Goal roots: the whole circumcircle stays on the shelf, no inset."""
        offset, _ = self.target_geometry(ids)
        radius = self.target_circumradius[ids]
        extent = torch.stack((.2-radius, .5-radius), -1)
        return -extent-offset, extent-offset

    def spawn_bounds(self, ids, edge_clearance=.02):
        offset, _ = self.target_geometry(ids)
        extent = torch.stack((.2-self.target_circumradius[ids],
                              offset.new_full((len(ids),), self.start_y_limit)), -1)
        return -extent-offset, extent-offset

    def sample_commands(self, ids, generator, spawn_radius=None, edge_clearance=.02,
                        excluded_x_half_angle=0., min_goal_distance=.05, max_goal_distance=.15,
                        pull_half_angle_deg=None):
        if (spawn_radius is not None or excluded_x_half_angle != 0
                or not all(math.isfinite(v) for v in (min_goal_distance, max_goal_distance, edge_clearance))
                or edge_clearance < 0 or not 0 < min_goal_distance <= max_goal_distance):
            raise ValueError('V6 requires full-angle commands with positive distances')
        # Ensure every start lies in the goal rectangle for every sampled yaw;
        # a half-diagonal-sized lower bound also rules out impossible commands.
        radius = self.target_circumradius[ids]
        goal_y_min = .5-radius
        if (bool((goal_y_min < self.start_y_limit).any())
                or bool((torch.hypot(.2-radius, goal_y_min) <= min_goal_distance).any())):
            raise ValueError('V6 start/goal domains cannot support the requested commands')
        target = self.bounds.new_empty(len(ids), 2)
        goal = torch.empty_like(target)
        pending = torch.arange(len(ids), device=ids.device)
        rounds = 0
        while len(pending):
            selected = ids[pending]
            self.target_yaw[selected] = 2*math.pi*torch.rand(len(selected), device=ids.device, generator=generator)-math.pi
            lower, upper = self.spawn_bounds(selected, edge_clearance)
            goal_lower, goal_upper = self.workspace_bounds(selected, edge_clearance)
            draws = torch.rand((len(selected), 4), device=ids.device, generator=generator)
            start = lower+draws[:, :2]*(upper-lower)
            end, valid = sample_wide_goals(start, goal_lower, goal_upper, min_goal_distance,
                draws[:, 2], draws[:, 3], max_goal_distance, return_valid=True,
                pull_half_angle_deg=pull_half_angle_deg)
            target[pending[valid]], goal[pending[valid]] = start[valid], end[valid]
            pending = pending[~valid]
            rounds += 1
            if len(pending) and rounds % 32 == 0:
                print(f'[GoalSpawn-v6] Resampling {len(pending)} goal boundary cases '
                      f'(round {rounds})', flush=True)
        return target, goal


def _shared_hand_frame(env, ids, default_local, base_pos, base_quat, shelf_pos, shelf_quat):
    """Return a shareable frame, or None when robot/shelf clones differ."""
    from isaaclab.utils.math import quat_apply_inverse, quat_conjugate, quat_mul

    frame = dict(base_pos=quat_apply_inverse(shelf_quat, base_pos-shelf_pos),
        base_quat=quat_mul(quat_conjugate(shelf_quat), base_quat),
        height=default_local[:, 2:], initial=env._fast_initial[ids],
        limits=env._fast_limits[ids], joints=env.scene['robot'].data.default_joint_pos[ids])
    bank = getattr(env, '_v5_shared_hand_bank', None)
    for key, value in frame.items():
        expected = value[:1] if bank is None else bank['frame'][key]
        if not torch.allclose(value, expected.expand_as(value), atol=3e-5, rtol=0.):
            return None
    return {key: value[:1].clone() for key, value in frame.items()}


def _retain_shared_hand_poses(env, ids, pose, reservation, outside,
                              base_pos, base_quat, shelf_pos, shelf_quat, frame):
    """Keep certified robot-only poses; target/goal eligibility is never cached."""
    from isaaclab.utils.math import quat_apply_inverse, quat_conjugate, quat_mul

    bank = getattr(env, '_v5_shared_hand_bank', None)
    if bank is None:
        bank = {'frame': frame, 'inside': None, 'outside': None}
        env._v5_shared_hand_bank = bank
    model, hand_ids = env._initial_pose_collision, env._initial_hand_randomizer.hand_ids
    for exterior, name in ((False, 'inside'), (True, 'outside')):
        current = bank[name]
        free = 512-(0 if current is None else len(current['low']))
        if free <= 0:
            continue
        rows = (pose['complete'] & (outside == exterior)).nonzero().flatten()
        if not len(rows):
            continue
        if len(rows) > free:
            order = torch.randperm(len(rows), device=ids.device, generator=env._initial_pose_rng)
            rows = rows[order[:free]]
        joints = env.scene['robot'].data.default_joint_pos[ids[rows]].clone()
        joints[:, env._goal_reset_arm_ids] = pose['angles'][rows]
        joints[:, hand_ids] = pose['hand'][rows]
        local_base = quat_apply_inverse(shelf_quat[rows], base_pos[rows]-shelf_pos[rows])
        local_quat = quat_mul(quat_conjugate(shelf_quat[rows]), base_quat[rows])
        low, high = model.boxes(joints, local_base, local_quat)
        addition = dict(low=low, high=high,
            pose={k: v[rows].clone() for k, v in pose.items()
                  if torch.is_tensor(v) and k != 'complete'},
            reservation={k: v[rows].clone() for k, v in reservation.items()})
        if current is None:
            bank[name] = addition
        else:
            current['low'] = torch.cat((current['low'], low))
            current['high'] = torch.cat((current['high'], high))
            for field in ('pose', 'reservation'):
                for key, value in addition[field].items():
                    current[field][key] = torch.cat((current[field][key], value))


def _shared_hand_eligible(env, ids, bank, target, goal, yaw, params, exterior, same_limit=None):
    """Apply the same current-scene safety tests as fresh hand selection."""
    model = env._initial_pose_collision
    n, k = len(target), len(bank['low'])
    choices = torch.arange(k, device=target.device)[None].expand(n, -1)
    low, high = bank['low'][choices].flatten(0, 1), bank['high'][choices].flatten(0, 1)
    bounds = env._revision_bounds_t[ids, 0]
    offset, half = bounds.mean(-2), (bounds[:, 1]-bounds[:, 0])/2
    c, s = yaw.cos(), yaw.sin()
    offset = torch.stack((c*offset[:, 0]-s*offset[:, 1],
                          s*offset[:, 0]+c*offset[:, 1], offset[:, 2]), -1)
    half = torch.stack((c.abs()*half[:, 0]+s.abs()*half[:, 1],
                        s.abs()*half[:, 0]+c.abs()*half[:, 1], half[:, 2]), -1)
    center, end = target+offset, goal+offset[:, :2]
    center = center[:, None].expand(-1, k, -1).flatten(0, 1)
    end = end[:, None].expand(-1, k, -1).flatten(0, 1)
    radius = half[:, :2].norm(dim=-1)[:, None].expand(-1, k).flatten()
    half = half[:, None].expand(-1, k, -1).flatten(0, 1)
    valid = model.clear_boxes(low, high, (center-half)[:, None], (center+half)[:, None],
        torch.ones(n*k, 1, device=target.device, dtype=torch.bool))
    valid &= model.lane_clear(low, high, center[:, :2], end, radius)
    hand_low, hand_high = low[:, model.hand_boxes].amin(1), high[:, model.hand_boxes].amax(1)
    eef = bank['pose']['pose'][choices].flatten(0, 1)
    valid &= swept_hand_shelf_clear(hand_low, hand_high, eef,
        center[:, :2], end, model.shelf_low, model.shelf_high)
    limits = None if same_limit is None else same_limit[:, None].expand(n, k).flatten()
    if params.get('four_direction_hand_start', False):
        from .prof_final_spawn_directions import direction_start_valid
        valid &= direction_start_valid(eef, hand_low, hand_high, center, half, end, limits)
    elif params.get('opposite_push_side', False):
        valid &= opposite_push_side_clearance(hand_low, hand_high, center, half, end) >= .003
    if exterior and params.get('outside_reference', False):
        window = reference_outside_valid(bank['pose']['pose'][choices], target, goal, params).flatten()
        if limits is not None:
            # Fresh goal-side proposals use the rotated target center, not its link origin.
            front, lateral = params['front_clearance'], params['lateral_offset']
            distance = (eef[:, 1]-center[:, 1]).abs()
            same_window = ((eef[:, 0] >= .2+front[0]) & (eef[:, 0] <= .2+front[1])
                           & (distance >= lateral[0]) & (distance <= lateral[1]))
            window = torch.where(limits > 0, same_window, window)
        valid &= window
    return choices, valid.view(n, k)


def _shared_hand_reservation(env, ids, cached_pose, low, high):
    """Recompute asset-dependent arm overlap for the destination environment."""
    hand_boxes = env._initial_pose_collision.hand_boxes
    hand_low, hand_high = low[:, hand_boxes].amin(1), high[:, hand_boxes].amax(1)
    arm_low, arm_high = low[:, ~hand_boxes], high[:, ~hand_boxes]
    bounds = env._revision_bounds_t[ids]
    bottom = (env._refactor_spawn_z[ids]+bounds[..., 0, 2]).amin(-1)
    top = (env._refactor_spawn_z[ids]+bounds[..., 1, 2]).amax(-1)
    return dict(eef=cached_pose[:, :2],
        hand_center=(hand_low[:, :2]+hand_high[:, :2])/2,
        hand_half=(hand_high[:, :2]-hand_low[:, :2])/2,
        robot_low=arm_low[..., :2], robot_high=arm_high[..., :2],
        robot_enabled=(arm_high[..., 2]+.003 >= bottom[:, None])
                      & (arm_low[..., 2]-.003 <= top[:, None]))


def _select_shared_hand_start(env, ids, target, goal, default_local, base_pos,
                              base_quat, shelf_pos, shelf_quat, default_quat,
                              params, outside, target_yaw, *, allow_fresh=True, same_limit=None):
    """Reuse robot-certified poses globally, then solve only unmatched scenes."""
    frame = _shared_hand_frame(env, ids, default_local, base_pos, base_quat, shelf_pos, shelf_quat)
    if frame is None:
        pose, reservation = select_hand_start(env, ids, target, goal, default_local,
            base_pos, base_quat, shelf_pos, shelf_quat, default_quat, params, outside,
            target_yaw=target_yaw, same_limit=same_limit)
        pose['reused'] = 0
        pose['cached_rows'] = torch.zeros(len(ids), device=ids.device, dtype=torch.bool)
        return pose, reservation
    bank = getattr(env, '_v5_shared_hand_bank', None)
    if bank is None or (bank['inside'] is None and bank['outside'] is None):
        pose, reservation = select_hand_start(env, ids, target, goal, default_local,
            base_pos, base_quat, shelf_pos, shelf_quat, default_quat, params, outside,
            target_yaw=target_yaw, same_limit=same_limit)
        _retain_shared_hand_poses(env, ids, pose, reservation, outside,
            base_pos, base_quat, shelf_pos, shelf_quat, frame)
        pose['reused'] = 0
        pose['cached_rows'] = torch.zeros(len(ids), device=ids.device, dtype=torch.bool)
        return pose, reservation
    template = bank['inside'] if bank['inside'] is not None else bank['outside']
    pose = {key: value.new_zeros(len(ids), *value.shape[1:])
            for key, value in template['pose'].items()}
    reservation = {key: value.new_zeros(len(ids), *value.shape[1:])
                   for key, value in template['reservation'].items()}
    complete = torch.zeros(len(ids), device=ids.device, dtype=torch.bool)
    reused = 0
    for exterior, name in ((False, 'inside'), (True, 'outside')):
        rows = (outside == exterior).nonzero().flatten()
        source = bank[name]
        if not len(rows) or source is None:
            continue
        for part in rows.split(64):
            choices, valid = _shared_hand_eligible(env, ids[part], source, target[part],
                goal[part], target_yaw[part], params, exterior,
                None if same_limit is None else same_limit[part])
            found = valid.any(-1)
            random_rank = torch.rand(valid.shape, device=ids.device,
                                     generator=env._initial_pose_rng)
            first = torch.where(valid, random_rank, -1.).argmax(-1)
            accepted = part[found]
            chosen = choices[torch.arange(len(part), device=ids.device), first][found]
            for key, value in source['pose'].items():
                pose[key][accepted] = value[chosen]
            current_reservation = _shared_hand_reservation(env, ids[accepted],
                source['pose']['pose'][chosen], source['low'][chosen], source['high'][chosen])
            for key, value in current_reservation.items():
                reservation[key][accepted] = value
            complete[accepted] = True
            reused += len(accepted)
    cached_rows = complete.clone()
    missing = (~complete).nonzero().flatten()
    tested = 0
    side_only = len(missing) > 0 and not (
        allow_fresh or (bank['inside'] is None and not bool(outside[missing].all()))
        or (bank['outside'] is None and bool(outside[missing].any())))
    if side_only:
        # A short-lived side request must get a fresh IK attempt before fallback.
        missing = missing[:0] if same_limit is None else missing[same_limit[missing] > 0]
    if len(missing):
        inputs = (target, goal, default_local, base_pos, base_quat, shelf_pos, shelf_quat, default_quat)
        fresh, fresh_reservation = select_hand_start(env, ids[missing],
            *(value[missing] for value in inputs), params, outside[missing],
            target_yaw=target_yaw[missing], same_limit=None if same_limit is None else same_limit[missing],
            parallel_trials=side_only and len(missing) <= 64)
        for key, value in pose.items():
            value[missing] = fresh[key]
        for key, value in reservation.items():
            value[missing] = fresh_reservation[key]
        complete[missing] = fresh['complete']
        tested = fresh['tested']
        _retain_shared_hand_poses(env, ids[missing], fresh, fresh_reservation,
            outside[missing], base_pos[missing], base_quat[missing],
            shelf_pos[missing], shelf_quat[missing], frame)
    for name, key in (('_initial_pose_selected_quat_base', 'quat'),
                      ('_initial_pose_hand_targets', 'hand'),
                      ('_initial_pose_hand_drive', 'drive'),
                      ('_initial_pose_rpy', 'rpy')):
        getattr(env, name)[ids[complete]] = pose[key][complete]
    pose['complete'], pose['tested'], pose['reused'] = complete, tested, reused
    pose['cached_rows'] = cached_rows
    return pose, reservation


@torch.no_grad()
def sample_revision_spawn_scene(env, ids, default_local, base_pos, base_quat,
                                shelf_pos, shelf_quat, default_quat, params, command_params,
                                *, side_requests=None, motion=None):
    """Fresh coupled geometry/IK; keep searching instead of budget exceptions.

    Preserve Revision's initial 20% outside draw and same-command exterior
    fallback. Reconsider unresolved commands every two scene rounds.
    """
    layout, rng = env._fast_layout, env._revision_layout_rng
    n = len(ids)
    if hasattr(env.cfg, 'pull_half_angle_deg'):
        command_params = dict(command_params, pull_half_angle_deg=env.cfg.pull_half_angle_deg)
    target, goal = layout.sample_commands(ids, rng, **command_params)
    limit = getattr(env.cfg, 'max_obstacles', 6)
    # Keep packing buffers at full capacity, even during the empty stage.
    cap = limit
    if hasattr(env.cfg, 'forbidden_radius_schedule'):
        stages = env.cfg.forbidden_radius_schedule
        layout.forbidden_scale = next((scale for start, scale in reversed(stages)
                                       if env.learning_iteration >= start), stages[0][1])
    elif hasattr(env.cfg, 'forbidden_radius_iterations'):
        progress = min(1.0, max(0.0, env.learning_iteration / env.cfg.forbidden_radius_iterations))
        layout.forbidden_scale = 1.5 - progress
    if hasattr(env.cfg, 'obstacle_cap_schedule'):
        cap = min(limit, max((count for start, count in env.cfg.obstacle_cap_schedule
                              if env.learning_iteration >= start), default=0))
    partial = getattr(env.cfg, 'allow_partial_packing', False)
    requested = torch.randint(0, cap+1, (n,), device=ids.device, generator=rng)
    selected = torch.rand((n, 16), device=ids.device, generator=rng).argsort(-1)[:, :limit]+1
    budget = requested.clone() if partial else requested
    obstacle_yaw = torch.rand((n, limit), device=ids.device, generator=rng)*2*math.pi-math.pi
    outside = (torch.rand(n, device=ids.device, generator=env._goal_reset_rng) < params['outside_fraction']
               if motion is None else torch.zeros(n, dtype=torch.bool, device=ids.device))
    four_way = motion is None and params.get('four_direction_hand_start', False)
    if four_way:
        from .prof_final_spawn_directions import negative_x_goal
        outside &= ~negative_x_goal(target, goal)
    local = default_local.new_zeros(n, 17, 3)
    yaw = default_local.new_zeros(n, 17)
    active = torch.zeros((n, 17), device=ids.device, dtype=torch.bool)
    desired, angles = default_local.new_zeros(n, 3), default_local.new_zeros(n, 6)
    pe, re, condition = (default_local.new_zeros(n) for _ in range(3))
    cached_final = torch.zeros(n, device=ids.device, dtype=torch.bool)
    pending = torch.arange(n, device=ids.device)
    if side_requests is not None:
        side_requests.draw(pending, target, goal, env._side_rng)
    reservations = None
    rounds = tested = reused = resamples = fallbacks = 0
    visibility_rejections = torch.zeros((), device=ids.device, dtype=torch.long)
    try:
        while len(pending):
            p = pending
            target3 = torch.cat((target[p], layout.spawn_z[ids[p], 0, None]), -1)
            args = (env, ids[p], target3, goal[p], default_local[p], base_pos[p], base_quat[p],
                    shelf_pos[p], shelf_quat[p], default_quat[p], params, outside[p])
            if motion is None:
                pose, reservation = _select_shared_hand_start(*args,
                    layout.target_yaw[ids[p]], allow_fresh=rounds > 0 and rounds % 8 == 0,
                    same_limit=None if side_requests is None else side_requests.limits[p])
            else:
                pose, reservation = select_hand_start(*args, target_yaw=layout.target_yaw[ids[p]], motion=motion)
                outside[p] = pose['pose'][:, 0] > .2
                pose.update(reused=0, cached_rows=torch.zeros_like(pose['complete']))
            tested += pose['tested']
            reused += pose['reused']
            if reservations is None:
                reservations = {k: v.new_zeros(n, *v.shape[1:]) for k, v in reservation.items()}
            ready = pose['complete'].nonzero().flatten()
            accepted = torch.zeros(len(p), device=ids.device, dtype=torch.bool)
            if len(ready):
                found = p[ready]
                layout.hand_reservation = {k: v[ready] for k, v in reservation.items()}
                roots, rotations, mask, packed = layout.pack(ids[found], rng, target[found], goal[found],
                    budget[found], selected[found], obstacle_yaw[found],
                    env.cfg.obb_minimum_width, env.cfg.obb_minimum_ratio)
                visibility_rejections += layout.last_visibility_rejections
                if partial:
                    # Packing already keeps valid placements. On visibility rejection
                    # reduce only this scene's budget (10 -> 5 -> 2 -> 1 -> 0).
                    budget[found] = torch.where(packed, budget[found], budget[found] // 2)
                accepted[ready[packed]] = True
                good = p[accepted]
                local[good], yaw[good], active[good] = roots[packed], rotations[packed], mask[packed]
                cached_final[good] = pose['cached_rows'][accepted]
                for out, key in ((desired, 'pose'), (angles, 'angles'), (pe, 'pe'), (re, 're'), (condition, 'condition')):
                    out[good] = pose[key][accepted]
                for key, value in reservation.items():
                    reservations[key][good] = value[accepted]
            pending = p[~accepted]
            rounds += 1
            if len(pending):
                if motion is not None:
                    # Partial packing is enabled: packed rows fail only on visibility.
                    motion.record_retry(ids[pending], pose['complete'][~accepted])
                # Try the other window once for same-side starts, including
                # exterior-first rows. Leave ordinary and -X retries unchanged.
                if side_requests is not None and rounds % 2:
                    same = pending[side_requests.limits[pending] > 0]
                    previous_outside = outside[same].clone()
                if motion is None:
                    fallback = pending[~outside[pending]]
                    if four_way:
                        fallback = fallback[~negative_x_goal(target[fallback], goal[fallback])]
                    outside[fallback] = True
                    fallbacks += len(fallback)
                if side_requests is not None and rounds % 2:
                    outside[same] = ~previous_outside
                if rounds % 2 == 0:
                    redraw = pending if side_requests is None else side_requests.fallback(pending, outside)
                    if len(redraw):
                        target[redraw], goal[redraw] = layout.sample_commands(ids[redraw], rng, **command_params)
                        if four_way:
                            outside[redraw] &= ~negative_x_goal(target[redraw], goal[redraw])
                        if side_requests is not None:
                            side_requests.draw(redraw, target[redraw], goal[redraw], env._side_rng)
                        resamples += len(redraw)
                if rounds % 32 == 0:
                    print(f'[GoalSpawn-v5] Searching fresh scenes for {len(pending)} rows (round {rounds})', flush=True)
    finally:
        layout.hand_reservation = None
    for name, values in (('_hand_spawn_reservation', reservations),):
        if not hasattr(env, name):
            setattr(env, name, {k: v.new_zeros(env.num_envs, *v.shape[1:]) for k, v in values.items()})
        for key, value in values.items():
            getattr(env, name)[key][ids] = value
    for name, value in (('_hand_spawn_outside', outside), ('_goal_spawn_requested', requested),
                        ('_v5_target_root', target), ('_v5_goal_root', goal), ('_v5_target_yaw', yaw[:, 0])):
        if not hasattr(env, name):
            setattr(env, name, value.new_zeros(env.num_envs, *value.shape[1:]))
        getattr(env, name)[ids] = value
    env._initial_pose_metrics = {'Reset/pose_candidates': tested/n, 'Reset/ik_attempts': tested/n,
        'Reset/hand_pose_reuse_fraction': cached_final.float().mean(),
        'Reset/hand_pose_reuse_attempts_per_scene': reused/n,
        'Reset/hand_scene_rounds': rounds, 'Reset/hand_outside_fraction': outside.float().mean(),
        'Reset/initial_condition_max': condition.max(), 'Reset/hand_command_resamples': resamples/n,
        'Reset/target_visibility_rejections': visibility_rejections.float()/n,
        'Reset/hand_exterior_fallback_fraction': fallbacks/n}
    if hasattr(layout, 'forbidden_scale'):
        env._initial_pose_metrics['Curriculum/forbidden_radius_scale'] = layout.forbidden_scale
    return local, yaw, active, goal-target, requested, desired, angles, pe, re


@torch.no_grad()
def sample_motion_spawn_scene(env, ids, *args, **kwargs):
    """V1 samples continuous XY before IK on every attempt, including recovery."""
    env._motion_spawn.configure(env)
    return sample_revision_spawn_scene(env, ids, *args, motion=env._motion_spawn, **kwargs)


@torch.no_grad()
def sample_all_spawn_scene(env, ids, *args, **kwargs):
    """Only All opts into lateral requests. No additional draws in the initial phase."""
    from .prof_final_spawn_directions import LateralStartRequests

    requests = None
    if env.same_side_probability > 0:
        requests = LateralStartRequests(ids, env.same_side_probability, env.same_side_limit_m,
                                        env.cfg.pull_reach_half_angle_deg)
    scene = sample_revision_spawn_scene(env, ids, *args, side_requests=requests, **kwargs)
    env._same_side_requested[ids] = False if requests is None else requests.requested
    return scene


@torch.no_grad()
def sample_pull_v5_scene(env, ids, *args, **kwargs):
    """Do one bounded placement pass after V3 has accepted the complete scene."""
    from .prof_final_goal_spawn_layout import place_left_obstacle
    half_angle = math.radians(env.cfg.right_sector_angle_deg/2)
    env._fast_layout.right_sector = (env.cfg.right_sector_extra_m, math.sin(half_angle), math.cos(half_angle))
    scene = sample_revision_spawn_scene(env, ids, *args, **kwargs)
    local, yaw, active, delta, requested = scene[:5]
    if not hasattr(env, '_pull_left_slot'):
        env._pull_left_slot = ids.new_full((env.num_envs,), -1)
        env._pull_left_exception = active.new_zeros(env.num_envs)
    # Bound scratch memory for full resets. Regular resets fit in a single batch.
    for first in range(0, len(ids), 256):
        rows = slice(first, first+256)
        idx = ids[rows]
        slot, exception = place_left_obstacle(
            env._fast_layout, idx, local[rows], yaw[rows], active[rows], delta[rows],
            {k: v[idx] for k, v in env._hand_spawn_reservation.items()},
            env._revision_layout_rng, env.cfg.obb_minimum_width, env.cfg.obb_minimum_ratio)
        env._pull_left_slot[idx] = slot
        env._pull_left_exception[idx] = exception
    placed = env._pull_left_slot[ids] > 0
    requested.copy_(torch.maximum(requested, placed.long()))
    env._goal_spawn_requested[ids] = requested
    env._initial_pose_metrics.update({
        'Reset/left_placed_fraction': placed.float().mean(),
        'Reset/left_path_exception_fraction': env._pull_left_exception[ids].float().mean(),
    })
    return scene
