"""GoalSpawn-v5: Revision hand placement and randomized target yaw.

The interior swept region rejects a half-radius obstacle disk. Shelf edges
reject its full disk, and object-object separation retains the full clearance.
No fixed maximum-object inset and no previous-scene replay are used.
"""
import math
import torch
from .prof_revision_layout import ProfRevisionShortLayout, sample_wide_goals
from .prof_revision_initial_pose import select_hand_start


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
        for k in range(6):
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
        self.last_visibility_rejections = ((status == 1) & complete).sum()
        complete &= (status == 0) | (status == 2)
        return local, yaw, active, complete


@torch.no_grad()
def sample_revision_spawn_scene(env, ids, default_local, base_pos, base_quat,
                                shelf_pos, shelf_quat, default_quat, params, command_params):
    """Fresh coupled geometry/IK; keep searching instead of budget exceptions.

    Preserve Revision's initial 20% outside draw and same-command exterior
    fallback. Resample commands/yaw after four unsuccessful hand trials.
    """
    layout, rng = env._fast_layout, env._revision_layout_rng
    n = len(ids)
    target, goal = layout.sample_commands(ids, rng, **command_params)
    requested = torch.randint(0, 7, (n,), device=ids.device, generator=rng)
    selected = torch.rand((n, 16), device=ids.device, generator=rng).argsort(-1)[:, :6]+1
    obstacle_yaw = torch.rand((n, 6), device=ids.device, generator=rng)*2*math.pi-math.pi
    outside = torch.rand(n, device=ids.device, generator=env._goal_reset_rng) < params['outside_fraction']
    local = default_local.new_zeros(n, 17, 3)
    yaw = default_local.new_zeros(n, 17)
    active = torch.zeros((n, 17), device=ids.device, dtype=torch.bool)
    desired, angles = default_local.new_zeros(n, 3), default_local.new_zeros(n, 6)
    pe, re, condition = (default_local.new_zeros(n) for _ in range(3))
    pending = torch.arange(n, device=ids.device)
    reservations = None
    rounds = tested = resamples = fallbacks = 0
    visibility_rejections = torch.zeros((), device=ids.device, dtype=torch.long)
    try:
        while len(pending):
            p = pending
            target3 = torch.cat((target[p], layout.spawn_z[ids[p], 0, None]), -1)
            pose, reservation = select_hand_start(env, ids[p], target3, goal[p], default_local[p],
                base_pos[p], base_quat[p], shelf_pos[p], shelf_quat[p], default_quat[p], params, outside[p],
                target_yaw=layout.target_yaw[ids[p]])
            tested += pose['tested']
            if reservations is None:
                reservations = {k: v.new_zeros(n, *v.shape[1:]) for k, v in reservation.items()}
            ready = pose['complete'].nonzero().flatten()
            accepted = torch.zeros(len(p), device=ids.device, dtype=torch.bool)
            if len(ready):
                found = p[ready]
                layout.hand_reservation = {k: v[ready] for k, v in reservation.items()}
                roots, rotations, mask, packed = layout.pack(ids[found], rng, target[found], goal[found],
                    requested[found], selected[found], obstacle_yaw[found],
                    env.cfg.obb_minimum_width, env.cfg.obb_minimum_ratio)
                visibility_rejections += layout.last_visibility_rejections
                accepted[ready[packed]] = True
                good = p[accepted]
                local[good], yaw[good], active[good] = roots[packed], rotations[packed], mask[packed]
                for out, key in ((desired, 'pose'), (angles, 'angles'), (pe, 'pe'), (re, 're'), (condition, 'condition')):
                    out[good] = pose[key][accepted]
                for key, value in reservation.items():
                    reservations[key][good] = value[accepted]
            pending = p[~accepted]
            rounds += 1
            if len(pending):
                fallback = pending[~outside[pending]]
                outside[fallback] = True
                fallbacks += len(fallback)
                if rounds % 4 == 0:
                    target[pending], goal[pending] = layout.sample_commands(ids[pending], rng, **command_params)
                    resamples += len(pending)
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
        'Reset/hand_scene_rounds': rounds, 'Reset/hand_outside_fraction': outside.float().mean(),
        'Reset/initial_condition_max': condition.max(), 'Reset/hand_command_resamples': resamples/n,
        'Reset/target_visibility_rejections': visibility_rejections.float()/n,
        'Reset/hand_exterior_fallback_fraction': fallbacks/n}
    return local, yaw, active, goal-target, requested, desired, angles, pe, re
