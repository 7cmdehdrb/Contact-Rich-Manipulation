"""Bounded GPU reset candidates and conservative collision checks; no physics steps."""
import math
import torch
from isaaclab.utils.math import quat_apply, quat_apply_inverse, quat_mul, quat_conjugate, quat_from_matrix, matrix_from_quat


def separated_obbs(a, qa, ha, b, qb, hb, margin=.002):
    """15-axis OBB SAT; conservative positive gap margin, scalar-first quats."""
    ra, rb = matrix_from_quat(qa), matrix_from_quat(qb)
    delta = b-a
    separated = torch.zeros(len(a), dtype=torch.bool, device=a.device)
    for i in range(15):
        if i < 3:
            axis = ra[:, :, i]
        elif i < 6:
            axis = rb[:, :, i-3]
        else:
            j, k = divmod(i-6, 3)
            axis = torch.cross(ra[:, :, j], rb[:, :, k], dim=-1)
        norm = axis.norm(dim=-1)
        pa = (torch.bmm(axis[:, None], ra).squeeze(1).abs()*ha).sum(-1)
        pb = (torch.bmm(axis[:, None], rb).squeeze(1).abs()*hb).sum(-1)
        separated |= (norm > 1e-7) & ((delta*axis).sum(-1).abs() > pa+pb+margin*norm)
    return separated


class InitialHandRandomizer:
    """Cached hand axes, mimic mapping and reset-only nonadjacent OBB pairs."""

    def __init__(self, env, model):
        from ...assets.robot import HAND_JOINT_NAMES
        from ...assets.hand_kinematics import HAND_DRIVE_UPPER_LIMITS, HAND_MIMIC_DRIVE_INDICES, HAND_MIMIC_MULTIPLIERS
        self.env, self.model = env, model
        robot = env.scene['robot']
        self.hand_ids = robot.find_joints(list(HAND_JOINT_NAMES), preserve_order=True)[0]
        self.upper = torch.tensor(HAND_DRIVE_UPPER_LIMITS, device=env.device)
        self.mimic = torch.tensor(HAND_MIMIC_DRIVE_INDICES, device=env.device)
        self.ratios = torch.tensor(HAND_MIMIC_MULTIPLIERS, device=env.device)
        self.default_joints = robot.data.default_joint_pos[:1].clone()
        origin, identity = self.upper.new_zeros(1, 3), self.upper.new_tensor([[1., 0., 0., 0.]])
        pos, quat = model.link_poses(self.default_joints, origin, identity)
        paths = [p.rsplit('/', 1)[-1] for p in model.paths]
        palm = paths.index('inspire_palm_force_sensor')
        middle = paths.index('inspire_middle_force_sensor_3')
        wrist = paths.index('inspire_base_link')
        normal = quat_apply(quat[:, palm], self.upper.new_tensor([[0., 0., 1.]]))
        longitudinal = pos[:, middle]-pos[:, wrist]
        longitudinal -= (longitudinal*normal).sum(-1, keepdim=True)*normal
        longitudinal /= longitudinal.norm(dim=-1, keepdim=True)
        side = torch.cross(normal, longitudinal, dim=-1)
        hand_quat = quat_from_matrix(torch.stack((longitudinal, side, normal), -1))
        self.hand_in_eef = quat_mul(quat_conjugate(env._fast_default_eef[1][:1]), hand_quat)[0]
        # Fixed tactile links belong to their supporting rigid segment. Only
        # the same segment and an immediate physical joint connection are exempt.
        group, adjacent = [0], set()
        for index, frame in enumerate(model.frames, 1):
            parent, *_, axis, column = frame
            group.append(group[parent] if axis is None else index)
            if axis is not None:
                adjacent.add(tuple(sorted((group[parent], index))))
        # The thumb's two-axis base joint is split into thumb_1 (opposition)
        # and thumb_2 (flexion). Its mounting volume is inside the palm AABB
        # even in the authored open pose. Exempt only that base assembly;
        # thumb_3/4 versus palm and every thumb-versus-other-finger pair remain.
        adjacent.add(tuple(sorted((group[paths.index('inspire_base_link')],
                                   group[paths.index('inspire_left_thumb_2')]))))
        links = model.links.tolist()
        pairs = []
        for a, la in enumerate(links):
            for b in range(a+1, len(links)):
                lb = links[b]
                if not (paths[la].startswith(('inspire_', 'axia80_'))
                        and paths[lb].startswith(('inspire_', 'axia80_'))):
                    continue
                ga, gb = group[la], group[lb]
                if ga != gb and tuple(sorted((ga, gb))) not in adjacent:
                    pairs.append((a, b))
        self.pairs = torch.tensor(pairs, device=env.device, dtype=torch.long).reshape(-1, 2)

    def self_clear(self, joints, margin=.002):
        """Broadphase then bounded SAT batches; no PhysX self-collision change."""
        n = len(joints)
        origin = joints.new_zeros(n, 3)
        identity = joints.new_tensor([1., 0., 0., 0.]).expand(n, -1)
        pos, quat = self.model.link_poses(joints, origin, identity)
        rot = quat[:, self.model.links]
        center = pos[:, self.model.links]+quat_apply(rot, self.model.center.expand(n, -1, -1))
        extent = torch.matmul(matrix_from_quat(rot).abs(), self.model.half[..., None]).squeeze(-1)
        a, b = self.pairs.unbind(-1)
        overlap = ((center[:, a]-center[:, b]).abs() <= extent[:, a]+extent[:, b]+margin).all(-1)
        rows, pairs = overlap.nonzero(as_tuple=True)
        collisions = torch.zeros(n, device=joints.device, dtype=torch.long)
        for ids in torch.arange(len(rows), device=joints.device).split(16384):
            r = rows[ids]
            ia, ib = a[pairs[ids]], b[pairs[ids]]
            hit = ~separated_obbs(center[r, ia], rot[r, ia], self.model.half[ia],
                                 center[r, ib], rot[r, ib], self.model.half[ib], margin)
            collisions.index_add_(0, r, hit.long())
        return collisions == 0

    def sample(self, default_quat, base_quat, shelf_quat, generator, params):
        n = len(default_quat)
        draws = torch.rand((n, 9), device=default_quat.device, generator=generator)
        ranges = draws.new_tensor(params['orientation_bounds_deg'])*(torch.pi/180.)
        rpy = (2*draws[:, :3]-1)*ranges
        roll, pitch, yaw = rpy.unbind(-1)
        def rotation(angle, axis):
            q = draws.new_zeros(n, 4)
            q[:, 0], q[:, axis+1] = (angle/2).cos(), (angle/2).sin()
            return q
        local = quat_mul(rotation(pitch, 1), rotation(roll, 0))
        c = self.hand_in_eef.expand(n, -1)
        local = quat_mul(quat_mul(c, local), quat_conjugate(c))
        shelf_yaw = quat_mul(quat_mul(shelf_quat, rotation(yaw, 2)), quat_conjugate(shelf_quat))
        world = quat_mul(shelf_yaw, quat_mul(quat_mul(base_quat, default_quat), local))
        target = quat_mul(quat_conjugate(base_quat), world)
        bounds = draws.new_tensor(params['hand_drive_bounds'])
        u = bounds[:, 0]+draws[:, 3:]*(bounds[:, 1]-bounds[:, 0])
        joints = self.default_joints.expand(n, -1).clone()
        joints[:, self.hand_ids] = (u*self.upper)[:, self.mimic]*self.ratios
        tilt_valid = (roll.cos()*pitch.cos()) >= math.cos(math.radians(params['max_tilt_deg']))
        self_valid = self.self_clear(joints, params.get('hand_self_clearance_m', .002))
        return target, joints[:, self.hand_ids], u, rpy, tilt_valid, self_valid


def segment_distance(points, start, goal):
    delta = goal - start
    t = ((points - start[:, None]) * delta[:, None]).sum(-1)
    t = (t / delta.square().sum(-1).clamp_min(1e-12)[:, None]).clamp(0., 1.)
    return (points - start[:, None] - t[..., None] * delta[:, None]).norm(dim=-1)


def red_candidates(start, goal, radius, generator, count=16):
    """Sample the existing extruded RED polygon, excluding the swept target lane."""
    draw = torch.rand((len(start), count, 2), device=start.device, generator=generator)
    extension = (.2 - torch.minimum(start[:, 0], goal[:, 0])).clamp_min(0.)
    points = start[:, None] + draw[..., :1] * (goal-start)[:, None]
    points[..., 0] += draw[..., 1] * extension[:, None]
    # Same polygon as CircleResetLayout.red_distance, before its radius buffer.
    valid = (points.abs() < points.new_tensor([.195, .495])).all(-1)
    valid &= segment_distance(points, start, goal) >= radius[:, None]
    return points, valid


def front_candidates(start, goal, base_x, radius, generator, count=24, y_bounds=(-.5, .5)):
    """Continuous full-width approach area, from the target/goal to the base.

    The previous RED and outside IK areas are contained in this envelope.
    Reachability and actual robot geometry are checked after the batched IK.
    """
    draw = torch.rand((len(start), count, 2), device=start.device, generator=generator)
    lower = torch.minimum(start[:, 0], goal[:, 0])
    upper = torch.maximum(base_x, base_x.new_full(base_x.shape, .30))
    x = lower[:, None] + draw[..., 0]*(upper-lower)[:, None]
    y = y_bounds[0] + draw[..., 1]*(y_bounds[1]-y_bounds[0])
    points = torch.stack((x, y), -1)
    return points, segment_distance(points, start, goal) >= radius[:, None]


def shelf_candidates(start, goal, radius, generator, x_bounds=(-.2, .3), y_bounds=(-.25, .25), count=24):
    """Approved fixed EEF window, with 1mm reserve for the 0.5mm IK tolerance."""
    draw = torch.rand((len(start), count, 2), device=start.device, generator=generator)
    lower = start.new_tensor([x_bounds[0]+.001, y_bounds[0]+.001])
    upper = start.new_tensor([x_bounds[1]-.001, y_bounds[1]-.001])
    points = lower + draw*(upper-lower)
    return points, segment_distance(points, start, goal) >= radius[:, None]


def inside_red_polygon(points, start, goal):
    """Classify selected EEF points for the existing RED diagnostic buffer."""
    extension = torch.zeros_like(start)
    extension[:, 0] = (.2-torch.minimum(start[:, 0], goal[:, 0])).clamp_min(0.)
    vertices = torch.stack((start, goal, goal+extension, start+extension), 1)
    edges = vertices.roll(-1, 1)-vertices
    delta = points[:, None]-vertices
    cross = edges[..., 0]*delta[..., 1]-edges[..., 1]*delta[..., 0]
    inside = (cross >= -1e-7).all(-1) | (cross <= 1e-7).all(-1)
    area = (goal[:, 1]-start[:, 1]).abs()*extension[:, 0]
    line_low = vertices[..., 0].amin(-1)
    line_high = vertices[..., 0].amax(-1)
    degenerate = ((points[:, 1]-start[:, 1]).abs() <= 1e-7) & (points[:, 0] >= line_low) & (points[:, 0] <= line_high)
    return torch.where(area > 1e-10, inside, degenerate) & (points.abs() < points.new_tensor([.195, .495])).all(-1)


def hand_start_candidates(base_x, outside, generator, params, count=8, *, target=None, goal=None,
                          same_limit=None):
    """Fixed shelf/front windows, with two off-center exterior lateral bands."""
    draw = torch.rand((len(base_x), count, 3), device=base_x.device, generator=generator)
    inner_x, outer_x = params['initial_x_bounds'], params['outside_x_bounds']
    y = params['front_y_bounds']
    low_x = torch.where(outside, base_x.new_full(base_x.shape, outer_x[0]),
                         base_x.new_full(base_x.shape, inner_x[0]))+.001
    high_x = torch.where(outside, base_x.new_full(base_x.shape, outer_x[1]),
                          base_x.new_full(base_x.shape, min(inner_x[1], .2)))-.001
    high_x = torch.minimum(high_x, base_x-params['base_front_margin_m'])
    if bool((high_x <= low_x).any()):
        raise ValueError('Hand start window must stay in front of the robot base')
    x = low_x[:, None]+draw[..., 0]*(high_x-low_x)[:, None]
    inside_y = y[0]+.001+draw[..., 1]*(y[1]-y[0]-.002)
    magnitude = params['outside_y_min_m']+draw[..., 1]*(min(-y[0], y[1])-.001-params['outside_y_min_m'])
    outside_y = torch.where(draw[..., 2] < .5, -magnitude, magnitude)
    if params.get('outside_reference', False):
        # Same target-relative side and offset as sample_initial_eef (v0_3_4).
        lateral = params['lateral_offset']
        side = torch.where(goal[:, 1] <= target[:, 1], 1., -1.)
        outside_y = target[:, 1, None]+side[:, None]*(lateral[0]+draw[..., 1]*(lateral[1]-lateral[0]))
    if params.get('opposite_push_side', False):
        # Draw interior proposals from the opposite half-window as well.
        # Actual hand/target extents are checked after FK, not inferred here.
        lower = torch.where(goal[:, 1] <= target[:, 1], target[:, 1].clamp_min(y[0]+.001),
                            target.new_full((len(target),), y[0]+.001))
        upper = torch.where(goal[:, 1] <= target[:, 1], target.new_full((len(target),), y[1]-.001),
                            target[:, 1].clamp_max(y[1]-.001))
        inside_y = lower[:, None]+draw[..., 1]*(upper-lower)[:, None]
    if params.get('four_direction_hand_start', False):
        from .prof_final_spawn_directions import negative_x_goal
        rear = negative_x_goal(target, goal)
        rear_high = torch.minimum(high_x, target[:, 0]-1.e-6)
        rear_x = low_x[:, None]+draw[..., 0]*(rear_high-low_x)[:, None]
        free_y = y[0]+.001+draw[..., 1]*(y[1]-y[0]-.002)
        x = torch.where(rear[:, None], rear_x, x)
        inside_y = torch.where(rear[:, None], free_y, inside_y)
    if same_limit is not None:
        # Intersect the requested side with the real window. Keep the goal and
        # the transit checks unchanged. Empty ranges fail the later FK filter.
        positive = goal[:, 1] > target[:, 1]
        side = torch.where(positive, 1., -1.)
        room = torch.where(positive, y[1]-.001-target[:, 1], target[:, 1]-y[0]-.001)
        span = torch.minimum(same_limit, room).clamp_min(0.)
        near, far = params['lateral_offset']
        width = (same_limit.clamp_max(far)-near).clamp_min(0.)
        mask = same_limit[:, None] > 0
        inside_y = torch.where(mask, target[:, 1, None]+side[:, None]*draw[..., 1]*span[:, None], inside_y)
        outside_y = torch.where(mask, target[:, 1, None]+side[:, None]*(near+draw[..., 1]*width[:, None]),
                                outside_y)
    return torch.stack((x, torch.where(outside[:, None], outside_y, inside_y)), -1)


def reference_outside_valid(points, target, goal, params):
    """Recheck cached exterior poses against the current target and sweep side."""
    front, lateral = params['front_clearance'], params['lateral_offset']
    side = torch.where(goal[:, 1] <= target[:, 1], 1., -1.)
    offset = (points[..., 1]-target[:, 1, None])*side[:, None]
    return ((points[..., 0] >= .2+front[0]) & (points[..., 0] <= .2+front[1])
            & (offset >= lateral[0]) & (offset <= lateral[1]))


def opposite_push_side_clearance(hand_low, hand_high, target_center, target_half, goal):
    """Signed Y gap: the entire hand must start behind the target's push side.

    Negative/zero goal Y uses +Y starts, matching the reference exterior rule.
    A positive result is a gap between physical bounds, not just EEF points.
    """
    return torch.where(goal[:, 1] <= target_center[:, 1],
        hand_low[:, 1]-(target_center[:, 1]+target_half[:, 1]),
        target_center[:, 1]-target_half[:, 1]-hand_high[:, 1])


def swept_hand_shelf_clear(low, high, eef, target, goal, shelf_low, shelf_high, margin=.003):
    """SAT for the hand AABB translated over the three-point hull vs shelf.

    Fixed hand height/posture; test Z separation and the complete five-axis
    triangle/rectangle SAT, including degenerate collinear approach paths.
    """
    center, half = (low+high)/2, (high-low)/2
    relative = center[:, :2]-eef[:, :2]
    vertices = torch.stack((center[:, :2], target+relative, goal+relative), 1)
    shelf_center, shelf_half = (shelf_low[:, :2]+shelf_high[:, :2])/2, (shelf_high[:, :2]-shelf_low[:, :2])/2
    separate = ((high[:, 2, None]+margin <= shelf_low[None, :, 2])
                | (low[:, 2, None]-margin >= shelf_high[None, :, 2]))
    edges = vertices.roll(-1, 1)-vertices
    axes = [center.new_tensor([1., 0.]).expand(len(center), -1),
            center.new_tensor([0., 1.]).expand(len(center), -1)]
    axes += [torch.stack((-edge[:, 1], edge[:, 0]), -1) for edge in edges.unbind(1)]
    for axis in axes:
        norm = axis.norm(dim=-1)
        projection = (vertices*axis[:, None]).sum(-1)
        hand_radius = (half[:, :2]*axis.abs()).sum(-1)+margin*norm
        board_center = (shelf_center[None]*axis[:, None]).sum(-1)
        board_radius = (shelf_half[None]*axis[:, None].abs()).sum(-1)
        gap = ((projection.amax(-1)+hand_radius)[:, None] <= board_center-board_radius)
        gap |= ((projection.amin(-1)-hand_radius)[:, None] >= board_center+board_radius)
        separate |= gap & (norm[:, None] > 1e-10)
    return separate.all(-1)


@torch.no_grad()
def select_hand_start(env, ids, target, goal, default_local, base_pos, base_quat,
                      shelf_pos, shelf_quat, default_quat, params, outside, *, target_yaw=None,
                      same_limit=None, parallel_trials=False, motion=None):
    """Choose the hand BEFORE clutter, rejecting singular and rear-base poses."""
    from .wrench_refactor_ik import initial_pose_quality
    if not hasattr(env, '_initial_pose_collision'):
        env._initial_pose_collision = RobotCollisionModel(env)
        env._initial_pose_rng = torch.Generator(device=env.device).manual_seed(int(env.cfg.seed or 0)+4319)
    model, rng = env._initial_pose_collision, env._initial_pose_rng
    if not hasattr(env, '_initial_hand_randomizer'):
        env._initial_hand_randomizer = InitialHandRandomizer(env, model)
    sampler = env._initial_hand_randomizer
    # Small goal-side cache misses: keep all 64 attempts but run one batched
    # IK/FK pass. Large resets retain the original bounded working set.
    n, k = len(ids), 64 if parallel_trials else 8
    if motion is not None:
        from .prof_final_spawn_directions import motion_candidates, motion_boundary, motion_direction
        direction = motion_direction(target, goal, env.cfg.pull_reach_half_angle_deg)
        motion.direction[ids] = direction
        palm = next(i for i, path in enumerate(model.paths) if path.endswith('/inspire_palm_force_sensor'))
    base_local = quat_apply_inverse(shelf_quat, base_pos-shelf_pos)
    rotation = quat_mul(quat_conjugate(shelf_quat), base_quat)
    bounds = env._revision_bounds_t[ids, 0]
    offset = bounds.mean(-2)
    offset = torch.stack((offset[:, 1], -offset[:, 0], offset[:, 2]), -1)
    target_center = target+offset
    half = (bounds[:, 1]-bounds[:, 0])/2
    half = half[:, [1, 0, 2]]
    if target_yaw is not None:
        # Optional child geometry; the default fixed-yaw path is unchanged.
        original_offset = bounds.mean(-2)
        original_half = (bounds[:, 1]-bounds[:, 0])/2
        c, s = target_yaw.cos(), target_yaw.sin()
        offset = torch.stack((c*original_offset[:, 0]-s*original_offset[:, 1],
                              s*original_offset[:, 0]+c*original_offset[:, 1], original_offset[:, 2]), -1)
        half = torch.stack((c.abs()*original_half[:, 0]+s.abs()*original_half[:, 1],
                            s.abs()*original_half[:, 0]+c.abs()*original_half[:, 1], original_half[:, 2]), -1)
        target_center = target+offset
    pending = torch.arange(n, device=target.device)
    result = dict(pose=torch.zeros_like(target), angles=target.new_zeros(n, 6),
        pe=target.new_zeros(n), re=target.new_zeros(n), condition=target.new_zeros(n),
        quat=target.new_zeros(n, 4), hand=target.new_zeros(n, len(sampler.hand_ids)),
        drive=target.new_zeros(n, 6), rpy=target.new_zeros(n, 3))
    tested = 0
    # A geometrically impossible goal should reach command recovery promptly,
    # rather than paying 256 IK/FK candidates for every hand proposal.
    batch_budget = 64 // k if motion is None else 16
    attempts = 0
    certified = getattr(env, '_certified_hand_scene_cache', None)
    if (getattr(getattr(env, 'cfg', None), 'reset_recovery_enabled', False)
            and certified is not None and bool(certified['valid'][ids].all())):
        batch_budget = env.cfg.reset_hand_batch_budget
    for batch in range(batch_budget):
        if not len(pending):
            break
        if motion is not None:
            # Bound full-reset scratch, but solve sparse resets in one GPU pass.
            k = min(64-attempts, max(4, 8192//len(pending)))
            if not k:
                break
            attempts += k
        pids = ids[pending]
        def expand(t):
            return t[pending, None].expand(-1, k, *t.shape[1:]).flatten(0, 1).contiguous()
        center_rule = params.get('four_direction_hand_start', False)
        if motion is not None:
            xy, exterior_mask = motion_candidates(target_center[pending], direction[pending], rng, params, k)
        else:
            xy = hand_start_candidates(base_local[pending, 0], outside[pending], rng, params, k,
                target=target_center[pending] if center_rule else target[pending],
                goal=goal[pending]+offset[pending, :2] if center_rule else goal[pending],
                same_limit=None if same_limit is None else same_limit[pending])
        poses = default_local[pending, None].expand(-1, k, -1).clone()
        poses[..., :2] = xy
        poses[..., 2] += (2*torch.rand((len(pending), k), device=target.device, generator=rng)-1)*params['height_jitter']
        world = expand(shelf_pos)+quat_apply(expand(shelf_quat), poses.flatten(0, 1))
        desired = quat_apply_inverse(expand(base_quat), world-expand(base_pos))
        quat, hand, drive, rpy, tilt, self_clear = sampler.sample(expand(default_quat), expand(base_quat), expand(shelf_quat), rng, params)
        initial = env._fast_initial[pids, None].expand(-1, k, -1).flatten(0, 1).contiguous()
        limits = env._fast_limits[pids, None].expand(-1, k, -1, -1).flatten(0, 1).contiguous()
        angles, valid, pe, re = env._fast_ik.solve(desired, quat, initial, limits)
        quality, condition, _ = initial_pose_quality(env._fast_ik.chain, angles, limits,
            max_condition=params['max_initial_condition'], joint_margin=.05)
        joints = env.scene['robot'].data.default_joint_pos[pids, None].expand(-1, k, -1).flatten(0, 1).clone()
        joints[:, env._goal_reset_arm_ids], joints[:, sampler.hand_ids] = angles, hand
        low, high = model.boxes(joints, expand(base_local), expand(rotation))
        active = torch.ones((len(joints), 1), device=target.device, dtype=torch.bool)
        clear = model.clear_boxes(low, high, expand(target_center-half)[:, None], expand(target_center+half)[:, None], active)
        lane = model.lane_clear(low, high, expand(target_center[:, :2]), expand(goal+offset[:, :2]), expand(half[:, :2].norm(dim=-1)))
        # Check the whole hand, including tactile mounts, against the base plane.
        hand_low, hand_high = low[:, model.hand_boxes].amin(1), high[:, model.hand_boxes].amax(1)
        shelf_transit = swept_hand_shelf_clear(hand_low, hand_high, poses.flatten(0, 1),
            expand(target_center[:, :2]), expand(goal+offset[:, :2]), model.shelf_low, model.shelf_high)
        front = ((hand_high[:, 0] <= expand(base_local)[:, 0]-params['base_front_margin_m'])
                 & (hand_low[:, 0] >= -.195))
        exterior_rows = expand(outside) if motion is None else exterior_mask.flatten()
        exterior = ~exterior_rows | (hand_low[:, 0] >= .205)
        if motion is not None:
            positions, rotations = model.link_poses(joints, expand(base_local), expand(rotation))
            axis = torch.zeros_like(hand_low)
            axis[:, 2] = 1.
            normal = quat_apply(rotations[:, palm], axis)
            to_target = expand(target_center)-positions[:, palm]
            palm_dot = (normal*to_target).sum(-1)/to_target.norm(dim=-1).clamp_min(1.e-9)
            sector = expand(direction)
            boundary, region, depth, width, limit = motion_boundary(poses.flatten(0, 1),
                hand_low, hand_high, expand(target_center), expand(half), sector, palm_dot,
                exterior_rows, params, motion.coefficients)
            in_front = poses[..., 0].flatten() <= expand(base_local)[:, 0]-params['base_front_margin_m']
            route = clear & lane & front & exterior & shelf_transit & in_front
            valid &= quality & tilt & self_clear
            motion.record_candidates(sector, region, valid, route, boundary)
            valid &= route & boundary
        else:
            valid &= quality & tilt & self_clear & clear & lane & front & exterior & shelf_transit
        if motion is None and params.get('four_direction_hand_start', False):
            from .prof_final_spawn_directions import direction_start_valid
            valid &= direction_start_valid(poses.flatten(0, 1), hand_low, hand_high,
                expand(target_center), expand(half), expand(goal+offset[:, :2]),
                None if same_limit is None else expand(same_limit))
        elif motion is None and params.get('opposite_push_side', False):
            valid &= opposite_push_side_clearance(hand_low, hand_high, expand(target_center),
                expand(half), expand(goal+offset[:, :2])) >= .003
        valid = valid.view(-1, k)
        found, first = valid.any(-1), valid.long().argmax(-1)
        rows, selected = pending[found], first[found]
        if motion is not None:
            picks = found.nonzero().flatten()*k+selected
            motion.region[ids[rows]] = region[picks]
            motion.geometry[ids[rows]] = torch.stack((depth, width, limit, palm_dot), -1)[picks]
        values = dict(pose=poses, angles=angles, pe=pe, re=re, condition=condition,
                      quat=quat, hand=hand, drive=drive, rpy=rpy)
        for name, value in values.items():
            result[name][rows] = value.reshape(len(pending), k, *result[name].shape[1:])[found, selected]
        tested += len(pending)*k
        pending = pending[~found]
    result['complete'] = torch.ones(n, device=target.device, dtype=torch.bool)
    result['complete'][pending] = False
    for name, key in (('_initial_pose_selected_quat_base', 'quat'), ('_initial_pose_hand_targets', 'hand'),
                      ('_initial_pose_hand_drive', 'drive'), ('_initial_pose_rpy', 'rpy')):
        if not hasattr(env, name):
            setattr(env, name, target.new_zeros(env.num_envs, result[key].shape[-1]))
        getattr(env, name)[ids[result['complete']]] = result[key][result['complete']]
    joints = env.scene['robot'].data.default_joint_pos[ids].clone()
    joints[:, env._goal_reset_arm_ids], joints[:, sampler.hand_ids] = result['angles'], result['hand']
    low, high = model.boxes(joints, base_local, rotation)
    hand_low, hand_high = low[:, model.hand_boxes].amin(1), high[:, model.hand_boxes].amax(1)
    arm_low, arm_high = low[:, ~model.hand_boxes], high[:, ~model.hand_boxes]
    obstacle_bounds = env._revision_bounds_t[ids]
    bottom = (env._refactor_spawn_z[ids]+obstacle_bounds[..., 0, 2]).amin(-1)
    top = (env._refactor_spawn_z[ids]+obstacle_bounds[..., 1, 2]).amax(-1)
    reservation = dict(eef=result['pose'][:, :2], hand_center=(hand_low[:, :2]+hand_high[:, :2])/2,
        hand_half=(hand_high[:, :2]-hand_low[:, :2])/2,
        robot_low=arm_low[..., :2], robot_high=arm_high[..., :2],
        robot_enabled=(arm_high[..., 2]+.003 >= bottom[:, None]) & (arm_low[..., 2]-.003 <= top[:, None]))
    result['tested'] = tested
    if getattr(getattr(env, 'cfg', None), 'reset_recovery_enabled', False):
        result['collision_low'], result['collision_high'] = low, high
    return result, reservation


def select_reusable_hand_start(env, ids, target, goal, default_local, base_pos, base_quat,
                               shelf_pos, shelf_quat, default_quat, params, outside):
    """Revalidate a certified pose against NEW commands; periodically draw fresh IK.

    Separate inside/outside entries retain the requested mixture. No physics,
    path clearance or posture limit is relaxed to reuse a proposal.
    """
    cache = getattr(env, '_certified_hand_pose_bank', None)
    n, device = len(ids), env.device
    category = outside.long()*2
    reuse = torch.zeros(n, dtype=torch.bool, device=device)
    if cache is not None:
        choices = category[:, None]+torch.arange(2, device=device)
        candidate_ids = ids[:, None].expand(-1, 2)
        eligible = cache['valid'][candidate_ids, choices] & (cache['age'][candidate_ids, choices] < 8)
        p = cache['pose']
        if params.get('outside_reference', False):
            eligible &= (~outside[:, None] | reference_outside_valid(
                p['pose'][candidate_ids, choices], target, goal, params))
        low = p['collision_low'][candidate_ids, choices].flatten(0, 1)
        high = p['collision_high'][candidate_ids, choices].flatten(0, 1)
        model = env._initial_pose_collision
        bounds = env._revision_bounds_t[ids, 0].repeat_interleave(2, 0)
        offset = bounds.mean(-2)
        offset = torch.stack((offset[:, 1], -offset[:, 0], offset[:, 2]), -1)
        center = target.repeat_interleave(2, 0)+offset
        half = ((bounds[:, 1]-bounds[:, 0])/2)[:, [1, 0, 2]]
        clear = model.clear_boxes(low, high, (center-half)[:, None], (center+half)[:, None],
                                     torch.ones(n*2, 1, dtype=torch.bool, device=device))
        goal2 = goal.repeat_interleave(2, 0)+offset[:, :2]
        clear &= model.lane_clear(low, high, center[:, :2], goal2, half[:, :2].norm(dim=-1))
        hand_low = low[:, model.hand_boxes].amin(1)
        hand_high = high[:, model.hand_boxes].amax(1)
        clear &= swept_hand_shelf_clear(hand_low, hand_high,
                    p['pose'][candidate_ids, choices].flatten(0, 1),
                    center[:, :2], goal2, model.shelf_low, model.shelf_high)
        if params.get('opposite_push_side', False):
            clear &= opposite_push_side_clearance(hand_low, hand_high, center, half, goal2) >= .003
        eligible &= clear.view(n, 2)
        reuse = eligible.any(-1) & (torch.rand(n, device=device, generator=env._goal_reset_rng) >= .10)
        replacement = torch.where(cache['valid'][candidate_ids, choices],
                                     cache['age'][candidate_ids, choices], 100).argmax(-1)
        selection = torch.where(eligible.any(-1), eligible.long().argmax(-1), replacement)
        category = choices.gather(1, selection[:, None]).squeeze(-1)
    fresh = (~reuse).nonzero().flatten()
    if cache is None:
        pose, reservation = select_hand_start(env, ids, target, goal, default_local,
            base_pos, base_quat, shelf_pos, shelf_quat, default_quat, params, outside)
        with torch.inference_mode(False):
            cache = dict(valid=torch.zeros(env.num_envs, 4, dtype=torch.bool, device=device),
                age=torch.zeros(env.num_envs, 4, dtype=torch.long, device=device),
                pose={key: v.new_zeros(env.num_envs, 4, *v.shape[1:])
                      for key, v in pose.items() if torch.is_tensor(v)},
                reservation={key: v.new_zeros(env.num_envs, 4, *v.shape[1:])
                             for key, v in reservation.items()})
        env._certified_hand_pose_bank = cache
        # Certify both mixture categories in a single large startup batch.
        # Otherwise the first small resets pay fresh IK whenever category flips.
        for entry in (category+1, 2-category, 3-category):
            other, other_reservation = select_hand_start(env, ids, target, goal, default_local,
                base_pos, base_quat, shelf_pos, shelf_quat, default_quat, params, entry >= 2)
            good = other['complete'].nonzero().flatten()
            for key, value in cache['pose'].items():
                value[ids[good], entry[good]] = other[key][good]
            for key, value in cache['reservation'].items():
                value[ids[good], entry[good]] = other_reservation[key][good]
            cache['valid'][ids[good], entry[good]] = True
            pose['tested'] += other['tested']
    else:
        pose = {key: value[ids, category].clone() for key, value in cache['pose'].items()}
        reservation = {key: value[ids, category].clone() for key, value in cache['reservation'].items()}
        pose['tested'] = 0
        if len(fresh):
            values = (target, goal, default_local, base_pos, base_quat, shelf_pos, shelf_quat, default_quat)
            new_pose, new_reservation = select_hand_start(env, ids[fresh],
                *(v[fresh] for v in values), params, outside[fresh])
            for key, value in new_pose.items():
                if torch.is_tensor(value):
                    pose[key][fresh] = value
            pose['tested'] = new_pose['tested']
            for key, value in new_reservation.items():
                reservation[key][fresh] = value
    ready = fresh[pose['complete'][fresh]]
    for key, value in cache['pose'].items():
        value[ids[ready], category[ready]] = pose[key][ready]
    for key, value in cache['reservation'].items():
        value[ids[ready], category[ready]] = reservation[key][ready]
    cache['valid'][ids[ready], category[ready]] = True
    cache['age'][ids[reuse], category[reuse]] += 1
    cache['age'][ids[ready], category[ready]] = 0
    for name, key in (('_initial_pose_selected_quat_base', 'quat'), ('_initial_pose_hand_targets', 'hand'),
                      ('_initial_pose_hand_drive', 'drive'), ('_initial_pose_rpy', 'rpy')):
        complete = pose['complete']
        getattr(env, name)[ids[complete]] = pose[key][complete]
    pose['reused'] = int(reuse.sum())
    return pose, reservation


@torch.no_grad()
def sample_hand_aware_scene(env, ids, default_local, base_pos, base_quat, shelf_pos,
                            shelf_quat, default_quat, params, command_params):
    if getattr(getattr(env, 'cfg', None), 'prefetch_reset_scenes', False):
        from .prof_revision_scene_queue import take_prefetched_scene
        return take_prefetched_scene(env, ids, _sample_hand_aware_scene,
            default_local, base_pos, base_quat, shelf_pos, shelf_quat, default_quat, params, command_params)
    return _sample_hand_aware_scene(env, ids, default_local, base_pos, base_quat,
        shelf_pos, shelf_quat, default_quat, params, command_params)


@torch.no_grad()
def _sample_hand_aware_scene(env, ids, default_local, base_pos, base_quat, shelf_pos,
                            shelf_quat, default_quat, params, command_params):
    """Joint hand/clutter search; preserve population and obstacle yaw.

    Four hand proposals share each command. Only still-infeasible rows redraw
    target/goal within the SAME configured domains, at most 31 times. Full
    hand transit plus long goals can otherwise leave no six-body solution.
    """
    layout, rng = env._fast_layout, env._revision_layout_rng
    n, device = len(ids), default_local.device
    target, goal = layout.sample_commands(ids, rng, **command_params)
    requested = torch.randint(0, 7, (n,), device=device, generator=rng)
    selected = torch.rand((n, 16), device=device, generator=rng).argsort(-1)[:, :6]+1
    draws = torch.rand((n, 6, 4), device=device, generator=rng)
    plan = target, goal, requested, selected, draws
    outside = torch.rand(n, device=device, generator=env._goal_reset_rng) < params['outside_fraction']
    target3 = torch.cat((target, layout.spawn_z[ids, 0, None]), -1)
    pending = torch.arange(n, device=device)
    local = default_local.new_zeros(n, 17, 3)
    yaw = default_local.new_zeros(n, 17)
    active = torch.zeros((n, 17), device=device, dtype=torch.bool)
    desired, angles = torch.zeros_like(default_local), default_local.new_zeros(n, 6)
    pe, re, condition = (default_local.new_zeros(n) for _ in range(3))
    refined = torch.zeros(n, device=device, dtype=torch.bool)
    attempts = candidates = command_resamples = 0
    finest, rank_retries = layout.cell_size, 0
    reservation_all = None
    layout_rng_before = rng.get_state().clone()
    pose_rng_before = env._initial_pose_rng.get_state().clone() if hasattr(env, '_initial_pose_rng') else None
    initial_plan = tuple(value.clone() for value in plan)
    previous_budget = getattr(layout, 'refinement_budget', None)
    recover = getattr(getattr(env, 'cfg', None), 'reset_recovery_enabled', False)
    cache = getattr(env, '_certified_hand_scene_cache', None) if recover else None
    recovered = pose_reused = exterior_fallbacks = 0
    exterior_trial_pending = torch.zeros(n, device=device, dtype=torch.bool)
    try:
        for attempt in range(128):
            if (recover and cache is not None
                    and attempt >= env.cfg.reset_scene_round_budget):
                take = cache['valid'][ids[pending]]
                if params.get('opposite_push_side', False):
                    take &= ~exterior_trial_pending[pending]
                    rows = ids[pending]
                    bounds = layout.bounds[rows, 0]
                    offset = bounds.mean(-2)
                    offset = torch.stack((offset[:, 1], -offset[:, 0], offset[:, 2]), -1)
                    center = torch.cat((cache['target'][rows], layout.spawn_z[rows, 0, None]), -1)+offset
                    half = ((bounds[:, 1]-bounds[:, 0])/2)[:, [1, 0, 2]]
                    hand_center = cache['reservation']['hand_center'][rows]
                    hand_half = cache['reservation']['hand_half'][rows]
                    take &= opposite_push_side_clearance(hand_center-hand_half, hand_center+hand_half,
                        center, half, cache['goal'][rows]+offset[:, :2]) >= .003
                found = pending[take]
                if len(found):
                    actual_ids = ids[found]
                    for key, output in (('local', local), ('yaw', yaw), ('active', active),
                            ('desired', desired), ('angles', angles), ('pe', pe), ('re', re),
                            ('condition', condition), ('target', target), ('goal', goal),
                            ('requested', requested), ('outside', outside)):
                        output[found] = cache[key][actual_ids]
                    if reservation_all is None:
                        reservation_all = {key: v.new_zeros(n, *v.shape[1:])
                                           for key, v in cache['reservation'].items()}
                    for key, output in reservation_all.items():
                        output[found] = cache['reservation'][key][actual_ids]
                    for key in cache['posture']:
                        getattr(env, key)[actual_ids] = cache['posture'][key][actual_ids]
                    recovered += len(found)
                    pending = pending[~take]
                if not len(pending):
                    break
            select_pose = select_reusable_hand_start if recover else select_hand_start
            pose, reservation = select_pose(env, ids[pending], target3[pending], goal[pending],
                default_local[pending], base_pos[pending], base_quat[pending], shelf_pos[pending],
                shelf_quat[pending], default_quat[pending], params, outside[pending])
            exterior_trial_pending[pending] = False
            candidates += pose['tested']
            pose_reused += pose.get('reused', 0)
            ready = pose['complete'].nonzero().flatten()
            complete = torch.zeros(len(pending), device=device, dtype=torch.bool)
            if len(ready):
                layout.hand_reservation = {key: value[ready] for key, value in reservation.items()}
                # Try another hand before spending the full fine-grid budget.
                layout.refinement_budget = 8 if attempt < 127 else 256
                placed = layout.sample(ids[pending[ready]], rng,
                    plan=tuple(v[pending[ready]] for v in plan), return_complete=True)
                roots, rotations, mask, _, _, packed = placed
                if recover and hasattr(env, '_certified_hand_pose_bank'):
                    blocked = pending[ready[~packed]]
                    # Do not replay the same un-packable hand on every round.
                    for entry in (0, 1):
                        env._certified_hand_pose_bank['valid'][ids[blocked], outside[blocked].long()*2+entry] = False
                complete[ready] = packed
                refined[pending[ready]] |= layout.last_refined_rows
                attempts += layout.last_refined_attempts
                finest, rank_retries = min(finest, layout.last_refined_cell_size), max(rank_retries, layout.last_retries)
                found = pending[ready[packed]]
                local[found], yaw[found], active[found] = roots[packed], rotations[packed], mask[packed]
                for output, key in ((desired, 'pose'), (angles, 'angles'), (pe, 'pe'), (re, 're'), (condition, 'condition')):
                    output[found] = pose[key][ready[packed]]
            if reservation_all is None:
                reservation_all = {k: v.new_zeros(n, *v.shape[1:]) for k, v in reservation.items()}
            for key, value in reservation.items():
                reservation_all[key][pending[complete]] = value[complete]
            pending = pending[~complete]
            if not len(pending):
                break
            if params.get('opposite_push_side', False):
                # Try the SAME target/goal/counts outside before changing any
                # commands or recovering an older certified scene.
                fallback = pending[~outside[pending]]
                outside[fallback] = True
                exterior_trial_pending[fallback] = True
                exterior_fallbacks += len(fallback)
            if (attempt+1) % 4 == 0 and attempt < 127:
                # Conditioning the three-point arrangement on feasibility is
                # necessary; count/IDs/radii/yaw are never silently reduced.
                new_target, new_goal = layout.sample_commands(ids[pending], rng, **command_params)
                target[pending], goal[pending] = new_target, new_goal
                target3[pending, :2] = new_target
                command_resamples += len(pending)
        if len(pending):
            raise RuntimeError('Hand-aware obstacle packing budget exhausted: '+str(ids[pending].tolist()))
    except RuntimeError as error:
        from pathlib import Path
        from time import time_ns
        path = Path(layout.failure_directory or 'outputs/circle_layout_failures')/f'hand_scene_failure_{time_ns()}.pt'
        collision = getattr(env, '_initial_pose_collision', None)
        payload = dict(env_ids=ids, pending=pending, plan=plan, initial_plan=initial_plan, outside=outside,
            bounds=layout.bounds[ids], spawn_z=layout.spawn_z[ids], params=params,
            command_params=command_params, layout_rng_before=layout_rng_before,
            layout_rng_after=rng.get_state(), pose_rng_after=getattr(env, '_initial_pose_rng', rng).get_state(),
            pose_rng_before=pose_rng_before, reservation=layout.hand_reservation, message=str(error),
            default_local=default_local, base_pos=base_pos, base_quat=base_quat,
            shelf_pos=shelf_pos, shelf_quat=shelf_quat, default_quat=default_quat,
            pose=locals().get('pose'), model=None if collision is None else {
                key: getattr(collision, key) for key in ('paths', 'frames', 'center', 'half',
                    'links', 'hand_boxes', 'shelf_low', 'shelf_high')})
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(payload, path)
        except OSError as dump_error:
            raise RuntimeError(str(error)+f'; replay_dump_error={dump_error}') from error
        raise RuntimeError(str(error)+f'; replay_dump={path}') from error
    finally:
        layout.hand_reservation = None
        if previous_budget is not None:
            layout.refinement_budget = previous_budget
        elif hasattr(layout, 'refinement_budget'):
            del layout.refinement_budget
    if not hasattr(env, '_hand_spawn_reservation'):
        env._hand_spawn_reservation = {key: v.new_zeros(env.num_envs, *v.shape[1:]) for key, v in reservation_all.items()}
        env._hand_spawn_outside = torch.zeros(env.num_envs, device=device, dtype=torch.bool)
    for key, value in reservation_all.items():
        env._hand_spawn_reservation[key][ids] = value
    env._hand_spawn_outside[ids] = outside
    layout.last_fallback_count, layout.last_refined_attempts = int(refined.sum()), attempts
    layout.last_refined_cell_size, layout.last_retries = finest, rank_retries
    env._initial_pose_metrics = {'Reset/pose_candidates': candidates/n,
        'Reset/hand_scene_rounds': attempt+1., 'Reset/hand_outside_fraction': outside.float().mean(),
        'Reset/initial_condition_max': condition.max(), 'Reset/ik_attempts': candidates/n,
        'Reset/hand_command_resamples': command_resamples/n}
    if params.get('opposite_push_side', False):
        env._initial_pose_metrics['Reset/hand_exterior_fallback_fraction'] = exterior_fallbacks/n
    if recover:
        values = dict(local=local, yaw=yaw, active=active, desired=desired, angles=angles,
            pe=pe, re=re, condition=condition, target=target, goal=goal,
            requested=requested, outside=outside)
        posture = ('_initial_pose_selected_quat_base', '_initial_pose_hand_targets',
                   '_initial_pose_hand_drive', '_initial_pose_rpy')
        if cache is None:
            with torch.inference_mode(False):
                cache = {key: v.new_zeros(env.num_envs, *v.shape[1:]) for key, v in values.items()}
                cache['valid'] = torch.zeros(env.num_envs, dtype=torch.bool, device=device)
                cache['reservation'] = {key: v.new_zeros(env.num_envs, *v.shape[1:])
                                        for key, v in reservation_all.items()}
                cache['posture'] = {key: torch.zeros_like(getattr(env, key)) for key in posture}
            env._certified_hand_scene_cache = cache
        for key, value in values.items():
            cache[key][ids] = value
        for key, value in reservation_all.items():
            cache['reservation'][key][ids] = value
        for key in posture:
            cache['posture'][key][ids] = getattr(env, key)[ids]
        cache['valid'][ids] = True
        env._initial_pose_metrics['Reset/certified_scene_reuse_fraction'] = recovered/n
        env._initial_pose_metrics['Reset/hand_pose_reuse_fraction'] = pose_reused/n
    return local, yaw, active, goal-target, requested, desired, angles, pe, re


class RobotCollisionModel:
    """Cache USD joint frames and every enabled link collision box once.

    FK uses reset finger defaults and candidate arm joints. Rotated collision
    boxes are enclosed by shelf-frame AABBs: overlap rejects conservatively.
    """
    def __init__(self, env):
        from pxr import Usd, UsdPhysics
        from isaaclab.sim.utils import get_current_stage
        from .stabilize_sweep_geometry import collision_bounds
        stage = get_current_stage()
        path = env.scene.env_prim_paths[0] + '/Robot'
        robot = env.scene['robot']
        device = env.device
        def tensor(v):
            return torch.tensor(v, device=device, dtype=torch.float32)
        def rotation(q):
            return tensor((float(q.GetReal()), *map(float, q.GetImaginary())))
        pending = []
        for prim in Usd.PrimRange(stage.GetPrimAtPath(path)):
            if not prim.IsA(UsdPhysics.Joint):
                continue
            joint = UsdPhysics.Joint(prim)
            a, b = joint.GetBody0Rel().GetTargets(), joint.GetBody1Rel().GetTargets()
            if len(a) != 1 or len(b) != 1:
                continue
            axis = None
            if prim.IsA(UsdPhysics.RevoluteJoint):
                axis = 'XYZ'.index(UsdPhysics.RevoluteJoint(prim).GetAxisAttr().Get())
            elif not prim.IsA(UsdPhysics.FixedJoint):
                raise ValueError('Unsupported reset collision joint: ' + str(prim.GetPath()))
            name = prim.GetName()
            index = robot.joint_names.index(name) if axis is not None else None
            pending.append((str(a[0]), str(b[0]), tensor(tuple(joint.GetLocalPos0Attr().Get())),
                            rotation(joint.GetLocalRot0Attr().Get()), tensor(tuple(joint.GetLocalPos1Attr().Get())),
                            rotation(joint.GetLocalRot1Attr().Get()), axis, index))
        self.paths = [path+'/base_link']
        self.frames = []
        while pending:
            ready = [j for j in pending if j[0] in self.paths]
            if not ready:
                raise ValueError('Disconnected robot collision FK tree')
            for a, b, *frame in ready:
                if b in self.paths:
                    raise ValueError('Robot collision FK tree has duplicate child')
                self.frames.append((self.paths.index(a), *frame))
                self.paths.append(b)
            ready_children = {j[1] for j in ready}
            pending = [j for j in pending if j[1] not in ready_children]
        boxes, links = [], []
        for index, link in enumerate(self.paths):
            for low, high in collision_bounds(stage, link, link):
                boxes.append((low, high)); links.append(index)
        if not boxes:
            raise ValueError('Robot collision geometry is empty')
        bounds = tensor(boxes)
        self.center = bounds.mean(1)
        self.half = (bounds[:, 1]-bounds[:, 0])/2
        self.links = torch.tensor(links, device=device)
        self.hand_boxes = torch.tensor([('/axia80_link' in self.paths[i]
                                        or '/inspire_' in self.paths[i]) for i in links], device=device)
        shelf = tensor(collision_bounds(stage, env.scene.env_prim_paths[0]+'/Shelf',
                                        env.scene.env_prim_paths[0]+'/Shelf'))
        self.shelf_low, self.shelf_high = shelf[:, 0], shelf[:, 1]
        self._batch_fk = None
        if getattr(env.cfg, 'fast_initial_collision_fk', False):
            from .prof_revision_collision_fk import CollisionFK
            self._batch_fk = CollisionFK(self.frames, device)

    def link_poses(self, joints, base_pos, base_quat):
        if joints.is_cuda and getattr(self, '_batch_fk', None) is not None:
            return self._batch_fk.forward(joints, base_pos, base_quat)
        pos, rot = [base_pos], [base_quat]
        for parent, p0, q0, p1, q1, axis, column in self.frames:
            p = pos[parent] + quat_apply(rot[parent], p0.expand_as(pos[parent]))
            q = quat_mul(rot[parent], q0.expand_as(rot[parent]))
            if axis is not None:
                angle = joints[:, column]/2
                motion = torch.zeros_like(q)
                motion[:, 0], motion[:, axis+1] = angle.cos(), angle.sin()
                q = quat_mul(q, motion)
            q = quat_mul(q, quat_conjugate(q1).expand_as(q))
            p = p - quat_apply(q, p1.expand_as(p))
            pos.append(p); rot.append(q)
        return torch.stack(pos, 1), torch.stack(rot, 1)

    def boxes(self, joints, base_pos, base_quat):
        if joints.is_cuda and getattr(self, '_batch_fk', None) is not None:
            return self._batch_fk.boxes(joints, base_pos, base_quat, self.links, self.center, self.half)
        p, q = self.link_poses(joints, base_pos, base_quat)
        q = q[:, self.links]
        center = p[:, self.links] + quat_apply(q, self.center.expand(len(joints), -1, -1))
        # Rotation matrix absolute values via transformed unit axes.
        extents = torch.zeros_like(center)
        for axis in range(3):
            direction = torch.zeros_like(center); direction[..., axis] = self.half[:, axis]
            extents += quat_apply(q, direction).abs()
        return center-extents, center+extents

    def clear(self, joints, base_pos, base_quat, object_low, object_high, active, margin=.003):
        low, high = self.boxes(joints, base_pos, base_quat)
        return self.clear_boxes(low, high, object_low, object_high, active, margin)

    def clear_boxes(self, low, high, object_low, object_high, active, margin=.003):
        object_overlap = ((high[:, :, None]+margin > object_low[:, None])
                          & (low[:, :, None]-margin < object_high[:, None])).all(-1)
        shelf_overlap = ((high[:, :, None]+margin > self.shelf_low)
                         & (low[:, :, None]-margin < self.shelf_high)).all(-1)
        return ~((object_overlap & active[:, None]).any(dim=(1, 2)) | shelf_overlap.any(dim=(1, 2)))

    def lane_clear(self, low, high, start, goal, target_radius):
        center = ((low+high)/2)[:, self.hand_boxes, :2]
        radius = ((high-low)/2)[:, self.hand_boxes, :2].norm(dim=-1)
        return (segment_distance(center, start, goal) >= target_radius[:, None]+radius+.003).all(-1)


@torch.no_grad()
def select_initial_pose(env, ids, local, yaw, active, sweep_local, default_local,
                        desired_local, base_pos, base_quat, shelf_pos, shelf_quat,
                        default_quat, ik_params):
    """Batched Warp selection with bounded recovery; preserve layout/RNG."""
    from .wrench_refactor_ik import sample_initial_eef
    if not hasattr(env, '_initial_pose_collision'):
        env._initial_pose_collision = RobotCollisionModel(env)
        env._initial_pose_rng = torch.Generator(device=env.device).manual_seed(int(env.cfg.seed or 0)+4319)
    rng = env._initial_pose_rng
    n = len(ids)
    model = env._initial_pose_collision
    randomized = 'orientation_bounds_deg' in ik_params
    rng_before = rng.get_state() if randomized else None
    if randomized and not hasattr(env, '_initial_hand_randomizer'):
        env._initial_hand_randomizer = InitialHandRandomizer(env, model)
    sampler = env._initial_hand_randomizer if randomized else None
    rejected = [0., 0., 0., 0.]
    tested = 0
    def posture(quat, base, shelf):
        nonlocal tested
        result = sampler.sample(quat, base, shelf, rng, ik_params)
        tested += len(quat)
        rejected[0] += (~result[-2]).sum()
        rejected[1] += (~result[-1]).sum()
        return result
    bounded = ik_params['initial_pose_mode'] == 'shelf_area_v1'
    # Separate generator leaves the parent's layout and IK draws untouched.
    legacy = sample_initial_eef(local[:, 0], sweep_local, default_local, rng,
        ik_params['front_clearance'], ik_params['lateral_offset'], ik_params['height_jitter'])
    bounds = env._revision_bounds_t[ids]
    offsets = bounds.mean(-2)
    rotations = torch.zeros((*yaw.shape, 4), device=env.device)
    rotations[..., 0], rotations[..., 3] = (yaw/2).cos(), (yaw/2).sin()
    centers = local + quat_apply(rotations, offsets)
    half = (bounds[..., 1, :]-bounds[..., 0, :])/2
    object_half = half.clone()
    object_half[..., 0] = yaw.cos().abs()*half[..., 0]+yaw.sin().abs()*half[..., 1]
    object_half[..., 1] = yaw.sin().abs()*half[..., 0]+yaw.cos().abs()*half[..., 1]
    start, goal = centers[:, 0, :2], centers[:, 0, :2]+sweep_local[:, :2]
    base_local = quat_apply_inverse(shelf_quat, base_pos-shelf_pos)
    # Exclude the target sweep plus the open hand's conservative 10cm radius.
    lane = half[:, 0, :2].norm(dim=-1)+.10
    if bounded:
        xy, allowed = shelf_candidates(start, goal, lane, rng, ik_params['initial_x_bounds'],
                                       ik_params['front_y_bounds'], count=24)
    else:
        xy, allowed = front_candidates(start, goal, base_local[:, 0], lane, rng,
                                       count=24, y_bounds=ik_params['front_y_bounds'])
    # Rank randomly sampled safe lane candidates, solve only four of them.
    order = allowed.float().argsort(dim=-1, descending=True, stable=True)[:, :4]
    front = desired_local[:, None].expand(-1, 4, -1).clone()
    front[..., :2] = xy.gather(1, order[..., None].expand(-1, -1, 2))
    allowed = allowed.gather(1, order)
    candidates = torch.cat((desired_local[:, None], legacy[:, None], front), 1)
    if bounded:
        lower = candidates.new_tensor([ik_params['initial_x_bounds'][0]+.001, ik_params['front_y_bounds'][0]+.001])
        upper = candidates.new_tensor([ik_params['initial_x_bounds'][1]-.001, ik_params['front_y_bounds'][1]-.001])
        candidates[..., :2] = candidates[..., :2].clamp(lower, upper)
    k = candidates.shape[1]
    def repeat(t):
        return t[:, None].expand(-1, k, *t.shape[1:]).reshape(n*k, *t.shape[1:]).contiguous()
    world = shelf_pos[:, None]+quat_apply(shelf_quat[:, None].expand(-1, k, -1), candidates)
    desired_base = quat_apply_inverse(repeat(base_quat), world.reshape(-1, 3)-repeat(base_pos))
    target_quat = repeat(default_quat)
    if randomized:
        target_quat, hand, drive, rpy, tilt_ok, self_ok = posture(target_quat, repeat(base_quat), repeat(shelf_quat))
    angles, valid, pe, re = env._fast_ik.solve(desired_base, target_quat,
                                             repeat(env._fast_initial[ids]), repeat(env._fast_limits[ids]))
    # FK/collision checks in the shelf frame, including all arm/hand links.
    joints = repeat(env.scene['robot'].data.default_joint_pos[ids]).clone()
    joints[:, env._goal_reset_arm_ids] = angles
    if randomized:
        joints[:, sampler.hand_ids] = hand
        rejected[2] += (~valid).sum()
        valid &= tilt_ok & self_ok
    rotation_local = quat_mul(quat_conjugate(shelf_quat), base_quat)
    low, high = model.boxes(joints, repeat(base_local), repeat(rotation_local))
    clear = model.clear_boxes(low, high, repeat(centers-object_half), repeat(centers+object_half), repeat(active))
    lane_clear = model.lane_clear(low, high, repeat(start), repeat(goal), repeat(half[:, 0, :2].norm(dim=-1)))
    valid = (valid & clear & lane_clear).view(n, k)
    if randomized:
        rejected[3] += (~(clear & lane_clear)).sum()
    valid[:, 2:] &= allowed
    missing = (~valid.any(-1)).nonzero().flatten()
    grid_rows = grid_candidates = grid_batches = 0
    grid_selected = torch.zeros(n, device=env.device, dtype=torch.bool) if bounded else None
    if len(missing):
        # A rare conservative-box rejection must not trigger scene resampling.
        # Check the eight corners of the ORIGINAL outside IK interval, once.
        corners = candidates.new_tensor([(x, y, z) for x in (0., 1.)
                                        for y in (0., 1.) for z in (-1., 1.)])
        fallback = default_local[missing, None].expand(-1, 8, -1).clone()
        front, lateral = ik_params['front_clearance'], ik_params['lateral_offset']
        side = torch.where(sweep_local[missing, 1] <= 0, 1., -1.)
        fallback[..., 0] = .20+front[0]+corners[:, 0]*(front[1]-front[0])
        fallback[..., 1] = local[missing, 0, 1, None]+side[:, None]*(lateral[0]+corners[:, 1]*(lateral[1]-lateral[0]))
        fallback[..., 2] += corners[:, 2]*ik_params['height_jitter']
        if bounded:
            fallback[..., :2] = fallback[..., :2].clamp(lower, upper)
        def extra(t):
            return t[missing, None].expand(-1, 8, *t.shape[1:]).reshape(len(missing)*8, *t.shape[1:]).contiguous()
        target_world = extra(shelf_pos)+quat_apply(extra(shelf_quat), fallback.flatten(0, 1))
        target_base = quat_apply_inverse(extra(base_quat), target_world-extra(base_pos))
        fq = extra(default_quat)
        if randomized:
            fq, fhand, fdrive, frpy, ftilt, fself = posture(fq, extra(base_quat), extra(shelf_quat))
        fa, fv, fp, fr = env._fast_ik.solve(target_base, fq,
                                           extra(env._fast_initial[ids]), extra(env._fast_limits[ids]))
        fj = extra(env.scene['robot'].data.default_joint_pos[ids]).clone()
        fj[:, env._goal_reset_arm_ids] = fa
        if randomized:
            fj[:, sampler.hand_ids] = fhand
            rejected[2] += (~fv).sum()
            fv &= ftilt & fself
        fl, fh = model.boxes(fj, extra(base_local), extra(rotation_local))
        fclear = model.clear_boxes(fl, fh, extra(centers-object_half), extra(centers+object_half), extra(active))
        fclear &= model.lane_clear(fl, fh, extra(start), extra(goal), extra(half[:, 0, :2].norm(dim=-1)))
        fv &= fclear
        if randomized:
            rejected[3] += (~fclear).sum()
        fv = fv.view(-1, 8)
        pending = (~fv.any(-1)).nonzero().flatten()
        if bounded and len(pending):
            # The legacy corners all lie on ONE side of the target. A narrow
            # window can block that whole interval while the other side is free.
            # Only exhausted rows scan both sides, across the unchanged window
            # and height interval. Three batches of 81 cap work and memory; no
            # scene redraw, tolerance relaxation, or physics step is involved.
            grid_rows = len(pending)
            grid = torch.cartesian_prod(
                torch.linspace(upper[0], lower[0], 9, device=env.device),
                torch.linspace(lower[1], upper[1], 9, device=env.device),
                candidates.new_tensor([-1., 0., 1.])*ik_params['height_jitter'])
            for chunk in grid.split(81):
                if not len(pending):
                    break
                rows = missing[pending]
                count = len(chunk)
                grid_candidates += len(rows)*count
                grid_batches += len(rows)
                def expand(t):
                    return t[rows, None].expand(-1, count, *t.shape[1:]).reshape(
                        len(rows)*count, *t.shape[1:]).contiguous()
                poses = chunk[None].expand(len(rows), -1, -1).clone()
                poses[..., 2] += default_local[rows, 2, None]
                world = expand(shelf_pos)+quat_apply(expand(shelf_quat), poses.flatten(0, 1))
                target = quat_apply_inverse(expand(base_quat), world-expand(base_pos))
                gq = expand(default_quat)
                if randomized:
                    gq, ghand, gdrive, grpy, gtilt, gself = posture(gq, expand(base_quat), expand(shelf_quat))
                ga, gv, gp, gr = env._fast_ik.solve(target, gq,
                    expand(env._fast_initial[ids]), expand(env._fast_limits[ids]))
                gj = expand(env.scene['robot'].data.default_joint_pos[ids]).clone()
                gj[:, env._goal_reset_arm_ids] = ga
                if randomized:
                    gj[:, sampler.hand_ids] = ghand
                    rejected[2] += (~gv).sum()
                    gv &= gtilt & gself
                gl, gh = model.boxes(gj, expand(base_local), expand(rotation_local))
                gclear = model.clear_boxes(gl, gh, expand(centers-object_half),
                                          expand(centers+object_half), expand(active))
                gclear &= model.lane_clear(gl, gh, expand(start), expand(goal),
                                          expand(half[:, 0, :2].norm(dim=-1)))
                gv &= gclear
                if randomized:
                    rejected[3] += (~gclear).sum()
                gv = gv.view(-1, count)
                found = gv.any(-1)
                first = gv.long().argmax(-1)[found]
                solved = pending[found]
                fallback[solved, 0] = poses[found, first]
                fa.view(-1, 8, 6)[solved, 0] = ga.view(-1, count, 6)[found, first]
                fp.view(-1, 8)[solved, 0] = gp.view(-1, count)[found, first]
                fr.view(-1, 8)[solved, 0] = gr.view(-1, count)[found, first]
                if randomized:
                    for dest, src in ((fq, gq), (fhand, ghand), (fdrive, gdrive), (frpy, grpy)):
                        dest.view(len(missing), 8, -1)[solved, 0] = src.view(len(rows), count, -1)[found, first]
                fv[solved, 0] = True
                grid_selected[rows[found]] = True
                pending = pending[~found]
        if not bool(fv.any(-1).all()):
            if randomized:
                directory = getattr(getattr(env, 'cfg', None), 'log_dir', None)
                if directory:
                    from pathlib import Path
                    from time import time_ns
                    path = Path(directory)/f'initial_pose_failure_{time_ns()}.pt'
                    path.parent.mkdir(parents=True, exist_ok=True)
                    torch.save(dict(env_ids=ids, failed_env_ids=ids[missing[~fv.any(-1)]],
                        local=local, yaw=yaw, active=active, sweep_local=sweep_local,
                        default_local=default_local, desired_local=desired_local,
                        base_pos=base_pos, base_quat=base_quat, shelf_pos=shelf_pos,
                        shelf_quat=shelf_quat, default_quat=default_quat, ik_params=ik_params,
                        rng_before=rng_before, bounds=bounds,
                        model={name: getattr(model, name) for name in
                               ('paths', 'frames', 'center', 'half', 'links', 'hand_boxes', 'shelf_low', 'shelf_high')},
                        initial=env._fast_initial[ids], limits=env._fast_limits[ids],
                        default_joint_pos=env.scene['robot'].data.default_joint_pos[ids],
                        arm_ids=env._goal_reset_arm_ids), path)
            raise RuntimeError('Collision-free initial pose budget exhausted: '+str(ids[missing[~fv.any(-1)]].tolist()))
        index = fv.long().argmax(-1)
        rows = torch.arange(len(missing), device=env.device)
        candidates[missing, 0] = fallback[rows, index]
        angles.view(n, k, 6)[missing, 0] = fa.view(-1, 8, 6)[rows, index]
        pe.view(n, k)[missing, 0] = fp.view(-1, 8)[rows, index]
        re.view(n, k)[missing, 0] = fr.view(-1, 8)[rows, index]
        if randomized:
            for dest, src in ((target_quat, fq), (hand, fhand), (drive, fdrive), (rpy, frpy)):
                dest.view(n, k, -1)[missing, 0] = src.view(len(missing), 8, -1)[rows, index]
        valid[missing, 0] = True
    # Prefer the broad continuous domain. Original outside poses are fallback.
    priority = valid.float()+candidates.new_tensor([0., 0., 1., 1., 1., 1.])
    priority = torch.where(valid, priority, -1.)
    choice = priority.argmax(-1)
    if not bool(valid.any(-1).all()):
        raise RuntimeError('Collision-free initial pose budget exhausted: '+str(ids[~valid.any(-1)].tolist()))
    row = torch.arange(n, device=env.device)
    selected_red = inside_red_polygon(candidates[row, choice, :2], start, goal)
    selected_front = (choice >= 2) if not bounded else (choice >= 2) | grid_selected
    env._initial_pose_metrics = {'Reset/front_selected_fraction': selected_front.float().mean(),
                                'Reset/legacy_fallback_fraction': (~selected_front).float().mean(),
                                'Reset/red_selected_fraction': selected_red.float().mean(),
                                'Reset/pose_candidates': float(k)+(8.*len(missing)+grid_candidates)/n,
                                'Reset/ik_attempts': 1.+float(len(missing)+grid_batches)/n,
                                'Reset/pose_recovery_fraction': float(len(missing))/n,
                                'Reset/pose_collision_rejected_fraction': (~clear).float().mean()}
    if bounded:
        env._initial_pose_metrics['Reset/pose_grid_recovery_fraction'] = float(grid_rows)/n
    if not hasattr(env, '_initial_pose_red_selected'):
        env._initial_pose_red_selected = torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)
        env._initial_pose_front_selected = torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)
    env._initial_pose_red_selected[ids] = selected_red
    env._initial_pose_front_selected[ids] = selected_front
    if randomized:
        for name, source in (('_initial_pose_selected_quat_base', target_quat),
                             ('_initial_pose_hand_targets', hand),
                             ('_initial_pose_hand_drive', drive), ('_initial_pose_rpy', rpy)):
            if not hasattr(env, name):
                setattr(env, name, source.new_zeros(env.num_envs, source.shape[-1]))
            getattr(env, name)[ids] = source.view(n, k, -1)[row, choice]
        for reason, count in zip(('tilt', 'hand_self_collision', 'ik', 'external_or_lane'), rejected):
            env._initial_pose_metrics[f'Reset/{reason}_rejected_fraction'] = count/tested
    return (candidates[row, choice], angles.view(n, k, 6)[row, choice],
            pe.view(n, k)[row, choice], re.view(n, k)[row, choice])
