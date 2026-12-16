"""Four angular sectors from the approved scene-init HTML, in shelf XY."""
import math
import torch


def negative_x_goal(target, goal):
    delta = goal[..., :2]-target[..., :2]
    # Include the ±165° boundaries, without a deadband around zero goal Y.
    return (delta[..., 0] < 0.) & (delta[..., 1].abs() <=
        -delta[..., 0]*math.tan(math.radians(15.))+1.e-7*delta.norm(dim=-1))


def lateral_goals(target, goal, pull_half_angle_deg):
    from .prof_final_goal_spawn_layout import is_pull_direction

    return ~(negative_x_goal(target, goal) | is_pull_direction(goal-target, pull_half_angle_deg))


def same_side_valid(eef, hand_low, hand_high, center, half, goal, limit):
    """Use the entire hand for separation and the EEF only for the curriculum range."""
    positive = goal[..., 1] > center[..., 1]
    gap = torch.where(positive, hand_low[..., 1]-center[..., 1]-half[..., 1],
                      center[..., 1]-half[..., 1]-hand_high[..., 1])
    delta = eef[..., 1]-center[..., 1]
    distance = torch.where(positive, delta, -delta)
    return (gap >= .003) & (distance > 0.) & (distance <= limit)


def direction_start_valid(eef, hand_low, hand_high, center, half, goal, same_limit=None):
    """−X: EEF X < S X, free Y; all other sectors: full-hand Y gap ≥3mm."""
    rear = negative_x_goal(center, goal)
    gap = torch.where(goal[..., 1] <= center[..., 1],
        hand_low[..., 1]-center[..., 1]-half[..., 1],
        center[..., 1]-half[..., 1]-hand_high[..., 1])
    valid = torch.where(rear, eef[..., 0] < center[..., 0], gap >= .003)
    if same_limit is not None:
        same = same_side_valid(eef, hand_low, hand_high, center, half, goal, same_limit)
        valid = torch.where(same_limit > 0, same, valid)
    return valid


class LateralStartRequests:
    """Per-reset state, indexed by original batch row even as pending subsets shrink."""

    def __init__(self, ids, probability, limit, half_angle):
        self.probability = probability
        self.limit = limit
        self.half_angle = half_angle
        self.requested = torch.zeros_like(ids, dtype=torch.bool)
        self.limits = torch.zeros_like(ids, dtype=torch.float32)

    def draw(self, rows, target, goal, generator):
        lateral = lateral_goals(target, goal, self.half_angle)
        self.requested[rows] = lateral & (torch.rand(len(rows), device=rows.device,
                                                     generator=generator) < self.probability)
        self.limits[rows] = self.requested[rows].float() * self.limit

    def fallback(self, pending, outside):
        """After two failed attempts, keep the same goal and try the opposite side."""
        retry = self.limits[pending] > 0
        retained = pending[retry]
        self.limits[retained] = 0.
        outside[retained] = False
        return pending[~retry]


DIRECTIONS = ('Right', 'Left', 'Pull', 'Push')
RIGHT, LEFT, PULL, PUSH = range(4)


def motion_direction(target, goal, half_angle=15.):
    from .prof_final_goal_spawn_layout import is_pull_direction

    delta = goal[..., :2]-target[..., :2]
    return torch.where(negative_x_goal(target, goal), PUSH,
        torch.where(is_pull_direction(delta, half_angle), PULL, (delta[..., 1] < 0).long()))


def motion_candidates(center, direction, rng, params, count):
    """Uniform envelope by XY area. Rejection after FK clips it to the actual hand."""
    x0, x1 = params['initial_x_bounds']
    x0, x1 = x0+.001, min(x1, .2)-.001
    a, b = params['outside_x_bounds']
    a, b = a+.001, b-.001
    y0, y1 = params['front_y_bounds']
    y0, y1 = y0+.001, y1-.001
    near, far = params['lateral_offset']
    interior, exterior = (x1-x0)*(y1-y0), (b-a)*2*(far-near)
    u, v, w = torch.rand((3, len(center), count), device=center.device, generator=rng).unbind()
    outside = (w < exterior/(interior+exterior)) & (direction[:, None] != PUSH)
    lateral = torch.where(v < .5, -near-(.5-v)*2*(far-near), near+(v-.5)*2*(far-near))
    x = torch.where(outside, a+u*(b-a), x0+u*(x1-x0))
    y = torch.where(outside, center[:, 1:2]+lateral, y0+v*(y1-y0))
    return torch.stack((x, y), -1), outside


def motion_coefficients(lateral, pull, push):
    """Clip each endpoint before interpolation. The last Y endpoint uses A directly."""
    initial = ((0., 0., 0.), (.005, 0., 0.), (.010, 0., 0.), (.020, 0., 0.))
    y_knots = initial + tuple((0., f, .020) for f in (.15, .30, .50, .75, 1.)) + (
        (.020, 1., .020), (.060, 1., .020), (0., 0., 0.))
    x_knots = initial + tuple((0., f, .020) for f in (.15, .25, .40, .55, .70, .80, .90, 1.))
    def row(phase, knots):
        i = min(int(phase), len(knots)-2)
        return (*knots[i], *knots[i+1], phase-i, i == len(knots)-2)
    return (row(lateral, y_knots), row(lateral, y_knots), row(pull, y_knots), row(push, x_knots))


def motion_boundary(eef, low, high, center, half, direction, palm_dot, outside, params, coefficients):
    """Test the actual full hand in shelf coordinates. Keep the middle strip traversable."""
    push = direction == PUSH
    sign = torch.where(direction == RIGHT, 1., -1.)
    hand = (low[:, :2]+high[:, :2])*.5
    extent = (high[:, :2]-low[:, :2])*.5 + half[:, :2]
    gap = (hand-center[:, :2]).abs()-extent
    radius = extent[:, 1]+.003
    b = torch.where(push, center[:, 0]-eef[:, 0], sign*(hand[:, 1]-center[:, 1])+radius)
    y0, y1 = params['front_y_bounds']
    room = torch.where(outside, params['lateral_offset'][1],
                       torch.where(sign > 0, y1-.001, -y0-.001)-sign*center[:, 1])
    maximum = torch.where(push, center[:, 0]-(params['initial_x_bounds'][0]+.001),
                          radius+sign*(hand[:, 1]-eef[:, 1])+room).clamp_min(0.)
    width = torch.where(push, maximum, 2*radius)
    a, f, floor, z, g, floor2, fraction, final = coefficients[direction].unbind(-1)
    left = torch.maximum(floor, a+f*width).minimum(maximum)
    right = torch.maximum(floor2, z+g*width).minimum(maximum)
    right = torch.where(final.bool(), maximum, right)
    limit = torch.lerp(left, right, fraction)
    middle = ~push & (b > 0.) & (b < width)
    region = (b > 0.).long() + ((b > 0.) & ~middle).long()
    clearance = torch.where(push, (gap[:, 0] >= .003) | (gap[:, 1] >= .010),
                            ~middle | (gap[:, 0] >= .010))
    palm_ok = (direction != PULL) | middle | torch.where(b <= 0., palm_dot > 0., palm_dot < 0.)
    valid = (b <= limit) & clearance & palm_ok & ~(push & outside)
    return valid, region, b, width, limit


class MotionSpawn:
    """Small device-side counters and immutable initial tags for each live episode."""

    proposal_fields = ('candidate_base', 'candidate_middle', 'candidate_opposite',
                       'ik_rejected', 'route_rejected', 'boundary_rejected', 'retry', 'occluded')

    def __init__(self, count, device):
        self.direction = torch.zeros(count, device=device, dtype=torch.long)
        self.region = torch.zeros_like(self.direction)
        self.geometry = torch.zeros((count, 4), device=device)  # b, W or A, L, palm dot
        self.proposals = torch.zeros((4, len(self.proposal_fields)), device=device, dtype=torch.long)
        self.phase = None

    def configure(self, env):
        phase = (env.lateral_spawn_phase, env.pull_spawn_phase, env.push_spawn_phase)
        if phase != self.phase:
            self.coefficients = self.geometry.new_tensor(motion_coefficients(*phase))
            self.phase = phase

    def record_candidates(self, direction, region, ik, route, boundary):
        flags = torch.stack((region == 0, region == 1, region == 2,
                             ~ik, ik & ~route, ik & route & ~boundary), -1)
        self.proposals[:, :6].index_add_(0, direction, flags.long())

    def record_retry(self, ids, occluded):
        self.proposals[:, 6:].index_add_(0, self.direction[ids],
            torch.stack((torch.ones_like(ids), occluded.long()), -1))
