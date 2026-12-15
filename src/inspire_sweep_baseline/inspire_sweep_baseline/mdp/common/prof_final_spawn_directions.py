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
