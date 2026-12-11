"""Four angular sectors from the approved scene-init HTML, in shelf XY."""
import math
import torch


def negative_x_goal(target, goal):
    delta = goal[..., :2]-target[..., :2]
    # Include the ±165° boundaries, without a deadband around zero goal Y.
    return (delta[..., 0] < 0.) & (delta[..., 1].abs() <=
        -delta[..., 0]*math.tan(math.radians(15.))+1.e-7*delta.norm(dim=-1))


def direction_start_valid(eef, hand_low, hand_high, center, half, goal):
    """−X: EEF X < S X, free Y; all other sectors: full-hand Y gap ≥3mm."""
    rear = negative_x_goal(center, goal)
    gap = torch.where(goal[..., 1] <= center[..., 1],
        hand_low[..., 1]-center[..., 1]-half[..., 1],
        center[..., 1]-half[..., 1]-hand_high[..., 1])
    return torch.where(rear, eef[..., 0] < center[..., 0], gap >= .003)
