"""Use the episode's initial direction even if the object crosses its goal."""
import torch

from .prof_revision import finger_reaching, reaching


def direction_reaching(env, pull_scale):
    value = reaching(env)
    return torch.where(env._pull_episode, value * pull_scale, value)


def pull_finger_reaching(env):
    return finger_reaching(env) * env._pull_episode


def early_target_tilt(env, free_angle, fail_angle, early_free, early_full, fraction):
    """Replace the target component only. RewardManager applies the rate and dt."""
    from ..common.contact_sweep_clutter import all_object_tilt_angles

    angles = all_object_tilt_angles(env)
    cost = ((angles - free_angle) / (fail_angle - free_angle)).clamp(0., 1.).square()
    early = ((angles[:, 0] - early_free) / (early_full - early_free)).clamp(0., 1.).square()
    cost[:, 0] += env._tilt_profiles * fraction * (1. - cost[:, 0]) * early
    return torch.where(env._active_object_mask, cost, 0.).sum(dim=-1)


def increasing_tilt_rate(normal, up, relative_omega, free_rate, full_rate):
    """Derivative of acos(normal dot up), insensitive to yaw and axial spin."""
    axis = torch.linalg.cross(normal, up)
    speed = (axis * relative_omega).sum(-1) / axis.norm(dim=-1).clamp_min(1.e-6)
    return ((speed - free_rate) / (full_rate - free_rate)).clamp(0., 1.).square()


def target_tilt_rate(env, free_rate, full_rate):
    from isaaclab.utils.math import quat_apply

    objects = env.scene['object_collection'].data
    shelf = env.scene['shelf'].data
    z = torch.zeros_like(shelf.root_ang_vel_w)
    z[:, 2] = 1.
    cost = increasing_tilt_rate(
        quat_apply(shelf.root_quat_w, z), quat_apply(objects.object_link_quat_w[:, 0], z),
        objects.object_ang_vel_w[:, 0] - shelf.root_ang_vel_w, free_rate, full_rate)
    return torch.where(env._tilt_profiles, cost, 0.)
