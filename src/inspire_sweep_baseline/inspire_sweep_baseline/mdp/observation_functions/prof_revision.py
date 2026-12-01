"""Frozen initial OBB observations, expressed in the current EEF frame."""
import torch
import math
from isaaclab.utils.math import quat_mul
from ..common.prof_revision_geometry import obb_in_eef


def target_obb_in_eef(env, perceived=False):
    if perceived and hasattr(env, '_perceived_target_pos_w'):
        return obb_in_eef(env, env._perceived_target_pos_w, env._perceived_target_quat_w, env._perceived_target_size)
    return obb_in_eef(env, env._obb_target_pos_w, env._obb_target_quat_w, env._obb_target_size)


def obstacle_obbs_in_eef(env, perceived=False):
    if perceived and hasattr(env, '_perceived_obstacle_pos_w'):
        boxes = obb_in_eef(env, env._perceived_obstacle_pos_w, env._perceived_obstacle_quat_w, env._perceived_obstacle_size)
    else:
        boxes = obb_in_eef(env, env._obb_obstacle_pos_w, env._obb_obstacle_quat_w, env._obb_obstacle_size)
    mask = env._obb_valid[..., None]
    return torch.cat((mask.to(boxes.dtype), torch.where(mask, boxes, 0.)), -1).flatten(1)


def finger_poses_in_eef(env):
    return env._finger_pose_e.flatten(1)


def perturb_obb(position, quaternion, size, generator, position_std_m=.003,
                size_std_fraction=.03, angle_std_deg=2.):
    """One bounded perception sample; quaternion uses Isaac Lab wxyz order."""
    values = (position_std_m, size_std_fraction, angle_std_deg)
    if any(not math.isfinite(v) or v < 0 for v in values) or size_std_fraction >= 1/3:
        raise ValueError('OBB standard deviations must be finite/nonnegative; size std < 1/3')
    def draw():
        return torch.randn(position.shape, device=position.device, dtype=position.dtype,
                           generator=generator).clamp(-3., 3.)
    observed_position = position + draw()*position_std_m
    observed_size = size*(1.+draw()*size_std_fraction)
    rotation = draw()*math.radians(angle_std_deg)
    angle = rotation.norm(dim=-1, keepdim=True)
    delta = torch.cat(((angle/2).cos(), rotation*torch.sinc(angle/(2*math.pi))/2), -1)
    observed_quaternion = quat_mul(delta, quaternion)
    observed_quaternion = observed_quaternion / observed_quaternion.norm(dim=-1, keepdim=True).clamp_min(1.e-12)
    return observed_position, observed_quaternion, observed_size


def cache_perceived_obbs(env, ids, **noise):
    """Noise only policy snapshots, never clean reward/success OBB references."""
    if not hasattr(env, '_obb_perception_rng'):
        env._obb_perception_rng = torch.Generator(device=env.device)
        env._obb_perception_rng.manual_seed(int(env.cfg.seed or 0)+31031)
        for kind in ('target', 'obstacle'):
            for field in ('pos_w', 'quat_w', 'size'):
                clean = getattr(env, f'_obb_{kind}_{field}')
                setattr(env, f'_perceived_{kind}_{field}', clean.clone())
    for kind in ('target', 'obstacle'):
        values = [getattr(env, f'_obb_{kind}_{field}')[ids] for field in ('pos_w', 'quat_w', 'size')]
        sampled = perturb_obb(*values, env._obb_perception_rng, **noise)
        for field, value in zip(('pos_w', 'quat_w', 'size'), sampled):
            getattr(env, f'_perceived_{kind}_{field}')[ids] = value
