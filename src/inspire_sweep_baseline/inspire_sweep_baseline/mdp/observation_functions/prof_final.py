"""Prof-Final frozen, upright OBB perception in the robot base frame."""
import math

import torch
from isaaclab.utils.math import quat_apply, quat_apply_inverse, quat_conjugate, quat_mul


def perturb_upright_obb(position, quaternion, size, generator, position_std_m=.003,
                        size_std_fraction=.03, angle_std_deg=2., support_std_m=.0003):
    """Sample base-frame XY, size, yaw and a small support-plane residual.

    Quaternion inputs/outputs use wxyz. Roll and pitch are discarded even when
    angle_std_deg is zero. The clean bottom is position_z - height/2, so height
    error changes center Z by half its amount rather than lifting the box.
    """
    values = (position_std_m, size_std_fraction, angle_std_deg, support_std_m)
    if any(not math.isfinite(v) or v < 0 for v in values) or size_std_fraction >= 1/3:
        raise ValueError('OBB standard deviations must be finite/nonnegative; size std < 1/3')

    def draw(shape):
        return torch.randn(shape, device=position.device, dtype=position.dtype,
                           generator=generator).clamp(-3., 3.)

    observed_position = position.clone()
    observed_position[..., :2] += draw(position[..., :2].shape)*position_std_m
    observed_size = size*(1.+draw(size.shape)*size_std_fraction)
    support_error = draw(position.shape[:-1])*support_std_m
    observed_position[..., 2] = (position[..., 2] - size[..., 2]/2.
                                  + observed_size[..., 2]/2. + support_error)
    quaternion = quaternion/quaternion.norm(dim=-1, keepdim=True).clamp_min(1.e-12)
    w, x, y, z = quaternion.unbind(-1)
    yaw = torch.atan2(2*(w*z+x*y), 1-2*(y*y+z*z))
    yaw = yaw + draw(yaw.shape)*math.radians(angle_std_deg)
    observed_quaternion = torch.zeros_like(quaternion)
    observed_quaternion[..., 0], observed_quaternion[..., 3] = (yaw/2).cos(), (yaw/2).sin()
    return observed_position, observed_quaternion, observed_size


def cache_perceived_obbs(env, ids, **noise):
    """Resample selected reset rows only; leave clean OBBs and masks intact.

    Upright and support-plane constraints are evaluated in the robot base at
    reset. The resulting world snapshots stay fixed until the next row reset;
    the existing observation functions express them in the current EEF frame.
    """
    ids = torch.as_tensor(ids, device=env.device, dtype=torch.long)
    if not len(ids):
        return
    if not hasattr(env, '_prof_final_obb_perception_rng'):
        env._prof_final_obb_perception_rng = torch.Generator(device=env.device)
        env._prof_final_obb_perception_rng.manual_seed(int(env.cfg.seed or 0)+31031)
        for kind in ('target', 'obstacle'):
            for field in ('pos_w', 'quat_w', 'size'):
                clean = getattr(env, f'_obb_{kind}_{field}')
                setattr(env, f'_perceived_{kind}_{field}', clean.clone())
    robot = env.scene['robot'].data
    for kind in ('target', 'obstacle'):
        position, quaternion, size = [getattr(env, f'_obb_{kind}_{field}')[ids]
                                      for field in ('pos_w', 'quat_w', 'size')]
        base_position, base_quaternion = robot.root_pos_w[ids], robot.root_quat_w[ids]
        if position.ndim == 3:
            base_position = base_position[:, None]
            base_quaternion = base_quaternion[:, None].expand(-1, position.shape[1], -1)
        position_b = quat_apply_inverse(base_quaternion, position-base_position)
        quaternion_b = quat_mul(quat_conjugate(base_quaternion), quaternion)
        observed_position_b, observed_quaternion_b, observed_size = perturb_upright_obb(
            position_b, quaternion_b, size, env._prof_final_obb_perception_rng, **noise)
        sampled = (base_position+quat_apply(base_quaternion, observed_position_b),
                   quat_mul(base_quaternion, observed_quaternion_b), observed_size)
        for field, value in zip(('pos_w', 'quat_w', 'size'), sampled):
            getattr(env, f'_perceived_{kind}_{field}')[ids] = value


def obstacle_slot_order(y_base, valid, generator, adjacent_swap_probability=.01,
                        dropout_probability=.01):
    """Sort reported base Y ascending, drop/compact, then swap occupied neighbors.

    Each visible OBB fragment is one observation slot. Trials are independent
    per slot (dropout) and adjacent pair (swap), as in Revision's row packer.
    Later pairs see earlier swaps. Invalid rows always form a suffix.
    """
    for value in (adjacent_swap_probability, dropout_probability):
        if not math.isfinite(value) or not 0. <= value <= 1.:
            raise ValueError('Obstacle slot probabilities must be in [0, 1]')
    order = torch.where(valid, y_base, math.inf).argsort(dim=1, stable=True)
    present = valid.gather(1, order)
    if dropout_probability:
        present = present & (torch.rand(present.shape, device=y_base.device,
                                       generator=generator) >= dropout_probability)
        compact = (~present).to(torch.int32).argsort(dim=1, stable=True)
        order, present = order.gather(1, compact), present.gather(1, compact)
    if adjacent_swap_probability:
        trials = torch.rand((len(order), max(0, order.shape[1]-1)),
                            device=y_base.device, generator=generator)
        for index in range(order.shape[1]-1):
            swap = present[:, index] & present[:, index+1] & (trials[:, index] < adjacent_swap_probability)
            left, right = order[:, index].clone(), order[:, index+1].clone()
            order[:, index] = torch.where(swap, right, left)
            order[:, index+1] = torch.where(swap, left, right)
    return order, present


def cache_obstacle_slots(env, ids, adjacent_swap_probability=.01, dropout_probability=.01):
    """V7 reset-only slot map; preserve physical sources and clean reward OBBs."""
    if not len(ids):
        return
    robot = env.scene['robot'].data
    positions = env._perceived_obstacle_pos_w[ids]
    roots = robot.root_quat_w[ids, None].expand(-1, positions.shape[1], -1)
    y_base = quat_apply_inverse(roots, positions-robot.root_pos_w[ids, None])[..., 1]
    order, valid = obstacle_slot_order(y_base, env._obb_valid[ids],
        env._prof_final_obb_perception_rng, adjacent_swap_probability, dropout_probability)
    if not hasattr(env, '_obstacle_slot_order'):
        env._obstacle_slot_order = torch.zeros_like(env._obb_valid, dtype=torch.long)
        env._obstacle_slot_valid = torch.zeros_like(env._obb_valid)
    env._obstacle_slot_order[ids], env._obstacle_slot_valid[ids] = order, valid


def ordered_obstacle_obbs_in_eef(env, perceived=True):
    """Read frozen V7 slots in the current EEF; unused slots are exactly zero."""
    if not hasattr(env, '_obstacle_slot_order'):
        # ObservationManager probes dimensions before the first scene reset.
        # No detector snapshot/slot map exists yet; use the initialized GT shape.
        from .prof_revision import obstacle_obbs_in_eef
        return obstacle_obbs_in_eef(env, perceived=perceived)
    from ..common.prof_revision_geometry import obb_in_eef
    prefix = '_perceived' if perceived else '_obb'
    boxes = obb_in_eef(env, *(getattr(env, f'{prefix}_obstacle_{field}')
                             for field in ('pos_w', 'quat_w', 'size')))
    return _ordered_obstacle_slots(env, boxes)


def _ordered_obstacle_slots(env, boxes):
    boxes = boxes.gather(1, env._obstacle_slot_order[..., None].expand(-1, -1, 10))
    mask = env._obstacle_slot_valid[..., None]
    return torch.cat((mask.to(boxes.dtype), torch.where(mask, boxes, 0.)), -1).flatten(1)


def _snapshot_in_base(env, kind, perceived):
    from ..common.prof_revision_geometry import obb_in_frame

    robot = env.scene['robot'].data
    prefix = '_perceived' if perceived and hasattr(env, f'_perceived_{kind}_pos_w') else '_obb'
    return obb_in_frame(robot.root_pos_w, robot.root_quat_w,
                        *(getattr(env, f'{prefix}_{kind}_{field}') for field in ('pos_w', 'quat_w', 'size')))


def target_obb_in_base(env, perceived=True):
    return _snapshot_in_base(env, 'target', perceived)


def ordered_obstacle_obbs_in_base(env, perceived=True):
    boxes = _snapshot_in_base(env, 'obstacle', perceived)
    if not hasattr(env, '_obstacle_slot_order'):
        # ObservationManager probes dimensions before the first reset.
        mask = env._obb_valid[..., None]
        return torch.cat((mask.to(boxes.dtype), torch.where(mask, boxes, 0.)), -1).flatten(1)
    return _ordered_obstacle_slots(env, boxes)
