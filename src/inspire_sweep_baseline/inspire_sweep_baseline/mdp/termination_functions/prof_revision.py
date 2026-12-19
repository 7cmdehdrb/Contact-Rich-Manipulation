"""Timeout success uses the tracked initial visible OBB center, inclusive radius."""

import math

import torch


def _profile_slots(env):
    """The spawner fixes the shape and uniform scale of each physical slot for its lifetime."""
    from ...assets.final_spawners import _OVAL_BOTTLE, _TUMBLER
    from ...assets.revision_spawners import V1_OBJECT_KINDS

    slots = []
    for name, profile in (('tumbler', _TUMBLER), ('oval_bottle', _OVAL_BOTTLE)):
        rows, cols = (env._revision_object_kinds == V1_OBJECT_KINDS.index(name)).nonzero()
        scale = env._revision_bounds_t.new_tensor(env._final_object_scales[rows, cols])
        # Ring centers and radii in metres, including the USD instance scale exactly once.
        rings = scale.new_tensor(profile) / scale.new_tensor((1000., 2000., 2000.))
        slots.append((torch.as_tensor(rows, device=env.device), torch.as_tensor(cols, device=env.device),
                      (scale[:, None, None] * rings).unbind(-1)))
    return slots


def _v4_profile_slots(env):
    """One packed gather per step. Repeating the last ring preserves the minimum."""
    import numpy as np
    from ...assets.final_spawners import V4_PROFILES
    from ...assets.revision_spawners import V4_OBJECT_KINDS

    kinds = env._revision_object_kinds
    table = np.zeros((len(V4_OBJECT_KINDS), max(map(len, V4_PROFILES.values())), 3))
    mask = np.zeros(len(table), dtype=bool)
    for name, profile in V4_PROFILES.items():
        index = V4_OBJECT_KINDS.index(name)
        mask[index] = True
        table[index, :len(profile)] = profile
        table[index, len(profile):] = profile[-1]
    rows, cols = mask[kinds].nonzero()
    rings = table[kinds[rows, cols]] / (1000., 2000., 2000.)
    rings *= env._final_object_scales[rows, cols, None, None]
    device = env.device
    return [(torch.as_tensor(rows, device=device), torch.as_tensor(cols, device=device),
             env._revision_bounds_t.new_tensor(rings).unbind(-1))]


def _ring_bottom(up, rings, sides):
    """Lowest projection of the actual polygon rings onto the shelf normal."""
    z, rx, ry = rings
    x, y = rx * up[:, 0:1], ry * up[:, 1:2]
    # The antipodal vertex closest to the projected normal minimizes each even-sided ring.
    step = math.tau / sides
    angle = torch.atan2(y, x)
    residual = angle - (angle / step).round() * step
    return (z * up[:, 2:3] - (x.square() + y.square()).sqrt() * residual.cos()).amin(-1)


def profile_object_fall_or_tilt(env, bottom_clearance=.01, fail_angle=.9):
    """Final-Final-v3 uses mesh minima for the two tapered shapes in either role."""
    from isaaclab.utils.math import quat_apply_inverse, quat_conjugate, quat_mul
    from ...assets.final_spawners import PROFILE_RING_SIDES
    from ..common.contact_sweep_clutter import all_object_tilt_angles
    from ..common.contact_sweep_clutter_fusion import SHELF_SURFACE_HEIGHT
    from ..common.contact_sweep_clutter_fusion_object_state import active_object_mask
    from ..common.revision_goal import object_geometry_in_shelf

    root, bottom = object_geometry_in_shelf(env)
    if not hasattr(env, '_profile_slots'):
        env._profile_slots = _profile_slots(env)
    shelf_inv = quat_conjugate(env.scene['shelf'].data.root_quat_w)
    objects = env.scene['object_collection'].data
    for rows, cols, rings in env._profile_slots:
        rotation = quat_mul(shelf_inv[rows], objects.object_quat_w[rows, cols])
        normal = torch.zeros_like(rotation[:, 1:])
        normal[:, 2] = 1.
        up = quat_apply_inverse(rotation, normal)
        bottom[rows, cols] = root[rows, cols, 2] + _ring_bottom(up, rings, PROFILE_RING_SIDES)
    failed = (~torch.isfinite(bottom) | (bottom < SHELF_SURFACE_HEIGHT - bottom_clearance)
              | (all_object_tilt_angles(env) >= fail_angle))
    return (failed & active_object_mask(env, objects.object_pos_w)).any(dim=-1)


def sequence_goal_dwell(env, radius=.03, hold_seconds=3., inclusive=False):
    """Sequence-only uninterrupted XY proximity; strict legacy by default."""
    import math
    import torch
    goal = env.command_manager.get_command('target_goal_pos')
    distance = (env._obb_live_pos_w[:, :2]-goal[:, :2]).norm(dim=-1)
    inside = distance <= radius if inclusive else distance < radius
    env.sequence_goal_dwell_steps.copy_(torch.where(inside, env.sequence_goal_dwell_steps+1, 0))
    required = math.ceil(hold_seconds/env.step_dt-1e-9)
    return env.sequence_goal_dwell_steps >= required


def success_at_timeout(env):
    goal = env.command_manager.get_command('target_goal_pos')
    distance = (env._obb_live_pos_w[:, :2]-goal[:, :2]).norm(dim=-1)
    success = (env.episode_length_buf >= env.max_episode_length) & (distance <= env.cfg.goal_success_radius)
    for name in ('object_fall_or_tilt', 'shelf_failure', 'arm_joint_velocity'):
        success &= ~env.termination_manager.get_term(name)
    return success


def tcp_linear_velocity(env, asset_cfg, threshold=4.0):
    """Inclusive world linear-speed limit at the UR5e last link's origin."""
    import math

    if not math.isfinite(threshold) or threshold <= 0.0:
        raise ValueError('TCP speed threshold must be finite and positive')
    velocity = env.scene[asset_cfg.name].data.body_link_lin_vel_w[:, asset_cfg.body_ids]
    return (velocity.norm(dim=-1) >= threshold).any(dim=-1)


def success_at_timeout_tcp(env):
    """Parent success geometry with TCP failure replacing the joint cutoff."""
    goal = env.command_manager.get_command('target_goal_pos')
    distance = (env._obb_live_pos_w[:, :2]-goal[:, :2]).norm(dim=-1)
    success = (env.episode_length_buf >= env.max_episode_length) & (distance <= env.cfg.goal_success_radius)
    for name in ('object_fall_or_tilt', 'shelf_failure'):
        success &= ~env.termination_manager.get_term(name)
    # Inherited term ordering can evaluate success before the appended TCP term.
    # Evaluate its configured predicate on this step, never a previous-step flag.
    tcp = env.termination_manager.get_term_cfg('tcp_linear_velocity')
    return success & ~tcp.func(env, **tcp.params)
