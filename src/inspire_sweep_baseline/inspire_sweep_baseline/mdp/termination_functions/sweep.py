"""Local shelf-sweep termination rules; Arm cutoff is independent of fingers."""

from __future__ import annotations

from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import euler_xyz_from_quat
import torch as torch

def object_drop(env, height_condition=1.04, rotation_condition=0.9):
    state = env.scene["object_collection"].data.object_link_state_w
    # Source threshold is in each environment's local shelf coordinate system.
    height = state[..., 2] - env.scene.env_origins[:, None, 2]
    count, objects = state.shape[:2]
    roll, pitch, _ = euler_xyz_from_quat(state[..., 3:7].reshape(-1, 4))
    roll = ((roll + torch.pi) % (2.0 * torch.pi) - torch.pi).reshape(count, objects)
    pitch = ((pitch + torch.pi) % (2.0 * torch.pi) - torch.pi).reshape(count, objects)
    return torch.any(
        (height < height_condition) | (roll.abs() > rotation_condition) | (pitch.abs() > rotation_condition),
        dim=1,
    )


# def push_fast(env, speed_condition=0.3, print_velocity=False):
def push_fast(env, speed_condition=0.3):
    rows = torch.arange(env.num_envs, device=env.device)
    velocity = env.scene["object_collection"].data.object_lin_vel_w[rows, env.target_id[:, 0].long()]
    # speed = torch.linalg.vector_norm(velocity, dim=-1)
    # terminated = speed > speed_condition
    # if print_velocity:
    #     for env_id, target_id, components, magnitude, exceeded in zip(
    #         rows.tolist(), env.target_id[:, 0].tolist(),
    #         velocity.tolist(), speed.tolist(), terminated.tolist(),
    #     ):
    #         vx, vy, vz = components
    #         print(
    #             f"[push_fast] step={env.common_step_counter} env_id={env_id} target_id={target_id} "
    #             f"velocity_world=({vx:.6f}, {vy:.6f}, {vz:.6f}) m/s "
    #             f"speed={magnitude:.6f} m/s threshold={speed_condition:.6f} m/s exceeded={exceeded}",
    #             flush=True,
    #         )
    # return terminated
    return torch.linalg.vector_norm(velocity, dim=-1) > speed_condition


def shelf_collision(env, threshold=0.1, check_fingers=True, wrist_clearance=0.07):
    """Terminate on shelf motion or wrist clearance below the supplied meters."""
    from ..common.step_cache import step_cached
    return step_cached(env, ('shelf_collision', threshold, check_fingers, wrist_clearance),
                       lambda: _shelf_collision(env, threshold, check_fingers, wrist_clearance))


def _shelf_collision(env, threshold=0.1, check_fingers=True, wrist_clearance=0.07):
    shelf = env.scene["shelf"].data
    height = shelf.root_pos_w[:, 2] + 1.05
    wrist = env.scene["wrist_frame"].data.target_pos_w[:, 0, 2] - height
    terminated = (
        (torch.linalg.vector_norm(shelf.root_vel_w, dim=-1) > threshold)
        | (wrist < wrist_clearance)
    )
    if check_fingers:
        fingers = env.scene["finger_frame"].data.target_pos_w[:, :2, 2] - height[:, None]
        terminated |= torch.any(fingers < 0.01, dim=1)
    return terminated


def arm_velocity(env, asset_cfg=SceneEntityCfg("robot"), threshold=1.0):
    velocity = env.scene[asset_cfg.name].data.joint_vel[:, asset_cfg.joint_ids]
    return torch.any(velocity.abs() > threshold, dim=1)
