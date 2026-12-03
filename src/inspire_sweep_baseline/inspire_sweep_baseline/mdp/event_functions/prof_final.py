"""Prof-Final native physical reset followed by upright frozen perception."""
import torch

from ..observation_functions.prof_final import cache_perceived_obbs


def reset_scene(env, env_ids, ik_params, spawn_radius=.02, edge_clearance=.02,
                excluded_x_half_angle=0., min_goal_distance=.06, max_goal_distance=.12,
                observation_noise=.01, visibility_threshold=.35,
                visibility_flip_probability=.01, observation_swap_probability=.1,
                position_std_m=.003, size_std_fraction=.03, angle_std_deg=2.,
                support_std_m=.0003):
    """Keep the v3-1 scene/IK reset; replace only its perception sampler."""
    from .prof_revision import reset_scene as reset_native_scene
    reset_native_scene(env, env_ids, ik_params, spawn_radius, edge_clearance,
                       excluded_x_half_angle, min_goal_distance, max_goal_distance,
                       observation_noise, visibility_threshold,
                       visibility_flip_probability, observation_swap_probability)
    ids = (torch.arange(env.num_envs, device=env.device) if env_ids is None else
           torch.as_tensor(env_ids, device=env.device, dtype=torch.long))
    cache_perceived_obbs(env, ids, position_std_m=position_std_m,
                        size_std_fraction=size_std_fraction, angle_std_deg=angle_std_deg,
                        support_std_m=support_std_m)
