"""Prof-Final native physical reset followed by upright frozen perception."""
import torch

from ..observation_functions.prof_final import cache_perceived_obbs


def initialize_segment_spawn_geometry(env, env_ids):
    """V2 geometry only; use the parent's physical reset/perception unchanged."""
    from functools import partial
    from .wrench_refactor_relative_ik_test import initialize_fast_geometry
    from ..common.prof_final_spawn_layout import SegmentSweptSpawnLayout
    initialize_fast_geometry(env, env_ids, layout_class=partial(
        SegmentSweptSpawnLayout, workspace_inset=env.cfg.target_workspace_inset_m,
        spawn_extra_inset=env.cfg.target_spawn_extra_inset_m,
        spawn_front_relaxation_m=getattr(env.cfg, 'target_spawn_front_relaxation_m', 0.),
        shelf_half_extents=env.cfg.goal_spawn_shelf_half_extents_m,
        boundary_clearance=env.cfg.goal_spawn_object_edge_clearance_m,
        hand_segment_width_m=env.cfg.goal_spawn_hand_segment_width_m,
        target_segment_width_m=env.cfg.goal_spawn_target_segment_width_m))
    env._fast_layout.failure_directory = getattr(env.cfg, 'log_dir', None)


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


def initialize_goal_spawn_geometry(env, env_ids):
    """Install the child layout without altering the parent startup path."""
    from functools import partial
    from .wrench_refactor_relative_ik_test import initialize_fast_geometry
    from ..common.prof_final_spawn_layout import GoalConditionedSpawnLayout
    initialize_fast_geometry(env, env_ids, layout_class=partial(
        GoalConditionedSpawnLayout, workspace_inset=env.cfg.target_workspace_inset_m,
        spawn_extra_inset=env.cfg.target_spawn_extra_inset_m,
        shelf_half_extents=env.cfg.goal_spawn_shelf_half_extents_m,
        boundary_clearance=env.cfg.goal_spawn_object_edge_clearance_m))
    env._fast_layout.failure_directory = getattr(env.cfg, 'log_dir', None)


def reset_goal_spawn_scene(env, env_ids, ik_params, spawn_radius=None, edge_clearance=.02,
                          excluded_x_half_angle=0., min_goal_distance=.07, max_goal_distance=.20,
                          observation_noise=.01, visibility_threshold=.35,
                          visibility_flip_probability=.01, observation_swap_probability=.1,
                          position_std_m=.003, size_std_fraction=.03, angle_std_deg=2.,
                          support_std_m=.0003, scene_sampler=None, retry_occluded_target=False,
                          obstacle_slot_swap_probability=None, obstacle_slot_dropout_probability=None,
                          scene_observer=None):
    """Fresh goal-conditioned hand/clutter reset, then the parent's perception."""
    from time import perf_counter
    from isaaclab.utils.math import quat_apply_inverse, quat_conjugate, quat_mul
    from .wrench_refactor_relative_ik_test import fast_reset_scene
    from ..common.prof_final_spawn_pose import sample_goal_spawn_scene
    from ..common.stabilize_sweep_layout import configure_test_layout_batch, test_inactive_positions
    from ..common.stabilize_sweep_contact import cache_static_local_com
    from .prof_revision import _snapshot, TargetOccludedError
    from ..common.prof_final_spawn_observer import observe_goal_spawn_batch
    ids = (torch.arange(env.num_envs, device=env.device) if env_ids is None else
           torch.as_tensor(env_ids, device=env.device, dtype=torch.long))
    if not len(ids):
        return
    started = perf_counter()
    configure_test_layout_batch(env)
    reset_params = dict(ik_params=ik_params, spawn_radius=spawn_radius,
        edge_clearance=edge_clearance, excluded_x_half_angle=excluded_x_half_angle,
        min_goal_distance=min_goal_distance, max_goal_distance=max_goal_distance,
        observation_noise=observation_noise, visibility_threshold=visibility_threshold,
        visibility_flip_probability=visibility_flip_probability,
        observation_swap_probability=observation_swap_probability,
        reuse_unchanged_states=True,
        populate_legacy_observation=False, scene_sampler=sample_goal_spawn_scene if scene_sampler is None else scene_sampler)
    fast_reset_scene(env, ids, inactive_positions=test_inactive_positions(env)[ids], **reset_params)
    cache_static_local_com(env)
    placed = perf_counter()
    objects, shelf = env.scene['object_collection'], env.scene['shelf'].data.root_state_w[ids]
    visibility_retries = retry_rounds = 0
    while True:
        states = objects.data.object_link_state_w[ids]
        q = shelf[:, None, 3:7].expand(-1, 17, -1)
        local = quat_apply_inverse(q, states[..., :3]-shelf[:, None, :3])
        relative = quat_mul(quat_conjugate(q), states[..., 3:7])
        w, x, y, z = relative.unbind(-1)
        yaw = torch.atan2(2*(w*z+x*y), 1-2*(y*y+z*z))
        active = env._active_object_mask[ids]
        try:
            diagnostics = _snapshot(env, ids, local, yaw, active.clone(), shelf, hard=True,
                                    observer=observe_goal_spawn_batch if scene_observer is None else scene_observer)
            break
        except TargetOccludedError as error:
            if not retry_occluded_target:
                raise
            # Recheck actual written poses: world/local rounding can change a
            # visibility threshold decision made by the sampler. Keep good rows.
            retry_ids = error.env_ids
            if hasattr(env, '_motion_spawn'):
                env._motion_spawn.record_retry(retry_ids, torch.ones_like(retry_ids, dtype=torch.bool))
            visibility_retries += len(retry_ids)
            retry_rounds += 1
            if retry_rounds % 32 == 0:
                print(f'[GoalSpawn-v5] Resampling {len(retry_ids)} occluded targets '
                      f'(round {retry_rounds})', flush=True)
            fast_reset_scene(env, retry_ids,
                inactive_positions=test_inactive_positions(env)[retry_ids], **reset_params)
            cache_static_local_com(env)
    cache_perceived_obbs(env, ids, position_std_m=position_std_m,
        size_std_fraction=size_std_fraction, angle_std_deg=angle_std_deg, support_std_m=support_std_m)
    if obstacle_slot_swap_probability is not None:
        from ..observation_functions.prof_final import cache_obstacle_slots
        cache_obstacle_slots(env, ids, obstacle_slot_swap_probability,
                            obstacle_slot_dropout_probability)
    actual = active[:, 1:].sum(-1)
    env._final_actual_population[ids] = actual
    env._reset_diagnostics = {
        'Reset/requested_obstacles': env._goal_spawn_requested[ids].float().mean(),
        'Reset/actual_obstacles': actual.float().mean(),
        'Reset/empty_fraction': (actual == 0).float().mean(),
        'Reset/partial_population_fraction': (actual < env._goal_spawn_requested[ids]).float().mean(),
        'Reset/observation_fallbacks': 0.,
        'Reset/target_missing_fallbacks': 0.,
        'Reset/slot_overflow_fallbacks': 0.,
        'Reset/slot_overflow_truncations': diagnostics['overflow'],
        'Reset/obb_slots': diagnostics['slots'],
        'Reset/placement_ms': 1000*(placed-started),
        'Reset/observation_ms': 1000*(perf_counter()-placed),
        'Reset/batch_ms': 1000*(perf_counter()-started),
        **env._initial_pose_metrics,
    }
    if retry_occluded_target:
        env._reset_diagnostics['Reset/target_snapshot_retries'] = visibility_retries/len(ids)


def initialize_revision_spawn_geometry(env, env_ids):
    """V5: random-yaw Revision geometry, with separate interior/boundary radii."""
    from functools import partial
    from .wrench_refactor_relative_ik_test import initialize_fast_geometry
    from ..common.prof_final_revision_spawn import RevisionRandomYawSpawnLayout
    initialize_fast_geometry(env, env_ids, layout_class=partial(
        RevisionRandomYawSpawnLayout, workspace_inset=env.cfg.target_workspace_inset_m,
        spawn_extra_inset=0.))
    env._fast_layout.failure_directory = getattr(env.cfg, 'log_dir', None)


def initialize_v6_spawn_geometry(env, env_ids):
    """V6 changes target bounds only; preserve V5 geometry and hand setup."""
    from functools import partial
    from .wrench_refactor_relative_ik_test import initialize_fast_geometry
    from ..common.prof_final_revision_spawn import GoalSpawnV6Layout
    initialize_fast_geometry(env, env_ids, layout_class=partial(
        GoalSpawnV6Layout, workspace_inset=env.cfg.target_workspace_inset_m,
        spawn_extra_inset=0., start_y_limit=env.cfg.target_start_center_y_limit_m))
    env._fast_layout.failure_directory = getattr(env.cfg, 'log_dir', None)
