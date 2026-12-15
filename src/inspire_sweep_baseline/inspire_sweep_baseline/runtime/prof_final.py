"""Standalone Prof-Final lifecycle, based on the resolved ik-v3-1/Fast behavior.

Copied lifecycle code intentionally breaks environment inheritance. Shared MDP,
geometry, contact, reset-queue and sensor helpers retain their existing behavior.
"""
import torch
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.utils.math import quat_apply
from ..mdp.common.stabilize_sweep_contact import ContactSamples
from ..mdp.common.prof_revision_state import ProfRevisionContactAlignedState
from ..mdp.common.prof_revision_geometry import initialize_fingers, update_geometry
from ..mdp.common.step_cache import set_step_cache
from .stabilize_sweep import _RecentEpisodeOutcomes


class ProfFinalEnv(ManagerBasedRLEnv):
    """Initial upright noisy OBB policy with unchanged contact-aligned physics."""

    _compact_metrics = False
    _mean_metrics = ('target_goal_distance_xy_m', 'eef_linear_speed_m_s',
                     'target_linear_speed_m_s', 'target_within_goal_radius_fraction')

    def __init__(self, cfg, render_mode=None, **kwargs):
        self._timeout_outcomes = _RecentEpisodeOutcomes(cfg.timeout_metric_window, cfg.sim.device)
        self._fast_drl_cost = getattr(cfg, 'fast_drl_cost', False)
        self._cost_in_step = False
        count, device = cfg.scene.num_envs, cfg.sim.device
        fast = getattr(cfg, 'reset_ik_backend', None) == 'warp'
        if fast and (cfg.max_obstacles != cfg._layout_capacity() or cfg.obstacle_observation_slots != 16):
            raise ValueError('Fast reset requires the configured layout capacity and sixteen observation slots')
        self._obb_target_pos_w = torch.zeros((count, 3), device=device)
        self._obb_target_quat_w = torch.zeros((count, 4), device=device)
        self._obb_target_quat_w[:, 0] = 1.
        self._obb_target_size = torch.zeros((count, 3), device=device)
        self._obb_target_local_pos = torch.zeros((count, 3), device=device)
        self._obb_target_local_quat = self._obb_target_quat_w.clone()
        self._obb_live_pos_w = torch.zeros((count, 3), device=device)
        offset = getattr(cfg, 'reach_offset_shelf_m', None)
        self._reach_offset_shelf = None if offset is None else self._obb_live_pos_w.new_tensor(offset)
        self._obb_live_quat_w = self._obb_target_quat_w.clone()
        self._obb_obstacle_pos_w = torch.zeros((count, 16, 3), device=device)
        self._obb_obstacle_quat_w = torch.zeros((count, 16, 4), device=device)
        self._obb_obstacle_quat_w[..., 0] = 1.
        self._obb_obstacle_size = torch.zeros((count, 16, 3), device=device)
        self._obb_valid = torch.zeros((count, 16), device=device, dtype=torch.bool)
        self._obb_sources = torch.full((count, 16), -1, device=device, dtype=torch.long)
        self._finger_pos_w = torch.zeros((count, 5, 3), device=device)
        self._finger_pose_e = torch.zeros((count, 5, 7), device=device)
        self._finger_pose_e[..., 6] = 1.
        self._finger_gaps = torch.zeros((count, 5), device=device)
        self._formation = torch.zeros(count, device=device)
        self._stabilize_state = self._create_state(count, device, cfg)
        self._sweep_phase=self._stabilize_state.achieved
        self.learning_iteration = 0
        self.target_id = torch.zeros((count, 1), device=device, dtype=torch.long)
        self.target_width = torch.full((count, 1), .04, device=device)
        self.sweep_dir = torch.zeros((count, 3), device=device)
        self.sensor_data_fresh = torch.zeros(count, device=device, dtype=torch.bool)
        self._active_object_mask = torch.zeros((count, 17), device=device, dtype=torch.bool)
        self._active_object_mask[:, 0] = True
        self._initial_obstacle_observation = torch.zeros((count, 64), device=device)
        self._initial_object_positions_w = torch.zeros((count, 17, 3), device=device)
        self._revision_spawn_positions = torch.zeros_like(self._initial_object_positions_w)
        self._final_actual_population = torch.zeros((count,) if fast else (count, 2), device=device, dtype=torch.long)
        self._revision_layout_complete = torch.zeros(count, device=device, dtype=torch.bool)
        self._revision_layout_rng = torch.Generator(device=device).manual_seed(int(cfg.seed or 0))
        self._metric_sums = torch.zeros((count, 4), device=device)
        self._metric_counts = torch.zeros_like(self._metric_sums)
        self._metric_peaks = torch.zeros((count, 2), device=device)
        self._metric_final_distance = torch.zeros(count, device=device)
        self._metric_min_distance = torch.full((count,), float('inf'), device=device)
        super().__init__(cfg=cfg, render_mode=render_mode, **kwargs)
        self._stabilize_contacts=ContactSamples(self)
        # Cost study: with no GUI, no RTX sensor and no render mode nothing draws
        # the frame markers, but an active debug view makes the FrameTransformer
        # recompute on every physics substep. Lazily computed data are the same.
        if (self._fast_drl_cost and render_mode is None and not self.sim.has_gui()
                and not self.sim.has_rtx_sensors()):
            for name, sensor in self.scene.sensors.items():
                if getattr(sensor.cfg, 'debug_vis', False):
                    sensor.set_debug_vis(False)

    def _create_state(self, count, device, cfg):
        return ProfRevisionContactAlignedState(
            count, device, cfg.sweep_force_fade_inner_m, cfg.sweep_force_fade_outer_m,
            cfg.sweep_precision_radius_m, cfg.sweep_precision_max_multiplier)

    def _additional_step_metrics(self):
        state = self._stabilize_state
        values = torch.stack((state.force_influence, state.distance_sensitivity,
                              state.effective_alignment, state.weighted_delta,
                              state.precision_positive, state.precision_retreat,
                              (state.distance <= self.cfg.sweep_force_fade_inner_m).float(),
                              ((state.distance > self.cfg.sweep_force_fade_inner_m)
                               & (state.distance < self.cfg.sweep_force_fade_outer_m)).float(),
                              (state.distance >= self.cfg.sweep_force_fade_outer_m).float()), -1).mean(0)
        names = ('force_influence', 'distance_sensitivity', 'effective_alignment',
                 'weighted_distance_delta_m', 'precision_progress_m', 'precision_retreat_m',
                 'near_fraction', 'transition_fraction', 'far_fraction')
        metrics = {f'ProfRevisionPrecision/{name}': values[i] for i, name in enumerate(names)}
        for name in ('sweep_force_fade_inner_m', 'sweep_force_fade_outer_m',
                     'sweep_precision_radius_m', 'sweep_precision_max_multiplier'):
            metrics[f'ProfRevisionPrecision/{name}'] = getattr(self.cfg, name)
        return {**metrics, **self._obstacle_protection.metrics()}

    def _update_geometry(self, ids=None):
        update_geometry(self, ids)

    def _reach_hand_position(self, rows=slice(None)):
        """Shift only the reach input so hand - center equals EEF - (live OBB + offset)."""
        hand = self.scene['ee_frame'].data.target_pos_w[rows, 0]
        if self._reach_offset_shelf is None:
            return hand
        shelf_quat = self.scene['shelf'].data.root_quat_w[rows]
        return hand - quat_apply(shelf_quat, self._reach_offset_shelf.expand_as(hand))

    def _target_linear_speed(self, data):
        return data.object_lin_vel_w[:, 0].norm(dim=-1)

    def load_managers(self):
        shelf = self.scene['shelf'].data
        self._revision_initial_shelf_pos = shelf.root_pos_w.clone()
        self._revision_initial_shelf_quat = shelf.root_quat_w.clone()
        self._metric_eef_body = self.scene['robot'].body_names.index('axia80_link')
        initialize_fingers(self)
        super().load_managers()
        limits = getattr(self.cfg, 'wrist_wrench_observation_limits', None)
        if limits is not None:
            bounds = torch.as_tensor(limits, dtype=torch.float32, device=self.device)
            if bounds.shape != (6,) or not bool((torch.isfinite(bounds) & (bounds > 0)).all()):
                raise ValueError('Wrist wrench observation limits must be six positive finite values')
            # ObservationManager owns a deep copy of the serialized config.
            # Bind device tensors only on its live terms, leaving PureWrenchReader
            # and direct reward/telemetry reads untouched. Built-in clip runs
            # after noise and also runs when observation corruption is disabled.
            for group, terms in self.observation_manager.active_terms.items():
                if 'wrist_wrench' in terms:
                    term = getattr(getattr(self.observation_manager.cfg, group), 'wrist_wrench')
                    term.clip = (-bounds, bounds)
        from ..mdp.common.prof_revision_obstacle_protection import ObstacleProtection
        self._obstacle_protection = ObstacleProtection(self)
        if self.cfg.fast_contact_sensor_reset and str(self.device).startswith('cuda'):
            from ..mdp.common.prof_revision_sensor_reset import ContactResetBatch
            self._contact_reset_batch = ContactResetBatch(self)

    def reset(self, seed=None, env_ids=None, options=None):
        if seed is not None and hasattr(self, '_reset_scene_queue'):
            self._reset_scene_queue.valid.zero_()
        if seed is not None:
            self._goal_reset_seed = seed + 1707
            if hasattr(self, '_goal_reset_rng'):
                self._goal_reset_rng.manual_seed(self._goal_reset_seed)
            self._revision_layout_rng.manual_seed(seed)
        result = super().reset(seed=seed, env_ids=env_ids, options=options)
        return result

    def step(self, action):
        self._obstacle_protection.begin()
        self.sensor_data_fresh[:] = True
        self._stabilize_contacts.begin()
        update=self.scene.update
        def capture(dt):
            update(dt)
            self._obstacle_protection.capture()
            contacts=self._stabilize_contacts
            contacts.capture(self)
            if contacts.samples == self.cfg.decimation:
                self._update_geometry()
                self._stabilize_state.finish(
                    self._obb_live_pos_w, self.command_manager.get_command('target_goal_pos'),
                    contacts.force_sum/contacts.samples, contacts.contact, contacts.all_valid,
                    self._reach_hand_position(), self.cfg.reach_near_radius)
                if self._compact_metrics:
                    return
                state = self._stabilize_state
                values = torch.stack((state.reach_distance,
                    state.reach_excess, state.reach_delta, self._finger_gaps.sum(-1),
                    self._formation, state.distance, state.positive, state.retreat,
                    state.contact_recognized.float(), state.alignment,
                    *self._finger_gaps.unbind(-1)), -1).mean(0)
                names = ('reach_distance_m', 'reach_excess_m', 'reach_delta_m',
                    'finger_gap_sum_m', 'formation_raw', 'goal_distance_xy_m',
                    'sweep_progress_m', 'sweep_retreat_m', 'contact_recognized', 'force_alignment',
                    'thumb_gap_m', 'index_gap_m', 'middle_gap_m', 'ring_gap_m', 'little_gap_m')
                self._prof_step_metrics = {f'ProfRevision/{name}': values[i] for i, name in enumerate(names)}
                self._prof_step_metrics.update(self._additional_step_metrics())
        self.scene.update=capture
        if self._fast_drl_cost:
            self._cost_in_step = True
            set_step_cache(self, True)
        try:
            result = super().step(action)
            if self._compact_metrics:
                return result
            # Captured before automatic reset, including the terminal transition.
            self.extras['log'].update(self._prof_step_metrics)
            for name in ('reaching', 'contact_formation', 'sweep_progress', 'sweep_retreat'):
                if name not in self.reward_manager.active_terms:
                    continue
                index = self.reward_manager.active_terms.index(name)
                self.extras['log'][f'ProfRevision/{name}_step_reward'] = (
                    self.reward_manager._step_reward[:, index].mean()*self.step_dt)
            return result
        finally:
            self.scene.update=update
            if self._fast_drl_cost:
                self._cost_in_step = False
                set_step_cache(self, False)

    def set_learning_iteration(self, iteration):
        if not isinstance(iteration, int) or isinstance(iteration, bool) or iteration < 0:
            raise ValueError('Learning iteration must be a nonnegative integer')
        self.learning_iteration = iteration
        self.curriculum_manager.compute(env_ids=None)
        from ..mdp.common.prof_revision_scene_queue import prime_scene_queue
        prime_scene_queue(self)

    def record_goal_accuracy_metrics(self):
        """One device-only sample per policy step, including the terminal state.

        Read existing pose/velocity buffers; no acceleration, sensor readback,
        CPU transfer, or GPU-to-host scalar synchronization in the step path.
        """
        data = self.scene['object_collection'].data
        # This environment always uses slot zero as its target.
        robot = self.scene['robot']
        body = self._metric_eef_body
        offset = self.scene['ee_frame'].data.target_pos_w[:, 0] - robot.data.body_link_pos_w[:, body]
        velocity = robot.data.body_link_lin_vel_w[:, body] + torch.cross(
            robot.data.body_link_ang_vel_w[:, body], offset, dim=-1)
        goal = self.command_manager.get_command('target_goal_pos')
        distance = (self._obb_live_pos_w[:, :2] - goal[:, :2]).norm(dim=-1)
        values = torch.stack((distance, velocity.norm(dim=-1),
                              self._target_linear_speed(data),
                              (distance <= self.cfg.goal_success_radius).float()), dim=-1)
        valid = torch.isfinite(values)
        valid[:, 3] = valid[:, 0]
        clean = torch.where(valid, values, 0.)
        self._metric_sums += clean
        self._metric_counts += valid
        self._metric_peaks = torch.maximum(self._metric_peaks, clean[:, 1:3])
        self._metric_final_distance = clean[:, 0]
        self._metric_min_distance = torch.minimum(
            self._metric_min_distance, torch.where(valid[:, 0], distance, float('inf')))

    def _reset_idx(self, env_ids):
        if not self._cost_in_step:
            return self._reset_idx_body(env_ids)
        caching = self._cost_step_cache_on
        set_step_cache(self, False)
        try:
            self._reset_idx_body(env_ids)
        finally:
            set_step_cache(self, caching)

    def _reset_idx_body(self, env_ids):
        # Read the terminal outcome before parent reset overwrites the goal/poses.
        completed = ((self.episode_length_buf[env_ids] > 0)
                     & self.termination_manager.dones[env_ids])
        # Same-step ties use ascending env ID, including if a batch exceeds N.
        ids = env_ids[completed].sort().values
        due = self.episode_length_buf[ids] >= self.max_episode_length
        success = due & self.termination_manager.get_term('success')[ids]
        self._timeout_outcomes.append(torch.stack((success, due), dim=-1).long())
        # Log per-episode temporal means and peaks, averaged over reset episodes.
        counts = self._metric_counts[env_ids]
        means = self._metric_sums[env_ids] / counts.clamp_min(1)
        valid = counts > 0
        batch_means = (means * valid).sum(0) / valid.sum(0).clamp_min(1)
        metrics = {f'Metrics/{key}_mean': batch_means[i] for i, key in enumerate(self._mean_metrics)}
        speed_valid = valid[:, 1:3]
        peaks = (self._metric_peaks[env_ids] * speed_valid).sum(0) / speed_valid.sum(0).clamp_min(1)
        metrics['Metrics/eef_linear_speed_m_s_episode_max'] = peaks[0]
        metrics['Metrics/target_linear_speed_m_s_episode_max'] = peaks[1]
        distance_valid = valid[:, 0]
        denom = distance_valid.sum().clamp_min(1)
        metrics['Metrics/target_goal_distance_xy_m_final'] = (
            self._metric_final_distance[env_ids] * distance_valid).sum() / denom
        metrics['Metrics/target_goal_distance_xy_m_min'] = torch.where(
            distance_valid, self._metric_min_distance[env_ids], 0.).sum() / denom
        self._metric_sums[env_ids] = 0.
        self._metric_counts[env_ids] = 0.
        self._metric_peaks[env_ids] = 0.
        self._metric_final_distance[env_ids] = 0.
        self._metric_min_distance[env_ids] = float('inf')
        self.sensor_data_fresh[env_ids] = False
        super()._reset_idx(env_ids)
        if hasattr(self,"_stabilize_contacts"):self._stabilize_contacts.reset(env_ids)
        self._update_geometry(env_ids)
        self._stabilize_state.reset(env_ids, self._obb_live_pos_w[env_ids],
            self.command_manager.get_command('target_goal_pos')[env_ids],
            self._reach_hand_position(env_ids), self.cfg.reach_near_radius)
        self.action_manager._action[env_ids, 6:] = 0.
        self.action_manager._prev_action[env_ids, 6:] = 0.
        self._initial_object_positions_w[env_ids] = self.scene['object_collection'].data.object_pos_w[env_ids]
        self.extras['log'].update(metrics)
        self.extras['log'].update(self._reset_diagnostics)
        totals = self._timeout_outcomes.totals
        self.extras['log'].update({
            'Metrics/timeout_success_rate': totals[0].float() / totals[1].clamp_min(1),
            'Metrics/timeout_success_count': totals[0].clone(),
            'Metrics/timeout_episode_count': totals[1].clone(),
        })
        drive = self._initial_pose_hand_drive[env_ids]
        self.action_manager.get_term('gripper_action').initialize_hold(drive, env_ids)
        self.action_manager._action[env_ids, 6:] = drive
        self.action_manager._prev_action[env_ids, 6:] = drive
        self._obstacle_protection.reset(env_ids)


class ProfFinalGoalSpawnEnv(ProfFinalEnv):
    """Inherited Final lifecycle; the derived event config owns spawn changes."""

    def reset(self, seed=None, env_ids=None, options=None):
        if seed is not None:
            self._initial_pose_rng = torch.Generator(device=self.device).manual_seed(seed + 4319)
            if hasattr(self, '_goal_spawn_hand_bank'):
                del self._goal_spawn_hand_bank
            if hasattr(self, '_goal_spawn_outside_hand_bank'):
                del self._goal_spawn_outside_hand_bank
            if hasattr(self, '_prof_final_obb_perception_rng'):
                self._prof_final_obb_perception_rng.manual_seed(seed + 31031)
        result = super().reset(seed=seed, env_ids=env_ids, options=options)
        if torch.device(self.device).type == 'cuda' and not getattr(self, '_goal_spawn_cache_trimmed', False):
            # The initial broad IK search leaves unused allocator blocks. Drop
            # them once before PPO buffers are allocated on memory-limited GPUs.
            # Live tensors, scene state and RNG streams are unaffected.
            before = torch.cuda.memory_reserved(self.device)
            allocated = torch.cuda.memory_allocated(self.device)
            torch.cuda.empty_cache()
            after = torch.cuda.memory_reserved(self.device)
            self._goal_spawn_cache_trimmed = True
            self._goal_spawn_startup_cache_bytes = (before, allocated, after)
            print(f'[GoalSpawn] startup CUDA reserved/allocated/after trim MiB: '
                  f'{before/2**20:.1f}/{allocated/2**20:.1f}/{after/2**20:.1f}', flush=True)
        return result


class ProfFinalGoalSpawnV1Env(ProfFinalEnv):
    """Direct Final child; preserve its lifecycle and use the goal-spawn events.

    Seed/cache handling matches GoalSpawn-v0, whose implementation stays
    intact. Population is controlled by the V1 configuration, not runtime.
    """

    def reset(self, seed=None, env_ids=None, options=None):
        if seed is not None:
            self._initial_pose_rng = torch.Generator(device=self.device).manual_seed(seed + 4319)
            if hasattr(self, '_goal_spawn_hand_bank'):
                del self._goal_spawn_hand_bank
            if hasattr(self, '_goal_spawn_outside_hand_bank'):
                del self._goal_spawn_outside_hand_bank
            if hasattr(self, '_prof_final_obb_perception_rng'):
                self._prof_final_obb_perception_rng.manual_seed(seed + 31031)
        result = super().reset(seed=seed, env_ids=env_ids, options=options)
        if torch.device(self.device).type == 'cuda' and not getattr(self, '_goal_spawn_cache_trimmed', False):
            before = torch.cuda.memory_reserved(self.device)
            allocated = torch.cuda.memory_allocated(self.device)
            torch.cuda.empty_cache()
            after = torch.cuda.memory_reserved(self.device)
            self._goal_spawn_cache_trimmed = True
            self._goal_spawn_startup_cache_bytes = (before, allocated, after)
            print(f'[GoalSpawn-v1] startup CUDA reserved/allocated/after trim MiB: '
                  f'{before/2**20:.1f}/{allocated/2**20:.1f}/{after/2**20:.1f}', flush=True)
        return result


class ProfFinalGoalSpawnV2Env(ProfFinalGoalSpawnV1Env):
    """Keep the complete V1 runtime; only the configured spawn geometry differs."""


class ProfFinalGoalSpawnV3Env(ProfFinalGoalSpawnV2Env):
    """Keep V2 lifecycle and policy interface with the V3 reset distribution."""


class ProfFinalGoalSpawnV4Env(ProfFinalGoalSpawnV3Env):
    """Keep V3 lifecycle; child configuration enables aligned spawn filtering."""


class ProfFinalGoalSpawnV5Env(ProfFinalGoalSpawnV4Env):
    """V4 lifecycle, with V5's event-owned Revision-style spawning."""

    def reset(self, seed=None, env_ids=None, options=None):
        if seed is not None:
            if hasattr(self, '_v5_shared_hand_bank'):
                del self._v5_shared_hand_bank
            self._revision_layout_rng.manual_seed(seed)
            self._goal_reset_seed = seed + 1707
            if hasattr(self, '_goal_reset_rng'):
                self._goal_reset_rng.manual_seed(self._goal_reset_seed)
        return super().reset(seed=seed, env_ids=env_ids, options=options)


class ProfFinalGoalSpawnV6Env(ProfFinalGoalSpawnV5Env):
    """V5 lifecycle with V6's isolated angular reward state."""

    def _create_state(self, count, device, cfg):
        from ..mdp.common.prof_revision_state import ProfFinalGoalSpawnV6State
        return ProfFinalGoalSpawnV6State(
            count, device, cfg.sweep_force_fade_inner_m, cfg.sweep_force_fade_outer_m,
            cfg.sweep_precision_radius_m, cfg.sweep_precision_max_multiplier,
            alignment_power=cfg.sweep_alignment_power)


class FinalFastPullEnv(ProfFinalGoalSpawnV6Env):
    """Fast Pull v6-v8 share one rear-surface query per control step."""

    def _create_state(self, count, device, cfg):
        self._pull_gap = torch.zeros(count, device=device)
        self._pull_best_gap = torch.zeros_like(self._pull_gap)
        self._pull_hook_paid = torch.zeros(count, dtype=torch.bool, device=device)
        return super()._create_state(count, device, cfg)

    def _update_geometry(self, ids=None):
        from ..mdp.common.prof_revision_geometry import pull_finger_gap
        super()._update_geometry(ids)
        rows = slice(None) if ids is None else ids
        gap = pull_finger_gap(
            self._finger_pos_w[rows], self._obb_live_pos_w[rows], self._obb_live_quat_w[rows],
            self._obb_target_size[rows], self.command_manager.get_command('target_goal_pos')[rows])
        self._pull_gap[rows] = gap
        if ids is not None:
            # The parent's reset has now refreshed both the goal and fingertip poses.
            self._pull_best_gap[ids] = gap.clamp(.005, .150)
            self._pull_hook_paid[ids] = False
