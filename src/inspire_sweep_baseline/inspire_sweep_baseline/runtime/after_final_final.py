"""Four-direction sweep with one fixed Pull mask per episode."""
import math

import torch

from ..mdp.common.prof_final_goal_spawn_layout import is_pull_direction
from ..mdp.common.prof_revision_geometry import pull_finger_gap
from ..mdp.common.prof_revision_state import ProfFinalGoalSpawnV6State
from .prof_final import ProfFinalGoalSpawnV5Env


class AfterFinalFinalV0Env(ProfFinalGoalSpawnV5Env):
    """Reuse Fast contact, reset, cache and observation handling."""

    _compact_metrics = True
    _keep_metrics = frozenset((
        'Metrics/timeout_success_rate', 'Metrics/target_goal_distance_xy_m_final',
        'Metrics/target_goal_distance_xy_m_min', 'Reset/actual_obstacles',
    ))

    def _create_state(self, count, device, cfg):
        self._pull_episode = torch.zeros(count, dtype=torch.bool, device=device)
        self._pull_gap = torch.zeros(count, device=device)
        self._pull_best_gap = torch.zeros_like(self._pull_gap)
        return ProfFinalGoalSpawnV6State(
            count, device, cfg.sweep_force_fade_inner_m, cfg.sweep_force_fade_outer_m,
            cfg.sweep_precision_radius_m, cfg.sweep_precision_max_multiplier,
            alignment_power=cfg.sweep_alignment_power)

    def load_managers(self):
        super().load_managers()
        # The prestartup geometry event created the layout. Keep the unmodified
        # all-direction scene sampler and do not place an extra left obstacle.
        angle = math.radians(self.cfg.right_sector_angle_deg / 2)
        self._fast_layout.right_sector = (self.cfg.right_sector_extra_m, math.sin(angle), math.cos(angle))
        self._fast_layout.right_sector_pull_half_angle_deg = self.cfg.pull_reach_half_angle_deg

    def _update_geometry(self, ids=None):
        super()._update_geometry(ids)
        rows = slice(None) if ids is None else ids
        gap = pull_finger_gap(
            self._finger_pos_w[rows], self._obb_live_pos_w[rows], self._obb_live_quat_w[rows],
            self._obb_target_size[rows], self.command_manager.get_command('target_goal_pos')[rows])
        self._pull_gap[rows] = gap
        if ids is not None:
            # These roots are in shelf XY after the final IK and visibility retries.
            delta = self._v5_goal_root[ids] - self._v5_target_root[ids]
            self._pull_episode[ids] = is_pull_direction(delta, self.cfg.pull_reach_half_angle_deg)
            self._pull_best_gap[ids] = gap.clamp(.005, .150)

    def record_goal_accuracy_metrics(self):
        # The state has already measured the live XY distance on the last physics substep.
        distance = self._stabilize_state.distance
        self._metric_counts[:, 0] += torch.isfinite(distance)
        self._metric_final_distance.copy_(distance)
        torch.minimum(self._metric_min_distance, distance, out=self._metric_min_distance)

    def _reset_idx_body(self, env_ids):
        super()._reset_idx_body(env_ids)
        self.extras['log'] = {
            key: value for key, value in self.extras['log'].items()
            if key.startswith(('Episode_Reward/', 'Episode_Termination/', 'Curriculum/'))
            or key in self._keep_metrics
        }

    def set_learning_iteration(self, iteration):
        super().set_learning_iteration(iteration)
        # An iteration can start without a reset. Publish its current stage immediately.
        log = self.extras.setdefault('log', {})
        for name, values in self.curriculum_manager.get_active_iterable_terms(0):
            log[f'Curriculum/{name}'] = values[0]


class AfterFinalFinalV0AllEnv(AfterFinalFinalV0Env):
    """Track the side of accepted lateral starts after all visibility retries."""

    def _create_state(self, count, device, cfg):
        self.same_side_probability = self.same_side_limit_m = 0.
        self._side_rng = torch.Generator(device=device).manual_seed(int(cfg.seed or 0)+8537)
        self._same_side_requested = torch.zeros(count, dtype=torch.bool, device=device)
        self._same_side_start = torch.zeros_like(self._same_side_requested)
        self._lateral_start = torch.zeros_like(self._same_side_requested)
        self._side_counts = torch.zeros(4, dtype=torch.long, device=device)
        self._side_stage = None
        return super()._create_state(count, device, cfg)

    def reset(self, seed=None, env_ids=None, options=None):
        if seed is not None:
            self._side_rng.manual_seed(seed+8537)
            self._side_counts.zero_()
        return super().reset(seed=seed, env_ids=env_ids, options=options)

    def _reset_idx_body(self, env_ids):
        from ..mdp.common.prof_final_spawn_directions import lateral_goals

        super()._reset_idx_body(env_ids)
        target, goal = self._v5_target_root[env_ids], self._v5_goal_root[env_ids]
        lateral = lateral_goals(target, goal, self.cfg.pull_reach_half_angle_deg)
        offset, half = self._fast_layout.target_geometry(env_ids)
        hand = self._hand_spawn_reservation
        delta = hand['hand_center'][env_ids, 1] - (target[:, 1]+offset[:, 1])
        # Classify using the final full-hand bounds, independent of the requested side.
        same = lateral & (delta * (goal[:, 1]-target[:, 1]).sign() >
                          hand['hand_half'][env_ids, 1]+half[:, 1])
        self._lateral_start[env_ids] = lateral
        self._same_side_start[env_ids] = same
        requested = self._same_side_requested[env_ids] & lateral
        stage = (self.same_side_probability, self.same_side_limit_m)
        if self._side_stage != stage:
            self._side_stage = stage
            self._side_counts.zero_()
        # Count rows, not the mean of differently sized reset batches.
        self._side_counts += torch.stack((lateral, requested, same, requested & ~same)).sum(1)
        total, drawn, actual, fallback = self._side_counts.unbind()
        self.extras['log'].update({
            'Reset/lateral_requested_fraction': drawn / total.clamp_min(1),
            'Reset/lateral_same_side_fraction': actual / total.clamp_min(1),
            'Reset/same_side_fallback_fraction': fallback / drawn.clamp_min(1),
        })
