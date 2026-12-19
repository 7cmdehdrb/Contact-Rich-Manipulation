"""Four-direction sweep with one fixed Pull mask per episode."""
import math

import torch

from ..mdp.common.prof_final_goal_spawn_layout import is_pull_direction
from ..mdp.common.prof_revision_geometry import pull_finger_gap
from ..mdp.common.prof_revision_state import BottomMotionState, ProfFinalGoalSpawnV6State
from .prof_final import ProfFinalGoalSpawnV5Env


class AfterFinalFinalV0Env(ProfFinalGoalSpawnV5Env):
    """Reuse Fast contact, reset, cache and observation handling."""

    _compact_metrics = True
    _keep_metrics = frozenset((
        'Metrics/timeout_success_rate', 'Metrics/target_goal_distance_xy_m_final',
        'Metrics/target_goal_distance_xy_m_min', 'Reset/actual_obstacles',
    ))

    def _create_state(self, count, device, cfg):
        self._init_pull(count, device)
        return ProfFinalGoalSpawnV6State(
            count, device, cfg.sweep_force_fade_inner_m, cfg.sweep_force_fade_outer_m,
            cfg.sweep_precision_radius_m, cfg.sweep_precision_max_multiplier,
            alignment_power=cfg.sweep_alignment_power)

    def _init_pull(self, count, device):
        self._pull_episode = torch.zeros(count, dtype=torch.bool, device=device)
        self._pull_gap = torch.zeros(count, device=device)
        self._pull_best_gap = torch.zeros_like(self._pull_gap)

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


class AfterFinalFinalV1Env(AfterFinalFinalV0Env):
    """Measure live OBB motion in world XY and keep start tags through termination."""

    def _create_state(self, count, device, cfg):
        from ..assets.robot import HAND_CONTACT_BODY_NAMES
        from ..mdp.common.prof_final_spawn_directions import MotionSpawn
        from ..mdp.common.prof_revision_state import AfterFinalFinalMotionState

        self._init_pull(count, device)
        self.lateral_spawn_phase = self.pull_spawn_phase = self.push_spawn_phase = 0.
        self._motion_spawn = MotionSpawn(count, device)
        self._motion_metrics = MotionMetrics(count, device)
        fingers = [name not in ('inspire_base_link', 'inspire_palm_force_sensor')
                   for name in HAND_CONTACT_BODY_NAMES]
        self._motion_finger_sample = (torch.tensor(fingers, device=device),
                                      torch.zeros(count, dtype=torch.bool, device=device))
        state_type = getattr(self, '_motion_state_type', AfterFinalFinalMotionState)
        return state_type(count, device, cfg.sweep_precision_radius_m,
            cfg.sweep_precision_max_multiplier, cfg.sweep_alignment_power, cfg.sweep_motion_steps)

    def _additional_step_metrics(self):
        state = self._stabilize_state
        return {'Metrics/motion_alignment': state.effective_alignment.mean(),
                'Metrics/distance_sensitivity': state.distance_sensitivity.mean()}

    def load_managers(self):
        super().load_managers()
        bodies = self.scene['robot'].body_names
        self._motion_palm = bodies.index('inspire_palm_force_sensor')
        self._motion_base = bodies.index('base_link')

    def record_goal_accuracy_metrics(self):
        super().record_goal_accuracy_metrics()
        self._motion_metrics.observe(self)

    def _reset_idx_body(self, env_ids):
        self._motion_metrics.finish(self, env_ids)
        super()._reset_idx_body(env_ids)
        self._motion_metrics.begin(self, env_ids)

    def set_learning_iteration(self, iteration):
        super().set_learning_iteration(iteration)
        self._motion_metrics.rollout(self, iteration)

    def step(self, action):
        result = super().step(action)
        # RSL retains each log dictionary until the end of the rollout. Publish
        # one set of device views, updated in place, so it sees row-weighted
        # totals instead of averaging ratios from unequal reset batches.
        metrics = self._motion_metrics
        if metrics.publish:
            self.extras['log'].update(metrics.views)
            metrics.publish = False
        return result


class MotionMetrics:
    """GPU-only per-episode measurements. None of these fields enter the observations."""

    starts = ('base', 'middle', 'opposite', 'expanded_fraction', 'limit_mm', 'depth_mm', 'palm_dot')
    results = ('episodes', 'success_rate', 'timeouts', 'timeout_success_rate', 'contact_rate',
               'reached20_rate', 'missed20', 'angle20_deg', 'cross_mm', 'shortfall_mm',
               'rear10_rate', 'finger_progress_rate', 'dorsal_reward_share',
               'returned_before5_rate', 'progress_after_return_rate')

    def __init__(self, count, device):
        from ..mdp.common.prof_final_spawn_directions import DIRECTIONS, MotionSpawn

        self.z = torch.zeros((count, 3), device=device)
        self.z[:, 2] = 1.
        self.initial = torch.zeros((count, 2), device=device)
        self.axis = torch.zeros_like(self.initial)
        self.angle = torch.zeros(count, device=device)
        self.flags = torch.zeros((count, 8), dtype=torch.bool, device=device)
        self.credit = torch.zeros((count, 2), device=device)
        self.accepted = torch.zeros((4, len(self.starts)), device=device)
        self.terminal = torch.zeros((12, len(self.results)+1), device=device)
        self.iteration = None
        self.publish = False
        keys = []
        indices = []
        for d, name in enumerate(DIRECTIONS):
            for i, field in enumerate((*MotionSpawn.proposal_fields, *self.starts)):
                if (d == 3 and 'middle' in field) or (field == 'palm_dot' and d != 2):
                    continue
                keys.append(f'Reset/{name}/{field}')
                indices.append((d, i))
        self.reset_indices = tuple(torch.tensor(a, device=device) for a in zip(*indices))
        indices = []
        for d, name in enumerate(DIRECTIONS):
            for j, region in enumerate(('base', 'middle', 'opposite')):
                if d == 3 and j == 1:
                    continue
                for i, field in enumerate(self.results):
                    if (10 <= i <= 12 and d != 2) or (i >= 13 and d == 2):
                        continue
                    keys.append(f'Motion/{name}/{region}/{field}')
                    indices.append((3*d+j, i))
        self.result_indices = tuple(torch.tensor(a, device=device) for a in zip(*indices))
        self.values = torch.zeros(len(keys), device=device)
        self.views = dict(zip(keys, self.values.unbind()))

    def rollout(self, env, iteration):
        if self.iteration == iteration:
            return
        if self.iteration is not None:
            self.accepted.zero_()
            self.terminal.zero_()
            env._motion_spawn.proposals.zero_()
            self.values.zero_()
        self.iteration = iteration
        self.publish = True

    def begin(self, env, ids):
        spawn = env._motion_spawn
        self.flags[ids] = False
        self.credit[ids] = 0.
        self.angle[ids] = 0.
        self.initial[ids] = env._obb_live_pos_w[ids, :2]
        goal = env.command_manager.get_command('target_goal_pos')[ids, :2]
        self.axis[ids] = torch.nn.functional.normalize(goal-self.initial[ids], dim=-1)
        region = spawn.region[ids]
        depth, _, limit, dot = spawn.geometry[ids].unbind(-1)
        rows = torch.stack((region == 0, region == 1, region == 2, region > 0,
                            limit*1000, depth.clamp_min(0.)*1000, dot), -1)
        self.accepted.index_add_(0, spawn.direction[ids], rows)
        starts = self.accepted.clone()
        starts[:, 3:] /= starts[:, :3].sum(-1, keepdim=True).clamp_min(1.)
        starts = torch.cat((spawn.proposals, starts), -1)
        outcomes = self.terminal[:, :-1].clone()
        total, due, reached = (self.terminal[:, i].clamp_min(1) for i in (0, 2, 5))
        outcomes[:, 1] /= total
        outcomes[:, 3] /= due
        outcomes[:, 4:6] /= total[:, None]
        outcomes[:, 7] /= reached
        outcomes[:, 8:] /= total[:, None]
        outcomes[:, 12] = self.terminal[:, 12]/self.terminal[:, -1].clamp_min(1.e-12)
        self.values.copy_(torch.cat((starts[self.reset_indices], outcomes[self.result_indices])))

    def observe(self, env):
        from isaaclab.utils.math import quat_apply
        from ..mdp.common.stabilize_sweep_contact import centroid

        contact, reached, rear, finger, advanced, moved, returned, resumed = self.flags.unbind(-1)
        state = env._stabilize_state
        delta = env._obb_live_pos_w[:, :2]-self.initial
        distance = delta.norm(dim=-1)
        cosine = (delta*self.axis).sum(-1)/distance.clamp_min(1.e-9)
        first = ~reached & (distance >= .020)
        self.angle.copy_(torch.where(first, cosine.clamp(-1., 1.).acos().rad2deg(), self.angle))
        reached |= first
        contact |= env._stabilize_contacts.contact & env._stabilize_contacts.all_valid
        rear |= env._pull_gap <= .010
        finger |= env._motion_finger_sample[1] & env._stabilize_contacts.all_valid
        progress = state.precision_positive > 0.
        advanced |= finger & progress
        robot = env.scene['robot'].data
        center = centroid(env)
        normal = quat_apply(robot.body_link_quat_w[:, env._motion_palm], self.z)
        back = (normal*(center-robot.body_link_pos_w[:, env._motion_palm])).sum(-1) < 0.
        reward = state.precision_positive*(1+env._formation.clamp(0., 1.))
        self.credit[:, 0] += reward*back
        self.credit[:, 1] += reward
        moved |= distance >= .005
        resumed |= returned & progress
        returned |= ~moved & self._on_base_side(env, robot, center)

    @staticmethod
    def _on_base_side(env, robot, center):
        from isaaclab.utils.math import quat_apply_inverse, quat_conjugate, quat_mul
        from ..mdp.common.prof_final_spawn_directions import RIGHT, PUSH

        shelf = env.scene['shelf'].data
        q, p = shelf.root_quat_w, shelf.root_pos_w
        model = env._initial_pose_collision
        base = quat_apply_inverse(q, robot.body_link_pos_w[:, env._motion_base]-p)
        rotation = quat_mul(quat_conjugate(q), robot.body_link_quat_w[:, env._motion_base])
        low, high = model.boxes(robot.joint_pos, base, rotation)
        c = quat_apply_inverse(q, center-p)
        eef = quat_apply_inverse(q, env.scene['ee_frame'].data.target_pos_w[:, 0]-p)
        obj = env.scene['object_collection'].data.object_link_quat_w[:, 0]
        w, x, y, z = quat_mul(quat_conjugate(q), obj).unbind(-1)
        bounds = env._revision_bounds_t[:, 0]
        half = (bounds[:, 1]-bounds[:, 0])*.5
        radius = (2*(x*y+w*z).abs()*half[:, 0]+(1-2*(x*x+z*z)).abs()*half[:, 1]
                  + 2*(y*z-w*x).abs()*half[:, 2]+.003)
        d = env._motion_spawn.direction
        return torch.where(d == PUSH, eef[:, 0] >= c[:, 0], torch.where(d == RIGHT,
            high[:, model.hand_boxes, 1].amax(1) <= c[:, 1]-radius,
            low[:, model.hand_boxes, 1].amin(1) >= c[:, 1]+radius))

    def finish(self, env, ids):
        done = (env.episode_length_buf[ids] > 0) & env.termination_manager.dones[ids]
        due = (env.episode_length_buf[ids] >= env.max_episode_length) & done
        success = due & env.termination_manager.get_term('success')[ids]
        axis = self.axis[ids]
        remaining = env.command_manager.get_command('target_goal_pos')[ids, :2]-env._obb_live_pos_w[ids, :2]
        cross = (remaining[:, 0]*axis[:, 1]-remaining[:, 1]*axis[:, 0]).abs()
        short = (remaining*axis).sum(-1).clamp_min(0.)
        contact, reached, rear, _, advanced, _, returned, resumed = self.flags[ids].unbind(-1)
        values = torch.stack((done, success, due, success, contact, reached, ~reached,
            self.angle[ids], 1000*cross, 1000*short, rear, advanced, self.credit[ids, 0],
            returned, resumed, self.credit[ids, 1]), -1)
        spawn = env._motion_spawn
        self.terminal.index_add_(0, 3*spawn.direction[ids]+spawn.region[ids],
                                 torch.where(done[:, None], values.nan_to_num(), 0.))


class AfterFinalFinalV4Env(AfterFinalFinalV1Env):
    """The original Fast lifecycle with a bottom reference for every target."""

    _motion_state_type = BottomMotionState
    retry_invalid_rollouts = True

    def load_managers(self):
        super().load_managers()
        from ..mdp.termination_functions.prof_revision import _v4_profile_slots

        self._profile_slots = _v4_profile_slots(self)
        self._tilt_profiles = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        for rows, cols, _ in self._profile_slots:
            self._tilt_profiles[rows[cols == 0]] = True
        self._base_height = torch.zeros_like(self._obb_target_pos_w)
        self._stabilize_state.bottom_xy = torch.zeros_like(self._obb_target_pos_w[:, :2])

    def _update_geometry(self, ids=None):
        from isaaclab.utils.math import quat_apply

        super()._update_geometry(ids)
        bottom = self._stabilize_state.bottom_xy
        if ids is not None:
            # Resets are upright with arbitrary yaw. Project the *visible* center
            # onto the local base plane, including non-origin and occluded assets.
            self._base_height[ids, 2] = (self._obb_target_local_pos[ids, 2]
                                         - self._revision_bounds_t[ids, 0, 0, 2])
            bottom[ids] = self._obb_live_pos_w[ids, :2]
        else:
            quat = self.scene['object_collection'].data.object_link_quat_w[:, 0]
            bottom.copy_(self._obb_live_pos_w[:, :2] - quat_apply(quat, self._base_height)[:, :2])
