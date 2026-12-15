"""Independent GoalSpawn-v7 composition, preserving V6 outside the requested changes."""

import math

from isaaclab.envs import ManagerBasedRLEnvCfg, ViewerCfg
from isaaclab.utils import configclass

from ..assets.robot import ARM_JOINT_NAMES
from ..assets.scenes.prof_revision import ProfRevisionShortSceneCfg
from ..mdp.action_functions.sweep_simple import NormalizedFingerJointPositionAction
from ..mdp.action_functions.wrench_refactor import SweepOnlyClippedOSCAction
from ..mdp.actions.prof_revision import ProfRevisionActionsCfg, ProfRevisionOSCActionCfg
from ..mdp.commands.prof_revision import ProfRevisionCommandsCfg
from ..mdp.curricula.final import pull_obstacle_penalty_curriculum
from ..mdp.common.prof_revision_state import validate_precision_parameters
from ..mdp.events.prof_final_goal_spawn import ProfFinalGoalSpawnV7EventsCfg
from ..mdp.observation_functions.stabilize_sweep import legacy_clipped_previous_action
from ..mdp.observation_functions.sweep import goal_position_in_root
from ..mdp.observation_functions.prof_final import (
    ordered_obstacle_obbs_in_base, ordered_obstacle_obbs_in_eef, target_obb_in_base,
)
from ..mdp.observations.prof_final import (
    ProfFinalObservationsCfg,
)
from ..mdp.rewards.prof_final_goal_spawn import (
    AfterFinalV1PullV3RewardsCfg, AfterFinalV1PullV4RewardsCfg, AfterFinalV1RewardsCfg, ProfFinalGoalSpawnV7RewardsCfg,
    FinalFastV1PullV6RewardsCfg, FinalFastV1PullV7RewardsCfg, FinalFastV1PullV8RewardsCfg,
)
from ..mdp.terminations.prof_revision import ProfRevisionV0_3TerminationsCfg


@configclass
class ProfFinalGoalSpawnV7EnvCfg(ManagerBasedRLEnvCfg):
    """Standalone V7: four-direction starts, twelve-pad alignment, stronger clutter costs.

    This environment has no project EnvCfg parent. Reusable manager and scene
    components retain the reference task's physical, control and reward contract.
    """

    scene: ProfRevisionShortSceneCfg = ProfRevisionShortSceneCfg(num_envs=2048, env_spacing=2.5)
    observations: ProfFinalObservationsCfg = ProfFinalObservationsCfg()
    actions: ProfRevisionActionsCfg = ProfRevisionActionsCfg()
    commands: ProfRevisionCommandsCfg = ProfRevisionCommandsCfg()
    rewards: ProfFinalGoalSpawnV7RewardsCfg = ProfFinalGoalSpawnV7RewardsCfg()
    terminations: ProfRevisionV0_3TerminationsCfg = ProfRevisionV0_3TerminationsCfg()
    events: ProfFinalGoalSpawnV7EventsCfg = ProfFinalGoalSpawnV7EventsCfg()
    curriculum: dict = {}

    obstacle_observation_slots: int = 16
    max_gray_obstacles: int = 3
    max_white_obstacles: int = 3
    target_bounding_box: bool = False
    goal_success_radius: float = .03
    goal_hold_outer_radius: float | None = None
    debug_initial_ik_bounds: bool = False
    debug_surface_points: bool = False
    obb_minimum_width: float = .02
    obb_minimum_ratio: float = .20
    reach_near_radius: float = .10
    formation_distance_scale: float = .05
    wrist_wrench_observation_limits: tuple = (150., 150., 150., 8., 8., 8.)
    red_margin: float = .023
    rear_offset: float = .02
    gray_padding: float = .065
    viewer: ViewerCfg = ViewerCfg(eye=(3.5, 3.5, 3.5), lookat=(0., 0., .3))

    max_obstacles: int = 6
    placement_clearance: float = .01
    layout_cell_size: float = .005
    layout_geometry_epsilon: float = 1e-6
    reset_ik_backend: str = 'warp'
    timeout_metric_window: int = 10000
    formation_mode: str = 'pad_alignment_mean'
    sweep_force_fade_inner_m: float = .01
    sweep_force_fade_outer_m: float = .03
    sweep_precision_radius_m: float = .06
    sweep_precision_max_multiplier: float = 2.
    target_workspace_inset_m: float = .02
    target_spawn_extra_inset_m: float = 0.
    target_box_debug_vis: bool = True
    reset_recovery_enabled: bool = False
    reset_scene_round_budget: int = 2
    reset_hand_batch_budget: int = 1
    obstacle_free_force_n: float = 5.
    obstacle_free_displacement_m: float = 0.
    obstacle_displacement_scale_m: float = .01
    obstacle_displacement_max_cost: float = 100.
    adaptive_inactive_parking: bool = True
    target_start_center_y_limit_m: float = .35
    sweep_alignment_power: float = 8.
    # Preserve the resolved reference fields, including dormant compatibility
    # settings. The active sampler uses Revision FK/IK, not the legacy bank.
    target_spawn_front_relaxation_m: float = 0.
    goal_spawn_shelf_half_extents_m: tuple = (.20, .455)
    goal_spawn_object_edge_clearance_m: float = .02
    goal_spawn_hand_bottom_clearance_m: tuple = (.01, .02)
    goal_spawn_exterior_hand_front_clearance_m: tuple = (.005, .025)
    goal_spawn_hand_segment_width_m: float = .10
    goal_spawn_target_segment_width_m: float = .08
    goal_spawn_hand_target_distance_m: tuple = (.10, .30)
    goal_spawn_hand_within_shelf_strip: bool = True
    goal_spawn_exterior_either_side: bool = True
    goal_spawn_recovery_batches: int = 4
    goal_spawn_recovery_candidates: int = 64
    goal_spawn_legacy_height_fraction: float = .5
    goal_spawn_retry_until_found: bool = True
    goal_spawn_hand_approach_max_angle_deg: float = 45.
    goal_spawn_hand_approach_max_lateral_m: float = .10

    fast_initial_collision_fk: bool = True
    fast_paired_tactile_projection: bool = True
    fast_contact_sensor_reset: bool = True
    prefetch_reset_scenes: bool = False

    def __post_init__(self):
        if (not math.isfinite(self.target_start_center_y_limit_m)
                or not 0 < self.target_start_center_y_limit_m < .5
                or not math.isfinite(self.sweep_alignment_power) or self.sweep_alignment_power < 1.):
            raise ValueError('Invalid V7 fixed start Y limit or angular power')
        for name in ('obb_minimum_width', 'formation_distance_scale'):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0.:
                raise ValueError(f'{name} must be finite and positive')
        if not math.isfinite(self.obb_minimum_ratio) or not 0. <= self.obb_minimum_ratio <= 1.:
            raise ValueError('obb_minimum_ratio must be in [0,1]')
        if not math.isfinite(self.reach_near_radius) or self.reach_near_radius < 0.:
            raise ValueError('reach_near_radius must be finite and nonnegative')
        self.decimation = 2
        self.episode_length_s = 10.
        self.sim.dt = .01
        self.sim.render_interval = 2
        self.sim.physx.bounce_threshold_velocity = .2
        self.sim.physx.gpu_found_lost_aggregate_pairs_capacity = 2 ** 22
        self.sim.physx.gpu_total_aggregate_pairs_capacity = 16 * 1024 * 16
        self.sim.physx.friction_correlation_distance = .00625
        self.sim.physx.gpu_max_rigid_patch_count = 5 * 2 ** 17
        defaults = self.sim.physics_material
        self.scene.robot.spawn.friction_defaults = defaults.copy()
        self.scene.shelf.spawn.friction_defaults = defaults.copy()
        for obj in self.scene.object_collection.rigid_objects.values():
            obj.spawn.friction_defaults = defaults.copy()
        self.scene.configure_population_capacity(
            self.max_gray_obstacles, self.max_white_obstacles, self.obstacle_observation_slots)
        self.commands.target_goal_pos.goal_radius = self.goal_success_radius
        eef = self.scene.ee_frame.target_frames[0]
        self.actions.arm_action.body_name = eef.prim_path.rsplit('/', 1)[-1]
        self.actions.arm_action.body_offset = ProfRevisionOSCActionCfg.OffsetCfg(
            pos=eef.offset.pos, rot=eef.offset.rot)
        self.scene.robot.actuators['arm'].stiffness = 0.
        self.scene.robot.actuators['arm'].damping = 0.
        self.scene.robot.spawn.sensor_mass = .28
        self.scene.robot.actuators['hand'].effort_limit_sim = 10.
        self.scene.robot.actuators['hand'].velocity_limit_sim = 1.
        self.scene.robot.actuators['arm'].velocity_limit_sim = dict.fromkeys(ARM_JOINT_NAMES, 3.14)
        self.scene.robot.actuators['arm'].effort_limit_sim = dict(zip(
            ARM_JOINT_NAMES, (150., 150., 150., 28., 28., 28.)))
        if self.max_obstacles != self._layout_capacity() or self.reset_ik_backend != 'warp':
            raise ValueError(f'Fast reset requires max_obstacles={self._layout_capacity()} and Warp IK')
        self.max_gray_obstacles = self.max_white_obstacles = None
        self.gray_padding = self.red_margin = self.rear_offset = None

        self.events.object_spawn.params['excluded_x_half_angle'] = 0.
        self.actions.arm_action.class_type = SweepOnlyClippedOSCAction
        self.actions.gripper_action.class_type = NormalizedFingerJointPositionAction
        self.observations.policy.actions.func = legacy_clipped_previous_action
        self.observations.obstacles.initial_positions.func = ordered_obstacle_obbs_in_eef
        self.rewards.obstacle_contact.params = {}
        self.rewards.obstacle_contact.weight = -.12
        self.rewards.wrench_change.params['free_force_change'] = 5.
        self.rewards.wrench_change.params['free_moment_change'] = .3
        self.rewards.wrench_change.weight = -.1
        if self.observations.policy.wrist_wrench is not None:
            self.observations.policy.wrist_wrench.scale = tuple(
                1. / bound for bound in self.wrist_wrench_observation_limits)

        validate_precision_parameters(
            self.sweep_force_fade_inner_m, self.sweep_force_fade_outer_m,
            self.sweep_precision_radius_m, self.sweep_precision_max_multiplier)
        p = self.events.object_spawn.params['ik_params']
        for name in ('initial_x_bounds', 'front_y_bounds'):
            bounds = p[name]
            if (len(bounds) != 2 or not all(math.isfinite(v) for v in bounds)
                    or bounds[1] - bounds[0] <= .002):
                raise ValueError(f'{name} must have finite width greater than 2mm')
        if not math.isfinite(self.target_workspace_inset_m) or self.target_workspace_inset_m < 0:
            raise ValueError('target_workspace_inset_m must be finite and nonnegative')
        if not math.isfinite(self.target_spawn_extra_inset_m) or self.target_spawn_extra_inset_m < 0:
            raise ValueError('target_spawn_extra_inset_m must be finite and nonnegative')
        if (len(p['orientation_bounds_deg']) != 3
                or not all(math.isfinite(v) and 0 <= v <= 30 for v in p['orientation_bounds_deg'])
                or not math.isfinite(p['max_tilt_deg']) or not 0 <= p['max_tilt_deg'] <= 15):
            raise ValueError('Invalid conservative reset orientation bounds')
        if len(p['hand_drive_bounds']) != 6 or any(
                len(v) != 2 or not all(math.isfinite(x) for x in v) or not 0 <= v[0] <= v[1] <= 1
                for v in p['hand_drive_bounds']):
            raise ValueError('hand_drive_bounds must contain six normalized intervals')
        if not math.isfinite(p['hand_self_clearance_m']) or p['hand_self_clearance_m'] < 0:
            raise ValueError('hand_self_clearance_m must be finite and nonnegative')
        exterior = p['outside_x_bounds']
        if (len(exterior) != 2 or not all(math.isfinite(v) for v in exterior)
                or not .2 < exterior[0] < exterior[1]
                or not 0 <= p['outside_y_min_m'] < min(-p['front_y_bounds'][0], p['front_y_bounds'][1])
                or not 0 < p['outside_fraction'] < 1 or p['base_front_margin_m'] <= 0
                or not math.isfinite(p['max_initial_condition']) or p['max_initial_condition'] <= 1):
            raise ValueError('Invalid fixed exterior hand start window or IK quality limit')
        if (not 1 <= self.reset_scene_round_budget <= 128
                or not 1 <= self.reset_hand_batch_budget <= 8
                or not math.isfinite(self.obstacle_free_force_n) or self.obstacle_free_force_n < 0
                or not math.isfinite(self.obstacle_free_displacement_m) or self.obstacle_free_displacement_m < 0
                or not math.isfinite(self.obstacle_displacement_scale_m) or self.obstacle_displacement_scale_m <= 0):
            raise ValueError('Invalid short-call reset budget or obstacle cost parameters')
        if not math.isfinite(self.obstacle_displacement_max_cost) or self.obstacle_displacement_max_cost <= 0:
            raise ValueError('obstacle_displacement_max_cost must be finite and positive')
        for obj in self.scene.object_collection.rigid_objects.values():
            obj.spawn.scale_range = (.9, 1.5)
        self.scene.object_collection.rigid_objects['mass_cylinder'].spawn.kind_override = None

    def _layout_capacity(self):
        return 6


@configclass
class AfterFinalV1EnvCfg(ProfFinalGoalSpawnV7EnvCfg):
    max_obstacles: int = 10
    allow_partial_packing: bool = True
    formation_mode: str = 'fingerprint_alignment'
    rewards: AfterFinalV1RewardsCfg = AfterFinalV1RewardsCfg()

    def _layout_capacity(self):
        return 10


@configclass
class AfterFinalV1TestV0EnvCfg(AfterFinalV1EnvCfg):
    """Only the goal and frozen scene observations use the robot base instead of the EEF."""

    def __post_init__(self):
        super().__post_init__()
        self.observations.policy.goal_pos.func = goal_position_in_root
        self.observations.policy.target_obs_state.func = target_obb_in_base
        self.observations.obstacles.initial_positions.func = ordered_obstacle_obbs_in_base


@configclass
class AfterFinalV1TestV1EnvCfg(AfterFinalV1EnvCfg):
    """Double both obstacle penalties after the parent sets the contact weight."""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.obstacle_contact.weight = -0.24
        self.rewards.obstacle_displacement.weight = -3.0


@configclass
class AfterFinalV1TestV2EnvCfg(AfterFinalV1EnvCfg):
    """Pull toward the robot (+X) with progressively more clutter."""

    pull_half_angle_deg: float = 15.
    obstacle_cap_schedule: tuple = ((5000, 2), (8000, 4), (11000, 6), (14000, 8), (17000, 10))


@configclass
class AfterFinalV1PullV0EnvCfg(AfterFinalV1TestV2EnvCfg):
    reach_near_radius: float = .25


@configclass
class AfterFinalV1PullV1EnvCfg(AfterFinalV1TestV2EnvCfg):
    """Gamma-only experiment. Keep the original 10 cm reach radius."""


@configclass
class AfterFinalV1PullV2EnvCfg(AfterFinalV1TestV2EnvCfg):
    reach_near_radius: float = .25


@configclass
class AfterFinalV1PullV3EnvCfg(AfterFinalV1PullV1EnvCfg):
    """Shared pull layout, reduced hand action-rate cost and calibrated shelf cutoff."""

    rewards: AfterFinalV1PullV3RewardsCfg = AfterFinalV1PullV3RewardsCfg()
    obstacle_cap_schedule: tuple = ((0, 10),)
    right_sector_angle_deg: float = 120.
    right_sector_extra_m: float = .12
    # Seven equal reductions, including the first at 5,000 and the last at 20,000.
    forbidden_radius_schedule: tuple = ((0, 2.),) + tuple(
        (5_000+2_500*i, 2.-1.5*(i+1)/7) for i in range(7)
    )

    def __post_init__(self):
        super().__post_init__()
        # Midpoint of horizontal-hand contact medians (palm up 35 mm, thumb up 45 mm).
        self.terminations.shelf_failure.params['wrist_clearance'] = .040
        stages = self.forbidden_radius_schedule
        if (not stages or stages[0][0] != 0
                or any(b[0] <= a[0] for a, b in zip(stages, stages[1:]))
                or any(not math.isfinite(scale) or scale <= 0 for _, scale in stages)):
            raise ValueError('forbidden_radius_schedule requires increasing starts from 0 and positive scales')
        if not 0 < self.right_sector_angle_deg <= 180:
            raise ValueError('right_sector_angle_deg must be in (0, 180]')
        if not math.isfinite(self.right_sector_extra_m) or self.right_sector_extra_m <= 0:
            raise ValueError('right_sector_extra_m must be finite and positive')
        from ..mdp.common.prof_final_revision_spawn import sample_pull_v5_scene
        self.events.object_spawn.params['scene_sampler'] = sample_pull_v5_scene


@configclass
class AfterFinalV1PullV4EnvCfg(AfterFinalV1PullV3EnvCfg):
    """Test the revised reward weights and linear displacement tail on the same layout."""

    obstacle_displacement_linear_after_m: float = .015
    rewards: AfterFinalV1PullV4RewardsCfg = AfterFinalV1PullV4RewardsCfg()

    def __post_init__(self):
        super().__post_init__()
        if not math.isfinite(self.obstacle_displacement_linear_after_m) or self.obstacle_displacement_linear_after_m <= 0:
            raise ValueError('obstacle_displacement_linear_after_m must be finite and positive')


@configclass
class AfterFinalV1PullV5EnvCfg(AfterFinalV1PullV3EnvCfg):
    """Ramp only Pull-v1's obstacle contact and displacement weights."""

    def __post_init__(self):
        super().__post_init__()
        self.curriculum = pull_obstacle_penalty_curriculum(self.rewards)


# Shelf top view: +X at 6 o'clock, +Y at 3. Aim at 4:45, above the live OBB.
_PULL_REACH_OFFSET_M = (.08 * math.cos(math.radians(37.5)), .08 * math.sin(math.radians(37.5)), .10)


@configclass
class AfterFinalV1PullV3V0EnvCfg(AfterFinalV1PullV3EnvCfg):
    reach_offset_shelf_m: tuple = _PULL_REACH_OFFSET_M


@configclass
class AfterFinalV1PullV4V0EnvCfg(AfterFinalV1PullV4EnvCfg):
    reach_offset_shelf_m: tuple = _PULL_REACH_OFFSET_M


@configclass
class AfterFinalV1PullV5V0EnvCfg(AfterFinalV1PullV5EnvCfg):
    reach_offset_shelf_m: tuple = _PULL_REACH_OFFSET_M


@configclass
class FinalFastV1PullV3V0EnvCfg(AfterFinalV1PullV3V0EnvCfg):
    fast_drl_cost: bool = True


@configclass
class FinalFastV1PullV4V0EnvCfg(AfterFinalV1PullV4V0EnvCfg):
    fast_drl_cost: bool = True


@configclass
class FinalFastV1PullV5V0EnvCfg(AfterFinalV1PullV5V0EnvCfg):
    fast_drl_cost: bool = True


@configclass
class FinalFastV1PullV6EnvCfg(FinalFastV1PullV3V0EnvCfg):
    reach_offset_shelf_m: tuple | None = None
    rewards: FinalFastV1PullV6RewardsCfg = FinalFastV1PullV6RewardsCfg()


@configclass
class FinalFastV1PullV7EnvCfg(FinalFastV1PullV6EnvCfg):
    rewards: FinalFastV1PullV7RewardsCfg = FinalFastV1PullV7RewardsCfg()


@configclass
class FinalFastV1PullV8EnvCfg(FinalFastV1PullV4V0EnvCfg):
    reach_offset_shelf_m: tuple | None = None
    rewards: FinalFastV1PullV8RewardsCfg = FinalFastV1PullV8RewardsCfg()


@configclass
class AfterFinalV2EnvCfg(AfterFinalV1EnvCfg):
    """Anneal only the obstacle radius tested against reserved regions at reset."""

    forbidden_radius_iterations: int = 10_000

    def __post_init__(self):
        super().__post_init__()
        if self.forbidden_radius_iterations <= 0:
            raise ValueError('forbidden_radius_iterations must be positive')
