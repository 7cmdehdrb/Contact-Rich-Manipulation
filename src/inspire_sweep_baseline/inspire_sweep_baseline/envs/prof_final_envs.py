"""Independent Prof Final composition and observation-only sensor ablations."""

import math

from isaaclab.envs import ManagerBasedRLEnvCfg, ViewerCfg
from isaaclab.utils import configclass

from ..assets.robot import ARM_JOINT_NAMES
from ..assets.scenes.prof_revision import ProfRevisionShortSceneCfg
from ..mdp.action_functions.sweep_simple import NormalizedFingerJointPositionAction
from ..mdp.action_functions.wrench_refactor import SweepOnlyClippedOSCAction
from ..mdp.actions.prof_revision import ProfRevisionActionsCfg, ProfRevisionOSCActionCfg
from ..mdp.commands.prof_revision import ProfRevisionCommandsCfg
from ..mdp.common.prof_revision_state import validate_precision_parameters
from ..mdp.events.prof_final import ProfFinalEventsCfg, ProfFinalGoalSpawnEventsCfg, ProfFinalGoalSpawnV2EventsCfg, ProfFinalGoalSpawnV5EventsCfg
from ..mdp.events.prof_final import ProfFinalGoalSpawnV6EventsCfg
from ..mdp.observation_functions.stabilize_sweep import legacy_clipped_previous_action
from ..mdp.observations.prof_final import (
    ProfFinalObservationsCfg,
    ProfFinalWoFTObservationsCfg,
    ProfFinalWoFTTactileObservationsCfg,
    ProfFinalWoTactileObservationsCfg,
)
from ..mdp.rewards.prof_revision import ProfRevisionHardV0_3_4IKV3RewardsCfg
from ..mdp.terminations.prof_revision import ProfRevisionV0_3TerminationsCfg


@configclass
class ProfFinalEnvCfg(ManagerBasedRLEnvCfg):
    """Resolved IK-v3-1 task with Fast execution and upright perceived OBBs.

    This environment has no project EnvCfg parent. Reusable manager and scene
    components retain the reference task's physical, control and reward contract.
    """

    scene: ProfRevisionShortSceneCfg = ProfRevisionShortSceneCfg(num_envs=2048, env_spacing=2.5)
    observations: ProfFinalObservationsCfg = ProfFinalObservationsCfg()
    actions: ProfRevisionActionsCfg = ProfRevisionActionsCfg()
    commands: ProfRevisionCommandsCfg = ProfRevisionCommandsCfg()
    rewards: ProfRevisionHardV0_3_4IKV3RewardsCfg = ProfRevisionHardV0_3_4IKV3RewardsCfg()
    terminations: ProfRevisionV0_3TerminationsCfg = ProfRevisionV0_3TerminationsCfg()
    events: ProfFinalEventsCfg = ProfFinalEventsCfg()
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
    formation_mode: str = 'distance_angle_sum'
    sweep_force_fade_inner_m: float = .03
    sweep_force_fade_outer_m: float = .06
    sweep_precision_radius_m: float = .06
    sweep_precision_max_multiplier: float = 2.
    target_workspace_inset_m: float = .02
    target_spawn_extra_inset_m: float = .06
    target_box_debug_vis: bool = True
    reset_recovery_enabled: bool = True
    reset_scene_round_budget: int = 2
    reset_hand_batch_budget: int = 1
    obstacle_free_force_n: float = 5.
    obstacle_free_displacement_m: float = 0.
    obstacle_displacement_scale_m: float = .01
    obstacle_displacement_max_cost: float = 100.
    adaptive_inactive_parking: bool = True

    fast_initial_collision_fk: bool = True
    fast_paired_tactile_projection: bool = True
    fast_contact_sensor_reset: bool = True
    prefetch_reset_scenes: bool = True

    def __post_init__(self):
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
        self.sim.physx.gpu_found_lost_aggregate_pairs_capacity = 2 ** 25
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
        self.rewards.obstacle_contact.params = {}
        self.rewards.obstacle_contact.weight = -.04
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
class ProfFinalWoFTEnvCfg(ProfFinalEnvCfg):
    """Prof Final with wrist F/T omitted from actor and critic observations."""

    observations: ProfFinalWoFTObservationsCfg = ProfFinalWoFTObservationsCfg()


@configclass
class ProfFinalWoTactileEnvCfg(ProfFinalEnvCfg):
    """Prof Final with tactile omitted from actor and critic observations."""

    observations: ProfFinalWoTactileObservationsCfg = ProfFinalWoTactileObservationsCfg()


@configclass
class ProfFinalWoFTTactileEnvCfg(ProfFinalEnvCfg):
    """Prof Final with both sensor groups omitted from observations."""

    observations: ProfFinalWoFTTactileObservationsCfg = ProfFinalWoFTTactileObservationsCfg()


@configclass
class ProfFinalGoalSpawnEnvCfg(ProfFinalEnvCfg):
    """Goal-dependent shelf hand domain and best-effort sixteen-body clutter."""

    events: ProfFinalGoalSpawnEventsCfg = ProfFinalGoalSpawnEventsCfg()
    max_obstacles: int = 16
    target_spawn_extra_inset_m: float = 0.
    reset_recovery_enabled: bool = False
    prefetch_reset_scenes: bool = False
    goal_spawn_shelf_half_extents_m: tuple = (.20, .455)
    goal_spawn_object_edge_clearance_m: float = .02
    goal_spawn_hand_bottom_clearance_m: tuple = (.01, .02)
    goal_spawn_exterior_hand_front_clearance_m: tuple = (.005, .025)

    def _layout_capacity(self):
        return 16

    def __post_init__(self):
        super().__post_init__()
        self.events.object_spawn.params.update(min_goal_distance=.07, max_goal_distance=.20)
        p = self.events.object_spawn.params['ik_params']
        p.update(initial_x_bounds=(-.18, .18), front_y_bounds=(-.48, .48),
                 outside_fraction=.2, outside_reference=True, opposite_push_side=False,
                 outside_x_bounds=(.30, .40),
                 hand_drive_bounds=((0., 0.),)*6)


@configclass
class ProfFinalGoalSpawnV1EnvCfg(ProfFinalEnvCfg):
    """Direct Final child: goal-conditioned spawning with zero to five obstacles.

    The 17-body pool and 16 observation slots are retained. The five-obstacle
    cap limits requested physical population; bounded packing may place fewer.
    Keep GoalSpawn-v0's configuration and population distribution unchanged.
    """

    events: ProfFinalGoalSpawnEventsCfg = ProfFinalGoalSpawnEventsCfg()
    max_obstacles: int = 5
    target_spawn_extra_inset_m: float = 0.
    reset_recovery_enabled: bool = False
    prefetch_reset_scenes: bool = False
    goal_spawn_shelf_half_extents_m: tuple = (.20, .455)
    goal_spawn_object_edge_clearance_m: float = .02
    goal_spawn_hand_bottom_clearance_m: tuple = (.01, .02)
    goal_spawn_exterior_hand_front_clearance_m: tuple = (.005, .025)

    def _layout_capacity(self):
        return 5

    def __post_init__(self):
        super().__post_init__()
        self.events.object_spawn.params.update(min_goal_distance=.07, max_goal_distance=.20)
        p = self.events.object_spawn.params['ik_params']
        p.update(initial_x_bounds=(-.18, .18), front_y_bounds=(-.48, .48),
                 outside_fraction=.2, outside_reference=True, opposite_push_side=False,
                 outside_x_bounds=(.30, .40),
                 hand_drive_bounds=((0., 0.),)*6)


@configclass
class ProfFinalGoalSpawnV1WoFTEnvCfg(ProfFinalGoalSpawnV1EnvCfg):
    """GoalSpawn-v1 with only the six F/T observation inputs removed."""

    observations: ProfFinalWoFTObservationsCfg = ProfFinalWoFTObservationsCfg()


@configclass
class ProfFinalGoalSpawnV1WoTactileEnvCfg(ProfFinalGoalSpawnV1EnvCfg):
    """GoalSpawn-v1 with only the seventeen tactile observation inputs removed."""

    observations: ProfFinalWoTactileObservationsCfg = ProfFinalWoTactileObservationsCfg()


@configclass
class ProfFinalGoalSpawnV1WoFTTactileEnvCfg(ProfFinalGoalSpawnV1EnvCfg):
    """GoalSpawn-v1 with both sensor observation terms removed."""

    observations: ProfFinalWoFTTactileObservationsCfg = ProfFinalWoFTTactileObservationsCfg()


@configclass
class ProfFinalGoalSpawnV2EnvCfg(ProfFinalGoalSpawnV1EnvCfg):
    """V1 with finite-width hand/target swept regions in obstacle placement."""

    events: ProfFinalGoalSpawnV2EventsCfg = ProfFinalGoalSpawnV2EventsCfg()
    goal_spawn_hand_segment_width_m: float = .10
    goal_spawn_target_segment_width_m: float = .08
    goal_spawn_hand_target_distance_m: tuple = (.10, .30)
    goal_spawn_hand_within_shelf_strip: bool = True
    goal_spawn_exterior_either_side: bool = True
    goal_spawn_recovery_batches: int = 4
    goal_spawn_recovery_candidates: int = 64

    def __post_init__(self):
        super().__post_init__()
        self.events.object_spawn.params['max_goal_distance'] = .15


@configclass
class ProfFinalGoalSpawnV3EnvCfg(ProfFinalGoalSpawnV2EnvCfg):
    """V2 placement with ten obstacles, Final hand flexion and mixed heights."""

    max_obstacles: int = 10
    goal_spawn_legacy_height_fraction: float = .5

    def _layout_capacity(self):
        return 10

    def __post_init__(self):
        super().__post_init__()
        self.events.object_spawn.params['ik_params']['hand_drive_bounds'] = (
            (0., .3), (0., .55), (0., .55), (0., .55), (0., .5), (0., .15))


@configclass
class ProfFinalGoalSpawnV4EnvCfg(ProfFinalGoalSpawnV3EnvCfg):
    """V3 with aligned approaches and start inset 6cm (robot-side 4cm)."""

    target_spawn_extra_inset_m: float = .06
    target_spawn_front_relaxation_m: float = .02
    goal_spawn_retry_until_found: bool = True
    goal_spawn_hand_approach_max_angle_deg: float = 45.
    goal_spawn_hand_approach_max_lateral_m: float = .10

    def __post_init__(self):
        super().__post_init__()
        import math
        if (not math.isfinite(self.target_spawn_front_relaxation_m)
                or not 0 <= self.target_spawn_front_relaxation_m <= self.target_spawn_extra_inset_m):
            raise ValueError('V4 front relaxation must be within the extra start inset')
        if (not math.isfinite(self.goal_spawn_hand_approach_max_angle_deg)
                or not 0 < self.goal_spawn_hand_approach_max_angle_deg <= 90
                or not math.isfinite(self.goal_spawn_hand_approach_max_lateral_m)
                or self.goal_spawn_hand_approach_max_lateral_m <= 0):
            raise ValueError('Invalid V4 hand approach limits')
        self.events.object_spawn.params.update(min_goal_distance=.05, max_goal_distance=.15)


@configclass
class ProfFinalGoalSpawnV3WoFTEnvCfg(ProfFinalGoalSpawnV3EnvCfg):
    """V3 with only the six F/T inputs removed from Actor and Critic."""

    observations: ProfFinalWoFTObservationsCfg = ProfFinalWoFTObservationsCfg()


@configclass
class ProfFinalGoalSpawnV3WoTactileEnvCfg(ProfFinalGoalSpawnV3EnvCfg):
    """V3 with only the seventeen tactile inputs removed."""

    observations: ProfFinalWoTactileObservationsCfg = ProfFinalWoTactileObservationsCfg()


@configclass
class ProfFinalGoalSpawnV3WoFTTactileEnvCfg(ProfFinalGoalSpawnV3EnvCfg):
    """V3 with both sensor observation terms removed."""

    observations: ProfFinalWoFTTactileObservationsCfg = ProfFinalWoFTTactileObservationsCfg()


@configclass
class ProfFinalGoalSpawnV5EnvCfg(ProfFinalGoalSpawnV4EnvCfg):
    """V4 task contract with the approved Revision-style random-yaw spawn."""

    events: ProfFinalGoalSpawnV5EventsCfg = ProfFinalGoalSpawnV5EventsCfg()
    max_obstacles: int = 6
    target_spawn_extra_inset_m: float = 0.
    target_spawn_front_relaxation_m: float = 0.

    def _layout_capacity(self):
        return 6

    def __post_init__(self):
        super().__post_init__()
        # Restore precisely the Revision IK-v3-1 hand rule shown in the HTML.
        from ..mdp.events.prof_revision import ProfRevisionHardV0_3_4IKV3_1EventsCfg
        self.events.object_spawn.params['ik_params'] = ProfRevisionHardV0_3_4IKV3_1EventsCfg().object_spawn.params['ik_params']
        self.events.object_spawn.params.update(spawn_radius=None, min_goal_distance=.05, max_goal_distance=.15)


@configclass
class ProfFinalGoalSpawnV6EnvCfg(ProfFinalGoalSpawnV5EnvCfg):
    """V5 with circumcircle X bounds, fixed start Y and sharper force alignment."""

    events: ProfFinalGoalSpawnV6EventsCfg = ProfFinalGoalSpawnV6EventsCfg()
    target_start_center_y_limit_m: float = .35
    sweep_force_fade_inner_m: float = .01
    sweep_force_fade_outer_m: float = .03
    sweep_alignment_power: float = 8.

    def __post_init__(self):
        super().__post_init__()
        # Same contacts/solver; reserve less unused broadphase GPU memory.
        # Verified with native 2048-env training and identical policy updates.
        self.sim.physx.gpu_found_lost_aggregate_pairs_capacity = 2 ** 22
        if (not math.isfinite(self.target_start_center_y_limit_m)
                or not 0 < self.target_start_center_y_limit_m < .5
                or not math.isfinite(self.sweep_alignment_power) or self.sweep_alignment_power < 1.):
            raise ValueError('Invalid V6 fixed start Y limit or angular power')


@configclass
class ProfFinalGoalSpawnV6TestV1EnvCfg(ProfFinalGoalSpawnV6EnvCfg):
    """V6 task unchanged; the runner supplies flattened obstacle observations."""


@configclass
class ProfFinalGoalSpawnV6TestV2EnvCfg(ProfFinalGoalSpawnV6EnvCfg):
    """V6 task unchanged; the runner uses LeakyReLU obstacle encoders."""


@configclass
class ProfFinalGoalSpawnV5WoFTEnvCfg(ProfFinalGoalSpawnV5EnvCfg):
    """V5 with only the six F/T inputs removed from Actor and Critic."""

    observations: ProfFinalWoFTObservationsCfg = ProfFinalWoFTObservationsCfg()


@configclass
class ProfFinalGoalSpawnV5WoTactileEnvCfg(ProfFinalGoalSpawnV5EnvCfg):
    """V5 with only the seventeen tactile inputs removed."""

    observations: ProfFinalWoTactileObservationsCfg = ProfFinalWoTactileObservationsCfg()


@configclass
class ProfFinalGoalSpawnV5WoFTTactileEnvCfg(ProfFinalGoalSpawnV5EnvCfg):
    """V5 with both sensor observation terms removed."""

    observations: ProfFinalWoFTTactileObservationsCfg = ProfFinalWoFTTactileObservationsCfg()
