"""Independent Prof Revision v0 configuration."""
from isaaclab.envs import ManagerBasedRLEnvCfg, ViewerCfg
from isaaclab.utils import configclass
from ..assets.robot import ARM_JOINT_NAMES
from ..assets.scenes.prof_revision import ProfRevisionSceneCfg, ProfRevisionHardSceneCfg
from ..mdp.actions.prof_revision import ProfRevisionActionsCfg, ProfRevisionOSCActionCfg
from ..mdp.observations.prof_revision import ProfRevisionObservationsCfg
from ..mdp.commands.prof_revision import ProfRevisionCommandsCfg
from ..mdp.rewards.prof_revision import ProfRevisionRewardsCfg, ProfRevisionV1RewardsCfg, ProfRevisionV0_1RewardsCfg, ProfRevisionV0_2RewardsCfg, ProfRevisionV0_3RewardsCfg
from ..mdp.terminations.prof_revision import ProfRevisionTerminationsCfg, ProfRevisionV0_3TerminationsCfg
from ..mdp.events.prof_revision import ProfRevisionEventsCfg, ProfRevisionHardEventsCfg
from ..mdp.events.prof_revision import ProfRevisionV0_3_3IKEventsCfg
from ..mdp.events.prof_revision import ProfRevisionV0_3_3IKV1EventsCfg
from ..mdp.events.prof_revision import ProfRevisionHardV0_3_4IKEventsCfg
from ..mdp.action_functions.wrench_refactor import SweepOnlyClippedOSCAction
from ..mdp.action_functions.sweep_simple import NormalizedFingerJointPositionAction
from ..mdp.observation_functions.stabilize_sweep import legacy_clipped_previous_action
from ..mdp.rewards.prof_revision import ProfRevisionV0_3_2RewardsCfg, ProfRevisionV0_3_3RewardsCfg
from ..mdp.rewards.prof_revision import ProfRevisionV0_3_4RewardsCfg
from ..mdp.common.prof_revision_state import validate_precision_parameters
from ..assets.scenes.prof_revision import ProfRevisionShortSceneCfg
from ..mdp.events.prof_revision import ProfRevisionHardV0_3_4IKV1EventsCfg
from ..mdp.rewards.prof_revision import ProfRevisionHardV0_3_4IKV1RewardsCfg
from ..mdp.rewards.prof_revision import ProfRevisionHardV0_3_4IKV2RewardsCfg
from ..mdp.rewards.prof_revision import ProfRevisionHardV0_3_4IKV3RewardsCfg
from ..mdp.events.prof_revision import ProfRevisionHardV0_3_4IKV3EventsCfg
from ..mdp.events.prof_revision import ProfRevisionHardV0_3_4IKV3_1EventsCfg
from ..mdp.observations.prof_revision import ProfRevisionPerceivedObservationsCfg
from ..mdp.rewards.prof_revision import ProfRevisionHardV0_3_4IKV4RewardsCfg


@configclass
class ProfRevisionEnvCfg(ManagerBasedRLEnvCfg):
    """Initial observed OBB and tactile sweep, without environment inheritance."""
    scene: ProfRevisionSceneCfg = ProfRevisionSceneCfg(num_envs=2048, env_spacing=2.5)
    observations: ProfRevisionObservationsCfg = ProfRevisionObservationsCfg()
    actions: ProfRevisionActionsCfg = ProfRevisionActionsCfg()
    commands: ProfRevisionCommandsCfg = ProfRevisionCommandsCfg()
    rewards: ProfRevisionRewardsCfg = ProfRevisionRewardsCfg()
    terminations: ProfRevisionTerminationsCfg = ProfRevisionTerminationsCfg()
    events: ProfRevisionEventsCfg = ProfRevisionEventsCfg()
    curriculum: dict = {}
    obstacle_observation_slots: int = 16
    # Physical roster compatibility only; Fast placement uses max_obstacles.
    max_gray_obstacles: int = 3
    max_white_obstacles: int = 3
    target_bounding_box: bool = False
    goal_success_radius: float = 0.03
    goal_hold_outer_radius: float | None = None
    debug_initial_ik_bounds: bool = False
    debug_surface_points: bool = False
    obb_minimum_width: float = 0.02
    obb_minimum_ratio: float = 0.20
    reach_near_radius: float = 0.10
    formation_distance_scale: float = 0.05
    wrist_wrench_observation_limits: tuple = (150.0, 150.0, 150.0, 8.0, 8.0, 8.0)
    red_margin: float = 0.023
    rear_offset: float = 0.02
    gray_padding: float = 0.065
    viewer: ViewerCfg = ViewerCfg(eye=(3.5, 3.5, 3.5), lookat=(0.0, 0.0, 0.3))

    max_obstacles: int = 6
    placement_clearance: float = 0.01
    layout_cell_size: float = 0.005
    layout_geometry_epsilon: float = 1e-06
    reset_ik_backend: str = 'warp'
    timeout_metric_window: int = 10000

    def __post_init__(self):
        import math
        for name in ('obb_minimum_width', 'formation_distance_scale'):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0.:
                raise ValueError(f'{name} must be finite and positive')
        if not math.isfinite(self.obb_minimum_ratio) or not 0. <= self.obb_minimum_ratio <= 1.:
            raise ValueError('obb_minimum_ratio must be in [0,1]')
        if not math.isfinite(self.reach_near_radius) or self.reach_near_radius < 0.:
            raise ValueError('reach_near_radius must be finite and nonnegative')
        self.decimation = 2
        self.episode_length_s = 10.0
        self.sim.dt = 0.01
        self.sim.render_interval = 2
        self.sim.physx.bounce_threshold_velocity = 0.2
        self.sim.physx.gpu_found_lost_aggregate_pairs_capacity = 2 ** 25
        self.sim.physx.gpu_total_aggregate_pairs_capacity = 16 * 1024 * 16
        self.sim.physx.friction_correlation_distance = 0.00625
        self.sim.physx.gpu_max_rigid_patch_count = 5 * 2 ** 17
        defaults = self.sim.physics_material
        self.scene.robot.spawn.friction_defaults = defaults.copy()
        self.scene.shelf.spawn.friction_defaults = defaults.copy()
        for obj in self.scene.object_collection.rigid_objects.values():
            obj.spawn.friction_defaults = defaults.copy()
        self.scene.configure_population_capacity(self.max_gray_obstacles, self.max_white_obstacles, self.obstacle_observation_slots)
        self.commands.target_goal_pos.goal_radius = self.goal_success_radius
        eef = self.scene.ee_frame.target_frames[0]
        self.actions.arm_action.body_name = eef.prim_path.rsplit('/', 1)[-1]
        self.actions.arm_action.body_offset = ProfRevisionOSCActionCfg.OffsetCfg(pos=eef.offset.pos, rot=eef.offset.rot)
        self.scene.robot.actuators['arm'].stiffness = 0.0
        self.scene.robot.actuators['arm'].damping = 0.0
        self.scene.robot.spawn.sensor_mass = 0.28
        self.scene.robot.actuators['hand'].effort_limit_sim = 10.0
        self.scene.robot.actuators['hand'].velocity_limit_sim = 1.0
        self.scene.robot.actuators['arm'].velocity_limit_sim = dict.fromkeys(ARM_JOINT_NAMES, 3.14)
        self.scene.robot.actuators['arm'].effort_limit_sim = dict(zip(ARM_JOINT_NAMES, (150.0, 150.0, 150.0, 28.0, 28.0, 28.0)))
        if self.max_obstacles != self._layout_capacity() or self.reset_ik_backend != 'warp':
            raise ValueError(f'Fast reset requires max_obstacles={self._layout_capacity()} and Warp IK')
        self.max_gray_obstacles = self.max_white_obstacles = None
        self.gray_padding = self.red_margin = self.rear_offset = None

        self.events.object_spawn.params['excluded_x_half_angle'] = 0.0
        self.actions.arm_action.class_type = SweepOnlyClippedOSCAction
        self.actions.gripper_action.class_type = NormalizedFingerJointPositionAction
        self.observations.policy.actions.func = legacy_clipped_previous_action
        self.rewards.obstacle_contact.params['free_force'] = 50.0
        self.rewards.obstacle_contact.weight = -0.04
        self.rewards.wrench_change.params['free_force_change'] = 30.0
        self.rewards.wrench_change.params['free_moment_change'] = 3.0
        self.rewards.wrench_change.weight = -0.1
        # Manager order: physical clone -> noise -> runtime axis clip -> scale.
        # The reward callable reads the unscaled physical sample directly.
        self.observations.policy.wrist_wrench.scale = tuple(
            1.0 / bound for bound in self.wrist_wrench_observation_limits
        )

    def _layout_capacity(self):
        return 6


@configclass
class ProfRevisionReach5cmEnvCfg(ProfRevisionEnvCfg):
    """Parent behavior with a five-centimeter Reaching tolerance."""

    reach_near_radius: float = 0.05


@configclass
class ProfRevisionV1EnvCfg(ProfRevisionEnvCfg):
    """Two-sided finger formation and a one-off arm speed termination cost."""

    rewards: ProfRevisionV1RewardsCfg = ProfRevisionV1RewardsCfg()
    formation_mode: str = 'distance_angle_sum'


@configclass
class ProfRevisionV0_1EnvCfg(ProfRevisionEnvCfg):
    """Parent v0 with only the one-off arm speed termination cost added."""

    rewards: ProfRevisionV0_1RewardsCfg = ProfRevisionV0_1RewardsCfg()


@configclass
class ProfRevisionV0_2EnvCfg(ProfRevisionEnvCfg):
    """Neutral contact sides with a gradual arm speed warning and failure cost."""

    rewards: ProfRevisionV0_2RewardsCfg = ProfRevisionV0_2RewardsCfg()

    def __post_init__(self):
        super().__post_init__()
        if (self.rewards.arm_joint_velocity_margin.params['limit_speed']
                != self.terminations.arm_joint_velocity.params['threshold']):
            raise ValueError('Arm speed margin limit must match the termination threshold')


@configclass
class ProfRevisionV0_3EnvCfg(ProfRevisionEnvCfg):
    """Neutral contact sides and a last-arm-link linear-speed cutoff."""

    rewards: ProfRevisionV0_3RewardsCfg = ProfRevisionV0_3RewardsCfg()
    terminations: ProfRevisionV0_3TerminationsCfg = ProfRevisionV0_3TerminationsCfg()


@configclass
class ProfRevisionHardV0_3EnvCfg(ProfRevisionV0_3EnvCfg):
    """Shelf-limited goals, ten obstacles and all eight cooked target shapes."""

    scene: ProfRevisionHardSceneCfg = ProfRevisionHardSceneCfg(num_envs=2048, env_spacing=2.5)
    events: ProfRevisionHardEventsCfg = ProfRevisionHardEventsCfg()
    max_obstacles: int = 10
    layout_cell_size: float = .01

    def _layout_capacity(self):
        return 10


@configclass
class ProfRevisionV0_3_1EnvCfg(ProfRevisionV0_3EnvCfg):
    """v0_3 with v1's finger distance/angle sum and the parent's reward weight."""

    formation_mode: str = 'distance_angle_sum'


@configclass
class ProfRevisionV0_3_2EnvCfg(ProfRevisionV0_3_1EnvCfg):
    """Distance-dependent force influence and precision, with revised reward weights."""

    rewards: ProfRevisionV0_3_2RewardsCfg = ProfRevisionV0_3_2RewardsCfg()
    sweep_force_fade_inner_m: float = 0.03
    sweep_force_fade_outer_m: float = 0.06
    sweep_precision_radius_m: float = 0.06
    sweep_precision_max_multiplier: float = 2.0

    def __post_init__(self):
        super().__post_init__()
        validate_precision_parameters(self.sweep_force_fade_inner_m, self.sweep_force_fade_outer_m,
                                      self.sweep_precision_radius_m, self.sweep_precision_max_multiplier)


@configclass
class ProfRevisionV0_3_3EnvCfg(ProfRevisionV0_3_2EnvCfg):
    """Parent precision environment with a stronger reverse-motion penalty."""

    rewards: ProfRevisionV0_3_3RewardsCfg = ProfRevisionV0_3_3RewardsCfg()


@configclass
class ProfRevisionV0_3_4EnvCfg(ProfRevisionV0_3_3EnvCfg):
    """Contact-aligned Sweep, merged Arm/Hand costs and lower force allowances."""

    rewards: ProfRevisionV0_3_4RewardsCfg = ProfRevisionV0_3_4RewardsCfg()

    def __post_init__(self):
        super().__post_init__()
        # The base environment pins these values in __post_init__; override
        # afterwards so serialized settings and live RewardManager agree.
        self.rewards.obstacle_contact.params['free_force'] = 5.
        self.rewards.wrench_change.params['free_force_change'] = 5.
        self.rewards.wrench_change.params['free_moment_change'] = 0.3


@configclass
class ProfRevisionHardV0_3_3EnvCfg(ProfRevisionV0_3_3EnvCfg):
    """v0_3_3 rewards and control with the existing Hard scene distribution."""

    scene: ProfRevisionHardSceneCfg = ProfRevisionHardSceneCfg(num_envs=2048, env_spacing=2.5)
    events: ProfRevisionHardEventsCfg = ProfRevisionHardEventsCfg()
    max_obstacles: int = 10
    layout_cell_size: float = .01

    def _layout_capacity(self):
        return 10


@configclass
class ProfRevisionV0_3_3IKEnvCfg(ProfRevisionV0_3_3EnvCfg):
    """Parent task with collision-checked continuous front-area joint states."""

    events: ProfRevisionV0_3_3IKEventsCfg = ProfRevisionV0_3_3IKEventsCfg()

    def __post_init__(self):
        import math
        super().__post_init__()
        bounds = self.events.object_spawn.params['ik_params']['front_y_bounds']
        if len(bounds) != 2 or not all(math.isfinite(v) for v in bounds) or bounds[0] >= bounds[1]:
            raise ValueError('front_y_bounds must be a finite ordered interval')


@configclass
class ProfRevisionV0_3_3IKV1EnvCfg(ProfRevisionV0_3_3EnvCfg):
    """Unchanged v0_3_3 task with the approved shelf-interior EEF reset window."""

    events: ProfRevisionV0_3_3IKV1EventsCfg = ProfRevisionV0_3_3IKV1EventsCfg()

    def __post_init__(self):
        import math
        super().__post_init__()
        for name in ('initial_x_bounds', 'front_y_bounds'):
            bounds = self.events.object_spawn.params['ik_params'][name]
            if (len(bounds) != 2 or not all(math.isfinite(v) for v in bounds)
                    or bounds[1]-bounds[0] <= .002):
                raise ValueError(f'{name} must be finite with width greater than 2mm')


@configclass
class ProfRevisionHardV0_3_4IKEnvCfg(ProfRevisionV0_3_4EnvCfg):
    """v0_3_4 rewards with broad starts/goals and collision-checked hand resets.

    Hard here names the wide-workspace variant: the parent's cylinder target,
    six-obstacle capacity, observations, policy and physics are preserved.
    """

    events: ProfRevisionHardV0_3_4IKEventsCfg = ProfRevisionHardV0_3_4IKEventsCfg()
    target_workspace_inset_m: float = .02
    target_spawn_extra_inset_m: float = .06
    target_box_debug_vis: bool = True

    def __post_init__(self):
        import math
        super().__post_init__()
        p = self.events.object_spawn.params['ik_params']
        for name in ('initial_x_bounds', 'front_y_bounds'):
            bounds = p[name]
            if len(bounds) != 2 or not all(math.isfinite(v) for v in bounds) or bounds[1]-bounds[0] <= .002:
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


@configclass
class ProfRevisionHardV0_3_4IKV1EnvCfg(ProfRevisionHardV0_3_4IKEnvCfg):
    scene: ProfRevisionShortSceneCfg = ProfRevisionShortSceneCfg(num_envs=2048, env_spacing=2.5)
    events: ProfRevisionHardV0_3_4IKV1EventsCfg = ProfRevisionHardV0_3_4IKV1EventsCfg()
    rewards: ProfRevisionHardV0_3_4IKV1RewardsCfg = ProfRevisionHardV0_3_4IKV1RewardsCfg()
    reset_recovery_enabled: bool = True
    reset_scene_round_budget: int = 2
    reset_hand_batch_budget: int = 1
    obstacle_free_force_n: float = 5.
    obstacle_free_displacement_m: float = .01
    obstacle_displacement_scale_m: float = .01

    def __post_init__(self):
        super().__post_init__()
        # Parent pins the old force callable's params after RewardCfg creation.
        self.rewards.obstacle_contact.params = {}
        import math
        if (not 1 <= self.reset_scene_round_budget <= 128
                or not 1 <= self.reset_hand_batch_budget <= 8
                or not math.isfinite(self.obstacle_free_force_n) or self.obstacle_free_force_n < 0
                or not math.isfinite(self.obstacle_free_displacement_m) or self.obstacle_free_displacement_m < 0
                or not math.isfinite(self.obstacle_displacement_scale_m) or self.obstacle_displacement_scale_m <= 0):
            raise ValueError('Invalid short-call reset budget or obstacle cost parameters')


@configclass
class ProfRevisionHardV0_3_4IKV2EnvCfg(ProfRevisionHardV0_3_4IKV1EnvCfg):
    """No free displacement; weaker event cost with an episode-wide ceiling."""

    rewards: ProfRevisionHardV0_3_4IKV2RewardsCfg = ProfRevisionHardV0_3_4IKV2RewardsCfg()
    obstacle_free_displacement_m: float = 0.
    obstacle_displacement_max_cost: float = 100.

    def __post_init__(self):
        super().__post_init__()
        import math
        if not math.isfinite(self.obstacle_displacement_max_cost) or self.obstacle_displacement_max_cost <= 0:
            raise ValueError('obstacle_displacement_max_cost must be finite and positive')


@configclass
class ProfRevisionHardV0_3_4IKV3EnvCfg(ProfRevisionHardV0_3_4IKV2EnvCfg):
    """Larger physical objects, reference exterior starts and half damage cost."""

    events: ProfRevisionHardV0_3_4IKV3EventsCfg = ProfRevisionHardV0_3_4IKV3EventsCfg()
    rewards: ProfRevisionHardV0_3_4IKV3RewardsCfg = ProfRevisionHardV0_3_4IKV3RewardsCfg()
    adaptive_inactive_parking: bool = True

    def __post_init__(self):
        super().__post_init__()
        # Cook each physical body at its sampled size before collecting bounds.
        # Startup derives spawn Z, footprint and IK collision checks from them.
        for obj in self.scene.object_collection.rigid_objects.values():
            obj.spawn.scale_range = (.9, 1.5)


@configclass
class ProfRevisionHardV0_3_4IKV3_1EnvCfg(ProfRevisionHardV0_3_4IKV3EnvCfg):
    """Eight target shapes and frozen noisy perception; all v3 physics retained."""

    events: ProfRevisionHardV0_3_4IKV3_1EventsCfg = ProfRevisionHardV0_3_4IKV3_1EventsCfg()
    observations: ProfRevisionPerceivedObservationsCfg = ProfRevisionPerceivedObservationsCfg()

    def __post_init__(self):
        super().__post_init__()
        self.scene.object_collection.rigid_objects['mass_cylinder'].spawn.kind_override = None


@configclass
class ProfRevisionHardV0_3_4IKV4EnvCfg(ProfRevisionHardV0_3_4IKEnvCfg):
    """Original IK displacement, v2/v3 contact loads and v3 initialization."""

    scene: ProfRevisionShortSceneCfg = ProfRevisionShortSceneCfg(num_envs=2048, env_spacing=2.5)
    events: ProfRevisionHardV0_3_4IKV3EventsCfg = ProfRevisionHardV0_3_4IKV3EventsCfg()
    rewards: ProfRevisionHardV0_3_4IKV4RewardsCfg = ProfRevisionHardV0_3_4IKV4RewardsCfg()
    reset_recovery_enabled: bool = True
    reset_scene_round_budget: int = 2
    reset_hand_batch_budget: int = 1
    adaptive_inactive_parking: bool = True
    obstacle_free_force_n: float = 5.
    # ObstacleProtection also exposes displacement diagnostics. The reward
    # itself uses the original current-position cost, not these cached deltas.
    obstacle_free_displacement_m: float = 0.
    obstacle_displacement_scale_m: float = .01
    obstacle_displacement_max_cost: float = 100.

    def __post_init__(self):
        super().__post_init__()
        self.rewards.obstacle_contact.params = {}
        for obj in self.scene.object_collection.rigid_objects.values():
            obj.spawn.scale_range = (.9, 1.5)


@configclass
class _ProfRevisionHardIKFastCfg:
    """Opt-in accelerators; never inherited by the original environment IDs."""

    fast_initial_collision_fk: bool = True
    fast_paired_tactile_projection: bool = True
    fast_contact_sensor_reset: bool = True
    reset_recovery_enabled: bool = True
    reset_scene_round_budget: int = 2
    reset_hand_batch_budget: int = 1
    prefetch_reset_scenes: bool = True

    def __post_init__(self):
        # configclass supplies its own hook even to a field-only mixin.
        # Explicitly continue the concrete parent's full initialization.
        super().__post_init__()


@configclass
class ProfRevisionHardV0_3_4IKFastEnvCfg(_ProfRevisionHardIKFastCfg, ProfRevisionHardV0_3_4IKEnvCfg):
    """Accelerated child of ProfRevisionHardV0_3_4IKEnvCfg; keep all parent task terms."""


@configclass
class ProfRevisionHardV0_3_4IKV1FastEnvCfg(_ProfRevisionHardIKFastCfg, ProfRevisionHardV0_3_4IKV1EnvCfg):
    """Accelerated child of ProfRevisionHardV0_3_4IKV1EnvCfg; keep all parent task terms."""


@configclass
class ProfRevisionHardV0_3_4IKV2FastEnvCfg(_ProfRevisionHardIKFastCfg, ProfRevisionHardV0_3_4IKV2EnvCfg):
    """Accelerated child of ProfRevisionHardV0_3_4IKV2EnvCfg; keep all parent task terms."""


@configclass
class ProfRevisionHardV0_3_4IKV3FastEnvCfg(_ProfRevisionHardIKFastCfg, ProfRevisionHardV0_3_4IKV3EnvCfg):
    """Accelerated child of ProfRevisionHardV0_3_4IKV3EnvCfg; keep all parent task terms."""


@configclass
class ProfRevisionHardV0_3_4IKV3_1FastEnvCfg(_ProfRevisionHardIKFastCfg, ProfRevisionHardV0_3_4IKV3_1EnvCfg):
    """Accelerated child of ProfRevisionHardV0_3_4IKV3_1EnvCfg; keep all parent task terms."""


@configclass
class ProfRevisionHardV0_3_4IKV4FastEnvCfg(_ProfRevisionHardIKFastCfg, ProfRevisionHardV0_3_4IKV4EnvCfg):
    """Accelerated child of ProfRevisionHardV0_3_4IKV4EnvCfg; keep all parent task terms."""
