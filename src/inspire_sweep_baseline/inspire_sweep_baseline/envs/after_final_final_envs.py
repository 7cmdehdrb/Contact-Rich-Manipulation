"""Mixed-direction After-Final-Final tasks with a standalone manager configuration."""
import math

from isaaclab.envs import ManagerBasedRLEnvCfg, ViewerCfg
from isaaclab.utils import configclass

from ..assets.revision_spawners import TunedRevisionRobotSpawnerCfg, spawn_v1_objects, spawn_v4_objects, spawn_v5_objects
from ..assets.scenes.prof_revision import ProfRevisionShortSceneCfg
from ..mdp.actions.prof_revision import ProfRevisionActionsCfg
from ..mdp.commands.prof_revision import ProfRevisionCommandsCfg
from ..mdp.common.prof_final_revision_spawn import sample_all_spawn_scene, sample_motion_spawn_scene
from ..mdp.curricula.after_final_final import (
    after_final_final_curriculum, lateral_spawn_curriculum, motion_curriculum, v3_curriculum,
)
from ..mdp.events.prof_final_goal_spawn import ProfFinalGoalSpawnV7EventsCfg
from ..mdp.observations.prof_final import (
    ProfFinalObservationsCfg, ProfFinalWoFTObservationsCfg, ProfFinalWoFTTactileObservationsCfg,
    ProfFinalWoTactileObservationsCfg,
)
from ..mdp.common.prof_final_spawn_observer import observe_retryable_volume_batch
from ..mdp.rewards.after_final_final import (
    AfterFinalFinalV0RewardsCfg, AfterFinalFinalV4RewardsCfg, AfterFinalFinalV4TiltRateRewardsCfg,
    AfterFinalFinalV5RewardsCfg,
)
from ..mdp.termination_functions.prof_revision import profile_object_fall_or_tilt
from ..mdp.terminations.prof_revision import ProfRevisionV0_3TerminationsCfg
from .prof_final_goal_spawn_envs import ProfFinalGoalSpawnV7EnvCfg


@configclass
class AfterFinalFinalV0EnvCfg(ManagerBasedRLEnvCfg):
    """Keep the full goal distribution. Classify the accepted command once per reset."""

    scene: ProfRevisionShortSceneCfg = ProfRevisionShortSceneCfg(num_envs=2048, env_spacing=2.5)
    observations: ProfFinalObservationsCfg = ProfFinalObservationsCfg()
    actions: ProfRevisionActionsCfg = ProfRevisionActionsCfg()
    commands: ProfRevisionCommandsCfg = ProfRevisionCommandsCfg()
    rewards: AfterFinalFinalV0RewardsCfg = AfterFinalFinalV0RewardsCfg()
    terminations: ProfRevisionV0_3TerminationsCfg = ProfRevisionV0_3TerminationsCfg()
    events: ProfFinalGoalSpawnV7EventsCfg = ProfFinalGoalSpawnV7EventsCfg()
    curriculum: dict = after_final_final_curriculum()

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

    max_obstacles: int = 10
    allow_partial_packing: bool = True
    placement_clearance: float = .01
    layout_cell_size: float = .005
    layout_geometry_epsilon: float = 1e-6
    reset_ik_backend: str = 'warp'
    timeout_metric_window: int = 10000
    formation_mode: str = 'fingerprint_alignment'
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

    fast_drl_cost: bool = True
    # pull_half_angle_deg would constrain the command sampler to Pull only.
    pull_reach_half_angle_deg: float = 15.
    right_sector_angle_deg: float = 120.
    right_sector_extra_m: float = .12

    def _layout_capacity(self):
        return 10

    def __post_init__(self):
        # Reuse the existing physical/OSC and sensor setup with our own manager components.
        ProfFinalGoalSpawnV7EnvCfg.__post_init__(self)
        self.terminations.shelf_failure.params['wrist_clearance'] = .030
        if not 0 < self.pull_reach_half_angle_deg < 90:
            raise ValueError('Invalid Pull half angle')
        if not 0 < self.right_sector_angle_deg <= 180:
            raise ValueError('Invalid right sector angle')
        if not math.isfinite(self.right_sector_extra_m) or self.right_sector_extra_m <= 0:
            raise ValueError('Invalid right sector clearance')
        # Scene setup sets the reference contact cost. Serialize the actual starting weights.
        for term in self.curriculum.values():
            if 'term_name' in term.params:
                getattr(self.rewards, term.params['term_name']).weight = term.params['points'][0][1]


@configclass
class AfterFinalFinalV0HighFreqEnvCfg(AfterFinalFinalV0EnvCfg):
    """Run four 400 Hz physics steps for each 100 Hz policy action."""

    def __post_init__(self):
        super().__post_init__()
        self.sim.dt = 1.0 / 400
        self.decimation = 4


@configclass
class AfterFinalFinalV0AllEnvCfg(AfterFinalFinalV0EnvCfg):
    """Add goal-side starts only for lateral commands at the original 100/50 Hz."""

    def __post_init__(self):
        super().__post_init__()
        self.curriculum.update(lateral_spawn_curriculum())
        self.events.object_spawn.params['scene_sampler'] = sample_all_spawn_scene


@configclass
class AfterFinalFinalV0StablizedEnvCfg(AfterFinalFinalV0EnvCfg):
    """Apply the tight_tgs final_ex0 contact settings at the original 100/50 Hz."""

    def __post_init__(self):
        super().__post_init__()
        # The velocity iteration cap is scene-wide, including the articulation.
        self.sim.physx.enable_external_forces_every_iteration = True
        self.sim.physx.max_velocity_iteration_count = 0
        # Configure all target and obstacle prototypes before the scene is built.
        for asset in self.scene.object_collection.rigid_objects.values():
            asset.spawn.rigid_props.max_depenetration_velocity = 1.0
            asset.spawn.collision_props.contact_offset = .005


@configclass
class AfterFinalFinalV1EnvCfg(AfterFinalFinalV0EnvCfg):
    """Keep Fast physics and PPO settings. Only new episodes use updated spawn limits."""

    sweep_motion_steps: int = 4
    curriculum: dict = motion_curriculum()

    def __post_init__(self):
        super().__post_init__()
        self.events.object_spawn.params.update(scene_sampler=sample_motion_spawn_scene, retry_occluded_target=True)


@configclass
class AfterFinalFinalV1ObjectEnvCfg(AfterFinalFinalV1EnvCfg):
    """Extend both roles to ten shapes without changing the 17 physical slots."""

    def __post_init__(self):
        super().__post_init__()
        for obj in self.scene.object_collection.rigid_objects.values():
            obj.spawn.func = spawn_v1_objects
            obj.spawn.kind_override = None


@configclass
class AfterFinalFinalV3EnvCfg(AfterFinalFinalV1ObjectEnvCfg):
    """Ten shapes, fixed penalties and a capped hand-start curriculum."""

    curriculum: dict = v3_curriculum()

    def __post_init__(self):
        super().__post_init__()
        self.rewards.action_rate.weight = -.03
        self.rewards.obstacle_contact.weight = -.12
        self.rewards.obstacle_displacement.weight = -1.5
        self.terminations.object_fall_or_tilt.func = profile_object_fall_or_tilt


@configclass
class AfterFinalFinalV3WoFTEnvCfg(AfterFinalFinalV3EnvCfg):
    observations: ProfFinalWoFTObservationsCfg = ProfFinalWoFTObservationsCfg()


@configclass
class AfterFinalFinalV3WoTactileEnvCfg(AfterFinalFinalV3EnvCfg):
    observations: ProfFinalWoTactileObservationsCfg = ProfFinalWoTactileObservationsCfg()


@configclass
class AfterFinalFinalV3WoSensorEnvCfg(AfterFinalFinalV3EnvCfg):
    observations: ProfFinalWoFTTactileObservationsCfg = ProfFinalWoFTTactileObservationsCfg()


@configclass
class AfterFinalFinalV3WoEncoderEnvCfg(AfterFinalFinalV3EnvCfg):
    """Keep both observation groups intact. The PPO models consume the slots directly."""


@configclass
class AfterFinalFinalV1StablizedEnvCfg(AfterFinalFinalV1EnvCfg):
    """Use the nine-body contact-box g1_03 settings with the articulated Inspire hand."""

    def __post_init__(self):
        super().__post_init__()
        # v1 already uses TGS, 10 ms, CCD off and scene stabilization off.
        ph = self.sim.physx
        ph.min_position_iteration_count = ph.max_position_iteration_count = 16
        ph.min_velocity_iteration_count = ph.max_velocity_iteration_count = 0
        ph.enable_external_forces_every_iteration = True
        ph.friction_correlation_distance = .004
        ph.friction_offset_threshold = .020
        ph.bounce_threshold_velocity = .5

        # The recorded Tuned run needed the full found/lost buffer to avoid missed contacts.
        ph.gpu_max_rigid_contact_count = 2**21
        ph.gpu_max_rigid_patch_count = 2**17
        ph.gpu_found_lost_pairs_capacity = 2**21
        ph.gpu_found_lost_aggregate_pairs_capacity = 2**20
        ph.gpu_total_aggregate_pairs_capacity = 2**16
        ph.gpu_collision_stack_size = ph.gpu_heap_capacity = 2**25
        ph.gpu_temp_buffer_capacity = 2**23

        robot = self.scene.robot
        robot.spawn = TunedRevisionRobotSpawnerCfg(
            **{key: value for key, value in vars(robot.spawn).items() if key != 'func'}
        )
        body = robot.spawn.hand_rigid_props
        collision = robot.spawn.hand_collision_props
        # Iterations and sleep are articulation-wide. The scene caps velocity iterations at zero.
        root = robot.spawn.articulation_props
        root.solver_position_iteration_count = body.solver_position_iteration_count
        root.solver_velocity_iteration_count = body.solver_velocity_iteration_count
        root.sleep_threshold = body.sleep_threshold
        root.stabilization_threshold = body.stabilization_threshold
        for asset in self.scene.object_collection.rigid_objects.values():
            # Retain v1 gravity management for inactive slots and all other spawn flags.
            asset.spawn.rigid_props = asset.spawn.rigid_props.replace(
                **{key: value for key, value in body.to_dict().items() if value is not None}
            )
            asset.spawn.collision_props.contact_offset = collision.contact_offset
            asset.spawn.collision_props.rest_offset = collision.rest_offset


@configclass
class AfterFinalFinalV4EnvCfg(AfterFinalFinalV3EnvCfg):
    """Bottom-based sweep and six target profiles with early tilt feedback."""

    rewards: AfterFinalFinalV4RewardsCfg = AfterFinalFinalV4RewardsCfg()

    def __post_init__(self):
        super().__post_init__()
        for obj in self.scene.object_collection.rigid_objects.values():
            obj.spawn.func = spawn_v4_objects
        self.events.object_spawn.params.update(
            scene_observer=observe_retryable_volume_batch, retry_occluded_target=True)


@configclass
class AfterFinalFinalV4TiltRateEnvCfg(AfterFinalFinalV4EnvCfg):
    rewards: AfterFinalFinalV4TiltRateRewardsCfg = AfterFinalFinalV4TiltRateRewardsCfg()


@configclass
class AfterFinalFinalV5EnvCfg(AfterFinalFinalV4TiltRateEnvCfg):
    """Twelve shared shapes and direction-independent reaching."""
    rewards: AfterFinalFinalV5RewardsCfg = AfterFinalFinalV5RewardsCfg()

    def __post_init__(self):
        super().__post_init__()
        for obj in self.scene.object_collection.rigid_objects.values():
            obj.spawn.func = spawn_v5_objects


@configclass
class AfterFinalFinalV5WoTactileEnvCfg(AfterFinalFinalV5EnvCfg):
    observations: ProfFinalWoTactileObservationsCfg = ProfFinalWoTactileObservationsCfg()


@configclass
class AfterFinalFinalV5WoFTEnvCfg(AfterFinalFinalV5EnvCfg):
    observations: ProfFinalWoFTObservationsCfg = ProfFinalWoFTObservationsCfg()


@configclass
class AfterFinalFinalV5WoSensorEnvCfg(AfterFinalFinalV5EnvCfg):
    observations: ProfFinalWoFTTactileObservationsCfg = ProfFinalWoFTTactileObservationsCfg()


@configclass
class AfterFinalFinalV5WoEncoderEnvCfg(AfterFinalFinalV5EnvCfg):
    """Keep all observations. Only the actor and critic input layers change."""
