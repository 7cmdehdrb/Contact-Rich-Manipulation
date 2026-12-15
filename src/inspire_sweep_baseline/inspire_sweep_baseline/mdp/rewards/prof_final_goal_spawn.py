from ..reward_functions.stabilize_sweep import action_limit_excess
from ..reward_functions.prof_revision import formation_sweep_progress, finger_reaching, hook_formation
from ..reward_functions.prof_revision import reaching, contact_formation, precision_sweep_progress, precision_sweep_retreat
from ..reward_functions.prof_revision import combined_action_rate_l2, combined_joint_velocity_l2, pull_shelf_failure
from ..reward_functions.prof_revision import obstacle_all_contact_load, obstacle_obb_displacement_increment
from ..reward_functions.contact_sweep_clutter_fusion import active_object_tilt_cost
from ...assets.robot import HAND_JOINT_NAMES
from ..common.contact_sweep_clutter_fusion import arm_entity
from ..reward_functions.contact_sweep_clutter_fusion import WrenchMagnitudeChangePenalty
from ..reward_functions.sweep import ShelfCollisionPenalty
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass
import math
from ..reward_functions.wrench_refactor_relative_ik_test import holding_shelf_failure

@configclass
class ProfFinalGoalSpawnV7RewardsCfg:
    """After-Final: mean pad alignment and 3x reference obstacle weights."""
    sweep_progress = RewTerm(func=precision_sweep_progress, weight=100.)
    sweep_retreat = RewTerm(func=precision_sweep_retreat, weight=-100.)
    reaching = RewTerm(func=reaching, weight=9.8)
    arm_action_rate = None
    hand_action_rate = None
    arm_joint_velocity = None
    hand_joint_velocity = None
    shelf_collision = RewTerm(func=ShelfCollisionPenalty, weight=-0.5)
    shelf_failure = RewTerm(func=holding_shelf_failure, weight=-3.)
    obstacle_contact = RewTerm(func=obstacle_all_contact_load, weight=-.12)
    wrench_change = RewTerm(func=WrenchMagnitudeChangePenalty, weight=-0.1, params={
        'free_force_change': 5., 'free_moment_change': 0.3,
        'saturation_ratio': 2.5, 'sharpness': 3., 'max_positive_fraction': None,
    })
    object_tilt = RewTerm(func=active_object_tilt_cost, weight=-30., params={'free_angle': math.radians(5.), 'fail_angle': 0.9})
    obstacle_displacement = RewTerm(func=obstacle_obb_displacement_increment, weight=-1.5)
    arm_action_limit = RewTerm(func=action_limit_excess, weight=-3., params={'action_group': 'arm', 'max_cost': 10.})
    hand_action_limit = RewTerm(func=action_limit_excess, weight=-3., params={'action_group': 'hand', 'hand_normalized': True, 'max_cost': 10.})
    # TEMP V6 formation rate ≈0.327; reference-policy V7 mean cos² ≈0.367.
    # 0.85 gives ≈0.312/s, while retaining the old 5*0.1715=0.8575/s ceiling.
    contact_formation = RewTerm(func=contact_formation, weight=0.85)
    action_rate = RewTerm(func=combined_action_rate_l2, weight=-0.03,
                          params={'max_cost_per_group': 100.})
    joint_velocity = RewTerm(func=combined_joint_velocity_l2, weight=-0.03, params={
        'arm_asset_cfg': arm_entity(),
        'hand_asset_cfg': SceneEntityCfg('robot', joint_names=list(HAND_JOINT_NAMES), preserve_order=True),
        'max_cost_per_group': 100.,
    })


@configclass
class AfterFinalV1RewardsCfg(ProfFinalGoalSpawnV7RewardsCfg):
    sweep_progress = RewTerm(func=formation_sweep_progress, weight=100.)
    sweep_retreat = RewTerm(func=precision_sweep_retreat, weight=-200.)
    contact_formation = None


@configclass
class AfterFinalV1PullV3RewardsCfg(AfterFinalV1RewardsCfg):
    """Shared Pull-v3/v4/v5 hand weighting and one-shot shelf failure cost."""

    action_rate = RewTerm(func=combined_action_rate_l2, weight=-.03,
                          params={'max_cost_per_group': 100., 'hand_scale': .5})
    shelf_failure = RewTerm(func=pull_shelf_failure, weight=-75.)


@configclass
class AfterFinalV1PullV4RewardsCfg(AfterFinalV1PullV3RewardsCfg):
    """Keep the parent terms, parameters and progress-to-retreat ratio."""

    def __post_init__(self):
        self.sweep_progress.weight = 150.
        self.sweep_retreat.weight = -300.
        self.reaching.weight = 4.9
        self.action_rate.weight = -.01
        self.joint_velocity.weight = -.015
        self.arm_action_limit.weight = -1.5
        self.hand_action_limit.weight = -1.5


@configclass
class FinalFastV1PullV6RewardsCfg(AfterFinalV1PullV3RewardsCfg):
    reaching = RewTerm(func=reaching, weight=4.9)
    finger_reaching = RewTerm(func=finger_reaching, weight=15.)


@configclass
class FinalFastV1PullV7RewardsCfg(FinalFastV1PullV6RewardsCfg):
    hook_formation = RewTerm(func=hook_formation, weight=.5)


@configclass
class FinalFastV1PullV8RewardsCfg(AfterFinalV1PullV4RewardsCfg):
    finger_reaching = RewTerm(func=finger_reaching, weight=15.)
    hook_formation = RewTerm(func=hook_formation, weight=.5)
