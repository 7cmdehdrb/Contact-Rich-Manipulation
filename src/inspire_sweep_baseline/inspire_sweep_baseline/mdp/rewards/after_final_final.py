"""Independent reward composition for mixed-direction training."""
import math

from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.utils import configclass

from ..reward_functions.after_final_final import direction_reaching, pull_finger_reaching, early_target_tilt, target_tilt_rate
from ..reward_functions.prof_revision import formation_sweep_progress, precision_sweep_retreat, pull_shelf_failure, reaching
from .prof_final_goal_spawn import ProfFinalGoalSpawnV7RewardsCfg


@configclass
class AfterFinalFinalV0RewardsCfg(ProfFinalGoalSpawnV7RewardsCfg):
    sweep_progress = RewTerm(func=formation_sweep_progress, weight=100.)
    sweep_retreat = RewTerm(func=precision_sweep_retreat, weight=-200.)
    contact_formation = None
    shelf_failure = RewTerm(func=pull_shelf_failure, weight=-75.)
    reaching = RewTerm(func=direction_reaching, weight=9.8, params={'pull_scale': .5})
    finger_reaching = RewTerm(func=pull_finger_reaching, weight=15.)


@configclass
class AfterFinalFinalV4RewardsCfg(AfterFinalFinalV0RewardsCfg):
    object_tilt = RewTerm(func=early_target_tilt, weight=-30., params=dict(
        free_angle=math.radians(5.), fail_angle=.9, early_free=math.radians(3.),
        early_full=math.radians(15.), fraction=.20))


@configclass
class AfterFinalFinalV4TiltRateRewardsCfg(AfterFinalFinalV4RewardsCfg):
    target_tilt_rate = RewTerm(func=target_tilt_rate, weight=-3., params=dict(free_rate=1.5, full_rate=3.))


@configclass
class AfterFinalFinalV5RewardsCfg(AfterFinalFinalV4TiltRateRewardsCfg):
    """Use the same EEF approach reward for every direction."""
    reaching = RewTerm(func=reaching, weight=9.8)
    finger_reaching = None
