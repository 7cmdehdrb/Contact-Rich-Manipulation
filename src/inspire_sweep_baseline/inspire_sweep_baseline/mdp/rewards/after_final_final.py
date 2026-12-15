"""Independent reward composition for mixed-direction training."""
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.utils import configclass

from ..reward_functions.after_final_final import direction_reaching, pull_finger_reaching
from ..reward_functions.prof_revision import formation_sweep_progress, precision_sweep_retreat, pull_shelf_failure
from .prof_final_goal_spawn import ProfFinalGoalSpawnV7RewardsCfg


@configclass
class AfterFinalFinalV0RewardsCfg(ProfFinalGoalSpawnV7RewardsCfg):
    sweep_progress = RewTerm(func=formation_sweep_progress, weight=100.)
    sweep_retreat = RewTerm(func=precision_sweep_retreat, weight=-200.)
    contact_formation = None
    shelf_failure = RewTerm(func=pull_shelf_failure, weight=-75.)
    reaching = RewTerm(func=direction_reaching, weight=9.8, params={'pull_scale': .5})
    finger_reaching = RewTerm(func=pull_finger_reaching, weight=15.)
