"""PPO configuration for After-Final-Final."""
from isaaclab.utils import configclass

from .prof_final_ppo_cfg import ProfFinalGoalSpawnV7PPORunnerCfg


@configclass
class AfterFinalFinalV0PPORunnerCfg(ProfFinalGoalSpawnV7PPORunnerCfg):
    experiment_name = 'inspire_sweep_after_final_final_v0'

    def __post_init__(self):
        super().__post_init__()
        self.algorithm.gamma = .995


@configclass
class AfterFinalFinalV0HighFreqPPORunnerCfg(AfterFinalFinalV0PPORunnerCfg):
    experiment_name = 'inspire_sweep_after_final_final_v0_high_freq'


@configclass
class AfterFinalFinalV0AllPPORunnerCfg(AfterFinalFinalV0PPORunnerCfg):
    experiment_name = 'inspire_sweep_after_final_final_v0_all'


@configclass
class AfterFinalFinalV0StablizedPPORunnerCfg(AfterFinalFinalV0PPORunnerCfg):
    experiment_name = 'inspire_sweep_after_final_final_v0_stablized'


@configclass
class AfterFinalFinalV1PPORunnerCfg(AfterFinalFinalV0PPORunnerCfg):
    experiment_name = 'inspire_sweep_after_final_final_v1'


@configclass
class AfterFinalFinalV1ObjectPPORunnerCfg(AfterFinalFinalV1PPORunnerCfg):
    experiment_name = 'inspire_sweep_after_final_final_v1_object'


@configclass
class AfterFinalFinalV1StablizedPPORunnerCfg(AfterFinalFinalV1PPORunnerCfg):
    experiment_name = 'inspire_sweep_after_final_final_v1_stablized'


@configclass
class AfterFinalFinalV3PPORunnerCfg(AfterFinalFinalV1ObjectPPORunnerCfg):
    experiment_name = 'inspire_sweep_after_final_final_v3'

    def __post_init__(self):
        super().__post_init__()
        self.algorithm.gamma = .98
