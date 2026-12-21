"""PPO configuration for After-Final-Final."""
from isaaclab.utils import configclass

from .prof_final_ppo_cfg import ProfFinalFlattenModelCfg, ProfFinalGoalSpawnV7PPORunnerCfg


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


@configclass
class AfterFinalFinalV3WoFTPPORunnerCfg(AfterFinalFinalV3PPORunnerCfg):
    experiment_name = 'inspire_sweep_after_final_final_v3_wo_ft'

    def __post_init__(self):
        super().__post_init__()
        self.actor.raw_observation_dim = self.critic.raw_observation_dim = 102


@configclass
class AfterFinalFinalV3WoTactilePPORunnerCfg(AfterFinalFinalV3PPORunnerCfg):
    experiment_name = 'inspire_sweep_after_final_final_v3_wo_tactile'

    def __post_init__(self):
        super().__post_init__()
        self.actor.raw_observation_dim = self.critic.raw_observation_dim = 91


@configclass
class AfterFinalFinalV3WoSensorPPORunnerCfg(AfterFinalFinalV3PPORunnerCfg):
    experiment_name = 'inspire_sweep_after_final_final_v3_wo_sensor'

    def __post_init__(self):
        super().__post_init__()
        self.actor.raw_observation_dim = self.critic.raw_observation_dim = 85


@configclass
class AfterFinalFinalV3WoEncoderPPORunnerCfg(AfterFinalFinalV3PPORunnerCfg):
    experiment_name = 'inspire_sweep_after_final_final_v3_wo_encoder'

    def __post_init__(self):
        super().__post_init__()
        self.actor = ProfFinalFlattenModelCfg(distribution_cfg=self.actor.distribution_cfg)
        self.critic = ProfFinalFlattenModelCfg()


@configclass
class AfterFinalFinalV4PPORunnerCfg(AfterFinalFinalV3PPORunnerCfg):
    experiment_name = 'inspire_sweep_after_final_final_v4'


@configclass
class AfterFinalFinalV4TiltRatePPORunnerCfg(AfterFinalFinalV4PPORunnerCfg):
    experiment_name = 'inspire_sweep_after_final_final_v4_tilt_rate'


@configclass
class AfterFinalFinalV5PPORunnerCfg(AfterFinalFinalV4TiltRatePPORunnerCfg):
    experiment_name = 'inspire_sweep_after_final_final_v5'


@configclass
class AfterFinalFinalV5WoTactilePPORunnerCfg(AfterFinalFinalV5PPORunnerCfg):
    experiment_name = 'inspire_sweep_after_final_final_v5_wo_tactile'

    def __post_init__(self):
        super().__post_init__()
        self.actor.raw_observation_dim = self.critic.raw_observation_dim = 91


@configclass
class AfterFinalFinalV5WoFTPPORunnerCfg(AfterFinalFinalV5PPORunnerCfg):
    experiment_name = 'inspire_sweep_after_final_final_v5_wo_ft'

    def __post_init__(self):
        super().__post_init__()
        self.actor.raw_observation_dim = self.critic.raw_observation_dim = 102


@configclass
class AfterFinalFinalV5WoSensorPPORunnerCfg(AfterFinalFinalV5PPORunnerCfg):
    experiment_name = 'inspire_sweep_after_final_final_v5_wo_sensor'

    def __post_init__(self):
        super().__post_init__()
        self.actor.raw_observation_dim = self.critic.raw_observation_dim = 85


@configclass
class AfterFinalFinalV5WoEncoderPPORunnerCfg(AfterFinalFinalV5PPORunnerCfg):
    experiment_name = 'inspire_sweep_after_final_final_v5_wo_encoder'

    def __post_init__(self):
        super().__post_init__()
        self.actor = ProfFinalFlattenModelCfg(distribution_cfg=self.actor.distribution_cfg)
        self.critic = ProfFinalFlattenModelCfg()
