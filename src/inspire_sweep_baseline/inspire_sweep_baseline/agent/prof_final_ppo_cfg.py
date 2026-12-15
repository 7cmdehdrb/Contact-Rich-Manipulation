"""Prof-Final PPO and sensor ablations with the ik-v3-1 hyperparameters."""
from dataclasses import MISSING

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg


@configclass
class ProfFinalModelCfg(RslRlMLPModelCfg):
    class_name = 'inspire_sweep_baseline.agent.prof_final_models:ProfFinalModel'
    hidden_dims = [256, 128, 64]
    activation = 'elu'
    obs_normalization = False
    obstacle_group: str = 'obstacles'
    encoder_hidden_dims: list[int] = [128, 64, 32]
    obstacle_observation_slots: int = 16
    embedding_dim: int = 16
    encoder_activation: str = 'relu'
    raw_observation_dim: int = 108


@configclass
class ProfFinalPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    class_name = 'CurriculumOnPolicyRunner'
    clip_actions = None
    num_steps_per_env = 36
    max_iterations = 90000
    save_interval = 50
    experiment_name = 'inspire_sweep_prof_final_v0'
    run_name = ''
    obs_groups = {'actor': ['policy', 'obstacles'], 'critic': ['policy', 'obstacles']}
    policy = MISSING
    actor = ProfFinalModelCfg(distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0))
    critic = ProfFinalModelCfg()
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0, use_clipped_value_loss=True, clip_param=0.2,
        entropy_coef=0.005, num_learning_epochs=8, num_mini_batches=4,
        learning_rate=0.001, schedule='adaptive', gamma=0.98, lam=0.95,
        desired_kl=0.02, max_grad_norm=1.0,
    )


@configclass
class ProfFinalWoFTPPORunnerCfg(ProfFinalPPORunnerCfg):
    experiment_name = 'inspire_sweep_prof_final_woft_v0'

    def __post_init__(self):
        self.actor.raw_observation_dim = self.critic.raw_observation_dim = 102


@configclass
class ProfFinalWoTactilePPORunnerCfg(ProfFinalPPORunnerCfg):
    experiment_name = 'inspire_sweep_prof_final_wotactile_v0'

    def __post_init__(self):
        self.actor.raw_observation_dim = self.critic.raw_observation_dim = 91


@configclass
class ProfFinalWoFTTactilePPORunnerCfg(ProfFinalPPORunnerCfg):
    experiment_name = 'inspire_sweep_prof_final_woft_tactile_v0'

    def __post_init__(self):
        self.actor.raw_observation_dim = self.critic.raw_observation_dim = 85


@configclass
class ProfFinalGoalSpawnPPORunnerCfg(ProfFinalPPORunnerCfg):
    experiment_name = 'inspire_sweep_prof_final_goal_spawn_v0'


@configclass
class ProfFinalGoalSpawnV1PPORunnerCfg(ProfFinalPPORunnerCfg):
    experiment_name = 'inspire_sweep_prof_final_goal_spawn_v1'


@configclass
class ProfFinalGoalSpawnV1WoFTPPORunnerCfg(ProfFinalGoalSpawnV1PPORunnerCfg):
    experiment_name = 'inspire_sweep_prof_final_goal_spawn_woft_v1'

    def __post_init__(self):
        self.actor.raw_observation_dim = self.critic.raw_observation_dim = 102


@configclass
class ProfFinalGoalSpawnV1WoTactilePPORunnerCfg(ProfFinalGoalSpawnV1PPORunnerCfg):
    experiment_name = 'inspire_sweep_prof_final_goal_spawn_wotactile_v1'

    def __post_init__(self):
        self.actor.raw_observation_dim = self.critic.raw_observation_dim = 91


@configclass
class ProfFinalGoalSpawnV1WoFTTactilePPORunnerCfg(ProfFinalGoalSpawnV1PPORunnerCfg):
    experiment_name = 'inspire_sweep_prof_final_goal_spawn_woft_tactile_v1'

    def __post_init__(self):
        self.actor.raw_observation_dim = self.critic.raw_observation_dim = 85


@configclass
class ProfFinalGoalSpawnV2PPORunnerCfg(ProfFinalGoalSpawnV1PPORunnerCfg):
    experiment_name = 'inspire_sweep_prof_final_goal_spawn_v2'


@configclass
class ProfFinalGoalSpawnV3PPORunnerCfg(ProfFinalGoalSpawnV2PPORunnerCfg):
    experiment_name = 'inspire_sweep_prof_final_goal_spawn_v3'


@configclass
class ProfFinalGoalSpawnV4PPORunnerCfg(ProfFinalGoalSpawnV3PPORunnerCfg):
    experiment_name = 'inspire_sweep_prof_final_goal_spawn_v4'


@configclass
class ProfFinalGoalSpawnV5PPORunnerCfg(ProfFinalGoalSpawnV4PPORunnerCfg):
    experiment_name = 'inspire_sweep_prof_final_goal_spawn_v5'


@configclass
class ProfFinalGoalSpawnV6PPORunnerCfg(ProfFinalGoalSpawnV5PPORunnerCfg):
    experiment_name = 'inspire_sweep_prof_final_goal_spawn_v6'


@configclass
class ProfFinalFlattenModelCfg(RslRlMLPModelCfg):
    class_name = 'inspire_sweep_baseline.agent.prof_final_models:ProfFinalFlattenModel'
    hidden_dims = [256, 128, 64]
    activation = 'elu'
    obs_normalization = False


@configclass
class ProfFinalLeakyModelCfg(ProfFinalModelCfg):
    # RSL-RL resolves lrelu to nn.LeakyReLU(negative_slope=0.01).
    # Keep every width unchanged to isolate the activation intervention.
    encoder_activation = 'lrelu'


@configclass
class ProfFinalGoalSpawnV6TestV1PPORunnerCfg(ProfFinalGoalSpawnV6PPORunnerCfg):
    experiment_name = 'inspire_sweep_prof_final_goal_spawn_v6-test-v1'
    actor = ProfFinalFlattenModelCfg(distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0))
    critic = ProfFinalFlattenModelCfg()


@configclass
class ProfFinalGoalSpawnV6TestV2PPORunnerCfg(ProfFinalGoalSpawnV6PPORunnerCfg):
    experiment_name = 'inspire_sweep_prof_final_goal_spawn_v6-test-v2'
    actor = ProfFinalLeakyModelCfg(distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0))
    critic = ProfFinalLeakyModelCfg()


@configclass
class ProfFinalGoalSpawnV3WoFTPPORunnerCfg(ProfFinalGoalSpawnV3PPORunnerCfg):
    experiment_name = 'inspire_sweep_prof_final_goal_spawn_woft_v3'

    def __post_init__(self):
        self.actor.raw_observation_dim = self.critic.raw_observation_dim = 102


@configclass
class ProfFinalGoalSpawnV3WoTactilePPORunnerCfg(ProfFinalGoalSpawnV3PPORunnerCfg):
    experiment_name = 'inspire_sweep_prof_final_goal_spawn_wotactile_v3'

    def __post_init__(self):
        self.actor.raw_observation_dim = self.critic.raw_observation_dim = 91


@configclass
class ProfFinalGoalSpawnV3WoFTTactilePPORunnerCfg(ProfFinalGoalSpawnV3PPORunnerCfg):
    experiment_name = 'inspire_sweep_prof_final_goal_spawn_woft_tactile_v3'

    def __post_init__(self):
        self.actor.raw_observation_dim = self.critic.raw_observation_dim = 85


@configclass
class ProfFinalGoalSpawnV5WoFTPPORunnerCfg(ProfFinalGoalSpawnV5PPORunnerCfg):
    experiment_name = 'inspire_sweep_prof_final_goal_spawn_woft_v5'

    def __post_init__(self):
        self.actor.raw_observation_dim = self.critic.raw_observation_dim = 102


@configclass
class ProfFinalGoalSpawnV5WoTactilePPORunnerCfg(ProfFinalGoalSpawnV5PPORunnerCfg):
    experiment_name = 'inspire_sweep_prof_final_goal_spawn_wotactile_v5'

    def __post_init__(self):
        self.actor.raw_observation_dim = self.critic.raw_observation_dim = 91


@configclass
class ProfFinalGoalSpawnV5WoFTTactilePPORunnerCfg(ProfFinalGoalSpawnV5PPORunnerCfg):
    experiment_name = 'inspire_sweep_prof_final_goal_spawn_woft_tactile_v5'

    def __post_init__(self):
        self.actor.raw_observation_dim = self.critic.raw_observation_dim = 85


@configclass
class ProfFinalGoalSpawnV7PPORunnerCfg(RslRlOnPolicyRunnerCfg):
    class_name = 'CurriculumOnPolicyRunner'
    clip_actions = None
    num_steps_per_env = 36
    max_iterations = 90000
    save_interval = 50
    experiment_name = 'inspire_sweep_after_final_v0'
    run_name = ''
    obs_groups = {'actor': ['policy', 'obstacles'], 'critic': ['policy', 'obstacles']}
    policy = MISSING
    actor = ProfFinalLeakyModelCfg(distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0))
    critic = ProfFinalLeakyModelCfg()
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0, use_clipped_value_loss=True, clip_param=0.2,
        entropy_coef=0.005, num_learning_epochs=8, num_mini_batches=4,
        learning_rate=0.001, schedule='adaptive', gamma=0.98, lam=0.95,
        desired_kl=0.02, max_grad_norm=1.0,
    )


@configclass
class AfterFinalV1PPORunnerCfg(ProfFinalGoalSpawnV7PPORunnerCfg):
    experiment_name = 'inspire_sweep_after_final_v1'


@configclass
class AfterFinalV1TestV0PPORunnerCfg(AfterFinalV1PPORunnerCfg):
    experiment_name = 'inspire_sweep_after_final_v1-test-v0'


@configclass
class AfterFinalV1TestV1PPORunnerCfg(AfterFinalV1PPORunnerCfg):
    experiment_name = 'inspire_sweep_after_final_v1-test-v1'


@configclass
class AfterFinalV1TestV2PPORunnerCfg(AfterFinalV1PPORunnerCfg):
    experiment_name = 'inspire_sweep_after_final_v1-test-v2'


@configclass
class AfterFinalV1PullV0PPORunnerCfg(AfterFinalV1TestV2PPORunnerCfg):
    experiment_name = 'inspire_sweep_after_final_v1-pull-v0'


@configclass
class AfterFinalV1PullV1PPORunnerCfg(AfterFinalV1TestV2PPORunnerCfg):
    experiment_name = 'inspire_sweep_after_final_v1-pull-v1'

    def __post_init__(self):
        super().__post_init__()
        self.algorithm.gamma = .995


@configclass
class AfterFinalV1PullV2PPORunnerCfg(AfterFinalV1TestV2PPORunnerCfg):
    experiment_name = 'inspire_sweep_after_final_v1-pull-v2'

    def __post_init__(self):
        super().__post_init__()
        self.algorithm.gamma = .995


@configclass
class AfterFinalV1PullV3PPORunnerCfg(AfterFinalV1PullV1PPORunnerCfg):
    experiment_name = 'inspire_sweep_after_final_v1-pull-v3'


@configclass
class AfterFinalV1PullV4PPORunnerCfg(AfterFinalV1PullV3PPORunnerCfg):
    experiment_name = 'inspire_sweep_after_final_v1-pull-v4'


@configclass
class AfterFinalV1PullV5PPORunnerCfg(AfterFinalV1PullV3PPORunnerCfg):
    experiment_name = 'inspire_sweep_after_final_v1-pull-v5'


@configclass
class AfterFinalV1PullV3V0PPORunnerCfg(AfterFinalV1PullV3PPORunnerCfg):
    experiment_name = 'inspire_sweep_after_final_v1-pull-v3-v0'


@configclass
class AfterFinalV1PullV4V0PPORunnerCfg(AfterFinalV1PullV4PPORunnerCfg):
    experiment_name = 'inspire_sweep_after_final_v1-pull-v4-v0'


@configclass
class AfterFinalV1PullV5V0PPORunnerCfg(AfterFinalV1PullV5PPORunnerCfg):
    experiment_name = 'inspire_sweep_after_final_v1-pull-v5-v0'


@configclass
class FinalFastV1PullV3V0PPORunnerCfg(AfterFinalV1PullV3V0PPORunnerCfg):
    experiment_name = 'inspire_sweep_final_fast_v1-pull-v3-v0'


@configclass
class FinalFastV1PullV4V0PPORunnerCfg(AfterFinalV1PullV4V0PPORunnerCfg):
    experiment_name = 'inspire_sweep_final_fast_v1-pull-v4-v0'


@configclass
class FinalFastV1PullV5V0PPORunnerCfg(AfterFinalV1PullV5V0PPORunnerCfg):
    experiment_name = 'inspire_sweep_final_fast_v1-pull-v5-v0'


@configclass
class FinalFastV1PullV6PPORunnerCfg(FinalFastV1PullV3V0PPORunnerCfg):
    experiment_name = 'inspire_sweep_final_fast_v1-pull-v6'


@configclass
class FinalFastV1PullV7PPORunnerCfg(FinalFastV1PullV6PPORunnerCfg):
    experiment_name = 'inspire_sweep_final_fast_v1-pull-v7'


@configclass
class FinalFastV1PullV8PPORunnerCfg(FinalFastV1PullV4V0PPORunnerCfg):
    experiment_name = 'inspire_sweep_final_fast_v1-pull-v8'


@configclass
class AfterFinalV2PPORunnerCfg(AfterFinalV1PPORunnerCfg):
    experiment_name = 'inspire_sweep_after_final_v2'
