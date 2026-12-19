"""Bridge RSL-RL rollout boundaries to Manager-based reward curricula.

RSL-RL updates current_learning_iteration *after* collecting each rollout.
Anchor at learn()'s starting index and count actual rollout steps, using the
runner's configured horizon. This preserves its loop, logging and checkpoint
semantics without copying the PPO loop or using the simulator step counter."""

import copy

from rsl_rl.runners import OnPolicyRunner

class LearningIterationEnv:
    """Forward VecEnv calls and publish an iteration before each rollout."""

    def __init__(self, env):
        self.env = env
        self._steps_per_iteration = None
        self._steps = 0
        self._start_iteration = 0

    def __getattr__(self, name):
        return getattr(self.env, name)

    @property
    def episode_length_buf(self):
        return self.env.episode_length_buf

    @episode_length_buf.setter
    def episode_length_buf(self, value):
        # RSL-RL assigns this when init_at_random_ep_len=True.
        self.env.episode_length_buf = value

    def begin(self, iteration, steps_per_iteration):
        if steps_per_iteration <= 0:
            raise ValueError("num_steps_per_env must be positive")
        self._start_iteration = iteration
        self._steps_per_iteration = steps_per_iteration
        self._steps = 0
        self.env.unwrapped.set_learning_iteration(iteration)

    def end(self):
        self._steps_per_iteration = None

    def step(self, actions):
        if self._steps_per_iteration is not None and self._steps % self._steps_per_iteration == 0:
            iteration = self._start_iteration + self._steps // self._steps_per_iteration
            self.env.unwrapped.set_learning_iteration(iteration)
        result = self.env.step(actions)
        if self._steps_per_iteration is not None:
            self._steps += 1
        return result


class CurriculumOnPolicyRunner(OnPolicyRunner):
    """Use checkpoint iteration on load; advance curricula only during learn."""

    def __init__(self, env, train_cfg, log_dir=None, device="cpu"):
        config = copy.deepcopy(train_cfg)
        if config["algorithm"]["class_name"] == "PPO":
            config["algorithm"]["class_name"] = "inspire_sweep_baseline.agent.numerical_ppo:NumericalPPO"
            config["algorithm"].update(config.pop("numerical_safety", {}))
        super().__init__(LearningIterationEnv(env), config, log_dir=log_dir, device=device)
        from .numerical_ppo import NumericalPPO

        if isinstance(self.alg, NumericalPPO):
            self.alg.diagnostic_dir = log_dir
            self.alg.iteration_reader = lambda: self.env.unwrapped.learning_iteration

    def learn(self, num_learning_iterations, init_at_random_ep_len=False):
        if getattr(self.env.unwrapped, "retry_invalid_rollouts", False) and not self.is_distributed:
            return self._learn_with_recovery(num_learning_iterations, init_at_random_ep_len)
        return self._learn_once(num_learning_iterations, init_at_random_ep_len)

    def _learn_with_recovery(self, count, randomize):
        """Retry rejected v4 rollouts on one device without advancing the curriculum."""
        import torch
        from rsl_rl.utils import check_nan
        from .numerical_ppo import NumericalTrainingError

        first = self.current_learning_iteration
        completed = self.alg.completed_updates
        while True:
            remaining = first + count - self.current_learning_iteration
            try:
                return self._learn_once(remaining, randomize)
            except (NumericalTrainingError, ValueError) as exc:
                # RSL checks environment NaNs before NumericalPPO sees the transition.
                # Do not catch arbitrary ValueErrors, invalid configuration or CUDA failures.
                if not isinstance(exc, NumericalTrainingError):
                    tb = exc.__traceback__
                    while tb.tb_next:
                        tb = tb.tb_next
                    if tb.tb_frame.f_code is not check_nan.__code__:
                        raise
                    del tb
                self.current_learning_iteration = first + self.alg.completed_updates - completed
                print(f"[v4] Retrying rejected rollout {self.current_learning_iteration}: {exc}", flush=True)
            # NumericalPPO.update has already restored actor, critic and optimizer
            # on failed updates. Do not carry partial data into a new rollout.
            self.alg.storage.clear()
            self.alg.transition.clear()
            self.alg.optimizer.zero_grad(set_to_none=True)
            self.alg._observations = None
            self.logger.ep_extras.clear()
            self.logger.cur_reward_sum.zero_()
            self.logger.cur_episode_length.zero_()
            if self.logger.writer is not None:
                self.logger.stop_logging_writer()
            with torch.inference_mode():
                self.env.unwrapped.set_learning_iteration(self.current_learning_iteration)
                self.env.reset()

    def _learn_once(self, num_learning_iterations, init_at_random_ep_len):
        self.env.begin(self.current_learning_iteration, self.cfg["num_steps_per_env"])
        try:
            return super().learn(num_learning_iterations, init_at_random_ep_len)
        finally:
            self.env.end()

    def load(self, *args, **kwargs):
        infos = super().load(*args, **kwargs)
        # Playback never calls learn(), so it stays at this checkpoint stage.
        self.env.unwrapped.set_learning_iteration(self.current_learning_iteration)
        return infos
