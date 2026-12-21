"""Run with Isaac Lab Python to verify all five registrations and both network inputs."""
import argparse
from importlib import import_module, metadata
from pathlib import Path
import sys


def check_tasks():
    import gymnasium as gym
    import torch
    from isaaclab_rl.rsl_rl import handle_deprecated_rsl_rl_cfg
    from isaaclab_tasks.utils import load_cfg_from_registry
    from tensordict import TensorDict

    import inspire_sweep_baseline  # noqa: F401
    from inspire_sweep_baseline.assets.revision_spawners import spawn_v5_objects
    from inspire_sweep_baseline.mdp.reward_functions.prof_revision import reaching
    from inspire_sweep_baseline.runtime.after_final_final import AfterFinalFinalV4Env

    prefix = 'Inspire-Sweep-After-Final-Final-'
    base = load_cfg_from_registry(prefix + 'v5', 'env_cfg_entry_point')
    assert AfterFinalFinalV4Env.retry_invalid_rollouts
    seen = set()
    for suffix, tactile, wrench, raw in (
        ('v5', True, True, False),
        ('v5-wo_Tactile', False, True, False),
        ('v5-wo_FT', True, False, False),
        ('v5-wo_Sensor', False, False, False),
        ('v5-wo_Encoder', True, True, True),
    ):
        task = prefix + suffix
        assert gym.spec(task).entry_point == f'{AfterFinalFinalV4Env.__module__}:AfterFinalFinalV4Env'
        cfg = load_cfg_from_registry(task, 'env_cfg_entry_point')
        assert isinstance(cfg, type(base)) and cfg.allow_partial_packing and cfg.fast_drl_cost
        assert all(obj.spawn.func is spawn_v5_objects for obj in cfg.scene.object_collection.rigid_objects.values())
        assert cfg.rewards.finger_reaching is None and cfg.rewards.reaching.func is reaching
        assert cfg.rewards.reaching.weight == 9.8 and cfg.rewards.target_tilt_rate.weight == -3.
        assert (cfg.observations.policy.tactile is not None) == tactile
        assert (cfg.observations.policy.wrist_wrench is not None) == wrench
        run = load_cfg_from_registry(task, 'rsl_rl_cfg_entry_point')
        assert run.experiment_name == 'inspire_sweep_after_final_final_' + suffix.lower().replace('-', '_')
        assert run.experiment_name not in seen
        seen.add(run.experiment_name)
        params = handle_deprecated_rsl_rl_cfg(run, metadata.version('rsl-rl-lib')).to_dict()
        width = 85 + 17 * tactile + 6 * wrench
        slots = torch.rand(3, 16, 11)
        slots[:, :, 0] = 1.
        slots[:, 10:] = 0.
        obs = TensorDict({'policy': torch.rand(3, width), 'obstacles': slots.flatten(1)}, batch_size=[3])
        for role, outputs in (('actor', 12), ('critic', 1)):
            model_cfg = params[role].copy()
            module, name = model_cfg.pop('class_name').split(':')
            model = getattr(import_module(module), name)(obs, params['obs_groups'], role, outputs, **model_cfg)
            inputs = model.get_latent(obs)
            assert model.mlp[0].in_features == inputs.shape[-1] == width + (176 if raw else 16)
            assert torch.equal(inputs[:, :width], obs['policy'])
            assert bool(list(model.obstacle_encoder.parameters())) == (not raw)
            if raw:
                assert torch.equal(inputs[:, width:], obs['obstacles'])
        print(f'{task}  policy={width}  actor/critic={width + (176 if raw else 16)}', flush=True)
    print('V5 registrations verified', flush=True)


if __name__ == '__main__':
    package = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(package), str(package / 'scripts')]
    from isaaclab.app import AppLauncher
    from cli_args import apply_renderer_compatibility

    parser = argparse.ArgumentParser(description=__doc__)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    apply_renderer_compatibility(args)
    app = AppLauncher(args).app
    try:
        check_tasks()
    finally:
        app.close()
