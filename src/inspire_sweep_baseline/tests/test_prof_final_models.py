"""All four policy dimensions must train and export after sensor term removal."""
import importlib.util
import math
from pathlib import Path
import sys

import pytest
import torch
from tensordict import TensorDict


ROOT = Path(__file__).resolve().parents[1] / 'inspire_sweep_baseline'


def load_model():
    spec = importlib.util.spec_from_file_location('_prof_final_model_test', ROOT / 'agent/prof_final_models.py')
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.ProfFinalModel


@pytest.mark.parametrize('dimension', [108, 102, 91, 85])
def test_sensor_ablations_ppo_encoder_gradients_and_export(dimension, tmp_path):
    from rsl_rl.algorithms import PPO
    from rsl_rl.storage import RolloutStorage

    model_type = load_model()
    torch.manual_seed(42)
    obs = TensorDict({'policy': torch.randn(4, dimension), 'obstacles': torch.zeros(4, 176)}, batch_size=[4])
    slots = obs['obstacles'].unflatten(-1, (16, 11))
    slots[:, :2, 0] = 1.
    slots[:, :2, 1:] = torch.randn(4, 2, 10) * .1
    groups = {'actor': ['policy', 'obstacles'], 'critic': ['policy', 'obstacles']}
    actor = model_type(obs, groups, 'actor', 12, raw_observation_dim=dimension,
                       distribution_cfg={'class_name': 'GaussianDistribution', 'init_std': 1., 'std_type': 'scalar'})
    critic = model_type(obs, groups, 'critic', 1, raw_observation_dim=dimension)
    alg = PPO(actor, critic, RolloutStorage('rl', 4, 2, obs, [12]),
              num_learning_epochs=2, num_mini_batches=1)
    initial = [model.obstacle_encoder.mlp[0].weight.detach().clone() for model in (actor, critic)]
    with torch.inference_mode():
        for _ in range(2):
            alg.act(obs)
            alg.process_env_step(obs, torch.ones(4), torch.zeros(4, dtype=torch.long), {})
        alg.compute_returns(obs)
    assert all(math.isfinite(value) for value in alg.update().values())
    for model, before in zip((actor, critic), initial):
        assert not torch.equal(model.obstacle_encoder.mlp[0].weight, before)
        assert model.get_latent(obs).shape == (4, dimension + 16)
    raw = torch.cat((obs['policy'], obs['obstacles']), -1)
    exported = actor.as_jit()
    assert exported.input_size == dimension + 176
    torch.testing.assert_close(torch.jit.script(exported)(raw), exported(raw))
    before = actor.get_latent(obs).detach().clone()
    slots[:, 2:, 1:] = float('nan')
    torch.testing.assert_close(actor.get_latent(obs), before)
    checkpoint = tmp_path / 'model.pt'
    torch.save(alg.save(), checkpoint)
    alg.load(torch.load(checkpoint, weights_only=False), None, True)
    with pytest.raises(ValueError, match=f'{dimension}D'):
        wrong = obs.clone()
        wrong['policy'] = torch.zeros(4, dimension + 1)
        model_type(wrong, groups, 'critic', 1, raw_observation_dim=dimension)
