"""Lock down the observed dead-ReLU pattern and both V6 experimental paths."""
import importlib.util
from pathlib import Path
import sys

import pytest
import torch
from tensordict import TensorDict


ROOT = Path(__file__).resolve().parents[1] / 'inspire_sweep_baseline'
spec = importlib.util.spec_from_file_location('_prof_final_variants_test', ROOT / 'agent/prof_final_models.py')
models = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = models
spec.loader.exec_module(models)
GROUPS = {'actor': ['policy', 'obstacles'], 'critic': ['policy', 'obstacles']}


def observations(device='cpu'):
    torch.manual_seed(42)
    obs = TensorDict({'policy': torch.randn(4, 108, device=device),
                      'obstacles': torch.zeros(4, 176, device=device)}, batch_size=[4])
    slots = obs['obstacles'].unflatten(-1, (16, 11))
    slots[:, :2, 0] = 1
    slots[:, :2, 1:] = torch.randn(4, 2, 10, device=device) * .1
    return obs


def test_negative_last_hidden_layer_kills_relu_but_not_leaky_gradient():
    relu = models.ProfFinalObstacleEncoder()
    leaky = models.ProfFinalObstacleEncoder(activation='lrelu')
    # Reproduce the trained checkpoint's strictly negative last preactivations.
    with torch.no_grad():
        relu.mlp[4].weight.fill_(-.01)
        relu.mlp[4].bias.fill_(-1)
    leaky.load_state_dict(relu.state_dict(), strict=True)
    x = observations()['obstacles'].requires_grad_()
    assert torch.equal(relu(x), relu.mlp[6].bias.expand(4, -1))
    assert torch.count_nonzero(torch.autograd.grad(relu(x).square().sum(), x)[0]) == 0
    assert (leaky(x)[1:] - leaky(x)[:1]).abs().max() > 0
    assert torch.autograd.grad(leaky(x).square().sum(), x)[0].abs().max() > 0


@pytest.mark.parametrize('device', ['cpu', pytest.param('cuda', marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason='CUDA is unavailable'))])
@pytest.mark.parametrize('flatten', [True, False])
def test_ppo_variants_features_update_checkpoint_and_jit(flatten, device, tmp_path):
    from rsl_rl.algorithms import PPO
    from rsl_rl.storage import RolloutStorage

    obs = observations(device)
    model_type = models.ProfFinalFlattenModel if flatten else models.ProfFinalModel
    kwargs = {} if flatten else {'encoder_activation': 'lrelu'}
    actor = model_type(obs, GROUPS, 'actor', 12, distribution_cfg={
        'class_name': 'GaussianDistribution', 'init_std': 1., 'std_type': 'scalar'}, **kwargs).to(device)
    critic = model_type(obs, GROUPS, 'critic', 1, **kwargs).to(device)
    alg = PPO(actor, critic, RolloutStorage('rl', 4, 2, obs, [12], device=device),
              num_learning_epochs=2, num_mini_batches=1, device=device)
    before = [m.mlp[0].weight.detach().clone() for m in (actor, critic)]
    encoder_before = None if flatten else [m.obstacle_encoder.mlp[0].weight.detach().clone() for m in (actor, critic)]
    with torch.inference_mode():
        for _ in range(2):
            alg.act(obs)
            alg.process_env_step(obs, torch.ones(4, device=device), torch.zeros(4, dtype=torch.long, device=device), {})
        alg.compute_returns(obs)
    assert all(torch.isfinite(torch.tensor(v)) for v in alg.update().values())
    for index, (model, initial) in enumerate(zip((actor, critic), before)):
        assert not torch.equal(model.mlp[0].weight, initial)
        assert model.get_latent(obs).shape == (4, 284 if flatten else 124)
        if flatten:
            assert not list(model.obstacle_encoder.parameters())
            torch.testing.assert_close(model.get_latent(obs)[:, 108:], obs['obstacles'], atol=0, rtol=0)
        else:
            assert not torch.equal(model.obstacle_encoder.mlp[0].weight, encoder_before[index])
        changed = obs.clone()
        changed['obstacles'][:, :11] = 0
        assert (model.get_latent(obs) - model.get_latent(changed)).abs().max() > 0
        exported = model.as_jit()
        raw = torch.cat((obs['policy'], obs['obstacles']), -1)
        torch.testing.assert_close(torch.jit.script(exported)(raw), model(obs))
        masked = obs.clone()
        masked['obstacles'].unflatten(-1, (16, 11))[:, 2:, 1:] = float('nan')
        torch.testing.assert_close(model.get_latent(masked), model.get_latent(obs), atol=0, rtol=0)
    checkpoint = tmp_path / 'model.pt'
    torch.save(alg.save(), checkpoint)
    alg.load(torch.load(checkpoint, map_location=device, weights_only=False), None, True)
