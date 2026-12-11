"""GPU V6 child-contract, native rollout and checkpoint dead-ReLU audit.

This does not train a policy. Use scripts/train.py for the PPO smoke.
"""
import argparse
import ast
import hashlib
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys
import traceback

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from isaaclab.app import AppLauncher
from cli_args import apply_renderer_compatibility

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--variant', type=int, choices=(1, 2), default=1)
parser.add_argument('--num_envs', type=int, default=64)
parser.add_argument('--steps', type=int, default=64)
parser.add_argument('--output', type=Path, default=Path('outputs/prof_final_goal_spawn_v6_test_validation'))
parser.add_argument('--checkpoint', type=Path, default=Path(
    'logs/TEMP/2026-12-10/inspire_sweep_prof_final_goal_spawn_v6/2026-12-07_15-57-29/model_37100.pt'))
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
apply_renderer_compatibility(args)
app = AppLauncher(args).app
output = args.output.resolve()
output.mkdir(parents=True, exist_ok=True)
report = {'status': 'running', 'variant': args.variant}
env = None
try:
    import torch
    import gymnasium as gym
    from tensordict import TensorDict
    import inspire_sweep_baseline
    from inspire_sweep_baseline.agent.prof_final_models import ProfFinalModel
    from isaaclab_tasks.utils import load_cfg_from_registry, parse_env_cfg
    from isaaclab_rl.rsl_rl import handle_deprecated_rsl_rl_cfg
    from rsl_rl.utils import resolve_callable
    import check_prof_final_goal_spawn as helper

    assert torch.cuda.is_available()
    report['gpu'] = torch.cuda.get_device_name(0)
    root = Path(__file__).resolve().parents[3]
    report['source_commit'] = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip()
    parent_task = 'inspire_sweep_baseline/Inspire-Sweep-Prof-Final-GoalSpawn-v6'
    parent = load_cfg_from_registry(parent_task, 'env_cfg_entry_point')
    parent_runner = load_cfg_from_registry(parent_task, 'rsl_rl_cfg_entry_point')
    report['contracts'] = {}
    for variant in (1, 2):
        task = parent_task+f'-test-v{variant}'
        child = load_cfg_from_registry(task, 'env_cfg_entry_point')
        runner = load_cfg_from_registry(task, 'rsl_rl_cfg_entry_point')
        assert type(child).__bases__ == (type(parent),)
        assert type(runner).__bases__ == (type(parent_runner),)
        assert gym.spec(task).entry_point == gym.spec(parent_task).entry_point
        changes = helper.differences(helper.normalized(parent.to_dict()), helper.normalized(child.to_dict()))
        assert changes == [], changes
        runner_changes = helper.differences(helper.normalized(parent_runner.to_dict()), helper.normalized(runner.to_dict()))
        assert all(c['path'] == '/experiment_name' or c['path'].startswith(('/actor/', '/critic/')) for c in runner_changes)
        report['contracts'][str(variant)] = {'environment_changes':changes, 'runner_changes':runner_changes}

    # Every pre-existing class/function remains AST-identical, including parents.
    report['existing_definitions_preserved'] = {}
    for relative in ('__init__.py', 'envs/prof_final_envs.py', 'agent/prof_final_models.py', 'agent/prof_final_ppo_cfg.py'):
        path = Path('src/inspire_sweep_baseline/inspire_sweep_baseline')/relative
        old = ast.parse(subprocess.check_output(['git', 'show', f'HEAD:{path}'], cwd=root, text=True))
        new = ast.parse((root/path).read_text())
        remaining = iter(ast.dump(node, include_attributes=False) for node in new.body)
        for node in old.body:
            expected = ast.dump(node, include_attributes=False)
            assert any(value == expected for value in remaining), relative
        report['existing_definitions_preserved'][relative] = len(old.body)

    task = parent_task+f'-test-v{args.variant}'
    cfg = parse_env_cfg(task, device=args.device or 'cuda:0', num_envs=args.num_envs)
    cfg.seed = 42
    cfg.log_dir = str(output/f'native-v{args.variant}')
    env = gym.make(task, cfg=cfg)
    raw = env.unwrapped
    obs, _ = env.reset(seed=42)
    obs = TensorDict(obs, batch_size=[raw.num_envs], device=raw.device)
    torch.save(obs, output/f'native_observations_v{args.variant}.pt')
    report['observation_shapes'] = {k:list(v.shape) for k,v in obs.items()}
    assert obs['policy'].shape[-1] == 108 and obs['obstacles'].shape[-1] == 176
    assert raw.action_manager.total_action_dim == 12
    groups = {'actor':['policy','obstacles'], 'critic':['policy','obstacles']}
    report['models'] = {}
    runner_cfg = handle_deprecated_rsl_rl_cfg(
        load_cfg_from_registry(task, 'rsl_rl_cfg_entry_point'),
        importlib.metadata.version('rsl-rl-lib'))
    for side in ('actor', 'critic'):
        kwargs = getattr(runner_cfg, side).to_dict()
        model = resolve_callable(kwargs.pop('class_name'))(obs, groups, side, 12 if side=='actor' else 1, **kwargs).to(raw.device)
        changed = obs.clone()
        changed['obstacles'][:, :11] = 0
        feature = model.obstacle_encoder(obs['obstacles'])
        delta = (feature-model.obstacle_encoder(changed['obstacles'])).abs().amax(-1)
        valid = obs['obstacles'][:, 0] > .5
        assert valid.any() and (delta[valid] > 0).all()
        assert model.get_latent(obs).shape[-1] == (284 if args.variant==1 else 124)
        with torch.no_grad():
            exported = torch.jit.script(model.as_jit())
            torch.testing.assert_close(exported(torch.cat((obs['policy'], obs['obstacles']), -1)), model(obs))
        report['models'][side] = {'head_input_dim':model.mlp[0].in_features,
            'changed_obstacle_rows':int(valid.sum()), 'responsive_rows':int((delta[valid]>0).sum()),
            'jit_matches':True}

    checkpoint = args.checkpoint.resolve()
    before_hash = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    state = torch.load(checkpoint, map_location=raw.device, weights_only=False)
    report['checkpoint'] = {'path':str(checkpoint), 'sha256':before_hash}
    report['audit'] = {}
    for side in ('actor', 'critic'):
        # Strict-load the actual model, then change only activations for diagnosis.
        model = ProfFinalModel(obs, groups, side, 12 if side=='actor' else 1,
            distribution_cfg={'class_name':'GaussianDistribution','init_std':1.,'std_type':'scalar'} if side=='actor' else None).to(raw.device)
        model.load_state_dict(state[f'{side}_state_dict'], strict=True)
        report['audit'][side] = {}
        for mode in ('relu', 'last_leaky', 'all_leaky'):
            for index in (1,3,5):
                model.obstacle_encoder.mlp[index] = (
                    torch.nn.LeakyReLU(.01) if mode=='all_leaky' or (mode=='last_leaky' and index==5) else torch.nn.ReLU())
            x = obs['obstacles'].detach().clone().requires_grad_()
            features = model.obstacle_encoder(x)
            grad = torch.autograd.grad(features.square().sum(), x)[0]
            delta = (features-model.obstacle_encoder(changed['obstacles'])).abs().amax(-1)
            layers=[]
            z=x
            for layer in model.obstacle_encoder.mlp:
                z=layer(z)
                layers.append({'layer':str(layer), 'min':float(z.detach().min()), 'max':float(z.detach().max()),
                    'varying_dims':int(((z.detach().amax(0)-z.detach().amin(0))>0).sum())})
            entry = {'layers':layers, 'responsive_rows':int((delta[valid]>0).sum()),
                'checked_rows':int(valid.sum()), 'max_feature_delta':float(delta.detach().max()),
                'input_gradient_max':float(grad.abs().max())}
            if mode=='relu':
                assert entry['max_feature_delta']==0 and entry['input_gradient_max']==0, entry
            else:
                assert entry['responsive_rows']==entry['checked_rows'] and entry['input_gradient_max']>0, entry
            report['audit'][side][mode] = entry
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == before_hash

    with torch.inference_mode():
        ids = torch.arange(min(8,raw.num_envs),device=raw.device)
        untouched = raw.scene['object_collection'].data.object_link_state_w[len(ids):].clone()
        raw.reset(env_ids=ids)
        torch.testing.assert_close(untouched,raw.scene['object_collection'].data.object_link_state_w[len(ids):],atol=0,rtol=0)
        resets=0
        for step in range(args.steps):
            actions = torch.zeros(raw.num_envs,12,device=raw.device)
            actions[:,6:] = raw._initial_pose_hand_drive
            obs,reward,terminated,truncated,_ = env.step(actions)
            assert all(torch.isfinite(v).all() for v in obs.values()) and torch.isfinite(reward).all()
            resets += int((terminated|truncated).sum())
        report['rollout'] = {'steps':args.steps,'completed_episodes':resets,'finite':True,'partial_reset_preserved':True}
    if args.steps >= 500:
        assert report['rollout']['completed_episodes'] > 0
    report['status'] = 'passed'
except Exception:
    report['status'] = 'failed'
    report['error'] = traceback.format_exc()
    print(report['error'], flush=True)
finally:
    (output/f'native_report_v{args.variant}.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    if env is not None:
        env.close()
    app.close()
if report['status']!='passed':
    raise SystemExit(1)
print(json.dumps({'status':report['status'],'variant':args.variant,'report':str(output)},indent=2))
