"""GPU reset/step benchmark for the short-distance IK child; no training."""
import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from isaaclab.app import AppLauncher
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--num_envs', type=int, default=64)
parser.add_argument('--steps', type=int, default=60)
parser.add_argument('--resets', type=int, default=5)
parser.add_argument('--output-dir', type=Path, required=True)
parser.add_argument('--checkpoint', type=Path)
parser.add_argument('--force-recovery', action='store_true')
parser.add_argument('--probes', action='store_true')
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
from cli_args import apply_renderer_compatibility
apply_renderer_compatibility(args)
app = AppLauncher(args).app
import torch
import gymnasium as gym
import inspire_sweep_baseline
from isaaclab_tasks.utils import parse_env_cfg, load_cfg_from_registry
from isaaclab.utils.io import dump_yaml

output = args.output_dir
output.mkdir(parents=True, exist_ok=True)
TASK = 'inspire_sweep_baseline/Inspire-Sweep-Prof-Revision-Hard-v0_3_4-IK-v1'
cfg = parse_env_cfg(TASK,
                    device='cuda:0', num_envs=args.num_envs)
cfg.seed, cfg.log_dir = 1001, str(output)
result = dict(num_envs=args.num_envs, gpu=torch.cuda.get_device_name(), status='initializing')
env = None
def timed(func):
    torch.cuda.synchronize()
    start = time.perf_counter()
    value = func()
    torch.cuda.synchronize()
    return value, time.perf_counter()-start
try:
    parent = parse_env_cfg('Inspire-Sweep-Prof-Revision-Hard-v0_3_4-IK', device='cuda:0', num_envs=args.num_envs)
    dump_yaml(str(output/'parent.yaml'), parent)
    def differences(a, b, path=''):
        if isinstance(a, dict) and isinstance(b, dict):
            return [d for k in a.keys() | b.keys() for d in differences(a.get(k), b.get(k), path+'/'+k)]
        if a == b:
            return []
        return [dict(path=path, parent=str(a), child=str(b))]
    result['config_differences'] = differences(parent.to_dict(), cfg.to_dict())
    # These managers must match exactly, including order and term parameters.
    for key in ('observations', 'actions', 'commands', 'terminations', 'curriculum', 'sim'):
        assert parent.to_dict()[key] == cfg.to_dict()[key], key
    assert tuple(vars(parent.rewards)) == tuple(vars(cfg.rewards))
    for key in vars(parent.rewards):
        if key not in ('obstacle_contact', 'obstacle_displacement'):
            assert parent.to_dict()['rewards'][key] == cfg.to_dict()['rewards'][key], key
    env, result['construction_s'] = timed(lambda: gym.make(
        TASK, cfg=cfg))
    raw = env.unwrapped
    dump_yaml(str(output/'environment.yaml'), cfg)
    state = raw._obstacle_protection
    result['contact_view_filters'] = [v.filter_count for v in state.views]
    result['reset_s'], result['distances_m'] = [], []
    result['recovery_fractions'] = []
    def check_reset():
        d = (raw._obb_live_pos_w[:, :2]-raw.command_manager.get_command('target_goal_pos')[:, :2]).norm(dim=-1)
        assert bool(((d >= .05-1e-5) & (d <= .10+1e-5)).all()), (d.min(), d.max())
        from isaaclab.utils.math import quat_apply_inverse
        shelf = raw.scene['shelf'].data
        goal = quat_apply_inverse(shelf.root_quat_w,
            raw.command_manager.get_command('target_goal_pos')[:, :3]-shelf.root_pos_w)
        low, high = raw._fast_layout.workspace_bounds(torch.arange(raw.num_envs, device=raw.device))
        assert bool(((goal[:, :2] >= low-1e-5) & (goal[:, :2] <= high+1e-5)).all())
        hand_ids = raw._initial_hand_randomizer.hand_ids
        torch.testing.assert_close(raw.scene['robot'].data.joint_pos[:, hand_ids],
                                   raw._initial_pose_hand_targets, atol=1e-6, rtol=0.)
        torch.testing.assert_close(raw.action_manager.action[:, 6:], raw._initial_pose_hand_drive)
        result['distances_m'].append([float(d.min()), float(d.max())])
    for i in range(args.resets):
        _, seconds = timed(lambda: env.reset(seed=1001+i))
        result['reset_s'].append(seconds)
        check_reset()
        result['recovery_fractions'].append(float(raw.extras['log'].get('Reset/certified_scene_reuse_fraction', 0.)))
    if args.force_recovery:
        from inspire_sweep_baseline.mdp.common import prof_revision_initial_pose as module
        original = module.select_hand_start
        original_reusable = module.select_reusable_hand_start
        def reject(*a, **kw):
            pose, reservation = original(*a, **kw)
            pose['complete'].zero_()
            return pose, reservation
        module.select_hand_start = reject
        module.select_reusable_hand_start = reject
        _, result['forced_recovery_s'] = timed(lambda: env.reset())
        module.select_hand_start = original
        module.select_reusable_hand_start = original_reusable
        check_reset()
        result['forced_recovery_fraction'] = float(raw.extras['log']['Reset/certified_scene_reuse_fraction'])
        assert result['forced_recovery_fraction'] == 1.
    if args.probes:
        objects = raw.scene['object_collection']
        valid_rows = state.valid.any(-1).nonzero().flatten()
        row = int(valid_rows[0])
        slot = int(state.valid[row].nonzero()[0])
        source = int(state.sources[row, slot])
        initial = objects.data.object_link_state_w[row:row+1].clone()
        state.begin()
        observed = []
        for displacement in (.015, .003, .03):
            changed = initial.clone()
            changed[0, source, 0] += displacement
            objects.write_object_link_state_to_sim(changed, env_ids=torch.tensor([row], device=raw.device))
            state.begin()
            state.capture()
            observed.append(-8*float(state.displacement_increment[row]))
        # World coordinates spread across >50m at 2048 envs; float32 pose
        # quantization is amplified by the centimetre-scale squared potential.
        torch.testing.assert_close(torch.tensor(observed), torch.tensor([-2., 0., -30.]),
                                   atol=.002, rtol=5e-4)
        result['displacement_probe_costs'] = observed
        # A read-only reward call must not consume its increment.
        reward = raw.reward_manager.get_term_cfg('obstacle_displacement')
        torch.testing.assert_close(reward.func(raw), reward.func(raw))
        env.reset()
    action = torch.zeros(raw.num_envs, raw.action_manager.total_action_dim, device=raw.device)
    policy = None
    if args.checkpoint:
        from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg
        from rsl_rl.runners import OnPolicyRunner
        agent = load_cfg_from_registry(TASK, 'rsl_rl_cfg_entry_point')
        import importlib.metadata
        agent = handle_deprecated_rsl_rl_cfg(agent, importlib.metadata.version('rsl-rl-lib'))
        wrapped = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
        runner = OnPolicyRunner(wrapped, agent.to_dict(), log_dir=None, device=raw.device)
        runner.load(str(args.checkpoint))
        policy = runner.get_inference_policy(device=raw.device)
        obs = wrapped.get_observations()
    else:
        action[:, 6:] = raw._initial_pose_hand_drive
    result['step_s'], result['contact_peak_n'], result['cost_peak'] = [], [], []
    result['invalid_peak'], result['done_count'] = 0., 0
    result['displacement_step_cost_max'] = 0.
    for i in range(args.steps):
        with torch.inference_mode():
            if policy:
                action = policy(obs)
                (obs, reward, done, info), seconds = timed(lambda: wrapped.step(action))
            else:
                (_, reward, terminated, truncated, info), seconds = timed(lambda: env.step(action))
                done = terminated | truncated
            assert bool(torch.isfinite(reward).all())
            assert bool(torch.isfinite(raw.scene['robot'].data.joint_pos).all())
        result['step_s'].append(seconds)
        result['contact_peak_n'].append(float(info['log']['ObstacleProtection/contact_load_peak_n']))
        result['invalid_peak'] = max(result['invalid_peak'], float(info['log']['ObstacleProtection/invalid_fraction']))
        result['cost_peak'].append(float(info['log']['ObstacleProtection/displacement_increment_mean']))
        result['displacement_step_cost_max'] = max(result['displacement_step_cost_max'],
                                                   8*float(state.displacement_increment.max()))
        result['done_count'] += int(done.sum())
    result['static_rest_mean_n'] = float(state.rest.mean())
    if args.steps >= 30:
        assert max(result['contact_peak_n']) > .1, 'All-contact load reporter stayed zero'
    assert result['invalid_peak'] == 0., 'Incomplete contact buffers'
    result['status'] = 'passed'
except Exception as error:
    import traceback
    traceback.print_exc()
    result['status'], result['error'] = 'failed', repr(error)
finally:
    (output/'result.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print('SHORT_SMOKE '+json.dumps(result), flush=True)
    if env:
        env.close()
    app.close()
