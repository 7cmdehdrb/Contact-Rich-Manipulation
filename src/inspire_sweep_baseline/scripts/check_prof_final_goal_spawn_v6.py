"""Validate native V6 contracts, reset geometry, contact rewards and rollouts."""
import argparse
import json
from pathlib import Path
import sys
import time
import traceback

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from isaaclab.app import AppLauncher
from cli_args import apply_renderer_compatibility

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--num_envs', type=int, default=128)
parser.add_argument('--steps', type=int, default=520)
parser.add_argument('--output', type=Path, default=Path('outputs/prof_final_goal_spawn_v6_validation/gpu'))
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
apply_renderer_compatibility(args)
app = AppLauncher(args).app
output = args.output.resolve()
output.mkdir(parents=True, exist_ok=True)
report = {'status': 'running'}
env = None
try:
    import torch
    import gymnasium as gym
    import inspire_sweep_baseline
    from isaaclab.utils.math import quat_apply, quat_apply_inverse, quat_mul, quat_conjugate
    from isaaclab_tasks.utils import load_cfg_from_registry, parse_env_cfg
    import check_prof_final_goal_spawn as helper

    task = 'inspire_sweep_baseline/Inspire-Sweep-Prof-Final-GoalSpawn-v6'
    parent_task = task[:-1]+'5'
    parent = load_cfg_from_registry(parent_task, 'env_cfg_entry_point')
    cfg = load_cfg_from_registry(task, 'env_cfg_entry_point')
    before, after = helper.normalized(parent.to_dict()), helper.normalized(cfg.to_dict())
    changes = helper.differences(before, after)
    allowed = {'/events/object_geometry/func', '/target_start_center_y_limit_m',
               '/sweep_force_fade_inner_m', '/sweep_force_fade_outer_m', '/sweep_alignment_power',
               '/sim/physx/gpu_found_lost_aggregate_pairs_capacity'}
    assert {c['path'] for c in changes} == allowed, changes
    assert type(cfg).__bases__ == (type(parent),)
    runner = load_cfg_from_registry(task, 'rsl_rl_cfg_entry_point')
    parent_runner = load_cfg_from_registry(parent_task, 'rsl_rl_cfg_entry_point')
    runner_changes = helper.differences(helper.normalized(parent_runner.to_dict()), helper.normalized(runner.to_dict()))
    assert {c['path'] for c in runner_changes} == {'/experiment_name'}
    report['contract'] = dict(changes=changes, runner_changes=runner_changes,
                              parent=before, child=after)
    # Save baseline wo configurations as well, without constructing extra simulations.
    report['v5_ablation_configs'] = {suffix: helper.normalized(load_cfg_from_registry(
        parent_task.replace('GoalSpawn-v5', f'GoalSpawn-{suffix}-v5'), 'env_cfg_entry_point').to_dict())
        for suffix in ('woFT', 'woTactile', 'woFT-Tactile')}
    cfg = parse_env_cfg(task, device=args.device or 'cuda:0', num_envs=args.num_envs)
    cfg.seed = 42
    cfg.log_dir = str(output)
    started = time.perf_counter()
    env = gym.make(task, cfg=cfg)
    raw = env.unwrapped
    report['construction_s'] = time.perf_counter()-started
    report['reset_batches'] = []
    report['native_scenes'] = []

    def check_geometry():
        layout = raw._fast_layout
        objects, shelf = raw.scene['object_collection'].data, raw.scene['shelf'].data
        sq = shelf.root_quat_w[:, None].expand(-1, 17, -1)
        roots = quat_apply_inverse(sq, objects.object_link_pos_w-shelf.root_pos_w[:, None])
        q = quat_mul(quat_conjugate(sq), objects.object_link_quat_w)
        centers = roots+quat_apply(q, layout.bounds.mean(-2))
        delta = quat_apply_inverse(shelf.root_quat_w, raw.sweep_dir)
        goal = centers[:, 0]+delta
        # Independent radius from original cooked dimensions, never layout.radius.
        half = (layout.bounds[:, 0, 1, :2]-layout.bounds[:, 0, 0, :2])/2
        radius = half.norm(dim=-1)
        c, s = layout.target_yaw.cos().abs(), layout.target_yaw.sin().abs()
        hy = s*half[:, 0]+c*half[:, 1]
        start = centers[:, 0]
        assert (start[:, 1].abs() <= .35+2e-5).all()
        assert (start[:, 0].abs()+radius <= .2+2e-5).all()
        assert (start[:, 1].abs()+radius <= .5+2e-5).all()
        assert (goal[:, 0].abs()+radius <= .2+2e-5).all()
        assert (goal[:, 1].abs()+radius <= .5+2e-5).all()
        distance = delta[:, :2].norm(dim=-1)
        assert ((distance >= .05-2e-5)&(distance <= .15+2e-5)).all()
        assert torch.equal(raw._active_object_mask[:, 1:].sum(-1), raw._goal_spawn_requested)
        from inspire_sweep_baseline.mdp.common.prof_final_spawn_observer import observe_goal_spawn_batch
        yaw = torch.atan2(2*(q[..., 0]*q[..., 3]+q[..., 1]*q[..., 2]),
                          1-2*(q[..., 2].square()+q[..., 3].square()))
        boxes = torch.cat((centers, layout.bounds[..., 1, :]-layout.bounds[..., 0, :], yaw[..., None]), -1)
        assert (observe_goal_spawn_batch(boxes, raw._active_object_mask)[-1] != 1).all()
        report['reset_batches'].append(dict(count=raw.num_envs,
            start_max_abs_y=float(start[:, 1].abs().max()),
            goal_max_abs_y=float(goal[:, 1].abs().max()),
            goals_beyond_fixed_start=int((goal[:, 1].abs() > .35).sum()),
            goals_beyond_former_inset=int((goal[:, 1].abs()+hy > .46+2e-5).sum()),
            kinds=sorted(set(raw._revision_object_kinds[:, 0].tolist())),
            actual_obstacles=int(raw._active_object_mask[:, 1:].sum())))
        return start, goal, centers, q

    with torch.inference_mode():
        for seed in (42, 137, 1912):
            obs, _ = env.reset(seed=seed)
            assert all(torch.isfinite(v).all() for v in obs.values())
            start, goal, centers, rotations = check_geometry()
        report['observation_shapes'] = {k:list(v.shape) for k,v in obs.items()}
        report['action_dim'] = raw.action_manager.total_action_dim
        layout = raw._fast_layout
        for i in range(min(raw.num_envs, 32)):
            active = raw._active_object_mask[i].nonzero().flatten()
            report['native_scenes'].append(dict(id=i, S=start[i].tolist(), G=goal[i].tolist(),
                yaw=float(layout.target_yaw[i]), radius=float(layout.target_circumradius[i]),
                extent=layout.target_geometry(torch.tensor([i], device=raw.device))[1][0].tolist(),
                hand=quat_apply_inverse(raw.scene['shelf'].data.root_quat_w[i],
                    raw.scene['ee_frame'].data.target_pos_w[i, 0]-raw.scene['shelf'].data.root_pos_w[i]).tolist(),
                objects=[dict(center=centers[i,j].tolist(), radius=float(layout.radius[i,j]),
                    target=bool(j==0)) for j in active.tolist()]))
        # Exact seed replay includes the frame-specific shared hand bank lifecycle.
        a, _ = env.reset(seed=137)
        snapshot = raw.scene['object_collection'].data.object_link_state_w.clone()
        a = {k:v.clone() for k,v in a.items()}
        b, _ = env.reset(seed=137)
        torch.testing.assert_close(snapshot, raw.scene['object_collection'].data.object_link_state_w, atol=0., rtol=0.)
        for k in a:
            torch.testing.assert_close(a[k], b[k], atol=0., rtol=0.)
        subset = min(8, raw.num_envs)
        before_other = raw.scene['object_collection'].data.object_link_state_w[subset:].clone()
        raw.reset(env_ids=torch.arange(subset, device=raw.device))
        torch.testing.assert_close(before_other, raw.scene['object_collection'].data.object_link_state_w[subset:], atol=0., rtol=0.)
        check_geometry()
        report['repeat_seed_exact'] = report['partial_reset_other_rows_exact'] = True
        done_count = 0
        for step in range(args.steps):
            action = torch.zeros((raw.num_envs, raw.action_manager.total_action_dim), device=raw.device)
            action[:, 6:] = raw._initial_pose_hand_drive
            obs, reward, terminated, truncated, _ = env.step(action)
            assert all(torch.isfinite(v).all() for v in obs.values()) and torch.isfinite(reward).all()
            state = raw._stabilize_state
            expected = 1-state.force_influence+state.force_influence*state.alignment.pow(8)
            expected = torch.where(raw.episode_length_buf > 0, expected, torch.zeros_like(expected))
            torch.testing.assert_close(state.effective_alignment, expected)
            done_count += int((terminated|truncated).sum())
            if step % 100 == 0:
                print(f'V6 checked step {step}/{args.steps}, completed episodes {done_count}', flush=True)
        if args.steps >= 500:
            assert done_count > 0
        report['rollout'] = dict(steps=args.steps, completed_episodes=done_count, finite=True)
    report['status'] = 'passed'
except Exception:
    report['status'] = 'failed'
    report['error'] = traceback.format_exc()
    print(report['error'], flush=True)
finally:
    (output/'report.json').write_text(json.dumps(report, indent=2, default=str), encoding='utf8')
    if env is not None:
        env.close()
    app.close()
if report['status'] != 'passed':
    raise SystemExit(1)
