"""Native V7 contract, reset, observable-center reward and training-policy checks."""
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
parser.add_argument('--num_envs', type=int, default=64)
parser.add_argument('--steps', type=int, default=520)
parser.add_argument('--output', type=Path, default=Path('outputs/prof_final_goal_spawn_v7_validation/native'))
parser.add_argument('--checkpoint', type=Path)
parser.add_argument('--stress-reset', action='store_true')
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
apply_renderer_compatibility(args)
app = AppLauncher(args).app
output = args.output.resolve()
output.mkdir(parents=True, exist_ok=True)
report = {'status': 'running'}
env = None
try:
    import gymnasium as gym
    import torch
    from isaaclab.envs import ManagerBasedRLEnvCfg
    from isaaclab_tasks.utils import load_cfg_from_registry, parse_env_cfg
    from isaaclab.utils.math import quat_apply_inverse, quat_apply, quat_mul, quat_conjugate
    import inspire_sweep_baseline
    import check_prof_final_goal_spawn as helper
    from inspire_sweep_baseline.mdp.common.prof_final_spawn_directions import negative_x_goal

    task = 'Inspire-Sweep-After-Final-v0'
    parent_task = 'inspire_sweep_baseline/Inspire-Sweep-Prof-Final-GoalSpawn-v6-test-v2'
    before = load_cfg_from_registry(parent_task, 'env_cfg_entry_point')
    cfg = load_cfg_from_registry(task, 'env_cfg_entry_point')
    runner = load_cfg_from_registry(task, 'rsl_rl_cfg_entry_point')
    report['task_id'], report['experiment_name'] = task, runner.experiment_name
    old_runner = load_cfg_from_registry(parent_task, 'rsl_rl_cfg_entry_point')
    report['contract_changes'] = helper.differences(helper.normalized(before.to_dict()), helper.normalized(cfg.to_dict()))
    report['runner_changes'] = helper.differences(helper.normalized(old_runner.to_dict()), helper.normalized(runner.to_dict()))
    assert {c['path'] for c in report['contract_changes']} == {
        '/events/object_geometry/func', '/events/object_spawn/params/ik_params/four_direction_hand_start',
        '/formation_mode', '/rewards/contact_formation/weight',
        '/rewards/obstacle_contact/weight', '/rewards/obstacle_displacement/weight',
        '/events/object_spawn/params/obstacle_slot_swap_probability',
        '/events/object_spawn/params/obstacle_slot_dropout_probability',
        '/events/object_spawn/params/scene_observer',
        '/observations/obstacles/initial_positions/func'}, report['contract_changes']
    assert type(cfg).__bases__ == (ManagerBasedRLEnvCfg,)
    assert runner.actor.encoder_activation == runner.critic.encoder_activation == 'lrelu'
    assert cfg.rewards.obstacle_contact.weight == before.rewards.obstacle_contact.weight*3.
    assert cfg.rewards.obstacle_displacement.weight == before.rewards.obstacle_displacement.weight*3.
    assert runner.experiment_name == 'inspire_sweep_after_final_v0'
    assert cfg.events.object_spawn.params['scene_observer'].__name__ == 'observe_goal_spawn_volume_batch'
    report['obstacle_weights'] = dict(force=cfg.rewards.obstacle_contact.weight,
                                    displacement=cfg.rewards.obstacle_displacement.weight)
    assert {c['path'] for c in report['runner_changes']} == {'/experiment_name'}
    assert cfg.events.object_spawn.params['obstacle_slot_swap_probability'] == .01
    assert cfg.events.object_spawn.params['obstacle_slot_dropout_probability'] == .01
    assert 'obstacle_slot_swap_probability' not in before.events.object_spawn.params
    cfg = parse_env_cfg(task, device=args.device or 'cuda:0', num_envs=args.num_envs)
    cfg.seed, cfg.log_dir = 42, str(output)
    started = time.perf_counter()
    env = gym.make(task, cfg=cfg)
    raw = env.unwrapped
    report['construction_s'] = time.perf_counter()-started
    report['reset_batches'] = []

    def slot_contract():
        from inspire_sweep_baseline.mdp.observation_functions.prof_final import ordered_obstacle_obbs_in_eef
        from inspire_sweep_baseline.mdp.common.prof_revision_geometry import obb_in_eef
        actual = ordered_obstacle_obbs_in_eef(raw).reshape(raw.num_envs, 16, 11)
        valid = raw._obstacle_slot_valid
        assert torch.equal(actual[..., 0].bool(), valid)
        assert not ((~valid[:, :-1]) & valid[:, 1:]).any()
        assert not actual[~valid].any()
        boxes = obb_in_eef(raw, raw._perceived_obstacle_pos_w,
                          raw._perceived_obstacle_quat_w, raw._perceived_obstacle_size)
        expected = boxes.gather(1, raw._obstacle_slot_order[..., None].expand(-1, -1, 10))
        torch.testing.assert_close(actual[..., 1:][valid], expected[valid], atol=0., rtol=0.)
        assert (valid.sum(-1) <= raw._obb_valid.sum(-1)).all()

    def geometry(ids=None):
        ids = torch.arange(raw.num_envs, device=raw.device) if ids is None else ids
        layout = raw._fast_layout
        data, shelf = raw.scene['object_collection'].data, raw.scene['shelf'].data
        sq = shelf.root_quat_w[ids, None].expand(-1, 17, -1)
        roots = quat_apply_inverse(sq, data.object_link_pos_w[ids]-shelf.root_pos_w[ids, None])
        q = quat_mul(quat_conjugate(sq), data.object_link_quat_w[ids])
        centers = roots+quat_apply(q, layout.bounds[ids].mean(-2))
        start = centers[:, 0]
        delta = quat_apply_inverse(shelf.root_quat_w[ids], raw.sweep_dir[ids])
        goal = start+delta
        radius = ((layout.bounds[ids, 0, 1, :2]-layout.bounds[ids, 0, 0, :2])/2).norm(dim=-1)
        assert (start[:, 1].abs() <= .35+2.e-5).all()
        assert (start[:, 0].abs()+radius <= .2+2.e-5).all()
        assert (goal[:, 0].abs()+radius <= .2+2.e-5).all()
        assert (goal[:, 1].abs()+radius <= .5+2.e-5).all()
        distance = delta[:, :2].norm(dim=-1)
        assert ((distance >= .05-2.e-5) & (distance <= .15+2.e-5)).all()
        assert torch.equal(raw._active_object_mask[ids, 1:].sum(-1), raw._goal_spawn_requested[ids])
        hand = quat_apply_inverse(shelf.root_quat_w[ids],
            raw.scene['ee_frame'].data.target_pos_w[ids, 0]-shelf.root_pos_w[ids])
        rear = negative_x_goal(start, goal)
        assert (hand[rear, 0] < start[rear, 0]+2.e-5).all()
        assert not raw._hand_spawn_outside[ids][rear].any()
        low = raw._hand_spawn_reservation['hand_center'][ids]-raw._hand_spawn_reservation['hand_half'][ids]
        high = raw._hand_spawn_reservation['hand_center'][ids]+raw._hand_spawn_reservation['hand_half'][ids]
        offset, half = layout.target_geometry(ids)
        gap = torch.where(goal[:, 1] <= start[:, 1], low[:, 1]-start[:, 1]-half[:, 1],
                          start[:, 1]-half[:, 1]-high[:, 1])
        assert (gap[~rear] >= .003-2.e-5).all()
        report['reset_batches'].append(dict(count=len(ids), negative_x=int(rear.sum()),
            negative_x_above_y=int((rear & (hand[:, 1] > start[:, 1])).sum()),
            negative_x_below_y=int((rear & (hand[:, 1] < start[:, 1])).sum()),
            obstacles=int(raw._active_object_mask[ids, 1:].sum()),
            rounds=float(raw._initial_pose_metrics['Reset/hand_scene_rounds'])))

    with torch.inference_mode():
        for seed in (42, 137):
            obs, _ = env.reset(seed=seed)
            geometry()
            slot_contract()
            assert all(torch.isfinite(v).all() for v in obs.values())
        report['observation_shapes'] = {k:list(v.shape) for k,v in obs.items()}
        report['action_dim'] = raw.action_manager.total_action_dim
        arm = raw.action_manager.get_term('arm_action')
        hand = raw.action_manager.get_term('gripper_action')
        report['control_contract'] = dict(arm_dim=arm.action_dim, hand_dim=hand.action_dim,
            arm_class=type(arm).__name__, hand_class=type(hand).__name__,
            arm_target_types=arm.cfg.controller_cfg.target_types,
            arm_task_frame_rel_path=arm.cfg.task_frame_rel_path,
            arm_position_scale=arm.cfg.position_scale, arm_orientation_scale=arm.cfg.orientation_scale)
        report['observation_terms'] = dict(active=raw.observation_manager.active_terms,
            dimensions=raw.observation_manager.group_obs_term_dim)
        first, _ = env.reset(seed=137)
        first = {k:v.clone() for k,v in first.items()}
        first_state = raw.scene['object_collection'].data.object_link_state_w.clone()
        obs, _ = env.reset(seed=137)
        torch.testing.assert_close(first_state, raw.scene['object_collection'].data.object_link_state_w, atol=0., rtol=0.)
        for key in first:
            torch.testing.assert_close(first[key], obs[key], atol=0., rtol=0.)
        report['repeat_seed_exact'] = True
        subset = torch.arange(min(8, raw.num_envs), device=raw.device)
        untouched = raw.scene['object_collection'].data.object_link_state_w[len(subset):].clone()
        untouched_order = raw._obstacle_slot_order[len(subset):].clone()
        untouched_valid = raw._obstacle_slot_valid[len(subset):].clone()
        obs, _ = raw.reset(env_ids=subset)
        geometry(subset)
        torch.testing.assert_close(untouched, raw.scene['object_collection'].data.object_link_state_w[len(subset):], atol=0., rtol=0.)
        report['partial_reset_other_rows_exact'] = True
        torch.testing.assert_close(untouched_order, raw._obstacle_slot_order[len(subset):], atol=0., rtol=0.)
        torch.testing.assert_close(untouched_valid, raw._obstacle_slot_valid[len(subset):], atol=0., rtol=0.)
        slot_contract()
        report['obstacle_slot_contract'] = dict(base_y_ascending=True,
            adjacent_swap_probability=.01, dropout_probability=.01, compact_zero_suffix=True,
            frozen_until_reset=True, partial_reset_other_slots_exact=True)
        if args.stress_reset:
            # Force ordinary finite-search failures through the native caller.
            import inspire_sweep_baseline.mdp.common.prof_revision_initial_pose as old_pose
            import inspire_sweep_baseline.mdp.common.prof_final_spawn_pose as old_goal_pose
            old_samplers = (old_pose.sample_hand_aware_scene, old_goal_pose.sample_goal_spawn_scene)
            legacy_calls = [0]
            def legacy_trap(*inputs, **kwargs):
                legacy_calls[0] += 1
                raise AssertionError('V7 entered a legacy finite-budget reset sampler')
            old_pose.sample_hand_aware_scene = old_goal_pose.sample_goal_spawn_scene = legacy_trap
            layout = raw._fast_layout
            original_pack = layout.pack
            forced = {'packing':0, 'snapshot':0, 'ik':0}
            original_solve = raw._fast_ik.solve
            def delayed_solve(*inputs, **kwargs):
                result = original_solve(*inputs, **kwargs)
                if forced['ik'] < 2:
                    result[1].zero_()
                    forced['ik'] += 1
                return result
            raw._fast_ik.solve = delayed_solve
            try:
                obs, _ = raw.reset(seed=1912)
                geometry()
            finally:
                raw._fast_ik.solve = original_solve
            def delayed_pack(*inputs, **kwargs):
                result = original_pack(*inputs, **kwargs)
                if forced['packing'] < 3:
                    result[-1].zero_()
                    forced['packing'] += 1
                return result
            layout.pack = delayed_pack
            try:
                raw.reset(env_ids=subset)
                geometry(subset)
            finally:
                layout.pack = original_pack
            import inspire_sweep_baseline.mdp.event_functions.prof_revision as revision_events
            original_snapshot = revision_events._snapshot
            def delayed_snapshot(env, ids, *inputs, **kwargs):
                if forced['snapshot'] == 0:
                    forced['snapshot'] += 1
                    raise revision_events.TargetOccludedError(ids[:1])
                return original_snapshot(env, ids, *inputs, **kwargs)
            revision_events._snapshot = delayed_snapshot
            try:
                obs, _ = raw.reset(env_ids=subset)
                geometry(subset)
            finally:
                revision_events._snapshot = original_snapshot
                old_pose.sample_hand_aware_scene, old_goal_pose.sample_goal_spawn_scene = old_samplers
            assert forced == {'packing':3, 'snapshot':1, 'ik':2}, forced
            report['native_injected_failures_recovered'] = forced
            assert legacy_calls[0] == 0
            report['legacy_budget_path_calls'] = legacy_calls[0]
            # Exercise the final snapshot's recorded-overflow branch without
            # moving physical objects or changing which ones were requested.
            spawn_params = raw.event_manager.get_term_cfg('object_spawn').params
            original_observer = spawn_params['scene_observer']
            def recorded_overflow(*inputs, **kwargs):
                result = original_observer(*inputs, **kwargs)
                result[-1][result[-1] == 0] = 2
                return result
            spawn_params['scene_observer'] = recorded_overflow
            try:
                obs, _ = raw.reset(env_ids=subset)
                geometry(subset)
                slot_contract()
                assert float(raw._reset_diagnostics['Reset/slot_overflow_truncations']) == 1.
                report['recorded_overflow_reset_continues'] = True
            finally:
                spawn_params['scene_observer'] = original_observer
        # Policy uses noisy snapshots; reward uses the separate clean fragment.
        frozen = raw._perceived_target_pos_w.clone()
        clean_frozen = raw._obb_target_pos_w.clone()
        from inspire_sweep_baseline.mdp.common.prof_final_pad_alignment import update_pad_alignment
        reward_before_noise = raw._formation.clone()
        raw._perceived_target_pos_w += raw._perceived_target_pos_w.new_tensor([.3, -.2, .4])
        update_pad_alignment(raw)
        torch.testing.assert_close(raw._formation, reward_before_noise, atol=0., rtol=0.)
        raw._perceived_target_pos_w.copy_(frozen)
        report['finger_reward_ignores_observation_noise'] = True
        report['reward_center_buffer'] = '_obb_target_pos_w: clean episode-initial visible-part OBB'
        done_count = 0
        frozen_order, frozen_valid = raw._obstacle_slot_order.clone(), raw._obstacle_slot_valid.clone()
        raw_scores = []
        actor = None
        if args.checkpoint:
            from tensordict import TensorDict
            from inspire_sweep_baseline.agent.prof_final_models import ProfFinalModel
            params = runner.actor.to_dict()
            params.pop('class_name')
            import inspect
            params = {k:v for k,v in params.items() if k in inspect.signature(ProfFinalModel.__init__).parameters}
            actor = ProfFinalModel(TensorDict(obs, batch_size=[raw.num_envs]), runner.obs_groups,
                                   'actor', raw.action_manager.total_action_dim, **params).to(raw.device)
            saved = torch.load(args.checkpoint, map_location=raw.device, weights_only=False)
            actor.load_state_dict(saved['actor_state_dict'], strict=True)
            actor.eval()
        started = time.perf_counter()
        for step in range(args.steps):
            if actor is None:
                action = torch.zeros((raw.num_envs, raw.action_manager.total_action_dim), device=raw.device)
                action[:, 6:] = raw._initial_pose_hand_drive
            else:
                action = actor(obs)
            obs, reward, terminated, truncated, _ = env.step(action)
            assert all(torch.isfinite(v).all() for v in obs.values()) and torch.isfinite(reward).all()
            assert ((raw._formation >= 0.) & (raw._formation <= 1.+1.e-6)).all()
            raw_scores.append(float(raw._formation.mean()))
            done = terminated | truncated
            done_count += int(done.sum())
            keep = ~done
            slot_contract()
            torch.testing.assert_close(frozen_order[keep], raw._obstacle_slot_order[keep], atol=0., rtol=0.)
            torch.testing.assert_close(frozen_valid[keep], raw._obstacle_slot_valid[keep], atol=0., rtol=0.)
            frozen_order, frozen_valid = raw._obstacle_slot_order.clone(), raw._obstacle_slot_valid.clone()
            torch.testing.assert_close(frozen[keep], raw._perceived_target_pos_w[keep], atol=0., rtol=0.)
            torch.testing.assert_close(clean_frozen[keep], raw._obb_target_pos_w[keep], atol=0., rtol=0.)
            frozen = raw._perceived_target_pos_w.clone()
            clean_frozen = raw._obb_target_pos_w.clone()
            if step % 100 == 0:
                # Recompute from native pads and the clean visible-part OBB.
                robot = raw.scene['robot'].data
                q = robot.body_link_quat_w[:, raw._alignment_pad_ids]
                p = robot.body_link_pos_w[:, raw._alignment_pad_ids]
                pad = p+quat_apply(q, raw._alignment_pad_offsets.expand(raw.num_envs, -1, -1))
                z = torch.zeros_like(pad)
                z[..., 2] = 1.
                normal = quat_apply(q, z)
                toward = raw._obb_target_pos_w[:, None]-pad
                expected = ((normal*toward).sum(-1)/toward.norm(dim=-1).clamp_min(1.e-8)).square().mean(-1)
                torch.testing.assert_close(raw._formation, expected, atol=2.e-6, rtol=2.e-6)
                print(f'V7 checked {step}/{args.steps}, done={done_count}, alignment={raw_scores[-1]:.5f}', flush=True)
        report['rollout'] = dict(steps=args.steps, completed_episodes=done_count, finite=True,
            elapsed_s=time.perf_counter()-started, pad_score_mean=sum(raw_scores)/max(len(raw_scores), 1),
            weight=cfg.rewards.contact_formation.weight, checkpoint=str(args.checkpoint))
        assert args.steps < 500 or done_count > 0
    report['status'] = 'passed'
except Exception:
    report['status'], report['error'] = 'failed', traceback.format_exc()
    print(report['error'], flush=True)
finally:
    (output/'report.json').write_text(json.dumps(report, indent=2, default=str), encoding='utf8')
    if env is not None:
        env.close()
    app.close()
if report['status'] != 'passed':
    raise SystemExit(1)
