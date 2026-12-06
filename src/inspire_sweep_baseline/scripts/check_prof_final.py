"""Compare Prof-Final contracts and smoke its GPU reset/observation lifecycle.

All output stays under --output-dir. This is not an iteration-time benchmark;
use train.py and add collection_time + learning_time for that measurement.
"""
from __future__ import annotations

import argparse
import importlib
import json
import math
from pathlib import Path
import sys
import subprocess
import time
import traceback

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--steps", type=int, default=4)
parser.add_argument("--output-dir", type=Path, default=Path("outputs/prof_final_validation"))
parser.add_argument("--config-only", action="store_true")
parser.add_argument("--all-variants", action="store_true")
parser.add_argument("--goal-spawn-v1", action="store_true",
                    help="Validate GoalSpawn-v1 and its observation-only sensor ablations")
parser.add_argument("--variant", choices=("main", "woFT", "woTactile", "woFT-Tactile"), default="main")
parser.add_argument("--goal-spawn-v3", action="store_true",
                    help="Validate GoalSpawn-v3 sensor observation ablations")
parser.add_argument("--goal-spawn-v5", action="store_true",
                    help="Validate GoalSpawn-v5 sensor observation ablations")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
goal_spawn = args.goal_spawn_v1 or args.goal_spawn_v3 or args.goal_spawn_v5
goal_version = '-v5' if args.goal_spawn_v5 else ('-v3' if args.goal_spawn_v3 else '-v1')

# Isaac Sim stage teardown/recreation can stall on Windows. Each variant gets
# its own simulator process, while every child still checks the full contracts.
if args.all_variants:
    combined = None
    child_reports = {}
    for variant in ("main", "woFT", "woTactile", "woFT-Tactile"):
        child_output = args.output_dir.resolve() / variant
        child_args = [arg for arg in sys.argv[1:] if arg != "--all-variants"]
        child_args += ["--variant", variant, "--output-dir", str(child_output)]
        child = subprocess.run([sys.executable, str(Path(__file__).resolve()), *child_args])
        child_report = child_output / "result.json"
        result = json.loads(child_report.read_text(encoding="utf-8")) if child_report.exists() else {
            "status": "failed", "error": f"Child exited {child.returncode} without a report"
        }
        child_reports[variant] = {"exit_code": child.returncode, "status": result["status"],
                                  "report": str(child_report)}
        if combined is None:
            combined = result
        else:
            combined.setdefault("gpu", {}).update(result.get("gpu", {}))
        if result["status"] != "passed" or child.returncode != 0:
            combined["status"] = "failed"
            combined["error"] = result.get("error", f"Child exited {child.returncode}")
            break
    if goal_spawn and not args.config_only and combined['status'] == 'passed':
        import torch
        baseline = torch.load(args.output_dir.resolve()/'main'/'initial_physics.pt', weights_only=True)
        for variant in ('woFT', 'woTactile', 'woFT-Tactile'):
            actual = torch.load(args.output_dir.resolve()/variant/'initial_physics.pt', weights_only=True)
            for name, value in baseline.items():
                torch.testing.assert_close(actual[name], value, atol=1.e-6, rtol=0.)
        combined['same_seed_initial_physics_matches_all_variants'] = True
    combined["children"] = child_reports
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "result.json").write_text(json.dumps(combined, indent=2, default=str), encoding="utf-8")
    print(json.dumps({"status": combined["status"], "report": str(args.output_dir / "result.json")}), flush=True)
    sys.exit(0 if combined["status"] == "passed" else 1)

from cli_args import apply_renderer_compatibility

apply_renderer_compatibility(args)
app = AppLauncher(args).app

import gymnasium as gym
import torch
from tensordict import TensorDict
from isaaclab.envs import ManagerBasedRLEnv, ManagerBasedRLEnvCfg
from isaaclab.utils.math import quat_apply_inverse, quat_conjugate, quat_mul
from isaaclab_tasks.utils import load_cfg_from_registry, parse_env_cfg
import inspire_sweep_baseline  # noqa: F401

BASE = "inspire_sweep_baseline/Inspire-Sweep-Prof-Revision-Hard-v0_3_4-IK-v3-1"
PREFIX = "inspire_sweep_baseline/Inspire-Sweep-Prof-Final"
VARIANTS = [("-v0", 108, ()), ("-woFT-v0", 102, ("wrist_wrench",)),
            ("-woTactile-v0", 91, ("tactile",)),
            ("-woFT-Tactile-v0", 85, ("tactile", "wrist_wrench"))]
if goal_spawn:
    PREFIX += '-GoalSpawn'
    VARIANTS = [(suffix.replace('-v0', goal_version), dim, removed) for suffix, dim, removed in VARIANTS]
FAST = {"fast_initial_collision_fk", "fast_paired_tactile_projection",
        "fast_contact_sensor_reset", "prefetch_reset_scenes"}
output = args.output_dir.resolve()
output.mkdir(parents=True, exist_ok=True)
report = {"status": "running", "num_envs": args.num_envs,
          "configuration": {}, "models": {}, "gpu": {}}


def normalized(value):
    """Compare serialized fields, without treating Cfg wrapper types as fields."""
    if isinstance(value, dict):
        return {str(k): normalized(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [normalized(v) for v in value]
    if callable(value):
        return f"{value.__module__}:{value.__qualname__}"
    if isinstance(value, Path):
        return str(value)
    return value


def differences(before, after, path=""):
    if isinstance(before, dict) and isinstance(after, dict):
        return [change for key in sorted(before.keys() | after.keys())
                for change in differences(before.get(key), after.get(key), path + "/" + key)]
    if before == after:
        return []
    return [{"path": path, "before": before, "after": after}]


def config(task, key="env_cfg_entry_point"):
    return load_cfg_from_registry(task, key)


def compare_contracts():
    base, fast, main = config(BASE), config(BASE + "-Fast"), config(PREFIX + "-v0")
    baseline = normalized(base.to_dict())
    main_values = normalized(main.to_dict())
    changes = differences(baseline, main_values)
    report["configuration"]["base_to_final"] = changes
    allowed = {"/" + key for key in FAST} | {
        "/reset_recovery_enabled", "/reset_scene_round_budget", "/reset_hand_batch_budget",
        "/events/object_spawn/func", "/events/object_spawn/params/support_std_m"}
    assert {change["path"] for change in changes} <= allowed, changes
    assert main.events.object_spawn.params["support_std_m"] == .0003
    assert all(getattr(main, key) is True for key in FAST)
    assert main.events.object_spawn.func is not base.events.object_spawn.func
    fast_changes = differences(normalized(fast.to_dict()), main_values)
    report["configuration"]["fast_to_final"] = fast_changes
    assert {change["path"] for change in fast_changes} <= {
        "/events/object_spawn/func", "/events/object_spawn/params/support_std_m"}, fast_changes
    assert type(main).__bases__ == (ManagerBasedRLEnvCfg,), type(main).__mro__
    runtime_ref = gym.spec(PREFIX + "-v0").entry_point
    runtime_module, runtime_name = runtime_ref.split(":")
    runtime = getattr(importlib.import_module(runtime_module), runtime_name)
    assert runtime.__bases__ == (ManagerBasedRLEnv,), runtime.__mro__
    old_runner = normalized(config(BASE, "rsl_rl_cfg_entry_point").to_dict())
    main_runner = normalized(config(PREFIX + "-v0", "rsl_rl_cfg_entry_point").to_dict())
    ppo_changes = differences(old_runner, main_runner)
    report["configuration"]["base_to_final_ppo"] = ppo_changes
    assert {change["path"] for change in ppo_changes} <= {
        "/experiment_name", "/actor/class_name", "/critic/class_name",
        "/actor/raw_observation_dim", "/critic/raw_observation_dim"}, ppo_changes
    assert main_runner["actor"]["raw_observation_dim"] == 108
    assert main_runner["critic"]["raw_observation_dim"] == 108
    policy_order = list(main_values["observations"]["policy"])
    report["configuration"]["policy_order"] = policy_order
    for suffix, dim, removed in VARIANTS:
        task = PREFIX + suffix
        variant = config(task)
        expected = normalized(main.to_dict())
        for term in removed:
            expected["observations"]["policy"][term] = None
        delta = differences(expected, normalized(variant.to_dict()))
        assert delta == [], (task, delta)
        if removed:
            assert issubclass(type(variant), type(main))
        runner = normalized(config(task, "rsl_rl_cfg_entry_point").to_dict())
        runner_delta = differences(main_runner, runner)
        assert {change["path"] for change in runner_delta} <= {
            "/experiment_name", "/actor/class_name", "/critic/class_name",
            "/actor/raw_observation_dim", "/critic/raw_observation_dim"}, runner_delta
        assert runner["actor"]["raw_observation_dim"] == dim
        assert runner["critic"]["raw_observation_dim"] == dim
        assert gym.spec(task).entry_point == runtime_ref
        report["configuration"][task] = {
            "policy_dim": dim, "removed_policy_terms": removed,
            "environment_changes": differences(main_values, normalized(variant.to_dict())),
            "ppo_changes": runner_delta, "runtime": runtime_ref,
        }
    # Reconstruct the original again to catch accidental mutation of shared Cfgs.
    assert normalized(config(BASE).to_dict()) == baseline
    report["configuration"]["original_config_preserved"] = True


def resolve_class(reference):
    module, name = reference.split(":")
    return getattr(importlib.import_module(module), name)


def compare_goal_spawn_contracts():
    """Every sensor variant may change only removed terms and model input dims."""
    version_suffix = goal_version
    main = config(PREFIX+version_suffix)
    main_values = normalized(main.to_dict())
    parent_task = (PREFIX+'-v4' if args.goal_spawn_v5 else PREFIX+'-v2' if args.goal_spawn_v3 else
                   'inspire_sweep_baseline/Inspire-Sweep-Prof-Final-v0')
    parent_before = normalized(config(parent_task).to_dict())
    original_before = normalized(config(PREFIX+'-v0').to_dict())
    assert type(main).__bases__ == (type(config(parent_task)),)
    runtime_ref = gym.spec(PREFIX+version_suffix).entry_point
    runner_cfg = config(PREFIX+version_suffix, 'rsl_rl_cfg_entry_point')
    main_runner = normalized(runner_cfg.to_dict())
    assert main.max_obstacles == (6 if args.goal_spawn_v5 else 10 if args.goal_spawn_v3 else 5) and main.obstacle_observation_slots == 16
    assert main_runner['obs_groups'] == {'actor': ['policy', 'obstacles'], 'critic': ['policy', 'obstacles']}
    report['configuration']['policy_order'] = list(main_values['observations']['policy'])
    for suffix, dim, removed in VARIANTS:
        task = PREFIX+suffix
        variant = config(task)
        values = normalized(variant.to_dict())
        expected = normalized(main.to_dict())
        for term in removed:
            expected['observations']['policy'][term] = None
        assert differences(expected, values) == [], (task, differences(expected, values))
        runner = config(task, 'rsl_rl_cfg_entry_point')
        runner_values = normalized(runner.to_dict())
        delta = differences(main_runner, runner_values)
        expected_paths = {'/experiment_name', '/actor/raw_observation_dim', '/critic/raw_observation_dim'} if removed else set()
        assert {change['path'] for change in delta} == expected_paths, (task, delta)
        if removed:
            assert type(variant).__bases__ == (type(main),)
            assert type(runner).__bases__ == (type(runner_cfg),)
        assert gym.spec(task).entry_point == runtime_ref
        assert runner_values['actor']['raw_observation_dim'] == runner_values['critic']['raw_observation_dim'] == dim
        report['configuration'][task] = dict(policy_dim=dim, removed_policy_terms=removed,
            environment_changes=differences(main_values, values), ppo_changes=delta,
            runtime=runtime_ref, sensors_rewards_spawn_controls_preserved=True,
            actor_and_critic_use_same_reduced_inputs=True)
    assert normalized(config(PREFIX+version_suffix).to_dict()) == main_values
    assert normalized(config(parent_task).to_dict()) == parent_before
    assert normalized(config(PREFIX+'-v0').to_dict()) == original_before
    report['configuration']['original_config_preserved'] = True


def check_models():
    """Exercise every ablation with real RSL-RL PPO and its declared model."""
    from importlib.metadata import version
    from isaaclab_rl.rsl_rl import handle_deprecated_rsl_rl_cfg
    from rsl_rl.algorithms import PPO
    from rsl_rl.storage import RolloutStorage
    torch.manual_seed(137)
    for suffix, dim, _ in VARIANTS:
        task = PREFIX + suffix
        runner = handle_deprecated_rsl_rl_cfg(
            config(task, "rsl_rl_cfg_entry_point"), version("rsl-rl-lib")
        ).to_dict()
        observations = TensorDict({"policy": torch.randn(4, dim),
                                   "obstacles": torch.zeros(4, 176)}, batch_size=[4])
        slots = observations["obstacles"].unflatten(-1, (16, 11))
        slots[:, :2, 0] = 1.
        slots[:, :2, 1:] = torch.randn(4, 2, 10) * .1
        models = []
        for kind, output_dim in (("actor", 12), ("critic", 1)):
            model_cfg = dict(runner[kind])
            model_cls = resolve_class(model_cfg.pop("class_name"))
            models.append(model_cls(observations, runner["obs_groups"], kind, output_dim, **model_cfg))
        actor, critic = models
        assert actor.raw_observation_dim == critic.raw_observation_dim == dim
        assert actor(observations).shape == (4, 12)
        assert critic(observations).shape == (4, 1)
        assert actor.as_jit().input_size == dim + 176
        optimizer_cfg = dict(runner["algorithm"])
        optimizer_cfg.pop("class_name")
        # PPO.construct_algorithm consumes this model-construction option.
        assert optimizer_cfg.pop("share_cnn_encoders", False) is False
        algorithm = PPO(actor, critic, RolloutStorage("rl", 4, 2, observations, [12]), **optimizer_cfg)
        before = [model.obstacle_encoder.mlp[0].weight.detach().clone() for model in models]
        with torch.inference_mode():
            for _ in range(2):
                algorithm.act(observations)
                algorithm.process_env_step(observations, torch.ones(4), torch.zeros(4, dtype=torch.long), {})
            algorithm.compute_returns(observations)
        losses = algorithm.update()
        assert all(math.isfinite(float(value)) for value in losses.values()), losses
        assert all(not torch.equal(model.obstacle_encoder.mlp[0].weight, previous)
                   for model, previous in zip(models, before))
        assert all(torch.isfinite(parameter).all() for model in models for parameter in model.parameters())
        report["models"][task] = {"policy_dim": dim, "encoded_input_dim": dim + 16,
                                 "export_input_dim": dim + 176, "ppo_losses": losses,
                                 "both_encoders_updated": True}


def frozen_boxes(env):
    return {f"_{prefix}_{kind}_{field}": getattr(env, f"_{prefix}_{kind}_{field}").clone()
            for prefix in ("obb", "perceived") for kind in ("target", "obstacle")
            for field in ("pos_w", "quat_w", "size")}


def check_supported_boxes(env):
    robot = env.scene["robot"].data
    maxima = {}
    for kind in ("target", "obstacle"):
        p = getattr(env, f"_perceived_{kind}_pos_w")
        q = getattr(env, f"_perceived_{kind}_quat_w")
        size = getattr(env, f"_perceived_{kind}_size")
        clean_p = getattr(env, f"_obb_{kind}_pos_w")
        clean_size = getattr(env, f"_obb_{kind}_size")
        mask = torch.ones(env.num_envs, dtype=torch.bool, device=env.device) if kind == "target" else env._obb_valid
        root_p, root_q = robot.root_pos_w, robot.root_quat_w
        if kind == "obstacle":
            root_p, root_q = root_p[:, None].expand_as(p), root_q[:, None].expand_as(q)
        base_p = quat_apply_inverse(root_q, p - root_p)
        clean_base_p = quat_apply_inverse(root_q, clean_p - root_p)
        base_q = quat_mul(quat_conjugate(root_q), q)
        residual = (base_p[..., 2] - .5 * size[..., 2]) - (clean_base_p[..., 2] - .5 * clean_size[..., 2])
        assert p.data_ptr() != clean_p.data_ptr()
        assert size.data_ptr() != clean_size.data_ptr()
        if mask.any():
            assert base_q[mask][..., 1:3].abs().max() < 2.e-6
            torch.testing.assert_close(q[mask].norm(dim=-1), torch.ones_like(residual[mask]), atol=2.e-6, rtol=0.)
            assert residual[mask].abs().max() <= .000902, residual[mask].abs().max()
            assert (base_p[..., :2] - clean_base_p[..., :2])[mask].abs().max() <= .009002
            assert ((size / clean_size.clamp_min(1.e-12) - 1.)[mask].abs() <= .090002).all()
            maxima[kind] = {"base_quaternion_xy_max": float(base_q[mask][..., 1:3].abs().max()),
                            "support_residual_max_m": float(residual[mask].abs().max()),
                            "visible_box_count": int(mask.sum())}
    return maxima


def check_gpu(task, dim):
    cfg = parse_env_cfg(task, device="cuda:0", num_envs=args.num_envs)
    cfg.seed = 137
    cfg.log_dir = str(output / task.rsplit("/", 1)[-1])
    # A 64-environment smoke does not need the 2048-environment pair capacity.
    if args.num_envs <= 64:
        cfg.sim.physx.gpu_found_lost_aggregate_pairs_capacity = 2**20
    env = None
    result = {}
    try:
        torch.cuda.synchronize()
        started = time.perf_counter()
        env = gym.make(task, cfg=cfg)
        raw = env.unwrapped
        torch.cuda.synchronize()
        result["construction_s"] = time.perf_counter() - started
        observations, _ = env.reset(seed=137)
        assert observations["policy"].shape == (args.num_envs, dim)
        assert observations["obstacles"].shape == (args.num_envs, 176)
        assert all(torch.isfinite(value).all() for value in observations.values())
        if goal_spawn:
            torch.save(dict(objects=raw.scene['object_collection'].data.object_link_state_w.cpu(),
                joints=raw.scene['robot'].data.joint_pos.cpu(),
                goal=raw.command_manager.get_command('target_goal_pos').cpu(),
                active=raw._active_object_mask.cpu(), outside=raw._hand_spawn_outside.cpu()),
                output/'initial_physics.pt')
            from importlib.metadata import version
            from isaaclab_rl.rsl_rl import handle_deprecated_rsl_rl_cfg
            runner = handle_deprecated_rsl_rl_cfg(config(task, 'rsl_rl_cfg_entry_point'), version('rsl-rl-lib')).to_dict()
            actual_observations = TensorDict(observations, batch_size=[args.num_envs])
            for kind, output_dim in (('actor', 12), ('critic', 1)):
                model_cfg = dict(runner[kind])
                model_cls = resolve_class(model_cfg.pop('class_name'))
                model = model_cls(actual_observations, runner['obs_groups'], kind, output_dim, **model_cfg).to(raw.device)
                with torch.inference_mode():
                    prediction = model(actual_observations)
                    assert prediction.shape == (args.num_envs, output_dim)
                    assert torch.isfinite(prediction).all()
                    assert model.get_latent(actual_observations).shape == (args.num_envs, dim+16)
                result[kind+'_actual_policy_dim'] = model.obs_dim
                result[kind+'_actual_encoded_input_dim'] = dim+16
        result["supported_boxes"] = check_supported_boxes(raw)
        assert hasattr(raw, "_contact_reset_batch")
        result["contact_sensor_count"] = len(raw.scene.sensors)
        result['sensor_names'] = sorted(raw.scene.sensors)
        result["contact_reset_buffer_count"] = len(raw._contact_reset_batch.fields())
        current = frozen_boxes(raw)
        action = torch.zeros((args.num_envs, raw.action_manager.total_action_dim), device=raw.device)
        torch.cuda.synchronize()
        started = time.perf_counter()
        for _ in range(args.steps):
            length_before = raw.episode_length_buf.clone()
            observations, reward, _, _, _ = env.step(action)
            assert torch.isfinite(reward).all()
            assert all(torch.isfinite(value).all() for value in observations.values())
            unchanged = raw.episode_length_buf > length_before
            for name, before in current.items():
                assert torch.equal(getattr(raw, name)[unchanged], before[unchanged]), name
            current = frozen_boxes(raw)
        torch.cuda.synchronize()
        result["steps_s"] = time.perf_counter() - started
        # A real partial reset must preserve every other row of both snapshots.
        selected = torch.tensor(sorted({0, args.num_envs // 2}), device=raw.device)
        unaffected = torch.ones(args.num_envs, dtype=torch.bool, device=raw.device)
        unaffected[selected] = False
        before = frozen_boxes(raw)
        raw.reset(env_ids=selected)
        for name, previous in before.items():
            assert torch.equal(getattr(raw, name)[unaffected], previous[unaffected]), name
        result["partial_reset_preserved_other_rows"] = True
        result["partial_supported_boxes"] = check_supported_boxes(raw)
        result["observations_frozen_between_resets"] = True
        result["policy_dim"] = dim
        result["status"] = "passed"
        report["gpu"][task] = result
    finally:
        if env is not None:
            env.unwrapped.command_manager.set_debug_vis(False)
            env.close()


try:
    if goal_spawn:
        compare_goal_spawn_contracts()
    else:
        compare_contracts()
    check_models()
    if not args.config_only:
        assert args.num_envs > 1, "Use at least two environments for partial reset verification"
        report["gpu_device"] = torch.cuda.get_device_name()
        index = ("main", "woFT", "woTactile", "woFT-Tactile").index(args.variant)
        chosen = VARIANTS[index:index+1]
        for suffix, dim, _ in chosen:
            print("SMOKE", PREFIX + suffix, flush=True)
            check_gpu(PREFIX + suffix, dim)
    report["status"] = "passed"
except Exception:
    report["status"] = "failed"
    report["error"] = traceback.format_exc()
    raise
finally:
    (output / "result.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(json.dumps({"status": report["status"], "report": str(output / "result.json")}), flush=True)
    app.close()
