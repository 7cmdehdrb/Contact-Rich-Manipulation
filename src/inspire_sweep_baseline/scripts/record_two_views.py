"""Two-view checkpoint recording with fresh reset layouts and selectable target shape."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
import secrets
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cli_args

# Change these values to select the environment, checkpoint and duration in seconds.
# CLI --task, --checkpoint and --seconds override these defaults. Relative paths are
# resolved from the working directory; run this script from the workspace root.
DEFAULT_TASK = 'inspire_sweep_baseline/Inspire-Sweep-Prof-Final-v0'
DEFAULT_CHECKPOINT = None  # Set a matching checkpoint here, or pass --checkpoint.
DEFAULT_SECONDS = 60.0
DEFAULT_WIDTH = 1280
DEFAULT_HEIGHT = 720


# Canonical names accepted by RevisionObjectSpawnerCfg (checked against its roster).
TARGET_KINDS = (
    'cylinder', 'cube', 'mug', 'bottle', '003_cracker_box', '004_sugar_box',
    '005_tomato_soup_can', '002_master_chef_can',
)
V1_OBJECT_KINDS = TARGET_KINDS + ('tumbler', 'oval_bottle')
V4_OBJECT_KINDS = V1_OBJECT_KINDS + ('tumbler_easy', 'tumbler_medium', 'oval_bottle_easy', 'oval_bottle_medium')


def resolve_seed(seed):
    return secrets.randbelow(2**31) if seed is None else seed


def configure_recording(cfg, target_kind, reuse_reset_cache=False):
    """Modify this playback config only; retain native geometry and IK checks."""
    changes = {}
    if target_kind != 'native':
        collection = getattr(cfg.scene, 'object_collection', None)
        objects = getattr(collection, 'rigid_objects', {})
        target = objects.get('mass_cylinder')
        spawn = getattr(target, 'spawn', None)
        if spawn is None or not hasattr(spawn, 'kind_override'):
            raise ValueError('--target-kind requires a Revision/Prof-Final target spawner with kind_override')
        if target_kind != 'random' and target_kind not in V4_OBJECT_KINDS:
            raise ValueError(f'Unsupported target kind: {target_kind}')
        spawner = getattr(getattr(spawn, 'func', None), '__name__', '')
        if spawner == 'spawn_v5_objects':
            if target_kind in V1_OBJECT_KINDS[len(TARGET_KINDS):]:
                raise ValueError(f'{target_kind} is a Hard shape excluded from the v5 pool')
        elif spawner != 'spawn_v4_objects':
            if target_kind in V4_OBJECT_KINDS[len(V1_OBJECT_KINDS):]:
                raise ValueError(f'{target_kind} requires Final-Final-v4')
            if target_kind in V1_OBJECT_KINDS[len(TARGET_KINDS):] and spawner != 'spawn_v1_objects':
                raise ValueError(f'{target_kind} requires Final-Final-v1-Object or v4')
        spawn.kind_override = None if target_kind == 'random' else target_kind
        changes['target_kind_override'] = spawn.kind_override
    if not reuse_reset_cache:
        # A single env otherwise often restores its last successful full scene
        # after only two rounds. Fresh search also avoids reusing its hand pose.
        # The sampler keeps all native domain, clearance and IK acceptance checks.
        for name in ('reset_recovery_enabled', 'prefetch_reset_scenes'):
            if hasattr(cfg, name):
                setattr(cfg, name, False)
                changes[name] = False
    return changes


def object_metadata(raw):
    """Read cooked shape/scale rather than assuming the requested kind spawned."""
    from isaaclab.sim import get_current_stage

    objects = raw.scene['object_collection']
    stage = get_current_stage()
    metadata = []
    for name in objects.object_names:
        prim = stage.GetPrimAtPath('/World/envs/env_0/' + name)
        kind = prim.GetCustomDataByKey('revision_kind') if prim else None
        scale = prim.GetCustomDataByKey('revision_scale') if prim else None
        metadata.append(dict(name=name, kind=V4_OBJECT_KINDS[int(kind)] if kind is not None else None,
                             scale=float(scale) if scale is not None else None))
    return metadata


def layout_snapshot(raw, episode, simulation_time_s, frame):
    """Capture the initial state, including auto-resets, before the next action."""
    objects = raw.scene['object_collection']
    data = objects.data
    active = getattr(raw, '_active_object_mask', None)
    return dict(episode=episode, simulation_time_s=simulation_time_s, frame=frame,
                active=active[0].cpu().tolist() if active is not None else None,
                positions_w=data.object_link_pos_w[0].cpu().tolist(),
                quaternions_w=data.object_link_quat_w[0].cpu().tolist(),
                robot_joint_pos=raw.scene['robot'].data.joint_pos[0].cpu().tolist(),
                goal_w=raw.command_manager.get_command('target_goal_pos')[0].cpu().tolist(),
                reset_metrics={k: float(v) for k, v in getattr(raw, '_initial_pose_metrics', {}).items()})


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', default=DEFAULT_CHECKPOINT, type=Path,
                        required=DEFAULT_CHECKPOINT is None,
                        help='Checkpoint trained for --task (default: %(default)s).')
    parser.add_argument('--task', default=DEFAULT_TASK,
                        help='Registered Gym task matching the checkpoint (default: %(default)s).')
    parser.add_argument('--num_envs', type=int, choices=[1], default=1)
    parser.add_argument('--seconds', type=float, default=DEFAULT_SECONDS,
                        help='Recording duration in seconds (default: %(default)s).')
    parser.add_argument('--width', type=int, default=DEFAULT_WIDTH)
    parser.add_argument('--height', type=int, default=DEFAULT_HEIGHT)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--real-time', action='store_true')
    parser.add_argument('--preview-only', action='store_true', help='Save one synchronized PNG per camera, no videos.')
    parser.add_argument('--seed', type=int, default=None,
                        help='Reproducible scene seed; omitted: draw a fresh seed for each run.')
    parser.add_argument('--target-kind', choices=('native', 'random', *V4_OBJECT_KINDS), default='native',
                        help='Target shape for this run (Revision/Prof-Final spawner). Native preserves task settings; random chooses at scene creation.')
    parser.add_argument('--reuse-reset-cache', action='store_true',
                        help='Keep native certified-scene recovery and hand-pose reuse; may repeat layouts.')
    return parser


def main():
    parser = build_parser()
    from isaaclab.app import AppLauncher
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    import math
    if not math.isfinite(args.seconds) or args.seconds <= 0 or args.width < 720 or args.height < 480:
        parser.error('duration must be positive and finite; minimum resolution is 720x480')
    if args.width * 9 != args.height * 16:
        parser.error('camera output must use a 16:9 aspect ratio')
    if args.width % 2 or args.height % 2:
        parser.error('H.264 requires even image dimensions')
    if args.seed is not None and not 0 <= args.seed < 2**31:
        parser.error('--seed must be between 0 and 2147483647')
    requested_seed = args.seed
    args.seed = resolve_seed(args.seed)
    checkpoint = args.checkpoint.resolve(strict=True)
    output = args.output_dir or Path('outputs/two_view_recordings') / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    output.mkdir(parents=True, exist_ok=False)
    print(f'[Record] seed={args.seed}; target={args.target_kind}; output={output}', flush=True)
    args.enable_cameras = True
    cli_args.apply_renderer_compatibility(args)
    app = AppLauncher(args).app
    env = None
    writers = []
    report = dict(status='initializing', checkpoint=str(checkpoint), task=args.task, frames=0,
                  requested_seconds=args.seconds, seed=args.seed, requested_seed=requested_seed,
                  target_kind_requested=args.target_kind, resolution=[args.width,args.height], episode_layouts=[])
    try:
        import csv
        import importlib.metadata
        import imageio.v2 as imageio
        import numpy as np
        import torch
        import gymnasium as gym
        import isaaclab.sim as sim_utils
        from isaaclab.sensors import CameraCfg
        from isaaclab_tasks.utils import parse_env_cfg, load_cfg_from_registry
        from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg
        import inspire_sweep_baseline  # noqa: F401
        from inspire_sweep_baseline.agent.curriculum_runner import CurriculumOnPolicyRunner
        from rsl_rl.runners import DistillationRunner, OnPolicyRunner
        cfg = parse_env_cfg(args.task, device=args.device or 'cuda:0', num_envs=1)
        # Training allocates this buffer for thousands of environments. Keep
        # single-environment recording from starving the two camera renders.
        cfg.sim.physx.gpu_found_lost_aggregate_pairs_capacity = min(
            cfg.sim.physx.gpu_found_lost_aggregate_pairs_capacity, 2**20)
        report['gpu_found_lost_aggregate_pairs_capacity'] = cfg.sim.physx.gpu_found_lost_aggregate_pairs_capacity
        report['recording_overrides'] = configure_recording(cfg, args.target_kind, args.reuse_reset_cache)
        cfg.seed = args.seed
        cfg.log_dir = str(output.resolve())
        # World coordinates: shelf centered at x=-0.7, work surface z=1.05;
        # robot is on the +X side. Cameras are independent render products.
        views = {
            'high_angle': ((0.0,-0.95,1.95),(-0.78,0.03,1.08)),
            'inside_top_down': ((-0.72,0.,1.48),(-0.72,0.,1.05)),
        }
        focal_lengths = {'high_angle':18., 'inside_top_down':7.5}
        for name in views:
            setattr(cfg.scene, name, CameraCfg(
                prim_path='{ENV_REGEX_NS}/RecordCamera_'+name, update_period=0.,
                width=args.width, height=args.height, data_types=['rgb'],
                spawn=sim_utils.PinholeCameraCfg(focal_length=focal_lengths[name], horizontal_aperture=24.,
                                               clipping_range=(0.01,100.))))
        agent = load_cfg_from_registry(args.task,'rsl_rl_cfg_entry_point')
        agent = handle_deprecated_rsl_rl_cfg(agent, importlib.metadata.version('rsl-rl-lib'))
        agent.seed = args.seed
        agent.device = cfg.sim.device
        runner_types = {
            'CurriculumOnPolicyRunner': CurriculumOnPolicyRunner,
            'OnPolicyRunner': OnPolicyRunner,
            'DistillationRunner': DistillationRunner,
        }
        if agent.class_name not in runner_types:
            raise ValueError(f'Unsupported runner class: {agent.class_name}')
        env = RslRlVecEnvWrapper(gym.make(args.task,cfg=cfg),clip_actions=agent.clip_actions)
        runner = runner_types[agent.class_name](env,agent.to_dict(),log_dir=None,device=agent.device)
        runner.load(str(checkpoint))
        policy = runner.get_inference_policy(device=env.unwrapped.device)
        env.reset()
        raw = env.unwrapped
        report['objects'] = object_metadata(raw)
        report['episode_layouts'].append(layout_snapshot(raw, 0, 0., -1))
        dt = raw.step_dt
        steps = round(args.seconds/dt)
        if steps < 1 or not math.isclose(steps*dt,args.seconds,abs_tol=1e-8):
            raise ValueError('--seconds must be a positive multiple of control step dt')
        for name,(eye,target) in views.items():
            raw.scene[name].set_world_poses_from_view(
                torch.tensor([eye],device=raw.device),torch.tensor([target],device=raw.device))
        from isaaclab.utils.math import quat_mul, quat_apply
        roll = torch.tensor([[math.sqrt(.5),0.,0.,-math.sqrt(.5)]],device=raw.device)
        def align_top_camera():
            # Follow the shelf frame, including any actual physics tilt/yaw.
            # Camera +X maps to shelf -Y; +Y maps to shelf +X; -Z looks down.
            shelf = raw.scene['shelf'].data
            offset = torch.tensor([[0.,0.,1.48]],device=raw.device)
            raw.scene['inside_top_down'].set_world_poses(
                positions=shelf.root_pos_w + quat_apply(shelf.root_quat_w,offset),
                orientations=quat_mul(shelf.root_quat_w,roll),convention='opengl')
        align_top_camera()
        report.update(views=views,top_down_alignment='shelf frame: image right=-Y, up=+X',
                      focal_lengths_mm=focal_lengths,preview_only=args.preview_only)
        # Warm render products without advancing physics or video time.
        for _ in range(8): raw.sim.render()
        if args.preview_only:
            with torch.inference_mode():
                env.step(policy(env.get_observations()))
            align_top_camera()
            for _ in range(8): raw.sim.render()
            for name in views:
                camera = raw.scene[name]
                camera.update(dt,force_recompute=True)
                imageio.imwrite(output/f'{name}.png',camera.data.output['rgb'][0,:,:,:3].cpu().numpy())
            report.update(status='complete',frames=1,simulation_time_s=dt)
            return
        for name in views:
            writers.append(imageio.get_writer(str(output/f'{name}.mp4'),fps=1/dt,
                           codec='libx264',macro_block_size=1,pixelformat='yuv420p'))
        report.update(status='recording', dt=dt, fps=1/dt, expected_frames=steps,
                      views=views,checkpoint_iteration=runner.current_learning_iteration,
                      sampling='post-step, after auto-reset if done; all cameras same physics state')
        obs = env.get_observations()
        with (output/'frames.csv').open('w',newline='') as stream:
            timeline=csv.writer(stream)
            timeline.writerow(['frame','video_time_s','simulation_time_s','episode','reset_after_step'])
            episode=0
            for frame in range(steps):
                if not app.is_running(): raise RuntimeError('Simulator closed before recording completed')
                start=time.perf_counter()
                with torch.inference_mode():
                    obs,_,done,_=env.step(policy(obs))
                    policy.reset(done)
                reset=bool(done[0].item())
                episode += int(reset)
                if reset:
                    report['episode_layouts'].append(layout_snapshot(raw, episode, (frame+1)*dt, frame))
                align_top_camera()
                # One shared render; reading cameras never advances simulation.
                raw.sim.render()
                images=[]
                for name in views:
                    camera=raw.scene[name]
                    camera.update(dt,force_recompute=True)
                    rgb=camera.data.output['rgb'][0,:,:,:3].cpu().numpy()
                    if rgb.shape != (args.height,args.width,3) or rgb.dtype != np.uint8:
                        raise RuntimeError(f'Unexpected RGB format: {name} {rgb.shape} {rgb.dtype}')
                    images.append(rgb.copy())
                for writer,rgb in zip(writers,images): writer.append_data(rgb)
                timeline.writerow([frame,frame*dt,(frame+1)*dt,episode,int(reset)])
                report['frames']=frame+1
                if (frame+1)%100==0:
                    stream.flush()
                    print(f'[Record] {frame+1}/{steps} frames per camera; {(frame+1)*dt:.2f}s',flush=True)
                if args.real_time: time.sleep(max(0,dt-(time.perf_counter()-start)))
        report['status']='complete'
    except BaseException as exc:
        report.update(status='failed',error=repr(exc))
        raise
    finally:
        try:
            for writer in writers: writer.close()
        finally:
            (output/'metadata.json').write_text(json.dumps(report,indent=2)+'\n', encoding='utf-8')
            if env is not None: env.close()
            app.close()


if __name__ == '__main__':
    main()
