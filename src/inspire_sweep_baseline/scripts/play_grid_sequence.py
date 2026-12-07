"""Play or record 1..5 continuous policy stages from an editable grid JSON.

Run from the workspace root. --validate-only needs no Isaac Sim installation.
"""
import argparse
from copy import deepcopy
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
# Load this pure helper directly so --validate-only never imports the Gym package.
sys.path.insert(0,str(ROOT/'src/inspire_sweep_baseline/inspire_sweep_baseline/mdp/common'))
from grid_sequence_plan import load_plan, write_preview
DEFAULT_CONFIG = Path(__file__).with_name('configs')/'grid_sequence.json'


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    p.add_argument('--checkpoint', type=Path)
    p.add_argument('--task')
    p.add_argument('--count', type=int, help='Run the first N configured stages (1..5).')
    p.add_argument('--timeout', type=float, help='Override the per-stage deadline in seconds.')
    p.add_argument('--seed', type=int)
    p.add_argument('--output-dir', type=Path)
    p.add_argument('--validate-only', action='store_true', help='Validate JSON and save plan.svg without starting Isaac Sim.')
    p.add_argument('--record', action='store_true', help='Save two synchronized views and an annotated combined video.')
    p.add_argument('--width', type=int, default=960)
    p.add_argument('--height', type=int, default=540)
    p.add_argument('--record-every', type=int, default=2)
    p.add_argument('--real-time', action='store_true')
    p.add_argument('--hide-grid', action='store_true', help='Hide visual grid/goal lines in the scene.')
    return p


def differences(before, after, prefix=''):
    if isinstance(before, dict) and isinstance(after, dict):
        return [item for key in sorted(before.keys() | after.keys())
                for item in differences(before.get(key), after.get(key), prefix+'.'+str(key))]
    return [] if str(before) == str(after) else [dict(path=prefix,before=str(before),after=str(after))]


def run(args, plan, out, report):
    import importlib.metadata
    import math
    import numpy as np
    import torch
    import cli_args
    from isaaclab.app import AppLauncher
    args.enable_cameras = args.record
    cli_args.apply_renderer_compatibility(args)
    app = AppLauncher(args).app
    raw = None
    writers = {}
    try:
        sys.path.insert(0, str(ROOT/'src/inspire_sweep_baseline'))
        import inspire_sweep_baseline  # noqa: F401
        from isaaclab_tasks.utils import parse_env_cfg, load_cfg_from_registry
        from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg
        from inspire_sweep_baseline.agent.curriculum_runner import CurriculumOnPolicyRunner
        from inspire_sweep_baseline.runtime.grid_sequence import configure_demo, GridSequenceEnv
        from isaaclab.utils.math import quat_apply
        cfg = parse_env_cfg(args.task, device=args.device or 'cuda:0', num_envs=1)
        original = deepcopy(cfg.to_dict())
        cfg = configure_demo(cfg, plan)
        cfg.seed, cfg.log_dir = args.seed, str(out.resolve())
        dt = cfg.sim.dt*cfg.decimation
        if not math.isclose(round(cfg.episode_length_s/dt)*dt,cfg.episode_length_s,abs_tol=1e-8):
            raise ValueError('--timeout must be a multiple of the policy dt')
        cfg.sim.physx.gpu_found_lost_aggregate_pairs_capacity = min(cfg.sim.physx.gpu_found_lost_aggregate_pairs_capacity,2**20)
        cfg.viewer.eye, cfg.viewer.lookat = (.02,-.85,1.85), (-.72,0.,1.09)
        cameras = dict(high_angle=((.02,-.85,1.85),(-.72,0.,1.09)),
                       inside_top_down=((-0.7,0.,1.48),(-.7,0.,1.05)))
        if args.record:
            import imageio.v2 as imageio
            import isaaclab.sim as sim_utils
            from isaaclab.sensors import CameraCfg
            from PIL import Image,ImageDraw,ImageFont
            for name in cameras:
                setattr(cfg.scene,name,CameraCfg(prim_path='{ENV_REGEX_NS}/GridCamera_'+name,
                    update_period=0.,width=args.width,height=args.height,data_types=['rgb'],
                    spawn=sim_utils.PinholeCameraCfg(focal_length=18. if name=='high_angle' else 7.5,
                        horizontal_aperture=24.,clipping_range=(.01,100.))))
        changes = differences(original,cfg.to_dict())
        assert not any(item['path'].startswith(('.actions.','.observations.','.rewards.')) for item in changes)
        agent = load_cfg_from_registry(args.task,'rsl_rl_cfg_entry_point')
        agent = handle_deprecated_rsl_rl_cfg(agent,importlib.metadata.version('rsl-rl-lib'))
        (out/'config_changes.json').write_text(json.dumps(changes,indent=2),encoding='utf-8')
        (out/'config.json').write_text(json.dumps(dict(environment=cfg.to_dict(),agent=agent.to_dict()),default=str,indent=2),encoding='utf-8')
        raw = GridSequenceEnv(cfg)
        env = RslRlVecEnvWrapper(raw,clip_actions=agent.clip_actions)
        runner = CurriculumOnPolicyRunner(env,agent.to_dict(),log_dir=None,device=raw.device)
        runner.load(str(args.checkpoint))
        policy = runner.get_inference_policy(device=raw.device)
        obs = env.get_observations()
        assert obs['policy'].shape==(1,108) and obs['obstacles'].shape==(1,176)
        assert int(raw._active_object_mask.sum())==len(plan['objects'])
        baseline_resets = raw.sequence_physical_resets
        (out/'resolved_plan.json').write_text(json.dumps(plan,ensure_ascii=False,indent=2),encoding='utf-8')
        from inspire_sweep_baseline.assets.revision_spawners import REVISION_OBJECT_KINDS
        report.update(status='playing',dt=dt,checkpoint_iteration=runner.current_learning_iteration,
            training_workspace=plan['training_workspace'],
            object_kinds=[REVISION_OBJECT_KINDS[int(k)] for k in raw._revision_object_kinds[0,:len(plan['objects'])]],
            initial_objects_w=raw.scene['object_collection'].data.object_link_state_w[0,:len(plan['objects'])].tolist(),
            runtime_mro=[c.__name__ for c in type(raw).__mro__])

        def scene_lines():
            """Non-colliding USD curves, added after perception initialization."""
            from pxr import UsdGeom, Gf, Vt
            from isaaclab.sim import get_current_stage
            shelf=raw.scene['shelf'].data;g=plan['grid']
            z=float(raw._refactor_spawn_z[0,0]+raw._revision_bounds_t[0,0,0,2])+.003
            segments=[]
            for r in range(g['rows']+1):
                x=g['x_min']+(g['x_max']-g['x_min'])*r/g['rows']
                segments.append(((x,g['y_min'],z),(x,g['y_max'],z)))
            for c in range(g['columns']+1):
                y=g['y_min']+(g['y_max']-g['y_min'])*c/g['columns']
                segments.append(((g['x_min'],y,z),(g['x_max'],y,z)))
            def draw(name,points,color):
                local=torch.tensor(points,device=raw.device).reshape(-1,3)
                world=shelf.root_pos_w+quat_apply(shelf.root_quat_w.expand(len(local),-1),local)
                curve=UsdGeom.BasisCurves.Define(get_current_stage(),'/World/GridSequence/'+name)
                curve.CreateTypeAttr('linear');curve.CreateCurveVertexCountsAttr([2]*(len(local)//2))
                curve.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*p) for p in world.tolist()]))
                curve.CreateWidthsAttr([.0015]);curve.SetWidthsInterpolation('constant')
                curve.CreateDisplayColorAttr([Gf.Vec3f(*color)])
            draw('Grid',segments,(.04,.45,.65))
            slot=raw.sequence_slots[raw.sequence_stage]
            current=raw.scene['object_collection'].data.object_link_pos_w[:,slot]
            from isaaclab.utils.math import quat_apply_inverse
            start=quat_apply_inverse(shelf.root_quat_w,current-shelf.root_pos_w)[0,:2].tolist()
            goal=raw.sequence_goal_xy[raw.sequence_stage]
            dx,dy=goal[0]-start[0],goal[1]-start[1];length=math.hypot(dx,dy)
            if length>1e-6:
                ux,uy=dx/length,dy/length
                a=(*start,z+.002);b=(*goal,z+.002)
                lines=[(a,b),(b,(goal[0]-.015*ux+.008*uy,goal[1]-.015*uy-.008*ux,z+.002)),
                       (b,(goal[0]-.015*ux-.008*uy,goal[1]-.015*uy+.008*ux,z+.002))]
                draw('ActiveGoal',lines,(1.,.25,.04))
        if not args.hide_grid: scene_lines()
        if args.record:
            fps=1/(dt*args.record_every)
            for name,(eye,target) in cameras.items():
                raw.scene[name].set_world_poses_from_view(torch.tensor([eye],device=raw.device),torch.tensor([target],device=raw.device))
                writers[name]=imageio.get_writer(out/f'{name}.mp4',fps=fps,codec='libx264',macro_block_size=1,pixelformat='yuv420p')
            from isaaclab.utils.math import quat_mul
            shelf=raw.scene['shelf'].data
            raw.scene['inside_top_down'].set_world_poses(
                positions=shelf.root_pos_w+quat_apply(shelf.root_quat_w,torch.tensor([[0.,0.,1.48]],device=raw.device)),
                orientations=quat_mul(shelf.root_quat_w,torch.tensor([[math.sqrt(.5),0.,0.,math.sqrt(.5)]],device=raw.device)),convention='opengl')
            writers['two_views_annotated']=imageio.get_writer(out/'two_views_annotated.mp4',fps=fps,codec='libx264',macro_block_size=1,pixelformat='yuv420p')
            font_path=Path('C:/Windows/Fonts/arial.ttf')
            font=ImageFont.truetype(str(font_path),20) if font_path.exists() else ImageFont.load_default()
            for _ in range(8):raw.sim.render()
            for name in cameras:
                raw.scene[name].update(dt,force_recompute=True)
                imageio.imwrite(out/f'{name}_initial.png',raw.scene[name].data.output['rgb'][0,:,:,:3].cpu().numpy())
        trace=[];frames=0
        # Two extra ticks only accommodate floating point timeout rounding.
        max_steps=math.ceil(plan['transition']['timeout_s']/dt)*len(plan['stages'])+2
        with torch.inference_mode():
            for tick in range(max_steps):
                if not app.is_running(): break
                started=time.perf_counter();stage=raw.sequence_stage;slot=raw.sequence_slots[stage]
                goal=raw.command_manager.get_command('target_goal_pos')[0].clone()
                action=policy(obs);obs,reward,done,info=env.step(action)
                assert all(torch.isfinite(v).all() for v in obs.values()) and torch.isfinite(action).all()
                assert raw.sequence_physical_resets==baseline_resets
                terminal=bool(done[0]);metrics=(raw.sequence_records[-1]['trigger_metrics'] if terminal else raw.last_trigger_metrics)
                row=dict(step=tick,stage=stage+1,target_slot=slot,done=terminal,goal=goal.tolist(),
                    action=action[0].tolist(),object_state=raw.scene['object_collection'].data.object_link_state_w[0,:len(plan['objects'])].tolist(),**metrics)
                trace.append(row)
                if args.record and ((tick+1)%args.record_every==0 or terminal or raw.sequence_finished):
                    raw.sim.render();images={}
                    for name in cameras:
                        raw.scene[name].update(dt,force_recompute=True)
                        images[name]=raw.scene[name].data.output['rgb'][0,:,:,:3].cpu().numpy().copy()
                        writers[name].append_data(images[name])
                    canvas=Image.new('RGB',(args.width*2,args.height+90),(20,27,35))
                    for j,name in enumerate(cameras):canvas.paste(Image.fromarray(images[name]),(j*args.width,90))
                    draw=ImageDraw.Draw(canvas)
                    reason=raw.sequence_records[-1]['completion_reason'] if terminal else 'running'
                    text=f"Stage {stage+1}/{len(plan['stages'])} | {plan['stages'][stage]['target']} | {(tick+1)*dt:.2f}s | error {metrics['distance_m']*100:.2f}cm | {reason}"
                    draw.text((14,9),text,font=font,fill='white')
                    draw.text((14,40),f"Goal entry {metrics['goal_entry_elapsed_s']:.2f}s | rest {metrics['stationary_s']:.2f}s | model {runner.current_learning_iteration} | grid rows back-to-front, columns left-to-right",font=font,fill='white')
                    writers['two_views_annotated'].append_data(np.asarray(canvas));frames+=1
                    if terminal:imageio.imwrite(out/f'stage_{stage+1}_end.png',np.asarray(canvas))
                if raw.sequence_finished:break
                if raw.sequence_stage!=stage and not args.hide_grid:scene_lines()
                if args.real_time:time.sleep(max(0.,dt-(time.perf_counter()-started)))
        (out/'trace.json').write_text(json.dumps(trace),encoding='utf-8')
        report.update(status=raw.sequence_stop_reason or ('physical_failure' if raw.sequence_failed else 'complete' if raw.sequence_finished else 'interrupted'),
            simulation_seconds=len(trace)*dt,policy_steps=len(trace),video_frames=frames,
            stage_results=raw.sequence_records,transitions=raw.sequence_transitions,
            blocked_stage=raw.blocked_stage,
            physical_resets_during_play=raw.sequence_physical_resets-baseline_resets,
            all_stages_success=len(raw.sequence_records)==len(plan['stages']) and all(s['success'] for s in raw.sequence_records))
    except BaseException as exc:
        import traceback
        report.update(status='error',error=repr(exc))
        (out/'metadata.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
        traceback.print_exc()
        raise
    finally:
        for writer in writers.values():writer.close()
        if args.record and report.get('status') in ('complete','physical_failure','target_unobservable'):
            video_checks={}
            for name in writers:
                reader=imageio.get_reader(out/f'{name}.mp4')
                try:
                    count=reader.count_frames()
                    assert count==report['video_frames']
                    first,last=reader.get_data(0),reader.get_data(count-1)
                    assert first.shape==last.shape and first.std()>10 and last.std()>10
                    video_checks[name]=dict(frames=count,fps=reader.get_meta_data()['fps'],resolution=[first.shape[1],first.shape[0]])
                finally:reader.close()
            report['video_checks']=video_checks
        # Kit shutdown can terminate the interpreter: audit and persist first.
        audit=json.loads((out/'source_audit_before.json').read_text())
        report['checkpoint_unchanged']=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()==report['checkpoint_sha256']
        report['source_files_unchanged']=all(hashlib.sha256((ROOT/f).read_bytes()).hexdigest()==h for f,h in audit.items())
        (out/'metadata.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
        if raw is not None:raw.close()
        app.close()


def main():
    p=parser()
    # Keep --validate-only free of Isaac imports, including AppLauncher.
    if '--validate-only' not in sys.argv:
        from isaaclab.app import AppLauncher
        AppLauncher.add_app_launcher_args(p)
    args=p.parse_args()
    try:
        plan=load_plan(args.config,args.count,args.timeout)
        args.task=args.task or plan.get('task')
        if args.task!='inspire_sweep_baseline/Inspire-Sweep-Prof-Final-GoalSpawn-v5':
            raise ValueError('This runtime currently supports the full-sensor GoalSpawn-v5 task only')
        args.seed=args.seed if args.seed is not None else plan.get('seed',42)
        if isinstance(args.seed,bool) or not isinstance(args.seed,int) or not 0<=args.seed<2**31:raise ValueError('Seed must be an integer in [0,2**31)')
        if args.width<320 or args.height<180 or args.width%2 or args.height%2 or args.record_every<1:raise ValueError('Use positive record-every and even dimensions >=320x180')
        if not args.validate_only:
            args.checkpoint=Path(args.checkpoint or plan['checkpoint']).resolve(strict=True)
        out=args.output_dir or ROOT/'outputs/grid_sequences'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        out.mkdir(parents=True,exist_ok=False)
    except (ValueError,KeyError,TypeError,OSError) as exc:p.error(str(exc))
    write_preview(plan,out/'plan.svg')
    (out/'resolved_plan.json').write_text(json.dumps(plan,ensure_ascii=False,indent=2),encoding='utf-8')
    for warning in plan['warnings']:print('[Warning]',warning)
    report=dict(status='validated',task=args.task,seed=args.seed,config=str(args.config.resolve()),
                stage_count=len(plan['stages']),checkpoint=str(args.checkpoint))
    if args.validate_only:
        (out/'metadata.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
        print(f'Validated {len(plan["objects"])} objects / {len(plan["stages"])} stages: {out}/plan.svg')
        return
    baseline={str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest() for f in (ROOT/'src/inspire_sweep_baseline').rglob('*.py')}
    checkpoint_hash=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    (out/'source_audit_before.json').write_text(json.dumps(baseline),encoding='utf-8')
    report['checkpoint_sha256']=checkpoint_hash
    try:
        run(args,plan,out,report)
    except BaseException as exc:
        report.update(status='error',error=repr(exc))
        raise
    finally:
        report['checkpoint_unchanged']=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()==checkpoint_hash
        report['source_files_unchanged']=all(hashlib.sha256((ROOT/f).read_bytes()).hexdigest()==h for f,h in baseline.items())
        (out/'metadata.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
        print('GRID_SEQUENCE_RESULT',json.dumps(report,ensure_ascii=False))


if __name__=='__main__':main()
