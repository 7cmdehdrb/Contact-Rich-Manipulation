"""Continuous policy sequences with no robot/object reset between targets."""
import argparse
from copy import deepcopy
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import cli_args
from isaaclab.app import AppLauncher

TASK = 'inspire_sweep_baseline/Inspire-Sweep-Prof-Revision-v0_3_3-IK-v1'
RESET_REFERENCE_TASK = 'Inspire-Sweep-Prof-Revision-v0_3_3'
DEFAULT_CHECKPOINT = 'logs/TEMP/2026-11-29/inspire_sweep_prof_revision_v0_3_3_ik_v1/2026-11-27_19-25-38/model_33650.pt'
HARD_TASK = 'Inspire-Sweep-Prof-Revision-Hard-v0_3_4-IK'
HARD_CHECKPOINT = 'logs/TEMP/2026-11-30/inspire_sweep_prof_revision_hard_v0_3_4_ik/2026-11-29_16-32-58/model_11250.pt'
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--scenario',choices=('two-cylinder','clear-and-pull','clutter-clear'),default='two-cylinder')
parser.add_argument('--task',help='Checkpoint training task; required with --match-training.')
parser.add_argument('--match-training',action='store_true',help='Use child training config with short goals and reference exterior starts.')
parser.add_argument('--checkpoint',type=Path)
parser.add_argument('--output-dir',type=Path)
parser.add_argument('--record',action='store_true',help='Save three synchronized videos of the continuous scene.')
parser.add_argument('--width',type=int,default=960)
parser.add_argument('--height',type=int,default=540)
parser.add_argument('--record-every',type=int,default=2,help='Render every N policy steps; 2 gives 25 fps.')
parser.add_argument('--stage-seconds',type=float,help='Stage deadline (default 10 s); advance even if the goal was missed.')
parser.add_argument('--max-steps',type=int)
parser.add_argument('--seed',type=int,default=42)
parser.add_argument('--real-time',action='store_true')
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
clear_pull = args.scenario != 'two-cylinder'
clutter_clear = args.scenario == 'clutter-clear'
if clear_pull:
    TASK = HARD_TASK
if args.task:
    TASK = args.task
    if not args.match_training:
        parser.error('--task requires --match-training; omit both for the legacy demonstration')
if args.match_training and (not clutter_clear or TASK not in {
        'inspire_sweep_baseline/Inspire-Sweep-Prof-Revision-Hard-v0_3_4-IK-'+v
        for v in ('v3','v3-1','v4')}):
    parser.error('--match-training requires clutter-clear and an explicit v3, v3-1 or v4 task')
args.checkpoint = args.checkpoint or Path(HARD_CHECKPOINT if clear_pull else DEFAULT_CHECKPOINT)
args.stage_seconds = args.stage_seconds if args.stage_seconds is not None else 10.
args.max_steps = args.max_steps if args.max_steps is not None else 5000 if clear_pull else 2000
if args.record_every < 1 or args.max_steps < 1 or not 0 < args.stage_seconds < float('inf'):
    parser.error('record-every, max-steps and stage-seconds must be positive and finite')
if args.width<320 or args.height<180 or args.width%2 or args.height%2:
    parser.error('Recording resolution must be even and at least 320x180')
output = args.output_dir or Path('outputs/clutter_clear_sequence' if clutter_clear else 'outputs/clear_and_pull_sequence' if clear_pull else 'outputs/two_cylinder_sequence')/datetime.now().strftime('%Y%m%d_%H%M%S')
output.mkdir(parents=True,exist_ok=False)
checkpoint = args.checkpoint.resolve(strict=True)
if args.record:
    args.enable_cameras = True
cli_args.apply_renderer_compatibility(args)
app = AppLauncher(args).app
env = None
writers = {}
report = dict(status='initializing',task=TASK,checkpoint=str(checkpoint),seed=args.seed,
              match_training=args.match_training,
              scenario=args.scenario,hand_start_reference_task=TASK if clear_pull else RESET_REFERENCE_TASK,
              stage_seconds=args.stage_seconds,record=args.record,
              goal_dwell_radius_m=.03,goal_dwell_seconds=2. if clear_pull else 3.,
              goal_dwell_comparison='less_than_or_equal' if clear_pull else 'strict_less_than',
              instruction='front left / front right; background clutter' if clutter_clear else 'front left / front right / rear pull forward' if clear_pull else 'left / right',
              transition='no scene/action/controller reset; refresh target, goal, initial-view OBBs and stage distance/contact caches')


def run():
    global env
    import importlib.metadata
    import math
    import numpy as np
    import torch
    from isaaclab_tasks.utils import parse_env_cfg,load_cfg_from_registry
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper,handle_deprecated_rsl_rl_cfg
    import inspire_sweep_baseline
    from inspire_sweep_baseline.runtime.prof_revision import ProfRevisionSequenceEnv
    from inspire_sweep_baseline.runtime.prof_revision import ProfRevisionClearAndPullEnv
    from inspire_sweep_baseline.runtime.prof_revision import ProfRevisionClutterClearEnv
    from inspire_sweep_baseline.mdp.common.prof_revision_sequence import configure_sequence,START_XY,GOAL_XY,SEQUENCE_COUNT
    if clear_pull:
        from inspire_sweep_baseline.mdp.common.prof_revision_sequence import (
            configure_clear_and_pull as configure_sequence,
            CLEAR_PULL_START_XY as START_XY, CLEAR_PULL_GOAL_XY as GOAL_XY)
        SEQUENCE_COUNT = len(GOAL_XY)
    if clutter_clear:
        from inspire_sweep_baseline.mdp.common.prof_revision_sequence import (
            configure_clutter_clear as configure_sequence,
            CLUTTER_CLEAR_START_XY as START_XY, CLUTTER_CLEAR_GOAL_XY as GOAL_XY)
        SEQUENCE_COUNT = len(GOAL_XY)
    if args.match_training:
        from inspire_sweep_baseline.mdp.common.prof_revision_sequence import (
            configure_training_clutter_clear as configure_sequence,
            TRAINING_CLEAR_START_XY as START_XY, TRAINING_CLEAR_GOAL_XY as GOAL_XY)
    object_count = len(START_XY)
    from inspire_sweep_baseline.agent.curriculum_runner import CurriculumOnPolicyRunner
    cfg = parse_env_cfg(TASK,device=args.device or 'cuda:0',num_envs=1)
    # Keep the checkpoint task, replacing only its hand-start distribution with
    # the unmodified non-IK variant's reset parameters. Its reset solver remains.
    original_cfg = deepcopy(cfg.to_dict())
    if not clear_pull:
        reference_cfg = load_cfg_from_registry(RESET_REFERENCE_TASK,'env_cfg_entry_point')
        cfg.events.object_spawn.params['ik_params'] = deepcopy(reference_cfg.events.object_spawn.params['ik_params'])
    # Save the precise intentional changes; original Gym task and classes remain untouched.
    cfg = configure_sequence(cfg)
    report['hand_start_params'] = deepcopy(cfg.events.object_spawn.params['ik_params'])
    # Persist the full intentional instance delta for contract review.
    def differences(before, after, prefix=''):
        if isinstance(before, dict) and isinstance(after, dict):
            return [item for key in sorted(before.keys() | after.keys())
                    for item in differences(before.get(key),after.get(key),prefix+'.'+str(key))]
        return [] if str(before) == str(after) else [dict(path=prefix,before=str(before),after=str(after))]
    cfg.seed,cfg.log_dir = args.seed,str(output.resolve())
    cfg.episode_length_s = args.stage_seconds
    cfg.sim.physx.gpu_found_lost_aggregate_pairs_capacity = min(cfg.sim.physx.gpu_found_lost_aggregate_pairs_capacity,2**20)
    if not math.isclose(round(args.stage_seconds/(cfg.sim.dt*cfg.decimation))*cfg.sim.dt*cfg.decimation,args.stage_seconds,abs_tol=1e-8):
        raise ValueError('stage-seconds must be a multiple of policy dt')
    cameras = dict(high_angle=((.02,-.85,1.85),(-.72,0.,1.09)),
                   rear_eye_level=((-1.6,0.,1.16),(-.1,0.,1.16)),
                   inside_top_down=((-0.7,0.,1.48),(-.7,0.,1.05)))
    if args.record:
        import isaaclab.sim as sim_utils
        from isaaclab.sensors import CameraCfg
        for name in cameras:
            setattr(cfg.scene,name,CameraCfg(prim_path='{ENV_REGEX_NS}/SequenceCamera_'+name,
                update_period=0.,width=args.width,height=args.height,data_types=['rgb'],
                spawn=sim_utils.PinholeCameraCfg(focal_length=18. if name=='high_angle' else 12. if name=='rear_eye_level' else 7.5,
                                                horizontal_aperture=24.,clipping_range=(.01,100.))))
    agent = load_cfg_from_registry(TASK,'rsl_rl_cfg_entry_point')
    agent = handle_deprecated_rsl_rl_cfg(agent,importlib.metadata.version('rsl-rl-lib'))
    configured_changes = differences(original_cfg,cfg.to_dict())
    if args.match_training:
        from inspire_sweep_baseline.runtime.prof_revision import ProfRevisionTrainingClutterClearEnv
        runtime = ProfRevisionTrainingClutterClearEnv
    else:
        runtime = ProfRevisionClutterClearEnv if clutter_clear else ProfRevisionClearAndPullEnv if clear_pull else ProfRevisionSequenceEnv
    raw = runtime(cfg)
    env = RslRlVecEnvWrapper(raw,clip_actions=agent.clip_actions)
    runner = CurriculumOnPolicyRunner(env,agent.to_dict(),log_dir=None,device=raw.device)
    runner.load(str(checkpoint))
    policy = runner.get_inference_policy(device=raw.device)
    obs = env.get_observations()
    assert obs['policy'].shape == (1,108) and obs['obstacles'].shape == (1,176)
    assert int(raw._active_object_mask.sum()) == object_count
    assert raw._active_object_mask[0,:object_count].all()
    baseline_resets = raw.sequence_physical_resets
    report.update(status='playing',checkpoint_iteration=runner.current_learning_iteration,
                  runtime_mro=[cls.__name__ for cls in type(raw).__mro__],
                  state_type=type(raw._stabilize_state).__name__,
                  checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                  start_xy_shelf_m=START_XY,goal_xy_shelf_m=GOAL_XY,
                  object_count=object_count,stage_count=SEQUENCE_COUNT,
                  initial_objects_w=raw.scene['object_collection'].data.object_link_state_w[0,:object_count].tolist(),
                  initial_joints=raw.scene['robot'].data.joint_pos[0].tolist(),
                  initial_eef_position_w=raw.scene['ee_frame'].data.target_pos_w[0,0].tolist(),
                  physical_resets_before_play=baseline_resets,dt=raw.step_dt)
    if args.match_training:
        report.update(object_scale_ranges=[asset.spawn.scale_range for asset in cfg.scene.object_collection.rigid_objects.values()],
                      perception_enabled=bool(cfg.observations.policy.target_obs_state.params.get('perceived',False)),
                      initial_clean_target_obb_w=raw._obb_target_pos_w[0].tolist(),
                      initial_policy_target_obb_w=getattr(raw,'_perceived_target_pos_w',raw._obb_target_pos_w)[0].tolist())
    if clutter_clear:
        report.update(reserved_hand_margin_m=raw._fast_layout.hand_margin_m,
                      reserved_margin_min_m=float(raw._fast_layout.reserved_margin_m.min()))
    for name,asset in cfg.scene.object_collection.rigid_objects.items():
        if name in list(cfg.scene.object_collection.rigid_objects)[:object_count]:
            assert asset.spawn.kind_override == 'cylinder'
    (output/'config.json').write_text(json.dumps(dict(environment=cfg.to_dict(),agent=agent.to_dict()),default=str,indent=2),encoding='utf-8')
    (output/'config_changes.json').write_text(json.dumps(configured_changes,indent=2),encoding='utf-8')
    if args.record:
        import imageio.v2 as imageio
        for name,(eye,target) in cameras.items():
            raw.scene[name].set_world_poses_from_view(torch.tensor([eye],device=raw.device),torch.tensor([target],device=raw.device))
            writers[name] = imageio.get_writer(str(output/f'{name}.mp4'),fps=1/(raw.step_dt*args.record_every),
                codec='libx264',macro_block_size=1,pixelformat='yuv420p')
        # Robot at image bottom; screen-right is shelf +Y, screen-up is shelf -X.
        from isaaclab.utils.math import quat_apply,quat_mul
        def align_top():
            shelf = raw.scene['shelf'].data
            rotation = torch.tensor([[math.sqrt(.5),0.,0.,math.sqrt(.5)]],device=raw.device)
            raw.scene['inside_top_down'].set_world_poses(
                positions=shelf.root_pos_w+quat_apply(shelf.root_quat_w,torch.tensor([[0.,0.,1.48]],device=raw.device)),
                orientations=quat_mul(shelf.root_quat_w,rotation),convention='opengl')
        align_top()
        for _ in range(8):
            raw.sim.render()
        for name in cameras:
            raw.scene[name].update(raw.step_dt,force_recompute=True)
            imageio.imwrite(output/f'{name}_initial.png',raw.scene[name].data.output['rgb'][0,:,:,:3].cpu().numpy())
    trace = {key:[] for key in ('step','stage','stage_after','target_id','action','reward','done',
                                'joint_pos','joint_vel','object_state','goal','distance','goal_dwell_seconds')}
    frames = 0
    with torch.inference_mode():
        for tick in range(args.max_steps):
            if not app.is_running():
                raise RuntimeError('Simulator closed before sequence completed')
            started = time.perf_counter()
            stage = raw.sequence_stage
            goal = raw.command_manager.get_command('target_goal_pos')[0,:3].clone()
            action = policy(obs)
            obs,reward,done,info = env.step(action)
            assert all(torch.isfinite(v).all() for v in obs.values()) and torch.isfinite(action).all()
            assert raw.sequence_physical_resets == baseline_resets, 'Physical reset occurred during sequence'
            values = dict(step=tick,stage=stage+1,stage_after=raw.sequence_stage+1,target_id=stage,
                          action=action[0],reward=reward[0],done=done[0],
                          joint_pos=raw.scene['robot'].data.joint_pos[0],joint_vel=raw.scene['robot'].data.joint_vel[0],
                          object_state=raw.scene['object_collection'].data.object_link_state_w[0,:object_count],goal=goal,
                          goal_dwell_seconds=(raw.sequence_records[-1]['goal_dwell_seconds'] if bool(done[0])
                                              else float(raw.sequence_goal_dwell_steps[0])*raw.step_dt),
                          distance=(raw.sequence_records[-1]['distance_m'] if bool(done[0])
                                    else raw._stabilize_state.distance[0]))
            for name,value in values.items():
                trace[name].append(value.detach().cpu().numpy().copy() if isinstance(value,torch.Tensor) else value)
            if args.record and ((tick+1)%args.record_every==0 or raw.sequence_finished or (clear_pull and bool(done[0]))):
                align_top()
                raw.sim.render()
                for name in cameras:
                    raw.scene[name].update(raw.step_dt,force_recompute=True)
                    rgb=raw.scene[name].data.output['rgb'][0,:,:,:3].cpu().numpy().copy()
                    writers[name].append_data(rgb)
                    if bool(done[0]):
                        imageio.imwrite(output/f'{name}_stage{stage+1}_end.png',rgb)
                frames += 1
            if (tick+1)%100==0:
                print(f'[Sequence] step {tick+1}, stage {raw.sequence_stage+1}, time={(tick+1)*raw.step_dt:.2f}s',flush=True)
            if raw.sequence_finished:
                break
            if args.real_time:
                time.sleep(max(0.,raw.step_dt-(time.perf_counter()-started)))
    np.savez_compressed(output/'trace.npz',**{key:np.asarray(value) for key,value in trace.items()})
    report.update(status=('stage_timeout' if raw.sequence_records[-1]['completion_reason']=='timeout' else 'physical_failure')
                  if raw.sequence_failed else 'complete' if raw.sequence_finished else 'step_limit',
                  policy_steps=len(trace['step']),simulation_seconds=len(trace['step'])*raw.step_dt,video_frames=frames,
                  stage_results=raw.sequence_records,transitions=raw.sequence_transitions,
                  physical_resets_during_play=raw.sequence_physical_resets-baseline_resets,
                  final_objects_w=raw.scene['object_collection'].data.object_link_state_w[0,:object_count].tolist(),
                  perception_snapshots=getattr(raw,'sequence_perception_snapshots',[]),
                  all_stages_success=len(raw.sequence_records)==SEQUENCE_COUNT and all(x['success'] for x in raw.sequence_records))
    print(('CLUTTER_CLEAR_SEQUENCE_RESULT ' if clutter_clear else 'CLEAR_AND_PULL_SEQUENCE_RESULT ' if clear_pull else 'TWO_CYLINDER_SEQUENCE_RESULT ')+json.dumps({key:report[key] for key in ('status','policy_steps','all_stages_success','physical_resets_during_play')}),flush=True)


try:
    run()
except BaseException as exc:
    import traceback
    traceback.print_exc()
    report.update(status='error',error=repr(exc))
    raise
finally:
    for writer in writers.values():
        writer.close()
    (output/'metadata.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    if env is not None:
        env.close()
    app.close()
