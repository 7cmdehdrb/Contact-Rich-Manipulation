"""Verify real V5 resets and capture 50 inside top-down actor-OBB overlays."""
import argparse
import json
import math
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from isaaclab.app import AppLauncher
from cli_args import apply_renderer_compatibility
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--num_envs',type=int,default=128)
parser.add_argument('--photos',type=int,default=50)
parser.add_argument('--seed',type=int,default=26120615)
parser.add_argument('--output',type=Path,default=Path('outputs/prof_final_goal_spawn_v5_validation'))
AppLauncher.add_app_launcher_args(parser)
args=parser.parse_args()
args.enable_cameras=args.photos>0
apply_renderer_compatibility(args)
app=AppLauncher(args).app
env=None
output=args.output.resolve();output.mkdir(parents=True,exist_ok=True)
report={'status':'running','seed':args.seed}
try:
    import torch
    import gymnasium as gym
    import isaaclab.sim as sim_utils
    from isaaclab.sensors import Camera,CameraCfg
    from isaaclab.utils.math import quat_apply,quat_apply_inverse,quat_mul,quat_conjugate
    from isaaclab_tasks.utils import load_cfg_from_registry,parse_env_cfg
    import inspire_sweep_baseline
    import check_prof_final_goal_spawn as helper
    task='inspire_sweep_baseline/Inspire-Sweep-Prof-Final-GoalSpawn-v5'
    parent=load_cfg_from_registry(task[:-1]+'4','env_cfg_entry_point')
    child=load_cfg_from_registry(task,'env_cfg_entry_point')
    changes=helper.differences(helper.normalized(parent.to_dict()),helper.normalized(child.to_dict()))
    for key in ('observations','actions','commands','rewards','terminations','curriculum','sim','scene'):
        assert helper.normalized(parent.to_dict()[key])==helper.normalized(child.to_dict()[key]),key
    assert type(child).__bases__==(type(parent),)
    runner=load_cfg_from_registry(task,'rsl_rl_cfg_entry_point')
    runner_parent=load_cfg_from_registry(task[:-1]+'4','rsl_rl_cfg_entry_point')
    runner_changes=helper.differences(helper.normalized(runner_parent.to_dict()),helper.normalized(runner.to_dict()))
    assert {c['path'] for c in runner_changes}=={'/experiment_name'}
    report['contract']=dict(changes=changes,runner_changes=runner_changes,unchanged_managers=True)
    cfg=parse_env_cfg(task,device=args.device or 'cuda:0',num_envs=args.num_envs)
    cfg.seed=args.seed;cfg.log_dir=str(output)
    cfg.scene.ee_frame.debug_vis=False;cfg.commands.target_goal_pos.debug_vis=False;cfg.target_box_debug_vis=False
    cfg.sim.physx.gpu_found_lost_aggregate_pairs_capacity=2**22
    helper.TOP_WIDTH_M=1.4;helper.TOP_CENTER_X_M=.10
    camera_args=argparse.Namespace(width=1600,height=1000)
    cameras=helper.setup_cameras(camera_args,sim_utils,Camera,CameraCfg) if args.photos else {}
    begin=time.perf_counter()
    env=gym.make(task,cfg=cfg);raw=env.unwrapped
    rows=[]
    with torch.inference_mode():
        obs,_=env.reset(seed=args.seed)
        report['construction_and_reset_s']=time.perf_counter()-begin
        assert obs['policy'].shape==(args.num_envs,108)
        assert obs['obstacles'].shape==(args.num_envs,176)
        assert all(torch.isfinite(v).all() for v in obs.values())
        layout=raw._fast_layout;ids=torch.arange(raw.num_envs,device=raw.device)
        objects=raw.scene['object_collection'].data;shelf=raw.scene['shelf'].data
        sq=shelf.root_quat_w[:,None].expand(-1,17,-1)
        roots=quat_apply_inverse(sq,objects.object_link_pos_w-shelf.root_pos_w[:,None])
        q=quat_mul(quat_conjugate(sq),objects.object_link_quat_w)
        centers=roots+quat_apply(q,layout.bounds.mean(-2))
        delta=quat_apply_inverse(shelf.root_quat_w,raw.sweep_dir)
        goals=centers[:,0]+delta
        lo,hi=layout.workspace_bounds(ids)
        shift,half=layout.target_geometry(ids)
        assert torch.all(centers[:,0,:2]>=lo+shift-2e-5)
        assert torch.all(centers[:,0,:2]<=hi+shift+2e-5)
        assert torch.all(goals[:,:2]>=lo+shift-2e-5) and torch.all(goals[:,:2]<=hi+shift+2e-5)
        distances=delta[:,:2].norm(dim=-1)
        assert torch.all((distances>=.05-1e-5)&(distances<=.15+1e-5))
        actual=raw._active_object_mask[:,1:].sum(-1)
        assert torch.equal(actual,raw._goal_spawn_requested)
        reservation=raw._hand_spawn_reservation
        # Independent analytic scene inspection at actual simulator coordinates.
        for i in range(raw.num_envs):
            layout.hand_reservation={k:v[i:i+1] for k,v in reservation.items()}
            active=raw._active_object_mask[i].nonzero().flatten()
            p=centers[i,active[1:],:2]
            radius=layout.radius[i,active[1:]]
            boundary=torch.minimum(.2-p[:,0].abs(),.5-p[:,1].abs())
            assert torch.all(boundary>=radius-2e-5)
            tr=layout.expanded[i:i+1,0]
            distance=layout.obstacle_distance(p,centers[i:i+1,0,:2],goals[i:i+1,:2],tr,torch.zeros(1,device=raw.device,dtype=torch.long))[0]-tr[0]
            assert torch.all(distance>=.5*radius-2e-5)
            for a in range(len(active)):
                for b in range(a):
                    j,k=active[a],active[b]
                    assert (centers[i,j,:2]-centers[i,k,:2]).norm()>=layout.expanded[i,j]+layout.expanded[i,k]+layout.cell_margin-2e-5
        layout.hand_reservation=None
        robot=raw.scene['robot'].data;model=raw._initial_pose_collision
        linkpos,_=model.link_poses(robot.joint_pos,robot.root_pos_w,robot.root_quat_w)
        names=[p.rsplit('/',1)[-1] for p in model.paths]
        wrist=linkpos[:,names.index('inspire_base_link')];finger=linkpos[:,names.index('inspire_middle_force_sensor_3')]
        base=quat_apply_inverse(shelf.root_quat_w,robot.root_pos_w-shelf.root_pos_w)
        br=quat_mul(quat_conjugate(shelf.root_quat_w),robot.root_quat_w)
        low,high=model.boxes(robot.joint_pos,base,br)
        floor=(layout.spawn_z+layout.bounds[...,0,2]).amin(-1)
        gap=low[:,model.hand_boxes,2].amin(-1)-floor
        goalw=raw.command_manager.get_command('target_goal_pos')[:,:3]
        # S and G use the actual clean task reference and command, not synthetic endpoints.
        startw=goalw-raw.sweep_dir
        startlocal=quat_apply_inverse(shelf.root_quat_w,startw-shelf.root_pos_w)
        goallocal=quat_apply_inverse(shelf.root_quat_w,goalw-shelf.root_pos_w)
        hands=raw.scene['ee_frame'].data.target_pos_w[:,0]
        yaw=torch.atan2(2*(q[:,0,0]*q[:,0,3]+q[:,0,1]*q[:,0,2]),1-2*(q[:,0,2]**2+q[:,0,3]**2))
        assert len(set(round(float(v),4) for v in yaw))>min(10,args.num_envs-1)
        for i in range(raw.num_envs):
            category,angle=helper.category(delta[i])
            rows.append(dict(env_id=i,category=category,clock_angle_deg=angle,reset_batch=0,
                target_yaw_deg=float(torch.rad2deg(yaw[i])),target_kind=int(raw._revision_object_kinds[i,0]),
                actual_obstacles=int(actual[i]),requested_obstacles=int(raw._goal_spawn_requested[i]),
                hand_outside=bool(raw._hand_spawn_outside[i]),start_w=startw[i].tolist(),goal_w=goalw[i].tolist(),
                start_local_m=startlocal[i].tolist(),goal_local_m=goallocal[i].tolist(),goal_distance_m=float(distances[i]),
                physical_start_local_m=centers[i,0].tolist(),physical_goal_local_m=goals[i].tolist(),
                S_G_reference='S: clean task start; G: actual goal command. OBB: noisy actor input.',
                hand_w=hands[i].tolist(),wrist_w=wrist[i].tolist(),middle_finger_w=finger[i].tolist(),
                hand_bottom_floor_clearance_m=float(gap[i]),active_slots=raw._active_object_mask[i].nonzero().flatten().tolist()))
        report['reset_validation']=dict(count=len(rows),all_requested_placed=True,full_circle_shelf_violations=0,
            half_circle_protection_violations=0,yaw_min_deg=min(r['target_yaw_deg'] for r in rows),
            yaw_max_deg=max(r['target_yaw_deg'] for r in rows),outside=sum(r['hand_outside'] for r in rows))
        # Round-robin over direction, kind, yaw quadrant, outside and spatial bins.
        chosen=[];seen=set()
        for fields in [('target_kind',),('category',),('hand_outside',)]:
            for row in rows:
                key=(fields,tuple(row[k] for k in fields))
                if key not in seen and row['env_id'] not in chosen:
                    chosen.append(row['env_id']);seen.add(key)
        remaining=[r['env_id'] for r in rows if r['env_id'] not in chosen]
        while len(chosen)<min(args.photos,len(rows)):
            def feature(i):
                r=rows[i];s=r['physical_start_local_m'];g=r['physical_goal_local_m']
                return [s[0]/.2,s[1]/.5,g[0]/.2,g[1]/.5,math.sin(math.radians(r['target_yaw_deg'])),math.cos(math.radians(r['target_yaw_deg']))]
            def score(i):
                f=feature(i)
                return min(sum((a-b)**2 for a,b in zip(f,feature(j))) for j in chosen)
            index=max(remaining,key=score);remaining.remove(index);chosen.append(index)
        chosen=chosen[:args.photos]
        report['photos']=[]
        for number,i in enumerate(chosen,1):
            row=rows[i]
            row['policy_obbs']=helper.capture_policy_obbs(raw,obs,i,torch,quat_apply,quat_mul)
            files=helper.photograph(raw,cameras,row,output/'gallery'/f'{number:02d}_{row["category"]}_env{i:03d}',torch,quat_apply,quat_mul,quat_apply_inverse)
            row['photos']=files;report['photos'].append(row)
            if number%10==0:print(f'V5 photos {number}/{len(chosen)}',flush=True)
        # Test runtime stepping and subset reset after cameras finish.
        for _ in range(16):
            action=torch.zeros((raw.num_envs,12),device=raw.device)
            action[:,6:]=raw._initial_pose_hand_drive
            result=env.step(action)
            assert all(torch.isfinite(v).all() for v in result[0].values())
            assert torch.isfinite(result[1]).all()
        raw.reset(env_ids=torch.arange(min(8,raw.num_envs),device=raw.device))
        report['steps']=16;report['subset_reset']=True
        if not args.photos:
            # Repeat the seed on a live instance, then force more failed hand
            # rounds than the former finite budget before allowing real IK.
            a,_=env.reset(seed=args.seed+1)
            roots_a=raw.scene['object_collection'].data.object_link_state_w.clone()
            a={k:v.clone() for k,v in a.items()}
            b,_=env.reset(seed=args.seed+1)
            torch.testing.assert_close(roots_a,raw.scene['object_collection'].data.object_link_state_w,rtol=0,atol=0)
            for k in a:torch.testing.assert_close(a[k],b[k],rtol=0,atol=0)
            import inspire_sweep_baseline.mdp.common.prof_final_revision_spawn as sampler
            original_select=sampler._select_shared_hand_start
            calls=[0]
            def delayed(env,ids,*values,**kwargs):
                calls[0]+=1
                if calls[0]<=40:
                    return {'complete':torch.zeros(len(ids),dtype=torch.bool,device=ids.device),
                            'cached_rows':torch.zeros(len(ids),dtype=torch.bool,device=ids.device),
                            'tested':0,'reused':0}, {
                        k:v[ids].clone() for k,v in env._hand_spawn_reservation.items()}
                return original_select(env,ids,*values,**kwargs)
            sampler._select_shared_hand_start=delayed
            other_before=raw.scene['object_collection'].data.object_link_state_w[1:].clone()
            try:raw.reset(env_ids=torch.tensor([0],device=raw.device))
            finally:sampler._select_shared_hand_start=original_select
            assert calls[0]>40
            torch.testing.assert_close(other_before,raw.scene['object_collection'].data.object_link_state_w[1:],rtol=0,atol=0)
            report['repeat_seed_exact']=True;report['forced_failed_hand_rounds']=40
            report['partial_reset_other_rows_exact']=True
    report['status']='passed'
except Exception:
    import traceback
    report['status']='failed';report['error']=traceback.format_exc()
    print(report['error'],flush=True)
finally:
    (output/'report.json').write_text(json.dumps(report,indent=2,default=str),encoding='utf-8')
    if env is not None:env.close()
    app.close()
