"""Rebuild the saved v0-rule illustration sample with native cached USD assets."""
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'src/inspire_sweep_baseline'))

def main():
    from isaaclab.app import AppLauncher
    from cli_args import apply_renderer_compatibility
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,default=ROOT/'outputs/exact_spawn_reference_2026_12_10')
    AppLauncher.add_app_launcher_args(parser)
    args=parser.parse_args()
    args.enable_cameras=True
    apply_renderer_compatibility(args)
    app=AppLauncher(args).app
    try:
        import math
        import hashlib
        import numpy as np
        import torch
        import imageio.v3 as iio
        from scipy.spatial.transform import Rotation
        from pxr import Usd,UsdGeom,UsdPhysics,Sdf,Gf
        import isaaclab.sim as sim
        from isaaclab.sensors import Camera,CameraCfg
        from inspire_sweep_baseline.envs.prof_final_envs import ProfFinalEnvCfg
        from inspire_sweep_baseline.assets.robot import _set_world_transform,HAND_JOINT_NAMES
        from inspire_sweep_baseline.assets.hand_kinematics import (
            HAND_DRIVE_UPPER_LIMITS,HAND_MIMIC_DRIVE_INDICES,HAND_MIMIC_MULTIPLIERS)
        from inspire_sweep_baseline.mdp.common.stabilize_sweep_geometry import collision_bounds
        from inspire_sweep_baseline.assets.revision_spawners import _spawn_prototype,RevisionObjectSpawnerCfg,REVISION_OBJECT_KINDS

        out=args.output_dir.resolve();out.mkdir(parents=True,exist_ok=True)
        data_path=ROOT/'outputs/visualizations/revision-spawn-data.json'
        source_data=json.loads(data_path.read_text(encoding='utf-8'));sample=source_data['scenes'][0]
        source_usd=ROOT/'outputs/shelf_front_24/front_scene_001.usdc'
        source_stage=Usd.Stage.Open(str(source_usd));layer=source_stage.Flatten()
        simulation=sim.SimulationContext(sim.SimulationCfg(device=args.device or 'cuda:0',use_fabric=False,gravity=(0.,0.,0.)))
        stage=sim.get_current_stage();stage.GetRootLayer().subLayerPaths.append(layer.identifier)
        cfg=ProfFinalEnvCfg()
        robot_cfg=cfg.scene.robot
        robot_cfg.spawn.func('/World/Robot',robot_cfg.spawn)
        print('Cached native shelf loaded; reconstructing five objects',flush=True)
        shelf=np.array([-.7,0.,0.])
        originals=[f'/World/envs/env_0/PhotoObject_{i}' for i in range(8)]
        for path in originals:
            UsdGeom.Imageable(stage.GetPrimAtPath(path)).MakeInvisible()
        objects=[]
        for obj in sample['objects']:
            src=originals[obj['kind']];dst=f"/World/envs/env_0/Restored_{obj['slot']}"
            assert Sdf.CopySpec(layer,Sdf.Path(src),stage.GetRootLayer(),Sdf.Path(dst))
            prim=stage.GetPrimAtPath(dst);UsdGeom.Imageable(prim).MakeVisible()
            bbox=UsdGeom.BBoxCache(Usd.TimeCode.Default(),['default','render'])
            bounds=bbox.ComputeUntransformedBound(prim).ComputeAlignedRange()
            lo,hi=np.array(bounds.GetMin()),np.array(bounds.GetMax())
            corners=np.array(obj['corners']);a=corners[1]-corners[0];b=corners[3]-corners[0]
            desired=np.array([np.linalg.norm(a),np.linalg.norm(b)])
            scale=float(desired[0]/(hi[0]-lo[0]))
            if abs(scale*(hi[1]-lo[1])-desired[1])>=2e-6:
                stage.RemovePrim(dst)
                prim=_spawn_prototype(dst,REVISION_OBJECT_KINDS[obj['kind']],RevisionObjectSpawnerCfg())
                bbox=UsdGeom.BBoxCache(Usd.TimeCode.Default(),['default','render'])
                bounds=bbox.ComputeUntransformedBound(prim).ComputeAlignedRange()
                lo,hi=np.array(bounds.GetMin()),np.array(bounds.GetMax())
                scale=float(desired[0]/(hi[0]-lo[0]))
                print('Current native prototype bounds:',obj['kind'],lo,hi,'expected XY',desired,flush=True)
            assert abs(scale*(hi[1]-lo[1])-desired[1])<2e-6,(obj['slot'],desired,lo,hi)
            yaw=math.atan2(a[1],a[0]);rotation=Rotation.from_euler('z',yaw).as_matrix()
            local=np.r_[np.array(obj['center'])-(rotation@((lo+hi)*scale/2))[:2],1.05-lo[2]*scale]
            xf=UsdGeom.Xformable(prim);xf.ClearXformOpOrder()
            for attr in list(prim.GetAttributes()):
                if attr.GetName().startswith('xformOp:'):prim.RemoveProperty(attr.GetName())
            xf.AddTranslateOp().Set(Gf.Vec3d(*(shelf+local)))
            xf.AddOrientOp().Set(Gf.Quatf(math.cos(yaw/2),Gf.Vec3f(0.,0.,math.sin(yaw/2))))
            xf.AddScaleOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(scale))
            predicted=np.array([(rotation@(np.array([x,y,0.])*np.r_[desired/2,0.]))[:2]+obj['center']
                for x,y in [(-1,-1),(1,-1),(1,1),(-1,1)]])
            error=float(np.abs(predicted-corners).max());assert error<2e-6
            objects.append(dict(slot=obj['slot'],kind=obj['kind'],scale=scale,yaw_rad=yaw,
                center=obj['center'],corner_error_m=error,prim=dst))

        def matrix(position,quaternion):
            m=np.eye(4);m[:3,:3]=Rotation.from_quat([*quaternion.GetImaginary(),quaternion.GetReal()]).as_matrix();m[:3,3]=position
            return m
        joints=[]
        for prim in Usd.PrimRange(stage.GetPrimAtPath('/World/Robot')):
            if not prim.IsA(UsdPhysics.Joint):continue
            joint=UsdPhysics.Joint(prim);p0,p1=joint.GetBody0Rel().GetTargets(),joint.GetBody1Rel().GetTargets()
            if not p0 or not p1:continue
            revolute=prim.IsA(UsdPhysics.RevoluteJoint)
            axis='XYZ'.index(UsdPhysics.RevoluteJoint(prim).GetAxisAttr().Get()) if revolute else None
            joints.append((prim.GetName(),str(p0[0]),str(p1[0]),matrix(joint.GetLocalPos0Attr().Get(),joint.GetLocalRot0Attr().Get()),
                np.linalg.inv(matrix(joint.GetLocalPos1Attr().Get(),joint.GetLocalRot1Attr().Get())),axis))
        q=np.array(robot_cfg.init_state.rot)
        base=np.eye(4);base[:3,:3]=Rotation.from_quat([*q[1:],q[0]]).as_matrix();base[:3,3]=robot_cfg.init_state.pos
        default_angles=dict(robot_cfg.init_state.joint_pos)
        def fk(angles):
            poses={'/World/Robot/base_link':base.copy()};pending=joints.copy()
            while pending:
                old=len(pending)
                for joint in pending.copy():
                    name,parent,child,before,after,axis=joint
                    if parent not in poses:continue
                    motion=np.eye(4)
                    if axis is not None:motion[:3,:3]=Rotation.from_rotvec(np.eye(3)[axis]*angles.get(name,0.)).as_matrix()
                    poses[child]=poses[parent]@before@motion@after;pending.remove(joint)
                if len(pending)==old:raise RuntimeError('Disconnected robot FK: '+str(pending))
            return poses
        defaults=fk(default_angles)
        offset=np.eye(4);offset[:3,3]=cfg.scene.ee_frame.target_frames[0].offset.pos
        eef0=defaults['/World/Robot/axia80_link']@offset
        normal=defaults['/World/Robot/inspire_palm_force_sensor'][:3,2]
        longitudinal=defaults['/World/Robot/inspire_middle_force_sensor_3'][:3,3]-defaults['/World/Robot/inspire_base_link'][:3,3]
        longitudinal-=normal*np.dot(longitudinal,normal);longitudinal/=np.linalg.norm(longitudinal)
        c=eef0[:3,:3].T@np.column_stack((longitudinal,np.cross(normal,longitudinal),normal))
        roll,pitch,yaw=sample['rpy']
        wanted=np.eye(4)
        wanted[:3,:3]=Rotation.from_euler('z',yaw).as_matrix()@eef0[:3,:3]@c@Rotation.from_euler('y',pitch).as_matrix()@Rotation.from_euler('x',roll).as_matrix()@c.T
        wanted[:3,3]=shelf+np.array([*sample['H'],sample['height']])
        normalized=np.array(sample['hand_drive'])*HAND_DRIVE_UPPER_LIMITS
        hand_angles=normalized[np.array(HAND_MIMIC_DRIVE_INDICES)]*HAND_MIMIC_MULTIPLIERS
        poses=fk(default_angles|dict(zip(HAND_JOINT_NAMES,hand_angles)))
        move=wanted@np.linalg.inv(eef0)
        current={}
        for path,pose in poses.items():
            hand='/inspire_' in path or path.endswith('/axia80_link')
            if hand:
                current[path]=move@pose
                _set_world_transform(stage.GetPrimAtPath(path),Gf.Matrix4d(current[path].T.tolist()))
            else:UsdGeom.Imageable(stage.GetPrimAtPath(path)).MakeInvisible()
        lows=[];highs=[]
        for path,transform in current.items():
            for lo,hi in collision_bounds(stage,path,path):
                center=(np.array(lo)+hi)/2;half=(np.array(hi)-lo)/2
                center=transform[:3,:3]@center+transform[:3,3]-shelf
                half=np.abs(transform[:3,:3])@half
                lows.append(center-half);highs.append(center+half)
        hand_low=np.min(lows,0);hand_high=np.max(highs,0)
        saved_low=np.array(sample['reservation']['hand_center'])-sample['reservation']['hand_half']
        saved_high=np.array(sample['reservation']['hand_center'])+sample['reservation']['hand_half']
        hand_error=float(max(np.abs(hand_low[:2]-saved_low).max(),np.abs(hand_high[:2]-saved_high).max()))
        print('Hand collision AABB error (m):',hand_error,flush=True)
        assert hand_error<2e-4,dict(actual=[hand_low.tolist(),hand_high.tolist()],reference=[saved_low.tolist(),saved_high.tolist()])

        for prim in stage.Traverse():
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):UsdPhysics.RigidBodyAPI(prim).CreateRigidBodyEnabledAttr(False)
            if prim.IsA(UsdPhysics.Joint):UsdPhysics.Joint(prim).CreateJointEnabledAttr(False)
            if prim.HasAttribute('physxArticulation:articulationEnabled'):prim.GetAttribute('physxArticulation:articulationEnabled').Set(False)
        goal=np.array(sample['G'])+shelf[:2]
        curve=UsdGeom.BasisCurves.Define(stage,'/World/ReferenceGoal')
        curve.CreateTypeAttr('linear');curve.CreateCurveVertexCountsAttr([65]);curve.CreateWidthsAttr([.0015])
        curve.SetWidthsInterpolation('constant');curve.CreateDisplayColorAttr([Gf.Vec3f(.12,.85,.2)])
        curve.CreatePointsAttr([Gf.Vec3f(goal[0]+.03*math.cos(t),goal[1]+.03*math.sin(t),1.052) for t in np.linspace(0,2*math.pi,65)])
        camera=Camera(CameraCfg(prim_path='/World/ExactTopCamera',width=1040,height=700,data_types=['rgb'],
            spawn=sim.PinholeCameraCfg(clipping_range=(.001,20.),lock_camera=False)))
        usd_camera=UsdGeom.Camera(stage.GetPrimAtPath('/World/ExactTopCamera'))
        usd_camera.GetProjectionAttr().Set('orthographic');usd_camera.GetHorizontalApertureAttr().Set(10.4);usd_camera.GetVerticalApertureAttr().Set(7.)
        simulation.reset()
        camera.set_world_poses(torch.tensor([[-.57,0.,1.48]],device=simulation.device),
            torch.tensor([[math.sqrt(.5),0.,0.,math.sqrt(.5)]],device=simulation.device),convention='opengl')
        for _ in range(64):simulation.render()
        camera.update(simulation.get_physics_dt(),force_recompute=True)
        rgb=camera.data.output['rgb'][0,:,:,:3].cpu().numpy()
        assert rgb.shape==(700,1040,3) and rgb.std()>5
        iio.imwrite(out/'top_down.png',rgb)
        stage.SetDefaultPrim(stage.GetPrimAtPath('/World'));stage.Flatten().Export(str(out/'exact_spawn_scene.usdc'))
        report=dict(status='passed',source_task=source_data['task'],intended_rule_environment='Inspire-Sweep-Prof-Final-v0',
            sample=1,source_seed=source_data['seed'],source_data_sha256=hashlib.sha256(data_path.read_bytes()).hexdigest(),
            source_asset_snapshot=str(source_usd.relative_to(ROOT)),objects=objects,
            hand_aabb_error_m=hand_error,actual_hand_low=hand_low.tolist(),actual_hand_high=hand_high.tolist(),
            S=sample['S'],G=sample['G'],H=sample['H'],rpy_rad=sample['rpy'],hand_drive=sample['hand_drive'],
            camera=dict(projection='orthographic',resolution=[1040,700],x_bounds=[-.22,.48],y_bounds=[-.52,.52],up='-X',right='+Y'),
            mode='Exact stored geometry reconstruction with native assets; zero policy/physics steps; arm hidden')
        (out/'match_verification.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
        print(json.dumps(report),flush=True)
    except BaseException:
        import traceback
        traceback.print_exc()
        raise
    finally:app.close(wait_for_replicator=False,skip_cleanup=True)

if __name__=='__main__':main()
