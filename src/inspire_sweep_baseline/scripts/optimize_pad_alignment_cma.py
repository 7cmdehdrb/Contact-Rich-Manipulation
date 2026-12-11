"""Standalone V6 hand study; does not change registered environments or rewards.

Commands: extract (USD-core), dimensions (Isaac Sim), optimize (CMA-ES),
validate (Isaac Sim). Dependencies installed only in the experiment directory.
"""
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import math
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
PACKAGE = ROOT / 'src/inspire_sweep_baseline/inspire_sweep_baseline'
sys.path.insert(0, str(PACKAGE.parent))
DEFAULT_OUTPUT = ROOT / 'outputs/pad_alignment_cma_v6'
ASSET = PACKAGE / 'assets/data/wrench_right_hand/ur5e_inspire_right.usda'
REGIONS = ASSET.parent / 'tactile_regions.json'
K = math.log(2.) / (1.-math.cos(math.pi/4.))


def save(path, value):
    path.write_text(json.dumps(value, indent=2, default=lambda x: x.tolist()), encoding='utf8')


def constants():
    namespace = {}
    exec((PACKAGE / 'assets/hand_kinematics.py').read_text(), namespace)
    return namespace


def extract(output):
    import numpy as np
    from scipy.spatial import ConvexHull
    from scipy.spatial.transform import Rotation
    from pxr import Usd, UsdGeom, UsdPhysics

    stage = Usd.Stage.Open(str(ASSET))
    root = stage.GetDefaultPrim()
    cache = UsdGeom.XformCache()
    bodies = [p for p in root.GetChildren() if p.GetName().startswith('inspire_')
              and p.HasAPI(UsdPhysics.RigidBodyAPI)]
    names = [p.GetName() for p in bodies]
    def transform(position, quaternion):
        m = np.eye(4)
        m[:3, :3] = Rotation.from_quat([*quaternion.GetImaginary(), quaternion.GetReal()]).as_matrix()
        m[:3, 3] = position
        return m
    joints = []
    for prim in stage.Traverse():
        if not prim.IsA(UsdPhysics.Joint):
            continue
        joint = UsdPhysics.Joint(prim)
        p0, p1 = joint.GetBody0Rel().GetTargets(), joint.GetBody1Rel().GetTargets()
        if not p0 or not p1 or p0[0].name not in names or p1[0].name not in names:
            continue
        rev = prim.IsA(UsdPhysics.RevoluteJoint)
        axis = UsdPhysics.RevoluteJoint(prim).GetAxisAttr().Get() if rev else 'Z'
        joints.append(dict(name=prim.GetName(), parent=p0[0].name, child=p1[0].name,
                           before=transform(joint.GetLocalPos0Attr().Get(), joint.GetLocalRot0Attr().Get()),
                           after=np.linalg.inv(transform(joint.GetLocalPos1Attr().Get(), joint.GetLocalRot1Attr().Get())),
                           axis='XYZ'.index(axis), revolute=rev))
    ordered, known = [], {'inspire_base_link'}
    while len(ordered) < len(joints):
        ready = [j for j in joints if j not in ordered and j['parent'] in known]
        if not ready:
            raise RuntimeError('Disconnected hand joint graph')
        for j in ready:
            ordered.append(j)
            known.add(j['child'])
    colliders, pads = [], []
    regions = {r['name']: r for r in json.loads(REGIONS.read_text())['regions']}
    for body in bodies:
        inv = cache.GetLocalToWorldTransform(body).GetInverse()
        all_vertices = []
        for prim in Usd.PrimRange(body):
            if not prim.IsA(UsdGeom.Mesh) or not prim.HasAPI(UsdPhysics.CollisionAPI):
                continue
            if UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is False:
                continue
            mesh = UsdGeom.Mesh(prim)
            m = np.array(cache.GetLocalToWorldTransform(prim)*inv).T
            vertices = np.array(mesh.GetPointsAttr().Get()) @ m[:3, :3].T + m[:3, 3]
            hull = ConvexHull(vertices)
            # A deterministic surface net on the actual collision convex hull.
            # <=6mm triangle grid for CMA; PhysX validates all finalists.
            sampled = []
            for face in hull.simplices:
                a, b, c = vertices[face]
                subdivisions = max(1, int(np.ceil(max(np.linalg.norm(a-b), np.linalg.norm(a-c), np.linalg.norm(b-c))/.006)))
                for i in range(subdivisions+1):
                    for j in range(subdivisions+1-i):
                        sampled.append(a+(b-a)*i/subdivisions+(c-a)*j/subdivisions)
            sampled = np.unique(np.round(np.array(sampled), 8), axis=0)
            colliders.append(dict(body=body.GetName(), points=sampled,
                                  vertices=vertices[hull.vertices], equations=hull.equations))
            all_vertices.append(vertices)
        if body.GetName() in regions:
            # Same construction as the reference: actual front triangle nearest
            # the area centroid, nominal outward body-local +Z normal.
            v = np.concatenate(all_vertices)
            bounds = regions[body.GetName()]['pad_bounds_m']
            lo, hi = np.array(bounds['min']), np.array(bounds['max'])
            center = (lo+hi)/2
            center[2] = hi[2]
            front = v[v[:, 2] > hi[2]-.0008]
            if len(front):
                point = front[np.square(front-center).sum(-1).argmin()]
            else:
                point = center
            # Planar-pad virtual surface center, matching V6's existing pad
            # point convention. No right-repo package is imported.
            pads.append(dict(body=body.GetName(), point=center, normal=[0., 0., 1.],
                             nearest_surface_vertex=point,
                             excluded=body.GetName().endswith('_3') and 'thumb' not in body.GetName()
                             or body.GetName()=='inspire_thumb_force_sensor_4'))
    source = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in sorted(PACKAGE.rglob('*.py'))}
    source.update({str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (ASSET, REGIONS)})
    model = dict(joints=ordered, colliders=colliders, pads=pads, source_sha256=source,
                 body_names=names, base='inspire_base_link', surface_grid_m=.006,
                 note='V6 right-hand asset; 6 native drives and exact authored joint frames; nominal +Z pad normals')
    save(output/'model.json', model)
    print(json.dumps(dict(bodies=len(names), colliders=len(colliders), pads=len(pads),
                          selected=sum(not p['excluded'] for p in pads),
                          surface_points=sum(len(c['points']) for c in colliders))), flush=True)


class Model:
    def __init__(self, output, radius=.045, height=.13):
        import numpy as np
        self.np = np
        self.data = json.loads((output/'model.json').read_text())
        self.radius, self.height = radius, height
        self.center = np.array([0., 0., height/2])
        self.joints = self.data['joints']
        for j in self.joints:
            j['before'], j['after'] = np.array(j['before']), np.array(j['after'])
        self.pad_names = [p['body'] for p in self.data['pads']]
        self.pad_points = np.array([p['point'] for p in self.data['pads']])
        self.selected = np.array([not p['excluded'] for p in self.data['pads']])
        self.colliders = self.data['colliders']
        for c in self.colliders:
            c['points'] = np.array(c['points'])
        self.const = constants()
        # The order below is the production robot.HAND_JOINT_NAMES order.
        t = ast.parse((PACKAGE/'assets/robot.py').read_text())
        self.physical_names = next(ast.literal_eval(n.value) for n in t.body if isinstance(n, ast.Assign)
                                   and any(isinstance(v,ast.Name) and v.id=='HAND_JOINT_NAMES' for v in n.targets))
        groups={self.data['base']:0}
        adjacent=set()
        for i,j in enumerate(self.joints,1):
            groups[j['child']]=i if j['revolute'] else groups[j['parent']]
            if j['revolute']:
                adjacent.add(tuple(sorted((groups[j['parent']],i))))
        adjacent.add(tuple(sorted((groups[self.data['base']],groups['inspire_left_thumb_2']))))
        self.pairs=np.array([(a,b) for a,ca in enumerate(self.colliders) for b,cb in enumerate(self.colliders)
                if a<b and groups[ca['body']]!=groups[cb['body']]
                and tuple(sorted((groups[ca['body']],groups[cb['body']]))) not in adjacent])
        lo=np.array([np.array(c['vertices']).min(0) for c in self.colliders])
        hi=np.array([np.array(c['vertices']).max(0) for c in self.colliders])
        self.local_center=(lo+hi)/2
        self.local_half=(hi-lo)/2

    def self_gap(self,poses):
        import numpy as np
        matrices=np.array([poses[c['body']] for c in self.colliders])
        rotations=matrices[:,:3,:3]
        centers=np.einsum('nij,nj->ni',rotations,self.local_center)+matrices[:,:3,3]
        a,b=self.pairs.T
        ra,rb=rotations[a],rotations[b]
        axes=np.concatenate((ra.transpose(0,2,1),rb.transpose(0,2,1),
                 np.cross(ra.transpose(0,2,1)[:,:,None,:],rb.transpose(0,2,1)[:,None,:,:]).reshape(-1,9,3)),axis=1)
        norm=np.linalg.norm(axes,axis=-1)
        axes=axes/np.maximum(norm[...,None],1e-12)
        da=np.einsum('nki,nij->nkj',axes,ra)
        db=np.einsum('nki,nij->nkj',axes,rb)
        gap=np.abs(np.einsum('nki,ni->nk',axes,centers[b]-centers[a]))
        gap-=np.sum(np.abs(da)*self.local_half[a,None],axis=-1)+np.sum(np.abs(db)*self.local_half[b,None],axis=-1)
        gap=np.where(norm>1e-8,gap,-1e9).max(axis=-1)
        return float(gap.min())

    def decode(self, x):
        import numpy as np
        from scipy.spatial.transform import Rotation
        # Bounded, dimensionless CMA coordinates: 3 translations, 3 rotations, 6 drives.
        pos = np.array([x[0]*.22, x[1]*.22, .16+x[2]*.15])
        rot = Rotation.from_euler('xyz', np.array(x[3:6])*math.pi).as_matrix()
        drive = (np.array(x[6:12])+1)/2
        return pos, rot, drive

    def fk(self, drive):
        import numpy as np
        from scipy.spatial.transform import Rotation
        c = self.const
        physical = drive*np.array(c['HAND_DRIVE_UPPER_LIMITS'])
        q = physical[np.array(c['HAND_MIMIC_DRIVE_INDICES'])]*np.array(c['HAND_MIMIC_MULTIPLIERS'])
        angles = dict(zip(self.physical_names,q))
        poses = {self.data['base']:np.eye(4)}
        for j in self.joints:
            motion = np.eye(4)
            if j['revolute']:
                axis = np.eye(3)[j['axis']]
                motion[:3,:3] = Rotation.from_rotvec(axis*angles[j['name']]).as_matrix()
            poses[j['child']] = poses[j['parent']] @ j['before'] @ motion @ j['after']
        return poses, q

    def geometry(self, x):
        import numpy as np
        pos, rot, drive = self.decode(x)
        poses, q = self.fk(drive)
        points, normals, surface = [], [], []
        for p in self.data['pads']:
            m = poses[p['body']]
            points.append(rot@(m[:3,:3]@np.array(p['point'])+m[:3,3])+pos)
            normals.append(rot@m[:3,2])
        for c in self.colliders:
            m=poses[c['body']]
            surface.append((c['points']@m[:3,:3].T+m[:3,3])@rot.T+pos)
        return np.array(points),np.array(normals),np.concatenate(surface),poses,q

    def evaluate(self,x):
        import numpy as np
        points,normals,surface,poses,_ = self.geometry(x)
        toward=self.center-points
        cosine=np.sum(normals*toward,axis=-1)/np.maximum(np.linalg.norm(toward,axis=-1),1e-12)
        scores=np.exp(-K*(1-np.clip(cosine,-1,1)))
        radial=np.linalg.norm(surface[:,:2],axis=-1)-self.radius
        vertical=np.abs(surface[:,2]-self.height/2)-self.height/2
        outside=np.linalg.norm(np.maximum(np.stack((radial,vertical),-1),0),axis=-1)
        sdf=outside+np.minimum(np.maximum(radial,vertical),0)
        gap=float(sdf.min())
        floor=float(surface[:,2].min())
        penetration=max(-gap-.00025,0)
        contact_gap=max(gap-.00025,0)
        floor_violation=max(.0005-floor,0)
        self_gap=self.self_gap(poses)
        self_violation=max(-self_gap-.0001,0)
        raw=float(scores[self.selected].mean())
        # No contact bonus is mixed into the reported raw score. Feasibility
        # penalties only make contact and nonpenetration constraints searchable.
        cost=-raw+2e5*(penetration**2+floor_violation**2+self_violation**2)+2e4*contact_gap**2
        feasible=gap>=-.00035 and gap<=.00035 and floor>=.00035 and self_gap>=-.0002
        return cost,dict(score=raw,gap_m=gap,floor_m=floor,feasible=feasible,
                         scores=scores,cosines=cosine,self_gap_m=self_gap,x=list(x))

    def contact_normal(self,x):
        import numpy as np
        surface=self.geometry(x)[2]
        radial=np.linalg.norm(surface[:,:2],axis=-1)-self.radius
        vertical=np.abs(surface[:,2]-self.height/2)-self.height/2
        sdf=np.linalg.norm(np.maximum(np.stack((radial,vertical),-1),0),axis=-1)+np.minimum(np.maximum(radial,vertical),0)
        i=int(sdf.argmin());p=surface[i]
        n=np.r_[p[:2]/max(np.linalg.norm(p[:2]),1e-12)*max(radial[i],0),
                np.sign(p[2]-self.height/2)*max(vertical[i],0)]
        if np.linalg.norm(n)<1e-10:
            n=np.r_[p[:2]/max(np.linalg.norm(p[:2]),1e-12),0.] if radial[i]>vertical[i] else np.array([0.,0.,np.sign(p[2]-self.height/2)])
        return n/np.linalg.norm(n)


def optimize(args,output):
    import cma
    import numpy as np
    model=Model(output,args.radius,args.object_height)
    start=time.time()
    runs,archive,curve=[],[],[]
    for restart in range(args.restarts):
        rng=np.random.default_rng(args.seed+restart)
        # Diverse side and above approaches, never an independent 12-joint hand.
        mean=rng.uniform(-.25,.25,12)
        mean[6:]=rng.uniform(-.6,.4,6)
        mean[:3]=[0.,-.55,-.2]
        mean[3:6]=[.5,0.,0.]
        if restart%4==1:
            mean[3:6]=[-.5,0.,0.]
            mean[1]=.55
        elif restart%4==2:
            mean[3:6]=[0.,0.,0.]
            mean[:3]=[0.,-.15,.2]
        elif restart%4==3:
            mean[3:6]=[.5,.3,0.]
        es=cma.CMAEvolutionStrategy(mean,.32,dict(bounds=[-1.,1.],seed=args.seed+restart,
                     popsize=args.population,maxiter=args.generations,verbose=-9,tolfun=1e-10))
        best=None
        while not es.stop():
            xs=es.ask()
            evaluated=[model.evaluate(x) for x in xs]
            es.tell(xs,[r[0] for r in evaluated])
            for cost,r in evaluated:
                if best is None or cost<best['cost']:
                    best=dict(cost=cost,**r)
                if r['feasible']:
                    archive.append(r)
            if es.countiter%25==0:
                feasible_best=max((r['score'] for r in archive),default=None)
                curve.append(dict(restart=restart,generation=es.countiter,evaluations=es.countevals,
                                  best_cost=best['cost'],best_feasible_score=feasible_best))
                print(json.dumps(dict(restart=restart,generation=es.countiter,cost=best['cost'],
                                       feasible_best=feasible_best,seconds=round(time.time()-start,1))),flush=True)
        runs.append(dict(restart=restart,evaluations=es.countevals,iterations=es.countiter,
                         stop={str(k):str(v) for k,v in es.stop().items()},best=best))
        archive=sorted(archive,key=lambda r:-r['score'])[:200]
        save(output/'search.json',dict(radius_m=args.radius,height_m=args.object_height,
             seed=args.seed,runs=runs,archive=archive,curve=curve,elapsed_s=time.time()-start,
             cma_version=cma.__version__,mode='12D base XYZ/RPY + 6 native normalized drives'))
    if not archive:
        raise RuntimeError('CMA did not produce a feasible contact candidate')
    best=archive[0]
    pos,rot,drive=model.decode(best['x'])
    best.update(base_position_m=pos,base_rotation_matrix=rot,normalized_drive=drive)
    save(output/'best.json',best)
    print('BEST',json.dumps(best,default=lambda x:x.tolist()),flush=True)


def dimensions(args,output):
    from isaaclab.app import AppLauncher
    from cli_args import apply_renderer_compatibility
    apply_renderer_compatibility(args)
    app=AppLauncher(args).app
    try:
        import numpy as np
        import isaaclab.sim as sim
        from inspire_sweep_baseline.envs.prof_final_envs import ProfFinalGoalSpawnV6EnvCfg
        from inspire_sweep_baseline.assets.revision_spawners import _prototypes,REVISION_OBJECT_KINDS
        cfg=ProfFinalGoalSpawnV6EnvCfg()
        context=sim.SimulationContext(sim.SimulationCfg(device='cpu',use_fabric=False))
        objects=cfg.scene.object_collection.rigid_objects['mass_cylinder'].spawn
        data=_prototypes(sim.get_current_stage(),objects)
        rows=[]
        for kind,bounds in zip(REVISION_OBJECT_KINDS,data['bounds']):
            size=bounds[1]-bounds[0]
            rows.append(dict(kind=kind,base_dimensions_m=size,min_dimensions_m=size*.9,max_dimensions_m=size*1.5))
        median=np.median(np.array([r['base_dimensions_m'] for r in rows]),axis=0)
        # Use geometric-mean XY width and median height, at mid scale 1.2.
        diameter=np.median([math.sqrt(r['base_dimensions_m'][0]*r['base_dimensions_m'][1]) for r in rows])*1.2
        height=np.median([r['base_dimensions_m'][2] for r in rows])*1.2
        save(output/'dimensions.json',dict(objects=rows,scale_range=[.9,1.5],representative_radius_m=diameter/2,
             representative_height_m=height,selection='median geometric-mean XY diameter and median height, multiplied by mid-scale 1.2',
             resolved_robot_usd=cfg.scene.robot.spawn.usd_path,median_dimensions_m=median))
        print('DIMENSIONS',json.dumps(rows,default=lambda x:x.tolist()),flush=True)
        print('REPRESENTATIVE',diameter,height,flush=True)
    except Exception:
        import traceback
        error=traceback.format_exc()
        print(error,flush=True)
        save(output/'dimensions_error.json',{'error':error})
        raise
    finally:
        app.close()


def make_hand_asset(output,model):
    """Remove the UR5e only in an exported experiment copy, keeping hand physics."""
    import numpy as np
    from pxr import Gf,Usd,UsdGeom,UsdPhysics
    stage=Usd.Stage.Open(str(ASSET))
    path=output/'floating_hand.usda'
    stage.Flatten().Export(str(path))
    stage=Usd.Stage.Open(str(path))
    root=stage.GetDefaultPrim()
    keep=set(model.data['body_names'])|{'joints','Looks'}
    for prim in list(root.GetChildren()):
        if prim.GetName() not in keep:
            stage.RemovePrim(prim.GetPath())
    joint_keep={j['name'] for j in model.joints}
    for prim in list(stage.GetPrimAtPath(root.GetPath().AppendChild('joints')).GetChildren()):
        if prim.GetName() not in joint_keep:
            stage.RemovePrim(prim.GetPath())
    poses,_=model.fk(np.zeros(6))
    for name,pose in poses.items():
        prim=stage.GetPrimAtPath(root.GetPath().AppendChild(name))
        xf=UsdGeom.Xformable(prim)
        xf.ClearXformOpOrder()
        xf.AddTransformOp().Set(Gf.Matrix4d(pose.T.tolist()))
    joint=UsdPhysics.FixedJoint.Define(stage,root.GetPath().AppendChild('root_joint'))
    joint.CreateBody1Rel().SetTargets([root.GetPath().AppendChild('inspire_base_link')])
    joint.CreateLocalPos0Attr().Set(Gf.Vec3f(0.))
    joint.CreateLocalPos1Attr().Set(Gf.Vec3f(0.))
    joint.CreateLocalRot0Attr().Set(Gf.Quatf(1.))
    joint.CreateLocalRot1Attr().Set(Gf.Quatf(1.))
    UsdPhysics.ArticulationRootAPI.Apply(joint.GetPrim())
    stage.GetRootLayer().Save()
    return path


def validate(args,output):
    from isaaclab.app import AppLauncher
    from cli_args import apply_renderer_compatibility
    args.enable_cameras=True
    apply_renderer_compatibility(args)
    launcher=AppLauncher(args)
    app=launcher.app
    try:
        import numpy as np
        import torch
        import imageio.v2 as imageio
        from scipy.spatial.transform import Rotation
        import isaaclab.sim as sim
        from isaaclab.assets import Articulation,ArticulationCfg,RigidObject,RigidObjectCfg
        from isaaclab.actuators import ImplicitActuatorCfg
        from isaaclab.sensors import ContactSensor,ContactSensorCfg,Camera,CameraCfg
        from isaaclab.utils.math import quat_apply

        search=json.loads((output/'search.json').read_text())
        model=Model(output,search['radius_m'],search['height_m'])
        hand_path=make_hand_asset(output,model)
        context=sim.SimulationContext(sim.SimulationCfg(dt=.01,device=args.device or 'cuda:0',
                            use_fabric=True,gravity=(0.,0.,-9.81)))
        stage=sim.get_current_stage()
        sim.GroundPlaneCfg(color=(.23,.25,.28)).func('/World/Floor',sim.GroundPlaneCfg(color=(.23,.25,.28)))
        sim.DomeLightCfg(intensity=2200.,color=(.9,.93,1.)).func('/World/Light',sim.DomeLightCfg(intensity=2200.))
        hand=Articulation(ArticulationCfg(prim_path='/World/Hand',spawn=sim.UsdFileCfg(
                    usd_path=str(hand_path),activate_contact_sensors=True,
                    rigid_props=sim.RigidBodyPropertiesCfg(disable_gravity=True),
                    articulation_props=sim.ArticulationRootPropertiesCfg(enabled_self_collisions=False,
                                       solver_position_iteration_count=32,solver_velocity_iteration_count=1)),
                    init_state=ArticulationCfg.InitialStateCfg(pos=(0.,-.3,.2),joint_pos={'.*':0.}),
                    actuators={'hand':ImplicitActuatorCfg(joint_names_expr=['.*'],effort_limit_sim=10.,
                                      velocity_limit_sim=1.,stiffness=1.2,damping=.06,armature=.0001)}))
        target=RigidObject(RigidObjectCfg(prim_path='/World/Target',spawn=sim.CylinderCfg(
                    radius=model.radius,height=model.height,axis='Z',
                    mass_props=sim.MassPropertiesCfg(mass=1000.),
                    rigid_props=sim.RigidBodyPropertiesCfg(kinematic_enabled=not args.dynamic_heavy_target,disable_gravity=True,
                        sleep_threshold=0. if args.dynamic_heavy_target else None,
                        max_depenetration_velocity=.01 if args.dynamic_heavy_target else None),
                    collision_props=sim.CollisionPropertiesCfg(contact_offset=.001,rest_offset=0.),
                    physics_material=sim.RigidBodyMaterialCfg(static_friction=.315,dynamic_friction=.252),
                    visual_material=sim.PreviewSurfaceCfg(diffuse_color=(.12,.48,.86),roughness=.45)),
                    init_state=RigidObjectCfg.InitialStateCfg(pos=(0.,0.,model.height/2))))
        sensor=ContactSensor(ContactSensorCfg(prim_path='/World/Hand/inspire_.*',update_period=0.,
                            history_length=0,filter_prim_paths_expr=['/World/Target'],
                            max_contact_data_count_per_prim=64))
        camera=Camera(CameraCfg(prim_path='/World/Camera',height=768,width=1024,data_types=['rgb'],
                    spawn=sim.PinholeCameraCfg(focal_length=24.,horizontal_aperture=24.,clipping_range=(.01,10.))))
        context.reset()
        hand.update(.01)
        target.update(.01)
        sensor.update(.01,force_recompute=True)
        ids=hand.find_joints(model.physical_names,preserve_order=True)[0]
        padids=torch.tensor([hand.body_names.index(n) for n in model.pad_names],device=hand.device)
        offsets=torch.tensor(model.pad_points,dtype=torch.float32,device=hand.device)
        selected=torch.tensor(model.selected,device=hand.device)
        center=torch.tensor(model.center,dtype=torch.float32,device=hand.device)
        def support_target():
            if args.dynamic_heavy_target:
                # A massive spring-supported target can exchange impulses with the
                # fixed-root palm. Teleporting both sides each step cannot do so.
                force=-1.e5*(target.data.root_link_pos_w-center)-2.e4*target.data.root_com_lin_vel_w
                quat=target.data.root_link_quat_w
                torque=-2.e3*quat[:,1:]*quat[:,:1].sign()-40.*target.data.root_com_ang_vel_w
                target.set_external_force_and_torque(force[:,None],torque[:,None],is_global=True)
                target.write_data_to_sim()
        def reset_target():
            if args.dynamic_heavy_target:
                target.write_root_state_to_sim(target.data.default_root_state.clone())
                target.update(.01)
        zaxis=offsets.new_tensor([0.,0.,1.]).expand_as(offsets)
        native_cosines=None
        def native_score():
            nonlocal native_cosines
            pos=hand.data.body_link_pos_w[0,padids]
            quat=hand.data.body_link_quat_w[0,padids]
            p=pos+quat_apply(quat,offsets)
            normals=quat_apply(quat,zaxis)
            toward=(target.data.root_link_pos_w[0] if args.dynamic_heavy_target else center)-p
            cosine=(normals*toward).sum(-1)/toward.norm(dim=-1).clamp_min(1e-8)
            native_cosines=cosine.detach().cpu().numpy()
            cosine=cosine.clamp(-1.,1.)
            mode=search.get('reward_mode')
            if mode=='angle_squared':
                per=torch.exp(-(math.log(2.)/(math.pi/4.)**2)*torch.acos(cosine).square())
            elif mode=='cosine_squared':per=cosine.square()
            else:per=torch.exp(-K*(1.-cosine))
            return float(per[selected].mean()),p.detach().cpu().numpy(),per.detach().cpu().numpy()
        def root_pose(pos,rot):
            xyzw=Rotation.from_matrix(rot).as_quat()
            return torch.tensor([[*pos,xyzw[3],*xyzw[:3]]],device=hand.device,dtype=torch.float32)
        def image(eye,look=(0.,0.,.09)):
            camera.set_world_poses_from_view(torch.tensor([eye],device=hand.device),
                                             torch.tensor([look],device=hand.device))
            for _ in range(5):context.render()
            camera.update(.01,force_recompute=True)
            return camera.data.output['rgb'][0,:,:,:3].cpu().numpy()
        # CMA restart optima plus the best strictly feasible point.
        candidates=[('best_feasible',json.loads((output/'best.json').read_text()))]
        for run in sorted(search['runs'],key=lambda r:-r['best']['score'])[:4]:
            candidates.append((f"restart_{run['restart']}",run['best']))
        candidates=candidates[:args.candidate_limit]
        results=[]
        trace=[]
        for label,candidate in candidates:
            x=candidate['x']
            pos,rot,drive=model.decode(x)
            _,q=model.fk(drive)
            away=pos[:2]/max(np.linalg.norm(pos[:2]),1e-8)
            if np.linalg.norm(away)<.5:away=np.array([0.,-1.])
            start=pos+np.r_[away*.16,0.]
            normal=model.contact_normal(x)
            for depth in ((.001,.003) if args.quick_side else (0.,.0004,.0006,.001,.002)):
                reset_target()
                end=pos-normal*depth
                zero=torch.zeros((1,len(ids)),device=hand.device)
                hand.write_root_pose_to_sim(root_pose(start,rot))
                hand.write_joint_state_to_sim(zero,zero,joint_ids=ids)
                hand.set_joint_position_target(zero,joint_ids=ids)
                hand.write_data_to_sim()
                support_target()
                context.step(render=False)
                hand.update(.01);target.update(.01);sensor.update(.01,force_recompute=True)
                forces,scores=[],[]
                max_target_move=0.
                for step in range(500):
                    fraction=min((step+1)/300.,1.)
                    blend=fraction*fraction*(3-2*fraction)
                    p=start*(1-blend)+end*blend
                    _,joint=model.fk(drive*blend)
                    hand.write_root_pose_to_sim(root_pose(p,rot))
                    hand.set_joint_position_target(torch.tensor([joint],device=hand.device,dtype=torch.float32),joint_ids=ids)
                    hand.write_data_to_sim()
                    support_target()
                    context.step(render=False)
                    hand.update(.01);target.update(.01);sensor.update(.01,force_recompute=True)
                    score,_,_=native_score()
                    force=sensor.data.force_matrix_w[0,:,0].norm(dim=-1)
                    total=float(force.sum())
                    max_target_move=max(max_target_move,float((target.data.root_link_pos_w[0]-center).norm()))
                    trace.append(dict(candidate=label,depth_m=depth,step=step,time_s=(step+1)*.01,
                                      score=score,contact_force_n=total,contact_bodies=int((force>.01).sum())))
                    if step>=400:
                        forces.append(total);scores.append(score)
                score,points,per=native_score()
                expected=model.geometry(x)[0]-(pos-end)
                contact_names=[sensor.body_names[i] for i in (force>.01).nonzero().flatten().tolist()]
                rewarded_names=[p['body'] for p in model.data['pads'] if not p['excluded']]
                native_poses={}
                for name in model.data['body_names']:
                    index=hand.body_names.index(name)
                    p=hand.data.body_link_pos_w[0,index].cpu().numpy()
                    q_native=hand.data.body_link_quat_w[0,index].cpu().numpy()
                    m=np.eye(4);m[:3,:3]=Rotation.from_quat([*q_native[1:],q_native[0]]).as_matrix();m[:3,3]=p
                    native_poses[name]=m
                surface=np.concatenate([c['points']@native_poses[c['body']][:3,:3].T+native_poses[c['body']][:3,3] for c in model.colliders])
                radial=np.linalg.norm(surface[:,:2],axis=-1)-model.radius
                vertical=np.abs(surface[:,2]-model.height/2)-model.height/2
                gaps=np.linalg.norm(np.maximum(np.stack((radial,vertical),-1),0),axis=-1)+np.minimum(np.maximum(radial,vertical),0)
                result=dict(candidate=label,push_depth_m=depth,score_mean_last_second=float(np.mean(scores)),
                      score_final=score,force_mean_n=float(np.mean(forces)),force_min_n=float(np.min(forces)),
                      force_max_n=float(np.max(forces)),contact_bodies=contact_names,
                      rewarded_pad_contact_bodies=[n for n in contact_names if n in rewarded_names],
                      sampled_min_object_gap_m=float(gaps.min()),sampled_min_floor_z_m=float(surface[:,2].min()),
                      nonadjacent_self_obb_gap_m=model.self_gap(native_poses),
                      target_quaternion_wxyz=target.data.root_link_quat_w[0].cpu().numpy(),
                      target_max_position_change_m=max_target_move,per_pad_score=per,
                      per_pad_cosine=native_cosines.copy(),pad_points_w=points,
                      commanded_x=x,normalized_drive=drive,base_position_m=end,base_rotation_matrix=rot,
                      joint_position_rad=hand.data.joint_pos[0,ids].cpu().numpy(),
                      max_pad_command_deflection_m=float(np.linalg.norm(points-expected,axis=-1).max()))
                results.append(result)
                print('VALIDATED',json.dumps({k:v for k,v in result.items() if isinstance(v,(str,int,float))}),flush=True)
                save(output/'validation.json',dict(status='running',results=results,hand_joint_names=hand.joint_names,
                                    sensor_body_names=sensor.body_names,target_constraint=(
                                        '1000kg dynamic target with pose spring support' if args.dynamic_heavy_target else 'kinematic fixed pose')))
        # Recreate the highest *measured* steady score with sustained real contact.
        valid=[r for r in results if r['force_min_n']>.01 and r['target_max_position_change_m']<(0.005 if args.dynamic_heavy_target else 1e-6)]
        if not valid:raise RuntimeError('No candidate maintained actual cylinder contact')
        best=max(valid,key=lambda r:r['score_mean_last_second'])
        gentle=max((r for r in valid if r['force_mean_n']<=5.),key=lambda r:r['score_mean_last_second'],default=None)
        def record_pose(chosen,prefix,video_name):
            reset_target()
            pos=np.array(chosen['base_position_m']);rot=np.array(chosen['base_rotation_matrix'])
            drive=np.array(chosen['normalized_drive'])
            away=pos[:2]/max(np.linalg.norm(pos[:2]),1e-8)
            start=pos+np.r_[away*.16,0.]
            hand.write_root_pose_to_sim(root_pose(start,rot))
            zero=torch.zeros((1,len(ids)),device=hand.device)
            hand.write_joint_state_to_sim(zero,zero,joint_ids=ids)
            writer=imageio.get_writer(output/video_name,fps=25,codec='libx264',quality=8)
            camera.set_world_poses_from_view(torch.tensor([[.42,-.55,.36]],device=hand.device),
                                             torch.tensor([[0.,0.,.10]],device=hand.device))
            for step in range(500):
                f=min((step+1)/300.,1.);blend=f*f*(3-2*f)
                hand.write_root_pose_to_sim(root_pose(start*(1-blend)+pos*blend,rot))
                _,joint=model.fk(drive*blend)
                hand.set_joint_position_target(torch.as_tensor(joint[None],device=hand.device,dtype=torch.float32),joint_ids=ids)
                hand.write_data_to_sim();support_target();context.step(render=step%4==0)
                hand.update(.01);target.update(.01);sensor.update(.01,force_recompute=True)
                if step%4==0:
                    camera.update(.04,force_recompute=True)
                    writer.append_data(camera.data.output['rgb'][0,:,:,:3].cpu().numpy())
            writer.close()
            replay_score,_,_=native_score()
            replay_force=float(sensor.data.force_matrix_w[0,:,0].norm(dim=-1).sum())
            if replay_force<=.01:raise RuntimeError('Recorded replay lost actual contact')
            photos={}
            for name,eye in {'high':(.42,-.55,.36),'side':(.40,.0,.12),'top':(.001,.001,.65),'back':(-.4,.38,.22)}.items():
                filename=f'{prefix}_{name}.png'
                imageio.imwrite(output/filename,image(eye));photos[name]=filename
            return dict(photos=photos,replay_final_score=replay_score,replay_final_force_n=replay_force)
        recording=record_pose(best,'optimal','approach_and_contact.mp4')
        gentle_recording=record_pose(gentle,'gentle','gentle_approach_and_contact.mp4') if gentle and not args.quick_side else None
        save(output/'validation.json',dict(status='passed',results=results,best=best,photos=recording['photos'],
             reward_mode=search.get('reward_mode','signed_exponential'),
             best_recording=recording,gentle_best=gentle,gentle_recording=gentle_recording,
             target_constraint=('1000kg dynamic target; position spring 100000N/m, damping 20000Ns/m; orientation spring approx 1000Nm/rad, damping 40Nms/rad; gravity disabled; max depenetration velocity 0.01m/s, sleep disabled'
                                if args.dynamic_heavy_target else 'kinematic fixed pose; no claim of free-object tipping stability'),
             joint_order=model.physical_names,drive_order=model.const['HAND_DRIVE_JOINT_NAMES'],
             dt_s=.01,approach_s=3.,hold_s=2.,hand_drive='native 6-channel mimic position targets, PD stiffness1.2/damping.06/effort10Nm'))
        with (output/'physical_trace.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(trace[0]));writer.writeheader();writer.writerows(trace)
        print('VALIDATION PASSED',best['score_mean_last_second'],best['force_min_n'],flush=True)
    except Exception:
        import traceback
        error=traceback.format_exc()
        print(error,flush=True)
        save(output/'validation_error.json',dict(error=error))
        raise
    finally:
        app.close(wait_for_replicator=False)


def summarize(output):
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from scipy.spatial.transform import Rotation
    dimensions=json.loads((output/'dimensions.json').read_text())
    search=json.loads((output/'search.json').read_text())
    validation=json.loads((output/'validation.json').read_text())
    assert validation['status']=='passed'
    model=Model(output,search['radius_m'],search['height_m'])
    best=validation['best']
    gentle=validation.get('gentle_best')
    manifest=model.data['source_sha256']
    changed=[p for p,h in manifest.items() if hashlib.sha256((ROOT/p).read_bytes()).hexdigest()!=h]
    if changed:raise RuntimeError(f'Unexpected production-source change: {changed}')
    rows=[]
    for p,score in zip(model.data['pads'],best['per_pad_score']):
        rows.append(dict(pad=p['body'],included=not p['excluded'],score=score,
                         angle_degrees=math.degrees(math.acos(np.clip(1+math.log(score)/K,-1,1)))))
    with (output/'per_pad.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    labels=[r['pad'].replace('inspire_','').replace('_force_sensor_',' ') for r in rows]
    fig,ax=plt.subplots(figsize=(10,6))
    ax.barh(labels,[r['score'] for r in rows],color=['#2563a6' if r['included'] else '#b9c0c8' for r in rows])
    ax.axvline(best['score_final'],color='#df6c26',ls='--',label='Mean of 12 included pads')
    ax.invert_yaxis();ax.set_xlim(0,1);ax.set_xlabel('exp[-2.36655 (1 - cos angle)]')
    ax.set_title('Measured contact pose: blue = rewarded; gray = excluded fingertip')
    ax.legend(loc='lower right');fig.tight_layout();fig.savefig(output/'pad_scores.png',dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4))
    for restart in range(len(search['runs'])):
        curve=[r for r in search['curve'] if r['restart']==restart]
        ax.plot([r['generation'] for r in curve],[-r['best_cost'] for r in curve],label=f'seed {search["seed"]+restart}')
    ax.set(xlabel='CMA generation',ylabel='Best penalized objective (higher is better)',ylim=(0,1))
    ax.legend(ncol=4,fontsize=8);fig.tight_layout();fig.savefig(output/'convergence.png',dpi=180);plt.close(fig)
    rpy=Rotation.from_matrix(np.array(best['base_rotation_matrix'])).as_euler('xyz',degrees=True)
    summary=dict(status='passed',task='inspire_sweep_baseline/Inspire-Sweep-Prof-Final-GoalSpawn-v6',
                 representative_cylinder_diameter_m=search['radius_m']*2,height_m=search['height_m'],
                 reference_formula='mean over 12 pads of exp(-k*(1-cosine)), k=ln(2)/(1-cos(pi/4))',
                 theoretical_ceiling=1.,cma_best_feasible_score=search['archive'][0]['score'],
                 measured_contact_score=best['score_mean_last_second'],contact_force_min_n=best['force_min_n'],
                 contact_force_mean_n=best['force_mean_n'],contact_bodies=best['contact_bodies'],
                 normalized_drive=best['normalized_drive'],drive_order=validation['drive_order'],
                 base_position_m=best['base_position_m'],base_rpy_xyz_degrees=rpy,
                 measured_self_gap_m=best.get('nonadjacent_self_obb_gap_m'),
                 measured_floor_z_m=best.get('sampled_min_floor_z_m'),
                 total_cma_evaluations=sum(r['evaluations'] for r in search['runs']),restarts=len(search['runs']),
                 physical_validation_cases=len(validation['results']),
                 gentle_comparison=None if gentle is None else dict(
                     criterion='highest score among measured candidates with mean contact force <=5N',
                     score=gentle['score_mean_last_second'],mean_force_n=gentle['force_mean_n'],
                     min_force_n=gentle['force_min_n'],normalized_drive=gentle['normalized_drive'],
                     contact_bodies=gentle['contact_bodies']),
                 unchanged_source_files=len(manifest),changed_sources=changed,
                 caveats=['best found, not proven global maximum',
                          'cylinder kinematically fixed; free-object tipping and manipulation not tested',
                          'floating hand pose; UR5e reachability and arm collisions not tested',
                          'nominal +Z normals and V6 pad-bounds surface centers; reference source uses a sampled surface triangle centroid',
                          'continuous geometric contact constraints use a sampled collision hull net; final contact is measured by PhysX',
                          'hand gravity disabled; native joint mapping, PD gains, effort and speed limits retained'])
    save(output/'summary.json',summary)
    dimrows=''.join('<tr><td>'+r['kind']+'</td><td>'+ ' × '.join(f'{v*1000:.1f}' for v in r['base_dimensions_m'])+'</td><td>'+ ' × '.join(f'{v*1000:.1f}' for v in r['min_dimensions_m'])+'</td><td>'+ ' × '.join(f'{v*1000:.1f}' for v in r['max_dimensions_m'])+'</td></tr>' for r in dimensions['objects'])
    drives=''.join(f'<tr><td>{name}</td><td>{value:.6f}</td></tr>' for name,value in zip(validation['drive_order'],best['normalized_drive']))
    gentle_section='' if gentle is None else f'''<h2>작은 접촉력 후보와 비교</h2>
<p>최고 점수 후보의 평균 접촉력은 {best['force_mean_n']:.5f}N이다. 검증 후보 중 평균 5N 이하로 제한해 고르면 점수 {gentle['score_mean_last_second']:.6f}, 평균 접촉력 {gentle['force_mean_n']:.5f}N인 자세도 있다. 이는 보상식에 힘 제한을 추가해 별도로 최적화한 결과가 아니라 기존 검증 후보의 보조 비교다.</p>
<div class="photos"><img src="gentle_high.png"><img src="gentle_side.png"></div><video src="gentle_approach_and_contact.mp4" controls></video>'''
    runs=''.join(f'<tr><td>{r["restart"]}</td><td>{r["evaluations"]}</td><td>{r["best"]["score"]:.6f}</td><td>{r["best"]["feasible"]}</td></tr>' for r in search['runs'])
    html=f'''<!doctype html><html lang="ko"><meta charset="utf-8"><title>V6 손 자세 CMA-ES 실험</title>
<style>body{{font:16px/1.65 system-ui,sans-serif;max-width:1120px;margin:45px auto;padding:0 24px;color:#172638}}h1{{font-size:32px}}h2{{margin-top:38px}}table{{border-collapse:collapse;width:100%}}th,td{{padding:8px 12px;text-align:left;border-bottom:1px solid #d9e2ec}}.photos{{display:grid;grid-template-columns:1fr 1fr;gap:12px}}img{{max-width:100%;border-radius:7px}}video{{max-width:100%}}.finding{{background:#eaf3fb;padding:20px;border-radius:10px}}code{{font-size:13px}}small{{color:#526478}}</style>
<h1>GoalSpawn-v6 손 자세: 방향 정렬 보상 최대화</h1>
<p class="finding">발견한 높은 보상 자세는 <b>네 손가락을 거의 편 채 실린더 위쪽 테두리에 닿는 자세</b>다. 손가락을 감싸 쥐는 모양을 요구하는 보상은 아니다. 실제 접촉 유지 점수 <b>{best['score_mean_last_second']:.6f}</b> / 이론상 상한 1.0.</p>
<p>기존 학습 환경·보상·등록은 수정하지 않았다. V6 오른손 자산과 native 6개 구동 채널(12개 관절 연동)을 쓰는 별도 실험이다.</p>
<div class="photos"><figure><img src="optimal_high.png"><figcaption>실제 PhysX 재현: 높은 시점</figcaption></figure><figure><img src="optimal_side.png"><figcaption>실제 PhysX 재현: 측면</figcaption></figure><figure><img src="optimal_top.png"><figcaption>위에서 본 자세</figcaption></figure><figure><img src="optimal_back.png"><figcaption>반대쪽 시점</figcaption></figure></div>
<h2>실제 접근과 접촉</h2><video src="approach_and_contact.mp4" controls></video>
<p>물체 옆 16cm에서 3초 동안 접근·손가락 제어 후 2초 유지. 마지막 1초 접촉력 최소 {best['force_min_n']:.5f}N, 평균 {best['force_mean_n']:.5f}N. 실제 접촉 링크: <code>{', '.join(best['contact_bodies'])}</code>. 실린더 위치 변화 {best['target_max_position_change_m']*1000:.6f}mm. 링크 이름만으로 기존 V6 촉각 채널의 활성 여부를 단정하지 않는다.</p>
{gentle_section}
<h2>탐색 조건</h2><p>지름 {2*model.radius*1000:.0f}mm × 높이 {model.height*1000:.0f}mm의 직립 실린더. XYZ·RPY 6차원 및 정규화 손가락 6차원, 총 12차원. CMA-ES {len(search['runs'])}회 초기값, 총 {summary['total_cma_evaluations']:,}회 평가. 실제 hand collision 형상과 바닥·비인접 손가락 OBB 제약을 적용했다. 전역 최적이라는 수학적 증명은 없다.</p>
<p>보상은 손끝 5개를 뺀 12개 패드의 exp[−2.36655(1−cos θ)] 평균이다. 패드 local +Z와 패드→물체 중심 방향의 각도를 사용한다. 거리·접촉 게이트를 보상식에 섞지 않았다. 접촉은 최종 후보의 별도 실행 조건이다.</p>
<table><tr><th>시작값</th><th>평가 수</th><th>최저 비용 후보의 raw 점수</th><th>기하 제약 충족</th></tr>{runs}</table>
<p><img src="convergence.png"></p><h2>손가락 명령</h2><p>0=펼침, 1=해당 구동 관절의 URDF 상한.</p><table><tr><th>구동 관절</th><th>정규화 명령</th></tr>{drives}</table>
<p>손 base 위치: {np.round(best['base_position_m'],5).tolist()}m. XYZ Euler 각: {np.round(rpy,2).tolist()}°. 좌표 원점은 실린더 바닥 중심, +Z는 위다.</p>
<h2>패드별 점수</h2><img src="pad_scores.png"><p>손끝 5개(회색)는 평균에서 제외한다. 실제 접촉 유무는 이 점수에 곱하지 않는다.</p>
<h2>8종과 대표 크기 선정</h2><p>기준 XY 기하평균 폭의 종류별 중앙값 및 높이 중앙값에 배율 중앙값 1.2를 적용하면 지름 {dimensions['representative_radius_m']*2000:.2f}mm, 높이 {dimensions['representative_height_m']*1000:.2f}mm다. 이를 90×130mm로 반올림했다. 아래 단위는 mm, 순서는 X×Y×Z.</p>
<table><tr><th>종류</th><th>기준 크기</th><th>0.9배</th><th>1.5배</th></tr>{dimrows}</table>
<h2>해석과 범위</h2><p>실제 접촉을 요구해도, 한 링크만 닿은 상태에서 나머지 패드가 중심을 향하면 높은 점수를 얻는다. 따라서 이 항을 추가하는 것만으로 다중 접촉·감싸기·안정적인 밀기가 최적화된다고 볼 수 없다.</p>
<ul><li>물체를 kinematic으로 고정했다. 일반 질량 물체의 전도 안정성·밀기·당기기 성능은 검증하지 않았다.</li><li>손 base는 자유롭게 제어했다. UR5e 도달성·팔 충돌은 검증하지 않았다.</li><li>원 참고 코드의 표면 triangle centroid 대신 V6의 기존 pad bounds 표면 중심을 사용했다. 보상식·정렬 방향·12개 선택은 유지했다.</li><li>손 중력은 끄고 native PD와 속도·토크 제한을 사용했다. 환경 자체는 수정하지 않았다.</li></ul>
<p><a href="summary.json">요약 JSON</a> · <a href="search.json">CMA 전체 결과</a> · <a href="validation.json">물리 검증</a> · <a href="per_pad.csv">패드 CSV</a> · <a href="physical_trace.csv">물리 시계열 CSV</a></p></html>'''
    (output/'report.html').write_text(html,encoding='utf8')
    print(json.dumps(summary,default=lambda x:x.tolist()),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['extract','dimensions','optimize','validate','summarize'])
    parser.add_argument('--output',type=Path,default=DEFAULT_OUTPUT)
    parser.add_argument('--radius',type=float,default=.045)
    parser.add_argument('--object-height',type=float,default=.13)
    parser.add_argument('--restarts',type=int,default=8)
    parser.add_argument('--population',type=int,default=24)
    parser.add_argument('--generations',type=int,default=350)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--candidate-limit',type=int,default=5)
    parser.add_argument('--quick-side',action='store_true',help='Two preload checks and one recording for a fixed-rotation side study.')
    parser.add_argument('--dynamic-heavy-target',action='store_true',help='Support a massive dynamic target with a pose spring, allowing contact impulses against the fixed palm root.')
    # Parse before importing optional USD-core: Isaac Sim supplies its own pxr.
    if any(s in sys.argv for s in ('dimensions','validate')):
        from isaaclab.app import AppLauncher
        AppLauncher.add_app_launcher_args(parser)
    args=parser.parse_args()
    output=args.output.resolve()
    output.mkdir(parents=True,exist_ok=True)
    if args.mode in ('extract','optimize'):
        sys.path.insert(0,str(output/'deps'))
    if args.mode=='extract':
        extract(output)
    elif args.mode=='optimize':
        optimize(args,output)
    elif args.mode=='dimensions':
        dimensions(args,output)
    elif args.mode=='summarize':
        summarize(output)
    else:
        validate(args,output)


if __name__=='__main__':
    main()
