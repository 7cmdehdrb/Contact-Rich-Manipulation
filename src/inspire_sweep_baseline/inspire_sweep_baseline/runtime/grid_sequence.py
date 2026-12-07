"""Grid demonstration runtime. No task registrations or training settings are changed.

The continuous target/perception transition follows the existing two-object
recording implementation, generalized to explicit target slots and 1..5 stages.
"""
import math
import torch
from isaaclab.utils.math import quat_apply,quat_apply_inverse,quat_mul,quat_conjugate
from inspire_sweep_baseline.runtime.prof_final import ProfFinalGoalSpawnV5Env
from inspire_sweep_baseline.mdp.common.prof_revision_geometry import update_geometry
from inspire_sweep_baseline.mdp.common.wrench_refactor_layout import CircleResetLayout
from inspire_sweep_baseline.mdp.common.prof_final_spawn_observer import observe_goal_spawn_batch as observe_batch
from inspire_sweep_baseline.mdp.observation_functions.prof_final import cache_perceived_obbs
from ..mdp.common.grid_sequence_plan import SwitchClock,goal_xy,training_grid_bounds


class TargetNotObservableError(RuntimeError):
    """The next policy call has no valid initial target observation."""


def rotated_bounds(bounds,yaw):
    # Exact XY AABB from all four corners of the cooked local bounds.
    x=torch.stack((bounds[...,0,0],bounds[...,0,0],bounds[...,1,0],bounds[...,1,0]),-1)
    y=torch.stack((bounds[...,0,1],bounds[...,1,1],bounds[...,0,1],bounds[...,1,1]),-1)
    c,s=yaw.cos()[...,None],yaw.sin()[...,None]
    points=torch.stack((c*x-s*y,s*x+c*y),-1)
    return points.amin(-2),points.amax(-2)


def check_shelf(low,high,centers,label):
    shelf=centers.new_tensor([.2,.5])
    if not bool(((centers+low >= -shelf+.02)&(centers+high <= shelf-.02)).all()):
        raise ValueError(f'{label}: cooked object footprint lacks 2cm shelf clearance')


def validate_live_goal(env,slot,xy):
    g=env.plan['grid']
    if not g['x_min'] <= xy[0] <= g['x_max'] or not g['y_min'] <= xy[1] <= g['y_max']:
        raise ValueError('Actual stage direction goal leaves configured grid')
    data=env.scene['object_collection'].data
    q=quat_mul(quat_conjugate(env.scene['shelf'].data.root_quat_w),data.object_link_quat_w[:,slot])
    w,x,y,z=q.unbind(-1);yaw=torch.atan2(2*(w*z+x*y),1-2*(y*y+z*z))
    low,high=rotated_bounds(env._revision_bounds_t[:,slot],yaw)
    check_shelf(low-env.cfg.target_workspace_inset_m,high+env.cfg.target_workspace_inset_m,
                low.new_tensor([xy]),'Live training goal')
    current=quat_apply_inverse(env.scene['shelf'].data.root_quat_w,
        data.object_link_pos_w[:,slot]-env.scene['shelf'].data.root_pos_w)[0,:2]
    distance=math.dist(current.tolist(),xy)
    params=env.cfg.events.object_spawn.params
    if not params['min_goal_distance']-1e-6 <= distance <= params['max_goal_distance']+1e-6:
        raise ValueError(f'Live stage distance {distance:.4f}m is outside the training distance range')


def switch_condition(env):
    slot=env.sequence_slots[env.sequence_stage]
    goal=env.command_manager.get_command('target_goal_pos')
    distance=float((env._obb_live_pos_w[0,:2]-goal[0,:2]).norm())
    data=env.scene['object_collection'].data
    linear=float(data.object_lin_vel_w[0,slot].norm());angular=float(data.object_ang_vel_w[0,slot].norm())
    reason=env.clock.update(distance,linear,angular)
    env.sequence_goal_dwell_steps[:]=round(env.clock.entry_elapsed/env.step_dt)
    env.last_trigger_metrics=dict(distance_m=distance,linear_speed_m_s=linear,angular_speed_rad_s=angular,
        goal_entry_elapsed_s=env.clock.entry_elapsed,stationary_s=env.clock.still_steps*env.step_dt,
        stage_time_s=env.clock.steps*env.step_dt)
    return torch.tensor([reason is not None],device=env.device)


def configure_demo(cfg,plan):
    from isaaclab.managers import TerminationTermCfg
    from inspire_sweep_baseline.mdp.event_functions.wrench_refactor_relative_ik_test import initialize_fast_geometry
    from inspire_sweep_baseline.mdp.event_functions.prof_final import reset_scene
    class GridLayout(CircleResetLayout):
        last_retries=0
        def sample(self,ids,generator,**params):
            count=len(plan['objects']);n=len(ids)
            plan['training_workspace']=training_grid_bounds(plan,self.bounds[ids[0],:count].tolist(),
                edge_clearance=cfg.events.object_spawn.params['edge_clearance'],workspace_inset=cfg.target_workspace_inset_m)
            local=self.bounds.new_zeros(n,17,3)
            local[...,2]=50.+2.*torch.arange(17,device=local.device)
            local[:,:count,:2]=local.new_tensor([o['xy'] for o in plan['objects']])
            local[:,:count,2]=self.spawn_z[ids,:count]
            yaw=self.bounds.new_zeros(n,17)
            yaw[:,:count]=yaw.new_tensor([math.radians(o['yaw_deg']) for o in plan['objects']])
            low,high=rotated_bounds(self.bounds[ids,:count],yaw[:,:count])
            centers=local[:,:count,:2]
            check_shelf(low,high,centers,'Spawn')
            for a in range(count):
                for b in range(a+1,count):
                    separated=((centers[:,a]+high[:,a]+.01<=centers[:,b]+low[:,b])|
                               (centers[:,b]+high[:,b]+.01<=centers[:,a]+low[:,a])).any(-1)
                    if not bool(separated.all()):
                        raise ValueError(f"Cooked spawn footprints overlap: {plan['objects'][a]['id']}, {plan['objects'][b]['id']}; increase spacing or reduce scale")
            for stage in plan['stages']:
                slot=stage['slot']
                check_shelf(low[:,slot],high[:,slot],low.new_tensor([stage['preview_goal_xy']]),'Planned goal')
            active=torch.zeros(n,17,device=local.device,dtype=torch.bool);active[:,:count]=True
            delta=local.new_tensor(plan['stages'][0]['preview_goal_xy'])-local[:,0,:2]
            return local,yaw,active,delta,torch.full((n,),count-1,device=local.device,dtype=torch.long)
    cfg.grid_sequence_plan=plan
    cfg.events.object_geometry.func=initialize_fast_geometry
    cfg.events.object_geometry.params={'layout_class':GridLayout}
    cfg.events.object_spawn.func=reset_scene
    cfg.events.object_spawn.params.pop('scene_sampler',None)
    cfg.events.object_spawn.params.pop('retry_occluded_target',None)
    cfg.events.object_spawn.params['ik_params'].update(coupled_hand_spawn=False,
        initial_x_bounds=(.28,.30),front_y_bounds=(.0,.08))
    cfg.events.object_spawn.params['ik_params'].update(plan.get('hand_start',{}))
    for asset,obj in zip(cfg.scene.object_collection.rigid_objects.values(),plan['objects']):
        asset.spawn.kind_override=None if obj['kind']=='random' else obj['kind']
        asset.spawn.scale_range=tuple(obj['scale'])
    cfg.terminations.success=TerminationTermCfg(func=switch_condition,time_out=True)
    cfg.episode_length_s=plan['transition']['timeout_s']
    return cfg

def refresh_sequence_snapshot(env, index):
    """Re-observe current poses, in unchanged frontal-visibility coordinates.

    Only boxes are reordered for the observer's slot-zero API. Physical bodies,
    active masks and simulation poses are never reordered or written here.
    """
    if env.num_envs != 1:
        raise ValueError('Continuous demonstration supports exactly one scene')
    data = env.scene['object_collection'].data
    shelf = env.scene['shelf'].data
    order = torch.tensor([index]+[i for i in range(17) if i != index],device=env.device)
    q = shelf.root_quat_w[:,None].expand(-1,17,-1)
    local = quat_apply_inverse(q, data.object_link_pos_w-shelf.root_pos_w[:,None])
    relative = quat_mul(quat_conjugate(q),data.object_link_quat_w)
    w,x,y,z = relative.unbind(-1)
    yaw = torch.atan2(2*(w*z+x*y),1-2*(y*y+z*z))
    bounds = env._revision_bounds_t
    centers = local+quat_apply(relative,bounds.mean(-2))
    boxes = torch.cat((centers,bounds[...,1,:]-bounds[...,0,:],yaw[...,None]),-1)
    target,obstacles,valid,sources,status = observe_batch(
        boxes[:,order],env._active_object_mask[:,order],env.cfg.obb_minimum_width,env.cfg.obb_minimum_ratio)
    if bool((status != 0).any()):
        raise TargetNotObservableError(f'Target slot {index} is not observable: status={status.tolist()}')
    def world(boxes):
        count = boxes.shape[1] if boxes.ndim == 3 else None
        quat = shelf.root_quat_w[:,None].expand(-1,count,-1) if count else shelf.root_quat_w
        pos = shelf.root_pos_w[:,None] if count else shelf.root_pos_w
        rotation = torch.zeros_like(boxes[...,:4])
        rotation[...,0],rotation[...,3] = (boxes[...,6]/2).cos(),(boxes[...,6]/2).sin()
        return pos+quat_apply(quat,boxes[...,:3]),quat_mul(quat,rotation)
    tp,tq = world(target)
    op,oq = world(obstacles)
    env._obb_target_pos_w.copy_(tp)
    env._obb_target_quat_w.copy_(tq)
    env._obb_target_size.copy_(target[:,3:6])
    env._obb_obstacle_pos_w.copy_(op)
    env._obb_obstacle_quat_w.copy_(oq)
    env._obb_obstacle_size.copy_(obstacles[...,3:6])
    env._obb_valid.copy_(valid)
    env._obb_sources.copy_(torch.where(valid,order[sources.clamp_min(0)],-1))
    inverse = quat_conjugate(data.object_link_quat_w[:,index])
    env._obb_target_local_pos.copy_(quat_apply(inverse,tp-data.object_link_pos_w[:,index]))
    env._obb_target_local_quat.copy_(quat_mul(inverse,tq))

class GridSequenceEnv(ProfFinalGoalSpawnV5Env):
    """Play-only left/right sequence; dwell/timeout switches observations, never poses."""

    def __init__(self, cfg, render_mode=None, **kwargs):
        if cfg.scene.num_envs != 1:
            raise ValueError('Sequence playback requires exactly one environment')
        self.plan = cfg.grid_sequence_plan
        self.sequence_goal_xy = [s["preview_goal_xy"] for s in self.plan["stages"]]
        self.sequence_slots = [s["slot"] for s in self.plan["stages"]]
        self.sequence_directions = [s.get("direction", "absolute_goal") for s in self.plan["stages"]]
        self.sequence_count = len(self.sequence_goal_xy)
        self.sequence_object_count = len(self.plan["objects"])
        self.sequence_stop_on_timeout = getattr(self, 'sequence_stop_on_timeout', False)
        self.sequence_stage = 0
        self.sequence_records = []
        self.sequence_transitions = []
        self.sequence_finished = False
        self.sequence_failed = False
        self.sequence_stop_reason = None
        self.blocked_stage = None
        self._sequence_initializing = True
        self._sequence_ready = False
        self.sequence_physical_resets = 0
        self.sequence_goal_dwell_steps = torch.zeros(1, dtype=torch.long, device=cfg.sim.device)
        self.clock=SwitchClock(cfg.sim.dt*cfg.decimation,self.plan["transition"])
        self.sequence_perception_snapshots=[]
        self.last_trigger_metrics={}
        super().__init__(cfg, render_mode=render_mode, **kwargs)
        from inspire_sweep_baseline.mdp.common.prof_revision_sequence import SequenceContactSamples
        self._stabilize_contacts = SequenceContactSamples(self)
        self._sequence_initializing = False

    def reset(self, seed=None, env_ids=None, options=None):
        self._sequence_initializing = True
        try:
            return super().reset(seed=seed, env_ids=env_ids, options=options)
        finally:
            self._sequence_initializing = False

    def _update_geometry(self, ids=None):
        update_geometry(self, ids, target_index=self.sequence_slots[self.sequence_stage])

    def _target_linear_speed(self, data):
        return data.object_lin_vel_w[:, self.sequence_slots[self.sequence_stage]].norm(dim=-1)

    def _physical_snapshot(self):
        """Exact transition audit; these buffers must remain bitwise unchanged."""
        robot = self.scene['robot'].data
        values = dict(joint_pos=robot.joint_pos, joint_vel=robot.joint_vel,
                      robot_root=robot.root_state_w,
                      objects=self.scene['object_collection'].data.object_link_state_w,
                      shelf=self.scene['shelf'].data.root_state_w,
                      action=self.action_manager.action, previous_action=self.action_manager.prev_action)
        for name,term in self.action_manager._terms.items():
            for key,value in vars(term).items():
                if isinstance(value,torch.Tensor):
                    values[f'action_term/{name}/{key}'] = value
            controller = getattr(term,'_osc',getattr(term,'_controller',None))
            if controller is not None:
                for key,value in vars(controller).items():
                    if isinstance(value,torch.Tensor):
                        values[f'controller/{name}/{key}'] = value
        return {key:value.clone() for key,value in values.items()}

    def _refresh_sequence_target(self):
        from isaaclab.utils.math import quat_apply
        stage = self.sequence_stage
        index = self.sequence_slots[stage]
        data = self.scene['object_collection'].data
        command = self.command_manager.get_term('target_goal_pos')
        shelf = self.scene['shelf'].data
        current_local = quat_apply_inverse(shelf.root_quat_w,data.object_link_pos_w[:,index]-shelf.root_pos_w)[0]
        xy = goal_xy(self.plan['stages'][stage], current_local[:2].tolist())
        validate_live_goal(self,index,xy)
        # Observe before committing the role change: a blocked target leaves the
        # current stage's observations/command coherent for its final frame.
        refresh_sequence_snapshot(self,index)
        self.sequence_goal_dwell_steps.zero_()
        self.target_id[:,0] = index
        command.target_init_state_w.copy_(data.object_link_state_w[:,index])
        self.sequence_goal_xy[stage] = xy
        goal_local = data.object_link_pos_w.new_tensor([[*xy,float(self._refactor_spawn_z[0,index])]])
        shelf = self.scene['shelf'].data
        command.pos_command_w.copy_(shelf.root_pos_w+quat_apply(shelf.root_quat_w,goal_local))
        self.sweep_dir.copy_(command.pos_command_w-data.object_link_pos_w[:,index])
        self.target_width[:,0] = self._fast_visibility_radii[:,index]
        self._update_geometry()
        self._stabilize_contacts.select_target(self,index)
        self._stabilize_contacts.reset(torch.tensor([0],device=self.device))
        self._stabilize_state.reset(torch.tensor([0],device=self.device),self._obb_live_pos_w,
            self.command_manager.get_command('target_goal_pos'),
            self.scene['ee_frame'].data.target_pos_w[:,0],self.cfg.reach_near_radius)
        # A new stage's obstacle reference is its actual current scene, not the original layout.
        self._initial_object_positions_w.copy_(data.object_pos_w)
        self.observation_manager.reset(env_ids=torch.tensor([0],device=self.device))
        self.episode_length_buf[:] = 0
        self._metric_sums.zero_()
        self._metric_counts.zero_()
        self._metric_peaks.zero_()
        self._metric_final_distance.zero_()
        self._metric_min_distance.fill_(float('inf'))
        for values in self.reward_manager._episode_sums.values():
            values.zero_()
        # Action/controller and whole-hand/F/T histories deliberately continue.

        self.clock=SwitchClock(self.step_dt,self.plan["transition"])
        self._obstacle_protection.reset(torch.tensor([0],device=self.device))
        p=self.cfg.events.object_spawn.params
        cache_perceived_obbs(self,torch.tensor([0],device=self.device),**{k:p[k] for k in (
            'position_std_m','size_std_fraction','angle_std_deg','support_std_m')})
        self.sequence_perception_snapshots.append(dict(stage=stage+1,target_slot=index,goal_xy=xy,
            clean_target=self._obb_target_pos_w[0].tolist(),
            policy_target=self._perceived_target_pos_w[0].tolist()))

    def _reset_idx(self, env_ids):
        if self._sequence_initializing or not self._sequence_ready:
            self.sequence_stage = 0
            super()._reset_idx(env_ids)
            self.sequence_records.clear()
            self.sequence_transitions.clear()
            self.sequence_finished = self.sequence_failed = False
            self.sequence_physical_resets += 1
            if hasattr(self,'_stabilize_contacts'):
                self._refresh_sequence_target()
                self._sequence_ready = True
            return
        index = self.sequence_stage
        if not self.last_trigger_metrics:
            switch_condition(self)
        failures = [name for name in ('object_fall_or_tilt','shelf_failure','tcp_linear_velocity')
                    if bool(self.termination_manager.get_term(name)[0])]
        goal = self.command_manager.get_command('target_goal_pos')[0,:3].clone()
        target = self._obb_live_pos_w[0].clone()
        distance = float((target[:2]-goal[:2]).norm())
        success = distance <= self.plan["transition"]["radius_m"] and not failures
        record = dict(stage=index+1,target_slot=self.sequence_slots[index],target_name=self.plan["stages"][index]["target"],direction=self.sequence_directions[index],
                      steps=int(self.episode_length_buf[0]),distance_m=distance,
                      success=success,failures=failures,
                      goal_dwell_seconds=int(self.sequence_goal_dwell_steps[0])*self.step_dt,
                      completion_reason='physical_failure' if failures else (self.clock.reason or 'timeout'),
                      trigger_metrics=self.last_trigger_metrics.copy(),
                      target_position_w=target.tolist(),goal_position_w=goal.tolist(),
                      object_positions_w=self.scene['object_collection'].data.object_link_pos_w[0,:self.sequence_object_count].tolist())
        self.sequence_records.append(record)
        print(f'[Sequence] stage {index+1}: success={record["success"]}, distance={distance*1000:.1f}mm, failures={failures}',flush=True)
        timeout_failed = self.sequence_stop_on_timeout and not success
        if failures or timeout_failed or index == self.sequence_count-1:
            self.sequence_failed = bool(failures) or timeout_failed
            self.sequence_finished = True
            return
        before = self._physical_snapshot()
        self.sequence_stage += 1
        try:
            self._refresh_sequence_target()
        except TargetNotObservableError as exc:
            self.blocked_stage = dict(stage=self.sequence_stage+1,
                target=self.plan['stages'][self.sequence_stage]['target'],error=str(exc))
            self.sequence_stage = index
            self.sequence_finished = True
            self.sequence_stop_reason = 'target_unobservable'
            print('[Sequence] Stopped before next stage: '+str(exc),flush=True)
            return
        after = self._physical_snapshot()
        changed = [name for name in before if not torch.equal(before[name],after[name])]
        if changed:
            raise RuntimeError('Sequence transition changed physical/controller state: '+str(changed))
        self.sequence_transitions.append(dict(from_stage=index+1,to_stage=index+2,
            physics_step_counter=self._sim_step_counter,physical_state_preserved=True,
            checked_buffers=list(before),joint_pos=before['joint_pos'][0].tolist(),
            joint_vel=before['joint_vel'][0].tolist(),objects=before['objects'][0,:self.sequence_object_count].tolist()))

    def step(self, action):
        if self.sequence_finished:
            raise RuntimeError('Sequence finished; refusing further physics steps or automatic reset')
        return super().step(action)
