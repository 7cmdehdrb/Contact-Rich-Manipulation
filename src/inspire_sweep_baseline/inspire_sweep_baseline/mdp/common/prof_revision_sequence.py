"""Two central cylinders and fresh initial-view snapshots without physical resets."""
import math
import torch
from isaaclab.utils.math import quat_apply, quat_apply_inverse, quat_mul, quat_conjugate

from .wrench_refactor_layout import CircleResetLayout
from .stabilize_sweep_contact import ContactSamples
from .contact_sweep_clutter_fusion_contacts import object_hand_sensor_name
from .prof_revision_obb_gpu import observe_batch
from ..termination_functions.prof_revision import sequence_goal_dwell


START_XY = ((.035, -.05), (-.035, .05))
GOAL_XY = ((.035, -.15), (-.035, .15))
DIRECTIONS = ('left', 'right')
SEQUENCE_COUNT = len(START_XY)

# Robot is at shelf +X (image bottom). Slots 0/1 clear left/right;
# slot 2 is initially behind them and is pulled toward +X last.
CLEAR_PULL_START_XY = ((.055, -.100), (.055, .100), (-.065, .0))
CLEAR_PULL_GOAL_XY = ((.055, -.220), (-.005, .220), (.065, .0))
CLEAR_PULL_DIRECTIONS = ('front_left', 'front_right', 'pull_forward')
CLUTTER_CLEAR_START_XY = (*CLEAR_PULL_START_XY[:2],
    (-.120, .0), (-.100, -.355), (-.120, .385), (.080, -.410))
CLUTTER_CLEAR_GOAL_XY = CLEAR_PULL_GOAL_XY[:2]
CLUTTER_CLEAR_DIRECTIONS = CLEAR_PULL_DIRECTIONS[:2]
TRAINING_CLEAR_START_XY = ((.065,-.100),(.065,.100),*CLUTTER_CLEAR_START_XY[2:])
TRAINING_CLEAR_GOAL_XY = ((.065,-.184),(.023,.184))


class TwoCylinderLayout(CircleResetLayout):
    """Same 17-body pool, two active cylinders in the shelf's central patch."""

    def sample(self, ids, generator, **command_params):
        n = len(ids)
        local = self.bounds.new_zeros(n, 17, 3)
        local[..., 2] = 50.+2.*torch.arange(17, device=local.device)
        local[:, :SEQUENCE_COUNT, :2] = local.new_tensor(START_XY)
        local[:, :SEQUENCE_COUNT, 2] = self.spawn_z[ids, :SEQUENCE_COUNT]
        yaw = self.bounds.new_zeros(n, 17)
        yaw[:, :SEQUENCE_COUNT] = -math.pi/2
        active = torch.zeros(n, 17, device=local.device, dtype=torch.bool)
        active[:, :SEQUENCE_COUNT] = True
        # Bound-box separation and wall reserve, including each cooked scale.
        half = (self.bounds[ids, :SEQUENCE_COUNT, 1, :2]-self.bounds[ids, :SEQUENCE_COUNT, 0, :2]).flip(-1)/2
        centers = local[:, :SEQUENCE_COUNT, :2]
        for a,b in ((0,1),):
            separated = ((centers[:,a]-centers[:,b]).abs() > half[:,a]+half[:,b]+.01).any(-1)
            if not bool(separated.all()):
                raise ValueError('Two-cylinder central layout overlaps actual cooked bounds')
        goals = local.new_tensor(GOAL_XY)
        if not bool((goals.abs()+half+.02 < goals.new_tensor([.2,.5])).all()):
            raise ValueError('Sequence goal lacks shelf clearance')
        delta = local.new_tensor(GOAL_XY[0])-local.new_tensor(START_XY[0])
        return local, yaw, active, delta.expand(n,-1).clone(), torch.full((n,),SEQUENCE_COUNT-1,device=local.device,dtype=torch.long)


class ClearAndPullLayout(CircleResetLayout):
    """Three cylinders in the reset's central workspace: clear two, pull the rear."""

    start_xy = CLEAR_PULL_START_XY
    goal_xy = CLEAR_PULL_GOAL_XY

    def sample(self, ids, generator, **command_params):
        n, count = len(ids), len(self.start_xy)
        local = self.bounds.new_zeros(n, 17, 3)
        local[..., 2] = 50.+2.*torch.arange(17, device=local.device)
        local[:, :count, :2] = local.new_tensor(self.start_xy)
        local[:, :count, 2] = self.spawn_z[ids, :count]
        yaw = self.bounds.new_zeros(n, 17)
        yaw[:, :count] = -math.pi/2
        active = torch.zeros(n, 17, device=local.device, dtype=torch.bool)
        active[:, :count] = True
        bounds = self.bounds[ids, :count]
        # Exact root-relative bounds under the fixed -pi/2 yaw (not a disk approximation).
        low = torch.stack((bounds[..., 0, 1], -bounds[..., 1, 0]), -1)
        high = torch.stack((bounds[..., 1, 1], -bounds[..., 0, 0]), -1)
        centers = local[:, :count, :2]
        shelf = centers.new_tensor([.2, .5])
        if not bool(((centers+low >= -shelf+.02) & (centers+high <= shelf-.02)).all()):
            raise ValueError('Clear-and-pull start lacks shelf clearance')
        for a in range(count):
            for b in range(a+1, count):
                separated = ((centers[:,a]+high[:,a]+.01 <= centers[:,b]+low[:,b]) |
                             (centers[:,b]+high[:,b]+.01 <= centers[:,a]+low[:,a])).any(-1)
                if not bool(separated.all()):
                    raise ValueError('Clear-and-pull cylinders overlap actual cooked bounds')
        goals = local.new_tensor(self.goal_xy)
        if not bool(((goals+low[:,:len(goals)] >= -shelf+.02) &
                     (goals+high[:,:len(goals)] <= shelf-.02)).all()):
            raise ValueError('Clear-and-pull goal lacks shelf clearance')
        delta = goals[0]-local.new_tensor(self.start_xy[0])
        return local, yaw, active, delta.expand(n,-1).clone(), torch.full(
            (n,),count-1,device=local.device,dtype=torch.long)


class ClutterClearLayout(ClearAndPullLayout):
    """Two targets plus four background cylinders, with both push corridors reserved."""

    start_xy = CLUTTER_CLEAR_START_XY
    goal_xy = CLUTTER_CLEAR_GOAL_XY
    hand_margin_m = .08

    def sample(self, ids, generator, **command_params):
        from .prof_revision_layout import ProfRevisionWideLayout
        result = super().sample(ids, generator, **command_params)
        local = result[0]
        # These upright cylinders use true radial extents rather than box diagonals.
        radii = self.bounds[ids, :len(self.start_xy), :, :2].abs().amax(dim=(-1,-2))
        obstacle_points = local.new_tensor(self.start_xy[2:])
        margins = []
        for stage, goal in enumerate(self.goal_xy):
            distance = ProfRevisionWideLayout.approach_and_lane_distance(
                obstacle_points, local[:,stage,:2], local.new_tensor(goal).expand(len(ids),-1))
            margin = distance-radii[:,stage,None]-radii[:,2:]-.01-self.hand_margin_m
            margins.append(margin)
            if bool((margin < 0).any()):
                raise ValueError('Clutter obstacle intrudes into reserved sweep/approach space')
        self.reserved_margin_m = torch.stack(margins,1)
        return result


class TrainingClutterClearLayout(ClutterClearLayout):
    """Short calls, with 1cm more front clearance for the trained larger bodies."""

    start_xy = TRAINING_CLEAR_START_XY
    goal_xy = TRAINING_CLEAR_GOAL_XY


class SequenceContactSamples(ContactSamples):
    """Switch the reporting sensor and COM to the same physical target body."""

    def select_target(self, env, index):
        name = env.scene['object_collection'].object_names[index]
        self.view = env.scene[object_hand_sensor_name(name)].contact_physx_view
        if self.view.sensor_count != env.num_envs or self.view.filter_count < 1:
            raise RuntimeError('Invalid sequence target contact view')

    def capture(self, env):
        super().capture(env, target_index=env.sequence_stage)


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
        raise RuntimeError(f'Current sequence target is not observable: stage={index+1}, status={status.tolist()}')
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


def configure_sequence(cfg):
    """Demonstration-only overrides on the loaded IK-v1 config; no Gym registration."""
    if cfg.scene.num_envs != 1:
        raise ValueError('Sequence requires one environment')
    from isaaclab.managers import TerminationTermCfg
    cfg.terminations.success = TerminationTermCfg(
        func=sequence_goal_dwell, params={'radius': .03, 'hold_seconds': 3.}, time_out=True)
    cfg.events.object_geometry.params['layout_class'] = TwoCylinderLayout
    objects = cfg.scene.object_collection.rigid_objects
    for name in list(objects)[:SEQUENCE_COUNT]:
        objects[name].spawn.kind_override = 'cylinder'
    return cfg


def configure_clear_and_pull(cfg):
    """Instance-only Hard-IK demo overrides; no training task is registered/modified."""
    if cfg.scene.num_envs != 1:
        raise ValueError('Sequence requires one environment')
    from isaaclab.managers import TerminationTermCfg
    from ..event_functions.wrench_refactor_relative_ik_test import initialize_fast_geometry
    cfg.terminations.success = TerminationTermCfg(
        func=sequence_goal_dwell,
        params={'radius': .03, 'hold_seconds': 2., 'inclusive': True}, time_out=True)
    cfg.events.object_geometry.func = initialize_fast_geometry
    cfg.events.object_geometry.params = {'layout_class': ClearAndPullLayout}
    # The user supplies a fixed scene; retain hand IK/orientation/finger checks,
    # while preventing the training sampler from resampling targets/obstacles.
    cfg.events.object_spawn.params['ik_params'].update(
        coupled_hand_spawn=False, initial_x_bounds=(.20, .30), front_y_bounds=(-.04, .04))
    objects = cfg.scene.object_collection.rigid_objects
    for name in list(objects)[:len(CLEAR_PULL_START_XY)]:
        objects[name].spawn.kind_override = 'cylinder'
    return cfg


def configure_clutter_clear(cfg):
    cfg = configure_clear_and_pull(cfg)
    cfg.events.object_geometry.params['layout_class'] = ClutterClearLayout
    for name in list(cfg.scene.object_collection.rigid_objects)[:len(CLUTTER_CLEAR_START_XY)]:
        cfg.scene.object_collection.rigid_objects[name].spawn.kind_override = 'cylinder'
    return cfg


def configure_training_clutter_clear(cfg):
    """Keep the supplied child physics/observations; override only the fixed demo."""
    cfg = configure_clutter_clear(cfg)
    cfg.events.object_geometry.params['layout_class'] = TrainingClutterClearLayout
    cfg.events.object_spawn.params['ik_params'].update(
        initial_x_bounds=(.28,.30),front_y_bounds=(.0,.08))
    for start,goal in zip(TRAINING_CLEAR_START_XY,TRAINING_CLEAR_GOAL_XY):
        distance = math.dist(start,goal)
        params = cfg.events.object_spawn.params
        if not params['min_goal_distance'] <= distance <= params['max_goal_distance']:
            raise ValueError('Fixed demonstration goal is outside the training distance range')
    return cfg
