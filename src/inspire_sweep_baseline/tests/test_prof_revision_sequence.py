"""Role changes must select actual bodies without rewriting scene poses."""
import importlib
import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


@pytest.fixture
def modules(load_mdp):
    prefix = '_baseline_cpu_pkg.mdp.common.'
    return (importlib.import_module(prefix+'prof_revision_sequence'),
            importlib.import_module(prefix+'prof_revision_geometry'))


def test_fixed_central_layout_actual_sizes_and_goals(modules):
    sequence,_ = modules
    bounds = torch.tensor([[-.044,-.044,-.055],[.044,.044,.055]]).expand(2,17,2,3).clone()
    layout = sequence.TwoCylinderLayout(bounds,torch.full((2,17),1.105))
    local,yaw,active,delta,count = layout.sample(torch.tensor([0,1]),None)
    torch.testing.assert_close(local[:,:2,:2],torch.tensor(sequence.START_XY).expand(2,-1,-1))
    assert active.sum(-1).eq(2).all() and active[:,:2].all() and not active[:,2:].any()
    assert count.eq(1).all()
    torch.testing.assert_close(delta,torch.tensor([[0.,-.10],[0.,-.10]]))
    goals = torch.tensor(sequence.GOAL_XY)
    distance = (goals-torch.tensor(sequence.START_XY)).norm(dim=-1)
    torch.testing.assert_close(distance,torch.full((2,),.10))
    assert goals[:,1].tolist() == pytest.approx([-.15,.15])
    assert local[:,:2,0].abs().max() <= .03501
    assert yaw[:,:2].eq(-torch.pi/2).all()


def test_layout_rejects_overlap_instead_of_parking_required_objects(modules):
    sequence,_ = modules
    bounds = torch.tensor([[-.07,-.07,-.05],[.07,.07,.05]]).expand(1,17,2,3).clone()
    layout = sequence.TwoCylinderLayout(bounds,torch.full((1,17),1.1))
    with pytest.raises(ValueError,match='overlaps'):
        layout.sample(torch.tensor([0]),None)


def test_training_clutter_layout_reserves_corridors_at_maximum_cylinder_scale(modules):
    sequence,_ = modules
    bounds = torch.tensor([[-.06,-.06,-.075],[.06,.06,.075]]).expand(1,17,2,3).clone()
    layout = sequence.TrainingClutterClearLayout(bounds,torch.full((1,17),1.075))
    local,_,active,_,_ = layout.sample(torch.tensor([0]),None)
    assert active.sum() == 6
    assert layout.reserved_margin_m.min() >= 0
    starts = torch.tensor(sequence.TRAINING_CLEAR_START_XY[:2])
    goals = torch.tensor(sequence.TRAINING_CLEAR_GOAL_XY)
    lengths = (goals-starts).norm(dim=-1)
    assert ((lengths >= .05) & (lengths <= .10)).all()
    assert goals[0,1] < starts[0,1] and goals[1,1] > starts[1,1]
    torch.testing.assert_close(local[0,:2,:2],starts)


def test_goal_dwell_requires_uninterrupted_strict_xy_proximity(modules):
    sequence,_ = modules
    goal = torch.zeros(3,3)
    env = SimpleNamespace(step_dt=.02,sequence_goal_dwell_steps=torch.zeros(3,dtype=torch.long),
        command_manager=SimpleNamespace(get_command=lambda name:goal),
        _obb_live_pos_w=torch.tensor([[.029,0.,10.],[.03,0.,0.],[.031,0.,0.]]))
    for _ in range(149):
        assert not sequence.sequence_goal_dwell(env).any()
    assert sequence.sequence_goal_dwell(env).tolist() == [True,False,False]
    env._obb_live_pos_w[0,0] = .03
    assert not sequence.sequence_goal_dwell(env).any()
    assert env.sequence_goal_dwell_steps.tolist() == [0,0,0]
    env._obb_live_pos_w[0,0] = .029
    for _ in range(149):
        assert not sequence.sequence_goal_dwell(env).any()
    assert sequence.sequence_goal_dwell(env)[0]


def test_snapshot_changes_target_role_and_preserves_every_physical_pose(modules,monkeypatch):
    sequence,_ = modules
    # Test role/order wiring independently of the existing CUDA-only observer kernel.
    # The production geometric observer is exercised by the live sequence test.
    def observer(boxes,active,*args):
        n = len(boxes)
        return (boxes[:,0].clone(),boxes[:,1:].clone(),active[:,1:].clone(),
                torch.arange(1,17).expand(n,-1),torch.zeros(n,dtype=torch.int32))
    monkeypatch.setattr(sequence,'observe_batch',observer)
    bounds = torch.tensor([[-.04,-.04,-.05],[.04,.04,.05]]).expand(1,17,2,3).clone()
    local = torch.zeros(1,17,3)
    local[0,:2,:2] = torch.tensor(sequence.START_XY)
    local[:,:,2] = 1.1
    local[0,0,1] = -.12  # First cylinder has already been swept aside.
    shelf_pos = torch.tensor([[-.7,0.,0.]])
    position = local+shelf_pos[:,None]
    quat = torch.tensor([1.,0.,0.,0.]).expand(1,17,4).clone()
    active = torch.zeros(1,17,dtype=torch.bool)
    active[:,:2] = True
    env = SimpleNamespace(num_envs=1,device='cpu',
        cfg=SimpleNamespace(obb_minimum_width=.02,obb_minimum_ratio=.2),
        _revision_bounds_t=bounds,_active_object_mask=active,
        scene={'object_collection':SimpleNamespace(data=SimpleNamespace(object_link_pos_w=position,object_link_quat_w=quat)),
               'shelf':SimpleNamespace(data=SimpleNamespace(root_pos_w=shelf_pos,root_quat_w=torch.tensor([[1.,0.,0.,0.]])))},
        _obb_target_pos_w=torch.zeros(1,3),_obb_target_quat_w=torch.zeros(1,4),_obb_target_size=torch.zeros(1,3),
        _obb_obstacle_pos_w=torch.zeros(1,16,3),_obb_obstacle_quat_w=torch.zeros(1,16,4),
        _obb_obstacle_size=torch.zeros(1,16,3),_obb_valid=torch.zeros(1,16,dtype=torch.bool),
        _obb_sources=torch.full((1,16),-1,dtype=torch.long),
        _obb_target_local_pos=torch.zeros(1,3),_obb_target_local_quat=torch.zeros(1,4))
    original = position.clone()
    sequence.refresh_sequence_snapshot(env,1)
    assert env._obb_target_pos_w[0,0] == pytest.approx(-.7+sequence.START_XY[1][0],abs=1e-6)
    assert env._obb_target_pos_w[0,1] > 0.
    assert not (env._obb_sources[env._obb_valid] == 1).any()
    torch.testing.assert_close(position,original)
    torch.testing.assert_close(active,env._active_object_mask)


def test_contact_capture_passes_physical_target_index(modules,monkeypatch):
    sequence,_ = modules
    selected = []
    monkeypatch.setattr(sequence.ContactSamples,'capture',lambda self,env,target_index=0:selected.append(target_index))
    contact = object.__new__(sequence.SequenceContactSamples)
    env = SimpleNamespace(sequence_stage=1)
    contact.capture(env)
    assert selected == [1]


def test_clear_and_pull_layout_has_three_bodies_and_three_ordered_goals(modules):
    sequence,_ = modules
    bounds = torch.tensor([[-.044,-.044,-.055],[.044,.044,.055]]).expand(2,17,2,3).clone()
    layout = sequence.ClearAndPullLayout(bounds,torch.full((2,17),1.105))
    local,yaw,active,delta,count = layout.sample(torch.tensor([0,1]),None)
    assert active.sum(-1).eq(3).all() and not active[:,3:].any() and count.eq(2).all()
    torch.testing.assert_close(local[:,:3,:2],torch.tensor(sequence.CLEAR_PULL_START_XY).expand(2,-1,-1))
    goals = torch.tensor(sequence.CLEAR_PULL_GOAL_XY)
    starts = torch.tensor(sequence.CLEAR_PULL_START_XY[:3])
    assert (goals[0]-starts[0])[1] < 0 and (goals[1]-starts[1])[1] > 0
    assert (goals[2]-starts[2])[0] > 0 and goals[2,1] == starts[2,1]
    assert starts[2,0] < starts[1,0] and starts[1,0] == starts[0,0]
    assert ((goals-starts).norm(dim=-1) > .10).all()
    torch.testing.assert_close(delta,(goals[0]-starts[0]).expand(2,-1))
    assert yaw[:,:3].eq(-torch.pi/2).all()


def test_clear_and_pull_dwell_is_inclusive_two_seconds_and_resets(modules):
    sequence,_ = modules
    env = SimpleNamespace(step_dt=.02,sequence_goal_dwell_steps=torch.zeros(2,dtype=torch.long),
        command_manager=SimpleNamespace(get_command=lambda name:torch.zeros(2,3)),
        _obb_live_pos_w=torch.tensor([[.03,0.,8.],[.0301,0.,0.]]))
    for _ in range(99):
        assert not sequence.sequence_goal_dwell(env,hold_seconds=2.,inclusive=True).any()
    assert sequence.sequence_goal_dwell(env,hold_seconds=2.,inclusive=True).tolist() == [True,False]
    env._obb_live_pos_w[0,0] = .0301
    assert not sequence.sequence_goal_dwell(env,hold_seconds=2.,inclusive=True).any()
    assert env.sequence_goal_dwell_steps.tolist() == [0,0]


def test_clear_and_pull_rejects_oversize_cylinders(modules):
    sequence,_ = modules
    bounds = torch.tensor([[-.075,-.075,-.05],[.075,.075,.05]]).expand(1,17,2,3).clone()
    layout = sequence.ClearAndPullLayout(bounds,torch.full((1,17),1.1))
    with pytest.raises(ValueError,match='overlap'):
        layout.sample(torch.tensor([0]),None)


def test_clutter_clear_retains_push_and_approach_corridors(modules):
    sequence,_ = modules
    bounds = torch.tensor([[-.044,-.044,-.055],[.044,.044,.055]]).expand(2,17,2,3).clone()
    layout = sequence.ClutterClearLayout(bounds,torch.full((2,17),1.105))
    local,_,active,_,requested = layout.sample(torch.tensor([0,1]),None)
    assert active.sum(-1).eq(6).all() and requested.eq(5).all()
    assert len(sequence.CLUTTER_CLEAR_GOAL_XY)==2
    assert sequence.CLUTTER_CLEAR_GOAL_XY==sequence.CLEAR_PULL_GOAL_XY[:2]
    assert layout.reserved_margin_m.min() > .01
    torch.testing.assert_close(local[:,:2,:2],torch.tensor(sequence.CLEAR_PULL_START_XY[:2]).expand(2,-1,-1))
    # A legal non-overlapping cylinder can still obstruct the hand's sweep.
    blocked = sequence.ClutterClearLayout(bounds[:1],torch.full((1,17),1.105))
    blocked.start_xy = (*blocked.start_xy[:2],(-.045, -.20),*blocked.start_xy[3:])
    with pytest.raises(ValueError,match='reserved sweep/approach'):
        blocked.sample(torch.tensor([0]),None)


@pytest.mark.parametrize('success,physical_failure,stop_on_timeout,expected_stage,reason',[
    (False,False,True,0,'timeout'),
    (True,True,True,0,'physical_failure'),
    (False,False,False,1,'timeout'),
    (True,False,True,1,'goal_dwell'),
])
def test_sequence_transition_stops_on_timeout_and_prioritizes_physical_failure(
        success,physical_failure,stop_on_timeout,expected_stage,reason):
    # Run the production lifecycle with deterministic state buffers, without Sim startup.
    path = Path(__file__).parents[1]/'inspire_sweep_baseline/runtime/prof_revision.py'
    node = next(n for n in ast.parse(path.read_text(encoding='utf-8')).body
                if isinstance(n,ast.ClassDef) and n.name=='ProfRevisionSequenceEnv')
    scope = dict(torch=torch,ProfRevisionV0_3_2Env=object)
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(path),'exec'),scope)
    cls = scope['ProfRevisionSequenceEnv']
    env = object.__new__(cls)
    env._sequence_initializing,env._sequence_ready = False,True
    env.sequence_stage,env.sequence_count,env.sequence_object_count = 0,3,5
    env.sequence_stop_on_timeout = stop_on_timeout
    env.sequence_directions = ('right','left','pull')
    env.sequence_records,env.sequence_transitions = [],[]
    env.sequence_failed,env.sequence_finished = False,False
    env.sequence_goal_dwell_steps = torch.tensor([100 if success else 0])
    env.episode_length_buf,env.step_dt,env._sim_step_counter = torch.tensor([1500]),.02,3000
    env._obb_live_pos_w = torch.zeros(1,3)
    env.command_manager = SimpleNamespace(get_command=lambda name:torch.tensor([[.1,0.,0.]]))
    env.termination_manager = SimpleNamespace(get_term=lambda name:torch.tensor([
        success if name=='success' else physical_failure if name=='tcp_linear_velocity' else False]))
    env.scene = {'object_collection':SimpleNamespace(data=SimpleNamespace(object_link_pos_w=torch.zeros(1,5,3)))}
    buffers = dict(joint_pos=torch.zeros(1,18),joint_vel=torch.zeros(1,18),objects=torch.zeros(1,17,13))
    env._physical_snapshot = lambda:{key:value.clone() for key,value in buffers.items()}
    env._refresh_sequence_target = lambda:env.sequence_goal_dwell_steps.zero_()
    env._reset_idx(torch.tensor([0]))
    assert env.sequence_stage == expected_stage
    assert env.sequence_records[0]['completion_reason'] == reason
    assert env.sequence_records[0]['success'] == (success and not physical_failure)
    assert env.sequence_finished == (expected_stage==0)
    assert len(env.sequence_transitions) == expected_stage
