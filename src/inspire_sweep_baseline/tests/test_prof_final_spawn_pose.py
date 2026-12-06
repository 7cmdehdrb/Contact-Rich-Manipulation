"""Coordinate and reference-posture contracts for goal-conditioned resets."""

import importlib
import math
from types import SimpleNamespace

import pytest
import torch


@pytest.fixture
def pose(load_mdp):
    return importlib.import_module('_baseline_cpu_pkg.mdp.common.prof_final_spawn_pose')


def test_hand_domain_full_vector_pull_boundary_and_shelf_inset(pose):
    start = torch.zeros(5, 2)
    # Pull boundary, immediately outside it, Push, diagonal Right, degenerate.
    angles = torch.tensor([15., 15.1, 180., 60., 0.])*math.pi/180
    goal = .1*torch.stack((angles.cos(), angles.sin()), -1)
    goal[-1] = 0.
    points = torch.tensor([[[.1, .1], [-.1, -.1], [.19, 0.]]]).expand(5, -1, -1)
    assert pose.hand_domain_mask(points, start, goal).tolist() == [
        [True, True, False], [False, True, False], [True, False, False],
        [False, True, False], [False, False, False]]


def test_reference_fingertips_and_palm_are_shelf_aligned(pose, tensor_math):
    # Use arbitrary, distinct hand mounting, base and shelf orientations.
    make = lambda r, p, y: tensor_math.quat_from_euler_xyz(
        torch.tensor([r]), torch.tensor([p]), torch.tensor([y]))
    hand_in_eef = make(.37, -.91, .66)[0]
    base, shelf = make(-.2, .11, .4), make(.1, -.13, -.27)
    reference = pose.front_reference_quaternion(hand_in_eef, base, shelf)
    hand_world = tensor_math.quat_mul(tensor_math.quat_mul(base, reference), hand_in_eef[None])
    for axis, expected in ((torch.tensor([[1., 0., 0.]]), torch.tensor([[-1., 0., 0.]])),
                           (torch.tensor([[0., 0., 1.]]), torch.tensor([[0., -1., 0.]]))):
        torch.testing.assert_close(tensor_math.quat_apply(hand_world, axis),
                                   tensor_math.quat_apply(shelf, expected), rtol=1e-5, atol=1e-6)


def test_exterior_reference_band_still_obeys_goal_halfplane(pose):
    params = dict(front_clearance=(.08, .10), lateral_offset=(.10, .18))
    target = torch.zeros(3, 2)
    # Pull, Push and lateral +Y goal. Exterior starts use opposite Y side.
    goal = torch.tensor([[.1, 0.], [-.1, 0.], [0., .1]])
    points = torch.tensor([[[.28, .10], [.30, .18], [.31, .14], [.29, -.14]],
                           [[.28, .10], [.30, .18], [.31, .14], [.29, -.14]],
                           [[.28, -.10], [.30, -.18], [.31, -.14], [.29, .14]]])
    valid = pose.hand_domain_mask(points, target, goal, outside=True, params=params)
    assert valid.tolist() == [[True, True, False, False]]*3
    assert not pose.hand_domain_mask(points, target, goal).any()
    # Diagonal +X/+Y can put an exterior point on the goal side: still reject.
    goal[:] = torch.tensor([.08, .04])
    points[:] = torch.tensor([.29, -.14])
    assert not pose.hand_domain_mask(points, target, goal, outside=True, params=params).any()


def test_halfplane_uses_real_bbox_center(pose):
    env = type('Env', (), {})()
    env._revision_bounds_t = torch.tensor([[[[.01, -.02, -.05], [.05, .04, .05]]]])
    center, half, offset = pose._target_boxes(env, torch.tensor([0]), torch.tensor([[.03, .1, 1.]]))
    torch.testing.assert_close(center, torch.tensor([[.04, .07, 1.]]))
    torch.testing.assert_close(half, torch.tensor([[.03, .02, .05]]))
    torch.testing.assert_close(offset, torch.tensor([[.01, -.03]]))


def test_fresh_batch_routes_allowed_points_and_preserves_shapes(pose, monkeypatch):
    class IK:
        chain = None

        def solve(self, desired, quat, initial, limits):
            self.desired = desired.clone()
            n = len(desired)
            return initial.clone(), torch.ones(n, dtype=torch.bool), torch.zeros(n), torch.zeros(n)

    class Hand:
        hand_ids = list(range(6, 12))
        hand_in_eef = torch.tensor([1., 0., 0., 0.])

        def sample(self, default_quat, base_quat, shelf_quat, generator, params):
            n = len(default_quat)
            return (default_quat, torch.zeros(n, 6), torch.zeros(n, 6), torch.zeros(n, 3),
                    torch.ones(n, dtype=torch.bool), torch.ones(n, dtype=torch.bool))

    class Model:
        def boxes(self, joints, base_pos, rotation):
            return torch.zeros(len(joints), 2, 3), torch.ones(len(joints), 2, 3)

    n = 2
    bounds = torch.zeros(n, 17, 2, 3)
    bounds[..., 0, :] = -.02
    bounds[..., 1, :] = .02
    env = SimpleNamespace(cfg=SimpleNamespace(), _goal_spawn_floor_z=1.05,
        _goal_spawn_open_hand_corners_eef=torch.tensor([[-.03, -.04, -.02], [.03, .04, .02]]),
        _initial_pose_collision=Model(), _initial_hand_randomizer=Hand(),
        _initial_pose_rng=torch.Generator().manual_seed(19), _revision_bounds_t=bounds,
        _fast_initial=torch.zeros(n, 6), _fast_limits=torch.tensor([-3., 3.]).expand(n, 6, 2),
        _goal_reset_arm_ids=list(range(6)), _fast_ik=IK(),
        scene={'robot': SimpleNamespace(data=SimpleNamespace(default_joint_pos=torch.zeros(n, 12)))})
    monkeypatch.setattr(pose, 'initial_pose_quality', lambda chain, angles, limits, **kwargs:
        (torch.ones(len(angles), dtype=torch.bool), torch.ones(len(angles)), torch.ones(len(angles))))
    target = torch.tensor([[0., 0., 1.], [0., 0., 1.]])
    goal = torch.tensor([[0., .1], [0., -.1]])
    origin = torch.zeros(n, 3)
    identity = torch.tensor([[1., 0., 0., 0.]]).expand(n, -1)
    result = pose._fresh_proposals(env, torch.arange(n), target, goal, target,
        origin, identity, origin, identity, {'height_jitter': .02, 'max_initial_condition': 80.}, .02)
    assert result['pose'].shape == (n, 8, 3)
    assert result['collision_low'].shape == (n, 8, 2, 3)
    assert result['complete'].all()
    assert pose.hand_domain_mask(result['pose'][..., :2], target[:, :2], goal).all()
    torch.testing.assert_close(env._fast_ik.desired, result['pose'].flatten(0, 1))


def test_hand_bottom_stays_near_floor_after_each_random_rotation(pose, tensor_math):
    corners = torch.tensor([[x, y, z] for x in (-.08, .09) for y in (-.06, .04) for z in (-.02, .03)])
    rpy = torch.tensor([[0., 0., 0.], [.16, -.08, .25], [-.13, .07, -.2]])
    rotation = tensor_math.quat_from_euler_xyz(*rpy.unbind(-1))
    gap = torch.tensor([.01, .015, .02])
    height = pose.floor_aligned_eef_height(corners, rotation, 1.05, gap)
    actual = tensor_math.quat_apply(rotation[:, None].expand(-1, len(corners), -1),
                                   corners[None].expand(3, -1, -1))
    torch.testing.assert_close(actual[..., 2].amin(-1)+height-1.05, gap, atol=2e-7, rtol=0.)


def test_inward_hand_is_fully_exterior_after_each_random_rotation(pose, tensor_math):
    # Real inward hands reach ~11-12cm ahead of EEF: the old .28-.30 EEF
    # window cannot satisfy a full-hand X>=.205 exterior criterion.
    corners = torch.tensor([[x, y, z] for x in (-.12, .05) for y in (-.03, .04) for z in (-.04, .03)])
    rpy = torch.tensor([[0., 0., 0.], [.16, -.08, .25], [-.13, .07, -.2]])
    rotation = tensor_math.quat_from_euler_xyz(*rpy.unbind(-1))
    points = tensor_math.quat_apply(rotation[:, None].expand(-1, len(corners), -1),
                                    corners[None].expand(3, -1, -1))
    assert (points[..., 0].amin(-1)+.30 < .205).all()
    gap = torch.tensor([.005, .015, .025])
    x = pose.exterior_eef_x(corners, rotation, gap)
    torch.testing.assert_close(points[..., 0].amin(-1)+x-.2, gap, atol=2e-7, rtol=0.)


def test_shared_pool_rechecks_match_uncached_collision_and_domain(pose):
    model = pose.RobotCollisionModel.__new__(pose.RobotCollisionModel)
    model.hand_boxes = torch.tensor([True, False])
    model.shelf_low = torch.tensor([[-1., -1., -2.]])
    model.shelf_high = torch.tensor([[1., 1., -1.]])
    position = torch.tensor([[.15, -.1, 1.2], [-.15, .1, 1.2]])
    centers = position[:, None].expand(-1, 2, -1).clone()
    centers[:, 1, 2] = 1.3
    values = dict(pose=position, collision_low=centers-.015, collision_high=centers+.015,
                  complete=torch.ones(2, dtype=torch.bool))
    bounds = torch.tensor([[-.025, -.025, -.04], [.025, .025, .04]]).expand(3, 17, -1, -1)
    env = SimpleNamespace(_revision_bounds_t=bounds, _initial_pose_collision=model)
    target = torch.tensor([[0., 0., 1.2], [0., 0., 1.2], [.15, -.1, 1.2]])
    goal = torch.tensor([[0., .1], [0., -.1], [.05, -.1]])
    ids = torch.arange(3)
    expected = pose._eligible(env, ids,
        {key: value[None].expand(3, *value.shape) for key, value in values.items()}, target, goal, .02)
    actual = pose._shared_eligible(env, values, target, goal, ids, .02)
    assert torch.equal(actual, expected)
    assert actual.tolist() == [[True, False], [False, True], [False, False]]


def test_shared_bank_is_robot_only_and_rejects_different_clone_frames(pose, monkeypatch):
    class Model:
        def clear_boxes(self, low, high, *args, **kwargs):
            return torch.ones(len(low), dtype=torch.bool)

    class Chain:
        def forward(self, angles):
            return torch.tensor([[.1, -.1, 1.2]]).expand(len(angles), -1), torch.zeros(len(angles), 4)

    n = 2
    env = SimpleNamespace(_initial_pose_collision=Model(),
        _initial_pose_rng=torch.Generator().manual_seed(19),
        _fast_initial=torch.zeros(n, 6), _fast_limits=torch.tensor([-3., 3.]).expand(n, 6, 2),
        _fast_layout=SimpleNamespace(spawn_z=torch.ones(n, 17)), _fast_ik=SimpleNamespace(chain=Chain()),
        scene={'robot': SimpleNamespace(data=SimpleNamespace(default_joint_pos=torch.zeros(n, 12)))})
    ids = torch.arange(n)
    default = torch.tensor([[0., 0., 1.2]]).expand(n, -1)
    origin = torch.zeros(n, 3)
    identity = torch.tensor([[1., 0., 0., 0.]]).expand(n, -1)
    different = origin.clone()
    different[1, 0] = .01
    with pytest.raises(RuntimeError, match='identical robot/shelf base_pos'):
        pose._shared_frame(env, ids, default, different, identity, origin, identity)

    def proposals(env, index, *args):
        rows, k = len(index), 8
        return dict(pose=torch.zeros(rows, k, 3), angles=torch.zeros(rows, k, 6),
                    collision_low=torch.zeros(rows, k, 2, 3), collision_high=torch.ones(rows, k, 2, 3),
                    complete=torch.ones(rows, k, dtype=torch.bool))
    monkeypatch.setattr(pose, '_fresh_proposals', proposals)
    bank = pose._extend_shared_bank(env, ids, default, origin, identity, origin, identity, {}, .02,
                                    minimum=1, candidates=8)
    assert bank['retained'] == 8
    assert not {'target', 'goal', 'active', 'local', 'yaw', 'requested'} & bank['values'].keys()
    torch.testing.assert_close(bank['values']['pose'], torch.tensor([[.1, -.1, 1.2]]).expand(8, -1))


def test_pull_keeps_collinear_hand_before_goal_without_initial_collision(pose):
    model = pose.RobotCollisionModel.__new__(pose.RobotCollisionModel)
    model.hand_boxes = torch.tensor([True])
    position = torch.tensor([[.1, 0., 1.2], [-.1, 0., 1.2]])
    values = dict(pose=position, collision_low=position[:, None]-.01,
                  collision_high=position[:, None]+.01)
    bounds = torch.tensor([[-.025, -.025, -.04], [.025, .025, .04]]).expand(1, 17, -1, -1)
    env = SimpleNamespace(_revision_bounds_t=bounds, _initial_pose_collision=model)
    target = torch.tensor([[.03, 0., 1.2]])
    pull_goal = torch.tensor([[.13, 0.]])
    # The former future-path veto rejected the first hand even though its
    # current geometry clears the target and its position is inside the shelf.
    assert not model.lane_clear(values['collision_low'][:1], values['collision_high'][:1],
        target[:, :2], pull_goal, torch.tensor([.025*math.sqrt(2)])).item()
    assert pose._shared_eligible(env, values, target, pull_goal, torch.tensor([0]), .02).tolist() == [[True, True]]
    push_goal = torch.tensor([[-.07, 0.]])
    assert pose._shared_eligible(env, values, target, push_goal, torch.tensor([0]), .02).tolist() == [[True, False]]


def test_v2_whole_hand_strip_uses_bounds_not_just_eef_and_ignores_x(pose):
    low=torch.tensor([[[-9., -.43, 1.]], [[9., -.45, 1.]], [[0., .40, 1.]]])
    high=low+torch.tensor([.10, .04, .05])
    assert pose.hand_shelf_strip_mask(low,high,torch.tensor([True]),.435).tolist()==[True,False,False]


def test_v2_edge_target_allows_inward_exterior_side_and_distance_bounds(pose):
    model=pose.RobotCollisionModel.__new__(pose.RobotCollisionModel)
    model.hand_boxes=torch.tensor([True])
    position=torch.tensor([[.32,-.50,1.2],[.32,-.22,1.2],[.32,-.10,1.2],
                           [.09,-.36,1.2],[-.08,-.36,1.2]])
    values=dict(pose=position,collision_low=position[:,None]-.015,
                collision_high=position[:,None]+.015)
    bounds=torch.tensor([[-.02,-.02,-.04],[.02,.02,.04]]).expand(1,17,-1,-1)
    cfg=SimpleNamespace(goal_spawn_exterior_either_side=True,
        goal_spawn_hand_target_distance_m=(.10,.30),goal_spawn_hand_within_shelf_strip=True,
        goal_spawn_shelf_half_extents_m=(.20,.455),goal_spawn_object_edge_clearance_m=.02)
    env=SimpleNamespace(cfg=cfg,_revision_bounds_t=bounds,_initial_pose_collision=model)
    target=torch.tensor([[.08,-.36,1.2]])
    goal=torch.tensor([[.18,-.35]])
    params=dict(front_clearance=(.1,.2),outside_x_bounds=(.3,.4),lateral_offset=(.10,.18))
    result=pose._shared_eligible(env,values,target,goal,torch.tensor([0]),.02,outside=True,params=params)
    assert result.tolist()==[[False,True,False,False,False]]
    result=pose._shared_eligible(env,values,target,goal,torch.tensor([0]),.02)
    assert result.tolist()==[[False,False,False,False,True]]
    # No v2 config: the original fixed opposite-Y exterior rule stays intact.
    env.cfg=SimpleNamespace()
    result=pose._shared_eligible(env,values,target,goal,torch.tensor([0]),.02,outside=True,params=params)
    assert result.tolist()==[[True,False,False,False,False]]


@pytest.mark.parametrize('recover,feasible,persistent', [(False,True,False), (True,True,False), (True,False,False), (True,True,True)])
def test_scene_recovers_unlucky_exterior_commands_without_changing_spawn_rules(pose, monkeypatch, recover, feasible, persistent):
    """Drive the real sampler/selector through 32 impossible exterior commands."""
    class Layout:
        def __init__(self):
            self.spawn_z = torch.full((2, 17), 1.2)
            self.hand_reservation = None
            self.commands = 0

        def sample_commands(self, ids, rng, **kwargs):
            self.commands += 1
            # Outside EEF X=.32 cannot reach a target at X=-.10 within .30m.
            x = -.10 if self.commands <= (600 if persistent else 33) or not feasible else .10
            target = torch.tensor([x, 0.]).expand(len(ids), -1).clone()
            return target, target+torch.tensor([.08, 0.])

        def sample(self, ids, rng, *, plan, return_complete):
            target, goal, requested, _, _ = plan
            local = torch.zeros(len(ids), 17, 3)
            local[:, 0, :2] = target
            active = torch.zeros(len(ids), 17, dtype=torch.bool)
            active[:, 0] = True
            return (local, torch.zeros(len(ids), 17), active, goal-target,
                    requested, torch.ones(len(ids), dtype=torch.bool))

    values = dict(pose=torch.tensor([[.32, .14, 1.2]]), angles=torch.zeros(1, 6),
        collision_low=torch.tensor([[[.30, .12, 1.18], [.40, .12, 1.3]]]),
        collision_high=torch.tensor([[[.34, .16, 1.22], [.44, .16, 1.34]]]),
        pe=torch.zeros(1), re=torch.zeros(1), condition=torch.ones(1),
        quat=torch.tensor([[1., 0., 0., 0.]]), hand=torch.zeros(1, 6),
        drive=torch.zeros(1, 6), rpy=torch.zeros(1, 3), complete=torch.ones(1, dtype=torch.bool))
    bank = dict(values=values, generated=1, calls=1, retained=1, build_s=0.)
    cfg = SimpleNamespace(max_obstacles=5, goal_spawn_exterior_either_side=True,
        goal_spawn_hand_target_distance_m=(.10,.30), goal_spawn_hand_within_shelf_strip=True,
        goal_spawn_shelf_half_extents_m=(.2,.455), goal_spawn_object_edge_clearance_m=.02,
        goal_spawn_recovery_batches=4 if recover else 0, goal_spawn_recovery_candidates=64)
    if persistent:
        cfg.goal_spawn_retry_until_found = True
    bounds = torch.tensor([[-.02,-.02,-.04],[.02,.02,.04]]).expand(2,17,-1,-1)
    env = SimpleNamespace(cfg=cfg, num_envs=2, _fast_layout=Layout(), _revision_bounds_t=bounds,
        _refactor_spawn_z=torch.full((2,17),1.2),
        _initial_pose_collision=SimpleNamespace(hand_boxes=torch.tensor([True, False])),
        _initial_pose_rng=torch.Generator().manual_seed(19),
        _revision_layout_rng=torch.Generator().manual_seed(42),
        _goal_reset_rng=torch.Generator().manual_seed(42), _goal_spawn_outside_hand_bank=bank)
    monkeypatch.setattr(pose, '_prepare', lambda env: None)
    monkeypatch.setattr(pose, '_shared_frame', lambda *args, **kwargs: {})
    monkeypatch.setattr(pose, '_extend_shared_bank', lambda *args, **kwargs: bank)
    ids = torch.tensor([1])
    origin, quat = torch.zeros(1,3), torch.tensor([[1.,0.,0.,0.]])
    params = dict(outside_fraction=1., front_clearance=(.1,.2), outside_x_bounds=(.3,.4),
                  lateral_offset=(.10,.18))
    invoke = lambda: pose.sample_goal_spawn_scene(env, ids, origin, origin, quat,
        origin, quat, quat, params, dict(min_goal_distance=.07,max_goal_distance=.15))
    if not recover or not feasible:
        with pytest.raises(RuntimeError, match='IK budget exhausted: count=1'):
            invoke()
        assert env._fast_layout.commands == (41 if recover else 33)
    else:
        output = invoke()
        assert output[2][0,0] and output[2].sum() == 1
        assert env._hand_spawn_outside.tolist() == [False,True]
        assert pose._shared_eligible(env, values,
            torch.tensor([[.10,0.,1.2]]), torch.tensor([[.18,0.]]), ids, .02,
            outside=True, params=params).item()
        assert env._initial_pose_metrics['Reset/hand_recovery_rows'] == 1
    assert env._fast_layout.hand_reservation is None


@pytest.mark.parametrize('constrain,empty_batches,persistent', [(False,0,False), (True,0,False), (True,9,False), (True,9,True)])
def test_robot_bank_filters_whole_hand_strip_before_capacity_selection(pose, monkeypatch, constrain, empty_batches, persistent):
    class Model:
        hand_boxes = torch.tensor([True])

        def clear_boxes(self, low, high, *args, **kwargs):
            return torch.ones(len(low), dtype=torch.bool)

    class Chain:
        def forward(self, angles):
            return angles[:,:3], torch.zeros(len(angles),4)

    env = SimpleNamespace(cfg=SimpleNamespace(goal_spawn_hand_within_shelf_strip=constrain,
        goal_spawn_shelf_half_extents_m=(.2,.455),goal_spawn_object_edge_clearance_m=.02,
        goal_spawn_retry_until_found=persistent),
        _initial_pose_collision=Model(),_initial_pose_rng=torch.Generator().manual_seed(19),
        _fast_layout=SimpleNamespace(spawn_z=torch.ones(1,17)),_fast_ik=SimpleNamespace(chain=Chain()))
    monkeypatch.setattr(pose,'_shared_frame',lambda *args,**kwargs: {})
    calls = 0
    def proposals(env,index,*args,**kwargs):
        nonlocal calls
        calls += 1
        point=torch.tensor([[.1,.2,1.2]]).expand(1,8,-1).clone()
        point[:,:4,1]=.50
        angles=torch.zeros(1,8,6)
        angles[...,:3]=point
        return dict(pose=point,angles=angles,collision_low=point[:,:,None]-.02,
            collision_high=point[:,:,None]+.02,complete=torch.full((1,8),calls>empty_batches,dtype=torch.bool))
    monkeypatch.setattr(pose,'_fresh_proposals',proposals)
    ids=torch.tensor([0])
    origin,quat=torch.zeros(1,3),torch.tensor([[1.,0.,0.,0.]])
    invoke=lambda: pose._extend_shared_bank(env,ids,origin,origin,quat,origin,quat,{},.02,minimum=1,candidates=8)
    if empty_batches and not persistent:
        with pytest.raises(RuntimeError,match='reservoir found no collision-free IK poses'):
            invoke()
        assert calls==8
        return
    bank=invoke()
    assert bank['retained']==(4 if constrain else 8)
    if constrain:
        assert pose.hand_shelf_strip_mask(bank['values']['collision_low'],
            bank['values']['collision_high'],Model.hand_boxes,.435).all()
    assert calls==empty_batches+1
