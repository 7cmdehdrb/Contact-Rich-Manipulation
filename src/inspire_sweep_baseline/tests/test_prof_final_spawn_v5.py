"""V5 random-yaw domains and distinct shelf/interior circle constraints."""
import importlib
import math
from types import SimpleNamespace
import torch
import pytest


def layout(load_mdp, count=32):
    module=importlib.import_module('_baseline_cpu_pkg.mdp.common.prof_final_revision_spawn')
    bounds=torch.zeros(count,17,2,3)
    bounds[:,:,0]=torch.tensor([-.025,-.045,0.])
    bounds[:,:,1]=torch.tensor([.035,.055,.09])
    return module.RevisionRandomYawSpawnLayout(bounds,torch.full((count,17),1.05),spawn_extra_inset=0.)


def test_rotated_offset_and_center_bounds(load_mdp):
    obj=layout(load_mdp,3);ids=torch.arange(3)
    obj.target_yaw[:]=torch.tensor([0.,math.pi/2,math.pi/4])
    shift,half=obj.target_geometry(ids)
    torch.testing.assert_close(shift[0],torch.tensor([.005,.005]))
    torch.testing.assert_close(shift[1],torch.tensor([-.005,.005]))
    torch.testing.assert_close(half[1],torch.tensor([.05,.03]))
    lo,hi=obj.workspace_bounds(ids)
    torch.testing.assert_close(lo+shift-half,torch.tensor([[-.16,-.46]]).expand(3,-1))
    torch.testing.assert_close(hi+shift+half,torch.tensor([[.16,.46]]).expand(3,-1))
    slo,shi=obj.spawn_bounds(ids)
    assert torch.equal(lo,slo) and torch.equal(hi,shi)


def test_random_yaw_goal_endpoints_and_partial_rows(load_mdp):
    obj=layout(load_mdp);ids=torch.tensor([1,3,7,13,21,31]);before=obj.target_yaw.clone()
    s,g=obj.sample_commands(ids,torch.Generator().manual_seed(42))
    lo,hi=obj.workspace_bounds(ids)
    assert ((s>=lo)&(s<=hi)&(g>=lo)&(g<=hi)).all()
    distance=(g-s).norm(dim=-1)
    assert ((distance>=.05-1e-6)&(distance<=.15+1e-6)).all()
    others=torch.ones(32,dtype=torch.bool);others[ids]=False
    assert torch.equal(obj.target_yaw[others],before[others])
    assert len(set(obj.target_yaw[ids].tolist()))==len(ids)


def test_half_radius_interior_full_radius_boundary(load_mdp):
    obj=layout(load_mdp,1);ids=torch.tensor([0]);obj.target_yaw[:]=0
    # Empty hand reserve leaves only the target's S-G capsule in this test.
    obj.hand_reservation=dict(hand_half=torch.zeros(1,2),hand_center=torch.tensor([[2.,2.]]),
        eef=torch.zeros(1,2),robot_low=torch.zeros(1,0,2),robot_high=torch.zeros(1,0,2),
        robot_enabled=torch.zeros(1,0,dtype=torch.bool))
    start=torch.tensor([[0.,0.]]);goal=torch.tensor([[-.1,0.]])
    offset,_=obj.target_geometry(ids)
    tr=obj.expanded[:,0]
    radius=obj.radius[0,1]
    # A point 0.75r outside the capsule passes half-radius but fails full-radius.
    p=torch.tensor([[0.,float(tr[0]+.75*radius)]])
    distance=obj.obstacle_distance(p,start,goal,tr,ids)[0,0]-tr[0]
    assert .5*radius<distance<radius
    # Near a shelf edge, a half circle fitting is deliberately insufficient.
    edge=torch.tensor([[.2-float(.75*radius),.3]])
    boundary=torch.minimum(.2-edge[:,0].abs(),.5-edge[:,1].abs())
    assert (boundary>=.5*radius).all() and not (boundary>=radius).any()


def test_packed_scenes_have_a_visible_target(load_mdp):
    """The exact frontal observer must accept every scene marked complete."""
    observer = importlib.import_module('_baseline_cpu_pkg.mdp.common.prof_final_spawn_observer')
    obj = layout(load_mdp, 128)
    ids = torch.arange(128)
    rng = torch.Generator().manual_seed(42)
    start, goal = obj.sample_commands(ids, rng)
    obj.hand_reservation = dict(hand_half=torch.zeros(128, 2),
        hand_center=torch.full((128, 2), 2.), eef=torch.zeros(128, 2),
        robot_low=torch.zeros(128, 0, 2), robot_high=torch.zeros(128, 0, 2),
        robot_enabled=torch.zeros(128, 0, dtype=torch.bool))
    roots, yaw, active, complete = obj.pack(ids, rng, start, goal,
        torch.full((128,), 6), torch.arange(1, 7).expand(128, -1), torch.zeros(128, 6))
    mean = obj.bounds.mean(-2)
    c, s = yaw.cos(), yaw.sin()
    shift = torch.stack((c*mean[..., 0]-s*mean[..., 1],
                         s*mean[..., 0]+c*mean[..., 1], mean[..., 2]), -1)
    boxes = torch.cat((roots+shift, obj.bounds[..., 1, :]-obj.bounds[..., 0, :], yaw[..., None]), -1)
    status = observer.observe_goal_spawn_batch(boxes, active)[-1]
    assert complete.any(), 'Fixture must retain valid scenes'
    assert not ((status == 1) & complete).any(), 'Hard layout occluded its target'


def test_goal_ray_roundoff_can_be_rejected_without_raising(load_mdp):
    module = importlib.import_module('_baseline_cpu_pkg.mdp.common.prof_revision_layout')
    target = torch.tensor([[.09205659478902817, -.40605753660202026]])
    upper = torch.tensor([[.09205660969018936, .40605753660202026]])
    args = (target, -upper, upper, .05, torch.zeros(1), torch.full((1,), .5), .15)
    # Preserve the legacy caller contract while allowing V5 to reject the row.
    with pytest.raises(RuntimeError, match='ray shorter than the minimum'):
        module.sample_wide_goals(*args)
    goal, valid = module.sample_wide_goals(*args, return_valid=True)
    assert not valid.any()
    assert torch.isfinite(goal).all()


def test_v5_resamples_only_invalid_goal_rows(load_mdp, monkeypatch):
    module = importlib.import_module('_baseline_cpu_pkg.mdp.common.prof_final_revision_spawn')
    original = module.sample_wide_goals
    calls, accepted = [], []
    def delayed(target, *args, **kwargs):
        calls.append(len(target))
        goal, valid = original(target, *args, **kwargs)
        if len(calls) == 1:
            accepted.append((target[1:].clone(), goal[1:].clone()))
        if len(calls) <= 40:
            valid[0] = False
        return goal, valid
    monkeypatch.setattr(module, 'sample_wide_goals', delayed)
    obj = layout(load_mdp, 4)
    target, goal = obj.sample_commands(torch.arange(4), torch.Generator().manual_seed(42))
    assert calls == [4]+[1]*40
    torch.testing.assert_close(target[1:], accepted[0][0], atol=0, rtol=0)
    torch.testing.assert_close(goal[1:], accepted[0][1], atol=0, rtol=0)
    distances = (goal-target).norm(dim=-1)
    assert ((distances >= .05-1e-6) & (distances <= .15+1e-6)).all()


def test_shared_hand_reservation_uses_destination_object_heights(load_mdp):
    spawn = importlib.import_module('_baseline_cpu_pkg.mdp.common.prof_final_revision_spawn')
    bounds = torch.zeros(2, 17, 2, 3)
    bounds[0, :, 1, 2] = .1
    bounds[1, :, 1, 2] = .5
    env = SimpleNamespace(
        _initial_pose_collision=SimpleNamespace(hand_boxes=torch.tensor([False, True, False])),
        _revision_bounds_t=bounds,
        _refactor_spawn_z=torch.zeros(2, 17),
    )
    low = torch.tensor([[[0., 0., .15], [0., 0., .05], [0., 0., .9]]]).expand(2, -1, -1)
    high = low + .05
    pose = torch.tensor([[.1, .2, .3]]).expand(2, -1)
    reservation = spawn._shared_hand_reservation(env, torch.tensor([0, 1]), pose, low, high)
    assert not reservation['robot_enabled'][0].any()
    assert reservation['robot_enabled'][1].tolist() == [True, False]
    torch.testing.assert_close(reservation['eef'], pose[:, :2])


def test_shared_hand_frame_mismatch_uses_fresh_selector(load_mdp, monkeypatch):
    spawn = importlib.import_module('_baseline_cpu_pkg.mdp.common.prof_final_revision_spawn')
    calls = []
    monkeypatch.setattr(spawn, '_shared_hand_frame', lambda *args: None)
    def fresh(env, ids, *args, **kwargs):
        calls.append(ids.clone())
        return {'complete': torch.ones(len(ids), dtype=torch.bool), 'tested': 2}, {'eef': torch.zeros(len(ids), 2)}
    monkeypatch.setattr(spawn, 'select_hand_start', fresh)
    ids = torch.tensor([1, 3])
    pose, _ = spawn._select_shared_hand_start(SimpleNamespace(), ids,
        *(torch.zeros(2, 3) for _ in range(8)), {}, torch.zeros(2, dtype=torch.bool),
        torch.zeros(2), allow_fresh=False)
    assert len(calls) == 1 and torch.equal(calls[0], ids)
    assert pose['reused'] == 0 and not pose['cached_rows'].any()
