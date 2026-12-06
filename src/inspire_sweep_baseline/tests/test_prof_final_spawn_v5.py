"""V5 random-yaw domains and distinct shelf/interior circle constraints."""
import importlib
import math
import torch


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
