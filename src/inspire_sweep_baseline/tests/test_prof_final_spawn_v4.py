"""V4 approach boundaries and independent start/goal domains."""
import importlib
import math
import pytest
import torch


def test_rear_angle_and_lateral_limits(load_mdp):
    mask=importlib.import_module('_baseline_cpu_pkg.mdp.common.prof_final_spawn_layout').aligned_hand_domain_mask
    s=torch.zeros(5,2,dtype=torch.float64)
    g=s+torch.tensor([-.10,0.])
    h=torch.tensor([[.10,.10],[.10,.10001],[.2,.10],[.2,.10001],[-.1,0.]],dtype=torch.float64)
    assert mask(h,s,g).tolist()==[True,False,True,False,False]
    angle=math.radians(45.01)
    assert not mask(torch.tensor([[.12*math.cos(angle),.12*math.sin(angle)]]),s[:1],g[:1]).item()
    # Broadcast the same scene across certified hand-bank candidates.
    assert mask(h[None],s[:1,None],g[:1,None]).shape==(1,5)


def test_pull_exemption_and_zero_goal(load_mdp):
    mask=importlib.import_module('_baseline_cpu_pkg.mdp.common.prof_final_spawn_layout').aligned_hand_domain_mask
    angles=torch.tensor([15.,-15.,15.01],dtype=torch.float64)*math.pi/180
    g=torch.stack((angles.cos(),angles.sin()),-1)*.1
    s=torch.zeros_like(g)
    h=torch.tensor([[.25,.2]],dtype=torch.float64).expand(3,-1)
    assert mask(h,s,g).tolist()==[True,True,False]
    assert not mask(h,s,s).any()


def test_extra_inset_changes_only_start_domain(load_mdp):
    layout=importlib.import_module('_baseline_cpu_pkg.mdp.common.prof_final_spawn_layout').SegmentSweptSpawnLayout
    bounds=torch.tensor([[[-.025,-.035,-.02],[.025,.035,.08]]]).expand(512,17,2,3).clone()
    z=torch.full((512,17),.02)
    old=layout(bounds,z,shelf_half_extents=(.2,.455),spawn_extra_inset=0.)
    new=layout(bounds,z,shelf_half_extents=(.2,.455),spawn_extra_inset=.06)
    ids=torch.arange(512)
    assert all(torch.equal(a,b) for a,b in zip(old.workspace_bounds(ids),new.workspace_bounds(ids)))
    oldlo,oldhi=old.spawn_bounds(ids);lo,hi=new.spawn_bounds(ids)
    assert torch.allclose(lo-oldlo,torch.full_like(lo,.06))
    assert torch.allclose(oldhi-hi,torch.full_like(hi,.06))
    s,g=new.sample_commands(ids,torch.Generator().manual_seed(19),min_goal_distance=.05,max_goal_distance=.15)
    assert ((s>=lo)&(s<=hi)).all()
    distance=(g-s).norm(dim=-1)
    assert (distance>=.05-1e-6).all() and (distance<=.15+1e-6).all()


def test_robot_side_relaxation_preserves_other_edges_and_goal_domain(load_mdp):
    layout=importlib.import_module('_baseline_cpu_pkg.mdp.common.prof_final_spawn_layout').SegmentSweptSpawnLayout
    bounds=torch.tensor([[[-.025,-.035,-.02],[.025,.035,.08]]]).expand(512,17,2,3).clone()
    z=torch.full((512,17),.02)
    old=layout(bounds,z,shelf_half_extents=(.2,.455),spawn_extra_inset=.06)
    new=layout(bounds,z,shelf_half_extents=(.2,.455),spawn_extra_inset=.06,spawn_front_relaxation_m=.02)
    ids=torch.arange(512)
    oldlo,oldhi=old.spawn_bounds(ids);lo,hi=new.spawn_bounds(ids)
    assert torch.equal(lo,oldlo) and torch.equal(hi[:,1],oldhi[:,1])
    assert torch.allclose(hi[:,0]-oldhi[:,0],torch.full_like(hi[:,0],.02))
    assert all(torch.equal(a,b) for a,b in zip(old.workspace_bounds(ids),new.workspace_bounds(ids)))
    s,g=new.sample_commands(ids,torch.Generator().manual_seed(19),min_goal_distance=.05,max_goal_distance=.15)
    assert ((s>=lo)&(s<=hi)).all() and (s[:,0]>oldhi[:,0]).any()
    assert ((g-s).norm(dim=-1)>=.05-1e-6).all()
    assert ((g-s).norm(dim=-1)<=.15+1e-6).all()
    for invalid in (-.01,.061,float('nan')):
        with pytest.raises(ValueError):
            layout(bounds,z,spawn_extra_inset=.06,spawn_front_relaxation_m=invalid)
