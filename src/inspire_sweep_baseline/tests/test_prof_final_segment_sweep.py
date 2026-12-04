"""Finite-width swept-region regressions, including exterior clipping and packing."""
import importlib
import math

import torch


def module():
    return importlib.import_module('_baseline_cpu_pkg.mdp.common.prof_final_spawn_layout')


def test_width_blocks_obstacle_that_misses_the_center_line(load_mdp):
    m = module()
    a, b = torch.tensor([[0., 0.]]), torch.tensor([[.10, 0.]])
    centers = torch.tensor([[[.05, .035], [.05, .08]]])
    half = torch.full_like(centers, .005)
    yaw = torch.zeros(1, 2)
    assert (m.projected_region_clearance(centers, half, yaw, a, b) > .01).all()
    result = m.swept_segment_projection_clearance(centers, half, yaw, a, b, .08)
    assert result[0, 0] < 0 and result[0, 1] > .01
    stationary = m.swept_segment_projection_clearance(centers, half, yaw, a, a, .08)
    assert stationary[0, 0] < 0 and stationary[0, 1] > .01


def test_exterior_rectangle_is_clipped_before_front_extension(load_mdp):
    m = module()
    a, b = torch.tensor([[.34, .30]]), torch.tensor([[0., 0.]])
    points = torch.tensor([[[.18, .10], [.18, .30]]])
    half = torch.full_like(points, .005)
    yaw = torch.zeros(1, 2)
    forward = m.swept_segment_projection_clearance(points, half, yaw, a, b, .10)
    reverse = m.swept_segment_projection_clearance(points, half, yaw, b, a, .10)
    torch.testing.assert_close(forward, reverse)
    assert forward[0, 0] < 0 and forward[0, 1] > .01
    outside = m.swept_segment_projection_clearance(points, half, yaw,
        torch.tensor([[.4, .2]]), torch.tensor([[.3, .2]]), .05)
    assert torch.isinf(outside).all() and (outside>0).all()


def test_full_rotated_obstacle_extent_is_checked(load_mdp):
    m = module()
    a, b = torch.tensor([[0., 0.]]), torch.tensor([[.10, 0.]])
    center = torch.tensor([[[.06, .065]]])
    half = torch.tensor([[[.05, .003]]])
    result = m.swept_segment_projection_clearance(center, half,
        torch.tensor([[math.pi/2]]), a, b, .08)
    assert result.item()<0  # Its centre lies outside but the rotated box crosses.


def test_v2_torch_matches_filtered_warp_and_real_footprints(load_mdp):
    m = module()
    fused = importlib.import_module('_baseline_cpu_pkg.mdp.common.prof_final_spawn_layout_gpu')
    n=68
    rng=torch.Generator().manual_seed(133)
    sizes=.02+torch.rand(n,17,3,generator=rng)*.05
    offsets=(torch.rand(n,17,3,generator=rng)-.5)*.02
    bounds=torch.stack((-sizes/2+offsets,sizes/2+offsets),-2)
    z=1.05-bounds[:,:,0,2]
    layout=m.SegmentSweptSpawnLayout(bounds,z,shelf_half_extents=(.2,.455),boundary_clearance=.02)
    ids=torch.arange(n)
    target,goal=layout.sample_commands(ids,rng,min_goal_distance=.07,max_goal_distance=.20)
    requested=torch.randint(0,6,(n,),generator=rng)
    selected=torch.rand(n,16,generator=rng).argsort(-1)+1
    draws=torch.rand(n,16,4,generator=rng)
    hand=(torch.rand(n,2,generator=rng)-.5)*torch.tensor([.3,.8])
    hand[::3,0]=.34
    layout.hand_reservation={'eef':hand}
    plan=target,goal,requested,selected,draws
    reference=layout.sample(ids,torch.Generator().manual_seed(42),plan=plan)
    candidates=torch.rand(n,16,64,3,generator=torch.Generator().manual_seed(42))
    filtered,new_draws=layout._candidate_filter(ids,*plan,candidates,sorted_slots=False)
    actual=fused.pack_goal_spawn(bounds,z,ids,target,goal,requested,selected,new_draws,filtered,
        layout.hand_reservation,.01,shelf_half_extents=(.2,.455),boundary_clearance=.02)
    for a,b in zip(reference[:3],actual[:3]):torch.testing.assert_close(a,b,atol=2e-6,rtol=1e-5)
    assert torch.equal(actual[3],reference[2][:,1:].sum(-1))
    assert actual[3].max()<=5
    _,offset=m.footprint_from_bounds(bounds[:,0],bounds.new_full((n,),-math.pi/2))
    local,yaw,active=reference[:3]
    half,off=m.footprint_from_bounds(bounds,yaw)
    centers=local[:,:,:2]+off
    for a,b,width in [(target+offset,goal+offset,.08),(hand,target+offset,.10)]:
        clearance=m.swept_segment_projection_clearance(centers,half,yaw,a,b,width)
        assert (clearance[:,1:][active[:,1:]]>=.01-2e-6).all()
