"""Fused paired projection must retain both surfaces and overlapping-pad ties."""
import importlib
import torch
import json
from pathlib import Path
import pytest


def test_paired_projection_matches_reference(load_mdp,tmp_path,monkeypatch):
    import warp as wp
    monkeypatch.setattr(wp.config,'kernel_cache_dir',str(tmp_path/'warp'))
    reference=importlib.import_module('_baseline_cpu_pkg.mdp.observation_functions.wrench_refactor')
    fast=importlib.import_module('_baseline_cpu_pkg.mdp.common.paired_tactile_projection')
    region={'footprint_halfspaces':[[1,0,-.02],[-1,0,-.02],[0,1,-.02],[0,-1,-.02]],
            'parent_halfspaces':[[1,0,0,-.1],[-1,0,0,-.1],[0,1,0,-.1],[0,-1,0,-.1],[0,0,1,-.01],[0,0,-1,-.01]],
            'pad_bounds_m':{'min':[-.02,-.02,-.001],'max':[.02,.02,.001]}}
    mapper=reference.PairedContactRegions([region,region],[0,1],'cpu')
    kernel=fast.PairedProjection(mapper)
    boundary=mapper.center.new_tensor([[0.,0.,.0115]])
    boundary_output=torch.zeros(1,34)
    identity=torch.zeros(1,17,4);identity[...,0]=1
    assert kernel.accumulate(boundary_output,boundary,torch.tensor([[0.,0.,1.]]),
        torch.tensor([[0.,0.,1.]]),torch.zeros(1,dtype=torch.long),torch.zeros(1,17,3),identity) is False
    assert not boundary_output.any(), 'Boundary fallback must not partially add forces'
    generator=torch.Generator().manual_seed(84)
    points=torch.randn(500,3,generator=generator)*.02
    points[:250,2]=.01;points[250:,2]=-.01
    points[:5]=torch.tensor([[0.,0.,.01],[0.,0.,.01],[.1,0.,.01],[.1,0.,-.01],[.05,0.,.01]])
    forces=torch.randn(500,3,generator=generator);forces[:5]=torch.tensor([[0.,0.,1.],[0.,0.,-1.],[0.,0.,2.],[0.,0.,-3.],[0.,0.,99.]])
    normals=torch.nn.functional.normalize(forces,dim=-1);ids=torch.zeros(500,dtype=torch.long)
    positions=torch.zeros(1,17,3);positions[0,1,0]=.1
    rotations=torch.zeros(1,17,4);rotations[...,0]=1
    expected=torch.zeros(1,34);actual=torch.zeros_like(expected)
    mapper.accumulate(expected,points,forces,normals,ids,positions,rotations)
    for start in range(0,len(points),256):
        stop=start+256
        if not kernel.accumulate(actual,points[start:stop],forces[start:stop],normals[start:stop],ids[start:stop],positions,rotations):
            mapper.accumulate(actual,points[start:stop],forces[start:stop],normals[start:stop],ids[start:stop],positions,rotations)
    torch.testing.assert_close(actual,expected,rtol=1.e-6,atol=1.e-6)


@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_real_hulls_front_back_and_surface_tolerance(load_mdp,tensor_math,tmp_path,monkeypatch,device):
    if device.startswith('cuda') and not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    import warp as wp
    monkeypatch.setattr(wp.config,'kernel_cache_dir',str(tmp_path/'warp'))
    reference=importlib.import_module('_baseline_cpu_pkg.mdp.observation_functions.wrench_refactor')
    fast=importlib.import_module('_baseline_cpu_pkg.mdp.common.paired_tactile_projection')
    path=Path(__file__).resolve().parents[1]/'inspire_sweep_baseline/assets/data/wrench_right_hand/tactile_regions.json'
    regions=json.loads(path.read_text())['regions']
    generator=torch.Generator().manual_seed(72)
    for i,region in enumerate(regions):
        mapper=reference.PairedContactRegions([region],[i],device);kernel=fast.PairedProjection(mapper)
        xy=mapper.center[0];hull=mapper.hull[0]
        c=hull[:,:2]@xy+hull[:,3];nz=hull[:,2]
        upper=(-c[nz>1.e-8]/nz[nz>1.e-8]).min();lower=(-c[nz<-1.e-8]/nz[nz<-1.e-8]).max()
        points=torch.stack([torch.cat((xy,z.reshape(1))) for z in [upper,lower,upper+.0014,upper+.0016]])
        normals=points.new_tensor([[0,0,1],[0,0,-1],[0,0,1],[0,0,1]])
        rotations=torch.randn(1,17,4,generator=generator).to(device);rotations/=rotations.norm(dim=-1,keepdim=True)
        positions=torch.randn(1,17,3,generator=generator).to(device)*.02
        points=tensor_math.quat_apply(rotations[0,i].expand(4,-1),points)+positions[0,i]
        normals=tensor_math.quat_apply(rotations[0,i].expand(4,-1),normals)
        forces=normals*points.new_tensor([[1.],[2.],[3.],[99.]])
        ids=torch.zeros(4,dtype=torch.long,device=device)
        expected=torch.zeros(1,34,device=device);actual=torch.zeros_like(expected)
        mapper.accumulate(expected,points,forces,normals,ids,positions,rotations)
        if not kernel.accumulate(actual,points,forces,normals,ids,positions,rotations):
            mapper.accumulate(actual,points,forces,normals,ids,positions,rotations)
        torch.testing.assert_close(actual,expected,rtol=2.e-6,atol=2.e-6)
        assert float(actual.sum())==pytest.approx(6.,abs=2.e-5)


@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_tf32_batch_shapes_keep_footprint_and_normal_decisions(load_mdp,tensor_math,tmp_path,monkeypatch,device):
    if device.startswith('cuda') and not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    import warp as wp
    monkeypatch.setattr(wp.config,'kernel_cache_dir',str(tmp_path/'warp'))
    monkeypatch.setattr(torch.backends.cuda.matmul,'allow_tf32',True)
    reference=importlib.import_module('_baseline_cpu_pkg.mdp.observation_functions.wrench_refactor')
    fast=importlib.import_module('_baseline_cpu_pkg.mdp.common.paired_tactile_projection')
    path=Path(__file__).resolve().parents[1]/'inspire_sweep_baseline/assets/data/wrench_right_hand/tactile_regions.json'
    regions=json.loads(path.read_text())['regions'][6:8]
    mapper=reference.PairedContactRegions(regions,[6,7],device);kernel=fast.PairedProjection(mapper)
    generator=torch.Generator().manual_seed(472)
    for count in (10,140,256):
        xy=mapper.center[0]+torch.randn(count,2,generator=generator).to(device)*mapper.radius[0]*.6
        plane=mapper.footprint[0,12]
        # Contacts close to the same pad edge that exposed TF32 subset drift.
        xy[:count//2] += ((.0005-plane[2]-(xy[:count//2]*plane[:2]).sum(-1))
            /plane[:2].square().sum()).unsqueeze(-1)*plane[:2]
        hull=mapper.hull[0];c=xy@hull[:,:2].T+hull[:,3];nz=hull[:,2]
        upper=torch.where(nz>1.e-8,-c/torch.where(nz.abs()>1.e-8,nz,1.),torch.inf).amin(-1)
        points=torch.cat((xy,upper[:,None]),-1)
        normals=torch.zeros_like(points);normals[:,2]=1.
        normals[::3,2]=.2;normals[1::3,2]=.2-1.e-6
        forces=torch.ones_like(points);ids=torch.zeros(count,device=device,dtype=torch.long)
        positions=torch.zeros(1,17,3,device=device);rotations=torch.zeros(1,17,4,device=device);rotations[...,0]=1.
        expected=torch.zeros(1,34,device=device);actual=torch.zeros_like(expected)
        mapper.accumulate(expected,points,forces,normals,ids,positions,rotations)
        if not kernel.accumulate(actual,points,forces,normals,ids,positions,rotations):
            mapper.accumulate(actual,points,forces,normals,ids,positions,rotations)
        torch.testing.assert_close(actual,expected,rtol=2.e-6,atol=2.e-6)


@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_clear_rejection_does_not_recompute_irrelevant_boundary(load_mdp,tmp_path,monkeypatch,device):
    if device.startswith('cuda') and not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    import warp as wp
    monkeypatch.setattr(wp.config,'kernel_cache_dir',str(tmp_path/'warp'))
    reference=importlib.import_module('_baseline_cpu_pkg.mdp.observation_functions.wrench_refactor')
    fast=importlib.import_module('_baseline_cpu_pkg.mdp.common.paired_tactile_projection')
    region={'footprint_halfspaces':[[1,0,-.02],[-1,0,-.02],[0,1,-.02],[0,-1,-.02]],
        'parent_halfspaces':[[1,0,0,0],[0,1,0,0],[0,0,1,-.01],[0,0,-1,-.01]],
        'pad_bounds_m':{'min':[-.02,-.02,-.001],'max':[.02,.02,.001]}}
    mapper=reference.PairedContactRegions([region],[0],device);kernel=fast.PairedProjection(mapper)
    # First: marginal vertical plane, but far from either physical surface.
    # Second: marginal surface, but clearly rejected by another vertical plane.
    points=torch.tensor([[.0005,0.,0.],[.0005,.005,.0115]],device=device)
    normals=torch.tensor([[0.,0.,1.],[0.,0.,1.]],device=device)
    ids=torch.zeros(2,device=device,dtype=torch.long);positions=torch.zeros(1,17,3,device=device)
    rotations=torch.zeros(1,17,4,device=device);rotations[...,0]=1.
    expected=torch.zeros(1,34,device=device);actual=torch.zeros_like(expected)
    mapper.accumulate(expected,points,normals,normals,ids,positions,rotations)
    assert kernel.accumulate(actual,points,normals,normals,ids,positions,rotations)
    torch.testing.assert_close(actual,expected)
    assert not actual.any()


def test_cuda_graph_replays_reference_with_new_inputs_and_accumulator(load_mdp,tmp_path,monkeypatch):
    if not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    import warp as wp
    monkeypatch.setattr(wp.config,'kernel_cache_dir',str(tmp_path/'warp'))
    reference=importlib.import_module('_baseline_cpu_pkg.mdp.observation_functions.wrench_refactor')
    fast=importlib.import_module('_baseline_cpu_pkg.mdp.common.paired_tactile_projection')
    region={'footprint_halfspaces':[[1,0,-.02],[-1,0,-.02],[0,1,-.02],[0,-1,-.02]],
        'parent_halfspaces':[[0,0,1,-.01],[0,0,-1,-.01]],
        'pad_bounds_m':{'min':[-.02,-.02,-.001],'max':[.02,.02,.001]}}
    mapper=reference.PairedContactRegions([region],[0],'cuda:0')
    kernel=fast.PairedProjection(mapper,num_envs=256)
    assert kernel.chunk_graph is not None
    ids=torch.arange(256,device='cuda')%4
    rotations=torch.zeros(256,17,4,device='cuda');rotations[...,0]=1.
    for phase in range(3):
        positions=torch.full((256,17,3),phase*.001,device='cuda')
        points=torch.zeros(256,3,device='cuda');points[:,2]=.01
        points[128:,2]=-.01;points[::7,0]=.1
        points+=positions[ids,0]
        normals=torch.zeros_like(points);normals[:,2]=1.
        forces=torch.full_like(points,.001+phase*.01)
        expected=torch.full((256,34),phase*.0001,device='cuda');actual=expected.clone()
        mapper.accumulate(expected,points,forces,normals,ids,positions,rotations)
        assert kernel.accumulate(actual,points,forces,normals,ids,positions,rotations)
        torch.testing.assert_close(actual,expected,rtol=2.e-6,atol=2.e-6)
        assert torch.equal(actual>=.05,expected>=.05)
