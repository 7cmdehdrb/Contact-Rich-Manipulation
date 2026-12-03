"""Queued reset plans preserve row ownership, native misses and invalidation."""
import importlib
from types import SimpleNamespace as NS
import torch
import pytest


def test_queue_consumes_only_selected_rows_and_keeps_posture_together(load_mdp):
    m=importlib.import_module('_baseline_cpu_pkg.mdp.common.prof_revision_scene_queue')
    env=NS(num_envs=4,device='cpu',cfg=NS(events=NS(object_spawn=NS(params={'test':1}))),
           _revision_bounds_t=torch.zeros(4,17,2,3),_initial_pose_metrics={'test_metric':1.})
    for k in m._POSTURE:setattr(env,k,torch.arange(4.)[:,None].expand(-1,3).clone())
    env._hand_spawn_reservation={'hand_center':torch.arange(4.)[:,None].expand(-1,2).clone()}
    env._fast_layout=NS(last_fallback_count=0,last_refined_attempts=0,last_retries=0)
    queue=env._reset_scene_queue=m.SceneQueue(env);queue.signature=m._signature(env)
    values=(torch.arange(4.)[:,None].expand(-1,3).clone(),torch.arange(4))
    queue.store(env,torch.arange(4),values)
    queue.valid[3]=False
    for k in m._POSTURE:getattr(env,k).fill_(-10)
    env._hand_spawn_reservation['hand_center'].fill_(-10)
    calls=[]
    def native(env,ids,argument):
        calls.append(ids.tolist());assert argument.tolist()==[3.]
        for k in m._POSTURE:getattr(env,k)[ids]=30
        env._hand_spawn_reservation['hand_center'][ids]=30
        return (torch.full((len(ids),3),30.),torch.full((len(ids),),30,dtype=torch.long))
    result=m.take_prefetched_scene(env,torch.tensor([1,3]),native,torch.tensor([1.,3.]))
    assert calls==[[3]]
    assert result[0].tolist()==[[1.,1.,1.],[30.,30.,30.]]
    for k in m._POSTURE:
        assert getattr(env,k)[:,0].tolist()==[-10.,1.,-10.,30.]
    assert queue.valid.tolist()==[True,False,True,False]
    result[0].zero_();assert queue.values[0][1,0]==1.
    # A geometry/config change invalidates all remaining old plans.
    env.cfg.events.object_spawn.params['test']=2
    m.take_prefetched_scene(env,torch.tensor([3]),native,torch.tensor([3.]))
    assert not queue.valid.any()


def test_optional_prefetch_budget_failure_restores_live_metadata(load_mdp,monkeypatch):
    m=importlib.import_module('_baseline_cpu_pkg.mdp.common.prof_revision_scene_queue')
    native=importlib.import_module('_baseline_cpu_pkg.mdp.common.prof_revision_initial_pose')
    params=dict(ik_params=dict(coupled_hand_spawn=True,height_offset=.01),spawn_radius=None,
        edge_clearance=.02,excluded_x_half_angle=0.,min_goal_distance=.05,max_goal_distance=.1)
    env=NS(num_envs=2,device='cpu',cfg=NS(prefetch_reset_scenes=True,
        events=NS(object_spawn=NS(params=params))),_revision_bounds_t=torch.zeros(2,17,2,3),
        _initial_pose_metrics={'original':1.},_fast_layout=NS(last_retries=0))
    roots=torch.zeros(2,13);roots[:,3]=1.
    class Scene(dict):pass
    env.scene=Scene(robot=NS(data=NS(default_root_state=roots)),shelf=NS(data=NS(default_root_state=roots)))
    env.scene.env_origins=torch.zeros(2,3)
    q=torch.tensor([[1.,0.,0.,0.]]).expand(2,-1)
    env._fast_base_offset=(torch.zeros(2,3),q);env._fast_default_eef=(torch.zeros(2,3),q)
    for k in m._POSTURE:setattr(env,k,torch.ones(2,3))
    env._hand_spawn_reservation={'hand_center':torch.ones(2,2)}
    def fail(*a,**k):
        env._initial_pose_hand_drive.zero_()
        raise RuntimeError('Hand-aware obstacle packing budget exhausted: [0]')
    monkeypatch.setattr(native,'_sample_hand_aware_scene',fail)
    m.prime_scene_queue(env)
    assert not env._reset_scene_queue.valid.any()
    assert env._scene_queue_stats['Prefetch/planning_failures']==1
    assert (env._initial_pose_hand_drive==1).all()
    assert env._initial_pose_metrics=={'original':1.}
    def unexpected(*a,**k):raise RuntimeError('CUDA out of memory')
    monkeypatch.setattr(native,'_sample_hand_aware_scene',unexpected)
    with pytest.raises(RuntimeError,match='CUDA out of memory'):m.prime_scene_queue(env)
