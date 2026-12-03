"""Sensor row reset keeps timing flags, NaNs, histories and nonselected rows."""
import importlib
import torch


def test_sensor_reset_rows_match_indexed_assignment(load_mdp,tmp_path,monkeypatch):
    import warp as wp
    monkeypatch.setattr(wp.config,'kernel_cache_dir',str(tmp_path/'warp'))
    m=importlib.import_module('_baseline_cpu_pkg.mdp.common.prof_revision_sensor_reset')
    fields=[(torch.randn(8,3),0.),(torch.randn(8,2,4,3),0.),
            (torch.randn(8,17,3),float('nan')),(torch.zeros(8,dtype=torch.bool),1.)]
    reset=m.ResetRows(fields,8,'cpu')
    expected=[x.clone() for x,_ in fields];ids=torch.tensor([1,4,7])
    for value,(_,fill) in zip(expected,fields):value[ids]=fill
    reset.reset(ids)
    for (actual,_),value in zip(fields,expected):torch.testing.assert_close(actual,value,equal_nan=True)
    reset.reset(torch.empty(0,dtype=torch.long))
    reset.reset()
    for actual,fill in fields:torch.testing.assert_close(actual,torch.full_like(actual,fill),equal_nan=True)
    for selected in [slice(1,5,2),torch.tensor([False,True,False,False,True,False,False,False]),[-1],3]:
        for tensor,_ in fields:
            if tensor.dtype==torch.bool:tensor.fill_(False)
            else:tensor.fill_(5.)
        expected=[t.clone() for t,_ in fields]
        for value,(_,fill) in zip(expected,fields):value[selected]=fill
        reset.reset(selected)
        for (tensor,_),value in zip(fields,expected):torch.testing.assert_close(tensor,value,equal_nan=True)
