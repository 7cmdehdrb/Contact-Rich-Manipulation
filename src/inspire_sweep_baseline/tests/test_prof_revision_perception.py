"""Perception error is bounded, frozen per reset and isolated from clean OBBs."""
import importlib
from types import SimpleNamespace as NS
import torch
import pytest


def test_obb_noise_bounds_quaternions_and_reproducibility(load_mdp):
    m = importlib.import_module('_baseline_cpu_pkg.mdp.observation_functions.prof_revision')
    position = torch.zeros(4096, 3)
    size = torch.full_like(position, .1)
    quat = torch.tensor([1., 0., 0., 0.]).expand(4096, -1)
    def sample():
        return m.perturb_obb(position, quat, size, torch.Generator().manual_seed(7))
    p, q, s = sample()
    assert p.abs().max() <= .00900001
    assert ((s/size-1).abs() <= .090001).all()
    assert .0028 < float(p.std()) < .0032
    torch.testing.assert_close(q.norm(dim=-1), torch.ones(4096))
    assert (q[:, 1:].abs().sum(-1) > 0).all()
    for a, b in zip((p, q, s), sample()):
        assert torch.equal(a, b)
    clean = m.perturb_obb(position, quat, size, torch.Generator(), 0., 0., 0.)
    for a, b in zip(clean, (position, quat, size)):
        assert torch.equal(a, b)
    with pytest.raises(ValueError):
        m.perturb_obb(position, quat, size, torch.Generator(), size_std_fraction=.5)


def test_partial_reset_noise_does_not_change_clean_boxes_or_other_rows(load_mdp):
    m = importlib.import_module('_baseline_cpu_pkg.mdp.observation_functions.prof_revision')
    env = NS(device='cpu', cfg=NS(seed=13))
    for kind, shape in [('target', (4,)), ('obstacle', (4, 16))]:
        setattr(env, f'_obb_{kind}_pos_w', torch.zeros(*shape, 3))
        setattr(env, f'_obb_{kind}_size', torch.full((*shape, 3), .1))
        q = torch.zeros(*shape, 4); q[..., 0] = 1.
        setattr(env, f'_obb_{kind}_quat_w', q)
    clean = {k: v.clone() for k, v in vars(env).items() if isinstance(v, torch.Tensor)}
    m.cache_perceived_obbs(env, torch.arange(4))
    snapshots = {k: v.clone() for k, v in vars(env).items() if k.startswith('_perceived')}
    m.cache_perceived_obbs(env, torch.tensor([1]))
    for name, before in snapshots.items():
        after = getattr(env, name)
        assert torch.equal(before[[0, 2, 3]], after[[0, 2, 3]])
        assert not torch.equal(before[1], after[1])
    for name, before in clean.items():
        assert torch.equal(before, getattr(env, name))
