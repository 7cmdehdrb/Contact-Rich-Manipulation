"""CPU checks for the independent bin experiment. No Isaac Sim startup."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from check_contact_box import TIGHT, bin_parts, packed_layout, tight_layout, waveform
from report_contact_box import kinetic, oscillation, quiet, settlement, terminal_pairs


@pytest.mark.parametrize("hz", (100, 200, 400))
def test_horizontal_path(hz):
    xy = waveform(hz)
    assert xy.shape == (3*hz+1, 3)
    assert not xy[:, 2].any() and not xy[[0, -1]].any()
    v = hz*np.linalg.norm(np.diff(xy, axis=0), axis=1)
    assert v.max() == pytest.approx(1.)
    assert v[[0, -1]].max() < .0001


def test_terminal_window_rejects_late_motion():
    t = np.arange(-100, 3001)/100
    v = np.zeros((len(t), 1, 4, 6))
    v[..., 1], v[..., 5] = .005, .05
    assert quiet(v).all()
    v[t == 28, 0, 0, 4] = 1e-5
    v[t == 28.01, 0, 1, 1] = .005001
    v[t == 30, 0, 2, 5] = -.051
    v[t < 0] = 3.
    np.testing.assert_allclose(settlement(t, v), [[28., np.nan, np.nan, 0.]], equal_nan=True)


def test_local_inertia_and_bias():
    # 90 degrees about z maps world y spin into the local x axis.
    pose = np.array([0., 0., 0., 0., 0., np.sqrt(.5), np.sqrt(.5)])
    v = np.array([2., 0., 0., 0., 3., 0.])
    assert kinetic(pose, v, 2., np.diag([2., 3., 4.])) == pytest.approx(13.)
    assert oscillation(np.stack([v, v])) == pytest.approx(0.)
    assert oscillation(np.stack([v, -v])) == pytest.approx(np.sqrt(13.))


def test_stacked_initial_clearance():
    bounds = np.tile([[-.035, -.035, 0.], [.035, .035, .1]], (8, 1, 1))
    pos = packed_layout(bounds, 41)
    assert pos[0, 2] - pos[1, 2] == pytest.approx(.1002)
    bounds[2, 1, 0] = .30
    with pytest.raises(ValueError):
        packed_layout(bounds, 41)


@pytest.mark.parametrize("seed", [41, 42, 43, 91, 92, 93, 121, 122, 123])
def test_tight_two_layers_and_block_clearance(seed):
    sizes = np.array([[80, 80, 100], [60, 80, 100], [101, 70, 100], [60, 60, 135],
                      [99, 43.31, 129], [85.2, 41.5, 162], [76.4, 76.4, 115], [76.4, 76.4, 105]]) / 1000
    rng = np.random.default_rng(seed)
    rng.permutation(8)
    sizes *= rng.uniform(.9, 1.5, (8, 2))[:, :1]
    # Include non-centered mesh origins.
    bounds = np.stack((-sizes*.2, sizes*.8), 1)
    root = tight_layout(bounds, seed)
    world = bounds+root[:, None]
    assert np.all(np.abs(world[:, :, :2]) < np.array(TIGHT[:2])/2)
    assert world[:, 0, 2].min() >= -1e-10 and world[:, 1, 2].max() < TIGHT[2]
    block_size, block_xyz = map(np.array, bin_parts(TIGHT)["block"])
    world = np.concatenate((world, [block_xyz+np.array([-.5, .5])[:, None]*block_size]))
    i, j = np.triu_indices(9, 1)
    gaps = np.maximum(world[i, 0]-world[j, 1], world[j, 0]-world[i, 1])
    assert (gaps.max(axis=1) > .00099).all()


def test_held_pairs_exclude_fixtures_recurrence_and_positive_gaps():
    force = np.zeros((200, 1, 8, 14))
    gap = np.ones_like(force)
    force[:, :, :, 8:] = 1.  # Floor, walls, and block must not count.
    gap[:, :, :, 8:] = 0.
    force[:, 0, 0, 1:6] = 1.
    gap[:, 0, 0, 1:6] = .00005
    force[:20, 0, 0, 1] = 0.   # Exactly 90%, including the final step.
    force[-1, 0, 0, 2] = 0.
    gap[:, 0, 0, 3] = .0002
    force[:21, 0, 0, 4] = 0.
    force[:, 0, 0, 5] = .009
    i, j, _, _, held = terminal_pairs(force, gap)
    assert list(zip(i[held[0]], j[held[0]])) == [(0, 1)]
