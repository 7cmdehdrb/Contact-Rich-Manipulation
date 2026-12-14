"""CPU checks for the independent bin experiment. No Isaac Sim startup."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from check_contact_box import packed_layout, waveform
from report_contact_box import kinetic, oscillation, quiet, settlement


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
