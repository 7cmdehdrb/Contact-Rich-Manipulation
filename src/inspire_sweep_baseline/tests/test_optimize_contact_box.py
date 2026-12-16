"""Synthetic regressions for the nine-body native experiment."""

from pathlib import Path
import sys
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import optimize_contact_box as exp


def scene():
    t = np.arange(-499, 801) / 100
    shape = len(t), 1, 9
    pose = np.zeros((*shape, 7))
    pose[..., 2] = 0.1
    pose[..., 6] = 1.0
    loads = np.zeros((*shape, 15))
    gaps = np.ones_like(loads)
    for i, j in ((0, 1), (1, 8)):
        loads[..., i, j] = loads[..., j, i] = 1.0
        gaps[..., i, j] = gaps[..., j, i] = 0.00005
    return dict(
        t=t,
        pose=pose,
        box=np.zeros((len(t), 1, 3)),
        com=np.zeros((1, 9, 7)),
        vel=np.zeros((*shape, 6)),
        normal=np.zeros((*shape, 3)),
        load=loads,
        gap=gaps,
        capacity=200,
        peak=60,
        seed=[1],
        speed=[0],
        mass=np.ones((1, 9)),
        names=list(range(9)),
        elapsed=2.0,
    )


def test_steady_and_late_relapse():
    d = scene()
    d["vel"][-250, 0, 8, 4] = 0.051
    s, cases, objects = exp.assess(d)
    assert s["passed"] == s["both"] == s["relapse"] == 1
    assert objects[8]["settle_s"] == 5.51
    assert cases[0]["hand_pairs"] == cases[0]["object_pairs"] == 1
    assert exp.assess(d, 6)[0]["passed"] == 0


@pytest.mark.parametrize(
    "reason", ["lost_hand", "lost_pair", "only_walls", "late_spike", "escaped", "gap", "no_shake_contact"]
)
def test_required_conditions(reason):
    d = scene()
    if reason == "lost_hand":
        d["load"][-1, 0, 1, 8] = d["load"][-1, 0, 8, 1] = 0.0
    if reason == "lost_pair":
        d["load"][-1, 0, 0, 1] = d["load"][-1, 0, 1, 0] = 0.0
    if reason == "only_walls":
        d["load"][..., :9] = 0.0
        d["load"][..., 9:] = 1.0
    if reason == "late_spike":
        d["vel"][-1, 0, 8, 0] = 0.00501
    if reason == "escaped":
        d["pose"][90, 0, 8, 1] = 0.121
    if reason == "gap":
        d["gap"][..., 1, 8] = 0.00011
    if reason == "no_shake_contact":
        d["load"][:500] = 0.0
    assert exp.assess(d)[0]["passed"] == 0


def test_search_reproducible_and_disjoint(tmp_path):
    def run(p):
        p.mkdir()
        items = []

        def trial(label, c, seeds, speeds, seconds):
            items.append((label, c, seeds, speeds, seconds))
            (p / label).mkdir()
            np.savez(p / label / "trace.npz", vel=0.0, pose=0.0, load=0.0, gap=0.0)
            return dict(score=float(c["p"]), passed=0, settled=0, outside=0)

        exp.search(p, trial)
        return items

    a = run(tmp_path / "one")
    assert a == run(tmp_path / "two")
    assert len(a) == 45
    assert len(set(str(c) for label, c, *_ in a if label.startswith(("g0_", "g1_", "g2_")))) == 30
    assert all(c["sleep"] == 0 for label, c, *_ in a if not label.startswith("sleep"))
    assert all(121 not in seeds for _, _, seeds, _, t in a if t < 120)
