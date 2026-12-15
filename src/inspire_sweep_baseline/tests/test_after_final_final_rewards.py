"""Compare the mixed command batch against the reference reach functions."""
import importlib
from types import SimpleNamespace

import pytest
import torch


@pytest.mark.parametrize('dt', [.01, .02])
def test_pull_reaching_only_for_selected_rows(load_mdp, dt):
    reward = importlib.import_module('_baseline_cpu_pkg.mdp.reward_functions.after_final_final')
    mask = torch.tensor([True, False, True, False, True, True])
    delta = torch.tensor([.01, .01, -.01, -.01, 0., 0.])
    env = SimpleNamespace(
        step_dt=dt, _pull_episode=mask, _stabilize_state=SimpleNamespace(reach_delta=delta),
        _pull_gap=torch.tensor([.005, .005, .10, .10, .15, .16]),
        _pull_best_gap=torch.full_like(delta, .15),
    )
    actual = reward.direction_reaching(env, .5) * 9.8 * dt
    torch.testing.assert_close(actual, torch.where(mask, 4.9 * delta, 9.8 * delta))
    paid = reward.pull_finger_reaching(env) * 15 * dt
    torch.testing.assert_close(paid, torch.tensor([2.175, 0., .75, 0., 0., 0.]))
    # Moving away and back to a previous record must not pay again.
    saved = env._pull_gap.clone()
    env._pull_gap.fill_(.15)
    assert not reward.pull_finger_reaching(env).any()
    env._pull_gap.copy_(saved)
    assert not reward.pull_finger_reaching(env).any()
    env._pull_gap.zero_()
    torch.testing.assert_close(
        paid + reward.pull_finger_reaching(env) * 15 * dt, 2.175 * mask.float())
