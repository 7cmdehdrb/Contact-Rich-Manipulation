"""Short-call domain boundaries and event-cost accounting, without PhysX."""
import importlib
import torch


def test_short_100k_commands_respect_distance_and_physical_shelf(load_mdp):
    module = importlib.import_module('_baseline_cpu_pkg.mdp.common.prof_revision_layout')
    n = 100000
    layout = module.ProfRevisionShortLayout.__new__(module.ProfRevisionShortLayout)
    layout.bounds = torch.tensor([[[-.04, -.04, 0.], [.04, .04, .10]]]).expand(n, 17, 2, 3)
    layout.workspace_inset, layout.spawn_extra_inset = .02, .06
    start, goal = layout.sample_commands(torch.arange(n), torch.Generator().manual_seed(51))
    distance = (goal-start).norm(dim=-1)
    assert (distance >= .05-1e-6).all() and (distance <= .10+1e-6).all()
    # Independent shelf half-extents minus radius, edge margin and workspace inset.
    assert (goal.abs()+.04 <= torch.tensor([.16, .46])+1e-6).all()
    assert (start.abs() <= torch.tensor([.06, .36])+1e-6).all()


def test_short_boundary_rays_never_clip_below_minimum(load_mdp):
    m = importlib.import_module('_baseline_cpu_pkg.mdp.common.prof_revision_layout')
    n = 20000
    start = torch.tensor([.1199, .4199]).expand(n, 2)
    low, high = torch.tensor([-.12, -.42]).expand(n, 2), torch.tensor([.12, .42]).expand(n, 2)
    goal = m.sample_wide_goals(start, low, high, .05, torch.linspace(0., .999999, n),
                                torch.ones(n), maximum=.10)
    assert (goal >= low-1e-6).all() and (goal <= high+1e-6).all()
    assert ((goal-start).norm(dim=-1) >= .05-1e-6).all()


def test_maximum_displacement_cost_telescopes_and_never_refunds(load_mdp):
    m = importlib.import_module('_baseline_cpu_pkg.mdp.common.prof_revision_obstacle_protection')
    # Excursion, return, repetition inside the old envelope, then further damage.
    path = torch.tensor([0., .009, .015, .002, .014, .02, .01, .03], dtype=torch.float64)
    maximum = path.cummax(0).values
    costs = -8*(m.displacement_potential(maximum[1:])-m.displacement_potential(maximum[:-1]))
    torch.testing.assert_close(costs, torch.tensor([0., -2., 0., 0., -6., 0., -24.], dtype=torch.float64))
    assert abs(float(costs.sum())+32.) < 1e-10
    # Number of control steps changes neither damage nor the undiscounted sum.
    for steps in (2, 21, 201):
        potential = m.displacement_potential(torch.linspace(0., .03, steps, dtype=torch.float64))
        assert abs(float((-8*potential.diff()).sum())+32.) < 1e-10


def test_obb_reset_uses_source_mapping_and_partial_reset(load_mdp, make_env):
    from types import SimpleNamespace
    m = importlib.import_module('_baseline_cpu_pkg.mdp.common.prof_revision_obstacle_protection')
    env = make_env(2)
    data = env.scene['object_collection'].data
    data.object_link_pos_w = torch.zeros(2, 17, 3)
    data.object_link_quat_w = torch.zeros(2, 17, 4)
    data.object_link_quat_w[..., 0] = 1
    env._obb_sources = torch.arange(1, 17).expand(2, 16).clone().flip(1)
    env._obb_valid = torch.ones(2, 16, dtype=torch.bool)
    env._obb_obstacle_pos_w = torch.zeros(2, 16, 3)
    env._obb_obstacle_pos_w[..., 0] = .02
    env._active_object_mask = torch.ones(2, 17, dtype=torch.bool)
    env.cfg = SimpleNamespace(sim=SimpleNamespace(gravity=(0., 0., -9.81)))
    objects = env.scene['object_collection']
    objects.root_physx_view = SimpleNamespace(get_masses=lambda: torch.ones(34, 1))
    objects.reshape_view_to_data = lambda x: x.reshape(17, 2, 1).transpose(0, 1)
    for i in range(16):
        env.scene[f'obstacle_load_{i}'] = SimpleNamespace(contact_physx_view=None)
    state = m.ObstacleProtection(env)
    state.reset(torch.tensor([0, 1]))
    torch.testing.assert_close(state.local[..., 0], torch.full((2, 16), .02))
    assert state.sources[0, 0] == 16
    state.maximum[1] = .03
    env._obb_valid[0, 0] = False
    state.reset(torch.tensor([0]))
    assert not state.valid[0, 0]
    torch.testing.assert_close(state.maximum[1], torch.full((16,), .03))


def test_reused_hand_is_rejected_when_new_target_overlaps_it(load_mdp, monkeypatch):
    from types import SimpleNamespace
    m = importlib.import_module('_baseline_cpu_pkg.mdp.common.prof_revision_initial_pose')
    calls = []
    env = SimpleNamespace(num_envs=2, device='cpu', _goal_reset_rng=torch.Generator().manual_seed(5))
    env._revision_bounds_t = torch.tensor([[-.04, -.04, -.04], [.04, .04, .04]]).expand(2, 17, 2, 3)
    def clear(low, high, obj_low, obj_high, active):
        return ~((high[:, :, None] > obj_low[:, None]) & (low[:, :, None] < obj_high[:, None])).all(-1).any((1, 2))
    env._initial_pose_collision = SimpleNamespace(hand_boxes=torch.tensor([True]),
        clear_boxes=clear, lane_clear=lambda *a: torch.ones(len(a[0]), dtype=torch.bool),
        shelf_low=torch.zeros(1, 3), shelf_high=torch.zeros(1, 3))
    monkeypatch.setattr(m, 'swept_hand_shelf_clear', lambda low, *a: torch.ones(len(low), dtype=torch.bool))
    def fresh(env, ids, target, *a):
        calls.append(ids.tolist())
        n = len(ids)
        pose = {key: torch.zeros(n, size) for key, size in
                [('pose', 3), ('angles', 6), ('quat', 4), ('hand', 6), ('drive', 6), ('rpy', 3)]}
        pose.update(pe=torch.zeros(n), re=torch.zeros(n), condition=torch.ones(n),
                    complete=torch.ones(n, dtype=torch.bool), tested=n,
                    collision_low=torch.full((n, 1, 3), -.02), collision_high=torch.full((n, 1, 3), .02))
        for attr, key in [('_initial_pose_selected_quat_base','quat'), ('_initial_pose_hand_targets','hand'),
                           ('_initial_pose_hand_drive','drive'), ('_initial_pose_rpy','rpy')]:
            setattr(env, attr, torch.zeros(2, pose[key].shape[-1]))
        return pose, {'eef': torch.zeros(n, 2)}
    monkeypatch.setattr(m, 'select_hand_start', fresh)
    ids, outside = torch.arange(2), torch.zeros(2, dtype=torch.bool)
    target, goal = torch.full((2, 3), .2), torch.full((2, 2), .3)
    values = (torch.zeros(2, 3),)*2+(torch.zeros(2, 4), torch.zeros(2, 3), torch.zeros(2, 4), torch.zeros(2, 4))
    m.select_reusable_hand_start(env, ids, target, goal, *values, {}, outside)
    calls.clear()
    target[0] = 0.  # Previous hand bounds now overlap the NEW target.
    pose, _ = m.select_reusable_hand_start(env, ids, target, goal, *values, {}, outside)
    assert calls == [[0]]
    assert pose['reused'] == 1
