"""Batched reset FK must preserve the full robot collision tree geometry."""
import importlib
import torch


def test_collision_tree_fk_matches_reference_across_branched_joints(load_mdp, tensor_math, tmp_path, monkeypatch):
    import warp as wp
    monkeypatch.setattr(wp.config, 'kernel_cache_dir', str(tmp_path/'warp'))
    fast = importlib.import_module('_baseline_cpu_pkg.mdp.common.prof_revision_collision_fk')
    reference = importlib.import_module('_baseline_cpu_pkg.mdp.common.prof_revision_initial_pose')
    rng = torch.Generator().manual_seed(417)
    frames = []
    for i in range(48):
        p0, p1 = torch.randn(2, 3, generator=rng)*.04
        q0, q1 = torch.randn(2, 4, generator=rng)
        q0, q1 = q0/q0.norm(), q1/q1.norm()
        frames.append((max(0, (i-1)//2), p0, q0, p1, q1,
                       None if i%4==0 else i%3, None if i%4==0 else i%12))
    model = reference.RobotCollisionModel.__new__(reference.RobotCollisionModel)
    model.frames = frames
    angles = torch.randn(129, 12, generator=rng)
    position = torch.randn(129, 3, generator=rng)
    quaternion = torch.randn(129, 4, generator=rng)
    quaternion /= quaternion.norm(dim=-1, keepdim=True)
    expected = model.link_poses(angles, position, quaternion)
    fk = fast.CollisionFK(frames, 'cpu')
    actual = fk.forward(angles, position, quaternion)
    for a,b in zip(actual, expected):
        torch.testing.assert_close(a,b,rtol=2.e-5,atol=2.e-6)
    # Same cached tree, a different (partial-reset) batch size.
    partial = fk.forward(angles[:3], position[:3], quaternion[:3])
    for a,b in zip(partial, expected):
        torch.testing.assert_close(a,b[:3],rtol=2.e-5,atol=2.e-6)
    model.links = torch.arange(0, 49, 2)
    model.center = torch.randn(len(model.links), 3, generator=rng)*.01
    model.half = torch.rand(len(model.links), 3, generator=rng)*.03
    expected_boxes = model.boxes(angles, position, quaternion)
    actual_boxes = fk.boxes(angles, position, quaternion, model.links, model.center, model.half)
    for a,b in zip(actual_boxes, expected_boxes):
        torch.testing.assert_close(a,b,rtol=2.e-5,atol=2.e-6)
