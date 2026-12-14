"""Independent moving-bin PhysX test for the eight After-Final objects.

Run with env_isaaclab and --headless. No robot, RL environment or controller is
instantiated. See report_contact_box.py for units, timing and terminal tests.
"""
import argparse
import json
import math
from pathlib import Path
import sys
import traceback

import numpy as np

TASK = "Inspire-Sweep-After-Final-v1-Pull-v4"
PRE, DRIVE = 2, 3
STANDARD = (.60, .48, .40)
TIGHT = (.27, .24, .65)


def bin_parts(inner):
    x, y, z = inner
    return {
        "floor": ((x+.06, y+.06, .03), (0, 0, -.015)),
        "west": ((.03, y+.06, z), (-(x+.03)/2, 0, z/2)),
        "east": ((.03, y+.06, z), ((x+.03)/2, 0, z/2)),
        "south": ((x, .03, z), (0, -(y+.03)/2, z/2)),
        "north": ((x, .03, z), (0, (y+.03)/2, z/2)),
        "block": ((.08, .10, .10), (0, 0, .05)),
    }


PARTS = bin_parts(STANDARD)


def tight_layout(bounds, seed):
    """Load a second layer under gravity, without initial AABB overlaps."""
    half = (bounds[:, 1]-bounds[:, 0])/2
    xy = np.zeros((8, 2))
    # Cube and bottle flank the fixed block. Cartons go either side of this row.
    xy[1, 0], xy[3, 0] = .041+half[1, 0], -.041-half[3, 0]
    row = max(.05, half[1, 1], half[3, 1])+.001
    xy[4, 1], xy[5, 1] = row+half[4, 1], -row-half[5, 1]
    # Center two pairs left/right, first pairing widest with narrowest.
    a, b, c, d = sorted((0, 2, 6, 7), key=lambda i: half[i, 0])
    for sign, (i, j) in zip((-1, 1), ((a, d), (b, c))):
        xy[i, 0], xy[j, 0] = -half[j, 0]-.0005, half[i, 0]+.0005
        xy[[i, j], 1] = sign*(max(half[i, 1], half[j, 1])+.0005)
    xy *= [(-1)**int(seed % 2), (-1)**int((seed//2) % 2)]
    centers = np.column_stack((xy, half[:, 2]))
    centers[[0, 2, 6, 7], 2] += 2*half[[1, 3, 4, 5], 2].max()+.001
    if (np.abs(xy)+half[:, :2] >= np.array(TIGHT[:2])/2).any() or (
            centers[:, 2]+half[:, 2] >= TIGHT[2]).any():
        raise ValueError(f"Seed {seed} does not fit the tight bin")
    positions = np.vstack((centers, (0., 0., .05)))
    sizes = np.vstack((half, (.04, .05, .05)))
    i, j = np.triu_indices(9, 1)
    if ((np.abs(positions[i]-positions[j])-sizes[i]-sizes[j]).max(axis=1) < .00099).any():
        raise ValueError("Tight layout has insufficient initial clearance")
    return centers-bounds.mean(axis=1)


def waveform(hz):
    """Closed horizontal path with smooth ramps. Scale to unit sampled peak speed."""
    t = np.arange(1 + DRIVE * hz) / hz
    u = np.minimum(1., np.minimum(t, DRIVE - t) / .5)
    envelope = u**3 * (10 - 15 * u + 6 * u**2)
    path = np.column_stack([np.sin(4*np.pi*t), .5*np.sin(6*np.pi*t), np.zeros_like(t)])
    path *= envelope[:, None]
    return path / (np.linalg.norm(np.diff(path, axis=0), axis=1).max() * hz)


def startup(seed, mass_scale):
    """Same uniform draws as wrench_refactor.initialize_physics for one 17-slot pool.

    Use the first of each pair of obstacle slots. Reuse the floor sample on all
    box faces. The unused target and hand never enter the simulation.
    """
    import torch
    from inspire_sweep_baseline.mdp.common import realistic_physics as p

    rng = torch.Generator().manual_seed(int(seed) + 173)
    low, high = p.MASS_LIMITS
    mass = (low + torch.rand((17, 1), generator=rng) * (high-low)) * mass_scale
    n = p.FRICTION_BUCKET_COUNT
    u = (torch.arange(n) + .5) / n
    pools = []
    for sm, ss, dm, ds in zip(p.STATIC_FRICTION_MEANS, p.STATIC_FRICTION_STDS,
                              p.DYNAMIC_FRICTION_MEANS, p.DYNAMIC_FRICTION_STDS):
        static = max(0., sm-2*ss) + u * (sm+2*ss - max(0., sm-2*ss))
        dynamic = max(0., dm-2*ds) + u[torch.randperm(n, generator=rng)] * (dm+2*ds - max(0., dm-2*ds))
        pools.append(torch.stack((static, dynamic), -1))
    floor = pools[0][torch.randint(n, (1,), generator=rng)]
    obj = pools[1][torch.randint(n, (17,), generator=rng)]
    return mass[1::2], obj[1::2], floor.expand(len(PARTS), 2)


def packed_layout(bounds, seed):
    """Resting cylinder on cube, plus three close pairs around the block."""
    half = (bounds[:, 1] - bounds[:, 0]) / 2
    x = half[:, 0]
    gap = .001
    cube_x = .04 + max(x[0], x[1]) + gap
    centers = np.array([
        (cube_x, 0., 2*half[1, 2] + .0002),
        (cube_x, 0., 0.),
        (-.04 - x[2] - gap, 0., 0.),
        (-.04 - 2*x[2] - x[3] - 2*gap, 0., 0.),
        (-x[4], .145, 0.), (x[5], -.145, 0.),
        (x[6]+gap, .145, 0.), (-x[7]-gap, -.145, 0.),
    ])
    centers[:, :2] *= [(-1)**int(seed % 2), (-1)**int((seed//2) % 2)]
    centers[:, 2] += half[:, 2]
    if (np.abs(centers[:, :2])+half[:, :2] >= [.30, .24]).any():
        raise ValueError("Packed objects too wide for bin")
    centers = np.vstack([centers, (0., 0., .05)])
    half = np.vstack([half, (.04, .05, .05)])
    for i in range(8):
        gaps = np.abs(centers[i+1:]-centers[i]) - half[i+1:] - half[i]
        if gaps.max(axis=1).min() < .00019:
            raise ValueError(f"Insufficient clearance near packed object {i}")
    return centers[:8] - bounds.mean(axis=1)


def spawn(cfg, origins, seeds, packed, *, tight=False, wall_collision=None):
    import isaaclab.sim as sim
    from pxr import UsdPhysics, Gf
    from inspire_sweep_baseline.assets import revision_spawners as assets

    paths, fixtures, filters, bounds, scales = [], [], [], [], []
    names = assets.REVISION_OBJECT_KINDS
    spawns = [cfg.scene.object_collection.rigid_objects[f"obstacle_{i*2}"].spawn.copy()
              for i in range(len(names))]
    assert tuple(sp.kind_override for sp in spawns) == names
    for sp in spawns:
        sp.rigid_props.disable_gravity = False
    base = assets._prototypes(sim.get_current_stage(), spawns[0])["bounds"]
    for b, (origin, seed) in enumerate(zip(origins, seeds)):
        parent = f"/World/trial_{b:03}"
        sim.create_prim(parent, "Xform")
        walls = []
        for name, (size, offset) in bin_parts(TIGHT if tight else STANDARD).items():
            path = f"{parent}/{name}"
            wall = sim.CuboidCfg(
                size=size, collision_props=(wall_collision or spawns[0].collision_props).copy(),
                rigid_props=sim.RigidBodyPropertiesCfg(disable_gravity=True, sleep_threshold=0.,
                                                       linear_damping=0., angular_damping=0.),
                mass_props=sim.MassPropertiesCfg(mass=1e8),
                physics_material=cfg.sim.physics_material.copy(),
            )
            root = wall.func(path, wall, translation=tuple(origin+offset))
            UsdPhysics.MassAPI(root).CreateDiagonalInertiaAttr(Gf.Vec3f(1.e8))
            excluded = UsdPhysics.FilteredPairsAPI.Apply(root).CreateFilteredPairsRel()
            for other in walls:
                excluded.AddTarget(other)
            walls.append(path)
        rng = np.random.default_rng(seed)
        cells = rng.permutation([(x, y) for x in (-.195, 0., .195)
                                 for y in (-.16, 0., .16) if x or y])
        draws = [(rng.uniform(*sp.scale_range), rng.uniform(-.09, .09)) for sp in spawns]
        if packed or tight:
            layout = tight_layout if tight else packed_layout
            positions = layout(base * np.array(draws)[:, :1, None], seed)
        trial = []
        for i, (source, xy) in enumerate(zip(spawns, cells)):
            sp = source.copy()
            scale, noise = draws[i]
            sp.scale_range = (scale, scale)
            bound = base[i] * scale
            size = bound[1] - bound[0]
            yaw = (np.pi/2 if size[1] > size[0] else 0.) + noise
            c, s = math.cos(yaw), math.sin(yaw)
            rot = np.array([[c, -s], [s, c]])
            extent = abs(rot) @ size[:2] / 2
            if np.any(extent > [.095, .078]):
                raise ValueError(f"Insufficient initial cell clearance for {names[i]} at {scale}")
            center = xy - rot @ bound[:, :2].mean(axis=0)
            pos = origin + [*center, -bound[0, 2]]
            if packed or tight:
                pos, yaw = origin + positions[i], 0.
            path = f"{parent}/obj_{i}"
            sp.func(path, sp, translation=tuple(pos),
                    orientation=(math.cos(yaw/2), 0., 0., math.sin(yaw/2)))
            kind, actual, physical = assets._prototype_cache["metadata"][path]
            assert kind == i and actual == scale and np.allclose(physical, bound)
            bounds.append(physical)
            scales.append(scale)
            trial.append(path)
        paths.extend(trial)
        fixtures.extend(walls)
        filters.extend([trial + walls] * len(trial))
    return paths, fixtures, filters, np.array(bounds), np.array(scales), names


def set_materials(view, pairs):
    import torch
    from inspire_sweep_baseline.mdp.common.realistic_physics import FrictionViewBuffer
    data = view.get_material_properties().cpu().clone()
    FrictionViewBuffer(view, data, torch.arange(view.max_shapes)).apply(
        torch.arange(view.count), pairs[:, 0], pairs[:, 1])
    actual = view.get_material_properties()[:, 0].cpu()
    torch.testing.assert_close(actual[:, :2], pairs)
    return actual.numpy().copy()


def read_contacts(view, dt):
    """Use valid offsets only. PhysX returns normal force and signed separation."""
    force, _, _, sep, count, start = view.get_contact_data(dt)
    count = count.cpu().numpy().astype(np.int64)
    start = start.cpu().numpy().astype(np.int64)
    rows, cols = np.nonzero(count)
    n = count[rows, cols]
    offsets = start[rows, cols]
    end = n.cumsum()
    if (n.sum() >= view.max_contact_data_count or (offsets < 0).any()
            or (offsets + n > view.max_contact_data_count).any()):
        raise RuntimeError("PhysX contact buffer overflow")
    pair = np.zeros(count.shape, np.float32)
    # One metre means no reported point; preserve small positive separations.
    minimum = np.ones_like(pair)
    if len(n):
        begin = end - n
        ids = np.repeat(offsets - begin, n) + np.arange(end[-1])
        signed = sep.cpu().numpy().ravel()[ids]
        pair[rows, cols] = np.add.reduceat(np.abs(force.cpu().numpy().ravel()[ids]), begin)
        minimum[rows, cols] = np.minimum.reduceat(signed, begin)
    return pair, minimum, n.sum()


def run(args):
    import torch
    import isaaclab.sim as sim
    from isaaclab_tasks.utils import load_cfg_from_registry
    from isaacsim.core.simulation_manager import SimulationManager
    import inspire_sweep_baseline  # noqa: F401
    from report_contact_box import summarize, quiet

    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if (out / "trace.npz").exists():
        raise FileExistsError(f"Use a new output directory: {out}")
    cfg = load_cfg_from_registry(TASK, "env_cfg_entry_point")
    cfg.sim.device = args.device
    if args.tight:
        cfg.sim.dt = .01
        cfg.sim.physx.solver_type = 1
    else:
        cfg.sim.dt /= args.subdivide
    dt = cfg.sim.dt
    hz = round(1/dt)
    assert np.isclose(dt*hz, 1.)
    if args.tgs:
        cfg.sim.physx.enable_external_forces_every_iteration = True
        cfg.sim.physx.min_velocity_iteration_count = 4
    if args.pgs:
        cfg.sim.physx.solver_type = 0
    if args.velocity_iterations is not None:
        cfg.sim.physx.min_velocity_iteration_count = args.velocity_iterations
    if args.external_each_iteration:
        cfg.sim.physx.enable_external_forces_every_iteration = True
    if args.position_only:
        cfg.sim.physx.max_velocity_iteration_count = 0
    if args.correlation is not None:
        cfg.sim.physx.friction_correlation_distance = args.correlation
    if args.tight and (dt != .01 or cfg.sim.physx.solver_type != 1):
        raise ValueError("Tight trials require TGS at 100 Hz")
    sim_ctx = sim.SimulationContext(cfg.sim)
    seeds = np.repeat(args.seeds, len(args.speeds))
    speeds = np.tile(args.speeds, len(args.seeds))
    b = len(seeds)
    k = math.ceil(math.sqrt(b))
    origins = np.array([((i % k - (k-1)/2)*1.8, (i // k - (k-1)/2)*1.8, 0.) for i in range(b)])
    objects = cfg.scene.object_collection.rigid_objects
    wall_collision = objects["obstacle_0"].spawn.collision_props.copy()
    overrides = dict(angular_damping=args.angular_damping,
                     max_depenetration_velocity=args.depenetration,
                     solver_position_iteration_count=args.object_position_iterations,
                     solver_velocity_iteration_count=args.object_velocity_iterations)
    # A single prototype set is shared within a stage. Set properties BEFORE construction.
    for asset in objects.values():
        for key, value in overrides.items():
            if value is not None:
                setattr(asset.spawn.rigid_props, key, value)
        if args.contact_offset is not None:
            asset.spawn.collision_props.contact_offset = args.contact_offset
    paths, fixtures, filters, bounds, scales, names = spawn(
        cfg, origins, seeds, args.packed, tight=args.tight, wall_collision=wall_collision)
    print("Spawned", b, "open boxes", names, flush=True)
    sim_ctx.reset()
    sv = SimulationManager.get_physics_sim_view()
    obj, walls = sv.create_rigid_body_view(paths), sv.create_rigid_body_view(fixtures)
    sensors = sv.create_rigid_contact_view(paths, filters, max_contact_data_count=len(paths)*128)
    assert list(obj.prim_paths) == paths and list(walls.prim_paths) == fixtures
    assert list(sensors.sensor_paths) == paths and sensors.filter_count == len(filters[0])
    assert np.array(sensors.filter_paths).reshape(len(paths), -1).tolist() == filters
    mass, friction, floor = [torch.cat(x) for x in zip(*(
        startup(seed, cfg.events.object_physics.params["mass_scale"]) for seed in seeds))]
    inertia = obj.get_inertias().cpu().clone() * (mass / obj.get_masses().cpu())
    rows = torch.arange(obj.count)
    obj.set_masses(mass, rows)
    obj.set_inertias(inertia, rows)
    torch.testing.assert_close(obj.get_masses().cpu(), mass)
    torch.testing.assert_close(obj.get_inertias().cpu(), inertia)
    assert not obj.get_disable_gravities().any()
    runtime = {}
    if args.tight:
        from pxr import PhysxSchema
        stage = sim.get_current_stage()
        for path in paths:
            api = PhysxSchema.PhysxRigidBodyAPI(stage.GetPrimAtPath(path))
            applied = dict(angular_damping=api.GetAngularDampingAttr().Get(),
                           max_depenetration_velocity=api.GetMaxDepenetrationVelocityAttr().Get(),
                           solver_position_iteration_count=api.GetSolverPositionIterationCountAttr().Get(),
                           solver_velocity_iteration_count=api.GetSolverVelocityIterationCountAttr().Get(),
                           sleep_threshold=api.GetSleepThresholdAttr().Get())
            if applied["sleep_threshold"] != 0. or any(
                    not np.isclose(applied[k], v) for k, v in overrides.items() if v is not None):
                raise ValueError(f"Unexpected rigid body parameters on {path}: {applied}")
            if runtime and runtime != applied:
                raise ValueError(f"Inconsistent body settings on {path}: {applied} vs {runtime}")
            runtime = applied
        for bodies, expected in ((obj, objects['obstacle_0'].spawn.collision_props), (walls, wall_collision)):
            np.testing.assert_allclose(bodies.get_contact_offsets()[:, 0].cpu().numpy(), expected.contact_offset, atol=1.e-7)
            np.testing.assert_allclose(bodies.get_rest_offsets()[:, 0].cpu().numpy(), expected.rest_offset, atol=1.e-7)
        print("Tight TGS body parameters", runtime, flush=True)
    materials = set_materials(obj, friction)
    floor_mat = set_materials(walls, floor)
    start = walls.get_transforms().clone()
    targets = torch.zeros_like(start[:, :6])
    indices = torch.arange(walls.count, dtype=torch.int32, device=start.device)
    drive = waveform(hz)[:, None] * speeds[None, :, None]
    shifts = torch.as_tensor(np.repeat(drive, len(PARTS), axis=1), dtype=start.dtype, device=start.device)
    inner = TIGHT if args.tight else STANDARD
    props = dict(names=np.array(names), filters=np.array([*names, *PARTS]), seed=seeds, inner_m=np.asarray(inner),
                 speed=speeds, origins=origins, dt=dt, gravity=np.array(cfg.sim.gravity),
                 scale=scales.reshape(b, 8), bounds=bounds.reshape(b, 8, 2, 3),
                 mass=mass.numpy().reshape(b, 8), inertia=inertia.numpy().reshape(b, 8, 3, 3),
                 com=obj.get_coms().cpu().numpy().copy().reshape(b, 8, 7),
                 material=materials.reshape(b, 8, 3), floor_material=floor_mat.reshape(b, -1, 3))
    # 'spawn' is the source template. Active bodies use gravity from tick one
    # and the contact-sensor helper sets sleep_threshold to zero.
    (out / "config.json").write_text(json.dumps(dict(
        task=TASK, args=vars(args), sim=cfg.sim.to_dict(), parts=bin_parts(inner), inner_m=inner,
        body_readback=runtime, fixture_collision=wall_collision.to_dict(),
        spawn=cfg.scene.object_collection.rigid_objects["obstacle_0"].spawn.to_dict(),
        active_bodies=dict(disable_gravity=False, sleep_threshold=0., properties="trace.npz"),
        fixture_mass_kg=1.e8, fixture_inertia_diagonal_kg_m2=1.e8,
        names=names, units="m, s, rad, kg, N, J", frame="world axes, box initial floor center",
        pre_s=PRE, shake_s=DRIVE, code="check_contact_box.py"), indent=2, default=str))
    samples = []
    peak_count, err, rotation_error, rest_error = 0, 0., 0., 0.
    print(f"Recording {b} cases at {hz} Hz", flush=True)
    for step in range(1, (PRE + DRIVE + args.max_post)*hz + 1):
        j = step - PRE*hz
        post = j - DRIVE*hz
        # GPU PhysX 107.3 lacks tensor kinematic targets. Servo only the
        # massive fixtures in velocity, never write an object's state.
        if 0 < j <= DRIVE*hz:
            targets[:, :3] = (start[:, :3] + shifts[j] - walls.get_transforms()[:, :3]) / dt
        else:
            targets.zero_()
        walls.set_velocities(targets, indices)
        sim_ctx.step(render=False)
        delta = (walls.get_transforms() - start).cpu().numpy()
        measured = delta[:, :3].reshape(b, -1, 3)
        rotation_error = max(rotation_error, float(np.abs(delta[:, 3:]).max()))
        if post >= 0:
            rest_error = max(rest_error, float(np.abs(measured).max()))
        expected = drive[j] if 0 < j <= DRIVE*hz else np.zeros((b, 3))
        err = max(err, float(np.abs(measured - expected[:, None]).max()))
        if not np.isfinite(delta).all() or err > 1e-5 or rotation_error > 1.e-5:
            raise RuntimeError(f"Bin path error {err} at step {step}")
        pose = obj.get_transforms().cpu().numpy().copy().reshape(b, 8, 7)
        pose[:, :, :3] -= origins[:, None]
        vel = obj.get_velocities().cpu().numpy().copy().reshape(b, 8, 6)
        normal = sensors.get_net_contact_forces(dt).cpu().numpy().copy().reshape(b, 8, 3)
        pair, separation, count = read_contacts(sensors, dt)
        peak_count = max(peak_count, int(count))
        samples.append((post/hz, measured[:, 0].copy(), pose, vel, normal,
                        pair.reshape(b, 8, -1), separation.reshape(b, 8, -1)))
        if step % hz == 0:
            print(f"t={post/hz:+.0f}s max v={np.linalg.norm(vel[..., :3], axis=-1).max():.6f} "
                  f"w={np.linalg.norm(vel[..., 3:], axis=-1).max():.6f}", flush=True)
            if post >= args.min_post*hz and quiet(np.stack([r[3] for r in samples[-2*hz:]])).all():
                break
    for key, values in zip(("t", "box", "pose", "vel", "normal", "pair_load", "separation"), zip(*samples)):
        props[key] = np.stack(values)
    samples.clear()
    props["depth"] = np.maximum(0., -props["separation"])
    # Impulse balance for unactuated, gravity-enabled COMs. Includes friction
    # and any numerical velocity corrections. Compare with direct normal data.
    dv = np.diff(props["vel"][..., :3], axis=0, prepend=np.zeros_like(props["vel"][:1, ..., :3]))
    props["contact"] = ((dv/dt - props["gravity"]) * props["mass"][..., None]).astype(np.float32)
    props.update(max_box_error_m=err, post_box_error_m=rest_error, max_box_quat_error=rotation_error,
                 peak_contacts=peak_count, capacity=sensors.max_contact_data_count)
    np.savez_compressed(out / "trace.npz", **props)
    summarize(out, props)
    print("Completed", out, flush=True)


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from isaaclab.app import AppLauncher
    from cli_args import apply_renderer_compatibility
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--speeds", type=float, nargs="+", required=True, help="Peak horizontal speeds in m/s")
    p.add_argument("--seeds", type=int, nargs="+", default=[41, 42, 43])
    layout = p.add_mutually_exclusive_group()
    layout.add_argument("--packed", action="store_true", help="Sustained contact with one stacked pair")
    layout.add_argument("--tight", action="store_true", help="Compact two-layer bin, fixed TGS and 10 ms")
    p.add_argument("--angular-damping", type=float, help="Optional test-only damping in 1/s")
    p.add_argument("--depenetration", type=float, help="Object max depenetration velocity in m/s")
    p.add_argument("--contact-offset", type=float, help="Object contact offset in m, fixtures unchanged")
    p.add_argument("--object-position-iterations", type=int, choices=range(1, 65), metavar="N")
    p.add_argument("--object-velocity-iterations", type=int, choices=range(1, 17))
    p.add_argument("--external-each-iteration", action="store_true")
    p.add_argument("--position-only", action="store_true", help="Scene clamp: zero extra velocity iterations")
    p.add_argument("--correlation", type=float, help="Scene friction correlation distance in m")
    p.add_argument("--subdivide", type=int, default=1, choices=(1, 2, 4))
    solver = p.add_mutually_exclusive_group()
    solver.add_argument("--tgs", action="store_true", help="External forces each TGS iteration and min. 4 velocity iterations")
    solver.add_argument("--pgs", action="store_true", help="Use PGS in the diagnostic only")
    p.add_argument("--velocity-iterations", type=int, choices=range(1, 17),
                   help="Override the minimum number of PhysX velocity iterations")
    p.add_argument("--min-post", type=int, default=30, help="Seconds to observe before allowing early stop")
    p.add_argument("--max-post", type=int, default=30, help="Censor time if still moving, in seconds")
    AppLauncher.add_app_launcher_args(p)
    args = p.parse_args()
    if args.tight and (args.pgs or args.subdivide != 1):
        p.error("--tight requires TGS and dt=0.01")
    if args.position_only and (args.tgs or args.velocity_iterations or args.pgs):
        p.error("Position-only clamp requires TGS and minimum velocity iterations of zero")
    if any(v is not None and not 0 < v < float("inf") for v in (args.contact_offset, args.depenetration, args.correlation)):
        p.error("Offsets, correlation distance and depenetration speed must be finite and positive")
    if args.angular_damping is not None and not 0 <= args.angular_damping < float("inf"):
        p.error("Angular damping must be finite and nonnegative")
    if not 2 <= args.min_post <= args.max_post or not all(0 <= x <= 4 for x in args.speeds):
        p.error("Require 2 <= min-post <= max-post and finite speeds in [0,4] m/s")
    apply_renderer_compatibility(args)
    app = AppLauncher(args).app
    try:
        run(args)
    except BaseException:
        traceback.print_exc()
        raise
    finally:
        # Unsubscribe Lab's standalone render-on-stop callback before closing Kit.
        from isaaclab.sim import SimulationContext
        SimulationContext.clear_instance()
        app.close()


if __name__ == "__main__":
    main()
