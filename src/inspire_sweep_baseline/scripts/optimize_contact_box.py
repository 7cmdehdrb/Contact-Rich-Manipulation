"""Standalone Isaac Lab contact optimization with a freely tumbling, open Inspire hand.

Run with env_isaaclab, --headless --output NEW_DIR. No policy, robot actuation or training.
"""

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from functools import lru_cache

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import check_contact_box as box
from report_contact_box import norm, rotate, write_csv

# (Scene, body) settings. Offsets on fixtures stay at 1 mm. TGS and dt never vary.
DT = 0.01
BASE = dict(
    p=16,
    v=1,
    ext=False,
    corr=0.00625,
    friction=0.04,
    bounce=0.2,
    stab=False,
    st=0.00001,
    ccd=False,
    gyro=False,
    dep=5.0,
    impulse=None,
    ld=0.0,
    ad=0.05,
    sleep=0.0,
    vmax=1000.0,
    wmax=1000.0,
    offset=0.001,
    gpu="stock",
    det=False,
    clamp=False,
)
EX = dict(BASE, ext=True, v=0, dep=1.0, offset=0.005)
GPU = [
    "gpu_max_rigid_contact_count",
    "gpu_max_rigid_patch_count",
    "gpu_found_lost_pairs_capacity",
    "gpu_found_lost_aggregate_pairs_capacity",
    "gpu_total_aggregate_pairs_capacity",
    "gpu_collision_stack_size",
    "gpu_heap_capacity",
    "gpu_temp_buffer_capacity",
    "gpu_max_num_partitions",
]
PACK = dict(
    stock=None,
    medium=[2**21, 2**17, 2**19, 2**20, 2**16, 2**25, 2**25, 2**23, 8],
    compact=[2**19, 2**15, 2**17, 2**18, 2**15, 2**24, 2**24, 2**22, 4],
)


@lru_cache(maxsize=1)
def hand_geometry():
    """Compound of one convex hull per collision link in the asset's authored pose."""
    from pxr import Usd, UsdGeom, UsdPhysics
    from scipy.spatial import ConvexHull
    from inspire_sweep_baseline.assets.robot import ROBOT_USD_PATH, HAND_CONTACT_BODY_NAMES

    src = Usd.Stage.Open(str(ROBOT_USD_PATH))
    cache = UsdGeom.XformCache()
    mass, clouds = {}, {}
    for prim in Usd.PrimRange.Stage(src, Usd.TraverseInstanceProxies()):
        parts = str(prim.GetPath()).split("/")
        if len(parts) < 3 or parts[2] not in HAND_CONTACT_BODY_NAMES:
            continue
        link = parts[2]
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            mass[link] = UsdPhysics.MassAPI(prim).GetMassAttr().Get()
        if "collisions" in parts and prim.IsA(UsdGeom.Mesh):
            vertices = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), dtype=float)
            m = np.array(cache.GetLocalToWorldTransform(prim))
            clouds.setdefault(link, []).append(vertices @ m[:3, :3] + m[3, :3])
    assert set(mass) == set(clouds) == set(HAND_CONTACT_BODY_NAMES), (list(mass), list(clouds))
    clouds = {n: np.vstack(x) for n, x in clouds.items()}
    xyz = np.vstack(list(clouds.values()))
    # Align long direction to X, keep original scale if possible.
    scale = min(1.0, 0.245 / np.ptp(xyz[:, 1]), 0.215 / np.ptp(xyz[:, 0]))
    center = (xyz.min(0) + xyz.max(0)) / 2
    meshes = {}
    for name, x in clouds.items():
        pts = ((x - center) * scale)[:, [1, 0, 2]] * [1, -1, 1]
        h = ConvexHull(pts)
        face = h.simplices.copy()
        a, b, c = pts[face].transpose(1, 0, 2)
        neg = (np.cross(b - a, c - a) * h.equations[:, :3]).sum(1) < 0
        face[neg] = face[neg, ::-1]
        ids, indices = np.unique(face.ravel(), return_inverse=True)
        meshes[name] = (pts[ids].astype("f"), indices.astype("i"))
    size = np.ptp(xyz, 0)[[1, 0, 2]] * scale
    print("HAND", len(meshes), size, scale, sum(mass.values()), flush=True)
    return meshes, size, scale, sum(mass.values())


def add_hand(sim, origins, paths, bounds, asset):
    from pxr import UsdGeom, UsdPhysics, PhysxSchema
    import inspire_sweep_baseline.assets.revision_spawners as assets

    meshes, size, scale, kg = hand_geometry()
    stage = sim.get_current_stage()
    hands = []
    for j, origin in enumerate(origins):
        z = max(
            stage.GetPrimAtPath(path).GetAttribute("xformOp:translate").Get()[2] + bounds[k, 1, 2]
            for k, path in enumerate(paths)
            if k // 8 == j
        )
        pos = origin + [0.0, 0.0, z + size[2] * 0.5 + 0.006]
        assert pos[2] + size[2] * 0.5 < box.TIGHT[2]
        path = f"/World/trial_{j:03}/hand"
        root = sim.create_prim(path, "Xform", translation=tuple(pos))
        for name, (verts, indices) in meshes.items():
            m = UsdGeom.Mesh.Define(stage, path + "/" + name)
            m.CreatePointsAttr(verts)
            m.CreateFaceVertexCountsAttr(np.full(len(indices) // 3, 3, dtype="i"))
            m.CreateFaceVertexIndicesAttr(indices)
            m.CreateSubdivisionSchemeAttr("none")
            m.CreateDisplayColorAttr([(0.14, 0.48, 0.58) if "sensor" in name else (0.81, 0.84, 0.86)])
            UsdPhysics.CollisionAPI.Apply(m.GetPrim())
            UsdPhysics.MeshCollisionAPI.Apply(m.GetPrim()).CreateApproximationAttr("convexHull")
            PhysxSchema.PhysxCollisionAPI.Apply(m.GetPrim()).CreateContactOffsetAttr(
                asset.collision_props.contact_offset
            )
            PhysxSchema.PhysxCollisionAPI(m.GetPrim()).CreateRestOffsetAttr(0.0)
        props = asset.rigid_props.copy()
        props.disable_gravity = False
        sim.define_rigid_body_properties(path, props)
        sim.define_mass_properties(path, sim.MassPropertiesCfg(mass=kg))
        sim.activate_contact_sensors(path)
        assets._bind_shared_material(root, "Tool", 0.585, asset.friction_defaults)
        hands.append(path)
    return hands


def configure(cfg, c):
    cfg.sim.dt = DT
    ph = cfg.sim.physx
    ph.solver_type = 1
    ph.min_position_iteration_count, ph.max_position_iteration_count = (c["p"], c["p"]) if c["clamp"] else (1, 255)
    ph.min_velocity_iteration_count = 0
    ph.max_velocity_iteration_count = 0 if not c["v"] else (c["v"] if c["clamp"] else 255)
    ph.enable_external_forces_every_iteration = c["ext"]
    ph.friction_correlation_distance = c["corr"]
    ph.friction_offset_threshold = c["friction"]
    ph.bounce_threshold_velocity = c["bounce"]
    ph.enable_stabilization = c["stab"]
    ph.enable_ccd = c["ccd"]
    ph.enable_enhanced_determinism = c["det"]
    if PACK[c["gpu"]]:
        for key, val in zip(GPU, PACK[c["gpu"]]):
            setattr(ph, key, val)
    objects = cfg.scene.object_collection.rigid_objects
    wall = objects["obstacle_0"].spawn.collision_props.copy()
    for obj in objects.values():
        a = obj.spawn
        a.collision_props.contact_offset = c["offset"]
        rb = a.rigid_props
        rb.solver_position_iteration_count = c["p"]
        rb.solver_velocity_iteration_count = c["v"] or 1
        rb.max_depenetration_velocity = c["dep"]
        rb.linear_damping = c["ld"]
        rb.angular_damping = c["ad"]
        rb.max_linear_velocity = c["vmax"]
        rb.max_angular_velocity = c["wmax"]
        rb.max_contact_impulse = c["impulse"]
        rb.enable_gyroscopic_forces = c["gyro"]
        rb.stabilization_threshold = c["st"]
    return wall, objects["obstacle_0"].spawn


def usd_values(prim, prefix):
    result = {}
    for attr in prim.GetAttributes():
        if attr.GetName().startswith(prefix):
            value = attr.Get()
            if isinstance(value, float) and not math.isfinite(value):
                value = str(value)
            result[attr.GetName()] = value
    return result


def measure(c, seeds, speeds, seconds, out):
    import torch
    import isaaclab.sim as sim
    from isaaclab_tasks.utils import load_cfg_from_registry
    from isaacsim.core.simulation_manager import SimulationManager
    from pxr import PhysxSchema

    cfg = load_cfg_from_registry(box.TASK, "env_cfg_entry_point")
    wall, asset = configure(cfg, c)
    ctx = sim.SimulationContext(cfg.sim)
    seeds, speeds = np.repeat(seeds, len(speeds)), np.tile(speeds, len(seeds))
    n = len(seeds)
    origins = np.array([((j % 5 - 2) * 1.8, (j // 5 - 2) * 1.8, 0.0) for j in range(n)])
    paths, fixtures, _, bounds, scales, names = box.spawn(
        cfg, origins, seeds, False, tight=True, wall_collision=wall
    )
    hands = add_hand(sim, origins, paths, bounds, asset)
    stage = sim.get_current_stage()
    for path in paths + hands:
        api = PhysxSchema.PhysxRigidBodyAPI(stage.GetPrimAtPath(path))
        api.CreateEnableCCDAttr(c["ccd"])
        api.CreateSleepThresholdAttr(c["sleep"])
    scene = stage.GetPrimAtPath(cfg.sim.physics_prim_path)
    ctx.reset()
    readout = usd_values(scene, "physxScene:")
    sv = SimulationManager.get_physics_sim_view()
    allpaths = [q for j, h in enumerate(hands) for q in paths[j * 8 : j * 8 + 8] + [h]]
    obj = sv.create_rigid_body_view(allpaths)
    walls = sv.create_rigid_body_view(fixtures)
    assert list(obj.prim_paths) == allpaths and list(walls.prim_paths) == fixtures
    assert obj.max_shapes == 30, obj.max_shapes
    filters = [allpaths[j * 9 : j * 9 + 9] + fixtures[j * 6 : j * 6 + 6] for j in range(n) for _ in range(9)]
    contacts = sv.create_rigid_contact_view(allpaths, filters, max_contact_data_count=n * 2048)
    print("CONTACT", contacts.sensor_count, contacts.filter_count, contacts.sensor_paths[:12], flush=True)
    assert list(contacts.sensor_paths) == allpaths and contacts.filter_count == 15
    assert np.asarray(contacts.filter_paths).reshape(-1, 15).tolist() == filters
    masses, friction, floor = [
        torch.stack(a)
        for a in zip(*(box.startup(s, cfg.events.object_physics.params["mass_scale"]) for s in seeds))
    ]
    kg = hand_geometry()[-1]
    mass = torch.cat((masses, torch.full((n, 1, 1), kg)), 1).reshape(-1, 1)
    friction = torch.cat((friction, torch.tensor([[[0.585, 0.468]]]).repeat(n, 1, 1)), 1).reshape(-1, 2)
    inertia = obj.get_inertias().cpu().clone() * (mass / obj.get_masses().cpu())
    ids = torch.arange(obj.count)
    obj.set_masses(mass, ids)
    obj.set_inertias(inertia, ids)
    torch.testing.assert_close(obj.get_masses().cpu(), mass)
    assert not obj.get_disable_gravities().any()
    mats = box.set_materials(obj, friction)
    floor_mats = box.set_materials(walls, floor.reshape(-1, 2))
    np.testing.assert_allclose(obj.get_contact_offsets().cpu().numpy()[8::9], c["offset"], atol=1e-7)
    start = walls.get_transforms().clone()
    target = torch.zeros_like(start[:, :6])
    idx = torch.arange(walls.count, device=start.device, dtype=torch.int32)
    drive = box.waveform(100)[:, None] * speeds[None, :, None]
    shifts = torch.as_tensor(np.repeat(drive, 6, axis=1), device=start.device, dtype=start.dtype)
    t = np.arange(-499, seconds * 100 + 1) / 100
    store = dict(
        t=t,
        seed=seeds,
        speed=speeds,
        names=np.array([*names, "InspireHand"]),
        mass=mass.numpy().reshape(n, 9),
        material=mats.reshape(n, 9, 3),
        floor_material=floor_mats,
        scale=scales.reshape(n, 8),
        inertia=inertia.numpy().reshape(n, 9, 9),
        com=obj.get_coms().cpu().numpy().reshape(n, 9, 7),
    )
    for key, shape in dict(pose=(9, 7), vel=(9, 6), normal=(9, 3), load=(9, 15), gap=(9, 15), box=(3,)).items():
        store[key] = np.empty((len(t), n, *shape), np.float32)
    (out / "config.json").write_text(
        json.dumps(
            dict(
                param=c,
                physx=cfg.sim.physx.to_dict(),
                actual=readout,
                hand_size=hand_geometry()[1].tolist(),
                hand_scale=hand_geometry()[2],
                hand_mass=kg,
                dt=DT,
                bodies=[usd_values(stage.GetPrimAtPath(q), "physxRigidBody:") for q in allpaths[:9]],
            ),
            indent=2,
            default=str,
            allow_nan=False,
        )
    )
    peak = 0
    before = time.perf_counter()
    for k in range(len(t)):
        j = k - 199
        if 0 < j <= 300:
            target[:, :3] = (start[:, :3] + shifts[j] - walls.get_transforms()[:, :3]) / DT
        else:
            target.zero_()
        walls.set_velocities(target, idx)
        ctx.step(render=False)
        delta = (walls.get_transforms() - start).cpu().numpy().reshape(n, 6, 7)
        expected = drive[j] if 0 < j <= 300 else drive[0]
        if np.max(np.abs(delta[:, :, :3] - expected[:, None])) > 1.0e-5 or np.abs(delta[:, :, 3:]).max() > 1.0e-5:
            raise ValueError("Box motion error")
        store["box"][k] = delta[:, 0, :3]
        store["pose"][k] = obj.get_transforms().cpu().numpy().reshape(n, 9, 7)
        store["pose"][k, :, :, :3] -= origins[:, None]
        store["vel"][k] = obj.get_velocities().cpu().numpy().reshape(n, 9, 6)
        store["normal"][k] = contacts.get_net_contact_forces(DT).cpu().numpy().reshape(n, 9, 3)
        pair, gap, count = box.read_contacts(contacts, DT)
        store["load"][k] = pair.reshape(n, 9, 15)
        store["gap"][k] = gap.reshape(n, 9, 15)
        peak = max(peak, count)
    store.update(peak=peak, capacity=contacts.max_contact_data_count, elapsed=time.perf_counter() - before)
    return store


def assess(a, stop=None):
    """One loss per box. A failure to retain contact cannot earn a pass."""
    end = len(a["t"]) if stop is None else int((stop + 5) * 100)
    t = a["t"][:end]
    tail = t > t[-1] - 2
    active = t > -3
    drive = active & (t <= 0)
    vel = a["vel"][:end]
    pose = a["pose"][:end].astype(float)
    load = a["load"][:end]
    gap = a["gap"][:end]
    normal = a["normal"][:end]
    for arr in (vel, pose, load, gap, normal):
        assert np.isfinite(arr).all()
    assert int(a["peak"]) < int(a["capacity"])
    np.testing.assert_allclose(load[..., :9], load[..., :9].swapaxes(-1, -2), atol=0.002, rtol=0.0001)
    np.testing.assert_allclose(norm(np.diff(a["box"][:end], axis=0)).max(0) / DT, a["speed"], atol=0.00011)
    assert np.abs(a["box"][:end][t >= 0]).max() < 1e-5
    com = pose[..., :3] + rotate(pose[..., 3:], a["com"][..., :3])
    local = com - a["box"][:end, :, None, :]
    outside = (
        (abs(local[..., 0]) > 0.135) | (abs(local[..., 1]) > 0.12) | (local[..., 2] < 0) | (local[..., 2] > 0.65)
    ).any(0)
    v, w = norm(vel[..., :3]), norm(vel[..., 3:])
    good = (v <= 0.005) & (w <= 0.05)
    quiet = good[tail].all(0)
    q = pose[-201:, ..., 3:]
    q = q / norm(q)[..., None]
    wp = 2 * np.arccos(np.minimum(1.0, abs((q[1:] * q[:-1]).sum(-1)))) / DT
    vp = norm(np.diff(com[-201:], axis=0)) / DT
    stable_pose = ((vp <= 0.005) & (wp <= 0.05)).all(0)
    last = np.where(good[t > 0], 0.0, t[t > 0, None, None]).max(0)
    rms_v = np.sqrt((v[tail] ** 2).mean(0))
    rms_w = np.sqrt((w[tail] ** 2).mean(0))
    depth = np.maximum(0, -gap[active].min((0, 3))) * 1e3
    contact = (load[tail, :, :, :9] > 0.01) & (gap[tail, :, :, :9] <= 0.0001)
    pairs = np.triu(contact[-1] & (contact.sum(0) >= 180), 1)
    objpairs = pairs[:, :8, :8].sum((1, 2))
    handpairs = pairs[:, :8, 8].sum(1)
    handload = load[:, :, 8, :8].sum(-1)
    handtime = (handload[drive] > 0.01).sum(0) * DT
    impact = load.sum(-1) > 2 * 9.81 * a["mass"]
    after = impact.copy()
    for j in range(1, 4):
        after[j:] |= impact[:-j]
    rise = np.where(active[:, None, None] & after, vel[..., 2], 0.0).max(0)
    support = (objpairs > 0) & (handpairs > 0) & (handtime > 0) & (~outside.any(1))
    valid = support & quiet.all(1)
    # Recurrence after a prior 2 s quiet window, including brief recurrences.
    g = good[t > 0]
    cs = np.cumsum(np.concatenate((np.zeros_like(g[:1]), ~g)), axis=0)
    ever = np.maximum.accumulate((cs[200:] - cs[:-200]) == 0, axis=0)
    relapse = (ever[:-1] & ~g[200:]).any(0)
    peak = rise.max(1)
    # Fixed scales, no normalization to the best candidate. Penalize the worst body.
    jitter = np.log1p(np.maximum(rms_v / 0.005, rms_w / 0.05).max(1))
    loss = (
        10 * outside.any(1)
        + 3 * (~support)
        + 1.5 * (~valid)
        + 2 * (~quiet).mean(1)
        + 0.7 * (~stable_pose).mean(1)
        + 0.8 * relapse.mean(1)
        + 0.7 * jitter
        + 0.6 * last.max(1) / t[-1]
        + 0.9 * peak
        + 0.25 * depth.max(1) / 20
    )
    rows, objects = [], []
    for j in range(len(a["seed"])):
        key = dict(seed=int(a["seed"][j]), speed=float(a["speed"][j]))
        rows.append(
            dict(
                **key,
                loss=float(loss[j]),
                passed=int(valid[j]),
                settled=int(quiet[j].sum()),
                pose_pass=int(stable_pose[j].sum()),
                both=int(valid[j] and stable_pose[j].all()),
                outside=int(outside[j].sum()),
                relapse=int(relapse[j].sum()),
                hand_pairs=int(handpairs[j]),
                object_pairs=int(objpairs[j]),
                hand_s=float(handtime[j]),
                hand_N=float(handload[active, j].max()),
                settle_s=float(last[j].max()) if quiet[j].all() else None,
                impact=float(peak[j]),
                depth_mm=float(depth[j].max()),
                tail_depth_mm=float(max(0, -gap[tail, j].min() * 1000)),
                v_rms=float(rms_v[j].max() * 1000),
                w_rms=float(rms_w[j].max()),
            )
        )
        for i, name in enumerate(a["names"]):
            objects.append(
                dict(
                    **key,
                    body=str(name),
                    settled=int(quiet[j, i]),
                    pose_pass=int(stable_pose[j, i]),
                    settle_s=float(last[j, i]) if quiet[j, i] else None,
                    relapse=int(relapse[j, i]),
                    outside=int(outside[j, i]),
                    v_rms_mm_s=float(rms_v[j, i] * 1000),
                    w_rms_rad_s=float(rms_w[j, i]),
                    depth_mm=float(depth[j, i]),
                    impact=float(rise[j, i]),
                    peak_normal_N=float(norm(normal[active, j, i]).max()),
                    peak_speed=float(v[active, j, i].max()),
                    peak_omega=float(w[active, j, i].max()),
                )
            )
    summary = dict(
        seconds=float(t[-1]),
        boxes=len(rows),
        score=float(loss.mean() + 0.2 * np.quantile(loss, 0.9)),
        step_ms=float(a["elapsed"] * 1000 / len(a["t"])),
        max_contacts=int(a["peak"]),
        capacity=int(a["capacity"]),
    )
    for key in ["passed", "settled", "pose_pass", "both", "outside", "relapse"]:
        summary[key] = sum(r[key] for r in rows)
    for key in ["impact", "depth_mm", "tail_depth_mm", "v_rms", "w_rms", "hand_N"]:
        summary[key] = max(r[key] for r in rows)
    summary["hand_boxes"] = int((handpairs > 0).sum())
    summary["object_boxes"] = int((objpairs > 0).sum())
    summary["hand_quiet"] = int(quiet[:, 8].sum())
    summary["all_hand_hit"] = bool((handtime > 0).all())
    return summary, rows, objects


# Categorical cross entropy. Search feasible combinations only. Stock and compact
# buffers are compared with matched physics, not allowed to win by dropping contacts.
SPACE = dict(
    p=[8, 16, 24, 32, 48, 64],
    v=[0, 1, 2, 4],
    ext=[True, False],
    corr=[0.001, 0.0025, 0.004, 0.00625, 0.01, 0.015],
    friction=[0.005, 0.01, 0.02, 0.04],
    bounce=[0.1, 0.2, 0.5],
    stab=[False, True],
    st=[1e-6, 1e-5, 0.0001],
    gyro=[False, True],
    dep=[0.35, 0.6, 1.0, 1.5, 2.0, 3.0],
    impulse=[None, 5.0, 10.0, 20.0],
    ld=[0.0, 0.02, 0.1, 0.25],
    ad=[0.05, 0.2, 0.5, 1.0, 2.0],
    det=[False, True],
    vmax=[10.0, 1000.0],
    wmax=[120.0, 1000.0],
    clamp=[False, True],
)


def search(root, trial):
    rng = np.random.default_rng(20261215)
    weights = {k: np.full(len(vals), 1 / len(vals)) for k, vals in SPACE.items()}
    for k, p0 in [("ext", 0.78), ("v", 0.60), ("impulse", 0.55), ("stab", 0.7)]:
        weights[k][1:] = (1 - p0) / (len(weights[k]) - 1)
        weights[k][0] = p0
    history = []

    def test(label, c, phase="screen"):
        seeds, speeds, seconds = dict(
            screen=([41, 42, 43], [0, 1.5, 3], 8),
            check=([91, 92, 93], [0, 1.0862, 1.5, 2.0, 2.5, 3.0], 20),
            final=([121, 122, 123], [0, 1.0862, 1.5, 2.0, 2.5, 3.0], 120),
        )[phase]
        res = trial(label, c, seeds, speeds, seconds)
        rec = dict(label=label, phase=phase, **res, **c)
        history.append(rec)
        write_csv(root / "results.csv", history)
        print("RESULT", label, round(res["score"], 3), res["passed"], res["settled"], res["outside"], flush=True)
        return res["score"]

    def sample():
        c = {**EX, **{k: vals[rng.choice(len(vals), p=weights[k])] for k, vals in SPACE.items()}}
        if not c["stab"]:
            c["st"] = EX["st"]
        return c

    pool = []
    test("base", BASE)
    test("ex0", EX)
    for g in range(3):
        for i in range(10):
            c = sample()
            if g == 0 and i == 0:
                c = dict(EX, p=64, ad=2.0)
            while c == EX or any(c == x[2] for x in pool):
                c = sample()
            label = f"g{g}_{i:02}"
            pool.append((test(label, c), label, c))
        elite = sorted(pool)[:5]
        for k, vals in SPACE.items():
            counts = np.array([sum(c[k] == v for _, _, c in elite if k != "st" or c["stab"]) for v in vals]) + 0.15
            weights[k] = 0.35 * weights[k] + 0.65 * counts / counts.sum()
        (root / f"gen{g}.json").write_text(
            json.dumps(
                dict(elite=elite, space=SPACE, weights={k: w.tolist() for k, w in weights.items()}), indent=2
            )
        )
    ranked = []
    for _, name, c in sorted(pool)[:4] + [(0, "ex0", EX)]:
        ranked.append((test("check_" + name, c, "check"), name, c))
    score, name, best = min(ranked)
    print("WINNER", name, best, flush=True)
    # Keep sleep off for selection to expose persistent velocity. Probe its side effect.
    test("sleep1", dict(best, sleep=1e-6))
    test("sleep2", dict(best, sleep=5e-5))
    gpu_runs = []
    for size in ("stock", "medium", "compact"):
        key = "gpu_" + size
        test(key, dict(best, gpu=size))
        with np.load(root / key / "trace.npz") as a:
            if size == "stock":
                ref = {k: a[k] for k in ["vel", "pose", "load", "gap"]}
            ok = all(np.allclose(a[k], ref[k], rtol=1e-5, atol=0.0001 if k == "load" else 1e-6) for k in ref)
        if ok:
            gpu_runs.append(size)
    chosen = dict(best, gpu=gpu_runs[-1])
    (root / "selected.json").write_text(
        json.dumps(dict(candidate=name, compatible=gpu_runs, settings=chosen), indent=2)
    )
    for label, c in [("winner", chosen), ("ex0", EX), ("base", BASE)]:
        test("final_" + label, c, "final")


def refine(root, trial, source):
    """Counterfactuals for the CEM finalists with original limits, then fresh checks."""
    records = []

    def evaluate(name, c, stage):
        seeds, speeds, seconds = dict(
            screen=([41, 42, 43], [0, 1.5, 3], 8),
            check=([91, 92, 93], [0, 1.0862, 1.5, 2.0, 2.5, 3.0], 20),
            final=([121, 122, 123], [0, 1.0862, 1.5, 2.0, 2.5, 3.0], 120),
        )[stage]
        result = trial(name, c, seeds, speeds, seconds)
        records.append(dict(label=name, phase=stage, **result, **c))
        write_csv(root / "results.csv", records)
        print("RESULT", name, result["score"], result["passed"], result["settled"], flush=True)
        return (result["score"], name, c)

    # Coordinate search with no additional damping or contact impulse clipping.
    local = []
    incumbent = EX
    for key, choices in [("corr", [0.001, 0.003, 0.01]), ("dep", [0.5, 1.5, 2.5]), ("p", [12, 24, 32])]:
        for j, val in enumerate(choices):
            local.append(evaluate(key + str(j), dict(incumbent, **{key: val}), "screen"))
        incumbent = min(local + [(json.loads((source / "ex0/summary.json").read_text())["score"], "ex0", EX)])[2]
    if not (source / "gen2.json").exists():
        raise RuntimeError("Run the three generations of --output CEM_DIR before --refine CEM_DIR")
    elites = json.loads((source / "gen2.json").read_text())["elite"][:4]
    for _, label, c in elites:
        local.append(evaluate("limits_" + label, dict(c, wmax=1000.0, vmax=1000.0, impulse=None), "screen"))
    # Identical trajectories can occur when a fixture already dominates the iteration count.
    shortlist = []
    for row in sorted(local):
        if any(abs(row[0] - other[0]) < 1e-10 for other in shortlist):
            continue
        shortlist.append(row)
        if len(shortlist) == 3:
            break
    finalists = [evaluate("check_" + n, c, "check") for _, n, c in shortlist]
    _, label, c = min(finalists)
    (root / "selected.json").write_text(json.dumps(dict(candidate=label, settings=c), indent=2))
    evaluate("final_control", c, "final")


def main():
    from isaaclab.app import AppLauncher
    from cli_args import apply_renderer_compatibility

    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--pilot", action="store_true")
    p.add_argument(
        "--refine", type=Path, help="Path to completed CEM search to restore original speed and impulse limits"
    )
    AppLauncher.add_app_launcher_args(p)
    args = p.parse_args()
    apply_renderer_compatibility(args)
    app = AppLauncher(args).app
    import isaaclab.sim as sim
    from inspire_sweep_baseline.assets import revision_spawners as assets

    root = args.output
    root.mkdir(exist_ok=True, parents=True)

    def trial(label, c, seeds, speeds, seconds):
        path = root / label
        if (path / "summary.json").exists():
            assert json.loads((path / "config.json").read_text())["param"] == c
            with np.load(path / "trace.npz") as old:
                np.testing.assert_array_equal(old["seed"], np.repeat(seeds, len(speeds)))
                np.testing.assert_array_equal(old["speed"], np.tile(speeds, len(seeds)))
                assert old["t"][-1] == seconds
            return json.loads((path / "summary.json").read_text())
        path.mkdir(exist_ok=True)
        print("START", label, c, flush=True)
        try:
            a = measure(c, seeds, speeds, seconds, path)
            print("MEASURED", label, a["elapsed"], a["load"][:, :, 8, :8].max(), a["peak"], flush=True)
            np.savez(path / "trace.npz", **a)
            summary, rows, objects = assess(a)
            write_csv(path / "cases.csv", rows)
            write_csv(path / "objects.csv", objects)
            (path / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
            return summary
        finally:
            ctx = sim.SimulationContext.instance()
            if ctx is not None:
                # Headless standalone Lab renders indefinitely on STOP unless disarmed.
                ctx._disable_app_control_on_stop_handle = True
                ctx.stop()
                ctx.clear_all_callbacks()
                ctx.clear_instance()
            print("STOPPED", flush=True)
            assets._prototype_cache = None
            gc.collect()
            sim.create_new_stage()
            print("NEW STAGE", flush=True)

    try:
        if args.pilot:
            trial("test", EX, [41], [0, 3], 3)
            trial("test2", dict(EX, gpu="compact", ccd=True, stab=True), [41], [0, 3], 3)
        elif args.refine:
            refine(root, trial, args.refine)
        else:
            search(root, trial)
    except BaseException:
        import traceback

        traceback.print_exc()
        raise
    finally:
        app.close()


if __name__ == "__main__":
    main()
