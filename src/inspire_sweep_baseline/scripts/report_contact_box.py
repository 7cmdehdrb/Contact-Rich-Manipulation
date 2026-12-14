"""Summarize per-tick box traces. All quantities are in SI unless marked."""
import csv
from pathlib import Path
import sys

import numpy as np

V_LIMIT, W_LIMIT, HOLD = .005, .05, 2.


def norm(x):
    return np.linalg.norm(x, axis=-1)


def quiet(vel):
    return (norm(vel[..., :3]) <= V_LIMIT) & (norm(vel[..., 3:]) <= W_LIMIT)


def settlement(t, vel):
    """End of last non-quiet step relative to stop, censored unless verified for HOLD seconds."""
    times = t[t > 0]
    last = np.where(quiet(vel[t > 0]), 0., times[:, None, None]).max(axis=0)
    return np.where(times[-1] - last >= HOLD-1e-9, last, np.nan)


def rotate(q, v):
    """Active xyzw rotation."""
    xyz = q[..., :3]
    tmp = 2*np.cross(xyz, v)
    return v + q[..., 3:] * tmp + np.cross(xyz, tmp)


def kinetic(pose, vel, mass, inertia):
    local = rotate(pose[..., 3:] * [-1, -1, -1, 1], vel[..., 3:])
    return .5*(mass*norm(vel[..., :3])**2 + np.einsum("...i,...ij,...j->...", local, inertia, local))


def oscillation(window):
    """RMS norm about vector mean, separating oscillation from constant bias."""
    centered = window.astype(float) - np.mean(window, axis=0, dtype=float)
    return np.sqrt(np.mean(np.sum(centered**2, axis=-1), axis=0))


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def terminal_pairs(load, separation):
    """Only object pairs. Require load and proximity together, including the final tick."""
    i, j = np.triu_indices(8, 1)
    force = load[..., i, j]
    gap = separation[..., i, j]
    near = gap <= .0001
    bearing = near & (force > .01)
    held = bearing[-1] & (bearing.mean(axis=0) >= .90)
    return i, j, near, bearing, held


def summarize(out, data):
    t, vel = data["t"], data["vel"]
    for key, array in data.items():
        if np.asarray(array).dtype.kind == "f" and not np.isfinite(array).all():
            raise ValueError(f"Invalid {key}")
    dt, mass, pose = float(data["dt"]), data["mass"], data["pose"]
    v, w = norm(vel[..., :3]), norm(vel[..., 3:])
    normal, contact = norm(data["normal"]), norm(data["contact"])
    depth, load = data["depth"], data["pair_load"]
    com = pose[..., :3] + rotate(pose[..., 3:], data["com"][..., :3])
    ke = kinetic(pose, vel, mass, data["inertia"])
    energy = (ke - mass * (com @ data["gravity"])).sum(-1)
    post = t > 0
    tail = t > t[-1]-HOLD
    drive = (t > -3.) & (t <= 0)
    pre = (t > -4.) & (t <= -3.)
    active = t > -3.
    speed = norm(np.diff(data["box"][..., :2], axis=0)) / dt
    np.testing.assert_allclose(speed.max(axis=0), data["speed"], atol=1e-6/dt)
    np.testing.assert_allclose(data["box"][t >= 0], 0., atol=1e-5)
    np.testing.assert_allclose(norm(pose[..., 3:]), 1., atol=1e-4)
    settled = settlement(t, vel)
    rms_v = np.sqrt(np.mean(v[tail]**2, axis=0))
    rms_w = np.sqrt(np.mean(w[tail]**2, axis=0))
    ac_v = oscillation(vel[tail, ..., :3])
    ac_w = oscillation(vel[tail, ..., 3:])
    span = norm(np.ptp(com[tail], axis=0))
    late = norm(np.ptp(com[t >= 5.], axis=0)) if t[-1] > 5. else np.full_like(span, np.nan)
    summed = load.sum(axis=-1)
    np.testing.assert_allclose(load[..., :8], load[..., :8].swapaxes(-1, -2), rtol=1e-4, atol=.001)
    if np.any(normal > summed * 1.0001 + .001):
        raise ValueError("Missing contact points or incorrect pair mapping")
    # Screen for a launch reaching 1 cm ballistically. This is a flag for
    # inspection, not proof of a nonphysical impact in a moving container.
    vz = vel[..., 2]
    threshold = np.sqrt(2.*abs(data["gravity"][2])*.01)
    impact = load.sum(-1) > 2*mass*abs(data["gravity"][2])
    after = impact.copy()
    for j in range(1, round(.03/dt)+1):
        after[j:] |= impact[:-j]
    rise = np.where(after & active[:, None, None], vz, 0.).max(axis=0)
    relative = com - data["box"][:, :, None]
    width, length, height = data.get("inner_m", (.60, .48, .40))
    outside = ((np.abs(relative[..., 0]) > width/2) | (np.abs(relative[..., 1]) > length/2)
               | (relative[..., 2] < 0.) | (relative[..., 2] > height)).any(axis=0)
    cases, objects, pairs = [], [], []
    if "separation" in data:
        i1, i2, near, bearing, held = terminal_pairs(load[tail], data["separation"][tail])
        tail_force = load[tail][:, :, i1, i2]
        tail_gap = data["separation"][tail][:, :, i1, i2]
    for b, (seed, target) in enumerate(zip(data["seed"], data["speed"])):
        key = dict(case=b, seed=seed, speed_m_s=target)
        mechanical = energy[t >= 0, b]
        mask = load[drive, b] > .1
        cases.append(dict(**key, measured_m_s=speed[:, b].max(), post_s=t[-1],
            a_max_m_s2=norm(np.diff(data["box"][:, b, :2], n=2, axis=0)).max()/dt**2,
            pre_quiet=quiet(vel[pre, b]).all(), n_settled=np.isfinite(settled[b]).sum(),
            settle_s=settled[b].max(), outside=outside[b].sum(),
            pair_contact_s=mask[:, :, :8].any(axis=(1, 2)).sum()*dt,
            block_contact_s=mask[:, :, -1].any(axis=1).sum()*dt,
            wall_contact_s=mask[:, :, 9:13].any(axis=(1, 2)).sum()*dt,
            peak_contact_N=contact[active, b].max(), peak_normal_N=normal[active, b].max(),
            peak_sum_normal_N=summed[active, b].max(), peak_single_pair_N=load[active, b].max(),
            peak_speed_m_s=v[active, b].max(), peak_omega_rad_s=w[active, b].max(),
            peak_vz_impact_m_s=rise[b].max(), launch_flags=(rise[b] >= threshold).sum(),
            depth_mm=depth[active, b].max()*1000, pair_depth_mm=depth[active, b, :, :8].max()*1000,
            peak_KE_J=ke[active, b].sum(axis=1).max(), stop_KE_J=ke[t == 0., b].sum(),
            final_KE_J=ke[-1, b].sum(), max_post_energy_recovery_J=(mechanical-np.minimum.accumulate(mechanical)).max(),
            worst_v_rms_mm_s=1000*rms_v[b].max(), worst_w_rms_rad_s=rms_w[b].max(),
            worst_ac_v_mm_s=1000*ac_v[b].max(), worst_ac_w_rad_s=ac_w[b].max(),
            worst_com_span_mm=1000*span[b].max(), span_from_5s_mm=1000*late[b].max()))
        if "separation" in data:
            partners = [[] for _ in range(8)]
            for k, (left, right) in enumerate(zip(i1, i2)):
                if held[b, k]:
                    partners[left].append(str(data["names"][right]))
                    partners[right].append(str(data["names"][left]))
                pairs.append(dict(**key, a=data["names"][left], b=data["names"][right],
                    near_fraction=near[:, b, k].mean(), bearing_fraction=bearing[:, b, k].mean(),
                    held=held[b, k], end_load_N=tail_force[-1, b, k],
                    mean_load_N=tail_force[:, b, k].mean(),
                    end_gap_mm=1000*tail_gap[-1, b, k] if tail_gap[-1, b, k] < 1. else ""))
            cases[-1].update(held_pairs=held[b].sum(), held_objects=sum(map(bool, partners)),
                            final_near_pairs=near[-1, b].sum(),
                            tail_pair_depth_mm=depth[tail, b, :, :8].max()*1000,
                            tail_depth_mm=depth[tail, b].max()*1000,
                            loaded_settled=bool(held[b].any() and np.isfinite(settled[b]).all() and not outside[b].any()))
        for i, name in enumerate(data["names"]):
            peak = np.where(active, contact[:, b, i], -1).argmax()
            squeeze = np.where(active, summed[:, b, i], -1).argmax()
            objects.append(dict(**key, object=name, scale=data["scale"][b, i], mass_kg=mass[b, i],
                mu_s=data["material"][b, i, 0], mu_d=data["material"][b, i, 1],
                peak_contact_N=contact[peak, b, i], peak_t_s=t[peak],
                main_normal_partner=data["filters"][load[peak, b, i].argmax()],
                peak_normal_N=normal[active, b, i].max(), peak_impulse_Ns=contact[peak, b, i]*dt,
                peak_sum_normal_N=summed[squeeze, b, i], sum_t_s=t[squeeze],
                peak_single_pair_N=load[active, b, i].max(),
                peak_speed_m_s=v[active, b, i].max(), peak_omega_rad_s=w[active, b, i].max(),
                peak_KE_J=ke[active, b, i].max(), peak_vz_impact_m_s=rise[b, i],
                launch_flag=rise[b, i] >= threshold, outside=outside[b, i],
                depth_mm=depth[active, b, i].max()*1000, pair_depth_mm=depth[active, b, i, :8].max()*1000,
                pre_peak_v_mm_s=v[pre, b, i].max()*1000, pre_peak_w_rad_s=w[pre, b, i].max(),
                stop_speed_m_s=v[t == 0., b, i].item(), post_max_v_m_s=v[post, b, i].max(),
                post_max_w_rad_s=w[post, b, i].max(), settle_s=settled[b, i],
                final_v_rms_mm_s=1000*rms_v[b, i], final_w_rms_rad_s=rms_w[b, i],
                final_ac_v_mm_s=1000*ac_v[b, i], final_ac_w_rad_s=ac_w[b, i],
                final_com_span_mm=1000*span[b, i], span_from_5s_mm=1000*late[b, i],
                final_v_max_mm_s=1000*v[tail, b, i].max(), final_w_max_rad_s=w[tail, b, i].max(),
                final_contact_N=contact[tail, b, i].mean(), final_normal_N=normal[tail, b, i].mean(),
                final_drift_mm=1000*norm(com[-1, b, i]-com[tail, b, i][0])))
            if "separation" in data:
                objects[-1].update(held_partners="|".join(partners[i]),
                    tail_pair_depth_mm=depth[tail, b, i, :8].max()*1000,
                    tail_depth_mm=depth[tail, b, i].max()*1000)
    if pairs:
        write_csv(out / "pairs.csv", pairs)
    write_csv(out / "cases.csv", cases)
    write_csv(out / "objects.csv", objects)
    print("Settled", np.isfinite(settled).sum(), "/", settled.size, flush=True)


if __name__ == "__main__":
    for directory in sys.argv[1:]:
        with np.load(Path(directory) / "trace.npz") as npz:
            summarize(Path(directory), dict(npz))
