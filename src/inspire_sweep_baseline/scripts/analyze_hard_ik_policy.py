"""Spatial, contact and collateral-motion audit of native Hard-IK Play traces.

Run after collect_prof_revision_play.py --spatial-diagnostics --impact-diagnostics.
No simulator dependency; retains completed failures and excludes extra episodes.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import yaml
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from report_prof_revision_play import distribution, wilson, runs, write_csv


def mean(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(x.mean()) if len(x) else None


def cosine(a, b):
    den = np.linalg.norm(a, axis=-1)*np.linalg.norm(b, axis=-1)
    return np.divide((a*b).sum(-1), den, out=np.full(den.shape, np.nan), where=den > 1e-10)


def local(points, origin, quaternion):
    """Inverse wxyz rigid rotation, NumPy implementation independent of runtime."""
    p = np.asarray(points, float)-np.asarray(origin, float)
    q = np.asarray(quaternion, float)
    xyz = -q[..., 1:]
    t = 2*np.cross(xyz, p)
    return p+q[..., :1]*t+np.cross(xyz, t)


def record_summary(rows, label):
    n = len(rows)
    take = lambda key: [r[key] for r in rows]
    hit = sum(take('success'))
    obstacles = [r for r in rows if r['obstacles'] > 0]
    moving = sum(take('moving_frames'))
    force = sum(take('force_frames'))
    after = sum(take('transport_frames'))
    return dict(group=label, n=n, successes=hit, success_rate=hit/n if n else None,
                ci_low=wilson(hit, n)[0], ci_high=wilson(hit, n)[1],
                geometry_successes=sum(take('geometry_success')), native_successes=sum(take('native_success')),
                mean_final_mm=mean(take('final_mm')),
                success_mean_mm=mean([r['final_mm'] for r in rows if r['success']]),
                success_median_mm=float(np.median([r['final_mm'] for r in rows if r['success']])) if hit else None,
                ever_goal_rate=mean(take('ever_goal')), lost_goal_count=sum(take('entered_then_failed')),
                obstacle_episodes=len(obstacles),
                interference_10mm_rate=mean([r['obstacle_peak_xy_mm'] >= 10 for r in obstacles]),
                interference_30mm_rate=mean([r['obstacle_peak_xy_mm'] >= 30 for r in obstacles]),
                obstacle_mean_peak_mm=mean([r['obstacle_peak_xy_mm'] for r in obstacles]),
                direct_hit_1n_rate=mean([r['obstacle_force_peak_n'] >= 1 for r in obstacles]),
                moving_frames=moving, moving_contact_rate=sum(take('moving_contact_frames'))/moving if moving else None,
                moving_both_substeps_rate=sum(take('moving_both_substeps_frames'))/moving if moving else None,
                transport_contact_rate=sum(take('transport_contact_frames'))/after if after else None,
                motion_angle_deg=mean(take('motion_angle_deg')),
                net_direction_error_deg=mean(take('net_direction_error_deg')),
                force_angle_deg=mean(take('force_angle_deg')),
                pooled_motion_cos=sum(take('motion_cos_sum'))/moving if moving else None,
                force_frames=force, pooled_force_cos=sum(take('force_cos_sum'))/force if force else None,
                contact_acquisition_rate=mean(take('acquired_contact')))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--runs', nargs='+', required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    fig = root/'figures'
    fig.mkdir(exist_ok=True)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'figure.dpi': 110, 'savefig.dpi': 170})
    episodes, objects, rewards, quality, sources, paths, temporal = [], [], [], [], [], [], []
    positive_terms, negative_terms = [], []
    distance_samples = []
    names = None
    for run in args.runs:
        folder = root/run
        meta = json.loads((folder/'metadata.json').read_text(encoding='utf-8'))
        assert meta['status'] == 'complete', meta
        assert meta['spatial_diagnostics'] and meta['impact_diagnostics']
        checkpoint = Path(meta['checkpoint'])
        assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == meta['checkpoint_sha256']
        cfg = yaml.load((folder/'environment.yaml').read_text(encoding='utf-8'), Loader=yaml.BaseLoader)
        object_cfgs = cfg['scene']['object_collection']['rigid_objects']
        object_names = ['mass_cylinder', *(f'obstacle_{i}' for i in range(16))]
        assert set(object_cfgs) == set(object_names), 'Unexpected native physical roster'
        trained = yaml.load((checkpoint.parent/'params/env.yaml').read_text(encoding='utf-8'), Loader=yaml.BaseLoader)
        keys = ('actions', 'observations', 'commands', 'events', 'rewards', 'terminations', 'curriculum')
        matches = {key: cfg.get(key) == trained.get(key) for key in keys}
        if names is None:
            names = meta['reward_terms']
        assert names == meta['reward_terms']
        dt, horizon = meta['dt'], round(float(cfg['episode_length_s'])/meta['dt'])
        n, quota = meta['num_envs'], meta['episodes_per_env']
        sources.append(dict(run=run, seed=meta['seed'], checkpoint=str(checkpoint),
                            checkpoint_sha256=meta['checkpoint_sha256'],
                            manager_training_matches=matches, elapsed_s=meta['elapsed_s']))
        with np.load(folder/'trace.npz') as archive:
            d = {key: archive[key] for key in archive.files}
        q = dict(run=run, finite=all(np.isfinite(v).all() for v in d.values()),
                 completed_per_env=meta['completed_per_env'],
                 reward_error=float(abs(d['reward_terms'].sum(-1)-d['reward_total']).max()),
                 retained_rows=int((d['episode'] < quota).sum()))
        q['invalid_target_contact_frames'] = int((~d['contact_valid'] & (d['episode'] < quota)).sum())
        q['target_contact_valid_fraction'] = float(d['contact_valid'][d['episode'] < quota].mean())
        dist = np.linalg.norm(d['target'][..., :2]-d['goal'][..., :2], axis=-1)
        q['distance_error'] = float(abs(dist-d['distance']).max())
        failure = d['termination_object_fall_or_tilt'] | d['termination_shelf_failure'] | d['termination_tcp_linear_velocity']
        native = (d['step'] >= horizon) & (dist <= .03) & ~failure
        q['native_success_mismatch'] = int((native != d['termination_success']).sum())
        displacement = d['object_positions'].astype(float)-d['initial_object_positions'].astype(float)
        mask = d['active_objects'].copy()
        mask[..., 0] = False
        sq3d = np.where(mask, np.square(displacement).sum(-1), 0).sum(-1)
        cap = float(cfg['rewards']['obstacle_displacement']['params']['displacement_max_cost'])
        weight = float(cfg['rewards']['obstacle_displacement']['weight'])
        jcost = names.index('obstacle_displacement')
        q['obstacle_cost_error'] = float(abs(np.minimum(sq3d, cap)*weight*dt-d['reward_terms'][..., jcost]).max())
        goal3d = d['goal'][..., :3]-d['target']
        goal3d[..., 2] = 0
        rawcos = np.nan_to_num(cosine(d['force'], goal3d), nan=0.)
        expected_alignment = np.where(d['contact'] & d['contact_valid'] & (dist > 1e-12), np.clip(rawcos, 0, 1), 0.)
        q['alignment_error'] = float(abs(expected_alignment-d['alignment']).max())
        assert q['finite'] and q['reward_error'] < 2e-5 and q['distance_error'] < 2e-5
        assert q['native_success_mismatch'] == 0 and q['obstacle_cost_error'] < 2e-5 and q['alignment_error'] < 2e-5, q
        q['complete_episodes'] = 0
        rate_cube = np.zeros((horizon, len(names)))
        frame_count = np.zeros(horizon)
        contact_count = np.zeros(horizon)
        in_goal_count = np.zeros(horizon)
        distance_sum = np.zeros(horizon)
        for env in range(n):
            for ep in range(quota):
                ix = np.flatnonzero(d['episode'][:, env] == ep)
                assert len(ix) and d['done'][ix[-1], env] and d['done'][ix, env].sum() == 1, (run, env, ep)
                assert np.array_equal(d['step'][ix, env], np.arange(1, len(ix)+1))
                sl, last, length = (ix, env), ix[-1], len(ix)
                for key in ('start_target', 'start_goal', 'initial_object_positions', 'active_objects', 'start_hand_outside'):
                    assert np.all(d[key][sl] == d[key][ix[0], env]), (run, env, ep, key)
                assert np.all(d['goal'][sl] == d['start_goal'][sl]), (run, env, ep, 'goal drift')
                origin, quat = d['shelf_initial_position'][ix[0], env], d['start_shelf_quaternion'][ix[0], env]
                start = local(d['start_target'][ix[0], env], origin, quat)
                goal = local(d['goal'][ix[0], env, :3], origin, quat)
                hand = local(d['start_eef'][ix[0], env], origin, quat)
                path = local(d['target'][sl], origin, quat)
                start3d = d['start_target'][ix[0], env].astype(float)
                target = d['target'][sl].astype(float)
                previous = np.concatenate((start3d[None], target[:-1]))
                increment = target[:, :2]-previous[:, :2]
                travel = np.linalg.norm(increment, axis=-1)
                remaining = d['goal'][sl][:, :2]-previous[:, :2]
                moving = (travel >= .005*dt) & (np.linalg.norm(remaining, axis=-1) > .03)
                mc = cosine(increment, remaining)
                movement_angles = np.degrees(np.arccos(np.clip(mc[moving], -1, 1)))
                contact = d['contact'][sl] & d['contact_valid'][sl]
                contact_indices = np.flatnonzero(contact)
                acquired = bool(len(contact_indices))
                first_contact = int(contact_indices[0]) if acquired else length
                goal_mask = dist[sl] < .03
                entries = np.flatnonzero(goal_mask)
                first_goal = int(entries[0]) if len(entries) else length
                transport = np.zeros(length, bool)
                if acquired:
                    transport[first_contact:max(first_contact+1, min(length, first_goal+1))] = True
                after = np.arange(length) >= first_contact
                force_ok = contact & (np.linalg.norm(d['force'][sl], axis=-1) >= .01) & (dist[sl] > .03)
                signed_force = rawcos[sl][force_ok]
                cb, ce = runs(contact)
                gb, ge = runs((~contact) & transport)
                ib, ie = runs(goal_mask)
                direction = goal[:2]-start[:2]
                command_distance = np.linalg.norm(direction)
                unit = direction/command_distance
                side = np.array([-unit[1], unit[0]])
                err = path[-1, :2]-goal[:2]
                all_disp_xy = np.linalg.norm(displacement[sl][..., :2], axis=-1)
                active = mask[ix[0], env]
                obs = all_disp_xy[:, active]
                loads = d['substep_object_hand_normal_load'][sl][:, :, active]
                peak_load = float(loads.max()) if loads.size else 0.
                peak_obstacle = float(obs.max()) if obs.size else 0.
                final_obstacle = float(obs[-1].max()) if obs.size else 0.
                interference_frames = np.flatnonzero((obs >= .01).any(-1)) if obs.size else np.array([], int)
                first_interference = int(interference_frames[0]) if len(interference_frames) else length
                interference_phase = ('none' if not len(interference_frames) else
                                      'before_target_contact' if first_interference < first_contact else
                                      'after_goal_entry' if first_interference > first_goal else 'during_transport')
                reward = d['reward_terms'][sl].astype(float)
                tail = target[max(0, length-round(3/dt)):]
                late_span = np.linalg.norm(tail[:, :2]-tail[0, :2], axis=-1).max()
                stationary = (travel/dt < .001) & (np.linalg.norm(d['eef_velocity'][sl], axis=-1) < .005) & (dist[sl] > .03)
                safe_success = bool(goal_mask[-1] and not failure[last, env])
                flags = [key.removeprefix('termination_') for key in d if key.startswith('termination_') and bool(d[key][last, env])]
                if safe_success:
                    outcome = 'success'
                elif failure[last, env]:
                    outcome = 'physical_failure'
                elif len(entries):
                    outcome = 'entered_then_lost'
                elif not acquired:
                    outcome = 'no_target_contact'
                elif travel.sum() < .01:
                    outcome = 'contact_but_under_10mm_motion'
                elif (path[-1, :2]-start[:2])@unit < 0:
                    outcome = 'net_wrong_direction'
                elif err@unit > .03:
                    outcome = 'overshoot_without_entry'
                else:
                    outcome = 'underreach_or_lateral_error'
                angle = float(np.degrees(np.arctan2(direction[1], direction[0])) % 360)
                sectors = ('front +X', 'front-right +X+Y', 'right +Y', 'back-right -X+Y',
                           'back -X', 'back-left -X-Y', 'left -Y', 'front-left +X-Y')
                sector = sectors[int(((angle+22.5) % 360)//45)]
                total_positive, total_negative = np.maximum(reward, 0).sum(), np.maximum(-reward, 0).sum()
                e = dict(run=run, seed=meta['seed'], env=env, episode=ep, steps=length, duration_s=length*dt,
                         start_x_m=float(start[0]), start_y_m=float(start[1]), goal_x_m=float(goal[0]), goal_y_m=float(goal[1]),
                         hand_x_m=float(hand[0]), hand_y_m=float(hand[1]), hand_outside=int(d['start_hand_outside'][ix[0], env]),
                         initial_distance_mm=float(command_distance*1000), angle_deg=angle, direction=sector,
                         obstacles=int(active.sum()), success=int(safe_success), geometry_success=int(goal_mask[-1]),
                         native_success=int(native[last, env]), physical_failure=int(failure[last, env]),
                         clean_success=int(safe_success and peak_obstacle < .01),
                         termination_flags=';'.join(flags), outcome=outcome,
                         final_x_m=float(path[-1, 0]), final_y_m=float(path[-1, 1]),
                         final_mm=float(dist[last, env]*1000), minimum_mm=float(dist[sl].min()*1000),
                         root_final_mm=float(np.linalg.norm(d['target_link'][last, env, :2]-d['goal'][last, env, :2])*1000),
                         tracked_root_offset_xy_mm=float(np.linalg.norm(d['target'][last, env, :2]-d['target_link'][last, env, :2])*1000),
                         final_along_mm=float(err@unit*1000), final_cross_mm=float(err@side*1000),
                         net_direction_error_deg=(float(np.degrees(np.arccos(np.clip(
                             cosine(path[-1, :2]-start[:2], direction), -1, 1))))
                             if np.linalg.norm(path[-1, :2]-start[:2]) >= .005 else None),
                         ever_goal=int(bool(len(entries))), entered_then_failed=int(bool(len(entries)) and not safe_success),
                         first_goal_s=(first_goal+1)*dt if len(entries) else None,
                         longest_goal_dwell_s=float((ie-ib).max()*dt) if len(ib) else 0.,
                         target_path_mm=float(travel.sum()*1000), target_net_progress_mm=float((path[-1, :2]-start[:2])@unit*1000),
                         maximum_cross_mm=float(abs((path[:, :2]-start[:2])@side).max()*1000),
                         acquired_contact=int(acquired), first_contact_s=(first_contact+1)*dt if acquired else None,
                         contact_fraction=float(contact.mean()), contact_after_acquisition=mean(contact[after]),
                         transport_frames=int(transport.sum()), transport_contact_frames=int((transport & contact).sum()),
                         transport_contact_fraction=mean(contact[transport]),
                         longest_contact_s=float((ce-cb).max()*dt) if len(cb) else 0.,
                         transport_gaps=int(len(gb)), longest_transport_gap_s=float((ge-gb).max()*dt) if len(gb) else 0.,
                         contact_frame_count=int(contact.sum()), recognized_frame_count=int(d['contact_recognized'][sl].sum()),
                         moving_frames=int(moving.sum()), moving_contact_frames=int((moving & contact).sum()),
                         moving_both_substeps_frames=int((moving & (d['contact_substeps'][sl][..., 3] >= .01).all(-1)).sum()),
                         moving_contact_fraction=mean(contact[moving]),
                         motion_cos_sum=float(np.nansum(mc[moving])), motion_angle_deg=mean(movement_angles),
                         backward_moving_frames=int((mc[moving] < 0).sum()),
                         force_frames=int(force_ok.sum()), force_cos_sum=float(signed_force.sum()),
                         force_angle_deg=mean(np.degrees(np.arccos(np.clip(signed_force, -1, 1)))),
                         obstacle_peak_xy_mm=peak_obstacle*1000, obstacle_final_xy_mm=final_obstacle*1000,
                         obstacles_over_10mm=int((obs.max(0) >= .01).sum()) if obs.size else 0,
                         obstacles_over_30mm=int((obs.max(0) >= .03).sum()) if obs.size else 0,
                         obstacle_force_peak_n=peak_load, obstacle_hand_impulse_proxy_ns=float(loads.sum()*meta['physics_dt']),
                         first_interference_phase=interference_phase,
                         first_interference_s=(first_interference+1)*dt if len(interference_frames) else None,
                         obstacle_hand_contact_s=float((loads >= .01).any(-1).sum()*meta['physics_dt']) if loads.size else 0.,
                         obstacle_peak_before_contact_mm=float(obs[:first_contact+1].max()*1000) if obs.size else 0.,
                         obstacle_peak_before_goal_mm=float(obs[:first_goal+1].max()*1000) if obs.size else 0.,
                         obstacle_cap_frames=int((sq3d[sl] >= cap-1e-8).sum()),
                         final_3s_target_span_mm=float(late_span*1000),
                         stationary_outside_goal_s=float(stationary.sum()*dt),
                         formation_without_contact_reward=float(reward[~contact, names.index('contact_formation')].sum()),
                         formation_no_contact_outside_goal_reward=float(reward[(~contact) & (dist[sl] > .03), names.index('contact_formation')].sum()),
                         stationary_outside_formation_reward=float(reward[stationary, names.index('contact_formation')].sum()),
                         final_eef_target_gap_mm=float(np.linalg.norm(d['eef'][last, env]-d['target'][last, env])*1000),
                         obstacle_penalty=float(reward[:, jcost].sum()), total_reward=float(reward.sum()),
                         positive_reward=float(total_positive), negative_reward=float(total_negative))
                episodes.append(e)
                for j in np.flatnonzero(active):
                    dd = all_disp_xy[:, j]
                    load = d['substep_object_hand_normal_load'][sl][:, :, j]
                    initial_pos = local(d['initial_object_positions'][ix[0], env, j], origin, quat)
                    positions = local(d['object_positions'][sl][:, j], origin, quat)
                    obstacle_root_path = np.concatenate((initial_pos[None], positions))
                    objects.append(dict(run=run, seed=meta['seed'], env=env, episode=ep, slot=int(j),
                                        kind=object_cfgs[object_names[j]]['spawn']['kind_override'],
                                        start_x_m=float(initial_pos[0]), start_y_m=float(initial_pos[1]),
                                        final_x_m=float(positions[-1, 0]), final_y_m=float(positions[-1, 1]),
                                        peak_xy_mm=float(dd.max()*1000), final_xy_mm=float(dd[-1]*1000),
                                        peak_3d_mm=float(np.linalg.norm(displacement[sl][:, j], axis=-1).max()*1000),
                                        path_xy_mm=float(np.linalg.norm(np.diff(obstacle_root_path[:, :2], axis=0), axis=-1).sum()*1000),
                                        direct_hand_peak_n=float(load.max()),
                                        direct_hand_impulse_proxy_ns=float(load.sum()*meta['physics_dt'])))
                rewards.append(reward.sum(0))
                positive_terms.append(np.maximum(reward, 0).sum(0))
                negative_terms.append(np.maximum(-reward, 0).sum(0))
                saved = np.full((horizon+1, 6), np.nan, np.float32)
                saved[:length+1, :2] = np.vstack((start[:2], path[:, :2]))
                saved[1:length+1, 2] = dist[sl]
                saved[1:length+1, 3] = contact
                saved[1:length+1, 4] = obs.max(-1) if obs.size else 0.
                saved[1:length+1, 5] = np.linalg.norm(d['force'][sl], axis=-1)
                paths.append(saved)
                for lo, hi in ((0, .03), (.03, .06), (.06, .12), (.12, .25), (.25, 10)):
                    selected = (dist[sl] >= lo) & (dist[sl] < hi)
                    mm, ff = selected & moving, selected & force_ok
                    distance_samples.append(dict(lower_m=lo, upper_m=hi, frames=int(selected.sum()),
                        contact_frames=int((selected & contact).sum()), moving_frames=int(mm.sum()),
                        moving_contact_frames=int((mm & contact).sum()), motion_cos_sum=float(np.nansum(mc[mm])),
                        force_frames=int(ff.sum()), force_cos_sum=float(rawcos[sl][ff].sum())))
                rate_cube[:length] += reward
                frame_count[:length] += 1
                contact_count[:length] += contact
                in_goal_count[:length] += goal_mask
                distance_sum[:length] += dist[sl]
                q['complete_episodes'] += 1
        assert q['complete_episodes'] == n*quota
        quality.append(q)
        temporal.append(dict(reward=rate_cube, count=frame_count, contact=contact_count, goal=in_goal_count, distance=distance_sum))
        print(f'[Analyze] {run}: {q["complete_episodes"]} complete episodes, validation passed', flush=True)
        del d, displacement, sq3d, mask, dist
    write_csv(root/'episodes.csv', episodes)
    write_csv(root/'obstacles.csv', objects)
    write_csv(root/'distance_samples.csv', distance_samples)
    np.savez_compressed(root/'trajectories.npz', trajectories=np.stack(paths),
                        columns=np.array(['local_x_m', 'local_y_m', 'distance_m', 'contact', 'max_obstacle_displacement_m', 'force_norm_n']),
                        reward_totals=np.stack(rewards), reward_names=np.array(names))
    summary = record_summary(episodes, 'all')
    seeds = sorted(set(r['seed'] for r in episodes))
    seed_summaries = [record_summary([e for e in episodes if e['seed'] == s], str(s)) for s in seeds]
    rng = np.random.default_rng(20261130)
    seed_values = np.array([[r['successes'], r['n']] for r in seed_summaries])
    samples = seed_values[rng.integers(0, len(seeds), size=(10000, len(seeds)))].sum(1)
    summary['seed_bootstrap_ci95'] = np.quantile(samples[:, 0]/samples[:, 1], [.025, .975]).tolist()
    for key in ('final_mm', 'contact_fraction', 'transport_contact_fraction', 'motion_angle_deg', 'force_angle_deg', 'longest_contact_s'):
        summary[key+'_distribution'] = distribution([r[key] for r in episodes if r[key] is not None])
    summary['successful_final_mm_distribution'] = distribution([r['final_mm'] for r in episodes if r['success']])
    summary['successful_under_10mm'] = sum(r['success'] and r['final_mm'] < 10 for r in episodes)
    summary['successful_under_20mm'] = sum(r['success'] and r['final_mm'] < 20 for r in episodes)
    summary['clean_successes_10mm'] = sum(r['clean_success'] for r in episodes)
    summary['physical_failures'] = sum(r['physical_failure'] for r in episodes)
    summary['net_direction_error_deg_distribution'] = distribution([r['net_direction_error_deg'] for r in episodes if r['net_direction_error_deg'] is not None])
    summary['root_vs_tracked_success_disagreements'] = sum((r['root_final_mm'] < 30) != bool(r['geometry_success']) for r in episodes)
    summary['interference_phases'] = {phase: sum(r['first_interference_phase'] == phase for r in episodes)
                                      for phase in sorted(set(r['first_interference_phase'] for r in episodes))}
    summary['obstacle_peak_xy_mm_distribution'] = distribution([r['obstacle_peak_xy_mm'] for r in episodes if r['obstacles']])
    summary['outcomes'] = {label: sum(r['outcome'] == label for r in episodes) for label in sorted(set(r['outcome'] for r in episodes))}
    assert sum(summary['outcomes'].values()) == len(episodes)
    groups = []
    for key in ('direction', 'hand_outside', 'obstacles', 'outcome', 'first_interference_phase', 'success'):
        for value in sorted(set(r[key] for r in episodes)):
            item = record_summary([r for r in episodes if r[key] == value], f'{key}={value}')
            item.update(dimension=key, value=value)
            groups.append(item)
    for lo, hi in ((60, 100), (100, 150), (150, 250), (250, 1000)):
        selected = [r for r in episodes if lo <= r['initial_distance_mm'] < hi]
        item = record_summary(selected, f'distance={lo}-{hi}mm')
        item.update(dimension='initial_distance_mm', value=f'{lo}-{hi}')
        groups.append(item)
    write_csv(root/'groups.csv', groups)
    for dimension in ('direction', 'hand_outside', 'obstacles', 'outcome', 'initial_distance_mm'):
        assert sum(r['n'] for r in groups if r['dimension'] == dimension) == len(episodes), dimension
    write_csv(root/'seeds.csv', seed_summaries)
    reward_array = np.stack(rewards)
    positive = np.stack(positive_terms).sum(0)
    negative = np.stack(negative_terms).sum(0)
    reward_rows = [dict(term=name, mean_episode=float(reward_array[:, j].mean()),
                        positive_step_share=float(positive[j]/positive.sum()),
                        negative_step_share=float(negative[j]/negative.sum())) for j, name in enumerate(names)]
    write_csv(root/'rewards.csv', reward_rows)
    total = {key: sum(t[key] for t in temporal) for key in temporal[0]}
    time = (np.arange(horizon)+1)*dt
    timeline = [dict(time_s=float(time[i]), surviving_episodes=int(total['count'][i]),
                     mean_distance_mm=float(total['distance'][i]/total['count'][i]*1000),
                     contact_fraction=float(total['contact'][i]/total['count'][i]),
                     goal_fraction=float(total['goal'][i]/total['count'][i]),
                     **{name: float(total['reward'][i, j]/total['count'][i]) for j, name in enumerate(names)}) for i in range(horizon)]
    write_csv(root/'timeline.csv', timeline)
    spatial = []
    grids = [('start', [-.075, -.025, .025, .075], np.linspace(-.375, .375, 7)),
             ('goal', np.linspace(-.135, .135, 5), np.linspace(-.435, .435, 7))]
    fig1, axes = plt.subplots(2, 2, figsize=(13, 10), layout='constrained')
    for row, (name, xb, yb) in enumerate(grids):
        a = np.full((len(xb)-1, len(yb)-1), np.nan)
        b = np.full_like(a, np.nan)
        for x in range(len(xb)-1):
            for y in range(len(yb)-1):
                selected = [r for r in episodes if xb[x] <= r[name+'_x_m'] < xb[x+1] and yb[y] <= r[name+'_y_m'] < yb[y+1]]
                s = record_summary(selected, f'{name}:{x},{y}')
                s.update(position=name, x_low=xb[x], x_high=xb[x+1], y_low=yb[y], y_high=yb[y+1])
                spatial.append(s)
                if selected:
                    a[x, y] = s['success_rate']*100
                    b[x, y] = s['mean_final_mm']
        for col, (matrix, title, vmax, cmap) in enumerate(((a, 'Final success (%)', 100, 'viridis'), (b, 'Mean final error (mm)', 200, 'magma'))):
            ax = axes[row, col]
            im = ax.pcolormesh(np.array(yb)*100, np.array(xb)*100, matrix, cmap=cmap, vmin=0, vmax=vmax)
            for s in spatial:
                if s['position'] == name and s['n']:
                    x, y = (s['x_low']+s['x_high'])*50, (s['y_low']+s['y_high'])*50
                    value = s['success_rate']*100 if col == 0 else s['mean_final_mm']
                    ax.text(y, x, f'{value:.0f}\nn={s["n"]}', ha='center', va='center', fontsize=8, color='white',
                            bbox=dict(facecolor='black', alpha=.3, edgecolor='none', pad=1))
            ax.set(title=f'{name.title()} position: {title}', xlabel='Shelf Y (cm); left - / right +', ylabel='Shelf X (cm); front +')
            ax.invert_yaxis()
            fig1.colorbar(im, ax=ax, shrink=.7)
    fig1.savefig(fig/'spatial.png')
    plt.close(fig1)
    write_csv(root/'spatial_cells.csv', spatial)
    assert all(sum(r['n'] for r in spatial if r['position'] == prefix) == len(episodes) for prefix in ('start', 'goal'))
    # Joint start -> goal regions, rather than marginal maps alone.
    def region(r, prefix):
        x = r[prefix+'_x_m']
        y = r[prefix+'_y_m']
        xi = 0 if x < -.02 else 2 if x >= .02 else 1
        yi = 0 if y < -.12 else 2 if y >= .12 else 1
        return xi*3+yi
    region_names = [f'{x}/{y}' for x in ('back', 'middle', 'front') for y in ('left', 'center', 'right')]
    joint, cuts = [], []
    matrix = np.full((9, 9), np.nan)
    counts = np.zeros((9, 9), int)
    for si in range(9):
        for gi in range(9):
            selected = [e for e in episodes if region(e, 'start') == si and region(e, 'goal') == gi]
            item = record_summary(selected, f'{region_names[si]} -> {region_names[gi]}')
            item.update(start_region=region_names[si], goal_region=region_names[gi])
            joint.append(item)
            if selected:
                matrix[si, gi] = item['success_rate']*100
                counts[si, gi] = item['n']
    for label in sorted(set(e['direction'] for e in episodes)):
        for outside in (0, 1):
            for lo, hi in ((60, 100), (100, 150), (150, 250), (250, 1000)):
                selected = [e for e in episodes if e['direction'] == label and e['hand_outside'] == outside and lo <= e['initial_distance_mm'] < hi]
                item = record_summary(selected, f'{label}; outside={outside}; {lo}-{hi}mm')
                item.update(direction=label, outside=outside, distance_low_mm=lo, distance_high_mm=hi)
                cuts.append(item)
    write_csv(root/'start_goal_regions.csv', joint)
    write_csv(root/'direction_hand_distance.csv', cuts)
    figj, ax = plt.subplots(figsize=(12, 9), layout='constrained')
    im = ax.imshow(matrix, vmin=0, vmax=100, cmap='viridis', aspect='auto')
    for si in range(9):
        for gi in range(9):
            if counts[si, gi]:
                ax.text(gi, si, f'{matrix[si, gi]:.0f}%\nn={counts[si, gi]}', ha='center', va='center',
                        color='white', fontsize=8, bbox=dict(facecolor='black', alpha=.3, edgecolor='none', pad=1))
    ax.set(xticks=range(9), xticklabels=region_names, yticks=range(9), yticklabels=region_names,
           xlabel='Goal region', ylabel='Start region', title='Start -> goal success (%) and sample count; blank = unobserved')
    ax.tick_params(axis='x', labelrotation=40)
    figj.colorbar(im, ax=ax, label='Success (%)', shrink=.7)
    figj.savefig(fig/'start_goal_regions.png')
    plt.close(figj)
    fig2, axes = plt.subplots(1, 3, figsize=(15, 4.4), layout='constrained')
    direction_rows = [r for r in groups if r['dimension'] == 'direction']
    labels = [r['value'] for r in direction_rows]
    rates = np.array([r['success_rate'] for r in direction_rows])*100
    low = rates-np.array([r['ci_low'] for r in direction_rows])*100
    high = np.array([r['ci_high'] for r in direction_rows])*100-rates
    axes[0].barh(labels, rates, xerr=[low, high], color='#336d9f')
    axes[0].set(xlim=(0, 100), xlabel='Success (%); Wilson 95% CI', title='Direction differences')
    for i, r in enumerate(direction_rows):
        axes[0].text(2, i, f'n={r["n"]}', color='white', va='center', fontsize=8)
    axes[1].scatter([r['initial_distance_mm'] for r in episodes], [r['final_mm'] for r in episodes],
                    c=[r['success'] for r in episodes], cmap='coolwarm_r', alpha=.22, s=9, rasterized=True)
    axes[1].axhline(30, color='black', ls='--', lw=1)
    axes[1].set(xlabel='Initial goal distance (mm)', ylabel='Final error (mm)', title='Longer moves and endpoint error')
    axes[2].plot(time, total['goal']/total['count']*100, label='Inside 3 cm')
    axes[2].plot(time, total['contact']/total['count']*100, label='Target contact')
    axes[2].set(xlabel='Episode time (s)', ylabel='Active episodes (%)', ylim=(0, 100), title='Native 10 s horizon')
    axes[2].legend()
    fig2.savefig(fig/'directions_and_time.png')
    plt.close(fig2)
    fig3, axes = plt.subplots(1, 3, figsize=(14, 4.3), layout='constrained')
    eligible_obs = [r for r in episodes if r['obstacles']]
    for ok, label, color in ((True, 'Success', '#238b67'), (False, 'Failure', '#c55342')):
        values = np.sort([r['obstacle_peak_xy_mm'] for r in eligible_obs if bool(r['success']) == ok])
        if len(values):
            axes[0].plot(values, np.arange(1, len(values)+1)/len(values)*100, label=f'{label} n={len(values)}', color=color)
    axes[0].axvline(10, color='black', lw=1, ls='--')
    axes[0].set(xscale='symlog', xlabel='Max obstacle XY displacement (mm)', ylabel='Cumulative episodes (%)', title='Collateral movement; obstacle scenes only')
    axes[0].set_xlim(left=0)
    axes[0].legend(fontsize=8)
    axes[1].scatter([r['transport_contact_fraction'] for r in episodes], [r['final_mm'] for r in episodes], alpha=.2, s=9)
    axes[1].set(xlabel='Contact fraction: first contact to first entry/end', ylabel='Final error (mm)', title='Contact continuity and endpoint error')
    axes[2].barh(list(summary['outcomes']), list(summary['outcomes'].values()), color='#526b80')
    axes[2].set(xlabel='Episodes', title='Exclusive outcome buckets')
    axes[2].tick_params(axis='y', labelsize=8)
    fig3.savefig(fig/'contact_and_interference.png')
    plt.close(fig3)
    fige, axes = plt.subplots(1, 3, figsize=(14, 4.5), layout='constrained')
    for ok, label, color in ((True, 'Success', '#238b67'), (False, 'Failure', '#c55342')):
        selected = [e for e in episodes if bool(e['success']) == ok]
        values = np.sort([e['final_mm'] for e in selected])
        if len(values):
            axes[0].plot(values, np.arange(1, len(values)+1)/len(values)*100, label=f'{label} n={len(values)}', color=color)
        for ax in axes[1:]:
            ax.scatter([e['final_cross_mm'] for e in selected], [e['final_along_mm'] for e in selected], color=color, alpha=.3, s=9, label=label)
    axes[0].axvline(30, color='black', ls='--', lw=1)
    axes[0].set(xscale='symlog', xlabel='Final goal distance (mm)', ylabel='Cumulative episodes (%)', title='Endpoint accuracy')
    axes[0].set_xlim(left=0)
    axes[0].legend(fontsize=8)
    for ax in axes[1:]:
        ax.add_patch(plt.Circle((0, 0), 30, fill=False, color='black', ls='--', lw=1))
        ax.axhline(0, color='gray', lw=.5)
        ax.axvline(0, color='gray', lw=.5)
        ax.set(xlabel='Cross-track error (mm)', ylabel='Along-goal error (mm); + = overshoot', aspect='equal')
    axes[1].set_title('All final positions relative to goal')
    axes[2].set(xlim=(-100, 100), ylim=(-100, 100), title='Central +/-100 mm (zoom)')
    fige.savefig(fig/'endpoint_errors.png')
    plt.close(fige)
    # Deterministic examples selected by explicit rules, all IDs retained.
    candidates = [int(np.argmax([r['obstacle_peak_xy_mm'] for r in episodes])),
                  int(np.argmax([r['final_mm'] for r in episodes]))]
    for category in ('success', 'entered_then_lost', 'no_target_contact', 'underreach_or_lateral_error'):
        indices = [i for i, r in enumerate(episodes) if r['outcome'] == category]
        if indices:
            candidates.append(sorted(indices, key=lambda i: episodes[i]['final_mm'])[len(indices)//2])
    candidates = list(dict.fromkeys(candidates))[:6]
    case_rows = []
    fig4, axes = plt.subplots(2, 3, figsize=(13, 9), layout='constrained')
    for ax, index in zip(axes.flat, candidates):
        e, p = episodes[index], paths[index]
        ax.plot(p[:, 1]*100, p[:, 0]*100, color='#336d9f', lw=1.2)
        ax.scatter(e['start_y_m']*100, e['start_x_m']*100, marker='o', s=30, label='Start')
        ax.scatter(e['goal_y_m']*100, e['goal_x_m']*100, marker='x', s=50, color='red', label='Goal')
        ax.add_patch(plt.Circle((e['goal_y_m']*100, e['goal_x_m']*100), 3, fill=False, color='red', lw=.8))
        for obj in objects:
            if (obj['run'], obj['env'], obj['episode']) == (e['run'], e['env'], e['episode']):
                ax.plot([obj['start_y_m']*100, obj['final_y_m']*100], [obj['start_x_m']*100, obj['final_x_m']*100], color='gray', marker='.', lw=1)
        ax.set(title=f'{e["run"]} env{e["env"]} ep{e["episode"]}\n{e["outcome"]}; final {e["final_mm"]:.1f} mm',
               xlabel='Shelf Y (cm)', ylabel='Shelf X (cm); front +', aspect='equal')
        ax.add_patch(plt.Rectangle((-50, -20), 100, 40, fill=False, color='gray', ls=':', lw=.7))
        ax.autoscale_view()
        ax.invert_yaxis()
        ax.legend(fontsize=7, loc='upper right')
        case_rows.append(e)
    for ax in list(axes.flat)[len(candidates):]:
        ax.set_visible(False)
    fig4.savefig(fig/'cases.png')
    plt.close(fig4)
    write_csv(root/'cases.csv', case_rows)
    (root/'summary.json').write_text(json.dumps(dict(overall=summary, sources=sources, quality=quality,
                                                   expected_episodes=sum(r['n'] for r in seed_summaries)), indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
