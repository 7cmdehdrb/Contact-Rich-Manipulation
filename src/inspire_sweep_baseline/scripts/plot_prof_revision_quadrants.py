"""Publication figures from native Prof Revision evaluation episode CSVs.

Clock view: up=-shelf X, right=+shelf Y. Direction starts at the initial
tracked OBB center. Q1/Q2/Q3/Q4 are centered at 12/9/6/3 o'clock.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Circle, Wedge
from matplotlib.ticker import FormatStrFormatter, MaxNLocator
import numpy as np

from plot_sweep_results import QUADRANTS, QUADRANT_COLORS, error_box_statistics, filter_large_errors

SCATTER_COLORS = dict(Q1='#679B45', Q2='#D8893D', Q3='#3E9694', Q4='#8D6BB3')


def clock_quadrant(dx, dy):
    if not np.isfinite([dx, dy]).all() or np.hypot(dx, dy) <= 1e-12:
        return 'undefined'
    angle = np.degrees(np.arctan2(dy, -dx)) % 360.
    # Diagonal boundaries belong to the clockwise following sector.
    index = int(((angle + 45. + 1e-10) % 360.) // 90.)
    return ('Q1', 'Q4', 'Q3', 'Q2')[index]


def read_csv(path):
    with path.open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    if not rows:
        raise ValueError(f'No rows for {path}')
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def apply_position_delta_contact(rows, run):
    """Recount movement within each episode at the tracked visible OBB center."""
    dt = float(json.loads((run / 'metadata.json').read_text(encoding='utf-8'))['control_dt_s'])
    fields = ('env_id', 'episode_id', 'episode_step', 'initial_shelf', 'object_shelf',
              'contact_accepted', 'contact_instant')
    parts = {key: [] for key in fields}
    for path in sorted((run / 'raw').glob('steps_*.npz')):
        with np.load(path) as data:
            for key in fields:
                parts[key].append(data[key])
    data = {key: np.concatenate(value) for key, value in parts.items()}
    order = np.lexsort((data['episode_step'], data['episode_id'], data['env_id']))
    env, episode, step = (data[key][order] for key in fields[:3])
    starts = np.r_[True, (env[1:] != env[:-1]) | (episode[1:] != episode[:-1])]
    position = data['object_shelf'][order]
    previous = np.roll(position, 1, axis=0)
    previous[starts] = data['initial_shelf'][order][starts]
    if np.any(step[starts] != 1) or np.any(np.diff(step)[~starts[1:]] != 1):
        raise ValueError('Position-delta contact requires contiguous steps starting at 1')
    speed = np.linalg.norm(position - previous, axis=1) / dt
    moving = np.isfinite(speed) & (speed >= .001)
    boundaries = np.r_[np.flatnonzero(starts), len(order)]
    lookup = {(int(row['env_id']), int(row['episode_id'])): row for row in rows}
    for left, right in zip(boundaries[:-1], boundaries[1:]):
        row = lookup[(int(env[left]), int(episode[left]))]
        if int(row['steps']) != right - left:
            raise ValueError('Raw episode length differs from episode CSV')
        for key in ('valid_speed_steps', 'invalid_speed_steps', 'moving_steps',
                    'moving_contact_steps', 'moving_instant_contact_steps',
                    'moving_duration_s', 'moving_contact_duration_s', 'moving_contact_ratio'):
            row['native_velocity_' + key] = row[key]
        mask = moving[left:right]
        count = int(mask.sum())
        contact = int((mask & data['contact_accepted'][order[left:right]]).sum())
        row.update(valid_speed_steps=int(np.isfinite(speed[left:right]).sum()),
                   invalid_speed_steps=int((~np.isfinite(speed[left:right])).sum()),
                   moving_steps=count, moving_contact_steps=contact,
                   moving_instant_contact_steps=int((mask & data['contact_instant'][order[left:right]]).sum()),
                   moving_duration_s=count * dt, moving_contact_duration_s=contact * dt,
                   moving_contact_ratio=contact / count if count else '')
    if len(boundaries) - 1 != len(rows):
        raise ValueError('Raw episodes differ from completed episode CSV')
    return dict(source='tracked_visible_OBB_position_delta', threshold_m_s=.001,
                control_dt_s=dt, dimensions=3,
                first_step_previous_position='initial_shelf snapshot of same episode',
                contact='unchanged native contact_accepted: normal load >= .01N, 2 of last 3 policy steps')


def render(source, output=None, seed=42, per_group=200, contact_speed_source='native-velocity'):
    source = Path(source).resolve()
    output = Path(output).resolve() if output else source / 'publication'
    output.mkdir(parents=True, exist_ok=True)
    font_path = font_manager.findfont('Times New Roman', fallback_to_default=False)
    rows = [r for r in read_csv(source / 'episodes.csv') if r['completed'] == '1']
    if contact_speed_source == 'position-delta':
        contact_definition = apply_position_delta_contact(rows, source.parent)
    elif contact_speed_source == 'native-velocity':
        contact_definition = dict(source='native_world_COM_linear_velocity', threshold_m_s=.001,
                                  dimensions=3, contact='native contact_accepted')
    else:
        raise ValueError(f'Unknown contact speed source: {contact_speed_source}')
    for row in rows:
        row['plot_group'] = clock_quadrant(
            float(row['goal_x_m']) - float(row['initial_x_m']),
            float(row['goal_y_m']) - float(row['initial_y_m']))
    if any(r['plot_group'] == 'undefined' for r in rows):
        raise ValueError('Undefined initial-target-to-goal direction')
    timeouts = [r for r in rows if r['horizon_reached'] == '1' and r['time_out'] == '1']
    filtered, excluded, filtering = filter_large_errors(timeouts)
    boxes = [r for r in error_box_statistics(filtered, QUADRANTS) if r['label'] != 'all']
    full_boxes = [r for r in error_box_statistics(timeouts, QUADRANTS) if r['label'] != 'all']
    write_csv(output / 'episodes_with_quadrants.csv', rows)
    write_csv(output / 'error_boxplot.csv', boxes)
    write_csv(output / 'error_boxplot_full.csv', full_boxes)
    # Headers still exist when there are no excluded episodes.
    with (output / 'excluded_boxplot_episodes.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(excluded)
    summary = []
    for group in ('all', *QUADRANTS):
        selected = rows if group == 'all' else [r for r in rows if r['plot_group'] == group]
        timed = [r for r in selected if r['horizon_reached'] == '1' and r['time_out'] == '1']
        errors = np.array([float(r['error_xy_m']) * 100 for r in timed])
        moving = sum(int(r['moving_steps']) for r in selected)
        contact = sum(int(r['moving_contact_steps']) for r in selected)
        success = sum('success' in r['termination_terms'].split('|') for r in selected)
        summary.append(dict(group=group, episodes=len(selected), timeout_episodes=len(timed),
            early_ended=len(selected)-len(timed), success=success,
            success_pct=100*success/len(selected) if selected else None,
            timeout_within_3cm_pct=100*np.mean(errors <= 3.) if len(errors) else None,
            median_cm=float(np.median(errors)) if len(errors) else None,
            mean_cm=float(errors.mean()) if len(errors) else None,
            min_cm=float(errors.min()) if len(errors) else None,
            max_cm=float(errors.max()) if len(errors) else None,
            moving_steps=moving, moving_contact_steps=contact,
            moving_contact_pct=100*contact/moving if moving else None))
    write_csv(output / 'quadrant_summary.csv', summary)
    rng = np.random.default_rng(seed)
    samples = {}
    for group in QUADRANTS:
        candidates = [r for r in timeouts if r['plot_group'] == group]
        indices = rng.choice(len(candidates), min(per_group, len(candidates)), replace=False)
        samples[group] = [candidates[i] for i in sorted(indices)]
    write_csv(output / 'scatter_sample.csv', [r for group in QUADRANTS for r in samples[group]])
    chart_rows = summary[1:]

    def tidy(axis):
        axis.spines[['top', 'right']].set_visible(False)
        axis.tick_params(direction='out')

    def scatter(axis, groups=QUADRANTS, zoom=True):
        for group in groups:
            values = samples[group] if zoom else [r for r in timeouts if r['plot_group'] == group]
            axis.scatter([float(r['error_y_m'])*100 for r in values],
                         [-float(r['error_x_m'])*100 for r in values],
                         color=SCATTER_COLORS[group], edgecolors='none', s=17, alpha=.65, label=group)
        axis.axhline(0, color='#999999', lw=.7)
        axis.axvline(0, color='#999999', lw=.7)
        axis.add_patch(Circle((0, 0), 3., fill=False, color='#444444', ls='--', lw=1.1))
        if zoom:
            axis.set(xlim=(-5, 5), ylim=(-5, 5))
        axis.set(aspect='equal', xlabel='Shelf Y error (cm)', ylabel='−Shelf X error (cm)')
        axis.grid(alpha=.13)
        axis.legend(frameon=False, fontsize='small', loc='upper right', markerscale=1.6)

    def contact_bar(axis):
        values = [r['moving_contact_pct'] for r in chart_rows]
        axis.bar(QUADRANTS, [v or 0 for v in values], color=[QUADRANT_COLORS[q] for q in QUADRANTS], width=.64)
        for i, value in enumerate(values):
            axis.text(i, (value or 0)+2.2, f'{value:.1f}%' if value is not None else 'N/A', ha='center')
        axis.set(ylim=(0, 108), yticks=[0, 20, 40, 60, 80, 100], ylabel='Moving contact (%)')
        tidy(axis)

    def error_box(axis, statistics, limit=None, legend_loc='upper left'):
        positions = np.arange(4)*.72
        artists = axis.bxp(statistics, positions=positions, widths=.5, patch_artist=True,
            showmeans=True, showfliers=False, manage_ticks=True,
            boxprops=dict(linewidth=1.25, edgecolor='#252525'),
            whiskerprops=dict(linewidth=1.25, color='#252525'),
            capprops=dict(linewidth=1.25, color='#252525'),
            medianprops=dict(color='#252525', linewidth=1.7),
            meanprops=dict(marker='D', markersize=6, markerfacecolor='#252525', markeredgecolor='#252525'))
        for patch, group in zip(artists['boxes'], QUADRANTS):
            patch.set_facecolor(QUADRANT_COLORS[group])
            patch.set_alpha(.85)
        maximum = max(r['whishi'] for r in statistics)
        axis.set(ylim=(0, limit or max(1., np.ceil(maximum*1.04))),
                 xlim=(-.48, positions[-1]+.48), ylabel='Final XY error (cm)')
        axis.yaxis.set_major_locator(MaxNLocator(nbins=7, steps=[1, 2, 5, 10]))
        axis.yaxis.set_major_formatter(FormatStrFormatter('%g'))
        axis.legend([artists['medians'][0], artists['means'][0]], ['Median', 'Mean'], frameon=False,
                    loc=legend_loc)
        tidy(axis)

    def sectors(axis):
        # Schematic for direction boundaries, not a reconstructed environment image.
        for group, low, high in [('Q1', 45, 135), ('Q2', 135, 225), ('Q3', 225, 315), ('Q4', -45, 45)]:
            axis.add_patch(Wedge((0, 0), 12, low, high, width=6, facecolor=QUADRANT_COLORS[group],
                                 edgecolor='white', linewidth=1.6))
            angle = np.radians((low+high)/2)
            axis.text(9*np.cos(angle), 9*np.sin(angle), group, ha='center', va='center', weight='bold')
        axis.add_patch(Circle((0, 0), 1.3, facecolor='#58BDE2', edgecolor='#333333', lw=.8))
        axis.text(0, -3., 'Initial target', ha='center', va='center', fontsize='small')
        for x, y, label in [(0, 13.6, '12'), (13.6, 0, '3'), (0, -13.6, '6'), (-13.6, 0, '9')]:
            axis.text(x, y, label, ha='center', va='center')
        axis.set(xlim=(-15, 15), ylim=(-15, 15), aspect='equal')
        axis.axis('off')

    files = []
    def save(fig, stem):
        for suffix in ('png', 'pdf', 'svg'):
            filename = f'{stem}.{suffix}'
            fig.savefig(output / filename, dpi=220, facecolor='white', bbox_inches='tight', pad_inches=.08)
            files.append(filename)
        plt.close(fig)

    style = {'font.family': 'Times New Roman', 'font.size': 16,
             'axes.labelsize': 16, 'xtick.labelsize': 16, 'ytick.labelsize': 16,
             'legend.fontsize': 16, 'pdf.fonttype': 42, 'ps.fonttype': 42,
             'svg.fonttype': 'path',
             'axes.unicode_minus': True}
    with plt.rc_context(style):
        fig, axis = plt.subplots(figsize=(8, 6.8), layout='constrained')
        error_box(axis, boxes)
        save(fig, 'error_boxplot')
        fig, axis = plt.subplots(figsize=(8, 6.8), layout='constrained')
        error_box(axis, full_boxes, legend_loc='upper right')
        save(fig, 'error_boxplot_full')
        fig, axis = plt.subplots(figsize=(6, 5.4), layout='constrained')
        contact_bar(axis)
        save(fig, 'moving_contact_ratio')
        fig, axis = plt.subplots(figsize=(6, 6), layout='constrained')
        scatter(axis)
        save(fig, 'timeout_scatter_zoom')
        fig, axis = plt.subplots(figsize=(6, 6), layout='constrained')
        scatter(axis, zoom=False)
        save(fig, 'timeout_scatter_full')
        fig, axis = plt.subplots(figsize=(6, 5.4), layout='constrained')
        sectors(axis)
        save(fig, 'goal_direction_quadrants')
        fig, axis = plt.subplots(figsize=(6, 6), layout='constrained')
        for group in QUADRANTS:
            values = [r for r in rows if r['plot_group'] == group]
            axis.scatter([(float(r['goal_y_m'])-float(r['initial_y_m']))*100 for r in values],
                         [-(float(r['goal_x_m'])-float(r['initial_x_m']))*100 for r in values],
                         color=SCATTER_COLORS[group], s=13, alpha=.65, edgecolors='none', label=group)
        axis.axhline(0, color='#999999', lw=.7)
        axis.axvline(0, color='#999999', lw=.7)
        axis.set(xlabel='Goal − initial target, shelf Y (cm)', ylabel='Goal − initial target, −shelf X (cm)', aspect='equal')
        axis.legend(frameon=False, fontsize='small')
        axis.grid(alpha=.13)
        save(fig, 'generated_goal_directions')
        # Reference-style composition. The upper-left panel is explicitly a schematic.
        fig = plt.figure(figsize=(16, 7.8), layout='constrained')
        grid = fig.add_gridspec(4, 4, width_ratios=[1, 1, 1.15, 1.15],
                               height_ratios=[1, .08, 1, .08])
        axis = fig.add_subplot(grid[0, :2])
        sectors(axis)
        axis.set_title('Goal direction sectors', fontsize=16, pad=2)
        with plt.rc_context({'font.size': 11, 'axes.labelsize': 11, 'xtick.labelsize': 11,
                             'ytick.labelsize': 11, 'legend.fontsize': 11}):
            scatter(fig.add_subplot(grid[2, 0]))
            contact_bar(fig.add_subplot(grid[2, 1]))
        error_box(fig.add_subplot(grid[:3, 2:]), boxes)
        for slot, label in ((grid[1, :2], '(a)'), (grid[3, 0], '(b)'),
                            (grid[3, 1], '(c)'), (grid[3, 2:], '(d)')):
            caption = fig.add_subplot(slot)
            caption.axis('off')
            caption.text(.5, .5, label, transform=caption.transAxes,
                         ha='center', va='center', fontsize=16)
        save(fig, 'evaluation_overview')
    metadata = dict(source=str(source), font='Times New Roman', font_path=font_path,
        font_size_pt=16, overview_small_panels_font_size_pt=11, colors=QUADRANT_COLORS,
        overview_panel_labels={'(a)': 'goal direction sectors', '(b)': 'timeout scatter',
                               '(c)': 'moving contact', '(d)': 'error boxplot'},
        scatter_colors=SCATTER_COLORS,
        quadrant_origin='initial tracked visible OBB center',
        clock='12=-shelf X, 3=+shelf Y; diagonal boundaries included clockwise',
        quadrant_centers={'Q1': '12', 'Q2': '9', 'Q3': '6', 'Q4': '3'},
        quadrants={'Q1': '10:30-1:30', 'Q2': '7:30-10:30', 'Q3': '4:30-7:30', 'Q4': '1:30-4:30'},
        scatter_display='horizontal=+shelf Y, vertical=-shelf X; error=final-goal',
        scatter_sample_seed=seed, scatter_per_quadrant=per_group,
        scatter_sampled={q: len(v) for q, v in samples.items()},
        scatter_outside_zoom={q: sum(abs(float(r['error_x_m']))>.05 or abs(float(r['error_y_m']))>.05 for r in v) for q,v in samples.items()},
        scatter_outlier_filter=False, boxplot_filter=filtering,
        boxplot_whiskers='actual min and max of retained timeout errors; quartiles=25/75%, line=median, diamond=mean',
        error_boxplot_full='all timeout errors, no outlier exclusion',
        timeouts='all horizon_reached AND time_out, including simultaneous physical failures',
        contact='all complete episodes, including early failures; sum recognized-moving steps / sum moving steps; speed3D >= .001m/s',
        contact_movement_definition=contact_definition,
        schematic='direction boundaries only; radial extent is illustrative, no claim about OBB-relative feasible goal support',
        summary=summary, files=files)
    (output / 'figure_metadata.json').write_text(json.dumps(metadata, indent=2, ensure_ascii=False, allow_nan=False)+'\n', encoding='utf-8')
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--contact-speed-source', choices=('native-velocity', 'position-delta'),
                        default='native-velocity')
    args = parser.parse_args()
    print(render(args.input_dir, args.output_dir, args.seed, contact_speed_source=args.contact_speed_source))
