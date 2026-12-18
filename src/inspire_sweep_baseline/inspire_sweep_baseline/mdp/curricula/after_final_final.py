"""After-Final-Final v0 schedules, indexed by absolute PPO iteration."""

from isaaclab.managers import CurriculumTermCfg

from ..curriculum_functions.after_final_final import forbidden_radius_schedule, lateral_start_value
from ..curriculum_functions.contact_sweep_clutter_fusion_holding import reward_schedule


def after_final_final_curriculum():
    """Hold the initial values until 5,000, then take seven equal steps."""
    def term(func, initial, final, **params):
        return CurriculumTermCfg(func=func, params={
            'points': ((2_500, initial), (20_000, final)), 'interval': 2_500, **params,
        })

    return {
        'action_rate_weight': term(reward_schedule, -.005, -.03, term_name='action_rate'),
        'obstacle_contact_weight': term(reward_schedule, -.012, -.12, term_name='obstacle_contact'),
        'obstacle_displacement_weight': term(reward_schedule, -.15, -1.5, term_name='obstacle_displacement'),
        'forbidden_radius_scale': term(forbidden_radius_schedule, 2., .5),
    }


def lateral_spawn_curriculum():
    # The maximum possible interior |EEF.y - target.y| is .449 + .350 m.
    # A finite .8 m therefore opens the entire window, including exterior starts.
    stages = ((0, 0., 0.), (5000, .03, .12), (7500, .06, .15), (10000, .10, .18),
              (12500, .15, .24), (15000, .20, .32), (17500, .25, .45), (20000, .30, .80))
    return {
        name: CurriculumTermCfg(func=lateral_start_value, params={
            'name': name, 'points': tuple((row[0], row[column]) for row in stages),
        })
        for column, name in enumerate(('same_side_probability', 'same_side_limit_m'), start=1)
    }


def motion_curriculum():
    """Separate action cost, clutter costs, layout difficulty and continuous spawn widths."""
    from ..curriculum_functions.after_final_final import FIRST_COST_STEPS, motion_spawn_schedule

    terms = after_final_final_curriculum()
    action, clutter, radius = FIRST_COST_STEPS
    for name, first in (('action_rate_weight', action), ('obstacle_contact_weight', clutter),
                        ('obstacle_displacement_weight', clutter), ('forbidden_radius_scale', radius)):
        params = terms[name].params
        initial, final = params['points']
        params.update(points=((first-3000, initial[1]), (first+18000, final[1])), interval=3000)
    for name, start in (('lateral_spawn_phase', 5000), ('pull_spawn_phase', 6000), ('push_spawn_phase', 7000)):
        terms[name] = CurriculumTermCfg(func=motion_spawn_schedule, params={'name': name, 'start': start})
    return terms


def v3_curriculum():
    """Keep v1 hand timing through 21k. Only layout clearance changes afterwards."""
    terms = motion_curriculum()
    for name in ('action_rate_weight', 'obstacle_contact_weight', 'obstacle_displacement_weight'):
        del terms[name]
    for name in ('lateral_spawn_phase', 'pull_spawn_phase', 'push_spawn_phase'):
        terms[name].params['stop'] = 21_000
    terms['forbidden_radius_scale'].params.update(
        points=((0, 2.), (5_000, 2.), (9_000, 1.75), (13_000, 1.50),
                (17_000, 1.35), (23_000, 1.35), (27_000, 1.20), (31_000, 1.)),
        interval=1,
    )
    return terms
