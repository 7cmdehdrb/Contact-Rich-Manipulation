"""Layout curriculum for After-Final-Final v0."""

from bisect import bisect_right
from functools import lru_cache

from .contact_sweep_clutter_fusion_holding import scheduled_value


SPAWN_KNOTS = (0, 1000, 2000, 3000, 4000, 6000, 8000, 10000, 12000, 14000, 16000, 18000)
FIRST_COST_STEPS = (7500, 8500, 9500)


def forbidden_radius_schedule(env, env_ids, points, interval):
    """Use the current stage for new layouts, leaving live obstacles in place."""
    scale = scheduled_value(env.learning_iteration, points, interval)
    env._fast_layout.forbidden_scale = scale
    return scale


def lateral_start_value(env, env_ids, name, points):
    """Apply only to future resets. Rewinds and checkpoint loads use absolute iterations."""
    value = next(v for start, v in reversed(points) if env.learning_iteration >= start)
    setattr(env, name, value)
    return value


@lru_cache(maxsize=3)
def _spawn_ticks(start):
    changes = tuple(first+3000*i for first in FIRST_COST_STEPS for i in range(7))
    intervals = []
    for left, right in zip(SPAWN_KNOTS, SPAWN_KNOTS[1:]):
        step = 100 if right <= 3000 else 10
        ticks = range(start+left+(step if left else 0), start+right+1, step)
        intervals.append(tuple(t for t in ticks if all(abs(t-c) > 100 for c in changes)))
    return tuple(intervals)


def spawn_phase(iteration, start):
    """Fractional knot number, independent of reset frequency and earlier iterations."""
    for i, ticks in enumerate(_spawn_ticks(start)):
        if iteration < ticks[-1]:
            return i+bisect_right(ticks, iteration)/len(ticks)
    return float(len(SPAWN_KNOTS)-1)


def motion_spawn_schedule(env, env_ids, name, start, stop=None):
    iteration = env.learning_iteration
    phase = spawn_phase(iteration if stop is None else min(iteration, stop), start)
    setattr(env, name, phase)
    return phase
