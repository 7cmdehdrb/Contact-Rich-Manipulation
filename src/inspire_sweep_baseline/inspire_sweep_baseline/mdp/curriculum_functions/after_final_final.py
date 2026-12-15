"""Layout curriculum for After-Final-Final v0."""

from .contact_sweep_clutter_fusion_holding import scheduled_value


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
