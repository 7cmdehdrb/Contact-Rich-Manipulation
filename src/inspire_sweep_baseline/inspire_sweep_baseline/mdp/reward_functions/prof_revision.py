"""Signed progress is a distance increment; formation is a bounded rate."""


def reaching(env):
    return env._stabilize_state.reach_delta / env.step_dt


def contact_formation(env):
    return env._formation


def obstacle_all_contact_load(env):
    return env._obstacle_protection.contact_rate


def obstacle_obb_displacement_increment(env):
    return env._obstacle_protection.displacement_increment / env.step_dt


def precision_sweep_progress(env):
    return env._stabilize_state.precision_positive / env.step_dt


def formation_sweep_progress(env):
    return precision_sweep_progress(env) * (1. + env._formation.clamp(0., 1.))


def precision_sweep_retreat(env):
    return env._stabilize_state.precision_retreat / env.step_dt


def combined_action_rate_l2(env, max_cost_per_group=100., hand_scale=1.):
    """Scale the hand contribution after independently capping both groups."""
    from .sweep_simple import finger_action_rate_l2

    return (finger_action_rate_l2(env, 'arm', max_cost_per_group)
            + hand_scale * finger_action_rate_l2(env, 'hand', max_cost_per_group))


def pull_shelf_failure(env):
    """Charge the current shelf termination once, including displacement-only failures."""
    return env.termination_manager.get_term('shelf_failure').float() / env.step_dt


def combined_joint_velocity_l2(env, arm_asset_cfg, hand_asset_cfg, max_cost_per_group=100.):
    """Keep the original named DOFs and separate ceilings, then sum costs."""
    from .goal_rewards import joint_vel_l2

    return (joint_vel_l2(env, arm_asset_cfg, max_cost_per_group)
            + joint_vel_l2(env, hand_asset_cfg, max_cost_per_group))


def arm_joint_velocity_margin(env, asset_cfg, free_speed=0.8, limit_speed=1.0):
    """Squared maximum arm-speed excess; RewardManager applies weight and dt."""
    import math

    if not (math.isfinite(free_speed) and math.isfinite(limit_speed)
            and 0.0 <= free_speed < limit_speed):
        raise ValueError('Expected finite 0 <= free_speed < limit_speed')
    velocity = env.scene[asset_cfg.name].data.joint_vel[:, asset_cfg.joint_ids]
    speed = velocity.abs().amax(dim=-1)
    return ((speed - free_speed) / (limit_speed - free_speed)).clamp(0.0, 1.0).square()
