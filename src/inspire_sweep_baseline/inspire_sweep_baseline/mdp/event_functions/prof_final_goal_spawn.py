"""V7 startup binds its fused packing geometry to the native reset lifecycle."""
from functools import partial

from .wrench_refactor_relative_ik_test import initialize_fast_geometry
from ..common.prof_final_goal_spawn_layout import GoalSpawnV7Layout


def initialize_v7_spawn_geometry(env, env_ids):
    initialize_fast_geometry(env, env_ids, layout_class=partial(
        GoalSpawnV7Layout, workspace_inset=env.cfg.target_workspace_inset_m,
        spawn_extra_inset=0., start_y_limit=env.cfg.target_start_center_y_limit_m))
    env._fast_layout.failure_directory = getattr(env.cfg, 'log_dir', None)
    env._fast_layout.allow_partial_packing = getattr(env.cfg, 'allow_partial_packing', False)
