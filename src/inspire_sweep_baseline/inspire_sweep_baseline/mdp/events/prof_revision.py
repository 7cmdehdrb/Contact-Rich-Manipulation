"""Simple startup physics and integrated circle/Warp reset."""
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.utils import configclass
from ..event_functions.wrench_refactor import initialize_physics
from ..event_functions.wrench_refactor_relative_ik_test import initialize_fast_geometry, fast_reset_scene
from ..event_functions.prof_revision import reset_scene
from ..event_functions.prof_revision import reset_hard_scene
from ..event_functions.prof_revision import initialize_wide_geometry
from ..common.prof_revision_layout import ProfRevisionHardLayout

@configclass
class ProfRevisionEventsCfg:
    object_geometry = EventTerm(func=initialize_fast_geometry, mode='prestartup')
    object_physics = EventTerm(func=initialize_physics, mode='startup', params={'mass_scale': 1.5})
    reset_all = None
    object_spawn = EventTerm(func=reset_scene, mode='reset', params={'spawn_radius': 0.02, 'edge_clearance': 0.02, 'min_goal_distance': 0.06, 'max_goal_distance': 0.12, 'excluded_x_half_angle': 0.5235987755982988, 'observation_noise': 0.01, 'visibility_threshold': 0.35, 'visibility_flip_probability': 0.01, 'observation_swap_probability': 0.1, 'ik_params': dict(front_clearance=(0.08, 0.1), lateral_offset=(0.1, 0.18), height_jitter=0.02, height_offset=0.01)})
    robot_initial_pose = None


@configclass
class ProfRevisionHardEventsCfg(ProfRevisionEventsCfg):
    def __post_init__(self):
        self.object_geometry.params['layout_class'] = ProfRevisionHardLayout
        self.object_spawn.func = reset_hard_scene
        self.object_spawn.params.update(min_goal_distance=.05, max_goal_distance=None)


@configclass
class ProfRevisionV0_3_3IKEventsCfg(ProfRevisionEventsCfg):
    def __post_init__(self):
        self.object_spawn.params['ik_params'].update(initial_pose_mode='front_area', front_y_bounds=(-.5, .5))


@configclass
class ProfRevisionV0_3_3IKV1EventsCfg(ProfRevisionEventsCfg):
    def __post_init__(self):
        self.object_spawn.params['ik_params'].update(
            initial_pose_mode='shelf_area_v1', initial_x_bounds=(-.2, .3), front_y_bounds=(-.25, .25))


@configclass
class ProfRevisionHardV0_3_4IKEventsCfg(ProfRevisionV0_3_3IKV1EventsCfg):
    def __post_init__(self):
        super().__post_init__()
        self.object_geometry.func = initialize_wide_geometry
        self.object_spawn.params.update(spawn_radius=None, max_goal_distance=None)
        self.object_spawn.params['ik_params'].update(
            front_y_bounds=(-.45, .45), orientation_bounds_deg=(10., 5., 15.), max_tilt_deg=10.,
            hand_drive_bounds=((0., .3), (0., .55), (0., .55), (0., .55), (0., .5), (0., .15)),
            hand_self_clearance_m=.002, coupled_hand_spawn=True,
            outside_x_bounds=(.25, .50), outside_y_min_m=.12, outside_fraction=.2,
            base_front_margin_m=.05, max_initial_condition=80.)


@configclass
class ProfRevisionHardV0_3_4IKV1EventsCfg(ProfRevisionHardV0_3_4IKEventsCfg):
    def __post_init__(self):
        super().__post_init__()
        from ..event_functions.prof_revision import initialize_short_geometry
        self.object_geometry.func = initialize_short_geometry
        self.object_spawn.params.update(min_goal_distance=.05, max_goal_distance=.10)


@configclass
class ProfRevisionHardV0_3_4IKV3EventsCfg(ProfRevisionHardV0_3_4IKV1EventsCfg):
    def __post_init__(self):
        super().__post_init__()
        # v0_3_4's exterior window is relative to the target and push direction.
        p = self.object_spawn.params['ik_params']
        p.update(outside_reference=True, opposite_push_side=True,
                 outside_x_bounds=tuple(.2+v for v in p['front_clearance']),
                 outside_y_min_m=p['lateral_offset'][0])


@configclass
class ProfRevisionHardV0_3_4IKV3_1EventsCfg(ProfRevisionHardV0_3_4IKV3EventsCfg):
    def __post_init__(self):
        super().__post_init__()
        from ..event_functions.prof_revision import reset_perceived_scene
        self.object_spawn.func = reset_perceived_scene
        self.object_spawn.params.update(position_std_m=.003, size_std_fraction=.03, angle_std_deg=2.)
