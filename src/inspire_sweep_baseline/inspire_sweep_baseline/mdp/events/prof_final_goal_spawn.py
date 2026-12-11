"""Independent V7 event configuration; reuse native reset/perception functions."""
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.utils import configclass

from ..event_functions.wrench_refactor import initialize_physics
from ..event_functions.prof_final import reset_goal_spawn_scene
from ..event_functions.prof_final_goal_spawn import initialize_v7_spawn_geometry
from ..common.prof_final_revision_spawn import sample_revision_spawn_scene
from ..common.prof_final_spawn_observer import observe_goal_spawn_volume_batch


@configclass
class ProfFinalGoalSpawnV7EventsCfg:
    object_geometry = EventTerm(func=initialize_v7_spawn_geometry, mode='prestartup')
    object_physics = EventTerm(func=initialize_physics, mode='startup', params={'mass_scale': 1.5})
    reset_all = None
    object_spawn = EventTerm(func=reset_goal_spawn_scene, mode='reset', params=dict(
        spawn_radius=None, edge_clearance=.02, min_goal_distance=.05, max_goal_distance=.15,
        excluded_x_half_angle=0., observation_noise=.01, visibility_threshold=.35,
        visibility_flip_probability=.01, observation_swap_probability=.1,
        position_std_m=.003, size_std_fraction=.03, angle_std_deg=2., support_std_m=.0003,
        obstacle_slot_swap_probability=.01, obstacle_slot_dropout_probability=.01,
        scene_observer=observe_goal_spawn_volume_batch,
        scene_sampler=sample_revision_spawn_scene, retry_occluded_target=True,
        ik_params=dict(front_clearance=(.08, .1), lateral_offset=(.1, .18),
            height_jitter=.02, height_offset=.01, initial_pose_mode='shelf_area_v1',
            initial_x_bounds=(-.2, .3), front_y_bounds=(-.45, .45),
            orientation_bounds_deg=(10., 5., 15.), max_tilt_deg=10.,
            hand_drive_bounds=((0., .3), (0., .55), (0., .55), (0., .55), (0., .5), (0., .15)),
            hand_self_clearance_m=.002, coupled_hand_spawn=True,
            outside_x_bounds=(.2+.08, .2+.1), outside_y_min_m=.1, outside_fraction=.2,
            base_front_margin_m=.05, max_initial_condition=80.,
            outside_reference=True, opposite_push_side=True, four_direction_hand_start=True)))
    robot_initial_pose = None
