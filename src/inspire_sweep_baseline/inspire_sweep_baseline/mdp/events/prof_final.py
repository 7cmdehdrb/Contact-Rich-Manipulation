"""Reference scene generation with upright, shelf-supported OBB perception."""

from isaaclab.utils import configclass

from ..event_functions.prof_final import reset_scene
from .prof_revision import ProfRevisionHardV0_3_4IKV3_1EventsCfg


@configclass
class ProfFinalEventsCfg(ProfRevisionHardV0_3_4IKV3_1EventsCfg):
    def __post_init__(self):
        super().__post_init__()
        self.object_spawn.func = reset_scene
        self.object_spawn.params['support_std_m'] = .0003


@configclass
class ProfFinalGoalSpawnEventsCfg(ProfFinalEventsCfg):
    def __post_init__(self):
        super().__post_init__()
        from ..event_functions.prof_final import initialize_goal_spawn_geometry, reset_goal_spawn_scene
        self.object_geometry.func = initialize_goal_spawn_geometry
        self.object_spawn.func = reset_goal_spawn_scene


@configclass
class ProfFinalGoalSpawnV2EventsCfg(ProfFinalGoalSpawnEventsCfg):
    def __post_init__(self):
        super().__post_init__()
        from ..event_functions.prof_final import initialize_segment_spawn_geometry
        self.object_geometry.func = initialize_segment_spawn_geometry


@configclass
class ProfFinalGoalSpawnV5EventsCfg(ProfFinalEventsCfg):
    def __post_init__(self):
        super().__post_init__()
        from ..event_functions.prof_final import initialize_revision_spawn_geometry, reset_goal_spawn_scene
        from ..common.prof_final_revision_spawn import sample_revision_spawn_scene
        self.object_geometry.func = initialize_revision_spawn_geometry
        self.object_spawn.func = reset_goal_spawn_scene
        self.object_spawn.params['scene_sampler'] = sample_revision_spawn_scene
        self.object_spawn.params['retry_occluded_target'] = True


@configclass
class ProfFinalGoalSpawnV6EventsCfg(ProfFinalGoalSpawnV5EventsCfg):
    def __post_init__(self):
        super().__post_init__()
        from ..event_functions.prof_final import initialize_v6_spawn_geometry
        self.object_geometry.func = initialize_v6_spawn_geometry
