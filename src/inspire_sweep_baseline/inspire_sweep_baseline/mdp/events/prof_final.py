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
