"""Frozen perceived OBB observations and sensor-only Prof Final ablations."""

from isaaclab.utils import configclass

from .prof_revision import ProfRevisionPerceivedObservationsCfg


@configclass
class ProfFinalObservationsCfg(ProfRevisionPerceivedObservationsCfg):
    """The reference 108D policy group and sixteen perceived obstacle OBBs."""


@configclass
class ProfFinalWoFTObservationsCfg(ProfFinalObservationsCfg):
    """Remove only the six wrist F/T policy inputs."""

    def __post_init__(self):
        super().__post_init__()
        self.policy.wrist_wrench = None


@configclass
class ProfFinalWoTactileObservationsCfg(ProfFinalObservationsCfg):
    """Remove only the seventeen tactile policy inputs."""

    def __post_init__(self):
        super().__post_init__()
        self.policy.tactile = None


@configclass
class ProfFinalWoFTTactileObservationsCfg(ProfFinalObservationsCfg):
    """Remove the F/T and tactile inputs while retaining both sensors."""

    def __post_init__(self):
        super().__post_init__()
        self.policy.wrist_wrench = None
        self.policy.tactile = None
