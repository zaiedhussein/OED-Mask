"""Core architectural modules for OED-Mask and OED-Mask-MM."""

from .photometric import PhotometricCueBank
from .aleatoric_head import IsolatedAleatoricHead, VisibilityPrecisionCrossAttnBias
from .dk_vct import DKVCTCalibrator, compute_auiou_surrogates
from .dhc_coupler import TwoBasisDHCCoupler, MichaelisMentenDHCCoupler
from .hr_resproj import CompactHRResProj
from .objectness_head import OLNObjectnessHead, MicroHazardCenterSurroundHead
from .rc_iop import compute_micro_hazard_loss, max_iop, decode_rciop_instances
from .ols_projection import OLSOrthogonalProjector
from .oed_mask import OEDMask

__all__ = [
    "PhotometricCueBank",
    "IsolatedAleatoricHead",
    "VisibilityPrecisionCrossAttnBias",
    "DKVCTCalibrator",
    "compute_auiou_surrogates",
    "TwoBasisDHCCoupler",
    "MichaelisMentenDHCCoupler",
    "CompactHRResProj",
    "OLNObjectnessHead",
    "MicroHazardCenterSurroundHead",
    "compute_micro_hazard_loss",
    "max_iop",
    "decode_rciop_instances",
    "OLSOrthogonalProjector",
    "OEDMask",
]
