"""Training loss functions for OED-Mask."""

from .guot_loss import ProductMeasureDiagGUOTLoss
from .open_loss import OpenLocalizationAndOELoss

__all__ = ["ProductMeasureDiagGUOTLoss", "OpenLocalizationAndOELoss"]
