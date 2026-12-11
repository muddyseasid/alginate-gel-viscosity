"""Trimmed-anchor shift-invariant rheology normalization."""

from alginate_gel_viscosity.gel_rheology_norm.contracts import (
    ChannelScaleStats,
    FEATURE_NAMES,
    RheologyNormConfig,
    RheologyScalerState,
    ScaledVatSample,
    ScalerGenerationError,
)
from alginate_gel_viscosity.gel_rheology_norm.service import (
    GelRheologyNormService,
    empty_scaler_state,
)

__all__ = [
    "ChannelScaleStats",
    "FEATURE_NAMES",
    "GelRheologyNormService",
    "RheologyNormConfig",
    "RheologyScalerState",
    "ScaledVatSample",
    "ScalerGenerationError",
    "empty_scaler_state",
]
