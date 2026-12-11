"""Data contracts for L2-proximal micro-batch viscosity gradient accumulation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


class GenerationFenceError(ValueError):
    """Raised when a staged gradient or optimizer step targets a stale generation."""


@dataclass(frozen=True)
class GradAccumConfig:
    """Hyperparameters for L2-proximal updates, clipping, and thermal damping."""

    base_lr: str = "0.08"
    l2_lambda: str = "0.015"
    max_grad_norm: str = "5.0"
    thermal_damping: str = "0.05"
    decimal_prec: int = 28
    quantize_step: str = "1e-12"

    def __post_init__(self) -> None:
        if float(self.base_lr) <= 0.0:
            raise ValueError("base_lr must be positive")
        if float(self.l2_lambda) < 0.0:
            raise ValueError("l2_lambda must be non-negative")
        if float(self.max_grad_norm) <= 0.0:
            raise ValueError("max_grad_norm must be positive")
        if float(self.thermal_damping) < 0.0:
            raise ValueError("thermal_damping must be non-negative")


@dataclass(frozen=True)
class PolymerWeightState:
    """Serialized regression weight checkpoint bound to a generation."""

    generation: int
    step_index: int
    weights: tuple[str, str, str, str]
    bias: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "generation": self.generation,
            "step_index": self.step_index,
            "weights": list(self.weights),
            "bias": self.bias,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> PolymerWeightState:
        w = raw["weights"]
        return cls(
            generation=int(raw["generation"]),
            step_index=int(raw["step_index"]),
            weights=(str(w[0]), str(w[1]), str(w[2]), str(w[3])),
            bias=str(raw["bias"]),
        )


@dataclass(frozen=True)
class StagedGradBuffer:
    """Snapshot of currently staged micro-batch gradient numerators."""

    generation: int
    staged_samples: int
    staged_weight: str
    grad_w_num: tuple[str, str, str, str]
    grad_b_num: str


@dataclass(frozen=True)
class ProximalStepReport:
    """Audit report emitted after applying an L2-proximal regression update."""

    generation: int
    step_index: int
    effective_lr: str
    raw_grad_norm: str
    clipped_grad_norm: str
    was_clipped: bool
    applied_samples: int
    weights: tuple[str, str, str, str]
    bias: str
