"""L2-proximal micro-batch gradient accumulator with thermal damping and fencing."""

from __future__ import annotations

from decimal import Decimal, ROUND_HALF_EVEN, localcontext

from alginate_gel_viscosity.calcify_shard_fold.contracts import (
    CalcifyFoldSummary,
    UPPER_TRI_PAIRS,
)
from alginate_gel_viscosity.polymer_grad_accum.contracts import (
    GenerationFenceError,
    GradAccumConfig,
    PolymerWeightState,
    ProximalStepReport,
    StagedGradBuffer,
)

_ZERO_4 = ("0.000000000000",) * 4


def initial_weight_state(generation: int = 0) -> PolymerWeightState:
    """Create a zero-initialized viscosity regression weight snapshot."""
    return PolymerWeightState(
        generation=generation,
        step_index=0,
        weights=_ZERO_4,
        bias="0.000000000000",
    )


class PolymerGradAccumService:
    """Accumulates exact micro-batch viscosity gradients and applies L2-proximal steps."""

    def __init__(self, config: GradAccumConfig | None = None) -> None:
        self._config = config or GradAccumConfig()
        self._quant = Decimal(self._config.quantize_step)
        self._zero_q = Decimal(0).quantize(self._quant)
        self._base_lr = Decimal(self._config.base_lr)
        self._l2_lambda = Decimal(self._config.l2_lambda)
        self._max_norm = Decimal(self._config.max_grad_norm)
        self._damping = Decimal(self._config.thermal_damping)

        self._active_generation: int = 0
        self._step_index: int = 0
        self._weights: list[Decimal] = [Decimal(0)] * 4
        self._bias: Decimal = Decimal(0)

        self._staged_samples: int = 0
        self._staged_weight: Decimal = Decimal(0)
        self._staged_x_sum: list[Decimal] = [Decimal(0)] * 4
        self._staged_xtx: list[Decimal] = [Decimal(0)] * len(UPPER_TRI_PAIRS)
        self._staged_xty: list[Decimal] = [Decimal(0)] * 4
        self._staged_y_sum: Decimal = Decimal(0)

    @property
    def active_generation(self) -> int:
        return self._active_generation

    @property
    def step_index(self) -> int:
        return self._step_index

    def _q(self, value: Decimal) -> Decimal:
        out = value.quantize(self._quant, rounding=ROUND_HALF_EVEN)
        return self._zero_q if out == 0 else out

    def _fmt(self, value: Decimal) -> str:
        with localcontext() as ctx:
            ctx.prec = self._config.decimal_prec
            return format(self._q(value), "f")

    def _wipe_staged(self) -> None:
        self._staged_samples = 0
        self._staged_weight = Decimal(0)
        self._staged_x_sum = [Decimal(0)] * 4
        self._staged_xtx = [Decimal(0)] * len(UPPER_TRI_PAIRS)
        self._staged_xty = [Decimal(0)] * 4
        self._staged_y_sum = Decimal(0)

    def _compute_grad_numerators(self) -> tuple[list[Decimal], Decimal]:
        """Derive exact unnormalized MSE gradient numerators from staged statistics."""
        with localcontext() as ctx:
            ctx.prec = self._config.decimal_prec
            mat = [[Decimal(0)] * 4 for _ in range(4)]
            for idx, (row, col) in enumerate(UPPER_TRI_PAIRS):
                val = self._staged_xtx[idx]
                mat[row][col] = val
                mat[col][row] = val

            grad_w_num: list[Decimal] = []
            for row in range(4):
                dot_mw = sum(
                    (mat[row][col] * self._weights[col] for col in range(4)),
                    Decimal(0),
                )
                num_i = Decimal(2) * (
                    dot_mw + self._bias * self._staged_x_sum[row] - self._staged_xty[row]
                )
                grad_w_num.append(self._q(num_i))

            dot_xw = sum(
                (self._staged_x_sum[col] * self._weights[col] for col in range(4)),
                Decimal(0),
            )
            grad_b_num = self._q(
                Decimal(2) * (dot_xw + self._staged_weight * self._bias - self._staged_y_sum)
            )
            return grad_w_num, grad_b_num

    def snapshot_weights(self) -> PolymerWeightState:
        """Return immutable snapshot of current regression weights."""
        return PolymerWeightState(
            generation=self._active_generation,
            step_index=self._step_index,
            weights=(
                self._fmt(self._weights[0]),
                self._fmt(self._weights[1]),
                self._fmt(self._weights[2]),
                self._fmt(self._weights[3]),
            ),
            bias=self._fmt(self._bias),
        )

    def staged_buffer(self) -> StagedGradBuffer:
        """Inspect staged micro-batch gradient numerators without mutating state."""
        grad_w_num, grad_b_num = self._compute_grad_numerators()
        return StagedGradBuffer(
            generation=self._active_generation,
            staged_samples=self._staged_samples,
            staged_weight=self._fmt(self._staged_weight),
            grad_w_num=(
                self._fmt(grad_w_num[0]),
                self._fmt(grad_w_num[1]),
                self._fmt(grad_w_num[2]),
                self._fmt(grad_w_num[3]),
            ),
            grad_b_num=self._fmt(grad_b_num),
        )

    def stage_fold(
        self,
        fold: CalcifyFoldSummary,
        expected_generation: int,
    ) -> StagedGradBuffer:
        """Stage a folded micro-batch into exact sufficient-statistic gradient buffers."""
        if expected_generation != self._active_generation:
            raise GenerationFenceError(
                f"stale generation {expected_generation}; active is {self._active_generation}"
            )
        if fold.sample_count <= 0 or Decimal(fold.total_weight) <= Decimal(0):
            return self.staged_buffer()

        with localcontext() as ctx:
            ctx.prec = self._config.decimal_prec
            self._staged_samples += fold.sample_count
            self._staged_weight = self._q(self._staged_weight + Decimal(fold.total_weight))
            for idx in range(4):
                self._staged_x_sum[idx] = self._q(
                    self._staged_x_sum[idx] + Decimal(fold.feature_sum[idx])
                )
                self._staged_xty[idx] = self._q(
                    self._staged_xty[idx] + Decimal(fold.xty[idx])
                )
            for idx in range(len(UPPER_TRI_PAIRS)):
                self._staged_xtx[idx] = self._q(
                    self._staged_xtx[idx] + Decimal(fold.xtx_upper[idx])
                )
            self._staged_y_sum = self._q(self._staged_y_sum + Decimal(fold.target_sum))
        return self.staged_buffer()

    def apply_proximal_step(self, expected_generation: int) -> ProximalStepReport:
        """Apply thermal-damped, norm-clipped L2-proximal step and clear staged buffer."""
        if expected_generation != self._active_generation:
            raise GenerationFenceError(
                f"stale generation {expected_generation}; active is {self._active_generation}"
            )

        with localcontext() as ctx:
            ctx.prec = self._config.decimal_prec
            lr_eff = self._base_lr / (Decimal(1) + self._damping * Decimal(self._step_index))

            if self._staged_samples <= 0 or self._staged_weight <= Decimal(0):
                state = self.snapshot_weights()
                return ProximalStepReport(
                    generation=self._active_generation,
                    step_index=self._step_index,
                    effective_lr=self._fmt(lr_eff),
                    raw_grad_norm=self._fmt(Decimal(0)),
                    clipped_grad_norm=self._fmt(Decimal(0)),
                    was_clipped=False,
                    applied_samples=0,
                    weights=state.weights,
                    bias=state.bias,
                )

            grad_w_num, grad_b_num = self._compute_grad_numerators()
            grad_w = [val / self._staged_weight for val in grad_w_num]
            grad_b = grad_b_num / self._staged_weight

            norm_sq = sum((g * g for g in grad_w), Decimal(0)) + grad_b * grad_b
            raw_norm = norm_sq.sqrt() if norm_sq > Decimal(0) else Decimal(0)

            was_clipped = raw_norm > self._max_norm
            if was_clipped and raw_norm > Decimal(0):
                scale = self._max_norm / raw_norm
                grad_w = [g * scale for g in grad_w]
                grad_b = grad_b * scale
                clipped_norm = self._max_norm
            else:
                clipped_norm = raw_norm

            prox_denom = Decimal(1) + lr_eff * self._l2_lambda
            self._weights = [
                self._q((w - lr_eff * g) / prox_denom)
                for w, g in zip(self._weights, grad_w)
            ]
            self._bias = self._q(self._bias - lr_eff * grad_b)

            applied = self._staged_samples
            self._step_index += 1
            self._wipe_staged()

            state = self.snapshot_weights()
            return ProximalStepReport(
                generation=self._active_generation,
                step_index=self._step_index,
                effective_lr=self._fmt(lr_eff),
                raw_grad_norm=self._fmt(raw_norm),
                clipped_grad_norm=self._fmt(clipped_norm),
                was_clipped=was_clipped,
                applied_samples=applied,
                weights=state.weights,
                bias=state.bias,
            )

    def advance_generation(self, next_generation: int) -> None:
        """Advance active generation after durable ledger commit."""
        if next_generation < self._active_generation:
            raise GenerationFenceError("use rollback_to_generation to decrease generation")
        self._active_generation = next_generation

    def rollback_to_generation(
        self,
        target_generation: int,
        restored: PolymerWeightState,
    ) -> PolymerWeightState:
        """Restore checkpoint weights and wipe staged micro-batch gradient buffers."""
        self._active_generation = target_generation
        self._step_index = restored.step_index
        self._weights = [Decimal(w) for w in restored.weights]
        self._bias = Decimal(restored.bias)
        self._wipe_staged()
        return self.snapshot_weights()

    def predict_scaled(self, scaled_features: tuple[str, str, str, str]) -> str:
        """Predict scaled gel viscosity from four normalized telemetry features."""
        with localcontext() as ctx:
            ctx.prec = self._config.decimal_prec
            total = self._bias + sum(
                (w * Decimal(x) for w, x in zip(self._weights, scaled_features)),
                Decimal(0),
            )
            return self._fmt(total)
