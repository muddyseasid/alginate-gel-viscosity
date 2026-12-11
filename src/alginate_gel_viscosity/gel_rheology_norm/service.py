"""Trimmed-anchor shift-invariant scaling service for gel rheology features."""

from __future__ import annotations

from decimal import Decimal, ROUND_HALF_EVEN, localcontext
from typing import Sequence

from alginate_gel_viscosity.gel_rheology_norm.contracts import (
    ChannelScaleStats,
    FEATURE_NAMES,
    RheologyNormConfig,
    RheologyScalerState,
    ScaledVatSample,
    ScalerGenerationError,
)
from alginate_gel_viscosity.kelp_vat_ingest.contracts import CleanVatSample


def empty_scaler_state(generation: int = 0) -> RheologyScalerState:
    """Build a safe identity scaler snapshot for empty vat batches."""
    feats = tuple(ChannelScaleStats(n, "0", "0", "0", "1", True) for n in FEATURE_NAMES)
    target = ChannelScaleStats("viscosity_cp", "0", "0", "0", "1", True)
    return RheologyScalerState(generation, 0, "0", True, feats, target)


class GelRheologyNormService:
    """Computes shift-invariant rheology normalization resistant to large offsets."""

    def __init__(self, config: RheologyNormConfig | None = None) -> None:
        self._config = config or RheologyNormConfig()
        self._active_generation: int = 0
        self._active_scaler: RheologyScalerState = empty_scaler_state(0)
        self._quant = Decimal(1).scaleb(-self._config.quantize_digits)
        self._zero_q = Decimal(0).quantize(self._quant)
        self._eps = Decimal(self._config.min_variance_eps)

    @property
    def active_generation(self) -> int:
        return self._active_generation

    @property
    def active_scaler(self) -> RheologyScalerState:
        return self._active_scaler

    def _to_dec(self, value: float) -> Decimal:
        return Decimal(repr(float(value)))

    def _fmt(self, value: Decimal) -> str:
        q = value.quantize(self._quant, rounding=ROUND_HALF_EVEN)
        return format(self._zero_q if q == 0 else q, "f")

    def _trimmed_anchor(self, values: list[Decimal]) -> Decimal:
        ordered = sorted(values)
        n = len(ordered)
        trim_k = int(n * self._config.trim_ratio)
        core = ordered[trim_k : n - trim_k] if (n >= 5 and 2 * trim_k < n) else ordered
        return sum(core, Decimal(0)) / Decimal(len(core))

    def _fit_channel(
        self, name: str, values: list[Decimal], weights: list[Decimal], total_weight: Decimal
    ) -> ChannelScaleStats:
        anchor = self._trimmed_anchor(values)
        shifted = [v - anchor for v in values]
        mean_shift = sum((w * d for w, d in zip(weights, shifted)), Decimal(0)) / total_weight
        exact_mean = anchor + mean_shift
        variance = (
            sum((w * ((d - mean_shift) ** 2) for w, d in zip(weights, shifted)), Decimal(0))
            / total_weight
        )
        if variance <= self._eps:
            return ChannelScaleStats(
                name, self._fmt(anchor), self._fmt(exact_mean), self._fmt(Decimal(0)), self._fmt(Decimal(1)), True
            )
        return ChannelScaleStats(
            name, self._fmt(anchor), self._fmt(exact_mean), self._fmt(variance), self._fmt(variance.sqrt()), False
        )

    def fit_scaler(
        self, samples: Sequence[CleanVatSample], generation: int | None = None
    ) -> RheologyScalerState:
        """Fit a shift-invariant scaler from canonicalized vat samples."""
        target_gen = self._active_generation if generation is None else generation
        if target_gen != self._active_generation:
            raise ScalerGenerationError(f"expected generation {self._active_generation}, got {target_gen}")
        if not samples:
            self._active_scaler = empty_scaler_state(target_gen)
            return self._active_scaler

        canonical = sorted(samples, key=lambda s: s.canonical_key)
        with localcontext() as ctx:
            ctx.prec = self._config.decimal_prec
            weights = [self._to_dec(s.sample_weight) for s in canonical]
            total_w = sum(weights, Decimal(0))
            if total_w <= Decimal(0):
                self._active_scaler = empty_scaler_state(target_gen)
                return self._active_scaler

            feat_stats = tuple(
                self._fit_channel(name, [self._to_dec(s.features[idx]) for s in canonical], weights, total_w)
                for idx, name in enumerate(FEATURE_NAMES)
            )
            target_stats = self._fit_channel(
                "viscosity_cp", [self._to_dec(s.viscosity_cp) for s in canonical], weights, total_w
            )
            self._active_scaler = RheologyScalerState(
                target_gen, len(canonical), self._fmt(total_w), False, feat_stats, target_stats
            )
            return self._active_scaler

    def transform_samples(
        self, samples: Sequence[CleanVatSample], scaler: RheologyScalerState | None = None
    ) -> tuple[ScaledVatSample, ...]:
        """Scale samples deterministically using the supplied or active scaler."""
        active = scaler or self._active_scaler
        if scaler is None and active.generation != self._active_generation:
            raise ScalerGenerationError("active scaler generation drifted from service")
        if not samples:
            return ()

        canonical = sorted(samples, key=lambda s: s.canonical_key)
        f_means = [Decimal(st.mean) for st in active.feature_stats]
        f_stds = [Decimal(st.std) for st in active.feature_stats]
        f_const = [st.is_constant for st in active.feature_stats]
        t_mean, t_std, t_const = Decimal(active.target_stats.mean), Decimal(active.target_stats.std), active.target_stats.is_constant
        zero_str = format(self._zero_q, "f")

        rows: list[ScaledVatSample] = []
        with localcontext() as ctx:
            ctx.prec = self._config.decimal_prec
            for item in canonical:
                f_vals = tuple(
                    zero_str
                    if (active.is_empty or f_const[i])
                    else self._fmt((self._to_dec(item.features[i]) - f_means[i]) / f_stds[i])
                    for i in range(4)
                )
                y_str = (
                    zero_str
                    if (active.is_empty or t_const)
                    else self._fmt((self._to_dec(item.viscosity_cp) - t_mean) / t_std)
                )
                rows.append(
                    ScaledVatSample(
                        item.canonical_key, item.vat_line, item.kelp_lot, item.shard_id,
                        f_vals, y_str, self._fmt(self._to_dec(item.sample_weight)), item.viscosity_cp,  # type: ignore[arg-type]
                    )
                )
        return tuple(rows)

    def advance_generation(self, next_generation: int) -> None:
        """Advance the active recipe generation after a committed checkpoint."""
        if next_generation < self._active_generation:
            raise ScalerGenerationError("use reset_for_generation for rollback")
        self._active_generation = next_generation
        s = self._active_scaler
        self._active_scaler = RheologyScalerState(
            next_generation, s.sample_count, s.total_weight, s.is_empty, s.feature_stats, s.target_stats
        )

    def reset_for_generation(
        self, target_generation: int, restored_scaler: RheologyScalerState | None = None
    ) -> RheologyScalerState:
        """Atomically fence and restore scaler state on version rollback."""
        self._active_generation = target_generation
        if restored_scaler is None:
            self._active_scaler = empty_scaler_state(target_generation)
        else:
            s = restored_scaler
            self._active_scaler = RheologyScalerState(
                target_generation, s.sample_count, s.total_weight, s.is_empty, s.feature_stats, s.target_stats
            )
        return self._active_scaler
