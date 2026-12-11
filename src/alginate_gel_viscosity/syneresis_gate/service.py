"""Syneresis drift detection, shifted softmax weighting, and vat quarantine."""

from __future__ import annotations

from decimal import Decimal
import math
import statistics
from typing import Mapping

from alginate_gel_viscosity.calcify_shard_fold.contracts import CalcifyFoldSummary
from alginate_gel_viscosity.syneresis_gate.contracts import (
    RecipeGenerationFenceError,
    SyneresisGateConfig,
    SyneresisGateReport,
    VatSyneresisMetric,
)


def safe_shifted_softmax(
    logits: Mapping[str, float],
    temperature: float = 1.0,
) -> dict[str, float]:
    """Compute overflow/underflow-safe shifted softmax weights across keyed logits."""
    if temperature <= 0.0 or not math.isfinite(temperature):
        raise ValueError("temperature must be finite and positive")
    if not logits:
        return {}

    ordered_keys = sorted(logits.keys())
    scaled: dict[str, float] = {}
    for key in ordered_keys:
        val = float(logits[key])
        if not math.isfinite(val):
            raise ValueError(f"non-finite logit for {key!r}")
        scaled[key] = val / temperature

    peak = max(scaled.values())
    exps: dict[str, float] = {}
    total = 0.0
    for key in ordered_keys:
        shifted = scaled[key] - peak
        weight = 0.0 if shifted < -700.0 else math.exp(shifted)
        exps[key] = weight
        total += weight

    if total <= 0.0 or not math.isfinite(total):
        uniform = 1.0 / len(ordered_keys)
        return {key: uniform for key in ordered_keys}

    return {key: round(exps[key] / total, 12) for key in ordered_keys}


class SyneresisGateService:
    """Monitors cross-batch gel water-bleed drift and quarantines degraded vats."""

    def __init__(self, config: SyneresisGateConfig | None = None) -> None:
        self._config = config or SyneresisGateConfig()
        self._active_generation: int = 0
        self._baseline_bleed_score: float | None = None
        self._quarantined_vats: set[str] = set()

    @property
    def active_generation(self) -> int:
        return self._active_generation

    @property
    def baseline_bleed_score(self) -> float | None:
        return self._baseline_bleed_score

    @property
    def quarantined_vats(self) -> tuple[str, ...]:
        return tuple(sorted(self._quarantined_vats))

    def _compute_vat_bleed(self, fold: CalcifyFoldSummary) -> tuple[float, float, float]:
        """Compute (mean_target, dispersion, bleed_index) from a vat fold summary."""
        total_w = Decimal(fold.total_weight)
        if fold.sample_count <= 0 or total_w <= Decimal(0):
            return (0.0, 0.0, 0.0)

        mean_y = float(Decimal(fold.target_sum) / total_w)
        second_moment = float(Decimal(fold.target_sq_sum) / total_w)
        var_y = max(0.0, second_moment - mean_y * mean_y)
        dispersion = math.sqrt(var_y)

        feat_abs_mean = sum(
            abs(float(Decimal(val) / total_w)) for val in fold.feature_sum
        ) / 4.0
        bleed_index = abs(mean_y) + 0.5 * dispersion + 0.25 * feat_abs_mean
        return (round(mean_y, 8), round(dispersion, 8), round(bleed_index, 8))

    def evaluate_vat_folds(
        self,
        vat_folds: Mapping[str, CalcifyFoldSummary],
        expected_generation: int,
    ) -> SyneresisGateReport:
        """Score per-vat water-bleed risk, quarantine outliers, and weight healthy vats."""
        if expected_generation != self._active_generation:
            raise RecipeGenerationFenceError(
                f"stale recipe generation {expected_generation}; active is {self._active_generation}"
            )

        active_vats = {
            vat: fold
            for vat, fold in sorted(vat_folds.items())
            if fold.sample_count > 0 and Decimal(fold.total_weight) > Decimal(0)
        }
        if not active_vats:
            base = 0.0 if self._baseline_bleed_score is None else self._baseline_bleed_score
            return SyneresisGateReport(
                generation=self._active_generation,
                batch_bleed_score=0.0,
                baseline_bleed_score=base,
                drift_delta=0.0,
                drift_breached=False,
                all_quarantined=False,
                quarantined_vats=(),
                vat_weights={},
                vat_metrics=(),
            )

        raw_stats: dict[str, tuple[float, float, float]] = {
            vat: self._compute_vat_bleed(fold) for vat, fold in active_vats.items()
        }
        bleeds = [vals[2] for vals in raw_stats.values()]
        median_bleed = statistics.median(bleeds)
        abs_devs = [abs(b - median_bleed) for b in bleeds]
        mad = statistics.median(abs_devs) if abs_devs else 0.0
        robust_scale = max(1.4826 * mad, 0.25)

        quarantined_now: set[str] = set()
        healthy_logits: dict[str, float] = {}
        raw_logits: dict[str, float] = {}

        for vat, (_mean_y, _disp, bleed) in raw_stats.items():
            robust_z = (bleed - median_bleed) / robust_scale
            logit = -bleed
            raw_logits[vat] = round(logit, 8)
            is_bad = (
                bleed > self._config.quarantine_z_threshold
                or (len(raw_stats) >= 3 and robust_z > self._config.quarantine_z_threshold)
            )
            if is_bad:
                quarantined_now.add(vat)
            else:
                healthy_logits[vat] = logit

        self._quarantined_vats = set(quarantined_now)
        all_quarantined = len(healthy_logits) == 0
        healthy_weights = safe_shifted_softmax(
            healthy_logits,
            temperature=self._config.temperature_scale,
        )

        all_weights: dict[str, float] = {}
        metrics: list[VatSyneresisMetric] = []
        for vat in sorted(active_vats.keys()):
            mean_y, disp, bleed = raw_stats[vat]
            is_q = vat in quarantined_now
            w = 0.0 if is_q else healthy_weights.get(vat, 0.0)
            all_weights[vat] = w
            metrics.append(
                VatSyneresisMetric(
                    vat_line=vat,
                    sample_count=active_vats[vat].sample_count,
                    mean_target=mean_y,
                    dispersion=disp,
                    bleed_index=bleed,
                    raw_logit=raw_logits[vat],
                    quarantined=is_q,
                    softmax_weight=w,
                )
            )

        if all_quarantined:
            batch_bleed = round(max(bleeds), 8)
        else:
            batch_bleed = round(
                sum(all_weights[v] * raw_stats[v][2] for v in healthy_logits),
                8,
            )

        if self._baseline_bleed_score is None:
            self._baseline_bleed_score = batch_bleed
        baseline = self._baseline_bleed_score
        drift_delta = round(abs(batch_bleed - baseline), 8)
        drift_breached = drift_delta > self._config.drift_tolerance

        return SyneresisGateReport(
            generation=self._active_generation,
            batch_bleed_score=batch_bleed,
            baseline_bleed_score=baseline,
            drift_delta=drift_delta,
            drift_breached=drift_breached,
            all_quarantined=all_quarantined,
            quarantined_vats=tuple(sorted(quarantined_now)),
            vat_weights=all_weights,
            vat_metrics=tuple(metrics),
        )

    def advance_generation(
        self,
        next_generation: int,
        baseline_score: float | None = None,
    ) -> None:
        """Advance recipe generation after commit."""
        if next_generation < self._active_generation:
            raise RecipeGenerationFenceError("use reset_to_generation for rollback")
        self._active_generation = next_generation
        if baseline_score is not None:
            self._baseline_bleed_score = float(baseline_score)

    def reset_to_generation(
        self,
        target_generation: int,
        restored_baseline: float | None,
    ) -> None:
        """Atomically reset drift baseline and quarantine registry on version rollback."""
        self._active_generation = target_generation
        self._baseline_bleed_score = restored_baseline
        self._quarantined_vats.clear()
