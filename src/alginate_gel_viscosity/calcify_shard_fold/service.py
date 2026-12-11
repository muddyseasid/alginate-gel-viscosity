"""Radix-bucketed pairwise Decimal(prec=28) fold and retraction engine."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_EVEN, localcontext
import hashlib
import json
from typing import Sequence

from alginate_gel_viscosity.calcify_shard_fold.contracts import (
    CalcifyFoldSummary,
    RetractionDelta,
    ShardFoldConfig,
    UPPER_TRI_PAIRS,
)
from alginate_gel_viscosity.gel_rheology_norm.contracts import ScaledVatSample

_MOD_256 = 1 << 256


@dataclass(frozen=True)
class _RawAcc:
    sample_count: int
    total_weight: Decimal
    feature_sum: tuple[Decimal, Decimal, Decimal, Decimal]
    feature_sq_sum: tuple[Decimal, Decimal, Decimal, Decimal]
    xtx_upper: tuple[Decimal, ...]
    xty: tuple[Decimal, Decimal, Decimal, Decimal]
    target_sum: Decimal
    target_sq_sum: Decimal
    key_ring_int: int


def _zero_acc() -> _RawAcc:
    z = Decimal(0)
    return _RawAcc(0, z, (z, z, z, z), (z, z, z, z), (z,) * len(UPPER_TRI_PAIRS), (z, z, z, z), z, z, 0)


def _key_digest_int(canonical_key: tuple[str, str, int]) -> int:
    payload = f"{canonical_key[0]}|{canonical_key[1]}|{canonical_key[2]}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest(), "big")


def empty_fold_summary(output_quantize: str = "1e-12") -> CalcifyFoldSummary:
    """Return a canonical zero fold summary."""
    return CalcifyShardFolder(ShardFoldConfig(output_quantize=output_quantize))._finalize(_zero_acc())


class CalcifyShardFolder:
    """Executes radix-bucketed pairwise Decimal(prec=28) folding over scaled vats."""

    def __init__(self, config: ShardFoldConfig | None = None) -> None:
        self._config = config or ShardFoldConfig()
        self._quant = Decimal(self._config.output_quantize)
        self._zero_q = Decimal(0).quantize(self._quant)

    @property
    def config(self) -> ShardFoldConfig:
        return self._config

    def _q(self, val: Decimal) -> Decimal:
        out = val.quantize(self._quant, rounding=ROUND_HALF_EVEN)
        return self._zero_q if out == 0 else out

    def _fmt(self, val: Decimal) -> str:
        return format(self._q(val), "f")

    def _leaf_from_sample(self, sample: ScaledVatSample) -> _RawAcc:
        w = self._q(Decimal(sample.sample_weight))
        xs = tuple(Decimal(v) for v in sample.scaled_features)
        y = Decimal(sample.scaled_target)
        f_sum = tuple(self._q(w * x) for x in xs)
        f_sq = tuple(self._q(w * x * x) for x in xs)
        xtx = tuple(self._q(w * xs[i] * xs[j]) for i, j in UPPER_TRI_PAIRS)
        xty = tuple(self._q(w * x * y) for x in xs)
        return _RawAcc(
            sample_count=1,
            total_weight=w,
            feature_sum=f_sum,  # type: ignore[arg-type]
            feature_sq_sum=f_sq,  # type: ignore[arg-type]
            xtx_upper=xtx,
            xty=xty,  # type: ignore[arg-type]
            target_sum=self._q(w * y),
            target_sq_sum=self._q(w * y * y),
            key_ring_int=_key_digest_int(sample.canonical_key),
        )

    def _add_pair(self, left: _RawAcc, right: _RawAcc) -> _RawAcc:
        return _RawAcc(
            sample_count=left.sample_count + right.sample_count,
            total_weight=self._q(left.total_weight + right.total_weight),
            feature_sum=tuple(self._q(a + b) for a, b in zip(left.feature_sum, right.feature_sum)),  # type: ignore[arg-type]
            feature_sq_sum=tuple(self._q(a + b) for a, b in zip(left.feature_sq_sum, right.feature_sq_sum)),  # type: ignore[arg-type]
            xtx_upper=tuple(self._q(a + b) for a, b in zip(left.xtx_upper, right.xtx_upper)),
            xty=tuple(self._q(a + b) for a, b in zip(left.xty, right.xty)),  # type: ignore[arg-type]
            target_sum=self._q(left.target_sum + right.target_sum),
            target_sq_sum=self._q(left.target_sq_sum + right.target_sq_sum),
            key_ring_int=(left.key_ring_int + right.key_ring_int) % _MOD_256,
        )

    def _pairwise_reduce(self, items: list[_RawAcc]) -> _RawAcc:
        if not items:
            return _zero_acc()
        level = list(items)
        while len(level) > 1:
            level = [
                self._add_pair(level[i], level[i + 1]) if i + 1 < len(level) else level[i]
                for i in range(0, len(level), 2)
            ]
        return level[0]

    def _from_summary(self, s: CalcifyFoldSummary) -> _RawAcc:
        return _RawAcc(
            sample_count=s.sample_count,
            total_weight=Decimal(s.total_weight),
            feature_sum=tuple(Decimal(v) for v in s.feature_sum),  # type: ignore[arg-type]
            feature_sq_sum=tuple(Decimal(v) for v in s.feature_sq_sum),  # type: ignore[arg-type]
            xtx_upper=tuple(Decimal(v) for v in s.xtx_upper),
            xty=tuple(Decimal(v) for v in s.xty),  # type: ignore[arg-type]
            target_sum=Decimal(s.target_sum),
            target_sq_sum=Decimal(s.target_sq_sum),
            key_ring_int=int(s.key_ring_hash, 16) % _MOD_256,
        )

    def _finalize(self, acc: _RawAcc) -> CalcifyFoldSummary:
        with localcontext() as ctx:
            ctx.prec = self._config.decimal_prec
            f_sum = tuple(self._fmt(v) for v in acc.feature_sum)
            f_sq = tuple(self._fmt(v) for v in acc.feature_sq_sum)
            xtx = tuple(self._fmt(v) for v in acc.xtx_upper)
            xty = tuple(self._fmt(v) for v in acc.xty)
            total_w, t_sum, t_sq = self._fmt(acc.total_weight), self._fmt(acc.target_sum), self._fmt(acc.target_sq_sum)
        ring_hex = f"{acc.key_ring_int % _MOD_256:064x}"
        payload = {
            "sample_count": acc.sample_count, "total_weight": total_w,
            "feature_sum": list(f_sum), "feature_sq_sum": list(f_sq),
            "xtx_upper": list(xtx), "xty": list(xty),
            "target_sum": t_sum, "target_sq_sum": t_sq, "key_ring_hash": ring_hex,
        }
        digest = hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        return CalcifyFoldSummary(
            acc.sample_count, total_w, f_sum, f_sq, xtx, xty, t_sum, t_sq, ring_hex, digest  # type: ignore[arg-type]
        )

    def fold_samples(self, samples: Sequence[ScaledVatSample]) -> CalcifyFoldSummary:
        """Fold scaled samples via radix-bucketed canonical pairwise reduction."""
        if not samples:
            return self._finalize(_zero_acc())
        bucket_count = self._config.radix_buckets
        buckets: list[list[ScaledVatSample]] = [[] for _ in range(bucket_count)]
        for sample in samples:
            buckets[_key_digest_int(sample.canonical_key) % bucket_count].append(sample)

        with localcontext() as ctx:
            ctx.prec = self._config.decimal_prec
            bucket_accs: list[_RawAcc] = []
            for bucket in buckets:
                if not bucket:
                    continue
                bucket.sort(key=lambda s: s.canonical_key)
                bucket_accs.append(self._pairwise_reduce([self._leaf_from_sample(s) for s in bucket]))
            merged = self._pairwise_reduce(bucket_accs)
        return self._finalize(merged)

    def merge_summaries(self, summaries: Sequence[CalcifyFoldSummary]) -> CalcifyFoldSummary:
        """Merge multiple partial shard or micro-batch summaries pairwise."""
        non_empty = [self._from_summary(s) for s in summaries if s.sample_count != 0]
        if not non_empty:
            return self._finalize(_zero_acc())
        with localcontext() as ctx:
            ctx.prec = self._config.decimal_prec
            return self._finalize(self._pairwise_reduce(non_empty))

    def build_retraction_delta(
        self,
        retracted_samples: Sequence[ScaledVatSample],
        reason: str = "late_vat_retraction",
    ) -> RetractionDelta:
        """Create a signed retraction delta that exactly cancels retracted samples."""
        positive = self.fold_samples(retracted_samples)
        raw = self._from_summary(positive)
        negated = _RawAcc(
            -raw.sample_count, -raw.total_weight,
            tuple(-v for v in raw.feature_sum),  # type: ignore[arg-type]
            tuple(-v for v in raw.feature_sq_sum),  # type: ignore[arg-type]
            tuple(-v for v in raw.xtx_upper),
            tuple(-v for v in raw.xty),  # type: ignore[arg-type]
            -raw.target_sum, -raw.target_sq_sum, (-raw.key_ring_int) % _MOD_256,
        )
        return RetractionDelta(positive.sample_count, positive.total_weight, self._finalize(negated), reason)

    def apply_retraction(self, current: CalcifyFoldSummary, retraction: RetractionDelta) -> CalcifyFoldSummary:
        """Subtract a late-vat retraction delta from a committed fold summary."""
        if retraction.retracted_count == 0:
            return current
        if retraction.retracted_count > current.sample_count:
            raise ValueError("cannot retract more samples than present in fold summary")
        with localcontext() as ctx:
            ctx.prec = self._config.decimal_prec
            merged = self._add_pair(self._from_summary(current), self._from_summary(retraction.delta_summary))
        if merged.sample_count < 0 or merged.total_weight < Decimal(0):
            raise ValueError("retraction produced negative sample count or weight")
        return self._finalize(merged)
