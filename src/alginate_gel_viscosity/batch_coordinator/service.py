"""Deterministic batch planning and durable shard-group coordination.

The planner is a pure decision component: it turns validated shard samples into
:class:`BatchPlan` grouping decisions with auditable rationale. The coordinator
adds WAL-backed shard storage, restart recovery, concurrency serialization
(cooperating with ``Pipeline._commit_lock``), and triggers the exact same
canonical commit chain as a whole-vat direct calculation once a group is ready.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
import json
import math
import random
import time
import tracemalloc
from typing import Any, Callable, Mapping, Sequence

from alginate_gel_viscosity.alginate_wal_ledger import BatchKeyConflictError
from alginate_gel_viscosity.batch_coordinator.contracts import (
    BatchCoordinationConfig,
    BatchCoordinationError,
    BatchPlan,
    GroupPlan,
    ScaleCheckReport,
    ShardEnvelope,
)
from alginate_gel_viscosity.kelp_vat_ingest.contracts import (
    CleanVatSample,
    IngestBatchResult,
    VatTelemetryReading,
)
from alginate_gel_viscosity.kelp_vat_ingest.service import compute_payload_hash


def canonical_key_string(key: tuple[str, str, int]) -> str:
    """Stable string form of the canonical ``(vat_line, kelp_lot, sample_seq)`` key."""
    return f"{key[0]}|{key[1]}|{key[2]}"


def _short_hash(payload: str, length: int = 16) -> str:
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:length]


@dataclass(frozen=True)
class _Cluster:
    """One ``(vat_line, kelp_lot)`` affinity cluster inside a submission."""

    vat_line: str
    kelp_lot: str
    samples: tuple[CleanVatSample, ...]
    ca_mean: float
    ca_min: float
    ca_max: float

    @property
    def seed(self) -> tuple[str, str]:
        return (self.vat_line, self.kelp_lot)


class BatchPlanner:
    """Pure grouping-policy engine producing deterministic receipts."""

    def __init__(self, config: BatchCoordinationConfig | None = None) -> None:
        self._config = config or BatchCoordinationConfig()

    @property
    def config(self) -> BatchCoordinationConfig:
        return self._config

    def ca_band(self, ca_mean: float) -> str:
        cfg = self._config
        if ca_mean < cfg.ca_low_max:
            return "low"
        if ca_mean >= cfg.ca_high_min:
            return "high"
        return "mid"

    def _cluster(self, samples: Sequence[CleanVatSample]) -> list[_Cluster]:
        grouped: dict[tuple[str, str], list[CleanVatSample]] = {}
        for sample in samples:
            grouped.setdefault((sample.vat_line, sample.kelp_lot), []).append(sample)
        clusters: list[_Cluster] = []
        for (vat, lot), items in sorted(grouped.items()):
            total_w = sum(s.sample_weight for s in items) or 1.0
            ca_values = [s.features[1] for s in items]
            ca_mean = sum(s.features[1] * s.sample_weight for s in items) / total_w
            clusters.append(
                _Cluster(
                    vat, lot, tuple(sorted(items, key=lambda s: s.canonical_key)),
                    round(ca_mean, 6), round(min(ca_values), 6), round(max(ca_values), 6),
                )
            )
        return sorted(clusters, key=lambda c: c.seed)

    def _plan_id(self, strategy: str, group_records: Sequence[dict[str, Any]]) -> str:
        payload = json.dumps(
            {
                "strategy": strategy,
                "groups": [
                    {
                        "key": g["group_key"],
                        "action": g["action"],
                        "codes": g["reason_codes"],
                        "vats": g["vat_lines"],
                        "lots": g["kelp_lots"],
                        "samples": g["pending_samples"],
                        "indices": g["seen_indices"],
                    }
                    for g in group_records
                ],
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        return "bp-" + _short_hash(payload, 20)

    def plan_envelope(
        self,
        envelope: ShardEnvelope,
        ing: IngestBatchResult,
        pending_getter: Callable[[str], dict[str, Any] | None],
    ) -> BatchPlan:
        """Decide grouping and flush readiness for one shard submission."""
        cfg = self._config
        stats = ing.stats
        basis: dict[str, Any] = {
            "received": stats.total_received,
            "accepted": stats.accepted,
            "wash_pad_masked": stats.wash_pad_masked,
            "non_finite_rejected": stats.non_finite_rejected,
            "future_cutoff_dropped": stats.future_cutoff_dropped,
            "out_of_range_rejected": stats.out_of_range_rejected,
            "duplicate_keys_skipped": stats.duplicate_keys_skipped,
            "thresholds": {
                "ca_low_max": cfg.ca_low_max,
                "ca_high_min": cfg.ca_high_min,
                "coalesce_max_samples": cfg.coalesce_max_samples,
                "flush_max_samples": cfg.flush_max_samples,
                "flush_max_shards": cfg.flush_max_shards,
            },
            "arrival_invariant": "canonical (vat_line, kelp_lot, sample_seq) sort + additive "
            "radix fold makes the decision and booked weights independent of arrival order",
        }

        if stats.accepted == 0:
            gp = GroupPlan(
                group_key=f"__ignored__::{envelope.batch_key}",
                strategy="isolation", action="ignored", scope="isolated",
                vat_lines=(), kelp_lots=(), ca_band="unknown", ca_mean=None,
                ca_min=None, ca_max=None, shard_index=envelope.shard_index,
                shard_count_hint=envelope.shard_count, seen_indices=(), seen_shards=0,
                expected_shards=None, sample_count_in_shard=0, pending_samples=0,
                reason_codes=("EMPTY_PLACEHOLDER_ISOLATED",),
                rationale=(
                    "本提交没有任何有效读数（空釜占位/wash pad、sample_weight<=0、非有限值、"
                    "物理越界或被 cutoff 丢弃）。按 SPEC 不变量 1，占位与哨兵只在摄入层审计，"
                    "不创建 generation、不改 scaler/fold/梯度/权重，因此不影响入账。"
                ),
                member_batch_keys=(envelope.batch_key,),
            )
            plan = BatchPlan(
                plan_id="bp-" + _short_hash(f"ignored::{envelope.batch_key}"),
                strategy="isolation", coordinated=True, groups=(gp,),
                rationale=("组批决策：空占位隔离（isolation），依据是摄入统计中 accepted=0；"
                           "空釜占位与过期/非法读数不得进入整釜训练链。"),
                basis=basis,
            )
            return plan

        clusters = self._cluster(ing.samples)
        strategy = (envelope.strategy or cfg.default_strategy or "auto").strip().lower()
        if strategy not in ("auto", "vat_lot", "calcium_cohort", "per_request"):
            raise BatchCoordinationError(
                f"unknown batch strategy {strategy!r}; expected auto|vat_lot|calcium_cohort|per_request"
            )

        # Build target descriptors: (group_key, scope, strategy_label, clusters, extra_codes, note)
        targets: list[dict[str, Any]] = []
        explicit_key = (
            envelope.group_key.strip()
            if isinstance(envelope.group_key, str) and envelope.group_key.strip()
            else None
        )
        if explicit_key is not None:
            bands = {self.ca_band(c.ca_mean) for c in clusters}
            explicit_codes = ["EXPLICIT_GROUP_KEY"]
            explicit_note = (
                f"调用方通过 group_key={explicit_key!r} 显式声明整釜/批次边界，"
                f"本提交 {len(clusters)} 个 (vat,lot) 亲和簇全部归入该组，"
                "分片按该键持久化并做齐套判定，组齐后一次性 canonical 入账。"
            )
            if len(bands) > 1 and cfg.ca_guard:
                explicit_codes.append("EXPLICIT_HETEROGENEOUS_CA")
                explicit_note += (
                    f" 组内钙带不一致（{sorted(bands)}）：训练统计仍按该组聚合，"
                    "但 syneresis 门控对每条 vat_line 使用本釜局部 scaler 评估，"
                    "避免高钙分片扭曲低钙釜判定。"
                )
            targets.append(
                {
                    "key": explicit_key,
                    "scope": "explicit",
                    "label": strategy if envelope.strategy else "explicit",
                    "clusters": clusters,
                    "codes": tuple(explicit_codes),
                    "note": explicit_note,
                }
            )
        elif strategy == "per_request":
            targets.append(
                {
                    "key": f"request::{envelope.batch_key}", "scope": "request",
                    "label": "per_request", "clusters": clusters,
                    "codes": ("PER_REQUEST_COMMIT",),
                    "note": "调用方选择逐提交成组：本次 readings 即一个完整入账窗口。",
                }
            )
        elif strategy == "vat_lot":
            for cluster in clusters:
                targets.append(
                    {
                        "key": f"vatlot::{cluster.vat_line}::{cluster.kelp_lot}",
                        "scope": "vat_lot", "label": "vat_lot", "clusters": [cluster],
                        "codes": ("AFFINITY_GROUP",),
                        "note": "按 (vat_line, kelp_lot) 整釜亲和独立成组，低钙釜使用本釜数据"
                                "独立归一化与门控评估，不与高钙釜共用统计。",
                    }
                )
        elif strategy == "calcium_cohort":
            by_band: dict[str, list[_Cluster]] = {}
            for cluster in clusters:
                by_band.setdefault(self.ca_band(cluster.ca_mean), []).append(cluster)
            for band in sorted(by_band):
                band_clusters = by_band[band]
                seed_blob = "|".join(f"{c.vat_line}#{c.kelp_lot}" for c in band_clusters)
                targets.append(
                    {
                        "key": f"cohort::{band}::{_short_hash(seed_blob, 12)}",
                        "scope": "calcium_cohort", "label": "calcium_cohort",
                        "clusters": band_clusters,
                        "codes": ("SAME_CA_BAND_COALESCE",),
                        "note": f"显式 calcium_cohort 策略：钙带 {band} 的 {len(band_clusters)} 个"
                                "釜-lot 合为一个 cohort 窗口，分片并发合批以缩短等齐时间。",
                    }
                )
        else:  # auto — the system picks the risk/throughput trade-off
            bands = {self.ca_band(c.ca_mean) for c in clusters}
            total_samples = sum(len(c.samples) for c in clusters)
            if len(clusters) == 1:
                cluster = clusters[0]
                targets.append(
                    {
                        "key": f"vatlot::{cluster.vat_line}::{cluster.kelp_lot}",
                        "scope": "vat_lot", "label": "auto", "clusters": [cluster],
                        "codes": ("AFFINITY_GROUP", "AUTO_SINGLE_AFFINITY"),
                        "note": "提交只含一个釜-lot 亲和，直接按整釜成组；乱序分片在组齐后"
                                "走与整釜直算相同的 canonical 链。",
                    }
                )
            elif cfg.ca_guard and len(bands) > 1:
                for cluster in clusters:
                    targets.append(
                        {
                            "key": f"vatlot::{cluster.vat_line}::{cluster.kelp_lot}",
                            "scope": "vat_lot", "label": "auto", "clusters": [cluster],
                            "codes": ("AFFINITY_GROUP", "CA_BAND_DIVERGENCE_SPLIT"),
                            "note": f"检测到跨钙带混合（{sorted(bands)}）：跨釜合批会用高钙"
                                    "分布的 scaler/统计掩盖低钙釜偏差并可能误隔离，钙守卫"
                                    "强制按釜-lot 拆分，逐釜独立评估。",
                        }
                    )
            elif total_samples <= cfg.coalesce_max_samples:
                seed_blob = "|".join(f"{c.vat_line}#{c.kelp_lot}" for c in clusters)
                band = next(iter(bands)) if len(bands) == 1 else "mixed"
                targets.append(
                    {
                        "key": f"cohort::{band}::{_short_hash(seed_blob, 12)}",
                        "scope": "calcium_cohort", "label": "auto", "clusters": clusters,
                        "codes": ("SAME_CA_BAND_COALESCE", "AUTO_THROUGHPUT_COALESCE"),
                        "note": f"各釜钙浓度同带（{sorted(bands)}）且合计 {total_samples} <= "
                                f"coalesce_max_samples={cfg.coalesce_max_samples}，合批不掩盖"
                                "钙 regime 差异；合并为 cohort 减少逐釜等齐等待，保证产出。",
                    }
                )
            else:
                for cluster in clusters:
                    targets.append(
                        {
                            "key": f"vatlot::{cluster.vat_line}::{cluster.kelp_lot}",
                            "scope": "vat_lot", "label": "auto", "clusters": [cluster],
                            "codes": ("AFFINITY_GROUP", "COALESCE_SIZE_CAP"),
                            "note": f"同钙带但合计 {total_samples} 超过合批上限 "
                                    f"{cfg.coalesce_max_samples}，按釜-lot 拆分以控制窗口、"
                                    "延迟与峰值内存。",
                        }
                    )

        group_plans: list[GroupPlan] = []
        record_for_id: list[dict[str, Any]] = []
        top_rationale: list[str] = [
            "组批策略由系统按钙浓度一致性、样本/分片窗口上限与产出延迟权衡决定，"
            "决策规则与观测证据写入本回执 batch_plan.decision_basis。",
        ]
        for target in targets:
            gk = target["key"]
            pending = pending_getter(gk)
            cluster_samples = tuple(s for c in target["clusters"] for s in c.samples)
            n_here = len(cluster_samples)
            ca_means = [c.ca_mean for c in target["clusters"]]
            ca_mins = [c.ca_min for c in target["clusters"]]
            ca_maxs = [c.ca_max for c in target["clusters"]]
            # Weighted calcium mean across all member samples.
            total_w = sum(s.sample_weight for s in cluster_samples) or 1.0
            ca_mean = sum(s.features[1] * s.sample_weight for s in cluster_samples) / total_w
            band = self.ca_band(ca_mean) if target["scope"] == "vat_lot" else (
                target["clusters"][0] and self._cohort_band(target["clusters"])
            )

            if pending is not None and pending.get("status") == "FLUSHED":
                gp = GroupPlan(
                    group_key=gk, strategy=target["label"], action="late_rejected",
                    scope=target["scope"],
                    vat_lines=tuple(sorted({c.vat_line for c in target["clusters"]})),
                    kelp_lots=tuple(sorted({c.kelp_lot for c in target["clusters"]})),
                    ca_band=band, ca_mean=round(ca_mean, 6),
                    ca_min=min(ca_mins), ca_max=max(ca_maxs),
                    shard_index=envelope.shard_index, shard_count_hint=envelope.shard_count,
                    seen_indices=tuple(pending.get("seen_indices", [])),
                    seen_shards=int(pending.get("received_shards", 0)),
                    expected_shards=pending.get("expected_shards"),
                    sample_count_in_shard=n_here,
                    pending_samples=int(pending.get("accepted_samples", 0)),
                    reason_codes=("LATE_AFTER_FLUSH",),
                    rationale=(
                        f"组 {gk} 已在 generation {pending.get('flush_generation')} 封账；"
                        "本 batch_key 是封账后到达的新分片，按‘过期读数不得影响入账’"
                        "只审计不并入已提交权重（同一 batch_key 的重放仍幂等返回原回执）。"
                    ),
                    member_batch_keys=(envelope.batch_key,),
                    affinity_pairs=tuple(c.seed for c in target["clusters"]),
                )
                group_plans.append(gp)
                record_for_id.append(gp.to_dict())
                top_rationale.append(gp.rationale[0])
                continue

            seen_indices = list(pending.get("seen_indices", [])) if pending else []
            if envelope.shard_index is not None and envelope.shard_index not in seen_indices:
                seen_indices.append(int(envelope.shard_index))
            seen_indices = tuple(sorted(seen_indices))
            seen_shards = int(pending.get("received_shards", 0)) + 1 if pending else 1
            pending_samples = int(pending.get("accepted_samples", 0)) + n_here if pending else n_here
            expected = int(pending["expected_shards"]) if pending and pending.get("expected_shards") else None
            if envelope.shard_count:
                expected = max(expected or 0, int(envelope.shard_count))

            codes = list(target["codes"])
            reasons = [target["note"]]
            action = "accumulate"

            if envelope.force_flush:
                codes.append("FORCE_FLUSH")
                reasons.append("调用方显式要求立即 flush 该组。")
                action = "flush"
            if envelope.group_complete and envelope.shard_count is None:
                codes.append("COMPLETION_MARKER")
                reasons.append("分片携带 group_complete 且未给分片总数，视为齐套并封组。")
                action = "flush"
            if expected:
                index_quorum = set(range(expected)) <= set(seen_indices)
                count_quorum = seen_shards >= expected
                if index_quorum or count_quorum:
                    codes.append("SHARD_QUORUM")
                    reasons.append(
                        f"分片齐套：已见 {seen_shards}/{expected} 片"
                        + ("，索引覆盖完整" if index_quorum else "（按片数齐套）")
                        + "；乱序到达不影响结果，整组一次性执行 canonical 折叠与近端梯度步，"
                        "入账权重与整釜直算逐位一致。"
                    )
                    action = "flush"
            if pending_samples >= cfg.flush_max_samples:
                codes.append("SAMPLE_WINDOW_FULL")
                reasons.append(f"组内累计 {pending_samples} 样本达到 flush_max_samples={cfg.flush_max_samples}，滚动封组。")
                action = "flush"
            if seen_shards >= cfg.flush_max_shards:
                codes.append("SHARD_WINDOW_FULL")
                reasons.append(f"组内累计 {seen_shards} 分片达到 flush_max_shards={cfg.flush_max_shards}，滚动封组。")
                action = "flush"

            gp = GroupPlan(
                group_key=gk, strategy=target["label"], action=action, scope=target["scope"],
                vat_lines=tuple(sorted({c.vat_line for c in target["clusters"]})),
                kelp_lots=tuple(sorted({c.kelp_lot for c in target["clusters"]})),
                ca_band=band, ca_mean=round(ca_mean, 6),
                ca_min=min(ca_mins), ca_max=max(ca_maxs),
                shard_index=envelope.shard_index, shard_count_hint=envelope.shard_count,
                seen_indices=seen_indices, seen_shards=seen_shards,
                expected_shards=expected, sample_count_in_shard=n_here,
                pending_samples=pending_samples,
                reason_codes=tuple(codes), rationale=tuple(reasons),
                member_batch_keys=(envelope.batch_key,),
                affinity_pairs=tuple(c.seed for c in target["clusters"]),
            )
            group_plans.append(gp)
            record_for_id.append(gp.to_dict())
            top_rationale.append(
                f"组 {gk}：动作={action}，依据={','.join(codes)}；"
                f"钙均值 {gp.ca_mean} mmol/L（{band}，{gp.ca_min}~{gp.ca_max}），"
                f"累计 {pending_samples} 样本/{seen_shards} 片。"
            )

        plan = BatchPlan(
            plan_id=self._plan_id(strategy, record_for_id),
            strategy=strategy, coordinated=True,
            groups=tuple(group_plans),
            rationale=tuple(top_rationale),
            basis={
                **basis,
                "cluster_evidence": [
                    {
                        "vat_line": c.vat_line, "kelp_lot": c.kelp_lot,
                        "samples": len(c.samples), "ca_mean": c.ca_mean,
                        "ca_min": c.ca_min, "ca_max": c.ca_max, "ca_band": self.ca_band(c.ca_mean),
                    }
                    for c in clusters
                ],
                "decision_rule": (
                    "auto: 单一亲和直接成组；跨钙带强制按 (vat,lot) 拆分防掩盖；"
                    "同钙带且 <= coalesce_max_samples 则 cohort 合批保产出；"
                    "齐套/窗口阈值触发一次 canonical 入账。"
                ),
            },
        )
        return plan

    def _cohort_band(self, clusters: Sequence[_Cluster]) -> str:
        bands = {self.ca_band(c.ca_mean) for c in clusters}
        return next(iter(bands)) if len(bands) == 1 else "mixed"

    def flush_plan_for_row(self, row: Mapping[str, Any], sample_count: int) -> BatchPlan:
        """Build a receipt plan for an explicit ``flush_group``/``drain`` call."""
        gk = str(row["group_key"])
        gp = GroupPlan(
            group_key=gk, strategy=str(row.get("strategy", "auto")), action="flush",
            scope=str(row.get("group_scope", "vat_lot")),
            vat_lines=tuple(row.get("vat_lines", ())), kelp_lots=tuple(row.get("kelp_lots", ())),
            ca_band=str(row.get("ca_band", "unknown")),
            ca_mean=None, ca_min=row.get("ca_min"), ca_max=row.get("ca_max"),
            shard_index=None, shard_count_hint=row.get("expected_shards"),
            seen_indices=tuple(row.get("seen_indices", ())),
            seen_shards=int(row.get("received_shards", 0)),
            expected_shards=row.get("expected_shards"),
            sample_count_in_shard=sample_count,
            pending_samples=int(row.get("accepted_samples", sample_count)),
            reason_codes=("EXPLICIT_DRAIN_FLUSH", "SHARD_QUORUM"),
            rationale=(
                "调用方在分片提交后执行 flush/drain 屏障：组内全部分片已持久化，"
                "现在合并为整组并走与整釜直算完全相同的 canonical 计算链入账。"
            ),
        )
        return BatchPlan(
            plan_id="bp-" + _short_hash(f"flush::{gk}::{sample_count}"),
            strategy=str(row.get("strategy", "auto")), coordinated=True, groups=(gp,),
            rationale=(f"显式组批刷新 {gk}：按 {gp.scope} 归集 {gp.pending_samples} 个样本后一次性入账。",),
            basis={"trigger": "flush_group|drain", "group_key": gk},
        )


class BatchCoordinator:
    """Durable, thread-safe shard-group coordinator wired to a pipeline."""

    def __init__(self, pipeline: Any) -> None:
        self._p = pipeline
        self._cfg: BatchCoordinationConfig = pipeline._config.batch_coordination
        self.planner = BatchPlanner(self._cfg)
        self._active_group_keys: list[str] = []
        self.recover()

    @property
    def config(self) -> BatchCoordinationConfig:
        return self._cfg

    @staticmethod
    def flush_key(group_key: str) -> str:
        """Deterministic ledger batch_key used for the canonical group flush."""
        return f"coord-flush::{group_key}"

    # ------------------------------------------------------------------ recovery
    def recover(self) -> int:
        """Rebuild in-memory group index and reconcile crash-window flushes."""
        rows = self._p.ledger.coord_list_groups(status="ACCUMULATING")
        self._active_group_keys = [str(r["group_key"]) for r in rows]
        for row in rows:
            self._reconcile_crash_flush(row)
        return len(self._active_group_keys)

    def _reconcile_crash_flush(self, row: Mapping[str, Any]) -> None:
        gk = str(row["group_key"])
        fk = self.flush_key(gk)
        subs = self._p.ledger.coord_group_submissions(gk)
        if not subs:
            return
        readings = self._load_submission_readings(subs)
        receipt = self._p.ledger.inspect_batch_key(fk, compute_payload_hash(readings))
        if receipt is not None and str(receipt.status) == "COMMITTED":
            ing = self._p.ingest.ingest(readings, cutoff_ts=row.get("cutoff_ts"))
            keys = [canonical_key_string(s.canonical_key) for s in ing.samples]
            self._p.ledger.coord_finalize_group_flush(gk, fk, int(receipt.generation), keys)
            if gk in self._active_group_keys:
                self._active_group_keys.remove(gk)

    @staticmethod
    def _load_submission_readings(subs: Sequence[Mapping[str, Any]]) -> list[VatTelemetryReading]:
        readings: list[VatTelemetryReading] = []
        for sub in subs:
            # Per-group scoped payload wins when one submission was split across groups.
            scoped = sub.get("group_readings_json")
            raw_field = scoped if scoped else str(sub["raw_readings_json"])
            raw_rows = json.loads(str(raw_field))
            readings.extend(VatTelemetryReading.from_dict(row) for row in raw_rows)
        return readings

    @staticmethod
    def _scoped_readings_json(readings: Sequence[VatTelemetryReading], gp: GroupPlan) -> str:
        """Serialize only the raw rows owned by this group (affinity-scoped)."""
        if gp.scope in ("explicit", "request", "isolated") or not gp.affinity_pairs:
            scoped = list(readings)
        else:
            pairs = set(gp.affinity_pairs)
            scoped = [
                r for r in readings
                if (r.vat_line.strip(), r.kelp_lot.strip()) in pairs
            ] or list(readings)
        return json.dumps([r.to_dict() for r in scoped], sort_keys=True)

    def after_rollback(self, target_generation: int) -> None:
        """Reopen groups invalidated by a ledger rollback and rebuild the index."""
        self._p.ledger.coord_reset_for_rollback(target_generation)
        self.recover()

    # ------------------------------------------------------------------ submission
    def submit(self, envelope: ShardEnvelope) -> dict[str, Any]:
        """Persist and plan one shard; flush any groups that became ready."""
        with self._p._commit_lock:
            return self._submit_locked(envelope)

    # Convenience alias for callers that think of the coordinator as a commit sink.
    def commit(self, envelope: ShardEnvelope) -> dict[str, Any]:
        """Alias for :meth:`submit`."""
        return self.submit(envelope)

    def _submit_locked(self, envelope: ShardEnvelope) -> dict[str, Any]:
        readings = list(envelope.readings)
        payload_hash = compute_payload_hash(readings)

        existing = self._p.ledger.coord_get_submission(envelope.batch_key)
        if existing is not None:
            if existing["payload_hash"] != payload_hash:
                raise BatchKeyConflictError(
                    f"batch_key {envelope.batch_key!r} already stored with a different payload digest"
                )
            return self._replay_submission(existing)

        ing = self._p.ingest.ingest(readings, cutoff_ts=envelope.cutoff_ts)
        plan = self.planner.plan_envelope(
            envelope, ing, lambda gk: self._p.ledger.coord_get_group(gk)
        )

        attachments: list[dict[str, Any]] = []
        persistable = [gp for gp in plan.groups if gp.action in ("accumulate", "flush")]
        for gp in persistable:
            attachments.append(
                {
                    "group_key": gp.group_key,
                    "strategy": gp.strategy,
                    "scope": gp.scope,
                    "vat_lines": list(gp.vat_lines),
                    "kelp_lots": list(gp.kelp_lots),
                    "ca_band": gp.ca_band,
                    "ca_min": gp.ca_min,
                    "ca_max": gp.ca_max,
                    "cutoff_ts": envelope.cutoff_ts,
                    "seen_indices": list(gp.seen_indices),
                    "received_shards": gp.seen_shards,
                    "accepted_samples": gp.pending_samples,
                    "expected_shards": gp.expected_shards,
                    "shard_index": gp.shard_index,
                    "shard_count": gp.shard_count_hint,
                    "group_complete": envelope.group_complete,
                    "attachment_samples": gp.sample_count_in_shard,
                    "readings_json": self._scoped_readings_json(readings, gp),
                    "group_plan_json": json.dumps(gp.to_dict(), sort_keys=True),
                }
            )

        self._p.ledger.coord_persist_submission(
            batch_key=envelope.batch_key,
            payload_hash=payload_hash,
            readings_json=json.dumps([r.to_dict() for r in readings], sort_keys=True),
            plan_json=json.dumps(plan.to_dict(), sort_keys=True),
            cutoff_ts=envelope.cutoff_ts,
            attachments=attachments,
        )

        flush_reports: list[dict[str, Any]] = []
        for gp in sorted(
            (g for g in plan.groups if g.action == "flush"), key=lambda g: g.group_key
        ):
            flush_reports.append(
                self._flush_group_locked(
                    gp.group_key,
                    trigger_plan=plan,
                    expected_generation=envelope.expected_generation,
                    apply_step=envelope.apply_step,
                )
            )

        stats = ing.stats
        if flush_reports:
            primary = dict(flush_reports[-1])
            plan_doc = plan.to_dict()
            primary.update(
                {
                    "idempotent_replay": False,
                    "coordinated": True,
                    "batch_key": envelope.batch_key,
                    "group_status": "flushed",
                    "groups": [g.to_dict() for g in plan.groups],
                    "flushes": flush_reports,
                    "batch_plan": plan_doc,
                    "batch_decision": plan_doc,
                    "rationale": list(plan.rationale),
                    "accepted_samples": stats.accepted,
                    "wash_pad_masked": stats.wash_pad_masked,
                    "non_finite_rejected": stats.non_finite_rejected,
                    "future_cutoff_dropped": stats.future_cutoff_dropped,
                    "duplicate_keys_skipped": stats.duplicate_keys_skipped,
                }
            )
            return primary

        snap = self._p.ledger.get_active_snapshot()
        w = self._p.grad.snapshot_weights()
        actions = [gp.action for gp in plan.groups]
        if any(a == "accumulate" for a in actions):
            group_status = "accumulating"
        elif all(a == "ignored" for a in actions):
            group_status = "isolated"
        elif all(a == "late_rejected" for a in actions):
            group_status = "late_rejected"
        else:
            group_status = "accepted"
        posted = group_status == "accumulating" or group_status == "accepted"
        return {
            "generation": snap.generation,
            "idempotent_replay": False,
            "coordinated": True,
            "posted": posted,
            "batch_key": envelope.batch_key,
            "group_status": group_status,
            "accepted_samples": stats.accepted,
            "wash_pad_masked": stats.wash_pad_masked,
            "non_finite_rejected": stats.non_finite_rejected,
            "future_cutoff_dropped": stats.future_cutoff_dropped,
            "out_of_range_rejected": stats.out_of_range_rejected,
            "duplicate_keys_skipped": stats.duplicate_keys_skipped,
            "fold_checksum": self._p._accum_fold.fold_checksum,
            "weights": list(w.weights),
            "bias": w.bias,
            "step_applied": False,
            "syneresis_gate": None,
            "groups": [g.to_dict() for g in plan.groups],
            "batch_plan": plan.to_dict(),
            "batch_decision": plan.to_dict(),
            "rationale": list(plan.rationale),
            "flushes": [],
        }

    def _replay_submission(self, existing: Mapping[str, Any]) -> dict[str, Any]:
        plan_dict = json.loads(str(existing["plan_json"]))
        groups = self._p.ledger.coord_groups_for_submission(str(existing["batch_key"]))
        flushed = [g for g in groups if g["status"] == "FLUSHED"]
        snap = self._p.ledger.get_active_snapshot()
        w = self._p.grad.snapshot_weights()
        result: dict[str, Any] = {
            "generation": snap.generation,
            "idempotent_replay": True,
            "coordinated": True,
            "batch_key": str(existing["batch_key"]),
            "group_status": "flushed" if flushed else "accumulating",
            "fold_checksum": self._p._accum_fold.fold_checksum,
            "weights": list(w.weights),
            "bias": w.bias,
            "batch_plan": plan_dict,
            "batch_decision": plan_dict,
            "rationale": plan_dict.get("rationale", []),
            "groups": [self._group_summary(g) for g in groups],
        }
        if flushed:
            group = flushed[-1]
            fsnap = self._p.ledger.get_snapshot(int(group["flush_generation"]))
            result.update(
                {
                    "generation": int(group["flush_generation"]),
                    "fold_checksum": fsnap.fold_state.get("fold_checksum"),
                    "weights": fsnap.weights_state.get("weights"),
                    "bias": fsnap.weights_state.get("bias"),
                    "flush_batch_key": group["flush_batch_key"],
                }
            )
        return result

    # ------------------------------------------------------------------ flushing
    def flush_group(
        self, group_key: str, expected_generation: int | None = None, apply_step: bool = True
    ) -> dict[str, Any]:
        """Explicitly flush one accumulated group (barrier/drain entry point)."""
        with self._p._commit_lock:
            return self._flush_group_locked(
                group_key, expected_generation=expected_generation, apply_step=apply_step
            )

    def drain(self, now: float | None = None, apply_step: bool = True) -> list[dict[str, Any]]:
        """Flush every still-accumulating group in deterministic key order."""
        with self._p._commit_lock:
            reports: list[dict[str, Any]] = []
            rows = self._p.ledger.coord_list_groups(status="ACCUMULATING")
            for row in sorted(rows, key=lambda r: str(r["group_key"])):
                if self._cfg.idle_flush_seconds > 0 and now is not None:
                    age = float(now) - float(row["updated_at"])
                    if age < self._cfg.idle_flush_seconds:
                        continue
                reports.append(self._flush_group_locked(str(row["group_key"]), apply_step=apply_step))
            return reports

    def _flush_group_locked(
        self,
        group_key: str,
        trigger_plan: BatchPlan | None = None,
        expected_generation: int | None = None,
        apply_step: bool = True,
    ) -> dict[str, Any]:
        row = self._p.ledger.coord_get_group(group_key)
        if row is None:
            raise BatchCoordinationError(f"unknown coordination group {group_key!r}")
        if row["status"] == "FLUSHED":
            return self._flushed_group_report(row)

        subs = self._p.ledger.coord_group_submissions(group_key)
        if not subs:
            raise BatchCoordinationError(f"group {group_key!r} has no persisted shards")
        readings = self._load_submission_readings(subs)
        cutoff = row.get("cutoff_ts")
        ing = self._p.ingest.ingest(readings, cutoff_ts=cutoff)

        committed = self._p.ledger.coord_committed_keys_present(
            [canonical_key_string(s.canonical_key) for s in ing.samples]
        )
        stale_skipped = 0
        ingest_result: IngestBatchResult = ing
        if committed:
            kept = tuple(
                s for s in ing.samples if canonical_key_string(s.canonical_key) not in committed
            )
            stale_skipped = len(ing.samples) - len(kept)
            lot_counts: dict[str, int] = {}
            for sample in kept:
                lot_counts[sample.kelp_lot] = lot_counts.get(sample.kelp_lot, 0) + 1
            stats = replace(
                ing.stats,
                accepted=len(kept),
                duplicate_keys_skipped=ing.stats.duplicate_keys_skipped + stale_skipped,
            )
            ingest_result = IngestBatchResult(
                samples=kept, stats=stats, cutoff_ts=ing.cutoff_ts,
                lot_counts=dict(sorted(lot_counts.items())),
            )
            if not kept:
                # Every key was already booked: finalize as an empty no-op flush.
                flush_key = self.flush_key(group_key)
                self._p.ledger.coord_finalize_group_flush(
                    group_key, flush_key, self._p.ledger.get_active_snapshot().generation, ()
                )
                return {
                    "generation": self._p.ledger.get_active_snapshot().generation,
                    "idempotent_replay": False,
                    "coordinated": True,
                    "group_key": group_key,
                    "group_status": "flushed",
                    "posted": False,
                    "stale_committed_skipped": stale_skipped,
                    "fold_checksum": self._p._accum_fold.fold_checksum,
                    "weights": list(self._p.grad.snapshot_weights().weights),
                    "bias": self._p.grad.snapshot_weights().bias,
                    "batch_plan": (trigger_plan or self.planner.flush_plan_for_row(row, 0)).to_dict(),
                    "batch_decision": (trigger_plan or self.planner.flush_plan_for_row(row, 0)).to_dict(),
                }

        plan = trigger_plan if trigger_plan is not None and any(
            g.group_key == group_key for g in trigger_plan.groups
        ) else self.planner.flush_plan_for_row(row, ingest_result.stats.accepted)

        flush_key = self.flush_key(group_key)
        report = self._p.canonical_commit(
            batch_key=flush_key,
            readings=readings,
            expected_generation=expected_generation,
            cutoff_ts=cutoff,
            apply_step=apply_step,
            payload_hash=compute_payload_hash(readings),
            batch_plan=plan,
            ingest_result=ingest_result,
        )
        committed_keys = [canonical_key_string(s.canonical_key) for s in ingest_result.samples]
        self._p.ledger.coord_finalize_group_flush(
            group_key, flush_key, int(report["generation"]), committed_keys
        )
        if group_key in self._active_group_keys:
            self._active_group_keys.remove(group_key)
        report["coordinated"] = True
        report["group_key"] = group_key
        report["group_status"] = "flushed"
        report["stale_committed_skipped"] = stale_skipped
        report["group_sample_count"] = ingest_result.stats.accepted
        return report

    def _flushed_group_report(self, row: Mapping[str, Any]) -> dict[str, Any]:
        g = dict(row)
        gen = int(g["flush_generation"]) if g.get("flush_generation") is not None else (
            self._p.ledger.get_active_snapshot().generation
        )
        snap = self._p.ledger.get_snapshot(gen)
        return {
            "generation": gen,
            "idempotent_replay": True,
            "coordinated": True,
            "group_key": g["group_key"],
            "group_status": "flushed",
            "fold_checksum": snap.fold_state.get("fold_checksum"),
            "weights": snap.weights_state.get("weights"),
            "bias": snap.weights_state.get("bias"),
            "flush_batch_key": g.get("flush_batch_key"),
            "batch_plan": json.loads(str(g["plan_json"])),
            "batch_decision": json.loads(str(g["plan_json"])),
        }

    # ------------------------------------------------------------------ introspection
    def list_groups(self) -> list[dict[str, Any]]:
        return [self._group_summary(r) for r in self._p.ledger.coord_list_groups()]

    @staticmethod
    def _group_summary(row: Mapping[str, Any]) -> dict[str, Any]:
        return {
            "group_key": row["group_key"],
            "status": row["status"],
            "strategy": row["strategy"],
            "scope": row["group_scope"],
            "vat_lines": list(row.get("vat_lines", ())),
            "kelp_lots": list(row.get("kelp_lots", ())),
            "ca_band": row.get("ca_band"),
            "received_shards": row["received_shards"],
            "accepted_samples": row["accepted_samples"],
            "expected_shards": row.get("expected_shards"),
            "flush_generation": row.get("flush_generation"),
            "updated_at": row["updated_at"],
        }


def run_thousand_vat_load(
    *,
    vats: int = 1000,
    samples_per_vat: int = 4,
    seed: int = 20261211,
    db_path: str | None = None,
    config: BatchCoordinationConfig | None = None,
) -> ScaleCheckReport:
    """Drive the real commit+coordinator+WAL path at 1000-vat full load and budget it."""
    import tempfile

    from alginate_gel_viscosity.alginate_wal_ledger import LedgerConfig
    from alginate_gel_viscosity.pipeline import AlginateViscosityPipeline, PipelineConfig

    if vats < 1 or samples_per_vat < 1:
        raise BatchCoordinationError("vats and samples_per_vat must be >= 1")
    cfg_coord = config or BatchCoordinationConfig()
    tmp_dir: str | None = None
    if db_path is None:
        tmp_dir = tempfile.mkdtemp(prefix="alginate-scale-")
        db_path = f"{tmp_dir}/scale.sqlite3"

    pipeline = AlginateViscosityPipeline(
        PipelineConfig(
            batch_coordination=cfg_coord,
            ledger=LedgerConfig(db_path=db_path),
        )
    )
    latencies_ms: list[float] = []
    tracemalloc.start()
    t0 = time.perf_counter()
    try:
        for vat_idx in range(vats):
            rng = random.Random(seed + vat_idx)
            vat_line = f"VAT-S{vat_idx:04d}"
            lot = f"KL-SCALE-{vat_idx:04d}"
            base_ts = 1700000000.0 + vat_idx * 60.0
            rows: list[VatTelemetryReading] = []
            ca_mean = 30.0 + (vat_idx % 5) * 12.0  # span low/mid/high bands
            for seq in range(1, samples_per_vat + 1):
                ph = round(9.6 + rng.uniform(-0.5, 0.5), 4)
                ca = round(ca_mean + rng.uniform(-1.5, 1.5), 4)
                shear = round(25.0 + rng.uniform(-3.0, 3.0), 4)
                temp = round(55.0 + rng.uniform(-2.0, 2.0), 4)
                visc = round(
                    620.0 + 28.5 * (ph - 9.5) + 9.4 * (ca - 40.0)
                    - 4.2 * (shear - 25.0) - 3.1 * (temp - 55.0)
                    + rng.uniform(-4.0, 4.0), 4
                )
                rows.append(
                    VatTelemetryReading(
                        vat_line, lot, seq, base_ts + seq * 15.0,
                        ph, ca, shear, temp, visc, False,
                        round(rng.uniform(0.9, 1.1), 3),
                    )
                )
            bt = time.perf_counter()
            result = pipeline.commit_batch(
                batch_key=f"SCALE-SHARD-{vat_idx:05d}",
                readings=rows,
                coordinate=True,
                group_key=f"scale::{vat_line}::{lot}",
                shard_index=0,
                shard_count=1,
                group_complete=True,
                strategy="vat_lot",
            )
            latencies_ms.append((time.perf_counter() - bt) * 1000.0)
            if result.get("group_status") != "flushed":
                raise BatchCoordinationError(f"scale group {vat_idx} did not flush: {result.get('group_status')}")
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
        final_generation = pipeline.get_state()["generation"]
        groups = pipeline.coordinator.list_groups()
        pipeline.close()

    latencies_ms.sort()
    p50 = latencies_ms[min(len(latencies_ms) - 1, int(math.ceil(0.50 * len(latencies_ms))) - 1)]
    p95 = latencies_ms[min(len(latencies_ms) - 1, max(0, int(math.ceil(0.95 * len(latencies_ms))) - 1))]
    peak_kib = peak_bytes / 1024.0
    all_flushed = len(groups) == vats and all(g["status"] == "FLUSHED" for g in groups)
    within = (
        all_flushed
        and peak_kib <= cfg_coord.scale_memory_limit_kib
        and p95 <= cfg_coord.scale_p95_limit_ms
    )
    return ScaleCheckReport(
        vats=vats,
        samples_per_vat=samples_per_vat,
        total_samples=vats * samples_per_vat,
        commits=vats,
        elapsed_ms=round(elapsed_ms, 3),
        p50_commit_ms=round(p50, 3),
        p95_commit_ms=round(p95, 3),
        max_commit_ms=round(max(latencies_ms), 3),
        peak_memory_kib=peak_kib,
        memory_limit_kib=cfg_coord.scale_memory_limit_kib,
        p95_limit_ms=cfg_coord.scale_p95_limit_ms,
        within_limits=within,
        all_groups_flushed=all_flushed,
        final_generation=final_generation,
    )
