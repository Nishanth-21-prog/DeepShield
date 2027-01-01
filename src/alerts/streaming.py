"""Streaming integration: detection batches -> alerts -> SQLite store (Phase 7.4, Step 1).

This module is the dedicated integration boundary between the frozen
Phase 6 inference stack, the pure Phase 7.2 alert core, and the
Phase 7.3 SQLite store. It composes their existing public APIs only;
it duplicates none of their validation logic and modifies none of
their behaviour:

    iter_detect_csv (Phase 6.4)
        -> alerts_from_batch (Phase 7.2, BENIGN suppressed/counted)
        -> AlertStore.add_batch_result (Phase 7.3, one transaction
           per chunk, first-write-wins on alert_id)

Atomicity is per chunk, aligned across all three layers: if chunk
*k* fails at parsing, transformation, detection, conversion, or
insertion, chunk *k* contributes nothing, previously committed
chunks remain in the store, the original exception propagates, and
iteration terminates. There is no skipping, repair, automatic
retry, resume/checkpointing, cross-chunk (whole-file) transaction,
or flow fingerprinting. Earlier committed chunks are caller-visible
partial progress and must never be mistaken for a complete run.

``source_id`` is mandatory at this boundary (the pure Phase 7.2 core
allows ``None``, but the Phase 7.3 store requires it): one
operator-supplied value labels every alert of a run. It is a
provenance grouping for querying, NOT a per-flow identity and NOT a
deduplication key (the store deduplicates on ``alert_id`` only).
Re-ingesting the same CSV with freshly generated UUIDs therefore
inserts new alerts again -- repeated ingestion is NOT idempotent
under the default factory. Only a caller-supplied deterministic
``alert_id_factory`` (library/test seam) makes a re-run deduplicate
via the primary key.

Memory is bounded by the incoming chunk: no detections, alerts, or
rows are retained across chunks. ``BatchPersistResult`` and
``StreamSummary`` carry counts only. Batch-size ceilings are
derived from the existing configuration constants (no new bounds):
the effective chunk maximum is the minimum of the Phase 6,
Phase 7.2, Phase 7.3, and transformer caps. Private detector
capacity attributes are never inspected; a detector built with a
smaller internal cap rejects oversized chunks fail-closed, as
before.

Trust boundary (Phase 7.2 audit M-3, inherited): provenance is
copied from the supplied ``DetectionResult`` objects, which this
module does not (and cannot) authenticate. ``process_csv_to_alerts``
accepts only a real ``FrozenDetector``/``RawRecordTransformer``
pair, so its detections are detector-produced by construction.
``iter_persist_alert_batches`` accepts caller-supplied batches and
assumes a trusted in-process caller feeds it detector-produced
results only. ``confidence_uncalibrated`` remains the frozen
booster's uncalibrated predicted-class probability, copied verbatim
through Phase 7.2 conversion.

Lifecycle ownership stays with the caller: this module never opens
or closes the detector, transformer, or store. It does close the
upstream detection iterator in ``finally`` when supported.

Importing this module does not import LightGBM: the concrete model
runtime is reached only via ``FrozenDetector.load()``, which this
module never calls.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from src.alerts import config as alert_cfg
from src.alerts.conversion import alerts_from_batch
from src.alerts.model import _validate_created_at, _validate_source_id
from src.alerts.storage import config as store_cfg
from src.alerts.storage.store import AlertStore
from src.inference import config as inference_cfg
from src.inference.csv_streaming import iter_detect_csv
from src.inference.detection import DetectionResult
from src.inference.predictor import FrozenDetector
from src.inference.preprocessing import RawRecordTransformer
from src.inference.schema import FeatureSchema

__all__ = [
    "BatchPersistResult",
    "StreamSummary",
    "iter_persist_alert_batches",
    "process_csv_to_alerts",
]


def _require_int(name: str, value: Any, *, minimum: int, maximum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {value!r}.")
    v = int(value)
    if v < minimum or (maximum is not None and v > maximum):
        bound = f"<= {maximum}" if maximum is not None else f">= {minimum}"
        raise ValueError(f"{name} must be {bound}, got {v}.")
    return v


def _close_quietly(iterator: Any) -> None:
    """Close an upstream iterator if it supports it; never mask the
    primary error (or a clean completion) with a cleanup failure."""
    close = getattr(iterator, "close", None)
    if callable(close):
        try:
            close()
        except Exception:
            pass


@dataclass(frozen=True)
class BatchPersistResult:
    """Counts outcome of persisting one detection batch.

    Emitted only after the batch's store transaction has committed.
    Invariants enforced at construction: every count is a
    non-negative non-bool integer, ``inserted_count +
    duplicate_count == attack_prediction_count`` (the number of
    alerts submitted for storage), and ``total_count ==
    attack_prediction_count + benign_suppressed_count``. Carries no
    alerts, detections, or payloads.
    """

    first_row_index: int
    total_count: int
    benign_suppressed_count: int
    attack_prediction_count: int
    inserted_count: int
    duplicate_count: int

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "first_row_index", _require_int("first_row_index", self.first_row_index, minimum=0)
        )
        object.__setattr__(self, "total_count", _require_int("total_count", self.total_count, minimum=0))
        object.__setattr__(
            self,
            "benign_suppressed_count",
            _require_int("benign_suppressed_count", self.benign_suppressed_count, minimum=0),
        )
        object.__setattr__(
            self,
            "attack_prediction_count",
            _require_int("attack_prediction_count", self.attack_prediction_count, minimum=0),
        )
        object.__setattr__(
            self, "inserted_count", _require_int("inserted_count", self.inserted_count, minimum=0)
        )
        object.__setattr__(
            self, "duplicate_count", _require_int("duplicate_count", self.duplicate_count, minimum=0)
        )
        if self.inserted_count + self.duplicate_count != self.attack_prediction_count:
            raise ValueError(
                "inserted_count + duplicate_count must equal "
                f"attack_prediction_count (got {self.inserted_count} + "
                f"{self.duplicate_count} != {self.attack_prediction_count})."
            )
        if self.total_count != self.attack_prediction_count + self.benign_suppressed_count:
            raise ValueError(
                "total_count must equal attack_prediction_count + "
                f"benign_suppressed_count (got total={self.total_count}, "
                f"attack={self.attack_prediction_count}, "
                f"benign_suppressed={self.benign_suppressed_count})."
            )


@dataclass(frozen=True)
class StreamSummary:
    """Aggregate counts for one completely successful streaming run.

    Returned only when every chunk committed; on any failure the
    exception propagates and no summary is produced (use
    :func:`iter_persist_alert_batches` directly to observe partial
    per-batch progress). ``source_id`` is the run's validated
    provenance label. ``total_rows`` counts every detection in the
    stream (attack predictions + BENIGN-suppressed); inserted +
    duplicate equals the number of alerts submitted for storage.
    """

    source_id: str
    total_rows: int
    benign_suppressed_count: int
    attack_prediction_count: int
    inserted_count: int
    duplicate_count: int
    batches_processed: int

    def __post_init__(self) -> None:
        validated = _validate_source_id(self.source_id)
        if validated is None:
            raise ValueError("StreamSummary.source_id is required (Phase 7.3 storage boundary).")
        object.__setattr__(self, "source_id", validated)
        object.__setattr__(self, "total_rows", _require_int("total_rows", self.total_rows, minimum=0))
        object.__setattr__(
            self,
            "benign_suppressed_count",
            _require_int("benign_suppressed_count", self.benign_suppressed_count, minimum=0),
        )
        object.__setattr__(
            self,
            "attack_prediction_count",
            _require_int("attack_prediction_count", self.attack_prediction_count, minimum=0),
        )
        object.__setattr__(
            self, "inserted_count", _require_int("inserted_count", self.inserted_count, minimum=0)
        )
        object.__setattr__(
            self, "duplicate_count", _require_int("duplicate_count", self.duplicate_count, minimum=0)
        )
        object.__setattr__(
            self,
            "batches_processed",
            _require_int("batches_processed", self.batches_processed, minimum=0),
        )
        if self.total_rows != self.attack_prediction_count + self.benign_suppressed_count:
            raise ValueError(
                "total_rows must equal attack_prediction_count + "
                f"benign_suppressed_count (got total={self.total_rows}, "
                f"attack={self.attack_prediction_count}, "
                f"benign_suppressed={self.benign_suppressed_count})."
            )
        if self.inserted_count + self.duplicate_count != self.attack_prediction_count:
            raise ValueError(
                "inserted_count + duplicate_count must equal "
                f"attack_prediction_count (got {self.inserted_count} + "
                f"{self.duplicate_count} != {self.attack_prediction_count})."
            )
        if self.batches_processed == 0 and (
            self.total_rows != 0
            or self.attack_prediction_count != 0
            or self.benign_suppressed_count != 0
        ):
            raise ValueError(
                "batches_processed == 0 requires all row/alert counts to be zero."
            )


def _validate_common(
    schema: Any,
    store: Any,
    source_id: Any,
    created_at: Any,
    alert_id_factory: Any,
) -> tuple[FeatureSchema, AlertStore, str, datetime | None]:
    """Eager validation shared by both entry points.

    ``source_id`` uses the Phase 7.2 core validator, tightened to
    required-here (``None`` rejected): the store boundary mandates
    it, so it is checked before any row is processed rather than
    discovered at the first insertion.
    """
    if not isinstance(schema, FeatureSchema):
        raise TypeError(f"schema must be a FeatureSchema, got {type(schema).__name__}.")
    if not isinstance(store, AlertStore):
        raise TypeError(f"store must be an AlertStore, got {type(store).__name__}.")
    validated_source_id = _validate_source_id(source_id)
    if validated_source_id is None:
        raise ValueError(
            "source_id is required at the streaming/storage boundary "
            "(the Phase 7.2 core allows None; the store does not)."
        )
    validated_created_at = _validate_created_at(created_at) if created_at is not None else None
    if alert_id_factory is not None and not callable(alert_id_factory):
        raise TypeError("alert_id_factory must be callable or None.")
    return schema, store, validated_source_id, validated_created_at


def iter_persist_alert_batches(
    batches: Iterable[tuple[int, Sequence[DetectionResult]]],
    *,
    schema: FeatureSchema,
    store: AlertStore,
    source_id: str,
    created_at: datetime | None = None,
    alert_id_factory: Callable[[], str] | None = None,
) -> Iterator[BatchPersistResult]:
    """Persist an iterable of detection batches, one chunk at a time.

    ``batches`` yields ``(first_row_index, results)`` envelopes --
    exactly the shape produced by ``iter_detect_csv``. Per envelope,
    in order: convert via Phase 7.2 ``alerts_from_batch`` (BENIGN
    suppressed and counted; all-or-nothing), persist via
    ``AlertStore.add_batch_result`` (single transaction,
    first-write-wins on ``alert_id``), then yield a
    :class:`BatchPersistResult` for ``first_row_index``.

    Argument validation (schema/store types, mandatory ``source_id``,
    ``created_at``, factory callability) is **eager at call time**;
    no envelope is pulled and nothing is converted or written until
    the returned iterator is advanced, and the next envelope is not
    pulled until the caller resumes after a yield. A failing
    envelope contributes zero alerts, earlier yields remain
    caller-owned, the exception propagates unchanged, and iteration
    ends -- there is no skip or resume. Store-level duplicate
    ``alert_id`` values are counted, never errors; duplicate IDs
    *within* one conversion batch are rejected by Phase 7.2 before
    the store is called. Trusted-caller boundary: feed only
    detector-produced batches (see module docstring). The store is
    caller-owned and is never opened or closed here; the upstream
    iterator is closed in ``finally`` when it supports ``close()``.
    """
    validated_schema, validated_store, validated_source_id, validated_created_at = _validate_common(
        schema, store, source_id, created_at, alert_id_factory
    )
    if isinstance(batches, (str, bytes, Mapping)) or not isinstance(batches, Iterable):
        raise TypeError(
            "batches must be an iterable of (first_row_index, results) "
            f"envelopes, got {type(batches).__name__}."
        )

    def _impl() -> Iterator[BatchPersistResult]:
        try:
            for envelope in batches:
                if not isinstance(envelope, tuple) or len(envelope) != 2:
                    raise ValueError(
                        "Each batch envelope must be a (first_row_index, results) "
                        f"tuple, got {envelope!r}."
                    )
                first_row_index, batch = envelope
                batch_result = alerts_from_batch(
                    batch,
                    first_row_index=first_row_index,
                    schema=validated_schema,
                    source_id=validated_source_id,
                    created_at=validated_created_at,
                    alert_id_factory=alert_id_factory,
                )
                insert_result = validated_store.add_batch_result(batch_result)
                yield BatchPersistResult(
                    first_row_index=int(first_row_index),
                    total_count=batch_result.total_count,
                    benign_suppressed_count=batch_result.benign_suppressed_count,
                    attack_prediction_count=batch_result.attack_prediction_count,
                    inserted_count=insert_result.inserted_count,
                    duplicate_count=insert_result.duplicate_count,
                )
        finally:
            _close_quietly(batches)

    return _impl()


def process_csv_to_alerts(
    csv_path: str | Path,
    *,
    detector: FrozenDetector,
    transformer: RawRecordTransformer,
    store: AlertStore,
    source_id: str,
    chunk_size: int = inference_cfg.DEFAULT_CHUNK_SIZE,
    top_k: int = inference_cfg.DEFAULT_TOP_K,
    created_at: datetime | None = None,
    alert_id_factory: Callable[[], str] | None = None,
) -> StreamSummary:
    """Stream one unlabeled CSV through the frozen detector into alerts.

    Composition per chunk: ``iter_detect_csv`` (Phase 6.4) ->
    Phase 7.2 conversion -> ``AlertStore.add_batch_result``
    (Phase 7.3), via :func:`iter_persist_alert_batches`. Returns a
    :class:`StreamSummary` only on complete success; any failure
    propagates unchanged with previously committed chunks preserved
    and the failing chunk contributing nothing.

    All argument validation is eager when this function is called:
    detector/transformer/store types, mandatory ``source_id``,
    ``created_at``, factory callability, ``chunk_size`` within the
    derived effective maximum ``min(Phase 6 MAX_BATCH_ROWS,
    Phase 7.2 MAX_ALERT_BATCH_ROWS, Phase 7.3 MAX_STORE_BATCH_ROWS,
    transformer.max_batch_rows)``, and ``top_k`` within
    ``[0, len(detector.class_names)]``. The CSV file itself is
    opened lazily by ``iter_detect_csv`` on first iteration, but
    this function consumes the stream to completion before
    returning. Detector, transformer, and store are caller-owned:
    this function loads none of them and closes none of them (the
    upstream iterator is closed in ``finally``). No chunk-size
    constant is introduced here, and no private detector capacity
    is inspected.
    """
    if not isinstance(detector, FrozenDetector):
        raise TypeError(f"detector must be a FrozenDetector, got {type(detector).__name__}.")
    if not isinstance(transformer, RawRecordTransformer):
        raise TypeError(
            f"transformer must be a RawRecordTransformer, got {type(transformer).__name__}."
        )
    if not isinstance(csv_path, (str, Path)) or isinstance(csv_path, bytes):
        raise TypeError(f"csv_path must be a str or Path, got {type(csv_path).__name__}.")
    schema = detector.schema
    _, validated_store, validated_source_id, validated_created_at = _validate_common(
        schema, store, source_id, created_at, alert_id_factory
    )
    effective_max_chunk = min(
        inference_cfg.MAX_BATCH_ROWS,
        alert_cfg.MAX_ALERT_BATCH_ROWS,
        store_cfg.MAX_STORE_BATCH_ROWS,
        transformer.max_batch_rows,
    )
    validated_chunk_size = _require_int(
        "chunk_size", chunk_size, minimum=1, maximum=effective_max_chunk
    )
    validated_top_k = _require_int(
        "top_k", top_k, minimum=0, maximum=len(detector.class_names)
    )
    if tuple(transformer.features) != tuple(detector.features) or tuple(
        transformer.schema.class_names
    ) != tuple(detector.class_names):
        raise ValueError(
            "Transformer and detector feature/class schemas differ "
            f"(transformer features={list(transformer.features)!r}, "
            f"detector features={list(detector.features)!r}); refusing to process."
        )

    detection_iter = iter_detect_csv(
        csv_path,
        detector=detector,
        transformer=transformer,
        chunk_size=validated_chunk_size,
        top_k=validated_top_k,
    )
    persist_iter = iter_persist_alert_batches(
        detection_iter,
        schema=schema,
        store=validated_store,
        source_id=validated_source_id,
        created_at=validated_created_at,
        alert_id_factory=alert_id_factory,
    )

    total_rows = 0
    benign_suppressed = 0
    attack_predictions = 0
    inserted = 0
    duplicates = 0
    batches_processed = 0
    try:
        for result in persist_iter:
            batches_processed += 1
            total_rows += result.total_count
            benign_suppressed += result.benign_suppressed_count
            attack_predictions += result.attack_prediction_count
            inserted += result.inserted_count
            duplicates += result.duplicate_count
    finally:
        _close_quietly(persist_iter)
        _close_quietly(detection_iter)

    return StreamSummary(
        source_id=validated_source_id,
        total_rows=total_rows,
        benign_suppressed_count=benign_suppressed,
        attack_prediction_count=attack_predictions,
        inserted_count=inserted,
        duplicate_count=duplicates,
        batches_processed=batches_processed,
    )
