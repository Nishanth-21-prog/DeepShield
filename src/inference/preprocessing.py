"""Raw-record preprocessing for the frozen model (Phase 6.3).

Transforms named raw CIC-IDS2017-style records into the exact
already-preprocessed 65-feature representation consumed by
``FrozenDetector`` (Phase 6.2), reproducing the training pipeline's
frozen parameters without fitting or recalculating anything:

1. Values are converted to float64 by name; ``None`` is missing (NaN),
   and +inf/-inf become NaN (approved decision D2, matching
   ``clean_dataset.py``). Boolean/string/complex/sequence values are
   rejected.
2. Negative values in the 11 invalid-negative features become NaN
   (``treat_invalid_values.py``); ``Init_Win_*`` sentinels are preserved.
3. In full 78-feature mode, each duplicate pair must be exactly equal
   (NaN-aware), mirroring ``fit_preprocessing.verify_duplicate_pairs``.
4. The dropped constant/duplicate columns are discarded; the retained
   features are taken in canonical metadata order.
5. NaN is imputed with the saved training medians, then robust scaling
   ``(x - centers) / scales`` is applied (``fit_preprocessing.py:372-378``).
6. The result must be finite in float64, is cast to float32, and is
   checked finite again (overflow guard).

Parameters are integrity-checked before parsing: the NPZ SHA-256 must
match the pinned ``cfg.EXPECTED_PREPROCESSING_PARAMS_SHA256`` before
``np.load(..., allow_pickle=False)`` is called. Positional/array inputs
are deliberately not accepted -- records are named, because the original
78-feature order was never persisted and named lookup is unambiguous.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from src.inference import config as cfg
from src.inference.schema import FeatureSchema, load_feature_schema
from src.models.lightgbm.dataset import load_and_validate_metadata

# Sentinel for "resolve the pinned default from cfg at call time"
# (mirrors src/inference/model.py). Lets synthetic tests monkeypatch cfg
# identity constants for positive production-load() coverage.
_UNSET = object()

# Copied from src/preprocessing/treat_invalid_values.py:14-26 (kept local
# so the inference package does not import the preprocessing pipeline;
# a drift-guard test asserts equality with that module's constant).
INVALID_NEGATIVE_FEATURES: tuple[str, ...] = (
    "Flow Duration",
    "Flow Bytes/s",
    "Flow Packets/s",
    "Flow IAT Mean",
    "Flow IAT Max",
    "Flow IAT Min",
    "Fwd IAT Min",
    "Fwd Header Length",
    "Fwd Header Length.1",
    "Bwd Header Length",
    "min_seg_size_forward",
)

_REQUIRED_PARAM_KEYS = {"medians", "centers", "scales"}


def _sha256_file(path: Path) -> str:
    """SHA-256 of a file, read in blocks. Hashing only; never parses it."""
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _require_int(name: str, value: Any, *, minimum: int, maximum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer, got {value!r}.")
    v = int(value)
    if v < minimum or (maximum is not None and v > maximum):
        raise ValueError(f"{name} must be in [{minimum}, {maximum}], got {v}.")
    return v


def _validate_param_array(name: str, arr: Any, expected_len: int) -> np.ndarray:
    a = np.asarray(arr)
    if a.dtype.kind not in "fiu":
        raise ValueError(f"Parameter {name!r} must be real numeric, got dtype {a.dtype}.")
    out = a.astype(np.float64, copy=True)
    if out.shape != (expected_len,):
        raise ValueError(
            f"Parameter {name!r} shape {out.shape} != ({expected_len},); "
            "parameters are positional in metadata feature order."
        )
    if not np.isfinite(out).all():
        raise ValueError(f"Parameter {name!r} contains non-finite values.")
    return out


@dataclass(frozen=True)
class _RawSchema:
    """Retained order plus the dropped-name structure from metadata."""

    retained: tuple[str, ...]
    constants: tuple[str, ...]
    duplicate_pairs: tuple[tuple[str, str], ...]

    @property
    def raw_names(self) -> frozenset[str]:
        return frozenset(
            [*self.retained, *self.constants, *[r for _, r in self.duplicate_pairs]]
        )

    @property
    def selected_names(self) -> frozenset[str]:
        return frozenset(self.retained)


def _raw_schema_from_metadata(metadata: dict[str, Any], retained: tuple[str, ...]) -> _RawSchema:
    constants_raw = metadata.get("removed_constant_features")
    if not isinstance(constants_raw, list) or any(
        not isinstance(c, str) or not c for c in constants_raw
    ):
        raise ValueError("Metadata removed_constant_features must be a list of names.")
    pairs_raw = metadata.get("removed_duplicate_features")
    if not isinstance(pairs_raw, list):
        raise ValueError("Metadata removed_duplicate_features must be a list.")
    pairs: list[tuple[str, str]] = []
    for entry in pairs_raw:
        if not isinstance(entry, dict) or "kept" not in entry or "removed" not in entry:
            raise ValueError(f"Malformed removed_duplicate_features entry: {entry!r}.")
        kept, removed = entry["kept"], entry["removed"]
        if not isinstance(kept, str) or not isinstance(removed, str) or not kept or not removed:
            raise ValueError(f"Malformed removed_duplicate_features entry: {entry!r}.")
        if kept not in retained:
            raise ValueError(f"Duplicate-pair kept feature {kept!r} is not a retained feature.")
        pairs.append((kept, removed))
    schema = _RawSchema(
        retained=tuple(retained),
        constants=tuple(constants_raw),
        duplicate_pairs=tuple(pairs),
    )
    all_names = [*schema.retained, *schema.constants, *[r for _, r in schema.duplicate_pairs]]
    if len(set(all_names)) != len(all_names):
        raise ValueError("Retained, constant, and duplicate-dropped feature names overlap.")
    if len({k for k, _ in schema.duplicate_pairs}) != len(schema.duplicate_pairs):
        raise ValueError("Duplicate-pair kept features must be unique.")
    return schema


def load_raw_record_transformer(
    *,
    metadata_path=_UNSET,
    params_path=_UNSET,
    expected_params_sha256=_UNSET,
    expected_num_features=_UNSET,
    expected_num_classes=_UNSET,
    max_batch_rows=_UNSET,
) -> "RawRecordTransformer":
    """Load + verify parameters, then build a transformer (fail-closed).

    Lower-level seam: accepts ``expected_params_sha256``/count overrides
    for synthetic tests. Production callers must use
    ``RawRecordTransformer.load()``, which pins every expectation to
    ``src.inference.config``. Unset parameters resolve from ``cfg`` at
    call time. The pinned SHA-256 is verified before ``np.load`` runs.
    """
    metadata_path = cfg.METADATA_PATH if metadata_path is _UNSET else metadata_path
    params_path = cfg.PREPROCESSING_PARAMS_PATH if params_path is _UNSET else params_path
    expected_params_sha256 = (
        cfg.EXPECTED_PREPROCESSING_PARAMS_SHA256
        if expected_params_sha256 is _UNSET
        else expected_params_sha256
    )
    expected_num_features = (
        cfg.EXPECTED_FEATURE_COUNT if expected_num_features is _UNSET else expected_num_features
    )
    expected_num_classes = (
        cfg.EXPECTED_CLASS_COUNT if expected_num_classes is _UNSET else expected_num_classes
    )
    max_batch_rows = cfg.MAX_BATCH_ROWS if max_batch_rows is _UNSET else max_batch_rows

    if not expected_params_sha256 or not isinstance(expected_params_sha256, str):
        raise ValueError(
            "Refusing to load preprocessing parameters without a pinned "
            "SHA-256 (cfg.EXPECTED_PREPROCESSING_PARAMS_SHA256 is unset)."
        )
    params_path = Path(params_path)
    if not params_path.is_file():
        raise FileNotFoundError(f"Preprocessing parameters not found: {params_path}")
    actual_sha256 = _sha256_file(params_path)
    if actual_sha256 != expected_params_sha256:
        raise ValueError(
            f"Preprocessing parameters SHA-256 mismatch: {actual_sha256} "
            f"!= expected {expected_params_sha256}. Refusing."
        )

    metadata_path = Path(metadata_path)
    schema = load_feature_schema(
        metadata_path,
        expected_num_features=int(expected_num_features),
        expected_num_classes=int(expected_num_classes),
    )
    metadata = load_and_validate_metadata(
        metadata_path,
        expected_num_features=int(expected_num_features),
        expected_num_classes=int(expected_num_classes),
    )
    raw_schema = _raw_schema_from_metadata(metadata, schema.features)

    loaded: dict[str, np.ndarray] = {}
    with np.load(params_path, allow_pickle=False) as archive:
        if set(archive.files) != _REQUIRED_PARAM_KEYS:
            raise ValueError(
                f"Preprocessing parameters must contain exactly "
                f"{sorted(_REQUIRED_PARAM_KEYS)}, got {sorted(archive.files)}."
            )
        for key in sorted(_REQUIRED_PARAM_KEYS):
            loaded[key] = np.array(archive[key], copy=True)

    medians = _validate_param_array("medians", loaded["medians"], schema.num_features)
    centers = _validate_param_array("centers", loaded["centers"], schema.num_features)
    scales = _validate_param_array("scales", loaded["scales"], schema.num_features)
    if (scales <= 0).any():
        raise ValueError("Parameter 'scales' must be strictly positive.")
    if not np.array_equal(medians, centers):
        raise ValueError(
            "Parameter 'medians' must exactly equal 'centers' "
            "(fit invariant, fit_preprocessing.py:270-271)."
        )

    return RawRecordTransformer(
        schema=schema,
        medians=medians,
        centers=centers,
        scales=scales,
        raw_schema=raw_schema,
        max_batch_rows=max_batch_rows,
    )


class RawRecordTransformer:
    """Apply the frozen train-fitted preprocessing to named raw records.

    Construct via :meth:`load` (production) or ``load_raw_record_transformer``
    (test seam). Direct construction is possible for dependency injection
    in tests; the constructor re-validates parameter invariants.
    """

    def __init__(
        self,
        *,
        schema: FeatureSchema,
        medians,
        centers,
        scales,
        raw_schema: _RawSchema,
        max_batch_rows: int = cfg.MAX_BATCH_ROWS,
    ) -> None:
        if not isinstance(schema, FeatureSchema):
            raise ValueError("schema must be a FeatureSchema instance.")
        if tuple(raw_schema.retained) != tuple(schema.features):
            raise ValueError("raw_schema retained order must equal schema.features order.")
        self._schema = schema
        self._medians = _validate_param_array("medians", medians, schema.num_features)
        self._centers = _validate_param_array("centers", centers, schema.num_features)
        self._scales = _validate_param_array("scales", scales, schema.num_features)
        if (self._scales <= 0).any():
            raise ValueError("Parameter 'scales' must be strictly positive.")
        if not np.array_equal(self._medians, self._centers):
            raise ValueError("Parameter 'medians' must exactly equal 'centers'.")
        for arr in (self._medians, self._centers, self._scales):
            arr.setflags(write=False)
        self._raw_schema = raw_schema
        self._negative_names = frozenset(
            n for n in INVALID_NEGATIVE_FEATURES if n in raw_schema.raw_names
        )
        self._max_batch_rows = _require_int(
            "max_batch_rows", max_batch_rows, minimum=1, maximum=cfg.MAX_BATCH_ROWS
        )

    # -- verified construction -------------------------------------------

    @classmethod
    def load(
        cls,
        *,
        metadata_path=cfg.METADATA_PATH,
        params_path=cfg.PREPROCESSING_PARAMS_PATH,
        max_batch_rows: int = cfg.MAX_BATCH_ROWS,
    ) -> "RawRecordTransformer":
        """Load + verify frozen parameters (production entry point).

        Identity expectations are always the pinned constants in
        ``src.inference.config`` -- there are deliberately no
        ``expected_*`` overrides at this layer. Tests monkeypatch the
        ``cfg`` constants and inject temporary paths/files for positive
        synthetic end-to-end coverage.
        """
        return load_raw_record_transformer(
            metadata_path=metadata_path,
            params_path=params_path,
            max_batch_rows=max_batch_rows,
        )

    # -- introspection ----------------------------------------------------

    @property
    def schema(self) -> FeatureSchema:
        return self._schema

    @property
    def features(self) -> tuple[str, ...]:
        return self._schema.features

    @property
    def removed_constant_features(self) -> tuple[str, ...]:
        return self._raw_schema.constants

    @property
    def duplicate_pairs(self) -> tuple[tuple[str, str], ...]:
        return self._raw_schema.duplicate_pairs

    @property
    def negative_features(self) -> tuple[str, ...]:
        """Invalid-negative names present in the raw schema (applied names)."""
        return tuple(n for n in INVALID_NEGATIVE_FEATURES if n in self._negative_names)

    @property
    def max_batch_rows(self) -> int:
        return self._max_batch_rows

    # -- transformation ---------------------------------------------------

    @staticmethod
    def _extract_value(name: str, value: Any) -> float:
        if value is None:
            return math.nan
        if isinstance(value, (bool, np.bool_)):
            raise ValueError(f"Feature {name!r} must be a real number, got boolean {value!r}.")
        arr = np.asarray(value)
        if arr.ndim != 0:
            raise ValueError(f"Feature {name!r} must be a scalar number, got {value!r}.")
        if arr.dtype.kind not in "fiu":
            raise ValueError(
                f"Feature {name!r} must be a real number, got {value!r} "
                f"(dtype {arr.dtype})."
            )
        return float(arr)

    def _named_values(self, record) -> dict[str, float]:
        if not isinstance(record, Mapping):
            raise TypeError(
                f"Raw record must be a Mapping of feature names to values, "
                f"got {type(record).__name__}. Positional/array input is not accepted."
            )
        keys = list(record.keys())
        key_set = set(keys)
        if key_set == self._raw_schema.selected_names:
            pass  # 65-feature retained mode
        elif key_set == self._raw_schema.raw_names:
            pass  # 78-feature raw mode
        else:
            all_names = self._raw_schema.raw_names
            missing = sorted(all_names - key_set)
            extra = sorted(str(k) for k in key_set - all_names)
            raise ValueError(
                "Raw record must contain exactly the 65 retained features or "
                f"exactly the {len(all_names)} raw features (missing={missing}, "
                f"extra={extra}). Partial/overlapping schemas are rejected."
            )
        values: dict[str, float] = {}
        for name in keys:
            v = self._extract_value(name, record[name])
            if math.isinf(v):
                v = math.nan  # D2: inf -> NaN, matching clean_dataset.py
            values[name] = v
        # Invalid negatives -> NaN (before duplicate verification, matching
        # pipeline order treat_invalid_values -> fit_preprocessing).
        for name in self._negative_names:
            if name in values and values[name] < 0:
                values[name] = math.nan
        # Duplicate-pair verification (78-mode only; pairs absent in 65-mode).
        for kept, removed in self._raw_schema.duplicate_pairs:
            if removed not in values:
                continue
            a, b = values[kept], values[removed]
            if not ((math.isnan(a) and math.isnan(b)) or a == b):
                raise ValueError(
                    f"Duplicate feature mismatch: {kept!r}={a!r} != {removed!r}={b!r}."
                )
        return values

    def _transform_row(self, record) -> np.ndarray:
        values = self._named_values(record)
        x = np.array([values[name] for name in self._schema.features], dtype=np.float64)
        x = np.where(np.isnan(x), self._medians, x)
        x = (x - self._centers) / self._scales
        if not np.isfinite(x).all():
            raise ValueError("Transformed features are non-finite.")
        with np.errstate(over="ignore", invalid="ignore"):
            out = x.astype(np.float32)  # overflow -> inf, caught just below
        if not np.isfinite(out).all():
            raise ValueError("Transformed features overflow float32.")
        return out

    def transform_one(self, record) -> np.ndarray:
        """Transform one named raw record -> float32 ``(num_features,)``.

        ``record`` maps exactly the 78 raw feature names or exactly the
        65 retained names to real numeric values (``None``/NaN = missing;
        ±inf becomes NaN and is then imputed, per approved decision D2).
        """
        return self._transform_row(record)

    def transform_batch(self, records) -> np.ndarray:
        """Transform a bounded sequence of named records -> float32 ``(n, F)``.

        Rows are transformed independently in input order; any invalid
        record aborts the whole batch (no partial output). ``records``
        must be a sized sequence (not a generator) so the row cap is
        checkable before work begins.
        """
        if isinstance(records, (Mapping, str, bytes)) or not isinstance(records, Sequence):
            raise TypeError(
                "transform_batch requires a Sequence of Mapping records; "
                "use transform_one for single/generator-fed records."
            )
        n = len(records)
        if n == 0:
            raise ValueError("Cannot transform an empty batch.")
        if n > self._max_batch_rows:
            raise ValueError(
                f"Batch of {n} records exceeds max_batch_rows={self._max_batch_rows}."
            )
        out = np.empty((n, self._schema.num_features), dtype=np.float32)
        for i, record in enumerate(records):
            out[i] = self._transform_row(record)
        return out


__all__ = [
    "INVALID_NEGATIVE_FEATURES",
    "RawRecordTransformer",
    "load_raw_record_transformer",
]
