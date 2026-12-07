# Copyright (C) 2026 Karol Kędzia
# Licensed under the Business Source License 1.1 (the "License");
# you may not use this file except in compliance with the License.
# See LICENSE.md in the repository root for full terms.
from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Literal

import numpy as np

# ---------------------------------------------------------------------------
# Conformance rules (M1.7) — declarative compliance predicates evaluated at
# build time against a pattern's points table. Predicate language is a safe
# AST: logical compounds (and/or/not) wrapping leaf comparisons (==, !=, <,
# <=, >, >=, in). No eval() — compiled to PyArrow expressions in the
# builder.conformance module.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ConformancePredicate:
    """Predicate AST — logical compound or leaf comparison.

    Logical ops (``and``, ``or``, ``not``) carry ``terms`` (children).
    Comparison ops (``==``, ``!=``, ``<``, ``<=``, ``>``, ``>=``, ``in``)
    carry ``prop`` (column name on the points table) and ``value``
    (RHS literal — list/tuple for ``in``).
    """

    op: Literal["and", "or", "not", "==", "!=", "<", "<=", ">", ">=", "in"]
    terms: list[ConformancePredicate] | None = None
    prop: str | None = None
    value: Any = None


@dataclass(frozen=True)
class ConformanceRule:
    """One conformance rule attached to a Pattern.

    The rule fires when ``violates_when`` evaluates True on an entity row.
    ``severity`` is one of ``low``, ``medium``, ``high``, ``critical``.
    """

    rule_id: str
    severity: Literal["low", "medium", "high", "critical"]
    violates_when: ConformancePredicate
    description: str | None = None


def _predicate_to_dict(pred: ConformancePredicate) -> dict[str, Any]:
    """Serialize a predicate AST to a JSON-safe dict."""
    out: dict[str, Any] = {"op": pred.op}
    if pred.terms is not None:
        out["terms"] = [_predicate_to_dict(t) for t in pred.terms]
    if pred.prop is not None:
        out["prop"] = pred.prop
    if pred.value is not None:
        # tuple → list for JSON round-trip stability
        if isinstance(pred.value, tuple):
            out["value"] = list(pred.value)
        else:
            out["value"] = pred.value
    return out


def _predicate_from_dict(d: dict[str, Any]) -> ConformancePredicate:
    """Parse a predicate AST from a JSON dict."""
    op = d["op"]
    terms_raw = d.get("terms")
    terms = [_predicate_from_dict(t) for t in terms_raw] if terms_raw is not None else None
    return ConformancePredicate(
        op=op,
        terms=terms,
        prop=d.get("prop"),
        value=d.get("value"),
    )


def _rule_to_dict(rule: ConformanceRule) -> dict[str, Any]:
    """Serialize a single rule to JSON-safe dict."""
    out: dict[str, Any] = {
        "rule_id": rule.rule_id,
        "severity": rule.severity,
        "violates_when": _predicate_to_dict(rule.violates_when),
    }
    if rule.description is not None:
        out["description"] = rule.description
    return out


def _rule_from_dict(d: dict[str, Any]) -> ConformanceRule:
    """Parse a single rule from a JSON dict."""
    return ConformanceRule(
        rule_id=d["rule_id"],
        severity=d["severity"],
        violates_when=_predicate_from_dict(d["violates_when"]),
        description=d.get("description"),
    )


def compute_rule_set_hash(rules: list[ConformanceRule]) -> str:
    """Deterministic SHA-256 hex digest of a rule set.

    Order-invariant: sorts rules by ``rule_id`` before hashing so
    ``[r1, r2]`` and ``[r2, r1]`` produce the same digest. Empty rule
    list hashes to the SHA-256 of an empty JSON list.
    """
    sorted_rules = sorted(rules, key=lambda r: r.rule_id)
    payload = json.dumps(
        [_rule_to_dict(r) for r in sorted_rules],
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass
class LayerStorage:
    format: Literal["lance"] = "lance"
    options: dict[str, Any] = field(default_factory=dict)


@dataclass
class StorageConfig:
    points: LayerStorage = field(default_factory=LayerStorage)
    geometry: LayerStorage = field(default_factory=LayerStorage)
    temporal: LayerStorage = field(default_factory=LayerStorage)
    invalidation_log: LayerStorage = field(default_factory=LayerStorage)
    forecast: LayerStorage = field(default_factory=lambda: LayerStorage(format="lance"))


@dataclass
class PartitionConfig:
    mode: Literal["static", "liquid"]
    columns: list[str]
    options: dict[str, Any] = field(default_factory=dict)


@dataclass
class GroupStats:
    """Per-group population statistics for segmented anomaly detection."""

    mu: np.ndarray
    sigma_diag: np.ndarray
    theta: np.ndarray
    population_size: int


@dataclass
class GMMComponent:
    """Single Gaussian mixture component for subpopulation-aware anomaly detection."""

    mu: np.ndarray
    sigma_diag: np.ndarray
    theta: np.ndarray
    population_size: int


@dataclass
class RelationDef:
    line_id: str
    direction: Literal["in", "out", "self"]
    required: bool
    display_name: str | None = None
    interpretation: str | None = None
    # Name the relation was declared with in sphere.yaml (``display_name:``
    # there). Selects the relation (e.g. aggregate's group_by_relation) and
    # labels its dim only when the line repeats in the pattern; the
    # ``display_name`` above is the semantics overlay and always labels.
    role: str | None = None


DERIVED_DIM_PREFIX = "_d_"
"""Line id prefix of a dimension the builder derives from events."""


def relation_dim_labels(relations: Sequence[Any], reserved: Collection[str] = ()) -> list[str]:
    """Dim labels of a pattern's relations: the semantics ``display_name``
    when set, else the declared ``role`` when several relations point at the
    same line (e.g. sender / receiver accounts), else the line id; a derived
    dimension's line id (``_d_<name>``) labels it by its bare name, the name
    ``score_dims`` uses, unless another relation's line id or a ``reserved``
    label (the pattern's other dimensions) is that name."""
    counts: dict[str, int] = {}
    for r in relations:
        counts[r.line_id] = counts.get(r.line_id, 0) + 1
    labels: list[str] = []
    for r in relations:
        role = getattr(r, "role", None)
        if r.display_name:
            labels.append(r.display_name)
        elif role and counts[r.line_id] > 1:
            labels.append(role)
        else:
            labels.append(_bare_dim_name(r.line_id, counts, reserved))
    return labels


def _bare_dim_name(line_id: str, line_ids: Mapping[str, int], reserved: Collection[str]) -> str:
    """A derived dimension line's bare name, or ``line_id`` when it is not
    derived or another dimension already has that name."""
    if line_id.startswith(DERIVED_DIM_PREFIX):
        bare = line_id[len(DERIVED_DIM_PREFIX) :]
        if bare not in line_ids and bare not in reserved:
            return bare
    return line_id


@dataclass
class EventDimDef:
    """Continuous dimension definition parsed from sphere.json."""

    column: str
    edge_max: float
    display_name: str | None = None


@dataclass
class FDRHierarchyLevel:
    """One level of a spatial FDR hierarchy.

    Read by GDSNavigator.π5_attract_anomaly when find_anomalies is called
    with `fdr_resolution` set.
    """

    level: str
    from_dimension: str

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> FDRHierarchyLevel:
        if "level" not in d or "from_dimension" not in d:
            raise ValueError(
                f"FDR hierarchy level requires both 'level' and 'from_dimension', got {d!r}",
            )
        return cls(level=str(d["level"]), from_dimension=str(d["from_dimension"]))


@dataclass
class FDRTemporalLevel:
    """One level of a temporal FDR hierarchy.

    The builder materialises `slice_dimension` at build time when the column
    is not yet present on the geometry table.
    """

    level: str
    slice_dimension: str
    bucket: str = "90d"

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> FDRTemporalLevel:
        if "level" not in d or "slice_dimension" not in d:
            raise ValueError(
                f"FDR temporal level requires both 'level' and 'slice_dimension', got {d!r}",
            )
        return cls(
            level=str(d["level"]),
            slice_dimension=str(d["slice_dimension"]),
            bucket=str(d.get("bucket", "90d")),
        )


@dataclass(frozen=True)
class EdgeDimAggregationsRef:
    from_event_pattern: str
    dims: tuple[str, ...] | None = None
    aggregates_per_dim: dict[str, tuple[str, ...]] | None = None

    def __post_init__(self) -> None:
        # Materialise the all-five canonical default when the constructor
        # was called without an explicit per-dim subset (older sphere.json
        # on disk, direct test construction). One single point of truth
        # for the default — the reader and the model both rely on this
        # rather than each carrying its own back-compat fallback.
        if self.aggregates_per_dim is None and self.dims:
            from hypertopos.engine.edge_features import AGGREGATE_NAMES

            object.__setattr__(
                self,
                "aggregates_per_dim",
                {d: tuple(AGGREGATE_NAMES) for d in self.dims},
            )


@dataclass
class Pattern:
    pattern_id: str
    entity_type: str
    pattern_type: Literal["anchor", "event"]
    relations: list[RelationDef]
    mu: np.ndarray
    sigma_diag: np.ndarray
    theta: np.ndarray
    population_size: int
    computed_at: datetime
    version: int
    status: Literal["prerelease", "production", "deprecated", "orphaned"]
    edge_max: np.ndarray | None = None
    description: str | None = None
    last_calibrated_at: datetime | None = None
    prop_columns: list[str] = field(default_factory=list)
    excluded_properties: list[str] = field(default_factory=list)
    group_stats: dict[str, GroupStats] | None = None
    group_by_property: str | None = None
    dimension_weights: np.ndarray | None = None
    gmm_components: list[GMMComponent] | None = None
    entity_line_id: str | None = None
    event_dimensions: list[EventDimDef] = field(default_factory=list)
    dim_percentiles: dict[str, dict[str, float]] | None = None
    timestamp_col: str | None = None
    dimension_kinds: list[str] | None = None
    edge_dim_aggregations: EdgeDimAggregationsRef | None = None
    fdr_hierarchy: list[FDRHierarchyLevel] = field(default_factory=list)
    fdr_temporal_hierarchy: list[FDRTemporalLevel] = field(default_factory=list)
    conformance_rules: list[ConformanceRule] = field(default_factory=list)
    # Edge-derived per-event dim names emitted on event patterns when
    # ``edge_dimensions:`` is declared in sphere.yaml. Order matches the
    # storage layout: builder concatenates relations → event_dims →
    # edge_dim_names → prop_cols → dim_blocks into the full shape vector.
    # Empty for patterns without edge_dimensions (no behaviour change).
    edge_dim_names: list[str] = field(default_factory=list)
    # Dimension-block labels (``g:<col>`` geo, ``t:<col>`` metric, ``s:pc<k>``
    # semantic), last in the storage layout. Empty without dimension blocks.
    dim_block_names: list[str] = field(default_factory=list)
    # Label-aware per-dim calibration result, populated by the builder when
    # the pattern is listed under ``label_audit.patterns`` in sphere.yaml
    # AND the ``--label-aware-calibration`` build flag is set. Maps a
    # dim_label to an object exposing ``mu_pos``, ``sigma_pos``, ``mu_neg``,
    # ``sigma_neg``, ``direction`` (matches
    # ``engine.calibration_label_aware.DimCalibration``). ``None`` on
    # patterns built without the block — readers and the MCP
    # ``audit_pattern_dims`` tool fall back to raw mu/sigma in that case.
    label_aware_calibration: dict[str, Any] | None = None
    # Positive / negative labelled sample counts captured by
    # ``calibrate_label_aware`` at build time. ``None`` on patterns without
    # label-aware calibration; co-populated with ``label_aware_calibration``.
    label_aware_n_pos: int | None = None
    label_aware_n_neg: int | None = None
    # Percentiles of ``delta_norm_signed`` over the pattern population,
    # computed at build time when label-aware calibration fired. Six keys:
    # ``p1``, ``p5``, ``p50``, ``p95``, ``p99``. ``None`` when label-aware
    # is unavailable. Consumed by the ``signed_tail_concentration``
    # dim_quality warning to detect one-sided extreme tails on the
    # label-discriminating axis.
    signed_percentiles: dict[str, float] | None = None
    # Mean of the per-polygon decomposition of ``delta`` along the Fisher
    # LDA direction (``intrinsic`` = magnitude along the label axis,
    # ``extrinsic`` = orthogonal residual). ``None`` on patterns without
    # label-aware calibration; co-populated with ``label_aware_calibration``.
    intrinsic_displacement_mean: float | None = None
    extrinsic_displacement_mean: float | None = None
    # Calibrated evidence score. ``score_dims`` (non-empty) marks a pattern on
    # the score: the named point-property dimensions of the ``score_delta``
    # geometry column. ``score_axes`` are the axes fitted (order of
    # ``axis_ranks``) and ``reference_epoch`` the epoch of the stored reference
    # under ``_gds_meta/reference/``. All ``None`` on patterns scored by
    # ``delta_norm`` (event, discrete, GMM, no point-property dimension).
    score_dims: tuple[str, ...] | None = None
    # Population percentile of the anomaly boundary: ``is_anomaly`` holds for
    # ``conformal_p <= 1 - anomaly_percentile / 100`` on calibrated patterns.
    anomaly_percentile: float = 95.0
    score_axes: tuple[str, ...] | None = None
    reference_epoch: int | None = None
    # One score reference per ``group_by_property`` group (pooled below the
    # reference size); each row's reference key is in the ``score_group``
    # geometry column (which holds the mixture component index on patterns
    # with ``gmm_n_components``).
    score_per_group: bool = False
    # Time of the last event the temporal windows were built from. The last
    # window usually runs past it and then covers only part of its span.
    # ``None`` on patterns without temporal data and on spheres built before
    # it was recorded.
    temporal_data_end: datetime | None = None

    def delta_dim(self) -> int:
        base = (
            len(self.relations)
            + len(self.event_dimensions)
            + len(self.edge_dim_names)
            + len(self.prop_columns)
        )
        return base + len(self._edge_dim_aggregation_names()) + len(self.dim_block_names)

    @property
    def theta_norm(self) -> float:
        """L2 norm of the anomaly threshold vector."""
        return float(np.linalg.norm(self.theta))

    def _edge_dim_aggregation_names(self) -> list[str]:
        """Human-readable names for edge_dim_aggregations dims, in build order.

        For each source dim in ``edge_dim_aggregations.dims`` (insertion order),
        emits one entry per aggregate the dim selected via
        ``aggregates_per_dim`` — typically a subset of the canonical
        ``AGGREGATE_NAMES`` tuple. Returns an empty list when the pattern has
        no aggregations declared.
        """
        agg = self.edge_dim_aggregations
        if agg is None or not agg.dims:
            return []
        # `aggregates_per_dim` is always populated by `__post_init__`
        # when `dims` is non-empty — single source of truth for the
        # all-five canonical default.
        per_dim = agg.aggregates_per_dim or {}
        names: list[str] = []
        for d in agg.dims:
            for agg_name in per_dim.get(d, ()):
                names.append(f"{d}_{agg_name}")
        return names

    @property
    def dim_labels(self) -> list[str]:
        """Human-readable dimension labels in storage layout order.

        Layout: relations → event_dimensions → edge_dim_names →
        prop_columns → aggregated edge dim names → dimension blocks. The middle
        ``edge_dim_names`` block is populated on event patterns that declared
        ``edge_dimensions:`` in sphere.yaml; empty otherwise.
        """
        rest = [ed.display_name or ed.column for ed in self.event_dimensions]
        rest.extend(self.edge_dim_names)
        rest.extend(self.prop_columns)
        rest.extend(self._edge_dim_aggregation_names())
        rest.extend(self.dim_block_names)
        return relation_dim_labels(self.relations, reserved=set(rest)) + rest

    @property
    def max_hub_score(self) -> float | None:
        """Theoretical maximum hub score (sum of edge_max). None if binary mode."""
        if self.edge_max is None:
            return None
        return sum(float(v) for v in self.edge_max)

    @property
    def is_continuous(self) -> bool:
        """True if pattern uses continuous edge encoding (edge_max is set)."""
        return self.edge_max is not None

    def effective_sample_size(self, sample_pct: float) -> int:
        """Convert sample_pct to absolute sample_size based on population_size."""
        return max(1, int(self.population_size * sample_pct))

    def dim_index(self, dim_name: str) -> int:
        """Resolve dimension name to delta vector index.

        Searches in storage-layout order: relations (line_id, display_name),
        event dimensions (column, display_name), edge_dim_names emitted by
        ``edge_dimensions:``, prop_columns, then aggregated edge dim labels
        (``{dim}_{aggregate}``) emitted by ``edge_dim_aggregations``. Offsets
        match the builder concatenation order in
        ``_compute_population_stats``. Raises ValueError if dim_name is not
        found.
        """
        k = len(self.relations)
        for i, rel in enumerate(self.relations):
            if dim_name in (rel.line_id, rel.display_name, rel.role):
                return i
        k2 = k + len(self.event_dimensions)
        for j, ed in enumerate(self.event_dimensions):
            if ed.column == dim_name or (ed.display_name and ed.display_name == dim_name):
                return k + j
        k_edge = k2 + len(self.edge_dim_names)
        for j, ed_name in enumerate(self.edge_dim_names):
            if ed_name == dim_name:
                return k2 + j
        for j, prop in enumerate(self.prop_columns):
            if prop == dim_name:
                return k_edge + j
        k3 = k_edge + len(self.prop_columns)
        for j, agg_label in enumerate(self._edge_dim_aggregation_names()):
            if agg_label == dim_name:
                return k3 + j
        for i, rel in enumerate(self.relations):
            if rel.line_id == DERIVED_DIM_PREFIX + dim_name:
                return i
        available = (
            [
                rel.line_id + (f" ({rel.display_name})" if rel.display_name else "")
                for rel in self.relations
            ]
            + [
                ed.column + (f" ({ed.display_name})" if ed.display_name else "")
                for ed in self.event_dimensions
            ]
            + self.edge_dim_names
            + self.prop_columns
            + self._edge_dim_aggregation_names()
        )
        raise ValueError(
            f"Dimension '{dim_name}' not found in pattern relations. Available: {available}"
        )


@dataclass
class ColumnSchema:
    name: str
    type: str


@dataclass
class Line:
    line_id: str
    entity_type: str
    line_role: Literal["anchor", "event"]
    pattern_id: str
    partitioning: PartitionConfig
    versions: list[int]
    description: str | None = None
    columns: list[ColumnSchema] | None = None
    fts_columns: list[str] | str | None = None
    source_id: str | None = None

    def current_version(self) -> int:
        return max(self.versions)

    def has_fts(self) -> bool:
        """Return True if this line has any FTS columns configured."""
        if self.fts_columns is None:
            return self.line_role != "event"
        if self.fts_columns == "all":
            return True
        if isinstance(self.fts_columns, list):
            return len(self.fts_columns) > 0
        return False


@dataclass
class CuttingPlane:
    """Hyperplane in delta-space defining segment membership geometrically.

    w·delta >= b → entity is "in segment".
    """

    normal: list[float]  # w — one weight per delta dimension
    bias: float  # b — threshold

    def signed_distance(self, delta: np.ndarray) -> float:
        w = np.array(self.normal, dtype=np.float32)
        norm_w = float(np.linalg.norm(w))
        if norm_w == 0.0:
            raise ValueError(
                "CuttingPlane normal vector has zero norm — cannot compute signed distance"
            )
        return float((np.dot(w, delta) - self.bias) / norm_w)

    def signed_distances_batch(self, deltas: np.ndarray) -> np.ndarray:
        """Vectorized signed distance for a (n, d) delta matrix. Returns shape (n,)."""
        w = np.array(self.normal, dtype=np.float32)
        norm_w = float(np.linalg.norm(w))
        if norm_w == 0.0:
            raise ValueError(
                "CuttingPlane normal vector has zero norm — cannot compute signed distance"
            )
        return (deltas @ w - self.bias) / norm_w

    def contains(self, delta: np.ndarray) -> bool:
        w = np.array(self.normal, dtype=np.float32)
        return float(np.dot(w, delta)) >= self.bias


@dataclass
class AliasFilter:
    include_relations: list[str]
    edge_conditions: dict[str, Any] = field(default_factory=dict)
    cutting_plane: CuttingPlane | None = None


@dataclass
class DerivedPattern:
    mu: np.ndarray
    sigma_diag: np.ndarray
    theta: np.ndarray
    population_size: int
    computed_at: datetime


@dataclass
class Alias:
    alias_id: str
    base_pattern_id: str
    filter: AliasFilter
    derived_pattern: DerivedPattern
    version: int
    status: Literal["prerelease", "production", "deprecated", "orphaned"]


@dataclass
class Sphere:
    sphere_id: str
    name: str
    base_path: str
    lines: dict[str, Line] = field(default_factory=dict)
    patterns: dict[str, Pattern] = field(default_factory=dict)
    aliases: dict[str, Alias] = field(default_factory=dict)
    storage: StorageConfig = field(default_factory=StorageConfig)
    description: str | None = None
    # Top-level label_audit block from sphere.json (format 3.1+). Holds
    # the pattern selection and label column for label-aware calibration.
    # ``None`` when the sphere was built without one — readers treat this
    # as "no label-aware calibration available".
    label_audit: dict[str, Any] | None = None
    reverse_index: dict[str, list[str]] = field(init=False, default_factory=dict)

    def __post_init__(self) -> None:
        idx: dict[str, list[str]] = defaultdict(list)
        for pattern in self.patterns.values():
            for rel in pattern.relations:
                idx[rel.line_id].append(pattern.pattern_id)
        self.reverse_index = dict(idx)

        # Build source_id → [line_ids] index for sibling discovery
        # Skip derived dimension lines (_d_*) — each has unique source_id
        self._source_groups: dict[str, list[str]] = defaultdict(list)
        for lid, line in self.lines.items():
            if line.source_id and not lid.startswith("_d_"):
                self._source_groups[line.source_id].append(lid)

    def sibling_lines(self, line_id: str) -> list[str]:
        """Return line_ids sharing the same source_id (excluding self)."""
        line = self.lines.get(line_id)
        if not line or not line.source_id:
            return []
        return [lid for lid in self._source_groups[line.source_id] if lid != line_id]

    def entity_line(self, pattern_id: str) -> str | None:
        """Return the line_id of the anchor line for the given pattern, or None if not found."""
        pat = self.patterns.get(pattern_id)
        if pat and pat.entity_line_id:
            return pat.entity_line_id
        # Fallback for spheres without entity_line_id on pattern
        for line_id, line in self.lines.items():
            if line.pattern_id == pattern_id and line.line_role == "anchor":
                return line_id
        return None

    def event_line(self, pattern_id: str) -> str | None:
        """Return the line_id of the event-role line for this pattern, or None if not found."""
        pat = self.patterns.get(pattern_id)
        if pat and pat.entity_line_id:
            return pat.entity_line_id
        # Fallback for spheres without entity_line_id on pattern
        for line_id, line in self.lines.items():
            if line.pattern_id == pattern_id and line.line_role == "event":
                return line_id
        return None


@dataclass(frozen=True)
class CalibrationFit:
    """Frozen snapshot of a pattern's statistical fit at one calibration epoch.

    Captures everything that changes when a pattern is re-fitted on the same
    schema: population statistics (mu/sigma/theta), dimension metadata that
    depends on the fit (kinds, weights, percentiles), and segmented variants
    (group_stats, gmm_components). Structural definition (relations,
    event_dimensions, prop_columns) lives in the parent Pattern and is not
    duplicated here. Schema change invalidates and discards all prior
    CalibrationFit entries for a pattern.
    """

    pattern_id: str
    calibration_epoch: int
    schema_version: int
    schema_hash: str
    mu: np.ndarray
    sigma_diag: np.ndarray
    theta: np.ndarray
    population_size: int
    dimension_weights: np.ndarray | None
    dimension_kinds: list[str] | None
    dim_percentiles: dict[str, dict[str, float]] | None
    # Segmented variants are stored JSON-ready (plain dicts), exactly as
    # serialized into the calibration history.
    group_stats: dict[str, dict[str, Any]] | None
    gmm_components: list[dict[str, Any]] | None
    edge_max: np.ndarray | None
    computed_at: datetime
    last_calibrated_at: datetime
    edge_dim_thresholds: dict[str, float] | None = None
    theta_sensitivity: dict[str, dict[str, float | None]] | None = None


@dataclass(frozen=True)
class DimensionDrift:
    """Per-dimension drift between two calibration epochs of the same pattern.

    `mu_delta_normalized` is `(mu_to - mu_from) / sigma_from` — the z-score
    of the centroid shift. For dimensions with `sigma_from == 0`
    (degenerate), the normalization falls back to raw `mu_delta`.
    """

    dim_index: int
    dim_kind: str | None
    mu_from: float
    mu_to: float
    mu_delta: float
    mu_delta_normalized: float
    sigma_from: float
    sigma_to: float
    sigma_delta: float
    theta_from: float
    theta_to: float
    theta_delta: float


@dataclass(frozen=True)
class CalibrationDriftReport:
    """Drift report between two calibration epochs of one pattern.

    `overall_drift_rms` is `||mu_delta_normalized||_2 / sqrt(D)` — RMS drift
    per dimension in σ units, comparable across patterns of different
    dimensionality. `top_drifted` is sorted by `|mu_delta_normalized|` desc.
    `per_dimension` is populated only when the caller passes verbose=True.
    """

    pattern_id: str
    v_from: int
    v_to: int
    schema_hash: str
    population_size_from: int
    population_size_to: int
    overall_drift_rms: float
    top_drifted: list[DimensionDrift]
    per_dimension: list[DimensionDrift] | None
    edge_dim_threshold_drift: dict[str, dict[str, float]] | None = None


@dataclass(frozen=True)
class BranchDiffReport:
    """How one pattern differs between two sphere refs (main or a branch).

    Counts are per entity (one row per ``primary_key``). An entity is
    anomalous on a side by the rule ``anomaly_summary`` and ``find_anomalies``
    count by: its ``delta_norm`` reaches that side's global θ, or, on a
    calibrated pattern, its stored ``is_anomaly`` (the score is then
    ``anomaly_score`` and the threshold the lowest flagged score).
    Among entities present on both sides, ``flipped_in`` counts those
    anomalous in ``to_ref`` but not in ``from_ref``; ``flipped_out`` the
    reverse. ``jaccard`` compares the two anomaly sets (1.0 when both are
    empty). ``top_movers`` lists the entities that moved most: by the change
    of evidence bits (``-log2 conformal_p``) on a calibrated pattern (rows
    then also carry ``anomaly_score_from/to`` and ``evidence_change``), by
    relative ``delta_norm`` change otherwise; ``flipped_in_top`` /
    ``flipped_out_top`` list the flipped entities furthest past the threshold
    on the side where they are anomalous, each with a ``cause``:
    ``"threshold"`` (the threshold moved past its unchanged score),
    ``"score"`` (its score crossed the unchanged threshold) or ``"both"``.
    ``theta_from`` / ``theta_to`` are the two thresholds (the global θ norm,
    or the lowest flagged score on a calibrated pattern; None on a pattern
    with a reference per group, whose boundary is per group). ``only_in_*`` count
    keys present on one side only.
    ``calibration_drift`` compares the two current fits (None when their
    schemas differ). ``recipe`` is the
    recipe log of ``to_ref`` (empty for main).
    """

    pattern_id: str
    from_ref: str
    to_ref: str
    n_from: int
    n_to: int
    theta_from: float | None
    theta_to: float | None
    anomalies_from: int
    anomalies_to: int
    flipped_in: int
    flipped_out: int
    jaccard: float
    top_movers: list[dict[str, Any]]
    flipped_in_top: list[dict[str, Any]]
    flipped_out_top: list[dict[str, Any]]
    only_in_from: int
    only_in_to: int
    calibration_drift: CalibrationDriftReport | None
    recipe: list[dict[str, Any]]


@dataclass(frozen=True)
class ThetaSensitivityReport:
    """Calibration-quality diagnostic for one pattern at one epoch.

    Surfaces the populated `theta_sensitivity` field on `CalibrationFit`
    plus its derived structure (stable band + cliffs). `pattern_id`,
    `calibration_epoch`, and `population_size` carry the identity of
    the underlying calibration so agents can correlate the diagnostic
    with the pattern's other fields.

    `theta_sensitivity` mirrors the dict on `CalibrationFit`. Each
    `p<percentile>` entry has `theta_mean`, `theta_std`,
    `anomaly_count_mean`, `anomaly_count_std`, `anomaly_rate`. The
    `theta_std` / `anomaly_count_std` fields are None when the field
    was populated via the cheap build-time path (default): no bootstrap
    ran, so the spread was never computed.

    `stable_band` and `cliffs` are derived from
    `theta_sensitivity` by `derive_stable_band_and_cliffs` using
    `theta_mean` ratios (NOT anomaly_count ratios — those are
    mechanically determined by percentile arithmetic and carry no
    distribution shape signal). Within the band the threshold scales
    smoothly with percentile choice; across a cliff the threshold
    jumps by 50 % or more, signalling a heavy-tail region.
    """

    pattern_id: str
    calibration_epoch: int
    population_size: int
    theta_sensitivity: dict[str, dict[str, float | None]]
    stable_band: dict[str, object]
    cliffs: list[dict[str, object]]
    n_cliffs: int
    stable_band_length: int


@dataclass(frozen=True)
class DimensionDecomposition:
    """Per-dimension intrinsic vs extrinsic split for one entity drift.

    `total` = `delta_b - delta_a` per-dim z-score change.
    `intrinsic` = `(shape_b - shape_a) / sigma_v1[i]` — entity's own structural change
    measured under the earlier-epoch sigma.
    `extrinsic` = `total - intrinsic` — residual attributable to population recalibration.
    `intrinsic_fraction` = `intrinsic^2 / (intrinsic^2 + extrinsic^2)`, bounded [0, 1].
    Falls back to 0.0 when total is exactly zero (no change either component).
    """

    dim_index: int
    dim_kind: str | None
    dim_label: str | None
    total: float
    intrinsic: float
    extrinsic: float
    intrinsic_fraction: float


@dataclass(frozen=True)
class IntrinsicExtrinsicReport:
    """M3 decomposition report for a single entity drift between two epochs.

    `intrinsic_displacement` = `||intrinsic||_2` (entity-driven L2 magnitude).
    `extrinsic_displacement` = `||extrinsic||_2` (population-driven L2 magnitude).
    `total_displacement` = `||total||_2`.
    `intrinsic_fraction` = `||intrinsic||^2 / (||intrinsic||^2 + ||extrinsic||^2)`,
    bounded [0, 1] — what proportion of the squared change is entity-caused.
    `top_dimensions` is sorted by `|total|` desc.
    `per_dimension` is populated only when the caller passes `verbose=True`.
    """

    pattern_id: str
    entity_key: str
    v_from: int
    v_to: int
    schema_hash: str
    timestamp_from: datetime
    timestamp_to: datetime
    intrinsic_displacement: float
    extrinsic_displacement: float
    total_displacement: float
    intrinsic_fraction: float
    top_dimensions: list[DimensionDecomposition]
    per_dimension: list[DimensionDecomposition] | None


@dataclass(frozen=True)
class DimensionContribution:
    """Per-dimension breakdown of one entity's (or group's) influence on the
    coordinate system.

    Hidden-influencer matrix. See
    `engine.geometry._compute_leave_one_out_impact` for math.
    """

    dim_index: int
    dim_kind: str | None
    dim_label: str | None
    mu_shift: float
    sigma_shift: float
    contribution: float


@dataclass(frozen=True)
class InfluenceEntry:
    """Per-entity influence record returned by find_calibration_influencers.

    ``cluster_size`` and ``cluster_centroid_distance`` are populated only in
    auto-discovery mode and identify the cluster the entity represents and
    the entity's distance to its cluster centroid in delta-space.
    """

    entity_key: str
    mu_impact: float
    sigma_impact: float
    total_impact: float
    delta_norm: float
    classification: str
    top_dim_contributions: list[DimensionContribution]
    cascading_flip_count: int | None = None
    cluster_size: int | None = None
    cluster_centroid_distance: float | None = None


@dataclass(frozen=True)
class InfluenceReport:
    """Aggregate report from find_calibration_influencers.

    ``auto_discovered`` is True when the report was produced by the
    auto-discovery branch (k-means on the population followed by
    leave-one-out ranking on the cluster representatives).
    """

    pattern_id: str
    pattern_version: int
    population_size: int
    high_threshold_pct: float
    total_impact_threshold: float
    theta_norm: float
    classify_filter: str
    cell_counts: dict[str, int]
    entries: list[InfluenceEntry]
    auto_discovered: bool = False


@dataclass(frozen=True)
class InfluencerHistoryEntry:
    """One epoch's recorded μ-impact for a known influencer."""

    epoch: int
    calibrated_at: str
    mu_impact: float
    delta_norm_impact: float


@dataclass(frozen=True)
class InfluencerHistoryReport:
    """Per-epoch μ-impact history for a known influencer.

    ``history`` is empty when no impact has yet been recorded for
    ``primary_key`` in ``pattern_id``; consult ``hint`` for guidance on how
    to populate the cache.
    """

    primary_key: str
    pattern_id: str
    history: list[InfluencerHistoryEntry]
    n_epochs: int
    elapsed_ms: float
    hint: str | None = None


@dataclass(frozen=True)
class GroupInfluenceReport:
    """Per-group influence record from find_group_influence (caller-supplied form)."""

    pattern_id: str
    pattern_version: int
    group_index: int
    member_count: int
    members: list[str]
    mu_impact_set: float
    sigma_impact_set: float
    total_impact_set: float
    sum_individual_impacts: float
    reinforcing_factor: float
    top_dim_contributions: list[DimensionContribution]


@dataclass(frozen=True)
class DimPairLeadLag:
    """One (dim_a, dim_b) cross-pattern lead-lag entry from find_lead_lag.

    `lag` is the peak lag in epochs (positive: dim_a in pattern A leads
    dim_b in pattern B). `correlation` is the Pearson correlation of the
    differenced centroid coordinate series at that lag. `q_value` is BH
    or Storey-adjusted across all D_A * D_B pairs at the same `fdr_alpha`;
    `is_significant` is `q_value < fdr_alpha`.
    """

    dim_index_a: int
    dim_index_b: int
    dim_label_a: str | None
    dim_label_b: str | None
    lag: int
    correlation: float
    p_value: float
    q_value: float
    is_significant: bool


@dataclass(frozen=True)
class LeadLagReport:
    """Cross-pattern lead-lag report.

    Three answer levels live in one report:
      1. Headline (population, scalar): `lag`, `correlation` from differenced
         centroid drift series of P_A vs P_B.
      2. Per-dim drill-down: `top_dim_pairs` (top 10 by ascending q_value);
         full matrix in `per_dim_pairs` when verbose=True.
      3. Per-entity drill-down: when `entity_key` is given, the population
         centroid is replaced by that entity's own delta trajectory.

    Significance: peak Bonferroni-adjusted threshold (`max_corr_threshold`)
    for the population peak; BH or Storey FDR across D_A * D_B for per-dim.
    `bartlett_ci_95` reports the unadjusted single-test 95% CI for
    transparency; `is_significant` uses `max_corr_threshold` (peak-adjusted).
    """

    pattern_a: str
    pattern_b: str
    entity_key: str | None
    n_epochs_used: int
    n_dropped_a: int
    n_dropped_b: int
    cohort_size: int
    cohort_dropped: int | None
    timestamp_from: datetime
    timestamp_to: datetime
    schema_hash_a: str
    schema_hash_b: str
    lag: int
    correlation: float
    centroid_drift_series_a: list[float]
    centroid_drift_series_b: list[float]
    lag_volatility: int
    correlation_volatility: float
    volatility_series_a: list[float]
    volatility_series_b: list[float]
    agreement: str
    bartlett_ci_95: float
    max_corr_threshold: float
    is_significant: bool
    fdr_alpha: float
    fdr_method: str
    n_dim_pairs: int
    n_significant_pairs: int
    top_dim_pairs: list[DimPairLeadLag]
    per_dim_pairs: list[DimPairLeadLag] | None
    reliability: str
    max_lag: int
    correlation_by_lag: list[float]
    coverage_warning: bool
    degenerate_signal: bool


@dataclass(frozen=True)
class HopPredicate:
    """Per-hop constraints for the declarative motif API.

    Used by ``GDSNavigator.find_motif_by_hops`` to describe a custom motif
    as a list of per-hop predicates instead of a closed-vocabulary
    ``motif_type``. Supports ``amount_min`` / ``amount_max`` /
    ``time_delta_max_hours`` / ``amount_ratio_to_prev`` / ``direction`` /
    ``edge_dim_predicates`` / ``require_anomalous_entity``.
    """

    amount_min: float | None = None
    amount_max: float | None = None
    time_delta_max_hours: float | None = None
    direction: Literal["forward", "reverse", "any"] = "forward"
    # ``edge_dim_predicates`` maps a dim name (e.g. ``pair_edge_count``) to
    # a (operator, value) tuple. Operators: ``"<"``, ``"<="``, ``">"``,
    # ``">="``, ``"=="``. Dim names must exist in the event pattern's
    # edge_features sidecar (declared via the ``edge_dimensions:`` YAML).
    edge_dim_predicates: dict[str, tuple[str, float]] = field(
        default_factory=dict,
    )
    # ``amount_ratio_to_prev``: when set on hop i ≥ 1, rejects a candidate
    # edge unless ``current_amount / prev_hop_amount ≤ ratio``. Bounds
    # (0, 1] enforced at validation; hops[0] must leave None (no prev).
    # Edges where either amount is ≤ 0 are silently skipped (matches
    # existing find_motif_structuring convention). Decreasing-chain
    # semantic for structuring / layering enumeration without baking
    # absolute thresholds.
    amount_ratio_to_prev: float | None = None
    # ``require_anomalous_entity``: when True on hop i, the destination
    # entity (``nodes[i+1]`` of the resulting motif) must satisfy
    # ``is_anomaly=True`` in the resolved anchor companion pattern's
    # geometry. Filter applied at navigator level after BFS, before
    # scoring. Multiple hops may set this independently; constraints
    # AND across hops. Seed (``nodes[0]``) is never checked — pre-filter
    # ``seed_keys`` upfront when needed. ``max_results`` applies AFTER
    # the filter.
    require_anomalous_entity: bool = False
