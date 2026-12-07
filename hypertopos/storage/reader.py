# Copyright (C) 2026 Karol Kędzia
# Licensed under the Business Source License 1.1 (the "License");
# you may not use this file except in compliance with the License.
# See LICENSE.md in the repository root for full terms.
from __future__ import annotations

import itertools
import json
import warnings
import weakref
from collections import OrderedDict
from collections.abc import Callable, Iterable, Iterator
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from hypertopos.model.sphere import (  # noqa: E402
    Alias,
    AliasFilter,
    ColumnSchema,
    CuttingPlane,
    DerivedPattern,
    EventDimDef,
    GMMComponent,
    GroupStats,
    LayerStorage,
    Line,
    PartitionConfig,
    Pattern,
    RelationDef,
    Sphere,
    StorageConfig,
)
from hypertopos.storage import _lance_branches
from hypertopos.storage._lance_branches import Pin
from hypertopos.storage._lance_session import open_dataset
from hypertopos.storage.calibration_history import (
    CalibrationNotFoundError,
    _compute_schema_hash_from_pattern_node,
    _opt_array,
    _parse_dt,
    deserialize_fit,
    history_dir,
)
from hypertopos.storage.calibration_history import (
    list_calibration_versions as _list_versions_on_disk,
)
from hypertopos.storage.exceptions import GDSStorageError, GDSVersionError

if TYPE_CHECKING:
    from lance import LanceDataset

    from hypertopos.engine.calibration import CalibrationTracker
    from hypertopos.engine.robust import GroupedReference, Reference
    from hypertopos.model.sphere import CalibrationFit

_RECOVERABLE_READ_ERRORS = (
    OSError,
    ValueError,
    IndexError,
    KeyError,
    pa.ArrowInvalid,
    pa.ArrowTypeError,
)

_SEMANTICS_LIMITS: dict[str, int] = {
    "description": 200,
    "display_name": 60,
    "interpretation": 200,
}

# Maximum number of (pattern_id, version, primary_key) → row_id entries to cache.
_ROW_ID_CACHE_MAXSIZE = 2000

# Row threshold above which callers should prefer batched read paths to
# avoid loading the full dataset into memory in a single allocation.
BATCH_SCAN_THRESHOLD = 10_000_000  # rows; use batched path above this

# Target Lance scanner batch size in BYTES — replaces the prior row-count
# heuristic (65_536 rows) per Lance #6428 byte-batching. Wider-dim patterns
# (e.g. 60-dim AML account_pattern with prop columns) and narrow-dim patterns
# (e.g. 5-dim chain anchor pattern) used to share the same row count, an
# order-of-magnitude difference in actual memory pressure. With bytes, both
# converge to a stable ~16 MB working set per batch.
_BATCH_SIZE_BYTES = 16 * 1024 * 1024

# Process-wide source of GDSReader.snapshot_id values (unique per snapshot).
_SNAPSHOT_IDS = itertools.count(1)


def _iso_to_epoch_us(value: str) -> int:
    """Microseconds since the epoch for an ISO timestamp; no offset means UTC."""
    dt = datetime.fromisoformat(value)
    dt = dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)
    return int(dt.timestamp() * 1_000_000)


class GDSReader:
    def __init__(self, base_path: str, branch: str | None = None) -> None:
        # A branch reader resolves the path: Lance ref lookups fail on a
        # Windows 8.3 short spelling.
        self._base = Path(base_path).resolve() if branch else Path(base_path)
        self.branch = branch
        # Root of the metadata this reader reads: the sphere, or the branch
        # directory, which holds the branch's own ``_gds_meta`` copy.
        self.meta_root = _lance_branches.overlay_dir(self._base, branch) if branch else self._base
        self._storage_config: StorageConfig | None = None
        self._points_cache: dict[tuple[str, int], pa.Table] = {}
        self._lance_dataset_cache: dict[str, Any] = {}
        # Lance version pinned at session open time for MVCC isolation.
        # Key: pattern_id (geometry), "temporal:<pattern_id>", "edges:<pattern_id>"
        # and, on a branch, the other dataset keys of the branch inventory.
        # Value: the version captured when the session opened; on a branch the
        # branched datasets carry (branch, version).
        self._pinned_lance_versions: dict[str, Pin] = {}
        # LRU row-ID cache — maps (pattern_id, version, primary_key) to
        # the Lance row ID, enabling O(1) ds.take() on repeated reads of the
        # same entity.  Bypassed when MVCC pinning is active (pinned version row
        # IDs may not match row IDs in the current snapshot).
        self._row_id_cache: OrderedDict[tuple[str, int, str], int] = OrderedDict()
        # Tracks which points Lance datasets already have a BTREE index on primary_key.
        # Used by read_points_batch to lazily build the index on pre-existing spheres.
        self._points_btree_built: set[str] = set()
        # Cached points Lance dataset handles, keyed by (line_id, version).
        # read_points_batch reuses the open handle across calls instead of
        # re-opening per call — re-opening reloads the scalar-index pages cold.
        self._points_dataset_cache: dict[tuple[str, int], Any] = {}
        # Handle-cache hit/miss counters (hypertopos-owned, not a Lance metric):
        # a hit is a reused open handle, a miss is a fresh open. Surfaced via
        # get_session_stats so an agent can see whether warm reads are reusing
        # the dataset handle.
        self._points_cache_hits = 0
        self._points_cache_misses = 0
        self._adjacency_cache: dict[str, Any] = {}
        # Metadata files captured with the pinned Lance versions by
        # take_snapshot() ({relative path: text}); None means "no snapshot,
        # read the files live".
        self._meta_files: dict[str, str] | None = None
        self._snapshot_at: datetime | None = None
        # Changes on every snapshot; caches built from one snapshot key on it.
        self.snapshot_id = 0
        self._repin_listeners: list[weakref.WeakMethod[Callable[[], None]]] = []

    def get_adjacency(self, pattern_id: str) -> Any:
        if not hasattr(self, "_adjacency_cache"):
            self._adjacency_cache = {}
        if pattern_id not in self._adjacency_cache:
            from hypertopos.engine.adjacency import AdjacencyIndex

            sorted_tables = self._read_sorted_adjacency(pattern_id)
            if sorted_tables is not None:
                adjacency = AdjacencyIndex.from_sorted(*sorted_tables)
            else:
                adjacency = AdjacencyIndex.from_lance(self, pattern_id)
            self._adjacency_cache[pattern_id] = adjacency
        return self._adjacency_cache[pattern_id]

    def _read_sorted_adjacency(self, pattern_id: str) -> tuple[pa.Table, ...] | None:
        """The key-sorted edge copies and node stats a build writes, or None.

        None when any of them is missing (a sphere built before they existed),
        not pinned with a snapshot, or made from another version of the edge
        table than the one read (after ``append_edges``, a failed rewrite, or
        a rewrite by a writer that does not write them): the adjacency is then
        built from the edge table at its pinned version.
        """
        from hypertopos.storage._schemas import SORTED_ADJACENCY_SOURCE_KEY

        edges_dir = self._base / "edges" / pattern_id
        paths = {
            f"edges_{name}:{pattern_id}": edges_dir / f"{name}.lance"
            for name in ("by_from", "by_to", "nodes")
        }
        if not all(path.exists() for path in paths.values()):
            return None
        if self._pinned_lance_versions and not all(
            key in self._pinned_lance_versions for key in paths
        ):
            return None
        edges_version = str(self._open(f"edges:{pattern_id}", edges_dir / "data.lance").version)
        datasets = [self._open(key, path) for key, path in paths.items()]
        stamp = SORTED_ADJACENCY_SOURCE_KEY.encode()
        if any(
            (ds.schema.metadata or {}).get(stamp, b"").decode() != edges_version for ds in datasets
        ):
            return None
        return tuple(ds.to_table() for ds in datasets)

    def sphere_json_text(self) -> str:
        """sphere.json as captured by the session snapshot, or read live without one."""
        if self._meta_files is not None:
            return self._meta_files["sphere.json"]
        return (self.meta_root / "_gds_meta" / "sphere.json").read_text(encoding="utf-8")

    def meta_file_text(self, rel: str) -> str | None:
        """A ``_gds_meta`` file as of the snapshot (None when it did not exist).

        Without a snapshot the file is read live.
        """
        if self._meta_files is not None:
            return self._meta_files.get(rel)
        path = self.meta_root / "_gds_meta" / rel
        return path.read_text(encoding="utf-8") if path.exists() else None

    def read_meta_files(self) -> dict[str, str]:
        """Current text of every metadata file a session pins.

        sphere.json, semantics.json, and the per-pattern geometry-stats and
        calibration-tracker files.
        """
        meta = self.meta_root / "_gds_meta"
        files = {"sphere.json": (meta / "sphere.json").read_text(encoding="utf-8")}
        candidates = [meta / "semantics.json"]
        for sub in ("geometry_stats", "calibration"):
            if (meta / sub).is_dir():
                candidates.extend(sorted((meta / sub).glob("*.json")))
        for path in candidates:
            with suppress(FileNotFoundError):
                files[path.relative_to(meta).as_posix()] = path.read_text(encoding="utf-8")
        return files

    def _open(
        self, key: str | None, path: Path | str, *, version: Pin | None = None
    ) -> LanceDataset:
        """Open a Lance dataset at the version this reader reads.

        ``version`` when given, else the session pin for ``key`` (``pid``,
        ``temporal:<pid>``, ``edges:<pid>``); ``key=None`` derives the key from
        the path, and a dataset without a pin reads the latest version. The
        single place where GDSReader opens Lance datasets.
        """
        ds = open_dataset(str(path))
        if key is None and (self.branch or self._pinned_lance_versions):
            key = self._branch_key(path)
        pin = version if version is not None else self._pinned_lance_versions.get(key or "")
        if pin is not None and pin != ds.latest_version:
            ds = ds.checkout_version(pin)
        return ds

    def dataset(self, path: Path | str, key: str | None = None) -> LanceDataset:
        """A Lance dataset as this reader reads it, for callers outside the reader.

        ``key`` selects the session pin (see ``_open``); with ``None`` the pin
        is looked up by the dataset's path.
        """
        return self._open(key, path)

    def add_repin_listener(self, callback: Callable[[], None]) -> None:
        """Call the bound method ``callback`` after every re-pin (held weakly)."""
        self._repin_listeners.append(weakref.WeakMethod(callback))

    def _branch_key(self, path: Path | str) -> str | None:
        try:
            rel = Path(path).relative_to(self._base).as_posix()
        except ValueError:
            try:
                rel = Path(path).resolve().relative_to(self._base.resolve()).as_posix()
            except ValueError:
                return None
        return _lance_branches._key_for(rel)

    def _branch_versions(self) -> dict[str, Pin]:
        """Pins of a branch reader: (branch, latest on the branch) for the
        datasets with a Lance branch, the recorded parent version for the rest.
        """
        assert self.branch is not None
        info = _lance_branches.read_branch_json(self._base, self.branch)
        parent = info["parent"]["lance_versions"]
        inventory = _lance_branches.dataset_inventory(self._base)
        versions: dict[str, Pin] = {}
        for key, mechanism in info["datasets"].items():
            if mechanism != _lance_branches.LANCE_BRANCH:
                versions[key] = int(parent[key])
                continue
            path = inventory.get(key)
            try:
                if path is None:
                    raise FileNotFoundError(key)
                ds = open_dataset(str(path)).checkout_version((self.branch, None))
            except Exception as exc:
                raise GDSStorageError(
                    f"branch {self.branch!r} is incomplete: dataset {key!r} has no Lance "
                    f"branch {self.branch!r}; delete it with delete_branch({self.branch!r})"
                ) from exc
            versions[key] = (self.branch, ds.version)
        return versions

    def latest_lance_versions(self, pattern_ids: Iterable[str]) -> dict[str, Pin]:
        """Latest Lance version of each existing dataset a session pins per pattern.

        Geometry, temporal and edge datasets (keys ``pattern_id``,
        ``temporal:<pattern_id>``, ``edges:<pattern_id>``) and the derived
        ones: population forecast, edge features, trajectory index, temporal
        centroids and contagion statistics (keys as ``dataset_inventory``).
        A branch reader returns its branch pins instead (see ``_branch_versions``).
        """
        if self.branch:
            return self._branch_versions()
        versions: dict[str, Pin] = {}
        for pattern_id in pattern_ids:
            for rel in (
                f"geometry/{pattern_id}/data.lance",
                f"temporal/{pattern_id}/data.lance",
                f"edges/{pattern_id}/data.lance",
                f"edges/{pattern_id}/by_from.lance",
                f"edges/{pattern_id}/by_to.lance",
                f"edges/{pattern_id}/nodes.lance",
                f"forecast/population/{pattern_id}/data.lance",
                f"_gds_meta/edge_features/{pattern_id}/data.lance",
                f"_gds_meta/trajectory/{pattern_id}.lance",
                f"_gds_meta/temporal_centroids/{pattern_id}.lance",
                f"_gds_meta/contagion_stats/{pattern_id}.lance",
            ):
                path = self._base / rel
                key = _lance_branches._key_for(rel)
                if key is not None and path.exists():
                    with suppress(Exception):
                        versions[key] = open_dataset(str(path)).latest_version
        return versions

    def take_snapshot(self, max_attempts: int = 3) -> None:
        """Pin sphere.json together with the latest Lance versions.

        Reads the versions, the sphere.json text and the versions again; a
        writer that commits in between makes the two reads differ and the
        snapshot is retaken. Writers commit Lance data before replacing
        sphere.json, so a matching pair is consistent except for the few
        milliseconds between a writer's Lance commit and its sphere.json write.
        """
        files_before = self.read_meta_files()
        for _ in range(max_attempts):
            pattern_ids = list(json.loads(files_before["sphere.json"]).get("patterns", {}))
            before = self.latest_lance_versions(pattern_ids)
            files = self.read_meta_files()
            after = self.latest_lance_versions(pattern_ids)
            if before == after and files == files_before:
                self._pinned_lance_versions = after
                self._meta_files = files
                self._snapshot_at = datetime.now(UTC)
                self.snapshot_id = next(_SNAPSHOT_IDS)
                return
            files_before = files
        raise GDSStorageError(
            "sphere is being written by another process; retry opening the session"
        )

    def _repin(self) -> None:
        """Drop everything read under the old snapshot and take a new one.

        The only way a reader's pins change after construction.
        """
        self._lance_dataset_cache.clear()
        self._points_dataset_cache.clear()
        self._points_cache.clear()
        self._row_id_cache.clear()
        self._adjacency_cache.clear()
        self._points_btree_built.clear()
        self.take_snapshot()
        for ref in list(self._repin_listeners):
            callback = ref()
            if callback is None:
                self._repin_listeners.remove(ref)
            else:
                callback()

    def edge_table_config(self, pattern_id: str) -> dict[str, Any] | None:
        """The ``edge_table`` block of an event pattern (``from_col``,
        ``to_col``, ``timestamp_col``, ``amount_col``), or None."""
        node = json.loads(self.sphere_json_text()).get("patterns", {}).get(pattern_id, {})
        config = node.get("edge_table")
        return config if isinstance(config, dict) else None

    def read_sphere(self) -> Sphere:
        raw = json.loads(self.sphere_json_text())
        fmt = raw.get("format_version")
        # Major-only comparison: format 4.x is accepted, anything else is
        # rejected. New optional top-level fields ride the minor bump
        # without breaking readers older than the bump (e.g. label_audit
        # in 4.1 is invisible to readers that don't look for it).
        try:
            major = int(str(fmt).split(".", 1)[0])
        except (ValueError, AttributeError):
            raise GDSVersionError(
                f"Unsupported sphere format_version {fmt!r}: malformed "
                "version string, expected major.minor. Rebuild the sphere "
                "from source.",
            ) from None
        if major != 4:
            raise GDSVersionError(
                f"Unsupported sphere format_version {fmt!r}: the calibrated "
                "evidence score requires format major 4. Rebuild the sphere from "
                "source.",
            )
        lines = {k: self._parse_line(v) for k, v in raw.get("lines", {}).items()}
        patterns = {k: self._parse_pattern(v) for k, v in raw.get("patterns", {}).items()}
        aliases = {k: self._parse_alias(v) for k, v in raw.get("aliases", {}).items()}
        storage = self._parse_storage_config(raw)
        self._storage_config = storage
        label_audit = raw.get("label_audit")
        sphere = Sphere(
            sphere_id=raw["sphere_id"],
            name=raw["name"],
            base_path=str(self._base),
            lines=lines,
            patterns=patterns,
            aliases=aliases,
            storage=storage,
            label_audit=label_audit if isinstance(label_audit, dict) else None,
        )
        for alias in sphere.aliases.values():
            cp = alias.filter.cutting_plane
            if cp is not None:
                pattern = sphere.patterns.get(alias.base_pattern_id)
                if pattern is not None and len(cp.normal) != pattern.delta_dim():
                    raise ValueError(
                        f"Alias '{alias.alias_id}': cutting_plane.normal has "
                        f"length {len(cp.normal)} but pattern "
                        f"'{alias.base_pattern_id}' has "
                        f"delta_dim={pattern.delta_dim()}"
                    )
        self._overlay_semantics(sphere)
        return sphere

    def _parse_storage_config(self, raw: dict[str, Any]) -> StorageConfig:
        storage_raw = raw.get("storage", {})
        cfg = StorageConfig()
        for layer_name in ("points", "geometry", "temporal", "invalidation_log", "forecast"):
            if layer_name in storage_raw:
                layer_raw = storage_raw[layer_name]
                layer = LayerStorage(
                    format=layer_raw.get("format", "lance"),
                    options=layer_raw.get("options", {}),
                )
                setattr(cfg, layer_name, layer)
        return cfg

    def _parse_line(self, raw: dict[str, Any]) -> Line:
        columns_raw = raw.get("columns")
        columns = (
            [ColumnSchema(name=c["name"], type=c["type"]) for c in columns_raw]
            if columns_raw is not None
            else None
        )
        role = raw["line_role"]
        if role == "context":
            warnings.warn(
                "line_role='context' is deprecated — treated as 'event'. Rebuild sphere.",
                DeprecationWarning,
                stacklevel=2,
            )
            role = "event"
        return Line(
            line_id=raw["line_id"],
            entity_type=raw["entity_type"],
            line_role=role,
            pattern_id=raw["pattern_id"],
            partitioning=PartitionConfig(
                mode=raw["partitioning"]["mode"],
                columns=raw["partitioning"]["columns"],
            ),
            versions=raw["versions"],
            columns=columns,
            fts_columns=raw.get("fts_columns"),
            source_id=raw.get("source_id"),
        )

    def _parse_pattern(self, raw: dict[str, Any]) -> Pattern:
        # Parse group_stats if present
        group_stats: dict[str, GroupStats] | None = None
        if "group_stats" in raw and raw["group_stats"]:
            group_stats = {}
            for gid, gs in raw["group_stats"].items():
                group_stats[gid] = GroupStats(
                    mu=np.array(gs["mu"], dtype=np.float32),
                    sigma_diag=np.array(gs["sigma_diag"], dtype=np.float32),
                    theta=np.array(gs["theta"], dtype=np.float32),
                    population_size=gs["population_size"],
                )

        # Parse dimension_weights if present
        dim_weights: np.ndarray | None = None
        if "dimension_weights" in raw and raw["dimension_weights"] is not None:
            dim_weights = np.array(raw["dimension_weights"], dtype=np.float32)

        event_dimensions = [
            EventDimDef(
                column=ed["column"],
                edge_max=float(ed["edge_max"]),
                display_name=ed.get("display_name"),
            )
            for ed in raw.get("event_dimensions", [])
        ]

        from hypertopos.model.sphere import (
            EdgeDimAggregationsRef,
            FDRHierarchyLevel,
            FDRTemporalLevel,
            _rule_from_dict,
        )

        fdr_hierarchy = [
            FDRHierarchyLevel.from_dict(lvl) for lvl in (raw.get("fdr_hierarchy") or [])
        ]
        fdr_temporal_hierarchy = [
            FDRTemporalLevel.from_dict(lvl) for lvl in (raw.get("fdr_temporal_hierarchy") or [])
        ]
        conformance_rules = [_rule_from_dict(r) for r in (raw.get("conformance_rules") or [])]
        eda_raw = raw.get("edge_dim_aggregations")
        if eda_raw:
            eda_dims = tuple(eda_raw["dims"]) if eda_raw.get("dims") is not None else None
            apd_raw = eda_raw.get("aggregates_per_dim")
            apd_parsed = (
                {d: tuple(aggs) for d, aggs in apd_raw.items()} if apd_raw is not None else None
            )
            # `EdgeDimAggregationsRef.__post_init__` materialises the
            # all-five canonical default when `apd_parsed` is None (older
            # sphere.json on disk without the explicit subset selector).
            edge_dim_aggregations = EdgeDimAggregationsRef(
                from_event_pattern=eda_raw["from"],
                dims=eda_dims,
                aggregates_per_dim=apd_parsed,
            )
        else:
            edge_dim_aggregations = None

        # Hydrate label-aware per-dim calibration when sphere.json carries
        # it (sphere format 3.1+, builder hook fired). Each entry is
        # wrapped in a SimpleNamespace so the MCP audit_pattern_dims tool's
        # attribute access (``dim_cal.mu_pos``, ``dim_cal.direction``)
        # works identically to in-build ``DimCalibration`` instances.
        lac_raw = raw.get("label_aware_calibration")
        label_aware_calibration: dict[str, Any] | None = None
        if isinstance(lac_raw, dict) and lac_raw:
            from types import SimpleNamespace

            label_aware_calibration = {
                label: SimpleNamespace(
                    mu_pos=float(entry.get("mu_pos", 0.0)),
                    sigma_pos=float(entry.get("sigma_pos", 0.0)),
                    mu_neg=float(entry.get("mu_neg", 0.0)),
                    sigma_neg=float(entry.get("sigma_neg", 0.0)),
                    direction=float(entry.get("direction", 0.0)),
                )
                for label, entry in lac_raw.items()
                if isinstance(entry, dict)
            }

        return Pattern(
            pattern_id=raw["pattern_id"],
            entity_type=raw["entity_type"],
            pattern_type=raw["pattern_type"],
            relations=[
                RelationDef(
                    line_id=r["line_id"],
                    direction=r["direction"],
                    required=r["required"],
                    interpretation=r.get("interpretation"),
                    role=r.get("display_name"),
                )
                for r in raw["relations"]
            ],
            mu=np.array(raw["mu"], dtype=np.float32),
            sigma_diag=np.array(raw["sigma_diag"], dtype=np.float32),
            theta=np.array(raw["theta"], dtype=np.float32),
            population_size=raw["population_size"],
            computed_at=datetime.fromisoformat(raw["computed_at"]),
            version=raw["version"],
            status=raw["status"],
            edge_max=(
                np.array(raw["edge_max"], dtype=np.float32)
                if raw.get("edge_max") is not None
                else None
            ),
            last_calibrated_at=(
                datetime.fromisoformat(raw["last_calibrated_at"])
                if raw.get("last_calibrated_at")
                else None
            ),
            prop_columns=raw.get("prop_columns", []),
            excluded_properties=raw.get("excluded_properties", []),
            group_stats=group_stats,
            group_by_property=raw.get("group_by_property"),
            dimension_weights=dim_weights,
            gmm_components=(
                [
                    GMMComponent(
                        mu=np.array(gc["mu"], dtype=np.float32),
                        sigma_diag=np.array(gc["sigma_diag"], dtype=np.float32),
                        theta=np.array(gc["theta"], dtype=np.float32),
                        population_size=gc["population_size"],
                    )
                    for gc in raw["gmm_components"]
                ]
                if "gmm_components" in raw and raw["gmm_components"]
                else None
            ),
            event_dimensions=event_dimensions,
            entity_line_id=raw.get("entity_line"),
            dim_percentiles=raw.get("dim_percentiles"),
            timestamp_col=raw.get("timestamp_col"),
            dimension_kinds=raw.get("dimension_kinds"),
            edge_dim_aggregations=edge_dim_aggregations,
            fdr_hierarchy=fdr_hierarchy,
            fdr_temporal_hierarchy=fdr_temporal_hierarchy,
            conformance_rules=conformance_rules,
            edge_dim_names=list(raw.get("edge_dim_names") or []),
            dim_block_names=list(raw.get("dim_block_names") or []),
            label_aware_calibration=label_aware_calibration,
            label_aware_n_pos=raw.get("label_aware_n_pos"),
            label_aware_n_neg=raw.get("label_aware_n_neg"),
            signed_percentiles=raw.get("signed_percentiles"),
            intrinsic_displacement_mean=raw.get(
                "intrinsic_displacement_mean",
            ),
            extrinsic_displacement_mean=raw.get(
                "extrinsic_displacement_mean",
            ),
            score_dims=tuple(raw["score_dims"]) if raw.get("score_dims") else None,
            score_axes=tuple(raw["score_axes"]) if raw.get("score_axes") else None,
            reference_epoch=raw.get("reference_epoch"),
            score_per_group=bool(raw.get("score_per_group", False)),
            anomaly_percentile=float(raw.get("anomaly_percentile", 95.0)),
            temporal_data_end=(
                datetime.fromisoformat(raw["temporal_data_end"])
                if raw.get("temporal_data_end")
                else None
            ),
        )

    def _parse_alias(self, raw: dict[str, Any]) -> Alias:
        dp = raw["derived_pattern"]
        f = raw["filter"]
        cp_raw = f.get("cutting_plane")
        cutting_plane = (
            CuttingPlane(normal=cp_raw["normal"], bias=float(cp_raw["bias"])) if cp_raw else None
        )
        return Alias(
            alias_id=raw["alias_id"],
            base_pattern_id=raw["base_pattern_id"],
            filter=AliasFilter(
                include_relations=f["include_relations"],
                cutting_plane=cutting_plane,
            ),
            derived_pattern=DerivedPattern(
                mu=np.array(dp["mu"], dtype=np.float32),
                sigma_diag=np.array(dp["sigma_diag"], dtype=np.float32),
                theta=np.array(dp["theta"], dtype=np.float32),
                population_size=dp["population_size"],
                computed_at=datetime.fromisoformat(dp["computed_at"]),
            ),
            version=raw["version"],
            status=raw["status"],
        )

    def _overlay_semantics(self, sphere: Sphere) -> None:
        sem_text = self.meta_file_text("semantics.json")
        if sem_text is None:
            return
        sem = json.loads(sem_text)

        if sphere_sem := sem.get("sphere"):
            desc = sphere_sem.get("description")
            if desc is not None:
                self._check_semantic_limit("sphere.description", desc, "description")
                sphere.description = desc

        for line_id, line_sem in sem.get("lines", {}).items():
            if line_id not in sphere.lines:
                continue
            desc = line_sem.get("description")
            if desc is not None:
                self._check_semantic_limit(f"lines.{line_id}.description", desc, "description")
                sphere.lines[line_id].description = desc

        for pat_id, pat_sem in sem.get("patterns", {}).items():
            if pat_id not in sphere.patterns:
                continue
            pat = sphere.patterns[pat_id]

            desc = pat_sem.get("description")
            if desc is not None:
                self._check_semantic_limit(f"patterns.{pat_id}.description", desc, "description")
                pat.description = desc

            rel_sems = pat_sem.get("relations", {})
            for rel in pat.relations:
                if rel.line_id not in rel_sems:
                    continue
                rel_sem = rel_sems[rel.line_id]

                dn = rel_sem.get("display_name")
                if dn is not None:
                    self._check_semantic_limit(
                        f"patterns.{pat_id}.relations.{rel.line_id}.display_name",
                        dn,
                        "display_name",
                    )
                    rel.display_name = dn

                interp = rel_sem.get("interpretation")
                if interp is not None:
                    self._check_semantic_limit(
                        f"patterns.{pat_id}.relations.{rel.line_id}.interpretation",
                        interp,
                        "interpretation",
                    )
                    rel.interpretation = interp

    def _check_semantic_limit(self, path: str, value: str, field: str) -> None:
        limit = _SEMANTICS_LIMITS[field]
        if len(value) > limit:
            raise ValueError(f"semantics.json: {path} exceeds {limit} chars (got {len(value)})")

    def read_geometry_stats(self, pattern_id: str, version: int) -> dict[str, Any] | None:
        """Read persisted geometry stats cache for a pattern version.

        Returns None if the cache file does not exist (caller should fall back
        to a full geometry scan).
        """
        text = self.meta_file_text(f"geometry_stats/{pattern_id}_v{version}.json")
        if text is None:
            return None
        stats: dict[str, Any] = json.loads(text)
        return stats

    def read_population_forecast(self, pattern_id: str) -> pa.Table | None:
        """Read population forecast data for a pattern.

        Returns None if no forecast data exists.
        """
        lance_path = self._base / "forecast" / "population" / pattern_id / "data.lance"
        if not lance_path.exists():
            return None
        ds = self._open(None, str(lance_path))
        return ds.to_table()

    def geometry_column_names(
        self,
        pattern_id: str,
        version: int,
    ) -> set[str]:
        """Return the set of column names in a geometry Lance dataset."""
        lance_path = self._base / "geometry" / pattern_id / "data.lance"
        if not lance_path.exists():
            return set()
        ds = self._open(pattern_id, lance_path)
        return {f.name for f in ds.schema}

    def read_geometry(
        self,
        pattern_id: str,
        version: int,
        primary_key: str | None = None,
        filters: dict[str, Any] | None = None,
        point_keys: list[str] | None = None,
        columns: list[str] | None = None,
        filter: str | None = None,
        sample_size: int | None = None,
        primary_keys: list[str] | None = None,
    ) -> pa.Table:
        """Read polygons of a pattern.

        ``primary_keys`` reads the named polygons. ``point_keys`` also returns
        every polygon that references one of the keys through its edges.
        """
        lance_path = str(self._base / "geometry" / pattern_id / "data.lance")
        # Use session-pinned Lance version for MVCC isolation.
        pinned = self._pinned_lance_versions.get(pattern_id)
        if (
            sample_size is not None
            and primary_key is None
            and filter is None
            and filters is None
            and point_keys is None
            and primary_keys is None
        ):
            ds = self._open(pattern_id, lance_path)
            n_rows = ds.count_rows()
            if sample_size >= n_rows:
                return ds.to_table(columns=columns)
            # A fixed seed makes every sampled read of the same size return the
            # same rows (Lance's own sample draws from the global random state).
            rows = np.sort(np.random.default_rng(0).choice(n_rows, size=sample_size, replace=False))
            # Schema validation not applied to sampled reads (partial data)
            return ds.take(rows, columns=columns)
        if point_keys is not None:
            table = self._read_lance_geometry_filtered(
                lance_path,
                point_keys,
                columns=columns,
                lance_version=pinned,
                pattern_id=pattern_id,
            )
        else:
            from hypertopos.storage._filters import keys_in

            combined: str | pc.Expression | None = filter
            keys = [primary_key] if primary_key is not None else primary_keys
            if keys is not None and filter is None:
                combined = keys_in("primary_key", keys)
            elif keys is not None:
                # Lance takes one filter, text or expression: next to a text
                # filter the keys stay text.
                quoted = ", ".join("'" + k.replace("'", "''") + "'" for k in keys)
                combined = f"(primary_key IN ({quoted or "''"})) AND ({filter})"
            # Pass cache_key only for pure single-key reads with no extra
            # filter and no MVCC pinning (pinned row IDs may differ across versions).
            row_id_cache_key: tuple[str, int, str] | None = (
                (pattern_id, version, primary_key)
                if primary_key is not None and filter is None and not self._pinned_lance_versions
                else None
            )
            table = self._read_lance(
                lance_path,
                columns=columns,
                filter=combined,
                lance_version=pinned,
                cache_key=row_id_cache_key,
            )
        # Fallback: vectorized filter for legacy geometry without entity_keys
        if (
            point_keys is not None
            and "entity_keys" not in table.schema.names
            and "edges" in table.schema.names
        ):
            table = self._filter_by_point_keys(table, point_keys)
        # Schema validation: full reads must contain all canonical columns
        if columns is None and table.num_rows > 0:
            from hypertopos.storage._schemas import GEOMETRY_REQUIRED_COLUMNS

            missing = GEOMETRY_REQUIRED_COLUMNS - set(table.schema.names)
            if missing:
                raise RuntimeError(
                    f"Geometry dataset for {pattern_id} v{version} is missing "
                    f"columns: {sorted(missing)}. Rebuild the sphere."
                )
        return table

    def pinned_geometry_version(self, pattern_id: str) -> Pin | None:
        """Lance version of the pattern's geometry pinned when the session opened, if any."""
        return self._pinned_lance_versions.get(pattern_id)

    def count_geometry_rows(self, pattern_id: str, filter: str | None = None) -> int:
        lance_path = self._base / "geometry" / pattern_id / "data.lance"
        # Mirror geometry_column_names / read_edge_features: a declared pattern
        # whose geometry/<pid>/data.lance is absent (corrupt or partially built
        # sphere) yields 0 rows rather than crashing the caller — keeps
        # sphere validate / health able to emit their JSON report.
        if not lance_path.exists():
            return 0
        if pattern_id not in self._lance_dataset_cache:
            self._lance_dataset_cache[pattern_id] = self._open(pattern_id, lance_path)
        ds = self._lance_dataset_cache[pattern_id]
        n_rows: int = ds.count_rows(filter=filter)
        return n_rows

    def read_edge_features(self, pattern_id: str) -> pa.Table:
        """Read the per-edge derived dimension sidecar for an event pattern.

        Returns an empty table with EDGE_FEATURES_SCHEMA columns when no
        sidecar was emitted (the pattern's YAML did not declare an
        edge_dimensions: block, or the sphere predates the feature).

        Forward-compatibility entry point for the planned
        HopPredicate.edge_dim_predicates query API — no current primitive
        reads this on the navigator hot path.
        """
        from hypertopos.storage._schemas import EDGE_FEATURES_SCHEMA

        lance_path = self._base / "_gds_meta" / "edge_features" / pattern_id / "data.lance"
        if not lance_path.exists():
            return EDGE_FEATURES_SCHEMA.empty_table()
        return self._open(None, str(lance_path)).to_table()

    def read_geometry_batched(
        self,
        pattern_id: str,
        version: int,
        columns: list[str] | None = None,
        filter_expr: str | None = None,
        batch_size_bytes: int = _BATCH_SIZE_BYTES,
    ) -> Iterator[pa.RecordBatch]:
        """Streaming read of geometry Lance dataset.

        Yields pa.RecordBatch chunks instead of loading the full table.
        Use for bulk scans on large spheres (>BATCH_SCAN_THRESHOLD rows).
        """
        lance_path = self._base / "geometry" / pattern_id / "data.lance"
        ds = self._open(pattern_id, lance_path)
        scanner = ds.scanner(
            filter=filter_expr,
            columns=columns,
            batch_size_bytes=batch_size_bytes,
        )
        yield from scanner.to_batches()

    def _read_lance_geometry_filtered(
        self,
        lance_path: str,
        point_keys: list[str],
        columns: list[str] | None = None,
        lance_version: Pin | None = None,
        pattern_id: str | None = None,
    ) -> pa.Table:
        """Read geometry from Lance with entity_keys pushdown filter.

        Falls back to full scan + vectorized filter when entity_keys column
        is missing (legacy geometry).
        """
        if pattern_id is not None and pattern_id in self._lance_dataset_cache:
            ds = self._lance_dataset_cache[pattern_id]
        else:
            ds = self._open(pattern_id, lance_path)
            if pattern_id is not None:
                self._lance_dataset_cache[pattern_id] = ds
        current: Pin = (self.branch, ds.version) if self.branch else ds.version
        if lance_version is not None and lance_version != current:
            ds = ds.checkout_version(lance_version)
        # Check if entity_keys column exists in schema
        field_names = [f.name for f in ds.schema]
        schema_names = set(field_names)
        if columns is not None:
            columns = [c for c in columns if c in schema_names] or None
        if "entity_keys" not in field_names:
            # Fallback: full scan (caller will apply _filter_by_point_keys)
            return ds.to_table(columns=columns)
        # Build filter that matches on primary_key OR entity_keys.
        # primary_key match: needed when caller passes geometry row PKs
        #   (e.g. anomaly listing, chain lookup).
        # entity_keys match: needed when caller passes anchor entity keys
        #   to find event polygons referencing them.
        escaped = [k.replace("'", "''") for k in point_keys]
        pk_in = "primary_key IN ('" + "', '".join(escaped) + "')"
        if len(point_keys) == 1:
            ek_filter = f"array_contains(entity_keys, '{escaped[0]}')"
        else:
            keys_str = ", ".join(f"'{k}'" for k in escaped)
            ek_filter = f"array_has_any(entity_keys, [{keys_str}])"
        filter_expr = f"{pk_in} OR {ek_filter}"
        # entity_keys must be in scanner columns for pushdown to work
        scan_cols = columns
        if scan_cols is not None and "entity_keys" not in scan_cols:
            scan_cols = list(scan_cols) + ["entity_keys"]
        table = ds.scanner(filter=filter_expr, columns=scan_cols).to_table()
        if (
            columns is not None
            and "entity_keys" not in columns
            and "entity_keys" in table.schema.names
        ):
            table = table.drop("entity_keys")
        return table

    def _filter_by_point_keys(self, table: pa.Table, point_keys: list[str]) -> pa.Table:
        """Filter geometry rows to those with at least one edge.point_key in point_keys.

        Uses vectorized pc.is_in on flattened struct array — O(n) Arrow C++.
        """
        key_arr = pa.array(point_keys, type=pa.string())
        edges_col = table["edges"].combine_chunks()
        flat_edges = pc.list_flatten(edges_col)
        flat_pkeys = pc.struct_field(flat_edges, "point_key")
        flat_match = pc.is_in(flat_pkeys, value_set=key_arr)

        # Map flat matches back to row indices via list offsets
        offsets_np = edges_col.offsets.to_numpy()
        matched_flat = np.where(flat_match.to_numpy(zero_copy_only=False))[0]
        row_indices = np.searchsorted(offsets_np[1:], matched_flat, side="right")
        keep = [int(i) for i in np.unique(row_indices)]
        if not keep:
            return table.slice(0, 0)
        return table.take(keep)

    def read_temporal(
        self,
        pattern_id: str,
        primary_key: str,
        years: list[int] | None = None,
        from_slice: int | None = None,
        agent_id: str | None = None,
        filters: dict[str, str | list[str]] | None = None,
    ) -> pa.Table:
        lance_tables: list[pa.Table] = []
        # The shared temporal dataset is pinned; an agent's scratch is not.
        lance_paths: list[tuple[Path, str | None]] = [
            (self._base / "temporal" / pattern_id / "data.lance", f"temporal:{pattern_id}")
        ]
        if agent_id is not None:
            lance_paths.append(
                (self._base / "temporal" / "_agents" / agent_id / pattern_id / "data.lance", None)
            )
        for lp, key in lance_paths:
            if lp.exists():
                lance_tables.append(self._read_lance_temporal(lp, primary_key, filters, key=key))
        if not lance_tables:
            return pa.table({})
        table = pa.concat_tables(lance_tables) if len(lance_tables) > 1 else lance_tables[0]
        if from_slice is not None and table.num_rows > 0:
            mask = pc.greater_equal(table["slice_index"], from_slice)
            table = table.filter(mask)
        return table

    def read_temporal_batch(
        self,
        pattern_id: str,
        filters: dict[str, str | list[str]] | None = None,
    ) -> pa.Table:
        """Read all temporal slices for a pattern in a single I/O pass.

        Unlike read_temporal(), does not filter by primary_key — returns rows
        for all entities. Use for population-wide scans such as π9_attract_drift.
        """
        lance_path = self._base / "temporal" / pattern_id / "data.lance"
        if not lance_path.exists():
            return pa.table({})
        ds = self._open(f"temporal:{pattern_id}", lance_path)
        table = ds.to_table()
        if filters and table.num_rows > 0:
            table = self._apply_temporal_filters(table, filters)
        return table

    def read_temporal_batched(
        self,
        pattern_id: str,
        batch_size_bytes: int = _BATCH_SIZE_BYTES,
        timestamp_from: str | None = None,
        timestamp_to: str | None = None,
        keys: list[str] | None = None,
        columns: list[str] | None = None,
    ) -> Iterator[pa.RecordBatch]:
        """Streaming read of temporal slices for a pattern.

        Yields pa.RecordBatch chunks. Passes timestamp_from/timestamp_to as
        Lance predicate pushdown — only relevant rows are read from disk.

        timestamp_from / timestamp_to: optional ISO-8601 strings (e.g. "2024-01-01"),
        half-open range [from, to). Naive timestamps treated as UTC.
        Partition pruning is automatic — the reader derives year/month hints
        from timestamp_from/timestamp_to by inspecting the directory structure, so agents
        do not need to pass year/month keys explicitly.
        For sub-year precision (month, quarter, specific date range), use ISO-8601 bounds
        (half-open range: from inclusive, to exclusive):
          timestamp_from="2024-06-01", timestamp_to="2024-10-01"

        keys: optional list of primary_key values to read. When provided, only rows
        for those specific entities are returned — avoids a full table scan when the
        caller has already sampled a subset of the population (e.g. π9 with sample_size).
        """
        lance_path = self._base / "temporal" / pattern_id / "data.lance"
        if not lance_path.exists():
            return
        ds = self._open(f"temporal:{pattern_id}", lance_path)
        # Build int64 microsecond SQL filter to avoid Lance's TimestampTz Substrait crash
        # (TimestampTz literals are unsupported in Lance's Substrait layer; CAST to BIGINT works).
        filter_parts: list[str] = []
        if keys is not None:
            if not keys:
                # Empty key list → no rows can match; yield nothing
                return
            escaped = [k.replace("'", "''") for k in keys]
            pk_in = "primary_key IN (" + ", ".join(f"'{k}'" for k in escaped) + ")"
            filter_parts.append(pk_in)
        if timestamp_from:
            from_us = _iso_to_epoch_us(timestamp_from)
            filter_parts.append(f"CAST(timestamp AS BIGINT) >= {from_us}")
        if timestamp_to:
            to_us = _iso_to_epoch_us(timestamp_to)
            filter_parts.append(f"CAST(timestamp AS BIGINT) < {to_us}")
        sql_filter: str | None = " AND ".join(filter_parts) if filter_parts else None
        yield from ds.scanner(
            columns=columns,
            filter=sql_filter,
            batch_size_bytes=batch_size_bytes,
        ).to_batches()

    def _apply_temporal_filters(
        self,
        table: pa.Table,
        filters: dict[str, str | list[str]],
    ) -> pa.Table:
        """Apply year / timestamp_from / timestamp_to filters to a temporal table."""
        ts_int = pc.cast(table["timestamp"], pa.int64())  # μs since epoch

        # Record-level year filter (safety net after partition pruning)
        if "year" in filters:
            year_vals = filters["year"]
            if isinstance(year_vals, str):
                year_vals = [year_vals]
            year_ints = [int(y) for y in year_vals]
            if year_ints:
                masks = []
                for yr in year_ints:
                    start_us = int(datetime(yr, 1, 1, tzinfo=UTC).timestamp() * 1_000_000)
                    end_us = int(datetime(yr + 1, 1, 1, tzinfo=UTC).timestamp() * 1_000_000)
                    masks.append(
                        pc.and_(
                            pc.greater_equal(ts_int, start_us),
                            pc.less(ts_int, end_us),
                        )
                    )
                year_mask = masks[0]
                for m in masks[1:]:
                    year_mask = pc.or_(year_mask, m)
                table = table.filter(year_mask)
                ts_int = pc.cast(table["timestamp"], pa.int64())

        # Generic timestamp bounds — any granularity (month, quarter, day, etc.)
        if "timestamp_from" in filters and table.num_rows > 0:
            # Timestamp bounds are scalar ISO strings; only "year" takes a list.
            from_us = _iso_to_epoch_us(cast(str, filters["timestamp_from"]))
            table = table.filter(pc.greater_equal(ts_int, from_us))
            ts_int = pc.cast(table["timestamp"], pa.int64())
        if "timestamp_to" in filters and table.num_rows > 0:
            to_us = _iso_to_epoch_us(cast(str, filters["timestamp_to"]))
            table = table.filter(pc.less(ts_int, to_us))
        return table

    def _read_lance_temporal(
        self,
        lance_path: Path,
        primary_key: str,
        filters: dict[str, str | list[str]] | None,
        key: str | None = None,
    ) -> pa.Table:
        """Read temporal slices from a Lance dataset, filtering by primary_key."""
        ds = self._open(key, lance_path)
        escaped = primary_key.replace("'", "''")
        table = ds.scanner(filter=f"primary_key = '{escaped}'").to_table()
        if not filters or table.num_rows == 0:
            return table
        return self._apply_temporal_filters(table, filters)

    def read_points_schema(
        self,
        line_id: str,
        version: int,
    ) -> pa.Schema:
        cache_key = (line_id, version)
        cached = self._points_cache.get(cache_key)
        if cached is not None:
            return cached.schema
        lance_path = self._base / "points" / line_id / f"v={version}" / "data.lance"
        ds = self._open(None, str(lance_path))
        return ds.schema

    def read_points(
        self,
        line_id: str,
        version: int,
        filters: dict[str, Any] | None = None,
        primary_key: str | None = None,
        columns: list[str] | None = None,
    ) -> pa.Table:
        cache_key = (line_id, version)

        # Try cache for unfiltered reads (enrichment hot path)
        if filters is None and columns is None:
            cached = self._points_cache.get(cache_key)
            if cached is not None:
                if primary_key is not None:
                    return cached.filter(pc.equal(cached["primary_key"], primary_key))
                return cached

        # Column projection — project from cache if warm, else targeted read
        if columns is not None and filters is None and primary_key is None:
            cached = self._points_cache.get(cache_key)
            if cached is not None:
                return cached.select(columns)
            base = self._base / "points" / line_id / f"v={version}"
            lance_path = base / "data.lance"
            ds = self._open(None, str(lance_path))
            return ds.scanner(columns=columns).to_table()

        base = self._base / "points" / line_id / f"v={version}"
        lance_path = base / "data.lance"

        if filters is not None:
            return self._read_lance_points(lance_path, primary_key, filters)

        # Cold cache + single-key read — targeted scan avoids loading
        # the full table into memory. Cache is NOT populated (single-key reads
        # are navigation hot-path, not enrichment; caching would waste memory).
        if primary_key is not None:
            return self._read_lance_points(lance_path, primary_key, None)

        base_table = self._read_lance_points(lance_path, None, None)

        # Cache unfiltered full table
        self._points_cache[cache_key] = base_table

        return base_table

    def count_points_rows(self, line_id: str, version: int) -> int:
        """Count rows in a points table without reading data (Lance count_rows)."""
        lance_path = self._base / "points" / line_id / f"v={version}" / "data.lance"
        if not lance_path.exists():
            return 0
        ds = self._open(None, str(lance_path))
        return ds.count_rows()

    def search_points_fts(
        self,
        line_id: str,
        version: int,
        query: str,
        limit: int = 20,
    ) -> pa.Table:
        """Full-text search across all INVERTED-indexed string columns for a line.

        Requires INVERTED indices to be built at write time (GDSBuilder does this
        automatically). Returns a pa.Table with all point columns plus a '_score'
        column (BM25 relevance score). Rows are ordered by relevance descending.

        Raises ValueError if the Lance dataset does not exist for this line/version.
        """
        lance_path = self._base / "points" / line_id / f"v={version}" / "data.lance"
        if not lance_path.exists():
            raise ValueError(
                f"FTS requires Lance points for line '{line_id}' v={version}. "
                f"Dataset not found at {lance_path}"
            )
        ds = self._open(None, str(lance_path))
        return ds.scanner(full_text_query=query, limit=limit).to_table()

    def read_points_batch(
        self,
        line_id: str,
        version: int,
        primary_keys: list[str],
        columns: list[str] | None = None,
    ) -> pa.Table:
        """Read specific rows by primary_key list. Efficient batch fetch.

        columns: optional column projection — read only these columns.
        Always includes primary_key even if not listed.

        If the full table is already cached in memory, filters from it (O(n)).
        Otherwise issues a single BTREE-pushed IN-filter scan over the whole key
        set — one scan regardless of key count, on a cached dataset handle (the
        handle is reused across calls; re-opening would reload scalar-index
        pages cold).

        Output row order is NOT guaranteed to match the input key order (Lance
        returns rows in storage order); keys with no matching row are simply
        absent. Every caller keys results by primary_key, so order is not part
        of the contract.
        """

        def _project(table: pa.Table) -> pa.Table:
            if columns is None:
                return table
            cols = list(dict.fromkeys(["primary_key"] + columns))
            available = [c for c in cols if c in table.column_names]
            return table.select(available)

        if not primary_keys:
            ds = self._points_dataset(line_id, version)
            if ds is None:
                return pa.table({})
            return pa.table({f.name: pa.array([], type=f.type) for f in ds.schema})

        cached = self._points_cache.get((line_id, version))
        if cached is not None:
            mask = pc.is_in(cached["primary_key"], pa.array(primary_keys, type=pa.string()))
            return _project(cached.filter(mask))

        ds = self._points_dataset(line_id, version)
        if ds is None:
            return pa.table({})

        self._ensure_points_btree(ds, line_id, version)

        proj_cols = None
        if columns:
            proj_cols = list(dict.fromkeys(["primary_key"] + columns))
        from hypertopos.storage._filters import key_filter

        key_type = ds.schema.field("primary_key").type
        try:
            return ds.scanner(
                filter=key_filter("primary_key", primary_keys, key_type),
                columns=proj_cols,
            ).to_table()
        except _RECOVERABLE_READ_ERRORS:
            # Per-key equality fallback for the rare case where the IN-filter
            # scan is unsupported (corrupt/legacy index). One scan per key.
            tables: list[pa.Table] = []
            for key in primary_keys:
                try:
                    res = ds.scanner(filter=key_filter("primary_key", [key], key_type)).to_table()
                except _RECOVERABLE_READ_ERRORS:
                    continue
                if res.num_rows > 0:
                    tables.append(res)
            if not tables:
                return pa.table({f.name: pa.array([], type=f.type) for f in ds.schema})
            return _project(pa.concat_tables(tables))

    def _points_dataset(self, line_id: str, version: int) -> Any | None:
        """Return a cached open handle for a line's points Lance dataset.

        Returns None when the dataset does not exist. Reuse is counted as a
        cache hit, a fresh open as a miss (surfaced via get_session_stats).
        """
        key = (line_id, version)
        ds = self._points_dataset_cache.get(key)
        if ds is not None:
            self._points_cache_hits += 1
            return ds
        lance_path = self._base / "points" / line_id / f"v={version}" / "data.lance"
        if not lance_path.exists():
            return None
        ds = self._open(None, str(lance_path))
        self._points_dataset_cache[key] = ds
        self._points_cache_misses += 1
        return ds

    def _ensure_points_btree(self, ds: Any, line_id: str, version: int) -> None:
        """Lazily build the primary_key BTREE for spheres that predate the
        write-time index. No-op once verified for this (line_id, version)."""
        btree_key = f"{line_id}:{version}"
        if btree_key in self._points_btree_built:
            return
        # A branch reader reads main's points datasets at their parent
        # version; an index build there would commit to main.
        if self.branch:
            self._points_btree_built.add(btree_key)
            return
        try:
            has_btree = any(
                str(getattr(idx, "index_type", "")).lower() == "btree"
                and "primary_key" in getattr(idx, "field_names", [])
                for idx in ds.describe_indices()
            )
            if not has_btree:
                ds.create_scalar_index("primary_key", index_type="BTREE")
        except _RECOVERABLE_READ_ERRORS:
            pass
        self._points_btree_built.add(btree_key)

    def points_cache_stats(self) -> dict[str, int]:
        """Return points-handle cache hit/miss counters.

        These are hypertopos-owned counters (handle reuse vs fresh open), not a
        Lance-provided metric. Surfaced via the MCP get_session_stats tool.
        """
        return {
            "points_handle_cache_hits": self._points_cache_hits,
            "points_handle_cache_misses": self._points_cache_misses,
        }

    def has_fts_index(self, line_id: str, version: int) -> bool:
        """Return True if the line's Lance dataset has at least one INVERTED (FTS) index."""
        lance_path = self._base / "points" / line_id / f"v={version}" / "data.lance"
        if not lance_path.exists():
            return False
        try:
            ds = self._open(None, str(lance_path))
            return any(
                getattr(idx, "index_type", "") == "Inverted" for idx in ds.describe_indices()
            )
        except _RECOVERABLE_READ_ERRORS:
            return False

    def _read_lance_points(
        self,
        lance_path: Path,
        primary_key: str | None,
        filters: dict[str, Any] | None,
    ) -> pa.Table:
        """Read points from Lance dataset. Uses scanner for predicate pushdown."""
        ds = self._open(None, str(lance_path))
        # Typed expressions, not SQL text: a column name or value is never parsed.
        conditions = [pc.field(col) == val for col, val in (filters or {}).items()]
        if primary_key is not None:
            conditions.append(pc.field("primary_key") == primary_key)
        if conditions:
            combined = conditions[0]
            for condition in conditions[1:]:
                combined = combined & condition
            return ds.scanner(filter=combined).to_table()
        return ds.to_table()

    # ------------------------------------------------------------------
    # Calibration history reader API
    # ------------------------------------------------------------------

    def read_reference(
        self, pattern_id: str, epoch: int | None = None, *, group: str | None = None
    ) -> Reference:
        """Load the frozen score reference of a pattern.

        ``epoch=None`` resolves to the pattern's ``reference_epoch`` in sphere.json.
        ``group=None`` returns the population reference; a score group key (a
        geometry row's ``score_group``) returns that group's reference on a
        ``score_per_group`` pattern, reading only that group's arrays.
        Raises ``GDSStorageError`` when the pattern has no reference (patterns
        scored by ``delta_norm``), the epoch file is missing, or ``group`` is
        not one of the stored score groups.
        """
        from hypertopos.engine.robust import group_reference_from_arrays, reference_from_arrays

        with np.load(self._reference_path(pattern_id, epoch), allow_pickle=False) as data:
            if group is None:
                return reference_from_arrays(data)
            if "group_names" not in data.files:
                raise GDSStorageError(f"pattern '{pattern_id}' has no per-group references")
            names = [str(g) for g in data["group_names"]]
            if group not in names:
                raise GDSStorageError(
                    f"pattern '{pattern_id}' has no score group {group!r}; stored groups: {names}"
                )
            return group_reference_from_arrays(data, names.index(group))

    def read_reference_flat_dims(self, pattern_id: str, epoch: int | None = None) -> frozenset[str]:
        """Score dims whose quantile sketch in the population reference is flat.

        The calibrated score ranks a dim's values through that sketch, so a flat
        sketch (no spread in the fitted values) gives every entity the same
        coordinate there. Reads only the sketch, not the whole reference; raises
        like :meth:`read_reference`.
        """
        with np.load(self._reference_path(pattern_id, epoch), allow_pickle=False) as data:
            grid = data["cdf_grid"]
            dims = [str(d) for d in data["dims"]]
        return frozenset(d for d, row in zip(dims, grid, strict=True) if row.max() == row.min())

    def read_grouped_reference(self, pattern_id: str, epoch: int | None = None) -> GroupedReference:
        """Load every score reference of a ``score_per_group`` pattern.

        Raises ``GDSStorageError`` like :meth:`read_reference`, and when the
        pattern stores no per-group references.
        """
        from hypertopos.engine.robust import grouped_reference_from_arrays

        with np.load(self._reference_path(pattern_id, epoch), allow_pickle=False) as data:
            if "group_names" not in data.files:
                raise GDSStorageError(f"pattern '{pattern_id}' has no per-group references")
            return grouped_reference_from_arrays(data)

    def _reference_path(self, pattern_id: str, epoch: int | None) -> Path:
        if epoch is None:
            node = json.loads(self.sphere_json_text()).get("patterns", {}).get(pattern_id, {})
            epoch = node.get("reference_epoch")
            if epoch is None:
                raise GDSStorageError(f"pattern '{pattern_id}' has no score reference")
        rel = Path("_gds_meta") / "reference" / pattern_id / f"v={epoch}.npz"
        path = next(
            (root / rel for root in (self.meta_root, self._base) if (root / rel).exists()), None
        )
        if path is None:
            raise GDSStorageError(f"score reference {rel.as_posix()} not found")
        return path

    def read_calibration_fit(self, pattern_id: str, version: int | None = None) -> CalibrationFit:
        """Load one calibration epoch as a CalibrationFit.

        version=None resolves to the pattern's current calibration_epoch from
        sphere.json. Raises CalibrationNotFoundError if the requested version
        does not exist on disk. On a 2.3 sphere (no calibration_history dir),
        version=None and version=1 reconstruct from inline sphere.json fields;
        version >= 2 raises.
        """
        sphere_meta = self._load_sphere_json()
        pattern_node = sphere_meta["patterns"][pattern_id]
        current_epoch = pattern_node.get("calibration_epoch", 1)
        if version is None:
            version = current_epoch

        epoch_path = history_dir(self.meta_root, pattern_id) / f"v={version}.json"
        if epoch_path.exists():
            blob = json.loads(epoch_path.read_text(encoding="utf-8"))
            return deserialize_fit(blob)

        # 2.3 fallback: only reconstruct when no calibration_history dir exists
        # (i.e. legacy sphere that never wrote epoch files) and version==1.
        # On a 2.4 sphere that has the history dir, a missing v=N.json means
        # the epoch was GC'd or never written — raise CalibrationNotFoundError.
        hdir = history_dir(self.meta_root, pattern_id)
        if version == 1 and not hdir.exists():
            return self._reconstruct_fit_from_pattern_node(pattern_id, pattern_node)

        raise CalibrationNotFoundError(f"pattern={pattern_id} version={version}")

    def list_calibration_versions(self, pattern_id: str) -> list[int]:
        """Return sorted calibration epochs available on disk.

        On a 2.3 sphere returns [1] (the inline-reconstructed virtual epoch).
        On a 2.4 sphere returns the integers N present in
        _gds_meta/calibration_history/{pattern_id}/v={N}.json.
        """
        on_disk = _list_versions_on_disk(self.meta_root, pattern_id)
        if on_disk:
            return on_disk
        sphere_meta = self._load_sphere_json()
        if pattern_id in sphere_meta.get("patterns", {}):
            return [1]
        return []

    def _load_sphere_json(self) -> dict[str, Any]:
        meta: dict[str, Any] = json.loads(self.sphere_json_text())
        return meta

    def _reconstruct_fit_from_pattern_node(
        self, pattern_id: str, pattern_node: dict[str, Any]
    ) -> CalibrationFit:
        """Build a CalibrationFit from the inline sphere.json pattern node (2.3 fallback)."""
        from hypertopos.model.sphere import CalibrationFit

        schema_hash = pattern_node.get("schema_hash") or _compute_schema_hash_from_pattern_node(
            pattern_node
        )
        return CalibrationFit(
            pattern_id=pattern_id,
            calibration_epoch=1,
            schema_version=pattern_node.get("version", 1),
            schema_hash=schema_hash,
            mu=np.asarray(pattern_node["mu"], dtype=np.float32),
            sigma_diag=np.asarray(pattern_node["sigma_diag"], dtype=np.float32),
            theta=np.asarray(pattern_node["theta"], dtype=np.float32),
            population_size=pattern_node["population_size"],
            dimension_weights=_opt_array(pattern_node.get("dimension_weights")),
            dimension_kinds=pattern_node.get("dimension_kinds"),
            dim_percentiles=pattern_node.get("dim_percentiles"),
            group_stats=pattern_node.get("group_stats"),
            gmm_components=pattern_node.get("gmm_components"),
            edge_max=_opt_array(pattern_node.get("edge_max")),
            computed_at=_parse_dt(pattern_node["computed_at"]),
            last_calibrated_at=_parse_dt(
                pattern_node.get("last_calibrated_at") or pattern_node["computed_at"]
            ),
        )

    def read_calibration_history_policy(self) -> dict[str, int]:
        """Read and validate `calibration_history_policy` from sphere.json.

        Defaults to {"last_k": 5} if absent. Rejects last_k < 1 with ValueError.
        """
        sphere_meta = self._load_sphere_json()
        policy = sphere_meta.get("calibration_history_policy") or {"last_k": 5}
        last_k = policy.get("last_k", 5)
        if last_k < 1:
            raise ValueError(f"calibration_history_policy.last_k must be >= 1, got {last_k}")
        return {"last_k": last_k}

    def _read_files(self, paths: list[str]) -> pa.Table:
        if not paths:
            return pa.table({})
        tables = [pq.ParquetFile(path).read() for path in paths]
        if len(tables) == 1:
            return tables[0]
        return pa.concat_tables(tables)

    def _read_lance(
        self,
        lance_path: str,
        columns: list[str] | None = None,
        filter: str | pc.Expression | None = None,
        lance_version: Pin | None = None,
        cache_key: tuple[str, int, str] | None = None,
    ) -> pa.Table:
        # Open the exact pinned version when supplied (MVCC isolation).
        # Optimization: skip version= when pinned equals latest (common case,
        # avoids Lance version reconstruction overhead — up to 12x faster).
        ds = self._open(None, lance_path, version=lance_version)
        if columns is not None:
            schema_names = {f.name for f in ds.schema}
            columns = [c for c in columns if c in schema_names] or None

        # Row-ID cache fast path — only when cache_key provided and not pinned.
        if cache_key is not None and cache_key in self._row_id_cache:
            try:
                row = ds.take([self._row_id_cache[cache_key]])
            except _RECOVERABLE_READ_ERRORS:
                # Row ID is out of range (e.g. after Lance compact/optimize) — evict.
                del self._row_id_cache[cache_key]
            else:
                if "_rowid" in row.schema.names:
                    row = row.drop(["_rowid"])
                # Verify row ID is still valid (row IDs change after compact/optimize).
                if row.num_rows == 1 and row["primary_key"][0].as_py() == cache_key[2]:
                    if columns is not None:
                        present = [c for c in columns if c in row.schema.names]
                        row = row.select(present) if present else row
                    return row
                # Stale cache entry — evict and fall through to scanner.
                del self._row_id_cache[cache_key]

        if filter is not None:
            if cache_key is not None:
                # Request _rowid alongside regular columns to populate cache.
                result = ds.scanner(filter=filter, columns=columns, with_row_id=True).to_table()
                if result.num_rows == 1:
                    rowid = int(result["_rowid"][0].as_py())
                    self._row_id_cache[cache_key] = rowid
                    if len(self._row_id_cache) > _ROW_ID_CACHE_MAXSIZE:
                        self._row_id_cache.popitem(last=False)  # evict oldest (LRU)
                if "_rowid" in result.schema.names:
                    result = result.drop(["_rowid"])
                return result
            return ds.scanner(filter=filter, columns=columns).to_table()
        return ds.to_table(columns=columns)

    def find_nearest_lance(
        self,
        pattern_id: str,
        version: int,
        query_vector: np.ndarray,
        k: int,
        exclude_keys: set[str] | None = None,
        filter_expr: str | None = None,
    ) -> list[tuple[str, float]] | None:
        """ANN search via Lance IVF_FLAT index. Returns None if no Lance dataset exists.

        filter_expr: optional Lance SQL predicate applied at ANN time (e.g. 'is_anomaly = true').
        Combines ANN + scalar filter in a single kernel pass for maximum efficiency.
        """
        lance_path = self._base / "geometry" / pattern_id / "data.lance"
        if not lance_path.exists():
            return None
        exclude = exclude_keys or set()
        k_fetch = (k + len(exclude) + 5) * 2
        ds = self._open(pattern_id, lance_path)
        scanner_kwargs: dict[str, Any] = {
            "nearest": {"column": "delta", "q": query_vector.tolist(), "k": k_fetch},
            "columns": ["primary_key", "delta"],
        }
        if filter_expr:
            scanner_kwargs["filter"] = filter_expr
        result = ds.scanner(**scanner_kwargs).to_table()
        out: list[tuple[str, float]] = []
        q = query_vector.astype(np.float32)
        for i in range(result.num_rows):
            pk = result["primary_key"][i].as_py()
            if pk in exclude:
                continue
            d = np.array(result["delta"][i].as_py(), dtype=np.float32)
            out.append((pk, float(np.linalg.norm(d - q))))
            if len(out) >= k:
                break
        return out

    def find_nearest_trajectory(
        self,
        pattern_id: str,
        query_vector: np.ndarray,
        k: int,
        exclude_keys: set[str] | None = None,
    ) -> list[dict[str, Any]] | None:
        """ANN search over trajectory summary vectors.

        Returns None if the trajectory index does not exist for this pattern.
        Returns list of dicts with keys: primary_key, distance, displacement,
        num_slices, first_timestamp, last_timestamp. Sorted by distance ascending.
        """
        traj_path = self._base / "_gds_meta" / "trajectory" / f"{pattern_id}.lance"
        if not traj_path.exists():
            return None
        exclude = exclude_keys or set()
        k_fetch = (k + len(exclude) + 5) * 2
        ds = self._open(None, str(traj_path))
        result = ds.scanner(
            nearest={
                "column": "trajectory_vector",
                "q": query_vector.astype(np.float32).tolist(),
                "k": k_fetch,
            },
            columns=[
                "primary_key",
                "trajectory_vector",
                "displacement",
                "num_slices",
                "first_timestamp",
                "last_timestamp",
            ],
        ).to_table()
        q = query_vector.astype(np.float32)
        out: list[dict[str, Any]] = []
        for i in range(result.num_rows):
            pk = result["primary_key"][i].as_py()
            if pk in exclude:
                continue
            tv = np.array(result["trajectory_vector"][i].as_py(), dtype=np.float32)
            dist = float(np.linalg.norm(tv - q))
            out.append(
                {
                    "primary_key": pk,
                    "distance": dist,
                    "displacement": result["displacement"][i].as_py(),
                    "num_slices": result["num_slices"][i].as_py(),
                    "first_timestamp": result["first_timestamp"][i].as_py(),
                    "last_timestamp": result["last_timestamp"][i].as_py(),
                }
            )
            if len(out) >= k:
                break
        out.sort(key=lambda x: x["distance"])
        return out

    def resolve_primary_keys_by_edge(
        self,
        pattern_id: str,
        version: int,
        line_id: str | None,
        point_key: str,
    ) -> list[str] | None:
        """Resolve primary keys via geometry entity_keys LABEL_LIST index.

        Returns list of primary_keys whose entity_keys contain *point_key*.
        When *line_id* is given, further filters to rows where *point_key*
        occupies any of *line_id*'s relation slots (a line may be referenced by
        more than one relation, e.g. an account as both sender and receiver).

        Returns None if the geometry dataset doesn't exist or lacks
        entity_keys column (caller should fall back to full scan).
        Returns empty list if no matches found.
        """
        lance_dir = self._base / "geometry" / pattern_id / "data.lance"
        lance_path = str(lance_dir)
        if not lance_dir.exists():
            return None
        ds = self._open(pattern_id, lance_path)
        field_names = {f.name for f in ds.schema}
        if "entity_keys" not in field_names:
            return None  # No entity_keys column — caller should fall back
        # LABEL_LIST index: find rows where entity_keys contains point_key
        pk_escaped = point_key.replace("'", "''")
        filter_expr = f"array_contains(entity_keys, '{pk_escaped}')"
        if line_id is None:
            tbl = ds.scanner(
                filter=filter_expr,
                columns=["primary_key"],
            ).to_table()
            all_pks: list[str] = tbl.column("primary_key").to_pylist()
            return all_pks
        # Filter by specific line_id position in entity_keys
        sphere = self.read_sphere()
        pattern = sphere.patterns.get(pattern_id)
        if pattern is None:
            tbl = ds.scanner(
                filter=filter_expr,
                columns=["primary_key"],
            ).to_table()
            pattern_pks: list[str] = tbl.column("primary_key").to_pylist()
            return pattern_pks
        rel_indices = [i for i, rel in enumerate(pattern.relations) if rel.line_id == line_id]
        if not rel_indices:
            return []
        # Read matching rows and post-filter: keep rows where point_key sits in
        # ANY of line_id's relation slots. A line can appear in more than one
        # relation (e.g. an account as both transaction sender and receiver),
        # so a single rel_idx would silently drop polygons where point_key
        # occupies a non-first slot — the array_contains pre-filter already
        # matched it in any slot, and the full-scan fallback is any-slot too.
        tbl = ds.scanner(
            filter=filter_expr,
            columns=["primary_key", "entity_keys"],
        ).to_table()
        results = []
        for i in range(tbl.num_rows):
            ek = tbl["entity_keys"][i].as_py()
            if ek and any(idx < len(ek) and ek[idx] == point_key for idx in rel_indices):
                results.append(tbl["primary_key"][i].as_py())
        return results

    def read_temporal_centroids(
        self,
        pattern_id: str,
    ) -> list[dict[str, Any]] | None:
        """Read pre-computed temporal centroids.

        Returns None if the cache doesn't exist or was invalidated (no rows).
        """
        cache_path = self._base / "_gds_meta" / "temporal_centroids" / f"{pattern_id}.lance"
        if not cache_path.exists():
            return None
        ds = self._open(None, str(cache_path))
        table = ds.to_table()
        if table.num_rows == 0:
            return None
        result = []
        for i in range(table.num_rows):
            result.append(
                {
                    "window_start": table["window_start"][i].as_py(),
                    "window_end": table["window_end"][i].as_py(),
                    "centroid": table["centroid"][i].as_py(),
                    "entity_count": table["entity_count"][i].as_py(),
                    "anomaly_rate": table["anomaly_rate"][i].as_py(),
                }
            )
        return result

    # ── Edge table ──────────────────────────────────────────────

    def read_edges(
        self,
        pattern_id: str,
        from_keys: list[str] | None = None,
        to_keys: list[str] | None = None,
        timestamp_from: float | None = None,
        timestamp_to: float | None = None,
        columns: list[str] | None = None,
    ) -> pa.Table:
        """Read edge table with Lance BTREE-indexed push-down filters.

        Uses BTREE indexes on from_key/to_key for O(log n) lookups.
        MVCC: uses pinned Lance version when session isolation is active.

        Returns empty table with correct schema when dataset doesn't exist.
        """
        lance_path = self._base / "edges" / pattern_id / "data.lance"
        if not lance_path.exists():
            from hypertopos.storage._schemas import EDGE_TABLE_SCHEMA

            return pa.table(
                {f.name: pa.array([], type=f.type) for f in EDGE_TABLE_SCHEMA},
            )
        ds = self._open(f"edges:{pattern_id}", lance_path)

        # Build filter expression
        from hypertopos.storage._filters import keys_in

        parts: list[pc.Expression] = []
        if from_keys is not None:
            parts.append(keys_in("from_key", from_keys))
        if to_keys is not None:
            parts.append(keys_in("to_key", to_keys))
        if timestamp_from is not None:
            parts.append(pc.field("timestamp") >= timestamp_from)
        if timestamp_to is not None:
            parts.append(pc.field("timestamp") <= timestamp_to)

        filter_expr: pc.Expression | None = None
        for part in parts:
            filter_expr = part if filter_expr is None else filter_expr & part
        scanner = ds.scanner(columns=columns, filter=filter_expr)
        return scanner.to_table()

    def has_edge_table(self, pattern_id: str) -> bool:
        """Check if edge table exists for a pattern."""
        return (self._base / "edges" / pattern_id / "data.lance").exists()

    def read_contagion_stats(self, pattern_id: str) -> pa.Table | None:
        """Read precomputed per-entity contagion statistics.

        Returns None when no precomputed file exists (sphere built before this
        release). The scanner uses this to decide between the precomputed fast
        path and the legacy edge-table-replay fallback.
        """
        lance_path = self._base / "_gds_meta" / "contagion_stats" / f"{pattern_id}.lance"
        if not lance_path.exists():
            return None
        return self._open(None, str(lance_path)).to_table()

    def has_contagion_stats(self, pattern_id: str) -> bool:
        """Check whether a precomputed contagion stats table exists."""
        return (self._base / "_gds_meta" / "contagion_stats" / f"{pattern_id}.lance").exists()

    def edge_stats_cached(self, pattern_id: str) -> dict[str, Any] | None:
        """Return precomputed edge_stats JSON only — never falls back to a live scan.

        Build-time produces this cache; primitives that need a CHEAP guard
        (e.g. entity-type ratio check before scoring) call this rather than
        edge_table_stats, which can trigger an O(N) Lance scan when the cache
        is missing — defeating the purpose of a fast bail.
        """
        cache_path = self.meta_root / "_gds_meta" / "edge_stats" / f"{pattern_id}.json"
        if cache_path.exists():
            cached: dict[str, Any] = json.loads(cache_path.read_text())
            return cached
        return None

    def edge_table_stats(self, pattern_id: str) -> dict[str, Any] | None:
        """Quick statistics about the edge table. Returns None if not present."""
        # Try cached stats first (written at build time)
        cached = self.edge_stats_cached(pattern_id)
        if cached is not None:
            return cached
        # Fall back to live scan
        lance_path = self._base / "edges" / pattern_id / "data.lance"
        if not lance_path.exists():
            return None
        ds = self._open(f"edges:{pattern_id}", lance_path)
        row_count = ds.count_rows()
        if row_count == 0:
            return {"row_count": 0}
        tbl = ds.to_table(columns=["from_key", "to_key", "timestamp", "amount"])
        return {
            "row_count": row_count,
            "unique_from": pc.count_distinct(tbl["from_key"]).as_py(),
            "unique_to": pc.count_distinct(tbl["to_key"]).as_py(),
            "timestamp_min": float(pc.min(tbl["timestamp"]).as_py()),
            "timestamp_max": float(pc.max(tbl["timestamp"]).as_py()),
            "amount_min": float(pc.min(tbl["amount"]).as_py()),
            "amount_max": float(pc.max(tbl["amount"]).as_py()),
            "avg_out_degree": round(
                row_count / max(pc.count_distinct(tbl["from_key"]).as_py(), 1), 1
            ),
        }

    def read_calibration_tracker(
        self,
        pattern_id: str,
    ) -> CalibrationTracker | None:
        """Read calibration tracker from _gds_meta/calibration/{pattern_id}.json."""
        from hypertopos.engine.calibration import RESERVOIR_K, CalibrationTracker

        text = self.meta_file_text(f"calibration/{pattern_id}.json")
        if text is None:
            return None
        data = json.loads(text)

        # Backward compat: older trackers lack norm_reservoir fields
        raw_reservoir = data.get("norm_reservoir", [])
        norm_reservoir = np.empty(RESERVOIR_K, dtype=np.float32)
        k = min(len(raw_reservoir), RESERVOIR_K)
        if k > 0:
            norm_reservoir[:k] = np.array(raw_reservoir[:k], dtype=np.float32)
        norm_reservoir_count = data.get("norm_reservoir_count", k)

        return CalibrationTracker(
            calibrated_mu=np.array(data["calibrated_mu"], dtype=np.float32),
            calibrated_sigma=np.array(data["calibrated_sigma"], dtype=np.float32),
            calibrated_theta=np.array(data["calibrated_theta"], dtype=np.float32),
            calibrated_n=data["calibrated_n"],
            calibrated_at=datetime.fromisoformat(data["calibrated_at"]),
            running_n=data["running_n"],
            running_mean=np.array(data["running_mean"], dtype=np.float32),
            running_m2=np.array(data["running_m2"], dtype=np.float32),
            soft_threshold=data.get("soft_threshold", 0.05),
            hard_threshold=data.get("hard_threshold", 0.20),
            norm_reservoir=norm_reservoir,
            norm_reservoir_count=norm_reservoir_count,
        )
