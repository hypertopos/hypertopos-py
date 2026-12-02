# Copyright (C) 2026 Karol Kędzia
# Licensed under the Business Source License 1.1 (the "License");
# you may not use this file except in compliance with the License.
# See LICENSE.md in the repository root for full terms.
"""Aggregates read straight from the Lance datasets.

Operates on the modern ``entity_keys: list<string>`` event-pattern geometry
schema, where ``entity_keys[i]`` is the entity key for the ``i``-th declared
relation. The readers scan only the columns they need, take the positional
slots that correspond to ``group_by_line`` and stack them, matching the
historical edge-flatten semantics. Values (keys, thresholds) are passed as
Arrow data, never written into a query string.
"""

from __future__ import annotations

import math
import re
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from hypertopos.storage._lance_branches import Pin
from hypertopos.storage._lance_session import open_dataset

# Rows per scanned batch: large enough that a key filter builds its lookup
# only a few dozen times per million-row scan, small enough to bound the
# working set.
_SCAN_BATCH_ROWS = 131_072

_AGG_OP_MAP = {
    "sum": "sum",
    "avg": "mean",
    "min": "min",
    "max": "max",
}


def group_aggregate(table: pa.Table, keys: list[str], value_col: str, op: str) -> pa.Table:
    """``table.group_by(keys).aggregate([(value_col, op), (value_col, "count")])``
    whose float ``sum`` / ``mean`` do not depend on row order.

    The joins that feed the metric aggregates return rows in a different order
    on every call, and a float sum in a different order differs in its last
    digits. For a floating ``value_col`` a ``sum`` / ``mean`` is computed as
    the correctly rounded exact sum of each group (``math.fsum``), so the
    result depends only on the values in the group. Every other op or type
    goes to Arrow unchanged. Output columns and null handling match Arrow.
    """
    if op not in ("sum", "mean") or not pa.types.is_floating(table.schema.field(value_col).type):
        return table.group_by(keys).aggregate([(value_col, op), (value_col, "count")])

    encoded = [
        pc.dictionary_encode(table[key], null_encoding="encode").combine_chunks() for key in keys
    ]
    key_columns: dict[str, Any]
    if len(keys) == 1:
        # Dictionary indices already number the groups 0..G-1.
        group_of_row = encoded[0].indices.to_numpy().astype(np.int64)
        n_groups = len(encoded[0].dictionary)
        key_columns = {keys[0]: encoded[0].dictionary}
    else:
        codes = np.zeros(table.num_rows, dtype=np.int64)
        for enc in encoded:
            codes = codes * len(enc.dictionary) + enc.indices.to_numpy().astype(np.int64)
        _, first_row, group_of_row = np.unique(codes, return_index=True, return_inverse=True)
        n_groups = len(first_row)
        take = pa.array(first_row, type=pa.int64())
        key_columns = {key: table[key].take(take) for key in keys}

    values = table[value_col].combine_chunks()
    is_valid = pc.is_valid(values)
    group_of_value = group_of_row[is_valid.to_numpy(zero_copy_only=False)]
    present = values.filter(is_valid).to_numpy(zero_copy_only=False).astype(np.float64)
    # Narrow ints let numpy's stable sort use radix sort.
    narrow = np.uint16 if n_groups <= np.iinfo(np.uint16).max else np.uint32
    order = np.argsort(group_of_value.astype(narrow), kind="stable")
    present_sorted = present[order]
    counts = np.bincount(group_of_value, minlength=n_groups)
    bounds = np.concatenate(([0], np.cumsum(counts)))

    results: list[float | None] = []
    for g in range(n_groups):
        if counts[g] == 0:
            results.append(None)
            continue
        group_values = present_sorted[bounds[g] : bounds[g + 1]]
        try:
            total = math.fsum(group_values)
        except (OverflowError, ValueError):
            # The exact sum is not finite (overflow, or inf + -inf): sum the
            # sorted values so the inf / nan outcome is still order-independent.
            with np.errstate(over="ignore", invalid="ignore"):
                total = float(np.sort(group_values).sum())
        results.append(total if op == "sum" else total / int(counts[g]))

    columns = dict(key_columns)
    columns[f"{value_col}_{op}"] = pa.array(results, type=pa.float64())
    columns[f"{value_col}_count"] = pa.array(counts, type=pa.int64())
    return pa.table(columns)


# A column or line identifier that is safe to inline into a Lance filter
# without quoting. We require it to match this pattern to defend against
# identifier injection through user-controlled metric / pivot / prop column
# names.
_SQL_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _validate_sql_identifier(value: str) -> str:
    """Return *value* iff it is a safe SQL identifier, otherwise raise.

    Used for column names (``metric_col``, ``pivot_field``, ``prop_name``)
    that reach a Lance scan as identifiers (no surrounding quotes). The
    conservative pattern matches Arrow / Lance column-name conventions: ASCII
    letter or underscore start, then letters, digits, underscores. Anything
    outside that pattern raises so that an injection attempt — or an actual
    unusual column name — fails the query loudly.
    """
    if not isinstance(value, str):
        raise TypeError(f"_validate_sql_identifier: expected str, got {type(value).__name__}")
    if not _SQL_IDENT_RE.match(value):
        raise ValueError(
            f"_validate_sql_identifier: {value!r} is not a safe SQL identifier "
            f"(must match {_SQL_IDENT_RE.pattern})"
        )
    return value


def _line_positions(pattern: object, line_id: str) -> list[int]:
    """Return 1-based positions of *line_id* in the pattern's relations."""
    positions: list[int] = []
    for i, rel in enumerate(pattern.relations):  # type: ignore[attr-defined]
        if rel.line_id == line_id:
            positions.append(i + 1)
    return positions


def _open_geometry(geo_lance_path: str, lance_version: Pin | None) -> Any:
    """Open the geometry dataset at the session-pinned Lance version, if any."""
    ds = open_dataset(geo_lance_path)
    if lance_version is not None and lance_version != ds.latest_version:
        ds = ds.checkout_version(lance_version)
    return ds


def _open_points(points_lance_path: str) -> Any:
    """Open an event / property line's points dataset (versioned by directory)."""
    return open_dataset(points_lance_path)


def _entity_key_slot(entity_keys: pa.Array, position: int) -> pa.Array:
    """``entity_keys[position]`` (1-based) for every row; null where the list
    is null or has no such slot."""
    offsets = entity_keys.offsets.to_numpy()
    index = offsets[:-1] + (position - 1)
    missing = index >= offsets[1:]
    if entity_keys.null_count:
        missing |= ~entity_keys.is_valid().to_numpy(zero_copy_only=False)
    return entity_keys.values.take(pa.array(index, mask=missing))


def aggregate_count(
    geo_lance_path: str,
    pattern: object,
    group_by_line: str,
    *,
    lance_version: Pin | None = None,
) -> dict[str, int]:
    """COUNT(*) GROUP BY group_by_line over the ``entity_keys`` slots.

    For every relation slot in the pattern that points at ``group_by_line``,
    the scan reads ``entity_keys[slot]`` and stacks the per-slot rows. The
    count is how many times each entity key shows up across all slots —
    matches the legacy edge-flatten semantics one-to-one.

    Parameters
    ----------
    geo_lance_path
        Filesystem path to the event pattern's geometry Lance dataset
        (``geometry/{pattern_id}/data.lance``).
    pattern
        The Pattern model object — read for its ``relations`` list to resolve
        which positional slots in ``entity_keys`` belong to ``group_by_line``.
    group_by_line
        Line ID to group by (e.g. ``"accounts"``).

    Returns
    -------
    dict
        ``{group_key: count}``. Empty dict when ``group_by_line`` is not a
        declared relation of the pattern, or when the dataset is empty.
    """
    positions = _line_positions(pattern, group_by_line)
    if not positions:
        return {}

    ds = _open_geometry(geo_lance_path, lance_version)
    slots: list[pa.Array] = []
    for batch in ds.scanner(columns=["entity_keys"], batch_size=_SCAN_BATCH_ROWS).to_batches():
        entity_keys = batch["entity_keys"]
        slots.extend(_entity_key_slot(entity_keys, p) for p in positions)
    if not slots:
        return {}
    counted = pa.table({"k": pa.chunked_array(slots)}).group_by("k").aggregate([("k", "count")])
    counted = counted.filter(pc.is_valid(counted["k"]))
    return dict(zip(counted["k"].to_pylist(), counted["k_count"].to_pylist(), strict=True))


def _empty_edge_pairs() -> pa.Table:
    return pa.table(
        {
            "primary_key": pa.array([], type=pa.string()),
            "k": pa.array([], type=pa.string()),
        }
    )


def _scan_edge_pairs(
    ds: Any,
    positions: list[int],
    key_filters: list[tuple[list[int] | None, pa.Array]],
) -> pa.Table:
    """One ``(primary_key, k)`` row per polygon and slot in *positions*.

    *key_filters* are AND-ed: ``(None, keys)`` keeps polygons whose
    ``primary_key`` is in *keys*; ``(slots, keys)`` keeps polygons with one of
    *keys* in at least one of *slots*. Rows come out slot by slot, in dataset
    order within a slot.
    """
    needed = sorted(set(positions) | {p for slots, _ in key_filters for p in slots or []})
    pk_parts: list[pa.Array] = []
    k_parts: dict[int, list[pa.Array]] = {p: [] for p in positions}
    scanner = ds.scanner(columns=["primary_key", "entity_keys"], batch_size=_SCAN_BATCH_ROWS)
    for batch in scanner.to_batches():
        primary_key = batch["primary_key"]
        slot = {p: _entity_key_slot(batch["entity_keys"], p) for p in needed}
        keep = None
        for filter_slots, keys in key_filters:
            if filter_slots is None:
                passes = pc.is_in(primary_key, value_set=keys)
            else:
                passes = pc.is_in(slot[filter_slots[0]], value_set=keys)
                for p in filter_slots[1:]:
                    passes = pc.or_(passes, pc.is_in(slot[p], value_set=keys))
            keep = passes if keep is None else pc.and_(keep, passes)
        pk_parts.append(primary_key if keep is None else primary_key.filter(keep))
        for p in positions:
            k_parts[p].append(slot[p] if keep is None else slot[p].filter(keep))
    if not pk_parts:
        return _empty_edge_pairs()
    return pa.table(
        {
            "primary_key": pa.chunked_array(pk_parts * len(positions)),
            "k": pa.chunked_array([part for p in positions for part in k_parts[p]]),
        }
    )


def _read_geo_edge_pairs(
    geo_lance_path: str,
    pattern: object,
    group_by_line: str,
    *,
    lance_version: Pin | None = None,
) -> pa.Table:
    """Read (event_polygon_pk, group_key) pairs from the event geometry.

    Emits one row per (polygon, position) where the position belongs to a
    relation pointing at *group_by_line* — exactly mirrors the historical
    edge-flatten semantics for the entity_keys schema. Returns an Arrow table
    with columns ``primary_key`` (event polygon key) and ``k`` (entity key).
    Empty table when ``group_by_line`` has no matching slot in the pattern.
    """
    positions = _line_positions(pattern, group_by_line)
    if not positions:
        return _empty_edge_pairs()
    return _scan_edge_pairs(_open_geometry(geo_lance_path, lance_version), positions, [])


def _read_metric_pairs(
    ctx_lance_path: str,
    metric_col: str,
) -> pa.Table:
    """Stream ``(primary_key, <metric_col>)`` pairs from the event line points
    Lance dataset. Cast to float64 so downstream aggregates are numerically
    stable across int / float source columns.

    Validates ``metric_col`` is a safe identifier — the scanner raises on
    unknown columns, but the validation moves the error upstream.
    """
    metric_col = _validate_sql_identifier(metric_col)
    ds = _open_points(ctx_lance_path)
    batches = ds.scanner(columns=["primary_key", metric_col]).to_table()
    if batches.num_rows == 0:
        return pa.table(
            {
                "primary_key": pa.array([], type=pa.string()),
                metric_col: pa.array([], type=pa.float64()),
            }
        )
    return pa.table(
        {
            "primary_key": batches["primary_key"],
            metric_col: pc.cast(batches[metric_col], pa.float64()),
        }
    )


def _read_filtered_geo_edge_pairs(
    geo_lance_path: str,
    pattern: object,
    group_by_line: str,
    resolved_filters: list[tuple[str, set[str]]],
    event_line_id: str,
    *,
    lance_version: Pin | None = None,
) -> pa.Table:
    """Same as :func:`_read_geo_edge_pairs` but keeps only polygons that pass
    every ``(line_id, allowed_keys)`` filter.

    A filter on the event line itself constrains ``primary_key``. A filter on
    a relation line passes a polygon that has one of the keys in any of the
    ``entity_keys`` slots whose relation points at that line.
    """
    positions = _line_positions(pattern, group_by_line)
    if not positions:
        return _empty_edge_pairs()
    key_filters: list[tuple[list[int] | None, pa.Array]] = []
    for line, key_set in resolved_filters:
        if not key_set:
            return _empty_edge_pairs()
        keys = pa.array(sorted(key_set), type=pa.string())
        if line == event_line_id:
            key_filters.append((None, keys))
            continue
        filter_slots = _line_positions(pattern, line)
        if not filter_slots:
            return _empty_edge_pairs()
        key_filters.append((filter_slots, keys))
    return _scan_edge_pairs(_open_geometry(geo_lance_path, lance_version), positions, key_filters)


def find_anomalies(
    geo_lance_path: str,
    threshold: float,
    top_n: int,
    offset: int = 0,
    lance_version: Pin | None = None,
    min_confidence: float = 0.0,
) -> dict[str, Any]:
    """Top-N polygons by ``delta_norm`` above ``threshold``; equal norms are
    ordered by ``primary_key``.

    Returns ``{"keys": list[str], "delta_norms": list[float], "total_found": int}``,
    deduplicated on ``primary_key`` (keeping the highest ``delta_norm`` per key).
    ``total_found`` is the pre-dedup row count from the Lance scanner — the
    actual number of unique keys may be lower when duplicate primary_keys exist
    in the geometry table. Callers paging with ``offset`` should treat
    ``total_found`` as an upper bound, not an exact page count.
    Mirrors the historical subprocess find_anomalies output.

    When *min_confidence* > 0.0, only rows with ``anomaly_confidence >=
    min_confidence`` are included.
    """
    if not math.isfinite(threshold):
        raise ValueError(f"find_anomalies: threshold must be finite, got {threshold}")
    if top_n < 1:
        raise ValueError(f"find_anomalies: top_n must be >= 1, got {top_n}")
    if offset < 0:
        raise ValueError(f"find_anomalies: offset must be >= 0, got {offset}")

    ds = _open_geometry(geo_lance_path, lance_version)

    above = _at_least(ds, "delta_norm", threshold)
    if min_confidence > 0.0:
        above = above & _at_least(ds, "anomaly_confidence", min_confidence)

    total_found = ds.count_rows(filter=above)
    if total_found == 0 or offset >= total_found:
        return {"keys": [], "delta_norms": [], "total_found": total_found}

    k = offset + top_n
    rows = None
    if total_found > k:
        # Keys are read only for rows at or above the k-th largest norm.
        floor = _kth_largest_norm(ds, above, k)
        if floor is not None:
            rows = ds.scanner(
                columns=["primary_key", "delta_norm"],
                filter=above & _at_least(ds, "delta_norm", floor),
            ).to_table()
            if rows.num_rows < k:
                rows = None
    if rows is None:
        rows = ds.scanner(columns=["primary_key", "delta_norm"], filter=above).to_table()
    top = rows.take(
        pc.select_k_unstable(
            rows,
            k=k,
            sort_keys=[("delta_norm", "descending"), ("primary_key", "ascending")],
        )
    )
    seen: dict[str, float] = {}
    for pk, dn in zip(top["primary_key"].to_pylist(), top["delta_norm"].to_pylist(), strict=True):
        if pk not in seen or dn > seen[pk]:
            seen[pk] = float(dn)

    items = sorted(seen.items(), key=lambda kv: (-kv[1], kv[0]))
    paged = items[offset : offset + top_n]
    return {
        "keys": [k for k, _ in paged],
        "delta_norms": [v for _, v in paged],
        "total_found": total_found,
    }


def _at_least(ds: Any, column: str, value: float) -> Any:
    """``column >= value`` as a filter Lance can take on a float32 column too.

    A float64 bound that float32 cannot hold exactly is moved up to the next
    float32 value, which keeps exactly the same rows.
    """
    if ds.schema.field(column).type == pa.float32():
        bound = np.float32(value)
        if float(bound) < value:
            bound = np.nextafter(bound, np.float32(np.inf))
        return pc.field(column) >= pa.scalar(float(bound), pa.float32())
    return pc.field(column) >= value


def _kth_largest_norm(ds: Any, above: Any, k: int) -> float | None:
    """The k-th largest ``delta_norm`` among rows that pass ``above``, read
    from the norm column alone; ``None`` when fewer than ``k`` of them hold a
    number there.
    """
    best = np.empty(0, dtype=np.float64)
    for batch in ds.scanner(columns=["delta_norm"], filter=above).to_batches():
        norms = batch.column("delta_norm").to_numpy(zero_copy_only=False).astype(np.float64)
        norms = norms[~np.isnan(norms)]
        if norms.size == 0:
            continue
        best = np.concatenate([best, norms])
        if best.size >= k:
            best = np.partition(best, best.size - k)[best.size - k :]
    return float(best.min()) if best.size >= k else None


def find_calibrated_anomalies(
    geo_lance_path: str,
    top_n: int,
    offset: int = 0,
    lance_version: Pin | None = None,
) -> dict[str, Any]:
    """Top-N anomalous polygons of a calibrated-score pattern.

    Rows with ``is_anomaly`` ordered by ``conformal_p`` ascending, then
    ``anomaly_score`` descending, then ``primary_key``. Within one calibration
    the two orders agree; across calibrations (rows ingested later score
    without the event axis) only the p-value is comparable. A key repeated in
    the table keeps its best anomalous row in that order. Returns ``{"keys",
    "anomaly_scores", "total_found"}`` with ``total_found`` = number of
    anomalous rows (an upper bound on unique keys).
    """
    if top_n < 1:
        raise ValueError(f"find_calibrated_anomalies: top_n must be >= 1, got {top_n}")
    if offset < 0:
        raise ValueError(f"find_calibrated_anomalies: offset must be >= 0, got {offset}")
    ds = _open_geometry(geo_lance_path, lance_version)
    flagged = pc.field("is_anomaly")
    total_found = ds.count_rows(filter=flagged)
    if total_found == 0 or offset >= total_found:
        return {"keys": [], "anomaly_scores": [], "total_found": total_found}
    rows = ds.scanner(
        columns=["primary_key", "conformal_p", "anomaly_score"], filter=flagged
    ).to_table()
    # A null p-value carries no evidence (p = 1), as on the in-process path.
    rows = rows.set_column(
        rows.schema.get_field_index("conformal_p"),
        "conformal_p",
        pc.fill_null(pc.cast(rows["conformal_p"], pa.float64()), 1.0),
    )
    top = rows.take(
        pc.select_k_unstable(
            rows,
            k=offset + top_n,
            sort_keys=[
                ("conformal_p", "ascending"),
                ("anomaly_score", "descending"),
                ("primary_key", "ascending"),
            ],
        )
    )
    best: dict[str, tuple[float, float]] = {}
    for pk, p, score in zip(
        top["primary_key"].to_pylist(),
        top["conformal_p"].to_pylist(),
        top["anomaly_score"].to_pylist(),
        strict=True,
    ):
        row = (float(p), -float(score))
        if pk not in best or row < best[pk]:
            best[pk] = row
    paged = sorted(best.items(), key=lambda kv: (kv[1], kv[0]))[offset : offset + top_n]
    return {
        "keys": [k for k, _ in paged],
        "anomaly_scores": [-v[1] for _, v in paged],
        "total_found": total_found,
    }


def aggregate_percentile(
    geo_lance_path: str,
    ctx_lance_path: str,
    pattern: object,
    group_by_line: str,
    metric_col: str,
    percentile: float,
    *,
    lance_version: Pin | None = None,
) -> tuple[dict[str, float], dict[str, int]]:
    """Per-group percentile of ``metric_col`` GROUP BY group_by_line.

    Reads ``(polygon_pk, group_key)`` pairs from the geometry, joins them
    against ``(polygon_pk, metric_col)`` from the event line points, and takes
    the exact percentile of each group with linear interpolation between the
    two nearest values — the same result as ``numpy.percentile`` on the
    group's values.
    """
    if not (0.0 <= percentile <= 1.0):
        raise ValueError(f"aggregate_percentile: percentile must be in [0, 1], got {percentile}")
    metric_col = _validate_sql_identifier(metric_col)

    geo_pairs = _read_geo_edge_pairs(
        geo_lance_path, pattern, group_by_line, lance_version=lance_version
    )
    if geo_pairs.num_rows == 0:
        return {}, {}

    metric_pairs = _read_metric_pairs(ctx_lance_path, metric_col)
    if metric_pairs.num_rows == 0:
        return {}, {}

    joined = geo_pairs.join(
        metric_pairs,
        keys="primary_key",
        join_type="inner",
    )
    valid = pc.and_(pc.is_valid(joined[metric_col]), pc.is_valid(joined["k"]))
    filtered = joined.filter(valid)
    if filtered.num_rows == 0:
        return {}, {}

    groups = pc.dictionary_encode(filtered["k"]).combine_chunks()
    codes = groups.indices.to_numpy()
    values = pc.cast(filtered[metric_col], pa.float64()).combine_chunks().to_numpy()
    order = pc.sort_indices(
        pa.table({"group": codes, "value": values}),
        sort_keys=[("group", "ascending"), ("value", "ascending")],
    ).to_numpy()
    ordered = values[order]
    sizes = np.bincount(codes, minlength=len(groups.dictionary))
    starts = np.concatenate(([0], np.cumsum(sizes)[:-1]))
    # numpy's linear-interpolation percentile, for all groups at once.
    rank = sizes * percentile + (1.0 - percentile) - 1.0
    rank = np.clip(rank, 0.0, sizes - 1.0)
    below = np.floor(rank).astype(np.int64)
    above = np.minimum(below + 1, sizes - 1)
    weight = rank - below
    low = ordered[starts + below]
    high = ordered[starts + above]
    step = high - low
    result = np.where(weight >= 0.5, high - step * (1.0 - weight), low + step * weight)
    # NaN sorts last in its group; a group holding one has no percentile, as in numpy.
    result = np.where(np.isnan(ordered[starts + sizes - 1]), np.nan, result)
    keys = groups.dictionary.to_pylist()
    metrics = dict(zip(keys, result.tolist(), strict=True))
    counts = dict(zip(keys, sizes.tolist(), strict=True))
    return metrics, counts


def aggregate_property(
    geo_lance_path: str,
    prop_lance_path: str,
    pattern: object,
    group_by_line: str,
    prop_line_id: str,
    prop_name: str,
    distinct: bool = False,
    ctx_lance_path: str | None = None,
    metric_col: str | None = None,
    agg_fn: str | None = None,
    *,
    lance_version: Pin | None = None,
    event_line_id: str | None = None,
) -> dict[str, Any]:
    """Group-by-property aggregation: GROUP BY (group_by_line, prop_value).

    The property value is read from a separate line's points dataset by
    looking up each polygon's relation to ``prop_line_id`` and joining the
    resulting key against ``prop_lance_path[primary_key, prop_name]``. When
    ``distinct=True``, returns the count of distinct group_keys per prop_val.

    When ``ctx_lance_path`` + ``metric_col`` + ``agg_fn`` are supplied, also
    aggregates a metric column per (group_key, prop_val) cell.

    Returns a dict shaped like the legacy ``_property_aggregate_tables`` output:
    either ``{"results": [...]}`` or ``{"distinct_results": {...}}``.

    When ``prop_line_id`` is ``event_line_id`` the property belongs to the
    event itself and is looked up by the polygon's own primary key.
    """
    prop_name = _validate_sql_identifier(prop_name)

    geo_pairs_g = _read_geo_edge_pairs(
        geo_lance_path, pattern, group_by_line, lance_version=lance_version
    )
    if geo_pairs_g.num_rows == 0:
        return {"distinct_results": {}} if distinct else {"results": []}

    if prop_line_id == group_by_line:
        # Single-line case: prop_entity is the same as group_key
        joined_pe = geo_pairs_g.append_column(
            "prop_entity",
            geo_pairs_g["k"],
        )
    elif prop_line_id == event_line_id:
        joined_pe = geo_pairs_g.append_column("prop_entity", geo_pairs_g["primary_key"])
    else:
        geo_pairs_p = _read_geo_edge_pairs(
            geo_lance_path, pattern, prop_line_id, lance_version=lance_version
        )
        if geo_pairs_p.num_rows == 0:
            return {"distinct_results": {}} if distinct else {"results": []}
        # Join group-line and prop-line edges of the same polygon
        geo_pairs_p = geo_pairs_p.rename_columns(["primary_key", "prop_entity"])
        joined_pe = geo_pairs_g.join(
            geo_pairs_p,
            keys="primary_key",
            join_type="inner",
        )

    prop_ds = _open_points(prop_lance_path)
    prop_table = prop_ds.scanner(
        columns=["primary_key", prop_name],
    ).to_table()
    if prop_table.num_rows == 0:
        return {"distinct_results": {}} if distinct else {"results": []}
    prop_lookup = pa.table(
        {
            "prop_entity": prop_table["primary_key"],
            "prop_val": pc.cast(prop_table[prop_name], pa.string()),
        }
    )

    enriched = joined_pe.join(
        prop_lookup,
        keys="prop_entity",
        join_type="inner",
    )
    valid = pc.and_(pc.is_valid(enriched["k"]), pc.is_valid(enriched["prop_val"]))
    f = enriched.filter(valid)
    if f.num_rows == 0:
        return {"distinct_results": {}} if distinct else {"results": []}

    if distinct:
        result = f.group_by("prop_val").aggregate([("k", "count_distinct")])
        return {
            "distinct_results": {
                row["prop_val"]: row["k_count_distinct"] for row in result.to_pylist()
            },
        }

    if agg_fn and ctx_lance_path and metric_col:
        if agg_fn not in _AGG_OP_MAP:
            raise ValueError(
                f"aggregate_property: agg_fn must be one of {sorted(_AGG_OP_MAP)}, got {agg_fn!r}"
            )
        metric_pairs = _read_metric_pairs(ctx_lance_path, metric_col)
        f = f.join(metric_pairs, keys="primary_key", join_type="inner")
        f = f.filter(pc.is_valid(f[metric_col]))
        if f.num_rows == 0:
            return {"results": []}
        arrow_op = _AGG_OP_MAP[agg_fn]
        result = group_aggregate(f, ["k", "prop_val"], metric_col, arrow_op)
        metric_field = f"{metric_col}_{arrow_op}"
        count_field = f"{metric_col}_count"
        return {
            "results": [
                {
                    "group_key": r["k"],
                    "prop_val": r["prop_val"],
                    "count": int(r[count_field]),
                    "metric": (float(r[metric_field]) if r[metric_field] is not None else None),
                }
                for r in result.to_pylist()
            ],
        }

    result = f.group_by(["k", "prop_val"]).aggregate([("k", "count")])
    return {
        "results": [
            {
                "group_key": r["k"],
                "prop_val": r["prop_val"],
                "count": int(r["k_count"]),
            }
            for r in result.to_pylist()
        ],
    }


def aggregate_pivot(
    geo_lance_path: str,
    event_lance_path: str,
    pattern: object,
    group_by_line: str,
    pivot_field: str,
    ctx_lance_path: str | None = None,
    metric_col: str | None = None,
    agg_fn: str | None = None,
    *,
    lance_version: Pin | None = None,
) -> list[dict[str, Any]]:
    """Pivot aggregation: GROUP BY (group_key, pivot_val) over the
    event geometry.

    The pivot_field is read from the event line points dataset and joined onto
    each polygon by ``primary_key``. When ``ctx_lance_path`` + ``metric_col`` +
    ``agg_fn`` are supplied the result also carries the requested metric
    aggregate per (group_key, pivot_val) cell; otherwise it returns count only.

    Returns a list of dicts shaped like the legacy
    ``_pivot_aggregate_tables`` output:
    ``[{group_key, pivot_val, count[, metric]}, ...]``.
    """
    pivot_field = _validate_sql_identifier(pivot_field)

    geo_pairs = _read_geo_edge_pairs(
        geo_lance_path, pattern, group_by_line, lance_version=lance_version
    )
    if geo_pairs.num_rows == 0:
        return []

    event_ds = _open_points(event_lance_path)
    event_table = event_ds.scanner(
        columns=["primary_key", pivot_field],
    ).to_table()
    if event_table.num_rows == 0:
        return []
    event_pivot = pa.table(
        {
            "primary_key": event_table["primary_key"],
            "pivot_val": pc.cast(event_table[pivot_field], pa.string()),
        }
    )

    joined = geo_pairs.join(
        event_pivot,
        keys="primary_key",
        join_type="inner",
    )
    valid = pc.and_(pc.is_valid(joined["k"]), pc.is_valid(joined["pivot_val"]))

    if agg_fn and ctx_lance_path and metric_col:
        if agg_fn not in _AGG_OP_MAP:
            raise ValueError(
                f"aggregate_pivot: agg_fn must be one of {sorted(_AGG_OP_MAP)}, got {agg_fn!r}"
            )
        metric_pairs = _read_metric_pairs(ctx_lance_path, metric_col)
        joined = joined.join(
            metric_pairs,
            keys="primary_key",
            join_type="inner",
        )
        valid = pc.and_(valid, pc.is_valid(joined[metric_col]))
        f = joined.filter(valid)
        if f.num_rows == 0:
            return []
        arrow_op = _AGG_OP_MAP[agg_fn]
        result = group_aggregate(f, ["k", "pivot_val"], metric_col, arrow_op)
        metric_field = f"{metric_col}_{arrow_op}"
        count_field = f"{metric_col}_count"
        rows: list[dict[str, Any]] = []
        for r in result.to_pylist():
            rows.append(
                {
                    "group_key": r["k"],
                    "pivot_val": r["pivot_val"],
                    "count": int(r[count_field]),
                    "metric": float(r[metric_field]) if r[metric_field] is not None else None,
                }
            )
        return rows

    f = joined.filter(valid)
    if f.num_rows == 0:
        return []
    result = f.group_by(["k", "pivot_val"]).aggregate([("k", "count")])
    rows = []
    for r in result.to_pylist():
        rows.append(
            {
                "group_key": r["k"],
                "pivot_val": r["pivot_val"],
                "count": int(r["k_count"]),
            }
        )
    return rows


def aggregate_filtered_metric(
    geo_lance_path: str,
    ctx_lance_path: str,
    pattern: object,
    group_by_line: str,
    metric_col: str,
    agg_fn: str,
    resolved_filters: list[tuple[str, set[str]]],
    event_line_id: str,
    *,
    lance_version: Pin | None = None,
) -> tuple[dict[str, float], dict[str, int]]:
    """Same shape as :func:`aggregate_metric` but pre-filters polygons by
    a list of ``(line_id, allowed_keys)`` constraints. Each filter is
    checked against the matching ``entity_keys`` positions while the geometry
    is scanned, so only the polygons that pass every filter reach the join
    with the metric column.
    """
    if agg_fn not in _AGG_OP_MAP:
        raise ValueError(
            f"aggregate_filtered_metric: agg_fn must be one of "
            f"{sorted(_AGG_OP_MAP)}, got {agg_fn!r}"
        )

    geo_pairs = _read_filtered_geo_edge_pairs(
        geo_lance_path,
        pattern,
        group_by_line,
        resolved_filters,
        event_line_id,
        lance_version=lance_version,
    )
    if geo_pairs.num_rows == 0:
        return {}, {}

    metric_pairs = _read_metric_pairs(ctx_lance_path, metric_col)
    if metric_pairs.num_rows == 0:
        return {}, {}

    joined = geo_pairs.join(
        metric_pairs,
        keys="primary_key",
        join_type="inner",
    )
    valid = pc.and_(pc.is_valid(joined[metric_col]), pc.is_valid(joined["k"]))
    filtered = joined.filter(valid)
    if filtered.num_rows == 0:
        return {}, {}

    arrow_op = _AGG_OP_MAP[agg_fn]
    result = group_aggregate(filtered, ["k"], metric_col, arrow_op)
    metric_field = f"{metric_col}_{arrow_op}"
    count_field = f"{metric_col}_count"
    metrics: dict[str, float] = {}
    counts: dict[str, int] = {}
    k_col = result["k"]
    m_col = result[metric_field]
    c_col = result[count_field]
    for i in range(result.num_rows):
        k = k_col[i].as_py()
        if k is None:
            continue
        metrics[k] = float(m_col[i].as_py())
        counts[k] = int(c_col[i].as_py())
    return metrics, counts


def aggregate_metric(
    geo_lance_path: str,
    ctx_lance_path: str,
    pattern: object,
    group_by_line: str,
    metric_col: str,
    agg_fn: str,
    *,
    lance_version: Pin | None = None,
) -> tuple[dict[str, float], dict[str, int]]:
    """sum / avg / min / max GROUP BY group_by_line.

    Two-step pipeline:

    1. A scan of the event geometry returns ``(primary_key, k)`` pairs —
       one per (polygon, position) where the position points at
       ``group_by_line``. Only ``primary_key`` and ``entity_keys`` are read.
    2. Lance scanner on the event line points returns ``(primary_key,
       metric_col)`` pairs.
    3. PyArrow hash-joins the two on ``primary_key``, group-bys ``k``, and
       runs the requested aggregate. Both inputs are projection-pruned and
       small relative to the full geometry / event tables, so the join +
       aggregate fit comfortably in memory even on million-row patterns.

    Parameters
    ----------
    geo_lance_path
        Filesystem path to ``geometry/{event_pattern}/data.lance``.
    ctx_lance_path
        Filesystem path to ``points/{event_line}/v={version}/data.lance``.
    pattern
        Pattern model object — read for ``relations`` to resolve which
        ``entity_keys`` positions belong to ``group_by_line``.
    group_by_line, metric_col
        The aggregate input.
    agg_fn
        One of ``"sum"``, ``"avg"``, ``"min"``, ``"max"``.

    Returns
    -------
    metrics, counts
        ``(metrics, counts)`` where ``metrics[k]`` is the aggregate value for
        group key ``k`` and ``counts[k]`` is how many edges contributed.
    """
    if agg_fn not in _AGG_OP_MAP:
        raise ValueError(
            f"aggregate_metric: agg_fn must be one of {sorted(_AGG_OP_MAP)}, got {agg_fn!r}"
        )

    geo_pairs = _read_geo_edge_pairs(
        geo_lance_path, pattern, group_by_line, lance_version=lance_version
    )
    if geo_pairs.num_rows == 0:
        return {}, {}

    metric_pairs = _read_metric_pairs(ctx_lance_path, metric_col)
    if metric_pairs.num_rows == 0:
        return {}, {}

    joined = geo_pairs.join(
        metric_pairs,
        keys="primary_key",
        join_type="inner",
    )
    valid = pc.and_(pc.is_valid(joined[metric_col]), pc.is_valid(joined["k"]))
    filtered = joined.filter(valid)
    if filtered.num_rows == 0:
        return {}, {}

    arrow_op = _AGG_OP_MAP[agg_fn]
    result = group_aggregate(filtered, ["k"], metric_col, arrow_op)
    metric_field = f"{metric_col}_{arrow_op}"
    count_field = f"{metric_col}_count"
    metrics: dict[str, float] = {}
    counts: dict[str, int] = {}
    k_col = result["k"]
    m_col = result[metric_field]
    c_col = result[count_field]
    for i in range(result.num_rows):
        k = k_col[i].as_py()
        if k is None:
            continue
        metrics[k] = float(m_col[i].as_py())
        counts[k] = int(c_col[i].as_py())
    return metrics, counts
