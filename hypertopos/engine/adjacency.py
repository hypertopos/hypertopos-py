# Copyright (C) 2026 Karol Kędzia
# Licensed under the Business Source License 1.1 (the "License");
# you may not use this file except in compliance with the License.
# See LICENSE.md in the repository root for full terms.
from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import pyarrow as pa


EdgeTuple = tuple[str, float, float, str]


class _LazyEdgeMap:
    """Dict-like view over one direction of an AdjacencyIndex.

    Supports ``key in map``, ``map[key]``, ``map.get(key, default)``,
    ``map.keys()``, ``map.items()``, ``map.values()``, ``len(map)``,
    ``bool(map)``, and iteration — all without materializing the full
    edge list upfront.
    """

    __slots__ = ("_adj", "_kind")

    def __init__(self, adj: AdjacencyIndex, kind: str) -> None:
        self._adj = adj
        self._kind = kind

    def _idx_map(self) -> dict[str, int]:
        return self._adj._out_key_to_idx if self._kind == "out" else self._adj._in_key_to_idx

    def _mat(self, key: str) -> list[EdgeTuple]:
        if self._kind == "out":
            return self._adj._materialize_out(key)
        return self._adj._materialize_in(key)

    def __contains__(self, key: object) -> bool:
        return key in self._idx_map()

    def __bool__(self) -> bool:
        return bool(self._idx_map())

    def __len__(self) -> int:
        return len(self._idx_map())

    def __iter__(self) -> Iterator[str]:
        return iter(self._idx_map())

    def keys(self) -> Any:
        return self._idx_map().keys()

    def get(self, key: str, default: Any = None) -> Any:
        return self._mat(key) if key in self._idx_map() else default

    def __getitem__(self, key: str) -> list[EdgeTuple]:
        if key not in self._idx_map():
            raise KeyError(key)
        return self._mat(key)

    def items(self) -> Iterator[tuple[str, list[EdgeTuple]]]:
        for k in self._idx_map():
            yield k, self._mat(k)

    def values(self) -> Iterator[list[EdgeTuple]]:
        for k in self._idx_map():
            yield self._mat(k)


def temporal_bisect(
    edges: list[tuple[Any, ...]],
    ts_from: float | None,
    ts_to: float | None,
    ts_index: int = 1,
) -> list[tuple[Any, ...]]:
    """Bisect-based temporal filter on sorted edge lists."""
    from bisect import bisect_left, bisect_right

    if not edges:
        return []
    lo = bisect_left(edges, ts_from, key=lambda e: e[ts_index]) if ts_from is not None else 0
    hi = bisect_right(edges, ts_to, key=lambda e: e[ts_index]) if ts_to is not None else len(edges)
    return edges[lo:hi]


def _order_lists(grouped: pa.Table) -> pa.Table:
    """Sort every list column of ``grouped`` within each group by ``_row_list``,
    then drop ``_row_list``."""
    import numpy as np
    import pyarrow as pa
    import pyarrow.compute as pc

    rows = grouped["_row_list"].combine_chunks()
    order = pc.sort_indices(
        pa.table({"g": pc.list_parent_indices(rows), "r": pc.list_flatten(rows)}),
        sort_keys=[("g", "ascending"), ("r", "ascending")],
    )
    lengths = pc.list_value_length(rows).to_numpy(zero_copy_only=False)
    offsets = pa.array(np.concatenate([[0], np.cumsum(lengths)]).astype(np.int32))
    columns = {}
    for name in grouped.column_names:
        if name == "_row_list":
            continue
        col = grouped[name]
        if name.endswith("_list"):
            values = pc.list_flatten(col.combine_chunks()).take(order)
            col = pa.ListArray.from_arrays(offsets, values)
        columns[name] = col
    return pa.table(columns)


class _LazyPairCounts(Mapping[tuple[str, str], int]):
    """Edge count per ``(from_key, to_key)`` pair, self-loops included.

    A lookup counts the out-edges of its source once, on first use; iterating,
    ``len`` or comparing builds the whole mapping.
    """

    def __init__(self, to_lists: Any, key_to_idx: dict[str, int]) -> None:
        self._to_lists = to_lists
        self._key_to_idx = key_to_idx
        self._by_source: dict[str, dict[str, int]] = {}
        self._full: dict[tuple[str, str], int] | None = None

    def _source(self, source: str) -> dict[str, int]:
        counts = self._by_source.get(source)
        if counts is None:
            counts = {}
            idx = self._key_to_idx.get(source)
            if idx is not None:
                for target in self._to_lists[idx].as_py():
                    counts[target] = counts.get(target, 0) + 1
            self._by_source[source] = counts
        return counts

    def _all(self) -> dict[tuple[str, str], int]:
        if self._full is None:
            self._full = {
                (source, target): count
                for source in self._key_to_idx
                for target, count in self._source(source).items()
            }
        return self._full

    def get(self, key: Any, default: Any = None) -> Any:
        try:
            source, target = key
        except (TypeError, ValueError):
            return default
        return self._source(source).get(target, default)

    def __contains__(self, key: object) -> bool:
        return self.get(key) is not None

    def __getitem__(self, key: tuple[str, str]) -> int:
        count = self.get(key)
        if count is None:
            raise KeyError(key)
        return int(count)

    def __iter__(self) -> Iterator[tuple[str, str]]:
        return iter(self._all())

    def __len__(self) -> int:
        return len(self._all())


def sorted_adjacency_tables(edges: pa.Table) -> tuple[pa.Table, pa.Table, pa.Table]:
    """The edge rows sorted by ``from_key`` and by ``to_key``, and per-node stats.

    Each copy is sorted by (key, timestamp, row position in ``edges``), with
    timestamps finite ascending, then NaN, then null: the per-key order
    :meth:`AdjacencyIndex.from_table` gives. The node table has every key
    (sorted), its distinct out- and in-neighbour counts and its largest
    out-amount, all without self-loops (null when the key has no such amount).
    """
    import numpy as np
    import pyarrow as pa
    import pyarrow.compute as pc

    numbered = edges.append_column("_row", pa.array(np.arange(edges.num_rows, dtype=np.int64)))

    def _by(key: str) -> pa.Table:
        order = pc.sort_indices(
            numbered,
            sort_keys=[(key, "ascending"), ("timestamp", "ascending"), ("_row", "ascending")],
        )
        return edges.take(order)

    from_keys = edges["from_key"].combine_chunks()
    to_keys = edges["to_key"].combine_chunks()
    keys = pc.unique(pa.concat_arrays([from_keys, to_keys]))
    keys = keys.take(pc.sort_indices(keys))

    pairs = edges.group_by(["from_key", "to_key"]).aggregate([])
    pairs = pairs.filter(pc.not_equal(pairs["from_key"], pairs["to_key"]))
    distinct_out = pairs.group_by("from_key").aggregate([("to_key", "count")])
    distinct_in = pairs.group_by("to_key").aggregate([("from_key", "count")])
    with_amount = edges.filter(
        pc.and_(
            pc.not_equal(edges["from_key"], edges["to_key"]),
            pc.is_valid(edges["amount"]),
        )
    )
    max_amount = with_amount.group_by("from_key").aggregate([("amount", "max")])

    def _aligned(names: pa.ChunkedArray, values: pa.ChunkedArray) -> np.ndarray:
        out = np.zeros(len(keys), dtype=np.int64)
        idx = pc.index_in(names, value_set=keys).to_numpy(zero_copy_only=False)
        out[idx] = values.to_numpy(zero_copy_only=False)
        return out

    max_values = np.zeros(len(keys), dtype=np.float64)
    has_max = np.zeros(len(keys), dtype=bool)
    if max_amount.num_rows:
        idx = pc.index_in(max_amount["from_key"], value_set=keys).to_numpy(zero_copy_only=False)
        max_values[idx] = max_amount["amount_max"].to_numpy(zero_copy_only=False)
        has_max[idx] = True
    nodes = pa.table(
        {
            "key": keys,
            "distinct_out": _aligned(distinct_out["from_key"], distinct_out["to_key_count"]),
            "distinct_in": _aligned(distinct_in["to_key"], distinct_in["from_key_count"]),
            "max_amount_out": pa.array(max_values, mask=~has_max),
        }
    )
    return _by("from_key"), _by("to_key"), nodes


def _grouped_from_sorted(
    table: pa.Table, key_col: str, columns: tuple[str, ...]
) -> tuple[pa.Table, dict[str, int]]:
    """List view of a table sorted by ``key_col``: one row per key run."""
    import numpy as np
    import pyarrow as pa
    import pyarrow.compute as pc

    encoded = pc.run_end_encode(table[key_col].combine_chunks())
    run_keys = encoded.values
    key_to_idx = {k: i for i, k in enumerate(run_keys.to_pylist())}
    if len(key_to_idx) != len(run_keys):
        raise ValueError(
            f"edge copy sorted by {key_col!r} has a key in more than one run; "
            "the sorted adjacency is stale or corrupt, rebuild the sphere"
        )
    run_ends = encoded.run_ends.to_numpy(zero_copy_only=False)
    offsets = pa.array(np.concatenate([[0], run_ends]).astype(np.int32))
    grouped = {key_col: run_keys}
    for name in columns:
        grouped[f"{name}_list"] = pa.ListArray.from_arrays(offsets, table[name].combine_chunks())
    return pa.table(grouped), key_to_idx


@dataclass
class AdjacencyIndex:
    """Directed adjacency index with O(1) per-key lookup.

    Internal storage is a pair of pyarrow Tables produced by
    ``Table.group_by(col).aggregate([(c, "list")])``. Per-key edge tuples
    are materialized lazily on first call to ``neighbors_out`` /
    ``neighbors_in`` and cached in-instance for the session.
    """

    _out_grouped: pa.Table = field(repr=False)
    _out_key_to_idx: dict[str, int] = field(repr=False)
    _in_grouped: pa.Table = field(repr=False)
    _in_key_to_idx: dict[str, int] = field(repr=False)
    _nodes: set[str] = field(repr=False)
    _edge_count: int = 0
    _pair_counts: Mapping[tuple[str, str], int] | None = field(default=None, repr=False)
    _out_cache: dict[str, list[EdgeTuple]] = field(default_factory=dict, repr=False)
    _in_cache: dict[str, list[EdgeTuple]] = field(default_factory=dict, repr=False)
    _out_distinct_count: dict[str, int] = field(default_factory=dict, repr=False)
    _in_distinct_count: dict[str, int] = field(default_factory=dict, repr=False)
    _out_max_amount_excl_self: dict[str, float] = field(default_factory=dict, repr=False)
    _sorted_out_keys: list[str] | None = field(default=None, repr=False)
    _window_views: dict[str, dict[str, Any]] = field(default_factory=dict, repr=False)

    def sorted_out_keys(self) -> list[str]:
        """Every key with outgoing edges, sorted; computed once per index."""
        if self._sorted_out_keys is None:
            self._sorted_out_keys = sorted(self._out_key_to_idx)
        return self._sorted_out_keys

    @property
    def _out(self) -> _LazyEdgeMap:
        return _LazyEdgeMap(self, "out")

    @property
    def _in(self) -> _LazyEdgeMap:
        return _LazyEdgeMap(self, "in")

    @classmethod
    def from_edge_lists(
        cls,
        from_keys: list[str],
        to_keys: list[str],
        timestamps: list[float],
        amounts: list[float],
        event_keys: list[str],
    ) -> AdjacencyIndex:
        if not from_keys:
            return cls._empty()
        import pyarrow as pa

        tbl = pa.table(
            {
                "from_key": from_keys,
                "to_key": to_keys,
                "timestamp": timestamps,
                "amount": amounts,
                "event_key": event_keys,
            }
        )
        return cls._from_table(tbl)

    @classmethod
    def from_lance(cls, reader: Any, pattern_id: str) -> AdjacencyIndex:
        return cls.from_table(reader.read_edges(pattern_id))

    @classmethod
    def from_table(cls, table: pa.Table) -> AdjacencyIndex:
        """Index over an edge table (``from_key``, ``to_key``, ``timestamp``,
        ``amount``, ``event_key``), built as ``from_lance`` builds it."""
        if table.num_rows == 0:
            return cls._empty()
        return cls._from_table(table)

    @classmethod
    def from_sorted(
        cls, out_table: pa.Table, in_table: pa.Table, nodes: pa.Table
    ) -> AdjacencyIndex:
        """Index over the key-sorted edge copies and node stats a build writes
        (see :func:`sorted_adjacency_tables`); same content as :meth:`from_table`,
        keys in sorted order. Raises ``ValueError`` when a copy is not sorted
        by its key."""
        if out_table.num_rows == 0:
            return cls._empty()
        import numpy as np
        import pyarrow.compute as pc

        out_grouped, out_key_to_idx = _grouped_from_sorted(
            out_table, "from_key", ("to_key", "timestamp", "amount", "event_key")
        )
        in_grouped, in_key_to_idx = _grouped_from_sorted(
            in_table, "to_key", ("from_key", "timestamp", "amount", "event_key")
        )
        keys = nodes["key"].to_pylist()

        def _counts(column: str) -> dict[str, int]:
            values = nodes[column].to_numpy(zero_copy_only=False)
            idx = np.flatnonzero(values)
            return dict(zip([keys[i] for i in idx], values[idx].tolist(), strict=True))

        has_max = pc.is_valid(nodes["max_amount_out"]).to_numpy(zero_copy_only=False)
        max_idx = np.flatnonzero(has_max)
        max_values = nodes["max_amount_out"].to_numpy(zero_copy_only=False)
        return cls(
            _out_grouped=out_grouped,
            _out_key_to_idx=out_key_to_idx,
            _in_grouped=in_grouped,
            _in_key_to_idx=in_key_to_idx,
            _nodes=set(keys),
            _edge_count=out_table.num_rows,
            _pair_counts=_LazyPairCounts(out_grouped["to_key_list"], out_key_to_idx),
            _out_distinct_count=_counts("distinct_out"),
            _in_distinct_count=_counts("distinct_in"),
            _out_max_amount_excl_self=dict(
                zip([keys[i] for i in max_idx], max_values[max_idx].tolist(), strict=True)
            ),
        )

    @classmethod
    def _empty(cls) -> AdjacencyIndex:
        import pyarrow as pa

        empty_grouped = pa.table(
            {
                "from_key": pa.array([], type=pa.string()),
                "to_key_list": pa.array([], type=pa.list_(pa.string())),
                "timestamp_list": pa.array([], type=pa.list_(pa.float64())),
                "amount_list": pa.array([], type=pa.list_(pa.float64())),
                "event_key_list": pa.array([], type=pa.list_(pa.string())),
            }
        )
        empty_in = pa.table(
            {
                "to_key": pa.array([], type=pa.string()),
                "from_key_list": pa.array([], type=pa.list_(pa.string())),
                "timestamp_list": pa.array([], type=pa.list_(pa.float64())),
                "amount_list": pa.array([], type=pa.list_(pa.float64())),
                "event_key_list": pa.array([], type=pa.list_(pa.string())),
            }
        )
        return cls(
            _out_grouped=empty_grouped,
            _out_key_to_idx={},
            _in_grouped=empty_in,
            _in_key_to_idx={},
            _nodes=set(),
            _edge_count=0,
            _pair_counts={},  # eagerly empty (matches eager population in _from_table)
        )

    @classmethod
    def _from_table(cls, tbl: pa.Table) -> AdjacencyIndex:
        # Per-key list ordering = timestamp ascending, ties in input row
        # order. The table is sorted by timestamp (stable) and numbered, but
        # the threaded `list` aggregator does not keep row order within a
        # group, so each list is re-sorted by that row number afterwards.
        import numpy as np
        import pyarrow as pa

        sorted_tbl = tbl.sort_by("timestamp")
        sorted_tbl = sorted_tbl.append_column("_row", pa.array(np.arange(sorted_tbl.num_rows)))

        # Two independent group_by aggregations on the same sorted_tbl —
        # parallelize via ThreadPoolExecutor. pyarrow's group_by releases the
        # GIL during the C++ aggregation kernel, so two concurrent threads
        # actually run in parallel and we cut serial 13s wall-clock to
        # max(per-direction) ~7s. Trade-off: peak RAM during the parallel
        # block is ~2x the per-direction allocation (both group_by results
        # live in memory simultaneously) — on AML HI-small (5M edges) ~1 GB.
        from concurrent.futures import ThreadPoolExecutor

        def _build_out_grouped() -> pa.Table:
            return _order_lists(
                sorted_tbl.group_by("from_key").aggregate(
                    [
                        ("to_key", "list"),
                        ("timestamp", "list"),
                        ("amount", "list"),
                        ("event_key", "list"),
                        ("_row", "list"),
                    ]
                )
            )

        def _build_in_grouped() -> pa.Table:
            return _order_lists(
                sorted_tbl.group_by("to_key").aggregate(
                    [
                        ("from_key", "list"),
                        ("timestamp", "list"),
                        ("amount", "list"),
                        ("event_key", "list"),
                        ("_row", "list"),
                    ]
                )
            )

        with ThreadPoolExecutor(max_workers=2) as executor:
            future_out = executor.submit(_build_out_grouped)
            future_in = executor.submit(_build_in_grouped)
            out_grouped = future_out.result()
            in_grouped = future_in.result()

        out_keys = out_grouped["from_key"].to_pylist()
        out_key_to_idx = {k: i for i, k in enumerate(out_keys)}
        in_keys = in_grouped["to_key"].to_pylist()
        in_key_to_idx = {k: i for i, k in enumerate(in_keys)}

        import pyarrow.compute as pc

        # Single all-pairs aggregate — includes self-loops (matches legacy pair_counts semantic)
        all_pairs = sorted_tbl.group_by(["from_key", "to_key"]).aggregate([("event_key", "count")])
        fk_list = all_pairs["from_key"].to_pylist()
        tk_list = all_pairs["to_key"].to_pylist()
        count_list = all_pairs["event_key_count"].to_pylist()

        pair_counts_dict: dict[tuple[str, str], int] = {}
        out_distinct_count: dict[str, int] = {}
        in_distinct_count: dict[str, int] = {}
        for fk, tk, c in zip(fk_list, tk_list, count_list, strict=True):
            pair_counts_dict[(fk, tk)] = c
            if fk != tk:
                out_distinct_count[fk] = out_distinct_count.get(fk, 0) + 1
                in_distinct_count[tk] = in_distinct_count.get(tk, 0) + 1

        # Max amount per from_key, excluding self-loops, ignoring null amounts
        non_self_with_amount = sorted_tbl.filter(
            pc.and_(
                pc.not_equal(sorted_tbl["from_key"], sorted_tbl["to_key"]),
                pc.is_valid(sorted_tbl["amount"]),
            )
        )
        max_amount_grouped = non_self_with_amount.group_by("from_key").aggregate(
            [("amount", "max")]
        )
        out_max_amount_excl_self: dict[str, float] = dict(
            zip(
                max_amount_grouped["from_key"].to_pylist(),
                max_amount_grouped["amount_max"].to_pylist(),
                strict=True,
            )
        )

        nodes: set[str] = set(out_keys) | set(in_keys)
        return cls(
            _out_grouped=out_grouped,
            _out_key_to_idx=out_key_to_idx,
            _in_grouped=in_grouped,
            _in_key_to_idx=in_key_to_idx,
            _nodes=nodes,
            _edge_count=tbl.num_rows,
            _pair_counts=pair_counts_dict,
            _out_distinct_count=out_distinct_count,
            _in_distinct_count=in_distinct_count,
            _out_max_amount_excl_self=out_max_amount_excl_self,
        )

    def _materialize_out(self, key: str) -> list[EdgeTuple]:
        cached = self._out_cache.get(key)
        if cached is not None:
            return cached
        idx = self._out_key_to_idx.get(key)
        if idx is None:
            self._out_cache[key] = []
            return []
        to_keys = self._out_grouped["to_key_list"][idx].as_py()
        timestamps = self._out_grouped["timestamp_list"][idx].as_py()
        amounts = self._out_grouped["amount_list"][idx].as_py()
        event_keys = self._out_grouped["event_key_list"][idx].as_py()
        edges = list(zip(to_keys, timestamps, amounts, event_keys, strict=False))
        self._out_cache[key] = edges
        return edges

    def _materialize_in(self, key: str) -> list[EdgeTuple]:
        cached = self._in_cache.get(key)
        if cached is not None:
            return cached
        idx = self._in_key_to_idx.get(key)
        if idx is None:
            self._in_cache[key] = []
            return []
        from_keys = self._in_grouped["from_key_list"][idx].as_py()
        timestamps = self._in_grouped["timestamp_list"][idx].as_py()
        amounts = self._in_grouped["amount_list"][idx].as_py()
        event_keys = self._in_grouped["event_key_list"][idx].as_py()
        edges = list(zip(from_keys, timestamps, amounts, event_keys, strict=False))
        self._in_cache[key] = edges
        return edges

    def neighbors_out(
        self,
        key: str,
        ts_from: float | None = None,
        ts_to: float | None = None,
    ) -> list[EdgeTuple]:
        edges = self._materialize_out(key)
        if ts_from is None and ts_to is None:
            return edges
        return self._temporal_slice(edges, ts_from, ts_to)

    def neighbors_in(
        self,
        key: str,
        ts_from: float | None = None,
        ts_to: float | None = None,
    ) -> list[EdgeTuple]:
        edges = self._materialize_in(key)
        if ts_from is None and ts_to is None:
            return edges
        return self._temporal_slice(edges, ts_from, ts_to)

    def _window_view(self, side: str) -> dict[str, Any]:
        """Flat per-column values and list offsets of one side, built once.

        Each key's rows are in timestamp order (finite ascending, then NaN,
        then null), so a window is one contiguous run found by binary search.
        """
        view = self._window_views.get(side)
        if view is None:
            grouped = self._out_grouped if side == "out" else self._in_grouped
            view = {}
            for name in grouped.column_names:
                if name.endswith("_list"):
                    lists = grouped[name].combine_chunks()
                    view[name] = (lists.offsets.to_numpy(), lists.values)
            ts_offsets, ts_values = view["timestamp_list"]
            import pyarrow as pa

            stamps = ts_values.cast(pa.float64()).to_numpy(zero_copy_only=False)
            view["ts"] = (ts_offsets, stamps)
            self._window_views[side] = view
        return view

    def _window_read(
        self,
        side: str,
        idx: int,
        columns: tuple[str, ...],
        ts_min: float | None,
        ts_max: float | None,
    ) -> dict[str, list[Any]]:
        import numpy as np

        view = self._window_view(side)
        ts_offsets, ts = view["ts"]
        start = int(ts_offsets[idx])
        end = int(ts_offsets[idx + 1])
        lo, hi = 0, end - start
        if ts_min is not None or ts_max is not None:
            # Any bound drops null / NaN stamps, which sort last.
            stamps = ts[start:end]
            if ts_min is not None:
                lo = int(np.searchsorted(stamps, ts_min, side="left"))
            upper = np.inf if ts_max is None else ts_max
            hi = max(lo, int(np.searchsorted(stamps, upper, side="right")))
        result: dict[str, list[Any]] = {}
        for col in columns:
            offsets, values = view[f"{col}_list"]
            first = int(offsets[idx])
            result[col] = values.slice(first + lo, hi - lo).to_pylist()
        return result

    def neighbors_out_window(
        self,
        key: str,
        ts_min: float | None = None,
        columns: tuple[str, ...] = ("to_key", "timestamp"),
        ts_max: float | None = None,
    ) -> dict[str, list[Any]]:
        """Out-edges of `key`, optionally cut to `ts >= ts_min` and/or `ts <= ts_max`.

        Returns a dict mapping requested column name to a Python list. Caller
        iterates per-column without materializing per-row tuples. Unrequested
        columns (e.g. amount, event_key) are NEVER materialized.

        Faster than `neighbors_out` for callers that need only a subset of
        columns or a windowed slice — skips `as_py` on unused columns and finds
        the window by binary search over the time-ordered list. Always available cols:
        ``to_key``, ``timestamp``, ``amount``, ``event_key``.
        """
        valid = {"to_key", "timestamp", "amount", "event_key"}
        invalid = [c for c in columns if c not in valid]
        if invalid:
            raise ValueError(
                f"neighbors_out_window: unknown columns {invalid}; valid: {sorted(valid)}",
            )
        idx = self._out_key_to_idx.get(key)
        if idx is None:
            return {col: [] for col in columns}
        return self._window_read("out", idx, columns, ts_min, ts_max)

    def neighbors_in_window(
        self,
        key: str,
        ts_min: float | None = None,
        columns: tuple[str, ...] = ("from_key", "timestamp"),
        ts_max: float | None = None,
    ) -> dict[str, list[Any]]:
        """In-edges of `key`, optionally cut to `ts >= ts_min` and/or `ts <= ts_max`.

        Returns a dict mapping requested column name to a Python list. Caller
        iterates per-column without materializing per-row tuples. Unrequested
        columns (e.g. amount, event_key) are NEVER materialized.

        Faster than `neighbors_in` for callers that need only a subset of
        columns or a windowed slice — skips `as_py` on unused columns and finds
        the window by binary search over the time-ordered list. Always available cols:
        ``from_key``, ``timestamp``, ``amount``, ``event_key``.
        """
        valid = {"from_key", "timestamp", "amount", "event_key"}
        invalid = [c for c in columns if c not in valid]
        if invalid:
            raise ValueError(
                f"neighbors_in_window: unknown columns {invalid}; valid: {sorted(valid)}",
            )
        idx = self._in_key_to_idx.get(key)
        if idx is None:
            return {col: [] for col in columns}
        return self._window_read("in", idx, columns, ts_min, ts_max)

    def neighbors_all(
        self,
        key: str,
        ts_from: float | None = None,
        ts_to: float | None = None,
    ) -> list[EdgeTuple]:
        return self.neighbors_out(key, ts_from, ts_to) + self.neighbors_in(key, ts_from, ts_to)

    def degree_out(self, key: str) -> int:
        idx = self._out_key_to_idx.get(key)
        if idx is None:
            return 0
        return len(self._out_grouped["to_key_list"][idx])

    def degree_in(self, key: str) -> int:
        idx = self._in_key_to_idx.get(key)
        if idx is None:
            return 0
        return len(self._in_grouped["from_key_list"][idx])

    def distinct_neighbors_out(self, key: str) -> int:
        """Count of distinct out-neighbors excluding self-loops. O(1)."""
        return self._out_distinct_count.get(key, 0)

    def distinct_neighbors_in(self, key: str) -> int:
        """Count of distinct in-neighbors excluding self-loops. O(1)."""
        return self._in_distinct_count.get(key, 0)

    def max_amount_out_excl_self(self, key: str) -> float:
        """Max amount across out-edges excluding self-loops, ignoring null amounts.
        Returns 0.0 if key has no qualifying edge. O(1)."""
        return self._out_max_amount_excl_self.get(key, 0.0)

    def all_nodes(self) -> set[str]:
        return self._nodes

    def all_edges(self) -> Iterator[tuple[str, str, float, float, str]]:
        for src in self._out_key_to_idx:
            for tgt, ts, amt, ek in self._materialize_out(src):
                yield src, tgt, ts, amt, ek

    def all_edge_endpoints(self) -> tuple[pa.Array, pa.Array]:
        """``(from_keys, to_keys)`` of every edge, in :meth:`all_edges` order, as Arrow."""
        import pyarrow.compute as pc

        to_lists = self._out_grouped["to_key_list"].combine_chunks()
        from_keys = pc.take(
            self._out_grouped["from_key"].combine_chunks(), pc.list_parent_indices(to_lists)
        )
        return from_keys, pc.list_flatten(to_lists)

    def node_count(self) -> int:
        return len(self._nodes)

    def edge_count(self) -> int:
        return self._edge_count

    def pair_counts(self) -> Mapping[tuple[str, str], int]:
        if self._pair_counts is not None:
            return self._pair_counts
        counts: dict[tuple[str, str], int] = {}
        for src in self._out_key_to_idx:
            for tgt, _ts, _amt, _ek in self._materialize_out(src):
                key = (src, tgt)
                counts[key] = counts.get(key, 0) + 1
        self._pair_counts = counts
        return counts

    @staticmethod
    def _temporal_slice(
        edges: list[EdgeTuple],
        ts_from: float | None,
        ts_to: float | None,
    ) -> list[EdgeTuple]:
        return temporal_bisect(edges, ts_from, ts_to, ts_index=1)
