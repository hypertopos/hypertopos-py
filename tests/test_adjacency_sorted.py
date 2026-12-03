# Copyright (C) 2026 Karol Kędzia
# Licensed under the Business Source License 1.1 (the "License");
# you may not use this file except in compliance with the License.
# See LICENSE.md in the repository root for full terms.
"""Adjacency opened from the key-sorted edge copies equals the one built from the edge table."""

from __future__ import annotations

import math
from collections import Counter
from pathlib import Path
from typing import Any

import lance
import numpy as np
import pyarrow as pa
import pytest

from hypertopos.engine.adjacency import AdjacencyIndex
from hypertopos.sphere import HyperSphere
from hypertopos.storage import _lance_branches as lb
from hypertopos.storage._schemas import EDGE_TABLE_SCHEMA
from hypertopos.storage.reader import GDSReader
from hypertopos.storage.writer import GDSWriter
from tests.conftest import FIXTURES_PATH, clone_sphere

PID = "customer_pattern"
ARTIFACTS = ("by_from", "by_to", "nodes")
NAN = float("nan")


def _edges(seed: int = 7, n: int = 400) -> pa.Table:
    """Edges with ties, NaN / null stamps, self-loops, null and NaN amounts."""
    rng = np.random.default_rng(seed)
    keys = [f"K{i}" for i in range(9)]
    stamps: list[float | None] = [1.0, 2.0, 2.0, 3.0, 5.0, 5.0, 8.0, NAN, None]
    amounts: list[float | None] = [10.0, 20.0, 5.0, None, NAN, 99.0, 0.0]
    rows: dict[str, list[Any]] = {c: [] for c in EDGE_TABLE_SCHEMA.names}
    for i in range(n):
        u = keys[int(rng.integers(len(keys)))]
        v = u if i % 11 == 0 else keys[int(rng.integers(len(keys)))]
        rows["from_key"].append(u)
        rows["to_key"].append(v)
        rows["event_key"].append(f"E{i:04d}")
        rows["timestamp"].append(stamps[int(rng.integers(len(stamps)))])
        rows["amount"].append(amounts[int(rng.integers(len(amounts)))])
    # One key that only receives, one that only sends, a self-loop-only key.
    for u, v in (("SRC", "K1"), ("K2", "SINK"), ("LOOP", "LOOP")):
        rows["from_key"].append(u)
        rows["to_key"].append(v)
        rows["event_key"].append(f"X{u}{v}")
        rows["timestamp"].append(4.0)
        rows["amount"].append(7.0)
    return pa.table(rows, schema=EDGE_TABLE_SCHEMA)


def _norm(value: Any) -> Any:
    if isinstance(value, float) and math.isnan(value):
        return "nan"
    if isinstance(value, (list, tuple)):
        return type(value)(_norm(v) for v in value)
    if isinstance(value, dict):
        return {k: _norm(v) for k, v in value.items()}
    return value


def _assert_same(adj: AdjacencyIndex, ref: AdjacencyIndex) -> None:
    nodes = ref.all_nodes()
    assert len(nodes) > 0
    assert adj.all_nodes() == nodes
    assert adj.node_count() == ref.node_count()
    assert adj.edge_count() == ref.edge_count()
    probe = sorted(nodes) + ["NOPE"]
    windows = [(None, None), (2.0, None), (None, 5.0), (2.0, 5.0), (5.0, 2.0), (2.0, 2.0)]
    for key in probe:
        assert _norm(adj.neighbors_out(key)) == _norm(ref.neighbors_out(key)), key
        assert _norm(adj.neighbors_in(key)) == _norm(ref.neighbors_in(key)), key
        for lo, hi in windows:
            out_cols = ("to_key", "timestamp", "amount", "event_key")
            in_cols = ("from_key", "timestamp", "amount", "event_key")
            assert _norm(adj.neighbors_out_window(key, lo, out_cols, hi)) == _norm(
                ref.neighbors_out_window(key, lo, out_cols, hi)
            ), (key, lo, hi)
            assert _norm(adj.neighbors_in_window(key, lo, in_cols, hi)) == _norm(
                ref.neighbors_in_window(key, lo, in_cols, hi)
            ), (key, lo, hi)
        assert adj.degree_out(key) == ref.degree_out(key)
        assert adj.degree_in(key) == ref.degree_in(key)
        assert adj.distinct_neighbors_out(key) == ref.distinct_neighbors_out(key), key
        assert adj.distinct_neighbors_in(key) == ref.distinct_neighbors_in(key), key
        got, want = adj.max_amount_out_excl_self(key), ref.max_amount_out_excl_self(key)
        assert _norm(got) == _norm(want), key
    pairs, ref_pairs = adj.pair_counts(), ref.pair_counts()
    for u in probe:
        for v in probe:
            assert pairs.get((u, v), 0) == ref_pairs.get((u, v), 0), (u, v)
    assert Counter(_norm(e) for e in adj.all_edges()) == Counter(_norm(e) for e in ref.all_edges())
    a_from, a_to = adj.all_edge_endpoints()
    r_from, r_to = ref.all_edge_endpoints()
    assert Counter(zip(a_from.to_pylist(), a_to.to_pylist(), strict=True)) == Counter(
        zip(r_from.to_pylist(), r_to.to_pylist(), strict=True)
    )


def _written(tmp_path: Path, table: pa.Table) -> GDSReader:
    GDSWriter(str(tmp_path)).write_edges(PID, table)
    return GDSReader(str(tmp_path))


def _forbid_from_lance(monkeypatch: pytest.MonkeyPatch) -> None:
    def _fail(*_a: Any, **_k: Any) -> AdjacencyIndex:
        raise AssertionError("expected the sorted-artifact path")

    monkeypatch.setattr(AdjacencyIndex, "from_lance", classmethod(_fail))


def _artifact_tables(base: Path) -> tuple[pa.Table, pa.Table, pa.Table]:
    root = base / "edges" / PID
    return tuple(  # type: ignore[return-value]
        lance.dataset(str(root / f"{name}.lance")).to_table() for name in ARTIFACTS
    )


@pytest.mark.parametrize("seed", [7, 11])
def test_sorted_open_equals_from_table(tmp_path: Path, monkeypatch, seed: int) -> None:
    reader = _written(tmp_path, _edges(seed))
    ref = AdjacencyIndex.from_table(reader.read_edges(PID))
    _forbid_from_lance(monkeypatch)
    _assert_same(reader.get_adjacency(PID), ref)


def test_write_edges_writes_the_three_artifacts(tmp_path: Path) -> None:
    _written(tmp_path, _edges())
    for name in ARTIFACTS:
        assert (tmp_path / "edges" / PID / f"{name}.lance").is_dir(), name


def test_pair_counts_mapping_supports_full_dict_operations(tmp_path: Path, monkeypatch) -> None:
    reader = _written(tmp_path, _edges())
    ref = AdjacencyIndex.from_table(reader.read_edges(PID)).pair_counts()
    _forbid_from_lance(monkeypatch)
    pairs = reader.get_adjacency(PID).pair_counts()
    assert pairs.get(("LOOP", "LOOP")) == 1
    assert pairs.get(("SINK", "K2"), 0) == 0
    assert ("K2", "SINK") in pairs
    assert ("SINK", "K2") not in pairs
    with pytest.raises(KeyError):
        pairs[("SINK", "K2")]
    assert len(pairs) == len(ref)
    assert dict(pairs.items()) == ref
    assert set(pairs.keys()) == set(ref)
    assert set(pairs) == set(ref)
    assert pairs == ref
    assert ref == pairs
    assert all(pairs[k] == v for k, v in ref.items())


def test_keys_iterate_in_sorted_order(tmp_path: Path, monkeypatch) -> None:
    reader = _written(tmp_path, _edges())
    _forbid_from_lance(monkeypatch)
    adj = reader.get_adjacency(PID)
    sources = list(dict.fromkeys(e[0] for e in adj.all_edges()))
    assert len(sources) > 1
    assert sources == sorted(sources)


def test_from_sorted_handles_chunked_columns(tmp_path: Path) -> None:
    table = _edges()
    _written(tmp_path, table)
    out_tbl, in_tbl, nodes_tbl = _artifact_tables(tmp_path)

    def _chunked(tbl: pa.Table) -> pa.Table:
        cuts = [0, 1, 37, 38, tbl.num_rows // 2, tbl.num_rows - 3, tbl.num_rows]
        return pa.concat_tables([tbl.slice(a, b - a) for a, b in zip(cuts, cuts[1:], strict=False)])

    adj = AdjacencyIndex.from_sorted(_chunked(out_tbl), _chunked(in_tbl), _chunked(nodes_tbl))
    _assert_same(adj, AdjacencyIndex.from_table(table))


def test_from_sorted_refuses_a_key_split_into_two_runs(tmp_path: Path) -> None:
    _written(tmp_path, _edges())
    out_tbl, in_tbl, nodes_tbl = _artifact_tables(tmp_path)
    broken = pa.concat_tables([out_tbl.slice(1), out_tbl.slice(0, 1)])
    with pytest.raises(ValueError, match="sorted"):
        AdjacencyIndex.from_sorted(broken, in_tbl, nodes_tbl)


def test_empty_edge_table_opens_empty(tmp_path: Path, monkeypatch) -> None:
    empty = pa.table({f.name: pa.array([], type=f.type) for f in EDGE_TABLE_SCHEMA})
    reader = _written(tmp_path, empty)
    _forbid_from_lance(monkeypatch)
    adj = reader.get_adjacency(PID)
    assert adj.edge_count() == 0
    assert adj.all_nodes() == set()
    assert adj.pair_counts() == {}


def test_rewrite_with_no_edges_replaces_old_artifacts(tmp_path: Path) -> None:
    _written(tmp_path, _edges())
    empty = pa.table({f.name: pa.array([], type=f.type) for f in EDGE_TABLE_SCHEMA})
    reader = _written(tmp_path, empty)
    assert reader.get_adjacency(PID).edge_count() == 0


def test_append_edges_reads_the_edge_table(tmp_path: Path) -> None:
    writer = GDSWriter(str(tmp_path))
    writer.write_edges(PID, _edges(7, 200))
    extra = _edges(11, 50)
    writer.append_edges(PID, extra)
    writer.create_edge_indexes(PID)
    reader = GDSReader(str(tmp_path))
    adj = reader.get_adjacency(PID)
    assert adj.edge_count() == 200 + 50 + 6
    _assert_same(adj, AdjacencyIndex.from_table(reader.read_edges(PID)))


# ── Session snapshot and branch pins ──


@pytest.fixture
def sphere_dir(tmp_path: Path) -> Path:
    return clone_sphere(FIXTURES_PATH, tmp_path / "s")


def _ref_from(table: pa.Table) -> AdjacencyIndex:
    return AdjacencyIndex.from_table(table)


def test_artifacts_have_pin_keys() -> None:
    assert lb._key_for(f"edges/{PID}/by_from.lance") == f"edges_by_from:{PID}"
    assert lb._key_for(f"edges/{PID}/by_to.lance") == f"edges_by_to:{PID}"
    assert lb._key_for(f"edges/{PID}/nodes.lance") == f"edges_nodes:{PID}"


def test_session_reads_artifacts_at_its_snapshot(sphere_dir: Path, monkeypatch) -> None:
    old, new = _edges(7, 120), _edges(11, 60)
    writer = GDSWriter(str(sphere_dir))
    writer.write_edges(PID, old)
    session = HyperSphere.open(str(sphere_dir)).session("a")
    writer.write_edges(PID, new)

    status = session.is_stale()
    assert status.stale
    for key in ("edges_by_from", "edges_by_to", "edges_nodes"):
        assert status.pinned_versions[f"{key}:{PID}"] != status.latest_versions[f"{key}:{PID}"]
    _forbid_from_lance(monkeypatch)
    _assert_same(session._reader.get_adjacency(PID), _ref_from(old))


def test_session_without_artifact_pins_does_not_mix_versions(sphere_dir: Path) -> None:
    old, new = _edges(7, 120), _edges(11, 60)
    writer = GDSWriter(str(sphere_dir))
    writer.write_edges(PID, old.slice(0, 100))
    writer.append_edges(PID, old.slice(100))  # the copies stop matching
    session = HyperSphere.open(str(sphere_dir)).session("a")
    writer.write_edges(PID, new)  # artifacts reappear after the snapshot

    _assert_same(session._reader.get_adjacency(PID), _ref_from(old))


def test_branch_reads_the_parent_artifacts(sphere_dir: Path, monkeypatch) -> None:
    old, new = _edges(7, 120), _edges(11, 60)
    writer = GDSWriter(str(sphere_dir))
    writer.write_edges(PID, old)
    info = lb.create_branch(sphere_dir, "exp")
    for key in ("edges_by_from", "edges_by_to", "edges_nodes"):
        assert info["datasets"][f"{key}:{PID}"] == lb.PARENT_PIN
    writer.write_edges(PID, new)

    sphere = HyperSphere.open(str(sphere_dir))
    _forbid_from_lance(monkeypatch)
    _assert_same(sphere.session("b", branch="exp")._reader.get_adjacency(PID), _ref_from(old))
    _assert_same(sphere.session("m")._reader.get_adjacency(PID), _ref_from(new))


# ── Stale copies never stand in for a newer edge table ──


def test_failed_rewrite_does_not_serve_the_previous_graph(tmp_path: Path, monkeypatch) -> None:
    from hypertopos.engine import adjacency as adjacency_mod

    old, new = _edges(7, 120), _edges(11, 60)
    writer = GDSWriter(str(tmp_path))
    writer.write_edges(PID, old)

    def _boom(_table: pa.Table) -> Any:
        raise MemoryError("simulated")

    monkeypatch.setattr(adjacency_mod, "sorted_adjacency_tables", _boom)
    with pytest.raises(MemoryError):
        writer.write_edges(PID, new)
    monkeypatch.undo()

    reader = GDSReader(str(tmp_path))
    _assert_same(reader.get_adjacency(PID), AdjacencyIndex.from_table(reader.read_edges(PID)))


def test_copies_from_another_edge_version_are_ignored(tmp_path: Path) -> None:
    old, new = _edges(7, 120), _edges(11, 60)
    writer = GDSWriter(str(tmp_path))
    writer.write_edges(PID, old)
    # An older writer that knows nothing of the copies rewrites only the edge table.
    data = str(tmp_path / "edges" / PID / "data.lance")
    lance.write_dataset(new, data, mode="overwrite")

    reader = GDSReader(str(tmp_path))
    _assert_same(reader.get_adjacency(PID), _ref_from(new))


def test_window_read_on_null_typed_timestamps() -> None:
    adj = AdjacencyIndex.from_edge_lists(
        ["a", "a"], ["b", "c"], [None, None], [1.0, 2.0], ["e1", "e2"]
    )
    assert adj.neighbors_out_window("a", ts_min=0.0, columns=("to_key",)) == {"to_key": []}
    assert adj.neighbors_out_window("a", columns=("to_key",)) == {"to_key": ["b", "c"]}


def test_session_opened_before_the_copies_existed_ignores_them(sphere_dir: Path) -> None:
    import shutil

    old, new = _edges(7, 120), _edges(11, 60)
    writer = GDSWriter(str(sphere_dir))
    writer.write_edges(PID, old)
    for name in ARTIFACTS:  # a sphere built before the copies existed
        shutil.rmtree(sphere_dir / "edges" / PID / f"{name}.lance")
    session = HyperSphere.open(str(sphere_dir)).session("a")
    writer.write_edges(PID, new)

    _assert_same(session._reader.get_adjacency(PID), _ref_from(old))
