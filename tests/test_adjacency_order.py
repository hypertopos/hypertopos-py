"""Per-key neighbour lists are in timestamp order, ties in edge-table order,
on every build — whatever order the grouping hands rows back in."""

from __future__ import annotations

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pytest

from hypertopos.engine.adjacency import AdjacencyIndex


def _edge_table(n: int = 6000, n_keys: int = 40, n_chunks: int = 6) -> pa.Table:
    rng = np.random.default_rng(11)
    keys = np.array([f"K{i:02d}" for i in range(n_keys)])
    m = n // n_chunks
    batches = [
        pa.record_batch(
            {
                "from_key": pa.array(keys[rng.integers(0, n_keys, m)]),
                "to_key": pa.array(keys[rng.integers(0, n_keys, m)]),
                # Coarse timestamps: many ties.
                "timestamp": pa.array(rng.integers(0, 50, m).astype(np.float64)),
                "amount": pa.array(rng.random(m)),
                "event_key": pa.array([f"E{c}-{j}" for j in range(m)]),
            }
        )
        for c in range(n_chunks)
    ]
    return pa.Table.from_batches(batches)


def _expected(table: pa.Table, key_col: str) -> dict[str, list[str]]:
    """event_key order per key: timestamp ascending, ties in table row order."""
    rows = table.to_pylist()
    order = sorted(range(len(rows)), key=lambda i: (rows[i]["timestamp"], i))
    out: dict[str, list[str]] = {}
    for i in order:
        out.setdefault(rows[i][key_col], []).append(rows[i]["event_key"])
    return out


def _actual(adj: AdjacencyIndex) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    out = {k: [e[3] for e in adj.neighbors_out(k)] for k in adj._out_key_to_idx}
    inn = {k: [e[3] for e in adj.neighbors_in(k)] for k in adj._in_key_to_idx}
    return out, inn


@pytest.fixture
def scrambling_group_by(monkeypatch: pytest.MonkeyPatch) -> None:
    """Grouping hands rows back in an arbitrary order, as threaded grouping can."""
    import pyarrow.acero as acero

    original = acero._group_by
    rng = np.random.default_rng(5)

    def group_by(table: pa.Table, *args, **kwargs):  # type: ignore[no-untyped-def]
        shuffled = table.take(pa.array(rng.permutation(table.num_rows)))
        return original(shuffled, *args, **kwargs)

    monkeypatch.setattr(acero, "_group_by", group_by)


def test_lists_ordered_even_when_grouping_scrambles_rows(scrambling_group_by: None) -> None:
    table = _edge_table()
    out, inn = _actual(AdjacencyIndex.from_table(table))
    assert out == _expected(table, "from_key")
    assert inn == _expected(table, "to_key")


def test_repeated_builds_identical_and_time_ordered() -> None:
    table = _edge_table()
    expected = (_expected(table, "from_key"), _expected(table, "to_key"))
    for _ in range(5):
        adj = AdjacencyIndex.from_table(table)
        assert _actual(adj) == expected
        for grouped in (adj._out_grouped, adj._in_grouped):
            ts = grouped["timestamp_list"].combine_chunks()
            vals = pc.list_flatten(ts).to_numpy()
            parents = pc.list_parent_indices(ts).to_numpy()
            assert not ((np.diff(vals) < 0) & (np.diff(parents) == 0)).any()


def _with_missing_stamps(table: pa.Table) -> pa.Table:
    ts = table["timestamp"].to_numpy().copy()
    ts[::7] = np.nan
    missing = np.zeros(len(ts), dtype=bool)
    missing[3::11] = True
    return table.set_column(
        table.schema.get_field_index("timestamp"), "timestamp", pa.array(ts, mask=missing)
    )


def _row_filter(edges: list, ts_min: float | None, ts_max: float | None) -> list[tuple]:
    """(key, event_key) in list order, as the window read promises: no bounds
    keeps every row; any bound drops null and NaN stamps."""
    if ts_min is None and ts_max is None:
        return [(e[0], e[3]) for e in edges]
    return [
        (e[0], e[3])
        for e in edges
        if e[1] is not None
        and e[1] == e[1]
        and (ts_min is None or e[1] >= ts_min)
        and (ts_max is None or e[1] <= ts_max)
    ]


@pytest.mark.parametrize(
    "bounds",
    [(None, None), (10.0, None), (None, 20.0), (10.0, 20.0), (20.0, 10.0), (-1.0, 99.0)],
)
def test_window_reads_match_a_row_filter_with_nan_and_null_stamps(
    bounds: tuple[float | None, float | None],
) -> None:
    ts_min, ts_max = bounds
    adj = AdjacencyIndex._from_table(_with_missing_stamps(_edge_table(n=900, n_keys=8)))
    for key in adj._out_key_to_idx:
        got = adj.neighbors_out_window(
            key, ts_min=ts_min, ts_max=ts_max, columns=("to_key", "event_key")
        )
        want = _row_filter(adj.neighbors_out(key), ts_min, ts_max)
        assert list(zip(got["to_key"], got["event_key"], strict=True)) == want
    for key in adj._in_key_to_idx:
        got = adj.neighbors_in_window(
            key, ts_min=ts_min, ts_max=ts_max, columns=("from_key", "event_key")
        )
        want = _row_filter(adj.neighbors_in(key), ts_min, ts_max)
        assert list(zip(got["from_key"], got["event_key"], strict=True)) == want


def test_window_reads_take_an_inclusive_upper_bound() -> None:
    table = _edge_table(n=600, n_keys=8, n_chunks=2)
    adj = AdjacencyIndex._from_table(table)
    rows = table.to_pylist()
    stamps = {r["timestamp"] for r in rows}
    assert {10.0, 20.0} <= stamps
    assert min(stamps) < 10.0 and max(stamps) > 20.0
    for key in sorted({r["from_key"] for r in rows}):
        got = adj.neighbors_out_window(key, ts_min=10.0, ts_max=20.0, columns=("event_key",))
        want = [
            r["event_key"] for r in rows if r["from_key"] == key and 10.0 <= r["timestamp"] <= 20.0
        ]
        assert sorted(got["event_key"]) == sorted(want)
    for key in sorted({r["to_key"] for r in rows}):
        got = adj.neighbors_in_window(key, ts_min=10.0, ts_max=20.0, columns=("event_key",))
        want = [
            r["event_key"] for r in rows if r["to_key"] == key and 10.0 <= r["timestamp"] <= 20.0
        ]
        assert sorted(got["event_key"]) == sorted(want)
