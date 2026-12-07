# Copyright (C) 2026 Karol Kędzia
# Licensed under the Business Source License 1.1 (the "License");
# you may not use this file except in compliance with the License.
# See LICENSE.md in the repository root for full terms.
"""Timestamp handling in temporal bucketing and windowed derived dimensions."""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import pyarrow as pa

from hypertopos.builder.builder import GDSBuilder, _bucket_timestamps_us
from hypertopos.builder.derived import _apply_temporal_windowing


def _events() -> pa.Table:
    return pa.table(
        {
            "primary_key": ["e1", "e2", "e3", "e4"],
            "account": ["a", "a", "b", "a"],
            "ts": ["2022/09/01 00:08", None, "2022/09/02 10:00", "2022/09/03 00:00"],
        }
    )


def test_event_buckets_drop_rows_without_timestamp() -> None:
    table, buckets, n_buckets, min_ts, _, max_ts = GDSBuilder._parse_event_buckets(
        _events(), "ts", "1d"
    )
    assert table["primary_key"].to_pylist() == ["e1", "e3", "e4"]
    assert buckets.tolist() == [0, 1, 1]
    assert n_buckets == 2
    assert min_ts == 1661990880.0
    assert max_ts == 1662163200.0  # the last event, not the end of its window


def test_windowing_last_ignores_rows_without_timestamp() -> None:
    values, _ = _apply_temporal_windowing(
        _events(),
        pa.array(["a", "b"]),
        "account",
        "count",
        None,
        "ts",
        "1d",
        "last",
        "auto",
        99.0,
    )
    assert values.tolist() == [1.0, 1.0]


def test_bucket_timestamps_match_datetime_rounding() -> None:
    min_ts, win = 1661990880.123456, 1.0 / 3.0
    buckets = np.arange(300)
    as_datetimes = [datetime.fromtimestamp(min_ts + int(b) * win, tz=UTC) for b in buckets]
    expected = pa.array(as_datetimes, pa.timestamp("us", tz="UTC")).cast(pa.int64()).to_pylist()
    assert _bucket_timestamps_us(min_ts, win, buckets).tolist() == expected


def test_window_members_ignores_broadcast_dims() -> None:
    from hypertopos.builder.builder import _window_members

    # dims: [per-window count, broadcast static]
    tensor = np.array(
        [
            [[0.4, 0.7], [0.0, 0.7]],  # entity 0: active in w0, silent in w1
            [[0.2, 0.3], [0.5, 0.3]],  # entity 1: active in both
            [[0.0, 0.0], [0.0, 0.0]],  # entity 2: nothing at all
            [[0.6, 0.2], [0.6, 0.2]],  # entity 3: same activity in both windows
        ],
        dtype=np.float32,
    )
    varying = (tensor.max(axis=1) - tensor.min(axis=1)) > 0
    assert _window_members(tensor[:, 1, :], varying).tolist() == [False, True, False, True]
    assert _window_members(tensor[:, 0, :], varying).tolist() == [True, True, False, True]


def _centroid_rows(
    tmp_path, monkeypatch, *, chunked: bool, pipeline: bool = False, **pattern_kw
) -> list[dict]:
    """Build a 3-day sphere with one per-window dim and one broadcast static dim."""
    from hypertopos.storage.writer import GDSWriter

    # A trades every day, B on day 1 only, C on day 3 only.
    senders = [("A", 1), ("B", 1), ("A", 2), ("A", 3), ("C", 3)]
    events = pa.table(
        {
            "primary_key": [f"T{i}" for i in range(len(senders))],
            "from_account": [s for s, _ in senders],
            "ts": [datetime(2024, 1, d) for _, d in senders],
        }
    )
    accounts = pa.table({"primary_key": ["A", "B", "C"], "score": [5.0, 7.0, 9.0]})
    b = GDSBuilder("t", str(tmp_path / "sphere"))
    b.add_line("transactions", events, key_col="primary_key", source_id="t", role="event")
    b.add_line("accounts", accounts, key_col="primary_key", source_id="t", role="anchor")
    b.add_derived_dimension("accounts", "transactions", "from_account", "count", None, "n_tx")
    b.add_precomputed_dimension("accounts", "score")
    b.add_pattern("acct_pattern", "anchor", "accounts", relations=[], **pattern_kw)

    rows: list[dict] = []
    monkeypatch.setattr(
        GDSWriter, "write_temporal_centroids", lambda _self, _pid, c: rows.extend(c)
    )
    if chunked:
        monkeypatch.setattr(GDSBuilder, "_compute_chunk_size", staticmethod(lambda *a: 2))
    if pipeline:
        b.build(temporal_configs=[{"time_col": "ts", "time_window": "1d"}])
    else:
        b.build()
        b.build_temporal("ts", "1d")
    return rows


def test_centroid_counts_only_entities_active_in_window(tmp_path, monkeypatch) -> None:
    rows = _centroid_rows(tmp_path, monkeypatch, chunked=False)
    assert [r["entity_count"] for r in rows] == [2, 1, 2]


def test_centroid_counts_only_entities_active_in_window_chunked(tmp_path, monkeypatch) -> None:
    rows = _centroid_rows(tmp_path, monkeypatch, chunked=True)
    assert [r["entity_count"] for r in rows] == [2, 1, 2]


def test_centroid_anomaly_rate_only_without_calibrated_score(tmp_path, monkeypatch) -> None:
    # The theta rule is the verdict only on patterns without the calibrated score.
    rows = _centroid_rows(tmp_path / "cal", monkeypatch, chunked=False)
    assert rows and all("anomaly_rate" not in r for r in rows)
    rows = _centroid_rows(tmp_path / "pipe", monkeypatch, chunked=False, pipeline=True)
    assert rows and all("anomaly_rate" not in r for r in rows)
    rows = _centroid_rows(tmp_path / "gmm", monkeypatch, chunked=False, gmm_n_components=2)
    assert all(0.0 <= r["anomaly_rate"] <= 1.0 for r in rows)


def _data_end_sphere(tmp_path, *, pipeline: bool):
    """A 5-day sphere (1-day windows from the first event) whose last event is at
    noon of day 5: the last window holds half a day of data."""
    import json

    days = [(1, 0), (2, 0), (2, 6), (3, 0), (4, 0), (4, 6), (4, 9), (5, 12)]
    senders = [("A", d, h) for d, h in days] + [("B", 1, 0), ("B", 3, 0), ("C", 2, 0)]
    events = pa.table(
        {
            "primary_key": [f"T{i}" for i in range(len(senders))],
            "from_account": [s for s, _, _ in senders],
            "ts": [datetime(2024, 1, d, h) for _, d, h in senders],
        }
    )
    accounts = pa.table({"primary_key": ["A", "B", "C"], "score": [5.0, 7.0, 9.0]})
    path = tmp_path / "sphere"
    b = GDSBuilder("t", str(path))
    b.add_line("transactions", events, key_col="primary_key", source_id="t", role="event")
    b.add_line("accounts", accounts, key_col="primary_key", source_id="t", role="anchor")
    b.add_derived_dimension("accounts", "transactions", "from_account", "count", None, "n_tx")
    b.add_precomputed_dimension("accounts", "score")
    b.add_pattern("acct_pattern", "anchor", "accounts", relations=[])
    if pipeline:
        b.build(temporal_configs=[{"time_col": "ts", "time_window": "1d"}])
    else:
        b.build()
        b.build_temporal("ts", "1d")
    meta = json.loads((path / "_gds_meta" / "sphere.json").read_text())
    return path, meta["patterns"]["acct_pattern"]


def test_build_records_last_event_time_pipeline(tmp_path) -> None:
    _, pat = _data_end_sphere(tmp_path, pipeline=True)
    assert datetime.fromisoformat(pat["temporal_data_end"]) == datetime(2024, 1, 5, 12, tzinfo=UTC)


def test_build_temporal_records_last_event_time(tmp_path) -> None:
    _, pat = _data_end_sphere(tmp_path, pipeline=False)
    assert datetime.fromisoformat(pat["temporal_data_end"]) == datetime(2024, 1, 5, 12, tzinfo=UTC)


def test_drift_and_forecast_leave_out_window_past_data_end(tmp_path) -> None:
    from hypertopos.sphere import HyperSphere

    path, _ = _data_end_sphere(tmp_path, pipeline=True)
    nav = HyperSphere.open(str(path)).session("t").navigator()
    drift = nav.π9_attract_drift("acct_pattern", top_n=5, forecast_horizon=1)
    [a] = [r for r in drift if r["primary_key"] == "A"]
    # A is active on days 1-5; day 5 holds half a day of data and is left out.
    assert a["num_slices"] == 4
    assert a["last_timestamp"].startswith("2024-01-04")
    assert nav._temporal_data_end("acct_pattern") == datetime(2024, 1, 5, 12, tzinfo=UTC)
    solid = nav._engine.build_solid("A", "acct_pattern", nav._manifest)
    forecast = nav.solid_forecast(solid, "acct_pattern")
    assert forecast is not None
    day4 = next(s for s in solid.slices if s.timestamp.day == 4)
    assert forecast["last_slice_delta_norm"] == round(float(np.linalg.norm(day4.delta_snapshot)), 4)
    # Drift's forecast extrapolates from the same windows.
    assert a["drift_forecast"]["predicted_delta_norm"] == forecast["predicted_delta_norm"]
