# Copyright (C) 2026 Karol Kędzia
# Licensed under the Business Source License 1.1 (the "License");
# you may not use this file except in compliance with the License.
# See LICENSE.md in the repository root for full terms.
"""Direct unit tests for the lance_sql_agg helpers.

These tests bypass the full aggregate engine wrapper and exercise each
helper against a tmp_path Lance dataset built by hand. The integration
side of things is covered by test_aggregation_engine.py and the MCP
tools tests; this file is the contract layer for the helpers themselves.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import lance
import numpy as np
import pyarrow as pa
import pytest

from hypertopos.engine.lance_sql_agg import (
    _validate_sql_identifier,
    aggregate_count,
    aggregate_filtered_metric,
    aggregate_metric,
    aggregate_percentile,
    aggregate_pivot,
    aggregate_property,
    find_anomalies,
)


@dataclass
class _Rel:
    line_id: str


@dataclass
class _Pat:
    relations: list


def _write_geo(path: Path, table: pa.Table) -> str:
    p = str(path / "geo.lance")
    lance.write_dataset(table, p, data_storage_version="2.2")
    return p


def _write_ctx(path: Path, table: pa.Table) -> str:
    p = str(path / "ctx.lance")
    lance.write_dataset(table, p, data_storage_version="2.2")
    return p


def _accounts_pattern() -> _Pat:
    return _Pat(
        relations=[
            _Rel("accounts"),  # entity_keys[1] = sender
            _Rel("accounts"),  # entity_keys[2] = receiver
            _Rel("currencies"),
        ]
    )


def _basic_geo_table() -> pa.Table:
    return pa.table(
        {
            "primary_key": ["t1", "t2", "t3", "t4"],
            "entity_keys": pa.array(
                [
                    ["A", "B", "USD"],
                    ["B", "C", "EUR"],
                    ["A", "C", "USD"],
                    ["A", "A", "USD"],
                ],
                type=pa.list_(pa.string()),
            ),
        }
    )


def _basic_ctx_table() -> pa.Table:
    return pa.table(
        {
            "primary_key": ["t1", "t2", "t3", "t4"],
            "amount": [10.0, 20.0, 30.0, 40.0],
        }
    )


# ── _line_positions ────────────────────────────────────────────────


class TestLinePositions:
    def test_empty_pattern_returns_empty(self):
        pat = _Pat(relations=[])
        from hypertopos.engine.lance_sql_agg import _line_positions

        assert _line_positions(pat, "anything") == []


# ── _validate_sql_identifier ──────────────────────────────────────────


class TestValidateSqlIdentifier:
    def test_passes_simple_alpha(self):
        assert _validate_sql_identifier("amount") == "amount"

    def test_passes_underscore_start(self):
        assert _validate_sql_identifier("_internal") == "_internal"

    def test_passes_alnum(self):
        assert _validate_sql_identifier("col_42_x") == "col_42_x"

    def test_rejects_digit_start(self):
        with pytest.raises(ValueError, match="not a safe SQL identifier"):
            _validate_sql_identifier("42col")

    def test_rejects_dash(self):
        with pytest.raises(ValueError, match="not a safe SQL identifier"):
            _validate_sql_identifier("col-name")

    def test_rejects_space(self):
        with pytest.raises(ValueError, match="not a safe SQL identifier"):
            _validate_sql_identifier("col name")

    def test_rejects_injection_attempt(self):
        with pytest.raises(ValueError, match="not a safe SQL identifier"):
            _validate_sql_identifier("amount; DROP TABLE x; --")

    def test_rejects_quote(self):
        with pytest.raises(ValueError, match="not a safe SQL identifier"):
            _validate_sql_identifier("a'b")

    def test_rejects_non_str(self):
        with pytest.raises(TypeError):
            _validate_sql_identifier(42)  # type: ignore[arg-type]


# ── aggregate_count ────────────────────────────────────────────────────


class TestAggregateCount:
    def test_basic_positional_union(self, tmp_path):
        geo_path = _write_geo(tmp_path, _basic_geo_table())
        result = aggregate_count(geo_path, _accounts_pattern(), "accounts")
        # A: t1[1], t3[1], t4[1], t4[2] = 4
        # B: t1[2], t2[1] = 2
        # C: t2[2], t3[2] = 2
        assert result == {"A": 4, "B": 2, "C": 2}

    def test_no_matching_relation_returns_empty(self, tmp_path):
        geo_path = _write_geo(tmp_path, _basic_geo_table())
        result = aggregate_count(geo_path, _accounts_pattern(), "merchants")
        assert result == {}

    def test_currencies_path_one_position(self, tmp_path):
        geo_path = _write_geo(tmp_path, _basic_geo_table())
        result = aggregate_count(geo_path, _accounts_pattern(), "currencies")
        assert result == {"USD": 3, "EUR": 1}


# ── aggregate_metric ───────────────────────────────────────────────────


class TestAggregateMetric:
    def test_sum_join_with_ctx(self, tmp_path):
        geo_path = _write_geo(tmp_path, _basic_geo_table())
        ctx_path = _write_ctx(tmp_path, _basic_ctx_table())
        metrics, counts = aggregate_metric(
            geo_path,
            ctx_path,
            _accounts_pattern(),
            "accounts",
            "amount",
            "sum",
        )
        # A: 10 + 30 + 40 + 40 = 120 (t4 contributes twice for A,A)
        # B: 10 + 20 = 30
        # C: 20 + 30 = 50
        assert metrics == {"A": 120.0, "B": 30.0, "C": 50.0}
        assert counts == {"A": 4, "B": 2, "C": 2}

    def test_avg(self, tmp_path):
        geo_path = _write_geo(tmp_path, _basic_geo_table())
        ctx_path = _write_ctx(tmp_path, _basic_ctx_table())
        metrics, _ = aggregate_metric(
            geo_path,
            ctx_path,
            _accounts_pattern(),
            "accounts",
            "amount",
            "avg",
        )
        assert metrics["A"] == pytest.approx(120.0 / 4)
        assert metrics["B"] == pytest.approx(15.0)

    def test_min_max(self, tmp_path):
        geo_path = _write_geo(tmp_path, _basic_geo_table())
        ctx_path = _write_ctx(tmp_path, _basic_ctx_table())
        m_min, _ = aggregate_metric(
            geo_path,
            ctx_path,
            _accounts_pattern(),
            "accounts",
            "amount",
            "min",
        )
        m_max, _ = aggregate_metric(
            geo_path,
            ctx_path,
            _accounts_pattern(),
            "accounts",
            "amount",
            "max",
        )
        assert m_min["A"] == 10.0
        assert m_max["A"] == 40.0

    def test_invalid_agg_fn_raises(self, tmp_path):
        geo_path = _write_geo(tmp_path, _basic_geo_table())
        ctx_path = _write_ctx(tmp_path, _basic_ctx_table())
        with pytest.raises(ValueError, match="agg_fn must be one of"):
            aggregate_metric(
                geo_path,
                ctx_path,
                _accounts_pattern(),
                "accounts",
                "amount",
                "stddev",
            )

    def test_no_matching_relation(self, tmp_path):
        geo_path = _write_geo(tmp_path, _basic_geo_table())
        ctx_path = _write_ctx(tmp_path, _basic_ctx_table())
        metrics, counts = aggregate_metric(
            geo_path,
            ctx_path,
            _accounts_pattern(),
            "merchants",
            "amount",
            "sum",
        )
        assert metrics == {} and counts == {}


# ── aggregate_filtered_metric ──────────────────────────────────────────


class TestAggregateFilteredMetric:
    def test_filter_to_one_account(self, tmp_path):
        geo_path = _write_geo(tmp_path, _basic_geo_table())
        ctx_path = _write_ctx(tmp_path, _basic_ctx_table())
        # Only count edges of polygons whose accounts include A
        metrics, counts = aggregate_filtered_metric(
            geo_path,
            ctx_path,
            _accounts_pattern(),
            "accounts",
            "amount",
            "sum",
            resolved_filters=[("accounts", {"A"})],
            event_line_id="transactions",
        )
        # Polygons containing A: t1, t3, t4 — t4 has A,A
        # A: 10 + 30 + 40 + 40 = 120; B: 10 (from t1 only); C: 30 (from t3)
        assert metrics["A"] == 120.0
        assert metrics["B"] == 10.0
        assert metrics["C"] == 30.0

    def test_event_line_filter(self, tmp_path):
        geo_path = _write_geo(tmp_path, _basic_geo_table())
        ctx_path = _write_ctx(tmp_path, _basic_ctx_table())
        # Filter on the event line itself — polygons whose primary_key in {t1, t2}
        metrics, counts = aggregate_filtered_metric(
            geo_path,
            ctx_path,
            _accounts_pattern(),
            "accounts",
            "amount",
            "sum",
            resolved_filters=[("transactions", {"t1", "t2"})],
            event_line_id="transactions",
        )
        # A: 10 (t1); B: 10 + 20 = 30; C: 20
        assert metrics["A"] == 10.0
        assert metrics["B"] == 30.0
        assert metrics["C"] == 20.0

    def test_multiple_filters_and(self, tmp_path):
        """Multiple resolved filters are AND'd — both must match."""
        geo_path = _write_geo(tmp_path, _basic_geo_table())
        ctx_path = _write_ctx(tmp_path, _basic_ctx_table())
        # Filter accounts={A} AND currencies={USD} → polygons t1, t3, t4
        metrics, counts = aggregate_filtered_metric(
            geo_path,
            ctx_path,
            _accounts_pattern(),
            "accounts",
            "amount",
            "sum",
            resolved_filters=[("accounts", {"A"}), ("currencies", {"USD"})],
            event_line_id="transactions",
        )
        # t2 excluded (EUR). A: 10+30+40+40=120; B: 10 (t1); C: 30 (t3)
        assert metrics["A"] == 120.0
        assert "B" in metrics
        assert "C" in metrics

    def test_empty_filter_set_returns_empty(self, tmp_path):
        geo_path = _write_geo(tmp_path, _basic_geo_table())
        ctx_path = _write_ctx(tmp_path, _basic_ctx_table())
        metrics, counts = aggregate_filtered_metric(
            geo_path,
            ctx_path,
            _accounts_pattern(),
            "accounts",
            "amount",
            "sum",
            resolved_filters=[("accounts", set())],
            event_line_id="transactions",
        )
        assert metrics == {} and counts == {}


# ── aggregate_pivot ────────────────────────────────────────────────────


class TestAggregatePivot:
    def test_count_only_pivot(self, tmp_path):
        geo_path = _write_geo(tmp_path, _basic_geo_table())
        ctx_path = _write_ctx(
            tmp_path,
            pa.table(
                {
                    "primary_key": ["t1", "t2", "t3", "t4"],
                    "channel": ["online", "atm", "online", "atm"],
                }
            ),
        )
        results = aggregate_pivot(
            geo_path,
            ctx_path,
            _accounts_pattern(),
            "accounts",
            "channel",
        )
        cells = {(r["group_key"], r["pivot_val"]): r["count"] for r in results}
        # A in [t1, t3, t4×2]: online=2 (t1, t3), atm=2 (t4, t4)
        assert cells[("A", "online")] == 2
        assert cells[("A", "atm")] == 2

    def test_metric_pivot(self, tmp_path):
        geo_path = _write_geo(tmp_path, _basic_geo_table())
        event_path = _write_ctx(
            tmp_path,
            pa.table(
                {
                    "primary_key": ["t1", "t2", "t3", "t4"],
                    "channel": ["online", "atm", "online", "atm"],
                }
            ),
        )
        amt_path = str(tmp_path / "amt.lance")
        lance.write_dataset(_basic_ctx_table(), amt_path, data_storage_version="2.2")
        results = aggregate_pivot(
            geo_path,
            event_path,
            _accounts_pattern(),
            "accounts",
            "channel",
            ctx_lance_path=amt_path,
            metric_col="amount",
            agg_fn="sum",
        )
        cells = {(r["group_key"], r["pivot_val"]): r["metric"] for r in results}
        assert cells[("A", "online")] == pytest.approx(40.0)  # t1 + t3
        assert cells[("A", "atm")] == pytest.approx(80.0)  # t4 + t4


# ── aggregate_property ─────────────────────────────────────────────────


class TestAggregateProperty:
    def test_distinct_count_per_prop_val(self, tmp_path):
        geo_path = _write_geo(tmp_path, _basic_geo_table())
        prop_path = _write_ctx(
            tmp_path,
            pa.table(
                {
                    "primary_key": ["A", "B", "C"],
                    "tier": ["gold", "silver", "gold"],
                }
            ),
        )
        result = aggregate_property(
            geo_path,
            prop_path,
            _accounts_pattern(),
            "accounts",
            "accounts",
            "tier",
            distinct=True,
        )
        # gold = {A, C} = 2 distinct, silver = {B} = 1
        assert result["distinct_results"] == {"gold": 2, "silver": 1}

    def test_unsafe_prop_name_identifier_raises(self, tmp_path):
        geo_path = _write_geo(tmp_path, _basic_geo_table())
        prop_path = _write_ctx(
            tmp_path,
            pa.table(
                {
                    "primary_key": ["A", "B", "C"],
                    "tier": ["gold", "silver", "gold"],
                }
            ),
        )
        with pytest.raises(ValueError, match="not a safe SQL identifier"):
            aggregate_property(
                geo_path,
                prop_path,
                _accounts_pattern(),
                "accounts",
                "accounts",
                "tier; DROP TABLE x; --",
            )

    def test_metric_sum_by_prop(self, tmp_path):
        """Property aggregation with metric sum."""
        geo_path = _write_geo(tmp_path, _basic_geo_table())
        prop_path = _write_ctx(
            tmp_path,
            pa.table(
                {
                    "primary_key": ["A", "B", "C"],
                    "tier": ["gold", "silver", "gold"],
                }
            ),
        )
        amt_path = str(tmp_path / "amt.lance")
        lance.write_dataset(_basic_ctx_table(), amt_path, data_storage_version="2.2")
        result = aggregate_property(
            geo_path,
            prop_path,
            _accounts_pattern(),
            "accounts",
            "accounts",
            "tier",
            ctx_lance_path=amt_path,
            metric_col="amount",
            agg_fn="sum",
        )
        assert "results" in result
        cells = {(r["group_key"], r["prop_val"]): r["metric"] for r in result["results"]}
        assert ("A", "gold") in cells

    def test_cross_line_property(self, tmp_path):
        """Property from a different line than group_by_line."""
        geo = pa.table(
            {
                "primary_key": ["t1", "t2", "t3"],
                "entity_keys": pa.array(
                    [["A", "USD"], ["B", "EUR"], ["A", "USD"]],
                    type=pa.list_(pa.string()),
                ),
            }
        )
        geo_path = _write_geo(tmp_path, geo)
        prop_path = _write_ctx(
            tmp_path,
            pa.table(
                {
                    "primary_key": ["USD", "EUR"],
                    "region": ["americas", "europe"],
                }
            ),
        )
        pat = _Pat(relations=[_Rel("accounts"), _Rel("currencies")])
        result = aggregate_property(
            geo_path,
            prop_path,
            pat,
            "accounts",
            "currencies",
            "region",
        )
        cells = {(r["group_key"], r["prop_val"]): r["count"] for r in result["results"]}
        assert ("A", "americas") in cells
        assert ("B", "europe") in cells

    def test_count_by_prop(self, tmp_path):
        geo_path = _write_geo(tmp_path, _basic_geo_table())
        prop_path = _write_ctx(
            tmp_path,
            pa.table(
                {
                    "primary_key": ["A", "B", "C"],
                    "tier": ["gold", "silver", "gold"],
                }
            ),
        )
        result = aggregate_property(
            geo_path,
            prop_path,
            _accounts_pattern(),
            "accounts",
            "accounts",
            "tier",
        )
        cells = {(r["group_key"], r["prop_val"]): r["count"] for r in result["results"]}
        assert cells[("A", "gold")] == 4  # A appears 4 times across positions
        assert cells[("B", "silver")] == 2
        assert cells[("C", "gold")] == 2


# ── aggregate_percentile ───────────────────────────────────────────────


class TestAggregatePercentile:
    def test_median(self, tmp_path):
        geo_path = _write_geo(tmp_path, _basic_geo_table())
        ctx_path = _write_ctx(tmp_path, _basic_ctx_table())
        metrics, counts = aggregate_percentile(
            geo_path,
            ctx_path,
            _accounts_pattern(),
            "accounts",
            "amount",
            percentile=0.5,
        )
        # A's amounts: [10, 30, 40, 40] — median = 35.0 (approx)
        assert metrics["A"] == pytest.approx(35.0, abs=10.0)
        assert counts["A"] == 4

    def test_invalid_percentile_raises(self, tmp_path):
        geo_path = _write_geo(tmp_path, _basic_geo_table())
        ctx_path = _write_ctx(tmp_path, _basic_ctx_table())
        with pytest.raises(ValueError, match="percentile must be in"):
            aggregate_percentile(
                geo_path,
                ctx_path,
                _accounts_pattern(),
                "accounts",
                "amount",
                percentile=1.5,
            )

    def test_unsafe_metric_col_identifier_raises(self, tmp_path):
        """Integration: helper validates metric_col before any SQL is built."""
        geo_path = _write_geo(tmp_path, _basic_geo_table())
        ctx_path = _write_ctx(tmp_path, _basic_ctx_table())
        with pytest.raises(ValueError, match="not a safe SQL identifier"):
            aggregate_percentile(
                geo_path,
                ctx_path,
                _accounts_pattern(),
                "accounts",
                "amount; DROP TABLE x; --",
                percentile=0.5,
            )

    def test_invalid_threshold(self, tmp_path):
        from hypertopos.engine.lance_sql_agg import find_anomalies as _fa

        p = _write_geo(tmp_path, _basic_geo_table())
        with pytest.raises(ValueError, match="finite"):
            _fa(p, threshold=float("nan"), top_n=5)

    def test_negative_top_n(self, tmp_path):
        from hypertopos.engine.lance_sql_agg import find_anomalies as _fa

        p = _write_geo(tmp_path, _basic_geo_table())
        with pytest.raises(ValueError, match="top_n"):
            _fa(p, threshold=0, top_n=-1)

    def test_negative_offset(self, tmp_path):
        from hypertopos.engine.lance_sql_agg import find_anomalies as _fa

        p = _write_geo(tmp_path, _basic_geo_table())
        with pytest.raises(ValueError, match="offset"):
            _fa(p, threshold=0, top_n=5, offset=-1)


# ── find_anomalies ─────────────────────────────────────────────────────


class TestFindAnomalies:
    def test_top_n_above_threshold(self, tmp_path):
        p = str(tmp_path / "g.lance")
        lance.write_dataset(
            pa.table(
                {
                    "primary_key": ["A", "B", "C", "D"],
                    "delta_norm": [5.0, 4.0, 3.0, 1.0],
                }
            ),
            p,
            data_storage_version="2.2",
        )
        result = find_anomalies(p, threshold=2.5, top_n=2, offset=0)
        assert result["total_found"] == 3
        assert result["keys"] == ["A", "B"]
        assert result["delta_norms"] == [5.0, 4.0]

    def test_dedupes_duplicate_primary_keys(self, tmp_path):
        p = str(tmp_path / "g.lance")
        lance.write_dataset(
            pa.table(
                {
                    "primary_key": ["A", "A", "B"],
                    "delta_norm": [3.0, 5.0, 4.0],
                }
            ),
            p,
            data_storage_version="2.2",
        )
        result = find_anomalies(p, threshold=2.5, top_n=2, offset=0)
        # A keeps the higher norm (5.0)
        assert result["keys"] == ["A", "B"]
        assert result["delta_norms"] == [5.0, 4.0]

    def test_offset_skips(self, tmp_path):
        p = str(tmp_path / "g.lance")
        lance.write_dataset(
            pa.table(
                {
                    "primary_key": ["A", "B", "C"],
                    "delta_norm": [5.0, 4.0, 3.0],
                }
            ),
            p,
            data_storage_version="2.2",
        )
        result = find_anomalies(p, threshold=2.5, top_n=2, offset=1)
        assert result["keys"] == ["B", "C"]

    def test_offset_beyond_total(self, tmp_path):
        p = str(tmp_path / "g.lance")
        lance.write_dataset(
            pa.table(
                {
                    "primary_key": ["A", "B"],
                    "delta_norm": [5.0, 4.0],
                }
            ),
            p,
            data_storage_version="2.2",
        )
        result = find_anomalies(p, threshold=2.5, top_n=2, offset=5)
        assert result["total_found"] == 2
        assert result["keys"] == []


# ── scanner-based reads: exact results, any key text, stable order ─────


class TestExactPercentile:
    def test_matches_numpy_on_small_group(self, tmp_path):
        geo_path = _write_geo(tmp_path, _basic_geo_table())
        ctx_path = _write_ctx(tmp_path, _basic_ctx_table())
        metrics, counts = aggregate_percentile(
            geo_path, ctx_path, _accounts_pattern(), "accounts", "amount", percentile=0.5
        )
        assert metrics == {"A": 35.0, "B": 15.0, "C": 25.0}
        assert counts == {"A": 4, "B": 2, "C": 2}

    def test_matches_numpy_on_skewed_groups(self, tmp_path):
        rng = np.random.default_rng(7)
        n = 6000
        senders = rng.choice(["A", "B", "C"], size=n, p=[0.7, 0.25, 0.05])
        amounts = rng.lognormal(mean=8.0, sigma=2.0, size=n)
        geo_path = _write_geo(
            tmp_path,
            pa.table(
                {
                    "primary_key": [f"t{i}" for i in range(n)],
                    "entity_keys": pa.array(
                        [[s, "Z", "USD"] for s in senders], type=pa.list_(pa.string())
                    ),
                }
            ),
        )
        ctx_path = _write_ctx(
            tmp_path,
            pa.table({"primary_key": [f"t{i}" for i in range(n)], "amount": amounts}),
        )
        metrics, counts = aggregate_percentile(
            geo_path, ctx_path, _accounts_pattern(), "accounts", "amount", percentile=0.9
        )
        for key in ("A", "B", "C"):
            group = amounts[senders == key]
            assert counts[key] == len(group)
            assert metrics[key] == pytest.approx(float(np.percentile(group, 90)), rel=1e-12)
        assert metrics["Z"] == pytest.approx(float(np.percentile(amounts, 90)), rel=1e-12)

    def test_a_group_holding_nan_gives_nan_like_numpy(self, tmp_path):
        keys = ["t1", "t2", "t3", "t4", "t5", "t6"]
        pairs = [["A", "B", "USD"]] * 4 + [["C", "D", "USD"]] * 2
        geo_path = _write_geo(
            tmp_path,
            pa.table(
                {"primary_key": keys, "entity_keys": pa.array(pairs, type=pa.list_(pa.string()))}
            ),
        )
        ctx_path = _write_ctx(
            tmp_path,
            pa.table({"primary_key": keys, "amount": [1.0, 2.0, 3.0, float("nan"), 5.0, 7.0]}),
        )
        for percentile in (0.0, 0.5, 1.0):
            metrics, counts = aggregate_percentile(
                geo_path, ctx_path, _accounts_pattern(), "accounts", "amount", percentile=percentile
            )
            assert np.isnan(metrics["A"])
            assert np.isnan(metrics["B"])
            assert metrics["C"] == float(np.percentile([5.0, 7.0], percentile * 100))
            assert counts == {"A": 4, "B": 4, "C": 2, "D": 2}

    def test_matches_numpy_past_one_scan_batch(self, tmp_path):
        rng = np.random.default_rng(11)
        n = 150_000
        senders = rng.choice(["A", "B"], size=n, p=[0.9, 0.1])
        amounts = rng.lognormal(mean=5.0, sigma=1.5, size=n)
        keys = pa.array(np.char.add("t", np.arange(n).astype(str)))
        geo_path = _write_geo(
            tmp_path,
            pa.table(
                {
                    "primary_key": keys,
                    "entity_keys": pa.array(
                        [[s, "Z", "USD"] for s in senders], type=pa.list_(pa.string())
                    ),
                }
            ),
        )
        ctx_path = _write_ctx(tmp_path, pa.table({"primary_key": keys, "amount": amounts}))
        metrics, counts = aggregate_percentile(
            geo_path, ctx_path, _accounts_pattern(), "accounts", "amount", percentile=0.25
        )
        for key in ("A", "B"):
            group = amounts[senders == key]
            assert counts[key] == len(group)
            assert metrics[key] == pytest.approx(float(np.percentile(group, 25)), rel=1e-12)
        assert counts["Z"] == n


class TestKeysWithAnyText:
    def test_filter_key_with_backslash_quote_and_control_char(self, tmp_path):
        odd = "a\b'c\td"
        geo_path = _write_geo(
            tmp_path,
            pa.table(
                {
                    "primary_key": ["t1", "t2", "t3"],
                    "entity_keys": pa.array(
                        [[odd, "B", "USD"], ["B", "C", "EUR"], ["C", odd, "USD"]],
                        type=pa.list_(pa.string()),
                    ),
                }
            ),
        )
        ctx_path = _write_ctx(
            tmp_path,
            pa.table({"primary_key": ["t1", "t2", "t3"], "amount": [10.0, 20.0, 30.0]}),
        )
        metrics, counts = aggregate_filtered_metric(
            geo_path,
            ctx_path,
            _accounts_pattern(),
            "accounts",
            "amount",
            "sum",
            resolved_filters=[("accounts", {odd})],
            event_line_id="transactions",
        )
        assert metrics == {odd: 40.0, "B": 10.0, "C": 30.0}
        assert counts == {odd: 2, "B": 1, "C": 1}

    def test_filter_on_event_line_and_relation_line(self, tmp_path):
        geo_path = _write_geo(tmp_path, _basic_geo_table())
        ctx_path = _write_ctx(tmp_path, _basic_ctx_table())
        metrics, counts = aggregate_filtered_metric(
            geo_path,
            ctx_path,
            _accounts_pattern(),
            "accounts",
            "amount",
            "sum",
            resolved_filters=[("transactions", {"t1", "t2", "t4"}), ("currencies", {"USD"})],
            event_line_id="transactions",
        )
        assert metrics == {"A": 90.0, "B": 10.0}
        assert counts == {"A": 3, "B": 1}


class TestShortEntityKeys:
    def test_missing_slot_counts_as_no_key(self, tmp_path):
        geo_path = _write_geo(
            tmp_path,
            pa.table(
                {
                    "primary_key": ["t1", "t2", "t3"],
                    "entity_keys": pa.array(
                        [["A", "B", "USD"], ["A"], None], type=pa.list_(pa.string())
                    ),
                }
            ),
        )
        assert aggregate_count(geo_path, _accounts_pattern(), "accounts") == {"A": 2, "B": 1}


class TestFindAnomaliesTieOrder:
    def test_equal_norms_are_ordered_by_key(self, tmp_path):
        p = str(tmp_path / "g.lance")
        keys = [f"k{i:03d}" for i in range(200)]
        lance.write_dataset(
            pa.table({"primary_key": keys[::-1], "delta_norm": [5.0] * 200}),
            p,
            data_storage_version="2.2",
        )
        result = find_anomalies(p, threshold=2.5, top_n=3, offset=2)
        assert result["keys"] == ["k002", "k003", "k004"]
        assert result["total_found"] == 200


class TestFindAnomaliesFloat32Columns:
    def test_threshold_that_float32_cannot_hold_exactly(self, tmp_path):
        p = str(tmp_path / "g.lance")
        norms = np.array([0.1, 0.2, 0.3, 0.05], dtype=np.float32)
        confidence = np.array([0.3, 0.2, 0.9, 0.9], dtype=np.float32)
        lance.write_dataset(
            pa.table(
                {
                    "primary_key": ["A", "B", "C", "D"],
                    "delta_norm": norms,
                    "anomaly_confidence": confidence,
                }
            ),
            p,
            data_storage_version="2.2",
        )
        # float32 0.1 sits just above float64 0.1, so "A" passes 0.1 ...
        result = find_anomalies(p, threshold=0.1, top_n=5)
        assert result["keys"] == ["C", "B", "A"]
        # ... and fails a bound a hair above its own value.
        result = find_anomalies(p, threshold=float(norms[0]) + 1e-12, top_n=5)
        assert result["keys"] == ["C", "B"]
        assert result["total_found"] == 2
        result = find_anomalies(p, threshold=float(norms[0]), top_n=5, min_confidence=0.3)
        assert result["keys"] == ["C", "A"]


class _KeyReadSpy:
    """A dataset that records how many rows each scan of ``primary_key`` returned."""

    def __init__(self, ds):
        self._ds = ds
        self.key_rows: list[int] = []

    def __getattr__(self, name):
        return getattr(self._ds, name)

    def scanner(self, **kwargs):
        scanner = self._ds.scanner(**kwargs)
        if "primary_key" not in (kwargs.get("columns") or []):
            return scanner
        spy = self

        class _Scan:
            def to_table(self):
                table = scanner.to_table()
                spy.key_rows.append(table.num_rows)
                return table

        return _Scan()


class TestFindAnomaliesReadsOnlyTheTop:
    def _dataset(self, tmp_path, monkeypatch):
        from hypertopos.engine import lance_sql_agg

        rng = np.random.default_rng(3)
        n = 6000
        norms = rng.permutation(n).astype(np.float32)
        norms[10] = np.nan
        confidence = rng.random(n).astype(np.float32)
        norm_col = pa.array(norms, mask=np.arange(n) == 20)
        keys = [f"k{i:05d}" for i in range(n)]
        p = str(tmp_path / "g.lance")
        lance.write_dataset(
            pa.table(
                {"primary_key": keys, "delta_norm": norm_col, "anomaly_confidence": confidence}
            ),
            p,
            data_storage_version="2.2",
            max_rows_per_file=1000,
        )
        spy = _KeyReadSpy(lance.dataset(p))
        monkeypatch.setattr(lance_sql_agg, "_open_geometry", lambda path, version: spy)
        ranked = [
            (float(norms[i]), keys[i], float(confidence[i]))
            for i in range(n)
            if i != 20 and not np.isnan(norms[i])
        ]
        ranked.sort(key=lambda row: (-row[0], row[1]))
        return p, spy, ranked

    def test_same_page_without_reading_every_key_above_the_threshold(self, tmp_path, monkeypatch):
        p, spy, ranked = self._dataset(tmp_path, monkeypatch)
        above = [row for row in ranked if row[0] >= 1000.0]
        result = find_anomalies(p, threshold=1000.0, top_n=5, offset=2)
        assert result["keys"] == [row[1] for row in above[2:7]]
        assert result["delta_norms"] == [row[0] for row in above[2:7]]
        # the page plus the one row whose norm is NaN (the scan keeps it)
        assert max(spy.key_rows) <= 8

    def test_min_confidence_narrows_before_the_top_is_taken(self, tmp_path, monkeypatch):
        p, spy, ranked = self._dataset(tmp_path, monkeypatch)
        above = [row for row in ranked if row[0] >= 1000.0 and row[2] >= 0.5]
        result = find_anomalies(p, threshold=1000.0, top_n=4, offset=0, min_confidence=0.5)
        assert result["keys"] == [row[1] for row in above[:4]]
        assert max(spy.key_rows) <= 5
