# Copyright (C) 2026 Karol Kędzia
# Licensed under the Business Source License 1.1 (the "License");
# you may not use this file except in compliance with the License.
# See LICENSE.md in the repository root for full terms.
"""The stored ``is_anomaly`` flag is the one verdict; readers never re-threshold
the stored float32 ``conformal_p`` at the budget."""

from __future__ import annotations

import numpy as np

from hypertopos.engine import robust
from hypertopos.engine.geometry import GDSEngine
from hypertopos.engine.investigation import (
    build_calibrated_explanation,
    build_explanation,
    calibrated_severity,
)
from hypertopos.engine.verdict import budget_alpha, severity, stable_at_alpha, stored_alpha

ALPHA = budget_alpha(95.0)


def test_rule_is_inclusive_at_the_budget() -> None:
    ref = np.arange(19, dtype=np.float64)  # n = 19
    p = robust.conformal_p(ref, np.array([99.0]))  # (1 + 0) / 20
    assert p[0] == 1 / 20
    assert robust.is_anomaly(p, 95.0)[0]  # p at the budget -> flagged (<=)
    assert not robust.is_anomaly(np.array([2 / 20]), 95.0)[0]  # next conformal step


def test_float32_stored_p_must_not_be_re_thresholded() -> None:
    p64 = np.array([0.05])
    assert robust.is_anomaly(p64, 95.0)[0]
    p32 = p64.astype(np.float32).astype(np.float64)  # what the geometry stores
    assert not robust.is_anomaly(p32, 95.0)[0]  # why readers take the stored flag


def test_severity_follows_the_stored_flag_at_the_boundary() -> None:
    p32 = float(np.float32(0.05))
    assert severity(is_anomaly=True, conformal_p=p32, alpha=ALPHA) == "low"
    assert severity(is_anomaly=False, conformal_p=0.2, alpha=ALPHA) == "normal"
    # The flag wins over the evidence in both directions.
    assert severity(is_anomaly=False, conformal_p=0.0001, alpha=ALPHA) == "normal"
    assert severity(is_anomaly=True, conformal_p=0.0001, alpha=ALPHA) == "extreme"


def test_severity_tiers_on_theta_patterns() -> None:
    assert severity(is_anomaly=True, conformal_p=None, alpha=None, delta_norm=3.0, theta=3.0) == (
        "low"
    )
    assert severity(is_anomaly=True, conformal_p=None, alpha=None, delta_norm=9.0, theta=3.0) == (
        "extreme"
    )
    assert severity(is_anomaly=False, conformal_p=None, alpha=None, delta_norm=9.0, theta=3.0) == (
        "normal"
    )
    assert severity(is_anomaly=True, conformal_p=None, alpha=None) == "low"


def test_stable_at_alpha_at_the_budget_returns_the_stored_flag() -> None:
    p32 = float(np.float32(0.05))
    assert stable_at_alpha(is_anomaly=True, conformal_p=p32, alpha=ALPHA, budget=ALPHA) is True
    assert stable_at_alpha(is_anomaly=False, conformal_p=0.001, alpha=ALPHA, budget=ALPHA) is False


def test_stable_at_alpha_away_from_the_budget_is_float32_safe() -> None:
    p32 = float(np.float32(0.01))  # a p stored exactly at 0.01
    assert stable_at_alpha(is_anomaly=True, conformal_p=p32, alpha=0.01, budget=ALPHA) is True
    assert stable_at_alpha(is_anomaly=True, conformal_p=0.02, alpha=0.01, budget=ALPHA) is False
    assert stable_at_alpha(is_anomaly=True, conformal_p=None, alpha=0.01, budget=ALPHA) is None
    assert stored_alpha(0.01) == float(np.float32(0.01))


def test_calibrated_severity_takes_the_stored_flag() -> None:
    p32 = float(np.float32(0.05))
    assert calibrated_severity(p32, ALPHA, is_anomaly=True) == "low"
    assert calibrated_severity(0.001, ALPHA, is_anomaly=False) == "normal"
    # Without the flag, a stored float32 p at the budget is still not called normal.
    assert calibrated_severity(p32, ALPHA) == "low"


def test_calibrated_explanation_of_a_flagged_row_at_the_budget_is_not_normal() -> None:
    out = build_calibrated_explanation(
        conformal_p=float(np.float32(0.05)),
        anomaly_score=1.0,
        alpha=ALPHA,
        axis_ranks={"mahal": 0.95},
        axis_bits={"mahal": 4.32},
        dim_bits={"a": 4.32},
        score_delta={"a": 1.6},
        delta_norm=1.0,
        is_anomaly=True,
    )
    assert out["severity"] == "low"
    assert "top_dimensions" in out


def test_theta_explanation_exactly_at_theta_is_flagged() -> None:
    # The builder flags delta_norm >= theta, so a row exactly at theta is an anomaly.
    delta = np.array([3.0, 4.0])  # norm 5
    out = build_explanation(delta, ["a", "b"], 5.0, 5.0)
    assert out["severity"] == "low"
    assert out["witness"]["witness_size"] > 0
    assert out["repair"]["repair_size"] > 0


def test_theta_explanation_follows_the_stored_flag() -> None:
    delta = np.array([3.0, 0.0])
    # Flagged against its group theta although under the global theta passed here.
    assert build_explanation(delta, ["a", "b"], 4.0, 3.0, is_anomaly=True)["severity"] == "low"
    assert build_explanation(delta, ["a", "b"], 2.0, 3.0, is_anomaly=False)["severity"] == (
        "normal"
    )


def test_witness_and_repair_exactly_at_theta() -> None:
    delta = np.array([3.0, 4.0])  # norm 5
    w = GDSEngine.witness_set(delta, 5.0, ["a", "b"])
    assert w["witness_size"] == 2
    r = GDSEngine.anti_witness(delta, 5.0, ["a", "b"])
    assert r["repair_size"] >= 1
    assert r["residual_norm"] < 5.0
    # theta <= 0 never flags (builder rule): nothing to certify or repair.
    assert GDSEngine.anti_witness(delta, 0.0, ["a", "b"])["repair_size"] == 0
    assert GDSEngine.witness_set(delta, 0.0, ["a", "b"])["witness_size"] == 0


def test_discrete_read_polygon_keeps_the_stored_flag() -> None:
    # A row flagged against its group theta must not be re-judged with the
    # global theta when the discrete-mode read recomputes its delta.
    from datetime import UTC, datetime
    from unittest.mock import MagicMock

    import pyarrow as pa

    from hypertopos.model.manifest import Manifest
    from hypertopos.model.sphere import Pattern, RelationDef, Sphere
    from hypertopos.storage.cache import GDSCache

    now = datetime(2024, 1, 1, tzinfo=UTC)
    pattern = Pattern(
        pattern_id="p",
        entity_type="customer",
        pattern_type="anchor",
        relations=[RelationDef(line_id="products", direction="out", required=False)],
        mu=np.zeros(1, dtype=np.float32),
        sigma_diag=np.ones(1, dtype=np.float32),
        theta=np.full(1, 10.0, dtype=np.float32),
        population_size=10,
        computed_at=now,
        version=1,
        status="production",
    )
    sphere = Sphere(sphere_id="t", name="t", base_path=".", patterns={"p": pattern})
    edge_type = pa.list_(
        pa.struct(
            [
                pa.field("line_id", pa.string()),
                pa.field("point_key", pa.string()),
                pa.field("status", pa.string()),
                pa.field("direction", pa.string()),
            ]
        )
    )
    table = pa.table(
        {
            "primary_key": pa.array(["C1"]),
            "pattern_id": pa.array(["p"]),
            "pattern_ver": pa.array([1], type=pa.int64()),
            "pattern_type": pa.array(["anchor"]),
            "scale": pa.array([1], type=pa.int64()),
            "delta": pa.array([[0.0]]),
            "delta_norm": pa.array([0.0], type=pa.float64()),
            "is_anomaly": pa.array([True]),
            "edges": pa.array([[]], type=edge_type),
            "version": pa.array([1], type=pa.int64()),
            "last_refresh_at": pa.array([now], type=pa.timestamp("us", tz="UTC")),
            "updated_at": pa.array([now], type=pa.timestamp("us", tz="UTC")),
        }
    )
    storage = MagicMock()
    storage.read_geometry.return_value = table
    storage.read_sphere.return_value = sphere
    manifest = Manifest(
        manifest_id="m",
        agent_id="a",
        snapshot_time=now,
        status="active",
        line_versions={},
        pattern_versions={"p": 1},
    )
    polygon = GDSEngine(storage=storage, cache=GDSCache()).build_polygon("C1", "p", manifest)
    assert polygon.is_anomaly is True
