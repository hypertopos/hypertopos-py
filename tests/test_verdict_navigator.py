# Copyright (C) 2026 Karol Kędzia
# Licensed under the Business Source License 1.1 (the "License");
# you may not use this file except in compliance with the License.
# See LICENSE.md in the repository root for full terms.
"""Navigator counts and evidence follow the stored verdict on every pattern."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pytest
from test_builder_robust import _builder

from hypertopos.navigation.navigator import _anomaly_filter, _count_anomalies
from hypertopos.sphere import HyperSphere

PID = "account_pattern"


@pytest.fixture(scope="module")
def nav(tmp_path_factory: pytest.TempPathFactory):  # type: ignore[no-untyped-def]
    out = tmp_path_factory.mktemp("verdictnav") / "sphere"
    _builder(out).build()
    return HyperSphere.open(str(out)).session("t").navigator()


def _theta_pattern() -> SimpleNamespace:
    return SimpleNamespace(score_dims=(), theta=np.array([3.0, 4.0]))  # global θ = 5


def test_theta_pattern_counts_the_stored_flag_not_the_global_theta() -> None:
    # Grouped θ: the stored flag follows each group's θ, not the global one.
    table = pa.table(
        {
            "delta_norm": pa.array([6.0, 4.0, 2.0], type=pa.float32()),
            "is_anomaly": pa.array([False, True, None]),
        }
    )
    assert _anomaly_filter(_theta_pattern()) == "is_anomaly = true"
    assert _count_anomalies(_theta_pattern(), table) == 1


def test_calibrated_summary_carries_no_theta_evidence(nav) -> None:  # type: ignore[no-untyped-def]
    summary = nav.anomaly_summary(PID)
    assert "theta_norm" not in summary
    assert "delta_norm_distribution" not in summary
    assert summary["total_anomalies"] > 0


def _flagged_below_theta(nav) -> str:  # type: ignore[no-untyped-def]
    """A flagged entity whose delta_norm is under θ: the θ rule would call it normal."""
    pattern = nav._storage.read_sphere().patterns[PID]
    theta_norm = float(np.linalg.norm(pattern.theta))
    geo = nav._storage.read_geometry(
        PID, nav._resolve_version(PID), columns=["primary_key", "delta_norm", "is_anomaly"]
    )
    for key, dn, flag in zip(
        geo["primary_key"].to_pylist(),
        geo["delta_norm"].to_pylist(),
        geo["is_anomaly"].to_pylist(),
        strict=True,
    ):
        if flag and dn < theta_norm:
            return str(key)
    raise AssertionError("fixture has no flagged entity under θ")


def test_false_positive_check_on_calibrated_pattern_perturbs_the_budget(nav) -> None:  # type: ignore[no-untyped-def]
    key = _flagged_below_theta(nav)
    result = nav.assess_false_positive(key, PID)
    assert "theta_norm" not in result
    assert result["verdict"] != "not_anomaly"
    p = result["conformal_p"]
    alpha = result["alpha"]
    # Stable iff the stored p stays under the perturbed budgets.
    assert (result["stability_score"] > 0) == (p < alpha * 1.05)


def test_reputation_and_temporal_persistence_are_absent_on_calibrated(nav) -> None:  # type: ignore[no-untyped-def]
    assert nav.solid_reputation(_flagged_below_theta(nav), PID) is None
    assert nav.temporal_quality_summary(PID) is None


def _grouped_sphere(out, region_of, *, mixture: bool = False):  # type: ignore[no-untyped-def]
    """θ pattern grouped by region: each row is flagged against its region's θ."""
    from hypertopos.builder.builder import GDSBuilder, RelationSpec
    from hypertopos.sphere import HyperSphere

    rng = np.random.default_rng(7)
    b = GDSBuilder("grp", str(out))
    rels = ("cust", "merch", "branch", "agent")
    rows = []
    for i in range(600):
        # Region 0 rows almost always carry every relation, region 1 rows
        # rarely do, so the regions' θ differ and the global θ matches neither.
        present = 0.95 if i % 2 == 0 else 0.35
        row = {"doc": f"D-{i:04d}", "region": region_of(i)}
        for r in rels:
            row[f"{r}_id"] = f"{r}-{rng.integers(0, 20)}" if rng.random() < present else None
        rows.append(row)
    b.add_line("gl", rows, key_col="doc", source_id="t", role="event")
    for r in rels:
        b.add_line(
            r, [{f"{r}_id": f"{r}-{k}"} for k in range(20)], key_col=f"{r}_id", source_id="t"
        )
    b.add_pattern(
        "gp",
        pattern_type="event",
        entity_line="gl",
        relations=[RelationSpec(r, fk_col=f"{r}_id", direction="in", required=False) for r in rels],
        group_by_property=None if mixture else "region",
        gmm_n_components=2 if mixture else None,
        anomaly_percentile=90.0,
    )
    b.build()
    return HyperSphere.open(str(out)).session("t").navigator()


@pytest.fixture(scope="module")
def grouped_nav(tmp_path_factory: pytest.TempPathFactory):  # type: ignore[no-untyped-def]
    return _grouped_sphere(tmp_path_factory.mktemp("grouped") / "gds", lambda i: f"R-{i % 2}")


@pytest.fixture(scope="module")
def int_grouped_nav(tmp_path_factory: pytest.TempPathFactory):  # type: ignore[no-untyped-def]
    # Integer groups with a null: the build keys them "0.0", "1.0", "nan".
    return _grouped_sphere(
        tmp_path_factory.mktemp("intgrouped") / "gds", lambda i: None if i == 599 else i % 2
    )


def test_row_group_stats_uses_the_build_group_key(int_grouped_nav) -> None:  # type: ignore[no-untyped-def]
    nav = int_grouped_nav
    pattern = nav._storage.read_sphere().patterns["gp"]
    assert nav._row_group_stats(pattern, "D-0000") is pattern.group_stats["0.0"]
    assert nav._row_group_stats(pattern, "D-0001") is pattern.group_stats["1.0"]


def test_explanation_uses_the_stored_delta_on_a_grouped_pattern(grouped_nav) -> None:  # type: ignore[no-untyped-def]
    nav = grouped_nav
    geo = nav._storage.read_geometry(
        "gp", nav._resolve_version("gp"), columns=["primary_key", "delta_norm", "is_anomaly"]
    )
    for key, dn, flag in zip(
        geo["primary_key"].to_pylist(),
        geo["delta_norm"].to_pylist(),
        geo["is_anomaly"].to_pylist(),
        strict=True,
    ):
        if not flag:
            continue
        nav.goto(key, "gl")
        ex = nav.explain_anomaly(key, "gp")
        assert ex["delta_norm"] == pytest.approx(dn, rel=1e-4)
        assert ex["witness"]["witness_size"] > 0


def test_grouped_theta_simulation_keeps_the_stored_verdict_when_nothing_changes(
    grouped_nav,
) -> None:  # type: ignore[no-untyped-def]
    nav = grouped_nav
    pattern = nav._storage.read_sphere().patterns["gp"]
    assert pattern.group_stats
    geo = nav._storage.read_geometry(
        "gp", nav._resolve_version("gp"), columns=["primary_key", "is_anomaly"]
    )
    label = pattern.dim_labels[0]
    mismatches = []
    for key, flag in zip(
        geo["primary_key"].to_pylist(), geo["is_anomaly"].to_pylist(), strict=True
    ):
        poly = nav._storage.read_geometry(
            "gp", nav._resolve_version("gp"), primary_key=key, columns=["delta"]
        )
        from hypertopos.engine.geometry import shapes_from_deltas

        stats = nav._row_group_stats(pattern, key)
        delta = np.asarray(poly["delta"][0].as_py(), dtype=np.float64)
        shape = (
            delta * np.asarray(stats.sigma_diag) + np.asarray(stats.mu)
            if stats
            else shapes_from_deltas(delta, pattern)
        )
        sim = nav.simulate_dimension_change(
            key, pattern_id="gp", line_id="gl", set_dimension={label: float(shape[0])}
        )
        if sim["is_anomaly_after"] != bool(flag):
            mismatches.append(key)
    assert mismatches == []


def test_explanation_follows_the_stored_flag_on_a_grouped_theta_pattern(grouped_nav) -> None:  # type: ignore[no-untyped-def]
    nav = grouped_nav
    geo = nav._storage.read_geometry(
        "gp", nav._resolve_version("gp"), columns=["primary_key", "is_anomaly"]
    )
    wrong = []
    for key, flag in zip(
        geo["primary_key"].to_pylist(), geo["is_anomaly"].to_pylist(), strict=True
    ):
        nav.goto(key, "gl")
        ex = nav.explain_anomaly(key, "gp")
        if (ex["severity"] != "normal") != bool(flag):
            wrong.append(key)
    assert wrong == []


def test_divergence_alert_on_calibrated_anchor_cites_the_p_value(nav, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    keys = [f"A{i:03d}" for i in range(3)]
    event = pa.table(
        {
            "is_anomaly": pa.array([True] * 30),
            "entity_keys": pa.array([[keys[i % 3], keys[(i + 1) % 3]] for i in range(30)]),
        }
    )
    anchor = pa.table(
        {
            "primary_key": pa.array(keys),
            "delta_norm": pa.array([1.0, 2.0, 3.0], type=pa.float32()),
            "is_anomaly": pa.array([False, False, False]),
            "conformal_p": pa.array([0.4, 0.5, 0.6], type=pa.float32()),
        }
    )
    monkeypatch.setattr(
        nav._storage,
        "read_geometry",
        lambda pid, *a, **k: event if pid == "tx_pattern" else anchor,
    )
    alerts = [a for a in nav._compute_event_rate_divergence() if a["pattern_id"] == PID]
    assert alerts
    for alert in alerts:
        assert "theta_norm" not in alert
        assert "delta_norm" not in alert
        assert alert["conformal_p"] is not None


def test_calibration_influencers_refuse_a_grouped_theta_pattern(nav, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    import dataclasses

    from hypertopos.model.sphere import GroupStats

    sphere = nav._storage.read_sphere()
    base = sphere.patterns[PID]
    stats = GroupStats(mu=base.mu, sigma_diag=base.sigma_diag, theta=base.theta, population_size=10)
    grouped = dataclasses.replace(
        base, score_dims=(), group_by_property="segment", group_stats={"retail": stats}
    )
    patched = dataclasses.replace(sphere, patterns={**sphere.patterns, PID: grouped})
    monkeypatch.setattr(nav._storage, "read_sphere", lambda *a, **k: patched)
    with pytest.raises(ValueError, match="per-group"):
        nav.find_calibration_influencers(PID)


def test_calibration_influencers_refuse_a_mixture_pattern(nav, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    import dataclasses

    from hypertopos.model.sphere import GMMComponent

    sphere = nav._storage.read_sphere()
    base = sphere.patterns[PID]
    comp = GMMComponent(
        mu=base.mu, sigma_diag=base.sigma_diag, theta=base.theta, population_size=10
    )
    mixture = dataclasses.replace(base, score_dims=(), gmm_components=[comp, comp])
    patched = dataclasses.replace(sphere, patterns={**sphere.patterns, PID: mixture})
    monkeypatch.setattr(nav._storage, "read_sphere", lambda *a, **k: patched)
    with pytest.raises(ValueError, match="mixture component"):
        nav.find_calibration_influencers(PID)


def test_calibration_state_of_a_grouped_theta_pattern(grouped_nav) -> None:  # type: ignore[no-untyped-def]
    pattern = grouped_nav._storage.read_sphere().patterns["gp"]
    state = grouped_nav.calibration_state("gp")
    assert state["scope"] == "group"
    assert state["guarantee"] == "none"
    assert state["n_ref"] == min(g.population_size for g in pattern.group_stats.values())


@pytest.fixture(scope="module")
def mixture_nav(tmp_path_factory: pytest.TempPathFactory):  # type: ignore[no-untyped-def]
    # Two well-separated subpopulations, fitted as two mixture components:
    # each row is flagged against its own component's θ.
    return _grouped_sphere(
        tmp_path_factory.mktemp("mixture") / "gds", lambda i: f"R-{i % 2}", mixture=True
    )


def _flagged_rows(nav):  # type: ignore[no-untyped-def]
    geo = nav._storage.read_geometry(
        "gp", nav._resolve_version("gp"), columns=["primary_key", "delta_norm", "is_anomaly"]
    )
    return [r for r in geo.to_pylist() if r["is_anomaly"]]


def test_mixture_explanation_uses_the_component_theta(mixture_nav) -> None:  # type: ignore[no-untyped-def]
    nav = mixture_nav
    pattern = nav._storage.read_sphere().patterns["gp"]
    component_thetas = {round(float(np.linalg.norm(c.theta)), 4) for c in pattern.gmm_components}
    assert round(float(np.linalg.norm(pattern.theta)), 4) not in component_thetas
    rows = _flagged_rows(nav)
    assert rows
    for r in rows:
        nav.goto(r["primary_key"], "gl")
        ex = nav.explain_anomaly(r["primary_key"], "gp")
        assert ex["theta_norm"] in component_thetas
        assert ex["delta_norm"] >= ex["theta_norm"] * (1 - 1e-4)
        assert ex["witness"]["witness_size"] > 0


def test_mixture_simulation_keeps_the_stored_verdict_when_nothing_changes(mixture_nav) -> None:  # type: ignore[no-untyped-def]
    nav = mixture_nav
    pattern = nav._storage.read_sphere().patterns["gp"]
    assert pattern.dim_labels[0] == "cust"
    geo = nav._storage.read_geometry(
        "gp", nav._resolve_version("gp"), columns=["primary_key", "is_anomaly"]
    ).to_pylist()
    points = nav._storage.read_points(
        "gl", nav._manifest.line_versions["gl"], columns=["primary_key", "cust_id"]
    ).to_pylist()
    # The raw "cust" coordinate: the relation is present or not.
    cust = {r["primary_key"]: 0.0 if r["cust_id"] is None else 1.0 for r in points}
    mismatches = [
        r["primary_key"]
        for r in geo
        if nav.simulate_dimension_change(
            r["primary_key"],
            pattern_id="gp",
            line_id="gl",
            set_dimension={"cust": cust[r["primary_key"]]},
        )["is_anomaly_after"]
        != r["is_anomaly"]
    ]
    assert mismatches == []
