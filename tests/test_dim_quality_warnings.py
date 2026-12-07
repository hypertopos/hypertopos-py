"""Tests for `_compute_dim_quality_warnings` — surfaces dead-dim
(sigma_diag near zero) and sparse-dim (median zero with rare nonzero)
build-time issues from the cached pattern state. Direct static-helper
tests; sphere_overview integration is exercised by the existing nav
test suite plus a fixture-level sanity check."""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np

from hypertopos.model.sphere import Pattern, RelationDef
from hypertopos.navigation.navigator import GDSNavigator


def _make_pattern(
    *,
    sigma_diag: list[float],
    dim_percentiles: dict | None = None,
    relations: list[RelationDef] | None = None,
    dimension_kinds: list[str] | None = None,
) -> Pattern:
    rels = relations or [
        RelationDef(line_id=f"line_{i}", direction="in", required=True)
        for i in range(len(sigma_diag))
    ]
    return Pattern(
        pattern_id="p_test",
        entity_type="test",
        pattern_type="anchor",
        relations=rels,
        mu=np.zeros(len(sigma_diag), dtype=np.float32),
        sigma_diag=np.asarray(sigma_diag, dtype=np.float32),
        theta=np.ones(len(sigma_diag), dtype=np.float32),
        population_size=1000,
        computed_at=datetime(2024, 1, 1, tzinfo=UTC),
        version=1,
        status="production",
        dim_percentiles=dim_percentiles,
        dimension_kinds=dimension_kinds,
    )


def test_no_warnings_on_healthy_pattern():
    """Pattern with non-zero sigma everywhere and no sparse dims → no
    dead_dim or sparse_dim warnings (other auditor types are out of
    scope for this test)."""
    pat = _make_pattern(
        sigma_diag=[0.5, 1.0, 0.8],
        dim_percentiles={
            "line_0": {"p25": 1.0, "p50": 5.0, "p75": 10.0, "p99": 50.0, "max": 100.0},
            "line_1": {"p25": 2.0, "p50": 8.0, "p75": 15.0, "p99": 40.0, "max": 80.0},
        },
    )
    warnings = GDSNavigator._compute_dim_quality_warnings(pat)
    scoped = [w for w in warnings if w["type"] in {"dead_dim", "sparse_dim"}]
    assert scoped == []


def test_dead_dim_flagged_when_sigma_zero():
    """sigma_diag < 1e-10 → dead_dim warning with the dim label."""
    pat = _make_pattern(
        sigma_diag=[0.5, 0.0, 1.0],
    )
    warnings = GDSNavigator._compute_dim_quality_warnings(pat)
    dead = [w for w in warnings if w["type"] == "dead_dim"]
    assert len(dead) == 1
    assert dead[0]["dim_label"] == "line_1"
    assert "sigma_diag" in dead[0]["reason"]
    assert "z-score" in dead[0]["advice"]


def test_dead_dim_flagged_for_subnormal_sigma():
    """Sigma below 1e-10 (not strict zero) also triggers dead-dim."""
    pat = _make_pattern(sigma_diag=[1.0, 1e-15, 1.0])
    warnings = GDSNavigator._compute_dim_quality_warnings(pat)
    dead = [w for w in warnings if w["type"] == "dead_dim"]
    assert len(dead) == 1
    assert dead[0]["dim_label"] == "line_1"


def test_dead_dim_flagged_at_the_build_sigma_floor():
    """The build floors sigma_diag at SIGMA_EPSILON: a stored sigma at the floor
    (float32 rounds it just below 0.01) means the population spread was no larger."""
    pat = _make_pattern(sigma_diag=[1.0, 0.01, 0.0101])
    warnings = GDSNavigator._compute_dim_quality_warnings(pat)
    assert [w["dim_label"] for w in warnings if w["type"] == "dead_dim"] == ["line_1"]


def test_sparse_dim_flagged_when_median_zero_p99_positive():
    """p50 == 0 AND p99 > 0 → sparse_dim warning."""
    pat = _make_pattern(
        sigma_diag=[1.0, 1.0],
        dim_percentiles={
            "line_0": {"p25": 0.5, "p50": 1.0, "p75": 2.0, "p99": 5.0, "max": 10.0},
            "line_1": {"p25": 0.0, "p50": 0.0, "p75": 0.0, "p99": 5.0, "max": 100.0},
        },
    )
    warnings = GDSNavigator._compute_dim_quality_warnings(pat)
    sparse = [w for w in warnings if w["type"] == "sparse_dim"]
    assert len(sparse) == 1
    assert sparse[0]["dim_label"] == "line_1"
    assert "median = 0" in sparse[0]["reason"]
    assert "Bregman" in sparse[0]["advice"]


def test_sparse_dim_not_flagged_when_p99_zero():
    """p50 == 0 AND p99 == 0 — fully zero, NOT flagged as sparse
    (would be dead-via-percentiles, and there's nothing to surface
    against). Keep the false-positive count low."""
    pat = _make_pattern(
        sigma_diag=[1.0],
        dim_percentiles={
            "all_zero": {"p25": 0.0, "p50": 0.0, "p75": 0.0, "p99": 0.0, "max": 0.0},
        },
    )
    warnings = GDSNavigator._compute_dim_quality_warnings(pat)
    assert all(w["type"] != "sparse_dim" for w in warnings)


def test_sparse_dim_fraction_zero_buckets():
    """Fraction-zero estimate from percentile pattern."""
    # ≥75% zeros: p25/p50/p75 all zero, p99 positive
    pat_75 = _make_pattern(
        sigma_diag=[1.0],
        dim_percentiles={
            "line_0": {"p25": 0.0, "p50": 0.0, "p75": 0.0, "p99": 10.0, "max": 100.0},
        },
    )
    w75 = GDSNavigator._compute_dim_quality_warnings(pat_75)
    assert ">=0.75" in w75[0]["reason"]

    # 50-75% zeros: p25/p50 zero, p75 positive
    pat_50 = _make_pattern(
        sigma_diag=[1.0],
        dim_percentiles={
            "line_0": {"p25": 0.0, "p50": 0.0, "p75": 1.0, "p99": 10.0, "max": 100.0},
        },
    )
    w50 = GDSNavigator._compute_dim_quality_warnings(pat_50)
    assert "0.50-0.75" in w50[0]["reason"]

    # 25-50% zeros: p25 zero, p50 positive
    # (sparse signature requires p50 == 0 in the current rule, so this
    # case actually does NOT fire a sparse_dim warning — it's borderline
    # and the rule prefers no false positive.)
    pat_25 = _make_pattern(
        sigma_diag=[1.0],
        dim_percentiles={
            "line_0": {"p25": 0.0, "p50": 0.5, "p75": 1.0, "p99": 10.0, "max": 100.0},
        },
    )
    w25 = GDSNavigator._compute_dim_quality_warnings(pat_25)
    assert all(w["type"] != "sparse_dim" for w in w25)


def test_dead_and_sparse_can_coexist():
    """A pattern with both classes flagged returns both warnings.
    Filters out other auditor types that may coincidentally fire on the
    fixture (e.g. dominant_dim_mass when one surviving-sigma dim drives
    the p99-tail mass)."""
    pat = _make_pattern(
        sigma_diag=[1.0, 0.0, 1.0],  # dim 1 is dead
        dim_percentiles={
            "line_0": {"p25": 1.0, "p50": 5.0, "p75": 10.0, "p99": 50.0, "max": 100.0},
            "line_2": {"p25": 0.0, "p50": 0.0, "p75": 0.0, "p99": 5.0, "max": 100.0},
        },
    )
    warnings = GDSNavigator._compute_dim_quality_warnings(pat)
    scoped = {w["type"] for w in warnings if w["type"] in {"dead_dim", "sparse_dim"}}
    assert scoped == {"dead_dim", "sparse_dim"}


def test_warning_carries_advice_field():
    """Every warning must carry a dim_label, reason, and advice — the
    advice is the actionable surface for investigators."""
    pat = _make_pattern(
        sigma_diag=[0.0],
        dim_percentiles={
            "line_0": {"p25": 0.0, "p50": 0.0, "p75": 0.0, "p99": 5.0, "max": 100.0},
        },
    )
    warnings = GDSNavigator._compute_dim_quality_warnings(pat)
    for w in warnings:
        assert "type" in w
        assert "dim_label" in w
        assert "reason" in w
        assert "advice" in w
        assert w["type"] in ("dead_dim", "sparse_dim")
        assert isinstance(w["advice"], str) and len(w["advice"]) > 20


def test_pattern_with_no_dim_percentiles_only_dead_warnings():
    """Spheres built before dim_percentiles cache populated → only
    dead-dim path fires (sigma_diag is always there)."""
    pat = _make_pattern(
        sigma_diag=[1.0, 0.0, 1.0],
        dim_percentiles=None,
    )
    warnings = GDSNavigator._compute_dim_quality_warnings(pat)
    types = {w["type"] for w in warnings}
    assert types == {"dead_dim"}


def test_pattern_with_no_sigma_returns_only_sparse_warnings():
    """Defensive — if sigma_diag is somehow None, dead-dim path is
    skipped silently (sparse-dim path still works)."""
    pat = _make_pattern(
        sigma_diag=[1.0],
        dim_percentiles={
            "line_0": {"p25": 0.0, "p50": 0.0, "p75": 0.0, "p99": 5.0, "max": 100.0},
        },
    )
    pat.sigma_diag = None  # type: ignore[assignment]
    warnings = GDSNavigator._compute_dim_quality_warnings(pat)
    types = {w["type"] for w in warnings}
    assert types == {"sparse_dim"}


_SPARSE = {"p25": 0.0, "p50": 0.0, "p75": 0.0, "p99": 3.0, "max": 9.0}


def test_sparse_dim_ignores_columns_outside_the_pattern():
    """Percentiles cached for a column that is not a dim of the pattern give no warning."""
    pat = _make_pattern(
        sigma_diag=[0.5, 1.0],
        dim_percentiles={"line_0": _SPARSE, "not_a_dim": _SPARSE},
    )
    warnings = GDSNavigator._compute_dim_quality_warnings(pat)
    assert [w["dim_label"] for w in warnings if w["type"] == "sparse_dim"] == ["line_0"]


def test_calibrated_pattern_has_no_kind_or_z_score_advice():
    """The calibrated score ranks each dim, so kind tags and z-score shape do not reach
    the verdict: no sparse_dim / negative_space / dominant_dim_mass / kind_mismatch."""
    pat = _make_pattern(
        sigma_diag=[0.5, 1.0],
        dim_percentiles={"line_0": _SPARSE, "line_1": _SPARSE},
        dimension_kinds=["gaussian", "gaussian"],
    )
    assert {w["type"] for w in GDSNavigator._compute_dim_quality_warnings(pat)} & {
        "sparse_dim",
        "negative_space",
    }
    pat.score_dims = ["line_0", "line_1"]
    types = {w["type"] for w in GDSNavigator._compute_dim_quality_warnings(pat)}
    assert not types & {"sparse_dim", "negative_space", "dominant_dim_mass", "kind_mismatch"}


def test_calibrated_dead_dim_fires_for_every_dim():
    """A constant column is dead under ranks too. A score dim adds nothing to the
    verdict; any other dim adds nothing to the delta_norm-based tools."""
    pat = _make_pattern(sigma_diag=[0.0, 0.01, 1.0])
    pat.score_dims = ["line_1", "line_2"]
    dead = [w for w in GDSNavigator._compute_dim_quality_warnings(pat) if w["type"] == "dead_dim"]
    assert [w["dim_label"] for w in dead] == ["line_0", "line_1"]
    assert "delta_norm" in dead[0]["advice"]
    assert "score" in dead[1]["advice"] and "delta_norm" not in dead[1]["advice"]


def test_varying_score_dim_below_the_floor_is_not_dead_for_the_score():
    """A score dim with tiny but varying values: its sigma sits at the floor, yet the
    calibrated score ranks its natural values, so it still counts in the verdict."""
    pat = _make_pattern(sigma_diag=[0.01, 0.01, 1.0])
    pat.score_dims = ["line_0", "line_1", "line_2"]
    # line_1's reference sketch is flat (constant values); line_0's varies.
    warnings = GDSNavigator._compute_dim_quality_warnings(
        pat, flat_score_dims=frozenset({"line_1"})
    )
    dead = [w for w in warnings if w["type"] == "dead_dim"]
    assert [w["dim_label"] for w in dead] == ["line_1"]
    assert "adds nothing to the score" in dead[0]["advice"]
    [low] = [w for w in warnings if w["type"] == "below_scale_floor"]
    assert low["dim_label"] == "line_0"
    assert "adds nothing to the score" not in low["advice"]
    assert "rescale" in low["advice"].lower()


def test_varying_dim_below_the_floor_vs_constant_dim():
    """Without a score reference the cached min / max tell a constant column from a
    varying one whose spread is below the floor."""
    pat = _make_pattern(
        sigma_diag=[0.01, 0.01],
        dim_percentiles={
            "line_0": {"min": 0.0, "p25": 0.0, "p50": 0.0, "p75": 0.0, "p99": 0.0, "max": 0.0112},
            "line_1": {"min": 3.0, "p25": 3.0, "p50": 3.0, "p75": 3.0, "p99": 3.0, "max": 3.0},
        },
    )
    warnings = GDSNavigator._compute_dim_quality_warnings(pat)
    assert [w["dim_label"] for w in warnings if w["type"] == "dead_dim"] == ["line_1"]
    assert [w["dim_label"] for w in warnings if w["type"] == "below_scale_floor"] == ["line_0"]


def test_dead_dim_indices_follow_the_dead_dim_rule(monkeypatch):
    """find_clusters & co. name the same dead dims as sphere_overview's dead_dim."""
    from types import SimpleNamespace

    pat = _make_pattern(
        sigma_diag=[0.01, 0.01, 1.0],
        dim_percentiles={
            "line_0": {"min": 0.0, "p25": 0.0, "p50": 0.0, "p75": 0.0, "p99": 0.0, "max": 1.0},
            "line_1": {"min": 2.0, "p25": 2.0, "p50": 2.0, "p75": 2.0, "p99": 2.0, "max": 2.0},
            "line_2": {"min": 0.0, "p25": 0.0, "p50": 0.0, "p75": 0.0, "p99": 0.0, "max": 5.0},
        },
    )
    nav = object.__new__(GDSNavigator)
    nav._dead_dim_cache = {}
    nav._storage = SimpleNamespace(read_sphere=lambda: SimpleNamespace(patterns={"p_test": pat}))
    monkeypatch.setattr(GDSNavigator, "_resolve_version", lambda self, pid: 1)
    # line_2 is a rare-event dim (zero up to p99): not dead.
    assert nav.dead_dim_indices("p_test") == [1]


def test_reader_names_score_dims_with_a_flat_reference_sketch(tmp_path):
    from hypertopos.storage.reader import GDSReader

    ref = tmp_path / "_gds_meta" / "reference" / "p"
    ref.mkdir(parents=True)
    np.savez(
        ref / "v=1.npz",
        dims=np.array(["a", "b"], dtype=np.str_),
        cdf_grid=np.array([[0.0, 0.0, 0.0], [0.0, 1e-7, 3e-5]]),
    )
    reader = object.__new__(GDSReader)
    reader._base = tmp_path
    reader.meta_root = tmp_path
    assert reader.read_reference_flat_dims("p", epoch=1) == frozenset({"a"})


def _prop_pattern(mu: list[float], sigma: list[float]) -> Pattern:
    pat = _make_pattern(sigma_diag=sigma)
    pat.prop_columns = ["flag_a", "flag_b"]
    pat.relations = pat.relations[: len(sigma) - 2]
    pat.mu = np.asarray(mu, dtype=np.float32)
    return pat


def test_constant_property_dim_is_dead_at_its_own_floor():
    """Property columns are 0/1 presence flags floored at 0.2, not 0.01: a flag
    present on every row (mu 1) or none (mu 0) is constant and therefore dead."""
    pat = _prop_pattern(mu=[0.0, 1.0, 0.0], sigma=[1.0, 0.2, 0.2])
    dead = [
        w["dim_label"]
        for w in GDSNavigator._compute_dim_quality_warnings(pat)
        if w["type"] == "dead_dim"
    ]
    assert dead == ["flag_a", "flag_b"]


def test_rare_property_flag_at_its_floor_is_not_reported():
    """A flag on 1% of rows varies; its sigma sits at the property floor by design
    (it caps the delta), so it is neither dead nor below the scale floor."""
    pat = _prop_pattern(mu=[0.0, 0.01, 0.5], sigma=[1.0, 0.2, 0.5])
    types = {w["dim_label"]: w["type"] for w in GDSNavigator._compute_dim_quality_warnings(pat)}
    assert "flag_a" not in types and "flag_b" not in types


def test_property_named_like_a_relation_keeps_both_rules():
    """A property column sharing a relation's name sits at its own position:
    the dead relation dim and the constant property are both reported."""
    rels = [
        RelationDef(line_id="status", direction="in", required=True),
        RelationDef(line_id="b", direction="in", required=True),
    ]
    pat = _make_pattern(sigma_diag=[0.01, 1.0, 0.2], relations=rels)
    pat.prop_columns = ["status"]
    pat.mu = np.asarray([0.0, 0.0, 1.0], dtype=np.float32)
    dead = [w for w in GDSNavigator._compute_dim_quality_warnings(pat) if w["type"] == "dead_dim"]
    assert len(dead) == 2


def test_dead_dim_indices_point_at_the_dead_slot_when_labels_repeat():
    """A healthy relation and a constant property share the label 'status':
    only the property's slot is dead."""
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    rels = [
        RelationDef(line_id="status", direction="in", required=True),
        RelationDef(line_id="b", direction="in", required=True),
    ]
    pat = _make_pattern(sigma_diag=[1.0, 1.0, 0.2], relations=rels)
    pat.prop_columns = ["status"]
    pat.mu = np.asarray([0.0, 0.0, 1.0], dtype=np.float32)
    nav = GDSNavigator.__new__(GDSNavigator)
    nav._dead_dim_cache = {}
    nav._storage = MagicMock()
    nav._storage.read_sphere.return_value = SimpleNamespace(patterns={"p_test": pat})
    nav._resolve_version = lambda pid: 1  # type: ignore[method-assign]
    nav._flat_score_dims = lambda p: None  # type: ignore[method-assign]
    assert nav.dead_dim_indices("p_test") == [2]
