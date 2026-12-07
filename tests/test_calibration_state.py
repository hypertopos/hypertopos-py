# Copyright (C) 2026 Karol Kędzia
# Licensed under the Business Source License 1.1 (the "License");
# you may not use this file except in compliance with the License.
# See LICENSE.md in the repository root for full terms.
"""``calibration_state``: the one calibration contract every verdict-bearing response carries."""

from __future__ import annotations

import dataclasses

import pytest
from test_builder_robust import _builder

from hypertopos.sphere import HyperSphere

PID = "account_pattern"


@pytest.fixture(scope="module")
def nav(tmp_path_factory: pytest.TempPathFactory):  # type: ignore[no-untyped-def]
    out = tmp_path_factory.mktemp("calstate") / "sphere"
    _builder(out).build()
    return HyperSphere.open(str(out)).session("t").navigator()


def _alert(check_type: str) -> dict:  # type: ignore[type-arg]
    return {"check_type": check_type, "pattern_id": PID, "severity": "MEDIUM"}


def test_freshly_calibrated_pattern_is_ok(nav) -> None:  # type: ignore[no-untyped-def]
    state = nav.calibration_state(PID)
    ref = nav._storage.read_reference(PID)
    pattern = nav._storage.read_sphere().patterns[PID]
    epoch = pattern.last_calibrated_at or pattern.computed_at
    assert state == {
        "status": "ok",
        "guarantee": "marginal",
        "scope": "global",
        "n_ref": int(ref.n_fitted),
        "calibrated_at": epoch.isoformat(),
    }


def test_drift_wins_over_stale(nav, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    nav._calibration_state_cache.clear()
    monkeypatch.setattr(nav, "_check_calibration_age", lambda pid: [_alert("calibration_age")])
    assert nav.calibration_state(PID)["status"] == "stale"
    nav._calibration_state_cache.clear()
    monkeypatch.setattr(
        nav, "_check_drift_since_calibration", lambda pid: [_alert("population_drift")]
    )
    assert nav.calibration_state(PID)["status"] == "drift"
    nav._calibration_state_cache.clear()


def test_status_agrees_with_check_alerts(nav, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    nav._calibration_state_cache.clear()
    monkeypatch.setattr(
        nav, "_check_drift_since_calibration", lambda pid: [_alert("alarm_rate_drift")]
    )
    kinds = {a["check_type"] for a in nav._check_calibration_staleness(PID)}
    assert "alarm_rate_drift" in kinds
    assert nav.calibration_state(PID)["status"] == "drift"
    nav._calibration_state_cache.clear()


def test_theta_pattern_has_no_guarantee(nav, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    sphere = nav._storage.read_sphere()
    theta_pat = dataclasses.replace(sphere.patterns[PID], score_dims=())
    patched = dataclasses.replace(sphere, patterns={**sphere.patterns, PID: theta_pat})
    monkeypatch.setattr(nav._storage, "read_sphere", lambda *a, **k: patched)
    nav._calibration_state_cache.clear()
    state = nav.calibration_state(PID)
    assert state["guarantee"] == "none"
    assert state["n_ref"] == theta_pat.population_size
    nav._calibration_state_cache.clear()


def test_state_is_cached_per_calibration(nav, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    nav._calibration_state_cache.clear()
    nav.calibration_state(PID)
    calls = []
    monkeypatch.setattr(nav, "_check_calibration_staleness", lambda pid: calls.append(pid) or [])
    nav.calibration_state(PID)
    assert calls == []


def _coverage(n_new: int, pre_oof: bool = False):  # type: ignore[no-untyped-def]
    return lambda pid: {"n_new": n_new, "pre_oof": pre_oof}


def test_too_few_new_rows_are_untested(nav, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """New rows exist but too few for the drift tests: nothing was tested, so not 'ok'."""
    nav._calibration_state_cache.clear()
    monkeypatch.setattr(nav, "_calibration_coverage", _coverage(40))
    state = nav.calibration_state(PID)
    assert state["status"] == "untested"
    assert state["guarantee"] == "marginal"
    nav._calibration_state_cache.clear()


def test_no_new_rows_is_ok(nav, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """Every row is in the calibration population: the in-sample guarantee holds."""
    nav._calibration_state_cache.clear()
    monkeypatch.setattr(nav, "_calibration_coverage", _coverage(0))
    assert nav.calibration_state(PID)["status"] == "ok"
    nav._calibration_state_cache.clear()


def test_drift_voids_the_guarantee(nav, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    nav._calibration_state_cache.clear()
    monkeypatch.setattr(
        nav, "_check_drift_since_calibration", lambda pid: [_alert("population_drift")]
    )
    state = nav.calibration_state(PID)
    assert (state["status"], state["guarantee"]) == ("drift", "none")
    nav._calibration_state_cache.clear()


def test_pre_out_of_fold_reference_has_no_guarantee_for_new_rows(nav, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """A reference calibrated in sample over-flags later rows: no guarantee once they exist."""
    nav._calibration_state_cache.clear()
    monkeypatch.setattr(nav, "_calibration_coverage", _coverage(500, pre_oof=True))
    assert nav.calibration_state(PID)["guarantee"] == "none"
    nav._calibration_state_cache.clear()
    monkeypatch.setattr(nav, "_calibration_coverage", _coverage(0, pre_oof=True))
    assert nav.calibration_state(PID)["guarantee"] == "marginal"
    nav._calibration_state_cache.clear()


def test_mixture_pattern_scope_is_its_components(nav, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    from hypertopos.model.sphere import GMMComponent

    sphere = nav._storage.read_sphere()
    base = sphere.patterns[PID]
    comp = [
        GMMComponent(mu=base.mu, sigma_diag=base.sigma_diag, theta=base.theta, population_size=n)
        for n in (70, 30)
    ]
    mix = dataclasses.replace(base, score_dims=(), gmm_components=comp)
    patched = dataclasses.replace(sphere, patterns={**sphere.patterns, PID: mix})
    monkeypatch.setattr(nav._storage, "read_sphere", lambda *a, **k: patched)
    nav._calibration_state_cache.clear()
    state = nav.calibration_state(PID)
    assert (state["scope"], state["n_ref"], state["guarantee"]) == ("group", 30, "none")
    nav._calibration_state_cache.clear()


def test_check_alerts_runs_calibration_checks_without_geometry_stats(nav, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """The calibration checks do not depend on the stats cache: a pattern without it
    still reports the alerts its calibration status is derived from."""
    monkeypatch.setattr(nav._storage, "read_geometry_stats", lambda *a, **k: None)
    monkeypatch.setattr(nav, "_check_calibration_age", lambda pid: [_alert("calibration_age")])
    kinds = {a["check_type"] for a in nav.check_alerts(PID)["alerts"]}
    assert "calibration_age" in kinds
