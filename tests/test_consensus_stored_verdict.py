# Copyright (C) 2026 Karol Kędzia
# Licensed under the Business Source License 1.1 (the "License");
# you may not use this file except in compliance with the License.
# See LICENSE.md in the repository root for full terms.
"""The pattern's own detector votes the stored verdict, not a fixed p cut."""

from __future__ import annotations

from hypertopos.navigation.navigator import GDSNavigator


def _nav(monkeypatch, rows, flags):  # type: ignore[no-untyped-def]
    nav = GDSNavigator.__new__(GDSNavigator)
    monkeypatch.setattr(nav, "combine_anomaly_pvalues", lambda *a, **k: rows)
    monkeypatch.setattr(nav, "_stored_anomaly_flags", lambda pid, keys: flags)
    return nav


def test_flagged_entity_votes_anomalous_above_the_fixed_cut(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """p = 0.0246 at a 5% budget is flagged: the pattern's detector says anomalous."""
    p_per_detector = {"pattern_score": 0.0246, "hub": 0.7}
    rows = [{"primary_key": "42", "p_per_detector": p_per_detector, "hmp": 0.05}]
    out = _nav(monkeypatch, rows, {"42": True}).classify_detector_consensus("p")
    assert out[0]["anomalous_detectors"] == ["pattern_score"]
    assert out[0]["classification"] == "mixed_signal"


def test_unflagged_entity_never_votes_anomalous(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    rows = [{"primary_key": "7", "p_per_detector": {"pattern_score": 0.004}, "hmp": 0.004}]
    out = _nav(monkeypatch, rows, {"7": False}).classify_detector_consensus("p")
    assert out[0]["anomalous_detectors"] == []
    assert out[0]["borderline_detectors"] == ["pattern_score"]


def test_other_detectors_keep_the_threshold(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    rows = [
        {"primary_key": "1", "p_per_detector": {"hub": 0.004, "pattern_score": 0.9}, "hmp": 0.01}
    ]
    out = _nav(monkeypatch, rows, {"1": False}).classify_detector_consensus("p")
    assert out[0]["anomalous_detectors"] == ["hub"]
    assert out[0]["normal_detectors"] == ["pattern_score"]


def test_old_detector_name_fails_loudly():
    import pytest

    from hypertopos.navigation.navigator import GDSNavigator

    nav = GDSNavigator.__new__(GDSNavigator)
    with pytest.raises(ValueError, match="pattern_score"):
        nav.combine_anomaly_pvalues("p", detectors=("delta_norm",))


def test_a_normal_segment_is_not_a_dissent(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """segment_shift scores the entity's segment: an ordinary segment says nothing
    against a flagged entity, so it abstains instead of voting normal."""
    p_per_detector = {"pattern_score": 0.001, "segment_shift": 0.6}
    rows = [{"primary_key": "3", "p_per_detector": p_per_detector, "hmp": 0.002}]
    out = _nav(monkeypatch, rows, {"3": True}).classify_detector_consensus("p")
    assert out[0]["normal_detectors"] == []
    assert out[0]["borderline_detectors"] == ["segment_shift"]
    assert out[0]["classification"] == "single_detector_signal"


def test_an_anomalous_segment_still_supports(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    p_per_detector = {"pattern_score": 0.001, "segment_shift": 0.001}
    rows = [{"primary_key": "3", "p_per_detector": p_per_detector, "hmp": 0.001}]
    out = _nav(monkeypatch, rows, {"3": True}).classify_detector_consensus("p")
    assert out[0]["classification"] == "anomalous_consensus"


def test_old_detector_name_in_weights_fails_loudly():
    import pytest

    nav = GDSNavigator.__new__(GDSNavigator)
    with pytest.raises(ValueError, match="pattern_score"):
        nav.combine_anomaly_pvalues("p", weights={"delta_norm": 2.0})
