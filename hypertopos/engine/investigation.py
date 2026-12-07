# Copyright (C) 2026 Karol Kędzia
# Licensed under the Business Source License 1.1 (the "License");
# you may not use this file except in compliance with the License.
# See LICENSE.md in the repository root for full terms.
"""Investigative explanation engine for anomalous entities."""

from __future__ import annotations

from typing import Any

import numpy as np

from hypertopos.engine import verdict
from hypertopos.engine.geometry import GDSEngine, _per_dim_anomaly_contributions


def calibrated_severity(conformal_p: float, alpha: float, *, is_anomaly: bool | None = None) -> str:
    """Severity of a calibrated row from its p-value and the alarm budget ``alpha``.

    ``normal`` iff the stored ``is_anomaly`` flag is False; a flagged row is
    ``low`` / ``medium`` / ``high`` / ``extreme`` at ``alpha``, ``alpha/2``,
    ``alpha/5`` and ``alpha/50``. Without the flag it is ``conformal_p <=
    alpha`` compared at the float32 precision ``conformal_p`` is stored in.
    """
    if is_anomaly is None:
        is_anomaly = bool(np.float32(conformal_p) <= np.float32(alpha))
    return verdict.severity(is_anomaly=is_anomaly, conformal_p=conformal_p, alpha=alpha)


def build_calibrated_explanation(
    *,
    conformal_p: float,
    anomaly_score: float,
    alpha: float,
    axis_ranks: dict[str, float],
    axis_bits: dict[str, float],
    dim_bits: dict[str, float],
    score_delta: dict[str, float],
    delta_norm: float,
    temporal_slices: int | None = None,
    reputation: dict[str, Any] | None = None,
    is_anomaly: bool | None = None,
) -> dict[str, Any]:
    """Explanation of an entity on a pattern ranked by its calibrated evidence score.

    ``bits = -log2(conformal_p)`` is split exactly over the axes (``axes``) and,
    within the Mahalanobis axis, over the named dimensions (``top_dimensions``,
    each with its rank-Gaussian coordinate ``z``). ``delta_norm`` is the
    shape-space norm, reported for reference only — the boundary is the
    alarm budget ``alpha`` on ``conformal_p``. ``is_anomaly`` is the stored
    flag: ``severity`` is ``normal`` iff it is False.
    """
    severity = calibrated_severity(conformal_p, alpha, is_anomaly=is_anomaly)
    result: dict[str, Any] = {
        "severity": severity,
        "conformal_p": float(conformal_p),
        "anomaly_score": float(anomaly_score),
        "delta_norm": round(delta_norm, 4),
    }
    if severity != "normal":
        bits = sum(axis_bits.values())
        result["bits"] = round(bits, 4)
        result["axes"] = {
            a: {"rank": round(axis_ranks[a], 4), "bits": round(b, 4)} for a, b in axis_bits.items()
        }
        result["top_dimensions"] = [
            {
                "dim": d,
                "z": round(score_delta[d], 4),
                "bits": round(b, 4),
                "pct_of_total": round(100.0 * b / bits, 1) if bits > 0 else 0.0,
            }
            for d, b in sorted(dim_bits.items(), key=lambda kv: -kv[1])
            if b > 0
        ]
    if temporal_slices is not None:
        result["temporal_slices"] = temporal_slices
    if reputation is not None:
        result["reputation"] = reputation
    return result


def build_explanation(
    delta: np.ndarray | list[float],
    dim_labels: list[str],
    theta_norm: float,
    delta_norm: float,
    temporal_slices: int | None = None,
    reputation: dict[str, Any] | None = None,
    dimension_kinds: list[str] | None = None,
    is_anomaly: bool | None = None,
) -> dict[str, Any]:
    """Build structured anomaly explanation combining all available signals.

    ``top_dimensions`` ranks every dim by its share of ``delta_norm**2``
    (``delta[i]**2 / sum(delta**2)``) — the metric behind ``is_anomaly`` —
    so ``top_dimensions[0]`` is the dim whose return to its population mu
    drops ``delta_norm`` most. Each entry is ``{dim, kind, delta,
    pct_of_total}``: ``dim`` is the label, ``kind`` the dim's distribution
    family tag (present when *dimension_kinds* is given), ``delta`` the
    signed stored delta. Dims with no share are left out.

    ``is_anomaly`` is the stored flag (pass the row's own group θ as
    *theta_norm* on a grouped pattern); without it the builder's rule
    ``theta_norm > 0 and delta_norm >= theta_norm`` decides.
    """
    delta = np.asarray(delta, dtype=np.float64)

    if is_anomaly is None:
        is_anomaly = theta_norm > 0 and delta_norm >= theta_norm
    severity = verdict.severity(
        is_anomaly=is_anomaly,
        conformal_p=None,
        alpha=None,
        delta_norm=delta_norm,
        theta=theta_norm,
    )
    if severity == "normal":
        return {
            "severity": "normal",
            "delta_norm": round(delta_norm, 4),
            "theta_norm": round(theta_norm, 4),
        }

    ratio = delta_norm / theta_norm if theta_norm > 0 else 0.0

    witness = GDSEngine.witness_set(delta, theta_norm, dim_labels)
    anti_w = GDSEngine.anti_witness(delta, theta_norm, dim_labels)

    kinds = (
        dimension_kinds
        if dimension_kinds is not None and len(dimension_kinds) == len(delta)
        else None
    )
    contribs = _per_dim_anomaly_contributions(delta)
    total = float(contribs.sum())
    n = min(len(dim_labels), len(contribs))
    # Stable sort: ties keep dim order, so top_dimensions[0] matches the
    # np.argmax pick of reliability_flags.dominant_dim.
    order = sorted(range(n), key=lambda j: -contribs[j]) if total > 0 else []
    top_dims: list[dict[str, Any]] = []
    for i in order:
        pct = round(100.0 * float(contribs[i]) / total, 1)
        if pct <= 0.0:
            continue
        entry: dict[str, Any] = {"dim": dim_labels[i]}
        if kinds is not None:
            entry["kind"] = kinds[i]
        entry["delta"] = round(float(delta[i]), 4)
        entry["pct_of_total"] = pct
        top_dims.append(entry)

    result: dict[str, Any] = {
        "severity": severity,
        "delta_norm": round(delta_norm, 4),
        "theta_norm": round(theta_norm, 4),
        "ratio": round(ratio, 2),
        "witness": witness,
        "repair": anti_w,
        "top_dimensions": top_dims,
    }
    if temporal_slices is not None:
        result["temporal_slices"] = temporal_slices
    if reputation is not None:
        result["reputation"] = reputation
    return result
