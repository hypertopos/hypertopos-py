# Copyright (C) 2026 Karol Kędzia
# Licensed under the Business Source License 1.1 (the "License");
# you may not use this file except in compliance with the License.
# See LICENSE.md in the repository root for full terms.
"""One verdict rule for every reader of the stored geometry.

The stored ``is_anomaly`` column is the verdict of every pattern: decided at
write time by ``robust.is_anomaly`` on calibrated patterns (float64 p-value
against the alarm budget) and by the θ rule ``delta_norm >= θ`` (the row's
group θ on grouped patterns) on the others. Readers take that flag; they never
re-threshold the stored ``conformal_p``, which is float32: a p-value exactly at
the budget is flagged in float64 while ``float32(0.05) <= 0.05`` is False.
"""

from __future__ import annotations

from typing import Any

import numpy as np

_ALPHA_ATOL = 1e-12


# Relative float32 round-trip error of a delta norm recomputed from stored
# float32 deltas: a row the build flagged exactly at θ comes back a few 1e-7
# under it and must stay flagged.
THETA_ROUND_TRIP = 1e-6


def at_or_above_theta(delta_norm: float, theta_norm: float) -> bool:
    """The build's θ rule (``delta_norm >= θ``, θ > 0) on a recomputed delta norm."""
    return theta_norm > 0.0 and delta_norm >= theta_norm * (1.0 - THETA_ROUND_TRIP)


def budget_alpha(anomaly_percentile: float) -> float:
    """Alarm budget of a pattern: ``1 - anomaly_percentile / 100``."""
    return 1.0 - float(anomaly_percentile) / 100.0


def stored_alpha(alpha: float) -> float:
    """``alpha`` rounded to the precision of the stored ``conformal_p`` (float32).

    Rounding is monotone, so every p-value at or below ``alpha`` in float64 is
    still at or below ``stored_alpha(alpha)`` after it is stored as float32.
    The only values this cannot separate are p-values within one float32 ulp
    of ``alpha`` (about 6e-8 relative), which storage has already merged.
    """
    return float(np.float32(alpha))


def stable_at_alpha(
    *,
    is_anomaly: bool,
    conformal_p: float | None,
    alpha: float,
    budget: float,
) -> bool | None:
    """Whether a row is flagged at the alarm level ``alpha``.

    At the pattern's own ``budget`` the answer is the stored flag. At any other
    level it is ``conformal_p <= alpha`` compared in float32 (see
    :func:`stored_alpha`), or ``None`` when the row has no p-value.
    """
    if abs(alpha - budget) <= _ALPHA_ATOL:
        return bool(is_anomaly)
    if conformal_p is None:
        return None
    return bool(np.float32(conformal_p) <= np.float32(alpha))


def severity(
    *,
    is_anomaly: bool,
    conformal_p: float | None,
    alpha: float | None,
    delta_norm: float | None = None,
    theta: float | None = None,
) -> str:
    """Severity tier of a row: ``normal`` iff the stored flag is False.

    A flagged row is tiered by ``conformal_p`` against ``alpha`` on a
    calibrated pattern — ``extreme`` / ``high`` / ``medium`` at ``alpha/50``,
    ``alpha/5`` and ``alpha/2``, else ``low`` — or by ``delta_norm / theta``
    on a θ pattern — ``extreme`` / ``high`` / ``medium`` at 2.5, 1.5 and 1.1,
    else ``low``. A flagged row with neither input is ``low``, the tier at the
    boundary that every flagged row has reached.
    """
    if not is_anomaly:
        return "normal"
    if conformal_p is not None and alpha is not None:
        if conformal_p <= alpha / 50:
            return "extreme"
        if conformal_p <= alpha / 5:
            return "high"
        if conformal_p <= alpha / 2:
            return "medium"
        return "low"
    if delta_norm is not None and theta is not None and theta > 0:
        ratio = delta_norm / theta
        if ratio >= 2.5:
            return "extreme"
        if ratio >= 1.5:
            return "high"
        if ratio >= 1.1:
            return "medium"
    return "low"


# One evidence vocabulary for every surface (MCP, Python, Spark).
CALIBRATION_STATUSES = ("ok", "drift", "stale", "untested", "window_mismatch")
"""``ok``: tested and not rejected (or nothing new to test); ``drift``: the scored
rows no longer follow the calibrated population; ``stale``: the calibration is
older than its age limit; ``untested``: not tested (``reason`` says why);
``window_mismatch``: a Spark batch spans another window length than the calibration."""
UNTESTED_REASONS = ("too_few_rows", "scored_with_population")
"""Why a status is ``untested``: under the rows a test needs, or (Spark, per group)
the rows were scored against the whole population, whose distribution is not theirs."""
GUARANTEES = ("marginal", "none")
CALIBRATION_KEYS = ("status", "guarantee", "scope", "n_ref", "calibrated_at")
"""Fields of every ``calibration`` object; ``reason`` is added when ``untested``."""
SCOPES = ("global", "group", "pooled")
SEVERITIES = ("normal", "low", "medium", "high", "extreme")
DIMENSION_SHARE_CUT_PCT = 5.0
"""Smallest share of the evidence (percent) a dimension needs to be named."""


def dimension_entries(
    names: list[str],
    values: np.ndarray,
    shares_pct: np.ndarray,
    *,
    value_key: str,
    top_n: int | None = 3,
) -> list[dict[str, Any]]:
    """The dimensions behind a row's evidence, largest share first.

    ``{dim, <value_key>, pct_of_total}`` per dimension with at least
    ``DIMENSION_SHARE_CUT_PCT`` percent of the evidence: ``value_key`` is ``z``
    for the rank-Gaussian coordinate of a calibrated pattern and ``delta`` for
    the stored standardised deviation of a θ pattern.
    """
    order = np.argsort(-shares_pct, kind="stable")
    entries = [
        {
            "dim": names[i],
            value_key: round(float(values[i]), 4),
            "pct_of_total": round(float(shares_pct[i]), 1),
        }
        for i in order
        if shares_pct[i] >= DIMENSION_SHARE_CUT_PCT
    ]
    return entries if top_n is None else entries[:top_n]
