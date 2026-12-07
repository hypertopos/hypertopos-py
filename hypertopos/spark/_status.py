# Copyright (C) 2026 Karol Kędzia
# Licensed under the Business Source License 1.1 (the "License");
# you may not use this file except in compliance with the License.
# See LICENSE.md in the repository root for full terms.
"""``calibration_status``: do newly scored rows still come from the calibrated population?"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from pyspark.sql import DataFrame

from hypertopos.engine import drift_stats as ds
from hypertopos.engine.robust import Reference
from hypertopos.engine.verdict import (
    CALIBRATION_STATUSES,
    GUARANTEES,
    SCOPES,
    UNTESTED_REASONS,
)
from hypertopos.scoring import POOLED_GROUP, FrozenCalibration
from hypertopos.spark._explain import Sphere, sphere_of
from hypertopos.spark._plan import EVENT_TIMES, FIRST_EVENT, LAST_EVENT, window_days

# The shared evidence vocabulary (Spark never reports ``stale``: a batch carries no
# calibration age).
OK, DRIFT, _STALE, UNTESTED, WINDOW_MISMATCH = CALIBRATION_STATUSES
TOO_FEW_ROWS, SCORED_WITH_POPULATION = UNTESTED_REASONS
MARGINAL, NO_GUARANTEE = GUARANTEES
GLOBAL, GROUP, POOLED = SCOPES

MIN_ROWS = 100
"""Fewest rows a test runs on: the batch, and each group's reference with ``score_per_group``."""
WINDOW_RATIO_MIN = 0.95
"""Shortest window (share of calibration window) that keeps per-row flag probability at most α."""
WINDOW_RATIO_MAX = 1.0
"""Longest scored window, as a share of the calibration window (a 5 % longer one already fails)."""
_COUNTS_DDL = (
    "unit string, rows long, flagged long, idx array<int>, cnt array<long>, "
    "first_event double, last_event double"
)
_COUNTS = pa.schema(
    [
        ("unit", pa.string()),
        ("rows", pa.int64()),
        ("flagged", pa.int64()),
        ("idx", pa.list_(pa.int32())),
        ("cnt", pa.list_(pa.int64())),
        (FIRST_EVENT, pa.float64()),
        (LAST_EVENT, pa.float64()),
    ]
)


def calibration_status(scored: DataFrame, like: DataFrame | Sphere) -> dict[str, Any]:
    """Test whether the rows of a ``score`` result still match the calibration.

    Two tests at a combined false-alarm rate of about 2.5 %: the rows'
    ``p_value`` against uniform (Kolmogorov-Smirnov), and each dimension's
    values against the calibrated population's distribution of it (one
    Kolmogorov-Smirnov test per dimension, Bonferroni over the dimensions).
    Both account for the calibration being a sample itself. The flagged count
    is also tested against the alarm budget (beta-binomial) and reported in
    ``p_flag_count``; it does not set ``status``. The batch's calendar span,
    first to last event, must be between ``WINDOW_RATIO_MIN`` and
    ``WINDOW_RATIO_MAX`` of the calibration window's: the window-length
    dimensions of a shorter or longer window come from another distribution.

    With ``group_by`` every row is scored against the population, so the
    tests run on the whole batch as without groups, and ``groups`` adds each
    group's rows and flagged count; rows of a group unseen at calibration are
    tested with the rest, so a new or renamed group value does not change the
    status. With ``score_per_group`` each reference is tested on the rows it
    scored: each group with its own reference, and the pooled small groups
    together; Bonferroni over these groups keeps the combined rate. A group
    under ``MIN_ROWS`` rows is not tested. With ``score_per_group``, rows scored
    against the population (a group unseen at calibration, a pool too small for
    its own reference) are counted but not tested: they are a part of the
    population, whose distribution is not theirs. If the group values were
    recoded, every row is such a row: check ``groups`` for scope ``"global"``.

    The executors count, the driver tests the summed counts: one Spark action
    over ``scored``. Persist or write ``scored`` first, or the action recomputes
    the scoring.

    Args:
        scored: A ``score(..., dimensions=True)`` result.
        like: The ``find_anomalies`` result ``scored`` was scored against, or its ``Sphere``.

    Returns:
        ``rows``, ``flagged``, ``alarm_rate``, ``expected_alarm_rate``,
        ``p_distribution``, ``p_dimensions`` (``{dim: p}``),
        ``drifted_dimensions``, ``p_flag_count``, ``window_days`` (the batch's
        span in whole days, rounded up), ``calibration_window_days`` (None for a
        calibration saved without it: the window is then not checked),
        ``score_axes`` (the axes of the batch's scores: ``["mahal"]``, as
        ``score`` ranks new entities), ``calibration_axes`` (the axes of the
        ``find_anomalies`` result's own scores), ``calibrated_at`` (when the
        calibration was fitted, ISO 8601 UTC; None for a calibration saved
        without it), and the verdict, in the vocabulary of
        :mod:`hypertopos.engine.verdict`:

        - ``status``, first match wins: ``"untested"`` when nothing was tested
          (the p-values are then None), ``"window_mismatch"`` when the batch's
          window is not 95-100 % of the calibration's (the statistics are still
          reported, ``advice`` says what to do), ``"drift"`` when a test
          rejects, else ``"ok"``. ``stale`` is never reported here.
        - ``reason``, only when ``"untested"``: ``"too_few_rows"`` (under 100
          rows; with ``score_per_group``, no group with its own reference
          reached 100 rows) or ``"scored_with_population"`` (with
          ``score_per_group``, every row was scored against the population, for
          example after the group values were recoded).
        - ``guarantee``: ``"marginal"`` (each row is flagged with probability
          at most the budget while the population holds), ``"none"`` under
          ``"drift"`` and whenever the window does not match, an ``"untested"``
          batch included, which then carries the window ``advice`` too (a
          window of another length changes the window-length dimensions, so
          the budget no longer holds per row).

        With ``score_per_group``, ``p_distribution`` and ``p_dimensions`` are the
        smallest group p-values times the number of tested groups (at most 1),
        and ``p_flag_count`` is per group only.

        With ``group_by`` also ``groups``, ``{group: {...}}`` with ``scope``
        (the reference ``calibration_scope`` names for the group's rows:
        ``"group"``, ``"pooled"`` for the small groups calibrated together,
        ``"global"`` for the whole population's; with ``group_by`` alone it
        names the deviations' reference, as every score is the population's),
        ``rows``, ``flagged``, ``alarm_rate``, ``p_distribution``,
        ``p_dimensions``, ``drifted_dimensions``, ``p_flag_count``,
        ``status`` (``"ok"``, ``"drift"`` or ``"untested"``), ``reason`` when
        untested (``"scored_with_population"``: the rows were scored against
        the population, so the group is not tested on its own; with
        ``group_by`` alone that is every group, tested within the population
        test; ``"too_few_rows"``: a group with its own reference under 100
        rows) and ``guarantee`` (``"none"`` when the group drifts, whenever
        the window does not match (also on an untested batch), and with
        ``group_by`` alone under a population
        ``"drift"``; else ``"marginal"``), and ``drifted_groups`` (None
        without ``score_per_group``: the groups are not tested on their own).

    Raises:
        ValueError: ``scored`` has no ``dimension_values``, ``first_event``,
            ``last_event`` or (with ``group_by``) group column.
    """
    sphere = like if isinstance(like, Sphere) else sphere_of(like)
    calibration = sphere.calibration()
    group = [] if calibration.group_by is None else [calibration.group_by]
    missing = {"dimension_values", *EVENT_TIMES, *group} - set(scored.columns)
    if missing:
        raise ValueError(
            "calibration_status needs the dimension values, event times and group column "
            f"(missing: {', '.join(sorted(missing))}): pass a score(..., dimensions=True) "
            "result (a find_anomalies result ranks the calibrated entities themselves)"
        )
    units = status_units(calibration)
    columns = ["p_value", "is_anomaly", "dimension_values", *EVENT_TIMES, *group]
    parts = (
        scored.select(*(f"`{c}`" for c in columns))
        .mapInArrow(lambda batches: count_partition(units, batches), _COUNTS_DDL)
        .collect()
    )
    return status_from_counts(calibration, units, [r.asDict() for r in parts])


def window_matches(window: int, calibration_window: int) -> bool:
    """Whether a scored window of ``window`` days keeps a ``calibration_window``-day budget."""
    return WINDOW_RATIO_MIN <= window / calibration_window <= WINDOW_RATIO_MAX


@dataclass(frozen=True)
class StatusUnits:
    """What the executors need to count a scored batch per tested reference.

    ``values``: the unique grid values per dimension of each tested reference,
    keyed by unit: None for the population (without ``score_per_group``), the
    group label otherwise. Without ``score_per_group`` the population's test
    takes every row, of every group value: each row was scored against the
    population.
    """

    dims: int
    values: Mapping[str | None, list[np.ndarray]]
    group_by: str | None
    pooled: frozenset[str]
    per_group: bool


def _references(calibration: FrozenCalibration) -> dict[str | None, Reference]:
    """The tested references: the population's, or each group's own with ``score_per_group``."""
    if not calibration.score_per_group or calibration.groups is None:
        return {None: calibration.reference}
    return {
        gid: cal.reference for gid, cal in calibration.groups.items() if cal.reference is not None
    }


def _grids(ref: Reference, dims: int) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    return [ds.grid_levels(ref.cdf_grid[d], ref.cdf_levels) for d in range(dims)]


def status_units(calibration: FrozenCalibration) -> StatusUnits:
    dims = len(calibration.dims)
    return StatusUnits(
        dims=dims,
        values={
            unit: [g[0] for g in _grids(ref, dims)]
            for unit, ref in _references(calibration).items()
        },
        group_by=calibration.group_by,
        pooled=calibration.pooled,
        per_group=calibration.score_per_group,
    )


def _labels(units: StatusUnits, column: pa.Array | pa.ChunkedArray) -> np.ndarray:
    """Each row's group label as calibrated: its group, or the pool for a pooled group."""
    # The same string form the calibration's group ids take.
    raw: np.ndarray = pc.cast(column, pa.string()).to_numpy(zero_copy_only=False)
    ids = raw.astype(str).astype(object)
    if units.pooled:
        ids[np.isin(ids, list(units.pooled))] = POOLED_GROUP
    return ids


def count_partition(
    units: StatusUnits, batches: Iterable[pa.RecordBatch]
) -> Iterator[pa.RecordBatch]:
    """Per partition: one row of mergeable counts per unit present (nothing when empty).

    A tested unit's counts are sparse (``idx``, ``cnt``); an untested group
    carries its rows and flagged count only.
    """
    acc: dict[str | None, list[Any]] = {}
    first: float | None = None
    last: float | None = None
    for batch in batches:
        if not batch.num_rows:
            continue
        lo = pc.min(batch.column(FIRST_EVENT)).as_py()
        hi = pc.max(batch.column(LAST_EVENT)).as_py()
        if lo is not None:
            first = lo if first is None else min(first, lo)
        if hi is not None:
            last = hi if last is None else max(last, hi)
        p = batch.column("p_value").to_numpy(zero_copy_only=False)
        flag = batch.column("is_anomaly").to_numpy(zero_copy_only=False).astype(bool)
        x = (
            batch.column("dimension_values")
            .flatten()
            .to_numpy()
            .reshape(batch.num_rows, units.dims)
        )
        parts: list[tuple[str | None, np.ndarray | None]] = []
        labels = None if units.group_by is None else _labels(units, batch.column(units.group_by))
        if not units.per_group:
            parts.append((None, None))
        if labels is not None:
            parts += [(str(label), labels == label) for label in np.unique(labels)]
        for unit, mask in parts:
            n = batch.num_rows if mask is None else int(mask.sum())
            values = units.values.get(unit)
            vec = None
            if values is not None:
                vec = (
                    ds.batch_counts(values, p, x)
                    if mask is None
                    else ds.batch_counts(values, p[mask], x[mask])
                )
            k = int(flag.sum()) if mask is None else int(flag[mask].sum())
            slot = acc.get(unit)
            if slot is None:
                acc[unit] = [n, k, vec]
            else:
                slot[0] += n
                slot[1] += k
                if vec is not None:
                    slot[2] += vec
    if not acc:
        return
    rows = []
    for unit, (n, k, vec) in acc.items():
        nz = np.zeros(0, dtype=np.int32) if vec is None else np.flatnonzero(vec).astype(np.int32)
        rows.append(
            {
                "unit": unit,
                "rows": n,
                "flagged": k,
                "idx": nz.tolist(),
                "cnt": [] if vec is None else vec[nz].tolist(),
                FIRST_EVENT: first,
                LAST_EVENT: last,
            }
        )
    yield pa.RecordBatch.from_pylist(rows, schema=_COUNTS)


def _scope(calibration: FrozenCalibration, unit: str, tested: bool) -> str:
    """The ``calibration_scope`` of the rows of ``unit``, as scoring labels them."""
    if calibration.score_per_group and not tested:
        return GLOBAL
    if unit == POOLED_GROUP:
        return POOLED
    return GROUP if calibration.groups is not None and unit in calibration.groups else GLOBAL


def status_from_counts(
    calibration: FrozenCalibration, units: StatusUnits, parts: list[dict[str, Any]]
) -> dict[str, Any]:
    """The status from the partitions' summed counts (driver side)."""
    totals: dict[str | None, list[Any]] = {}
    for r in parts:
        unit = r["unit"]
        slot = totals.setdefault(unit, [0, 0, None])
        slot[0] += int(r["rows"])
        slot[1] += int(r["flagged"])
        if unit in units.values:
            if slot[2] is None:
                slot[2] = np.zeros(
                    ds.P_BINS + sum(2 * len(v) + 1 for v in units.values[unit]), dtype=np.int64
                )
            np.add.at(slot[2], np.asarray(r["idx"], dtype=np.int64), np.asarray(r["cnt"]))
    labels = sorted(u for u in totals if u is not None)
    if units.group_by is not None:
        rows = sum(totals[u][0] for u in labels)
        flagged = sum(totals[u][1] for u in labels)
    else:
        rows, flagged = totals[None][:2] if None in totals else (0, 0)
    firsts = [r[FIRST_EVENT] for r in parts if r[FIRST_EVENT] is not None]
    lasts = [r[LAST_EVENT] for r in parts if r[LAST_EVENT] is not None]
    window = window_days(min(firsts, default=None), max(lasts, default=None))
    calibration_window = calibration.window_days
    out: dict[str, Any] = {
        "rows": rows,
        "flagged": flagged,
        "alarm_rate": flagged / rows if rows else None,
        "expected_alarm_rate": 1.0 - calibration.percentile / 100.0,
        "p_distribution": None,
        "p_dimensions": None,
        "drifted_dimensions": [],
        "p_flag_count": None,
        "window_days": window,
        "calibration_window_days": calibration_window,
        # New entities carry no half states, so ``score`` ranks them on mahal alone.
        "score_axes": ["mahal"],
        "calibration_axes": list(calibration.reference.axes),
        "calibrated_at": None
        if calibration.calibrated_at is None
        else calibration.calibrated_at.isoformat(),
    }
    refs = _references(calibration)
    dims = calibration.dims
    tested: dict[str | None, tuple[float, dict[str, float]]] = {}
    if rows >= MIN_ROWS:
        for unit, (n, _, vec) in totals.items():
            if vec is not None and n >= MIN_ROWS:
                ref = refs[unit]
                tested[unit] = ds.batch_tests(vec, _grids(ref, len(dims)), dims, ref.n_fitted, n)
    k = len(tested)
    if calibration.group_by is not None:
        out["groups"] = {}
        out["drifted_groups"] = [] if units.per_group else None
        for unit in labels:
            n, f, vec = totals[unit]
            entry: dict[str, Any] = {
                "scope": _scope(calibration, unit, unit in units.values),
                "rows": n,
                "flagged": f,
                "alarm_rate": f / n if n else None,
                "p_distribution": None,
                "p_dimensions": None,
                "drifted_dimensions": [],
                "p_flag_count": None,
            }
            group_status: dict[str, Any] = {
                "status": UNTESTED,
                "reason": SCORED_WITH_POPULATION if vec is None else TOO_FEW_ROWS,
            }
            if unit in tested:
                p_dist, p_dims = tested[unit]
                is_drift, drifted = ds.drift_rule(p_dist, p_dims, k)
                entry.update(
                    p_distribution=p_dist,
                    p_dimensions=p_dims,
                    drifted_dimensions=drifted,
                    p_flag_count=ds.flag_count_p(f, n, refs[unit].n_fitted, calibration.percentile),
                )
                group_status = {"status": DRIFT if is_drift else OK}
                if is_drift:
                    out["drifted_groups"].append(unit)
            entry.update(group_status)
            out["groups"][unit] = entry
    mismatch = (
        window is not None
        and calibration_window is not None
        and not window_matches(window, calibration_window)
    )
    if mismatch:
        out["advice"] = (
            f"the scored window spans {window} days, the calibration window "
            f"{calibration_window} days: calibrate on a window of the same length "
            "as the scored one"
        )
    if not tested:
        own = sum(totals[u][0] for u in totals if u in units.values)
        reason = TOO_FEW_ROWS if rows < MIN_ROWS or own else SCORED_WITH_POPULATION
        return _with_guarantees(
            out, UNTESTED, units.per_group, reason=reason, window_mismatch=mismatch
        )
    # Bonferroni over the tested units: the smallest p of each test times their count.
    p_distribution = min(1.0, k * min(t[0] for t in tested.values()))
    p_dims = {d: min(1.0, k * min(t[1][d] for t in tested.values())) for d in dims}
    is_drift, drifted = ds.drift_rule(p_distribution, p_dims)
    out.update(
        p_distribution=p_distribution,
        p_dimensions=p_dims,
        drifted_dimensions=drifted,
        p_flag_count=None
        if units.per_group
        else ds.flag_count_p(
            totals[None][1], totals[None][0], refs[None].n_fitted, calibration.percentile
        ),
    )
    status = WINDOW_MISMATCH if mismatch else DRIFT if is_drift else OK
    return _with_guarantees(out, status, units.per_group, window_mismatch=mismatch)


def _with_guarantees(
    out: dict[str, Any],
    status: str,
    per_group: bool,
    reason: str | None = None,
    *,
    window_mismatch: bool = False,
) -> dict[str, Any]:
    """Set the batch's ``status``, ``reason`` (only when untested) and the guarantees.

    The one exit of ``status_from_counts``, so ``reason`` is present exactly
    when a status is ``untested``. A group's guarantee is void when it drifts,
    under a window mismatch (every row is affected, also on an untested batch),
    and, with ``group_by``
    alone, when the population test that covers its rows drifts.
    """
    out["status"] = status
    if status == UNTESTED:
        out["reason"] = reason
    out["guarantee"] = NO_GUARANTEE if status == DRIFT or window_mismatch else MARGINAL
    for entry in (out.get("groups") or {}).values():
        void = entry["status"] == DRIFT or window_mismatch or (not per_group and status == DRIFT)
        entry["guarantee"] = NO_GUARANTEE if void else MARGINAL
    return out
