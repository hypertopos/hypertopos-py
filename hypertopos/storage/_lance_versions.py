# Copyright (C) 2026 Karol Kędzia
# Licensed under the Business Source License 1.1 (the "License");
# you may not use this file except in compliance with the License.
# See LICENSE.md in the repository root for full terms.
"""Map calibration epoch N to internal Lance dataset version for native MVCC geometry.

Sphere format 3.0 stores geometry as a single ``geometry/<pattern_id>/data.lance``
dataset where each calibration epoch lands as a new internal Lance version
tagged ``epoch_<N>``. This module concentrates the epoch <-> Lance-version
mapping; callers read or write epochs through this surface only.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, cast

import lance as _lance

from hypertopos.storage import _lance_branches
from hypertopos.storage.exceptions import GDSError

if TYPE_CHECKING:
    from lance.lance import CleanupStats


@dataclass(frozen=True)
class VersionCleanupReport:
    """What ``HyperSphere.cleanup_versions`` removed."""

    datasets: int
    versions_removed: int
    bytes_removed: int


def epoch_tag(epoch: int) -> str:
    """Canonical tag name for calibration epoch ``epoch``."""
    return f"epoch_{epoch}"


def tag_epoch(ds: _lance.LanceDataset, epoch: int) -> None:
    """Tag the dataset's current ``latest_version`` as ``epoch_<epoch>``.

    Idempotent on the same (tag, version) pair via Lance's tag-update path:
    if the tag already exists, it is moved to the current latest_version.
    """
    name = epoch_tag(epoch)
    version = int(ds.latest_version)
    existing = ds.tags.list().get(name)
    if existing is not None:
        if int(existing.get("version", -1)) == version:
            return
        ds.tags.update(name, version)
        return
    ds.tags.create(name, version)


def cleanup_sphere_versions(
    base: Path | str,
    *,
    older_than: timedelta,
    session_pins: list[tuple[str, dict[str, _lance_branches.Pin]]],
) -> VersionCleanupReport:
    """Remove the versions of every sphere dataset superseded more than ``older_than`` ago.

    The latest version of each dataset is always kept, and so is any version
    that was still the latest within ``older_than`` (a reader in another
    process may hold it). Calibration-epoch tags on removed versions are
    dropped; other tags keep their versions.
    Refused while the sphere has a branch (a branch reads the versions it was
    created from) or while one of ``session_pins`` (agent id, pins of an open
    session) reads a version that is no longer the latest.
    """
    base = Path(base).resolve()
    branches = _lance_branches.branch_names(base)
    if branches:
        raise GDSError(
            f"version cleanup is refused while the sphere has branches ({sorted(branches)}): "
            "a branch reads the versions it was created from; promote or delete them first"
        )
    inventory = _lance_branches.dataset_inventory(base)
    latest: dict[str, int] = {}
    holders: set[str] = set()
    for agent_id, pins in session_pins:
        for key, pin in pins.items():
            path = inventory.get(key)
            if path is None or isinstance(pin, tuple):
                continue
            if key not in latest:
                latest[key] = _lance.dataset(str(path)).latest_version
            if pin != latest[key]:
                holders.add(agent_id)
    if holders:
        raise GDSError(
            f"version cleanup is refused: {len(holders)} open session(s) in this process "
            f"read older versions (agent ids: {sorted(holders)}); refresh or close them first"
        )
    cutoff = datetime.now(UTC) - older_than
    versions_removed = 0
    bytes_removed = 0
    for path in inventory.values():
        stats = cleanup_superseded_versions(_lance.dataset(str(path)), cutoff=cutoff)
        if stats is not None:
            versions_removed += stats.old_versions
            bytes_removed += stats.bytes_removed
    return VersionCleanupReport(len(inventory), versions_removed, bytes_removed)


def superseded_before(ds: _lance.LanceDataset, cutoff: datetime) -> list[int]:
    """Versions of ``ds`` whose successor was committed at or before ``cutoff``.

    A version stops being the latest when its successor is committed, so these
    are the versions no reader could have pinned as the latest after
    ``cutoff``. The latest version has no successor and is never listed.

    Compared in UTC: Lance reports naive local timestamps, and naive local
    arithmetic is off by an hour across a daylight-saving change. A naive
    ``cutoff`` is read as local time too.
    """
    cutoff = cutoff.astimezone(UTC)
    committed = sorted(
        (int(v["version"]), cast(datetime, v["timestamp"]).astimezone(UTC)) for v in ds.versions()
    )
    return [
        version
        for (version, _), (_, superseded_at) in zip(committed, committed[1:], strict=False)
        if superseded_at <= cutoff
    ]


def cleanup_superseded_versions(
    ds: _lance.LanceDataset, *, cutoff: datetime
) -> CleanupStats | None:
    """Remove the versions of ``ds`` superseded at or before ``cutoff``.

    Calibration-epoch tags (``epoch_<N>``) on those versions are dropped first;
    any other tag keeps its version. Files of a write still in progress are
    never touched (``delete_unverified`` stays off). Returns Lance's cleanup
    statistics, or ``None`` when nothing qualifies.
    """
    remove = superseded_before(ds, cutoff)
    if not remove:
        return None
    doomed = set(remove)
    for name, entry in ds.tags.list().items():
        if name.startswith("epoch_") and int(entry["version"]) in doomed:
            ds.tags.delete(name)
    return ds.cleanup_old_versions(versions=remove, error_if_tagged_old_versions=False)
