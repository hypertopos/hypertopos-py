# Copyright (C) 2026 Karol Kędzia
# Licensed under the Business Source License 1.1 (the "License");
# you may not use this file except in compliance with the License.
# See LICENSE.md in the repository root for full terms.
"""Sphere version cleanup: old Lance versions removed, live state kept."""

from __future__ import annotations

import json
from datetime import timedelta
from pathlib import Path

import lance
import pytest

from hypertopos.sphere import HyperSphere
from hypertopos.storage._lance_branches import dataset_inventory
from hypertopos.storage._lance_versions import (
    cleanup_superseded_versions,
    superseded_before,
    tag_epoch,
)
from hypertopos.storage.exceptions import GDSError
from tests.conftest import FIXTURES_PATH, clone_sphere


@pytest.fixture
def sphere_dir(tmp_path: Path) -> Path:
    """A fixture clone with history: every dataset gets a second version and
    geometry keeps its first one under the calibration-epoch tag, as a build
    leaves it (the clone itself holds only the latest version)."""
    base = clone_sphere(FIXTURES_PATH, tmp_path / "s")
    for key, path in dataset_inventory(base).items():
        ds = lance.dataset(str(path))
        if ":" not in key:
            tag_epoch(ds, 1)
        ds.checkout_version(ds.latest_version).restore()  # type: ignore[no-untyped-call]
    return base


def _versions(base: Path) -> dict[str, int]:
    return {k: len(lance.dataset(str(p)).versions()) for k, p in dataset_inventory(base).items()}


def _anomaly_keys(base: Path) -> list[str]:
    hs = HyperSphere.open(str(base))
    with hs.session("cleanup-test") as session:
        nav = session.navigator()
        pid = next(iter(session.sphere().patterns))
        polygons, *_ = nav.π5_attract_anomaly(pid, top_n=10)
        return [p.primary_key for p in polygons]


def test_cleanup_keeps_only_the_latest_version_of_every_dataset(sphere_dir: Path) -> None:
    before = _versions(sphere_dir)
    assert sum(before.values()) > len(before), "fixture must hold old versions"
    keys_before = _anomaly_keys(sphere_dir)

    report = HyperSphere.open(str(sphere_dir)).cleanup_versions(older_than=timedelta(0))

    after = _versions(sphere_dir)
    assert set(after.values()) == {1}
    assert report.datasets == len(before)
    assert report.versions_removed == sum(before.values()) - len(before)
    assert report.bytes_removed > 0
    assert _anomaly_keys(sphere_dir) == keys_before


def test_cleanup_drops_calibration_epoch_tags(sphere_dir: Path) -> None:
    geometry = [p for k, p in dataset_inventory(sphere_dir).items() if ":" not in k]
    assert any(lance.dataset(str(p)).tags.list() for p in geometry), "fixture must hold tags"

    HyperSphere.open(str(sphere_dir)).cleanup_versions(older_than=timedelta(0))

    assert all(not lance.dataset(str(p)).tags.list() for p in geometry)


def test_default_age_keeps_recent_versions(sphere_dir: Path) -> None:
    before = _versions(sphere_dir)

    report = HyperSphere.open(str(sphere_dir)).cleanup_versions()

    assert report.versions_removed == 0
    assert _versions(sphere_dir) == before


def _three_versions(tmp_path: Path) -> lance.LanceDataset:
    import pyarrow as pa

    path = str(tmp_path / "t.lance")
    table = pa.table({"k": [1, 2, 3]})
    lance.write_dataset(table, path)
    lance.write_dataset(table, path, mode="overwrite")
    lance.write_dataset(table, path, mode="overwrite")
    return lance.dataset(path)


def test_a_version_counts_from_when_it_was_superseded(tmp_path: Path) -> None:
    """v1 was committed before the cutoff but stayed the latest until v2, after
    it: a reader in another process may still hold v1, so it is kept."""
    ds = _three_versions(tmp_path)
    ts = {v["version"]: v["timestamp"] for v in ds.versions()}
    cutoff = ts[2] - (ts[2] - ts[1]) / 2

    assert superseded_before(ds, cutoff) == []
    assert cleanup_superseded_versions(ds, cutoff=cutoff) is None
    assert superseded_before(ds, ts[2]) == [1]
    assert superseded_before(ds, ts[3]) == [1, 2]


def test_superseded_cleanup_drops_only_epoch_tags_of_removed_versions(tmp_path: Path) -> None:
    ds = _three_versions(tmp_path)
    ds.tags.create("epoch_1", 1)
    ds.tags.create("epoch_2", 2)
    ds.tags.create("user_snapshot", 1)
    ts = {v["version"]: v["timestamp"] for v in ds.versions()}

    stats = cleanup_superseded_versions(ds, cutoff=ts[2])

    assert stats is not None
    assert stats.old_versions == 0  # v1 is kept by the user tag
    assert set(ds.tags.list()) == {"epoch_2", "user_snapshot"}
    assert [v["version"] for v in lance.dataset(ds.uri).versions()] == [1, 2, 3]
    cleanup_superseded_versions(lance.dataset(ds.uri), cutoff=ts[3])
    assert [v["version"] for v in lance.dataset(ds.uri).versions()] == [1, 3]


def test_negative_age_is_refused(sphere_dir: Path) -> None:
    with pytest.raises(ValueError, match="older_than"):
        HyperSphere.open(str(sphere_dir)).cleanup_versions(older_than=timedelta(seconds=-1))


def test_cleanup_is_refused_while_a_branch_exists(sphere_dir: Path) -> None:
    hs = HyperSphere.open(str(sphere_dir))
    hs.create_branch("exp")
    before = _versions(sphere_dir)

    with pytest.raises(GDSError, match="branch"):
        hs.cleanup_versions(older_than=timedelta(0))

    assert _versions(sphere_dir) == before


def test_cleanup_is_refused_while_a_session_reads_an_older_version(sphere_dir: Path) -> None:
    hs = HyperSphere.open(str(sphere_dir))
    session = hs.session("old-reader")
    key, pin = next(
        (k, v) for k, v in session._reader._pinned_lance_versions.items() if isinstance(v, int)
    )
    session._reader._pinned_lance_versions[key] = pin - 1
    before = _versions(sphere_dir)

    with pytest.raises(GDSError, match="old-reader"):
        hs.cleanup_versions(older_than=timedelta(0))
    assert _versions(sphere_dir) == before

    session.close()
    assert hs.cleanup_versions(older_than=timedelta(0)).versions_removed > 0


def test_a_session_at_the_latest_versions_does_not_block_cleanup(sphere_dir: Path) -> None:
    hs = HyperSphere.open(str(sphere_dir))
    with hs.session("current-reader"):
        assert hs.cleanup_versions(older_than=timedelta(0)).versions_removed > 0


def test_cli_sphere_cleanup_reports_json(
    sphere_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from hypertopos.cli.sphere_ops import run_sphere_cleanup

    run_sphere_cleanup(str(sphere_dir), older_than_hours=0.0, as_json=True)

    payload = json.loads(capsys.readouterr().out)
    assert payload["versions_removed"] > 0
    assert set(_versions(sphere_dir).values()) == {1}


def test_cli_sphere_cleanup_refusal_exits_1(sphere_dir: Path) -> None:
    from hypertopos.cli.sphere_ops import run_sphere_cleanup

    HyperSphere.open(str(sphere_dir)).create_branch("exp")
    with pytest.raises(SystemExit) as exc:
        run_sphere_cleanup(str(sphere_dir), older_than_hours=0.0, as_json=False)
    assert exc.value.code == 1
