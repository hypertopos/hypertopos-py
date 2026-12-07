# Copyright (C) 2026 Karol Kędzia
# Licensed under the Business Source License 1.1 (the "License");
# you may not use this file except in compliance with the License.
# See LICENSE.md in the repository root for full terms.
"""Keys and filter values with apostrophes reach Lance filters as literals."""

from __future__ import annotations

import pyarrow as pa

from hypertopos.builder.builder import GDSBuilder
from hypertopos.storage.reader import GDSReader


def _sphere(tmp_path):
    builder = GDSBuilder("quotes", str(tmp_path / "sphere"))
    builder.add_line(
        "people",
        pa.table({"primary_key": ["O'Brien", "Smith"], "name": ["D'Arcy", "Jane"]}),
        key_col="primary_key",
        source_id="t",
        role="anchor",
    )
    builder.add_pattern("p", "anchor", "people", relations=[], tracked_properties=["name"])
    return builder.build()


def test_point_key_with_apostrophe_is_found(tmp_path) -> None:
    reader = GDSReader(_sphere(tmp_path))
    rows = reader.read_points("people", 1, primary_key="O'Brien")
    assert rows["primary_key"].to_pylist() == ["O'Brien"]


def test_string_filter_value_with_apostrophe_matches(tmp_path) -> None:
    reader = GDSReader(_sphere(tmp_path))
    rows = reader.read_points("people", 1, filters={"name": "D'Arcy"})
    assert rows["primary_key"].to_pylist() == ["O'Brien"]


def test_batch_read_with_apostrophe_keys(tmp_path) -> None:
    reader = GDSReader(_sphere(tmp_path))
    rows = reader.read_points_batch("people", 1, ["O'Brien", "nobody's"])
    assert rows["primary_key"].to_pylist() == ["O'Brien"]
    assert reader.read_points_batch("people", 1, ["nobody's"]).num_rows == 0


def test_geometry_read_by_apostrophe_keys(tmp_path) -> None:
    reader = GDSReader(_sphere(tmp_path))
    one = reader.read_geometry("p", 1, primary_key="O'Brien", columns=["primary_key"])
    assert one["primary_key"].to_pylist() == ["O'Brien"]
    many = reader.read_geometry("p", 1, primary_keys=["O'Brien", "Smith"], columns=["primary_key"])
    assert sorted(many["primary_key"].to_pylist()) == ["O'Brien", "Smith"]
    assert reader.read_geometry("p", 1, primary_keys=[], columns=["primary_key"]).num_rows == 0


def test_point_delete_with_apostrophe_key(tmp_path) -> None:
    from pathlib import Path

    from hypertopos.builder._writer import delete_points

    sphere = _sphere(tmp_path)
    delete_points(Path(sphere), "people", ["O'Brien"], 1)
    rows = GDSReader(sphere).read_points("people", 1)
    assert rows["primary_key"].to_pylist() == ["Smith"]


def test_key_reads_work_when_the_source_keys_are_large_strings(tmp_path) -> None:
    builder = GDSBuilder("large", str(tmp_path / "sphere"))
    builder.add_line(
        "people",
        pa.table(
            {
                "primary_key": pa.array(["O'Brien", "Smith"], type=pa.large_string()),
                "name": pa.array(["D'Arcy", "Jane"], type=pa.large_string()),
            }
        ),
        key_col="primary_key",
        source_id="t",
        role="anchor",
    )
    builder.add_pattern("p", "anchor", "people", relations=[], tracked_properties=["name"])
    sphere = builder.build()
    reader = GDSReader(sphere)
    assert reader.read_points_batch("people", 1, ["O'Brien"])["primary_key"].to_pylist() == [
        "O'Brien"
    ]
    rows = reader.read_geometry("p", 1, primary_keys=["Smith"], columns=["primary_key"])
    assert rows["primary_key"].to_pylist() == ["Smith"]

    from pathlib import Path

    from hypertopos.builder._writer import delete_points

    delete_points(Path(sphere), "people", ["O'Brien"], 1)
    assert GDSReader(sphere).read_points("people", 1)["primary_key"].to_pylist() == ["Smith"]


def test_filter_column_name_cannot_inject_a_condition(tmp_path) -> None:
    import pytest

    reader = GDSReader(_sphere(tmp_path))
    with pytest.raises(Exception):  # noqa: B017 - any refusal; never a widened match
        reader.read_points("people", 1, filters={"name = 'x' OR primary_key": "Smith"})


def test_filter_value_that_is_not_a_string_is_a_literal(tmp_path) -> None:
    builder = GDSBuilder("nums", str(tmp_path / "sphere"))
    builder.add_line(
        "people",
        pa.table({"primary_key": ["a", "b"], "name": ["x", "y"], "age": [30, 40]}),
        key_col="primary_key",
        source_id="t",
        role="anchor",
    )
    builder.add_pattern("p", "anchor", "people", relations=[], tracked_properties=["name"])
    reader = GDSReader(builder.build())
    assert reader.read_points("people", 1, filters={"age": 40})["primary_key"].to_pylist() == ["b"]
