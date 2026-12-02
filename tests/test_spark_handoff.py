# Copyright (C) 2026 Karol Kędzia
# Licensed under the Business Source License 1.1 (the "License");
# you may not use this file except in compliance with the License.
# See LICENSE.md in the repository root for full terms.
"""A local table reaches Spark in parts, and comes out the same as in one piece."""

from __future__ import annotations

import numpy as np
import pyarrow as pa
import pytest

pytest.importorskip("pyspark")

import hypertopos.spark._api as api  # noqa: E402
from hypertopos.engine import robust  # noqa: E402


def _table(n: int) -> pa.Table:
    rng = np.random.default_rng(0)
    return pa.table(
        {
            "entity": pa.array([f"A{i:05d}" for i in range(n)]),
            "anomaly_score": pa.array(rng.random(n)),
            "is_anomaly": pa.array(rng.random(n) < 0.1),
            "reason_1_dim": pa.array(["dim_a", "dim_b"]).take(pa.array(rng.integers(0, 2, n))),
        }
    )


def test_a_table_over_the_part_size_goes_in_parts_and_is_unchanged(spark, monkeypatch):
    table = _table(1000)
    whole = api._to_spark(spark, table)
    calls: list[int] = []
    create = type(spark).createDataFrame

    def counting(self, data, *args, **kwargs):
        calls.append(len(data))
        return create(self, data, *args, **kwargs)

    monkeypatch.setattr(type(spark), "createDataFrame", counting)
    monkeypatch.setattr(api, "_HANDOFF_BYTES", table.nbytes // 4)
    parts = api._to_spark(spark, table)
    monkeypatch.undo()

    assert sum(calls) >= 1000 and max(calls) <= 300 and len(calls) >= 4
    assert parts.schema == whole.schema
    got = parts.toPandas().sort_values("entity").reset_index(drop=True)
    expected = table.to_pandas()
    assert got.equals(expected[got.columns.tolist()])
    assert whole.count() == 1000


def test_a_table_of_one_part_keeps_its_columns(spark):
    assert api._to_spark(spark, _table(3)).columns == _table(0).column_names


def test_shares_of_many_rows_do_not_depend_on_the_block_size(monkeypatch):
    rng = np.random.default_rng(3)
    a = rng.standard_normal((6, 6))
    cov = a @ a.T + np.eye(6)
    rows = rng.standard_normal((1000, 6))
    one_block = robust._shapley_d2(rows, cov, robust.SHAPLEY_ORDERINGS)
    monkeypatch.setattr(robust, "_SHAPLEY_BLOCK", 64)
    blocks = robust._shapley_d2(rows, cov, robust.SHAPLEY_ORDERINGS)
    np.testing.assert_allclose(blocks, one_block, rtol=1e-12)
    distance = np.einsum("ij,jk,ik->i", rows, np.linalg.inv(cov), rows)
    np.testing.assert_allclose(blocks.sum(axis=1), distance, rtol=1e-9)
    single = robust._shapley_d2(rows[7], cov, robust.SHAPLEY_ORDERINGS)
    np.testing.assert_allclose(single, blocks[7], rtol=1e-9)
