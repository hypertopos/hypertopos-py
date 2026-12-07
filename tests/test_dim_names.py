# Copyright (C) 2026 Karol Kędzia
# Licensed under the Business Source License 1.1 (the "License");
# you may not use this file except in compliance with the License.
# See LICENSE.md in the repository root for full terms.
"""A derived dimension has one name: the one ``score_dims`` and every input use."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from hypertopos.model.sphere import relation_dim_labels


def _rel(line_id: str, display_name: str | None = None, role: str | None = None):
    return SimpleNamespace(line_id=line_id, display_name=display_name, role=role)


def test_a_derived_dimension_is_labelled_by_its_bare_name() -> None:
    labels = relation_dim_labels([_rel("accounts"), _rel("_d_tx_count", role="Tx Count")])
    assert labels == ["accounts", "tx_count"]


def test_a_bare_name_taken_by_another_relation_keeps_its_line_id() -> None:
    labels = relation_dim_labels([_rel("amount"), _rel("_d_amount")])
    assert labels == ["amount", "_d_amount"]


def test_a_display_name_still_labels() -> None:
    assert relation_dim_labels([_rel("_d_tx_count", display_name="Transactions")]) == [
        "Transactions"
    ]


def test_dim_index_resolves_the_bare_name_and_the_line_id() -> None:
    from hypertopos.model.sphere import Pattern, RelationDef

    pattern = Pattern.__new__(Pattern)
    pattern.relations = [
        RelationDef(line_id="accounts", direction="in", required=True),
        RelationDef(line_id="_d_tx_count", direction="in", required=True),
    ]
    pattern.event_dimensions = []
    pattern.edge_dim_names = []
    pattern.prop_columns = []
    pattern.edge_dim_aggregations = None
    pattern.dim_blocks = []
    assert pattern.dim_index("tx_count") == 1
    assert pattern.dim_index("_d_tx_count") == 1
    with pytest.raises(ValueError):
        pattern.dim_index("nope")


def test_a_bare_name_taken_by_another_dimension_keeps_its_line_id() -> None:
    labels = relation_dim_labels([_rel("_d_amount")], reserved={"amount"})
    assert labels == ["_d_amount"]
