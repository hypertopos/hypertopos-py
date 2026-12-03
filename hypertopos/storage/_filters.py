# Copyright (C) 2026 Karol Kędzia
# Licensed under the Business Source License 1.1 (the "License");
# you may not use this file except in compliance with the License.
# See LICENSE.md in the repository root for full terms.
"""Key filters for Lance scans and deletes."""

from __future__ import annotations

from collections.abc import Iterable

import pyarrow as pa
import pyarrow.compute as pc


def keys_in(column: str, keys: Iterable[str]) -> pc.Expression:
    """``column IN keys`` as an Arrow expression, for a ``string`` column.

    Keys reach Lance as typed values, so nothing is quoted or escaped and no
    SQL text is built or parsed; an empty ``keys`` matches no row. Only for
    columns written with a ``string`` key type (geometry, edges): Lance cannot
    turn other key types into an expression filter — see ``key_filter``.
    """
    return pc.field(column).isin(pa.array(list(keys), type=pa.string()))


def key_filter(column: str, keys: Iterable[str], key_type: pa.DataType) -> str | pc.Expression:
    """``column IN keys`` in the form Lance can run for a ``key_type`` column.

    ``keys_in`` for a ``string`` column. Lance cannot turn other key types
    (``large_string`` from user data) into an expression filter — the scan
    fails rather than matching — so those get a quoted SQL ``IN`` list.
    """
    keys = list(keys)
    if pa.types.is_string(key_type):
        return keys_in(column, keys)
    quoted = ", ".join("'" + k.replace("'", "''") + "'" for k in keys)
    return f"{column} IN ({quoted or "''"})"
