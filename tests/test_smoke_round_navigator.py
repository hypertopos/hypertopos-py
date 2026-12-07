"""Navigator fixes from the live smoke round on a large AML sphere."""

from __future__ import annotations

from hypertopos.navigation.navigator import GDSNavigator

_FAILED = {"ok": False, "error": "GDSNavigationError: ambiguous chain_id"}


def _shape_ok() -> dict:
    return {"ok": True, "data": {"is_anomaly": True, "score_rank_pct": 99.2}}


class TestInvestigationSummaryWithFailedSteps:
    def test_failed_steps_are_inconclusive_not_false_positive(self) -> None:
        summary = GDSNavigator._derive_investigation_summary(
            trace_block=_FAILED,
            typology_block=_FAILED,
            shape_anomaly=_shape_ok(),
            extension_forward=_FAILED,
            extension_backward=_FAILED,
        )
        assert summary["investigation_strength"] == "inconclusive"
        assert summary["recommended_action"] != "false-positive candidate"
        assert summary["failed_steps"] == [
            "trace",
            "typology",
            "extension_forward",
            "extension_backward",
        ]

    def test_all_steps_ok_without_signal_stays_weak(self) -> None:
        empty = {"ok": True, "data": {"summary": {"n_anomalous_candidates": 0}}}
        summary = GDSNavigator._derive_investigation_summary(
            trace_block={"ok": True, "data": {"summary": {"max_run_length_same_top_dim": 1}}},
            typology_block={"ok": True, "data": {"typology": {"position_in_chain": "no-run"}}},
            shape_anomaly=_shape_ok(),
            extension_forward=empty,
            extension_backward=empty,
        )
        assert summary["investigation_strength"] == "weak"
        assert summary["recommended_action"] == "false-positive candidate"
        assert "failed_steps" not in summary

    def test_strong_score_stands_despite_one_failed_step(self) -> None:
        hit = {"ok": True, "data": {"summary": {"n_anomalous_candidates": 2}}}
        summary = GDSNavigator._derive_investigation_summary(
            trace_block={
                "ok": True,
                "data": {"summary": {"max_run_length_same_top_dim": 4, "dominant_top_dim": "x"}},
            },
            typology_block={
                "ok": True,
                "data": {"typology": {"position_in_chain": "transit", "shape": "peak"}},
            },
            shape_anomaly=_shape_ok(),
            extension_forward=hit,
            extension_backward=_FAILED,
        )
        assert summary["investigation_strength"] == "strong"
        assert summary["failed_steps"] == ["extension_backward"]


class TestReaderKeepsRelationNames:
    def test_relation_display_name_and_interpretation_are_read(self, tmp_path) -> None:
        import json
        from pathlib import Path

        from hypertopos.storage.reader import GDSReader

        src = Path(__file__).parent / "fixtures" / "gds" / "sales_sphere" / "_gds_meta"
        raw = json.loads((src / "sphere.json").read_text(encoding="utf-8"))
        pid, pattern = next((k, p) for k, p in raw["patterns"].items() if p["relations"])
        pattern["relations"][0]["display_name"] = "sender"
        pattern["relations"][0]["interpretation"] = "who pays"
        meta = tmp_path / "_gds_meta"
        meta.mkdir()
        (meta / "sphere.json").write_text(json.dumps(raw), encoding="utf-8")

        rel = GDSReader(str(tmp_path)).read_sphere().patterns[pid].relations[0]
        # The declared name is the relation's role; display_name stays the
        # semantics overlay, so the dim label of a unique line is unchanged.
        assert rel.role == "sender"
        assert rel.display_name is None
        assert rel.interpretation == "who pays"


class TestRelationDimLabels:
    def test_role_labels_only_a_repeated_line_and_overlay_always_labels(self) -> None:
        from hypertopos.model.sphere import RelationDef, relation_dim_labels

        rels = [
            RelationDef("accounts", "in", True, role="sender"),
            RelationDef("accounts", "in", False, role="receiver"),
            RelationDef("_d_amount_sum", "in", False, role="amount_sum"),
            RelationDef("products", "in", False, display_name="bought products"),
            RelationDef("currencies", "in", False),
        ]
        assert relation_dim_labels(rels) == [
            "sender",
            "receiver",
            "amount_sum",
            "bought products",
            "currencies",
        ]


class TestSegmentShiftMultipleTesting:
    def test_entity_p_is_corrected_for_every_segment_tested(self, monkeypatch) -> None:
        from types import SimpleNamespace
        from unittest.mock import MagicMock

        import pyarrow as pa

        from hypertopos.engine.p_value_calibration import detector_p_value_segment_shift

        n = 200
        pks = [f"E{i:03d}" for i in range(n)]
        # Segment "hot" (first 50) holds 30 anomalies, "cold" holds 5.
        is_anom = [i < 30 or 100 <= i < 105 for i in range(n)]
        col_a = ["hot" if i < 50 else "cold" for i in range(n)]
        col_b = ["left" if i % 2 else "right" for i in range(n)]
        storage = MagicMock()
        storage.read_geometry.return_value = pa.table({"primary_key": pks, "is_anomaly": is_anom})
        line = SimpleNamespace(
            columns=[
                SimpleNamespace(name="seg_a", type="string"),
                SimpleNamespace(name="seg_b", type="string"),
            ]
        )
        sphere = MagicMock()
        sphere.entity_line.return_value = "acc"
        sphere.lines = {"acc": line}
        storage.read_sphere.return_value = sphere
        storage.read_points.return_value = pa.table(
            {"primary_key": pks, "seg_a": col_a, "seg_b": col_b}
        )
        nav = GDSNavigator.__new__(GDSNavigator)
        nav._storage = storage
        nav._manifest = MagicMock()
        nav._manifest.line_version.return_value = 1
        monkeypatch.setattr(GDSNavigator, "_resolve_version", lambda self, pid: 1)

        out = nav._collect_segment_shift_p("p")

        pop_anom = sum(is_anom)
        raw_hot = detector_p_value_segment_shift(
            {
                "hot": {
                    "in_segment_anomalous": 30,
                    "in_segment_total": 50,
                    "out_segment_anomalous": pop_anom - 30,
                    "out_segment_total": n - 50,
                }
            }
        )["hot"]
        # Four segments tested over two columns.
        assert out["E000"] == min(1.0, raw_hot * 4)


class TestLabelAwareUnavailableReason:
    def test_reason_names_the_actual_gap(self) -> None:
        from types import SimpleNamespace

        from hypertopos.navigation.navigator import label_aware_unavailable_reason

        no_block = SimpleNamespace(label_audit=None)
        assert "no 'label_audit:' block" in label_aware_unavailable_reason(no_block, "acc")
        other = SimpleNamespace(label_audit={"patterns": ["tx"]})
        reason = label_aware_unavailable_reason(other, "acc")
        assert "does not list" in reason
        assert "tx" in reason
        covered = SimpleNamespace(label_audit={"patterns": ["acc"]})
        assert "rebuild" in label_aware_unavailable_reason(covered, "acc")


class TestAmbiguousChainIdEverywhere:
    def test_witness_intersection_refuses_an_ambiguous_chain_id(self) -> None:
        from types import SimpleNamespace
        from unittest.mock import MagicMock

        import pyarrow as pa
        import pytest

        sphere = MagicMock()
        sphere.patterns = {
            "ch": SimpleNamespace(pattern_type="anchor"),
            "acc": SimpleNamespace(pattern_type="anchor"),
        }
        sphere.entity_line.return_value = "chains"
        storage = MagicMock()
        storage.read_sphere.return_value = sphere
        storage.read_points.return_value = pa.table(
            {"primary_key": ["C1", "C1"], "chain_keys": ["A,B,C", "D,E,F"]}
        )
        nav = GDSNavigator.__new__(GDSNavigator)
        nav._storage = storage
        nav._manifest = MagicMock()
        nav._manifest.line_version.return_value = 1
        with pytest.raises(ValueError, match="ambiguous chain_id"):
            nav.chain_witness_intersection("C1", chain_pattern="ch", member_pattern="acc")


class TestChainSummaryCounts:
    def test_chain_counts_are_distinct_chains_and_add_up(self, monkeypatch) -> None:
        from types import SimpleNamespace
        from unittest.mock import MagicMock

        import pyarrow as pa

        diag = {
            "n_chains_total": 10,
            # C1 carries two coherent runs: 3 runs over 2 chains.
            "n_runs_total_pre_truncation": 3,
            "all_coherent_chain_ids": ["C1", "C1", "C2"],
            "top_dim_counts_full": {"x": 3},
            "run_length_distribution_full": {"p75": 3},
        }
        monkeypatch.setattr(
            GDSNavigator,
            "find_chains_with_coherent_anomaly",
            lambda self, *a, **k: {"diagnostics": diag, "chains": []},
        )
        monkeypatch.setattr(GDSNavigator, "_resolve_version", lambda self, pid: 1)
        storage = MagicMock()
        storage.read_sphere.return_value = SimpleNamespace(patterns={"ch": 1, "acc": 1})
        storage.read_geometry.return_value = pa.table(
            {"primary_key": ["C2", "C3"], "is_anomaly": [True, True]}
        )
        nav = GDSNavigator.__new__(GDSNavigator)
        nav._storage = storage
        out = nav.chain_investigation_summary("ch", anchor_pattern_id="acc")
        overlap = out["cross_pattern_overlap"]
        assert out["n_chains_with_coherent_anomaly_run"] == 2
        assert out["n_coherent_runs"] == 3
        assert overlap["n_both"] + overlap["n_coherent_only"] == 2
        assert overlap["n_both"] + overlap["n_shape_only"] == out["n_chains_with_shape_anomaly"]


class TestActiveSliceMask:
    def test_marks_windows_with_activity_on_varying_dims(self) -> None:
        import numpy as np

        from hypertopos.navigation.navigator import active_slice_mask

        # Second column is static (broadcast into every window).
        shapes = np.array([[1.0, 0.5], [0.0, 0.5], [0.0, 0.5]])
        assert active_slice_mask(shapes).tolist() == [True, False, False]
        assert active_slice_mask(np.ones((3, 2))).tolist() == [True, True, True]
        assert active_slice_mask(np.zeros((3, 2))).tolist() == [True, True, True]


class TestPairCountColdPath:
    def test_cold_adjacency_counts_one_pair_from_its_own_edges(self) -> None:
        from unittest.mock import MagicMock

        import pyarrow as pa

        storage = MagicMock()
        storage._adjacency_cache = {}

        def read_edges(pid, from_keys=None, columns=None, **kw):
            if from_keys == ["A"]:
                return pa.table({"to_key": ["B", "B", "C"]})
            if from_keys == ["B"]:
                return pa.table({"to_key": ["A", "D"]})
            return pa.table({"to_key": pa.array([], type=pa.string())})

        storage.read_edges.side_effect = read_edges
        nav = GDSNavigator.__new__(GDSNavigator)
        nav._storage = storage
        assert nav._pair_tx_count("tx", "A", "B") == 3  # A→B twice, B→A once
        assert nav._pair_tx_count("tx", "A", "A") == 0
        storage.get_adjacency.assert_not_called()


class TestContagionColdPath:
    def test_cold_adjacency_reads_only_the_entitys_edges(self, monkeypatch) -> None:
        from unittest.mock import MagicMock

        import pyarrow as pa

        storage = MagicMock()
        storage._adjacency_cache = {}
        storage.has_edge_table.return_value = True

        def read_edges(pid, from_keys=None, to_keys=None, timestamp_to=None, columns=None):
            if from_keys:
                return pa.table({"to_key": ["B", "C", "A"]})
            return pa.table({"from_key": ["C", "D"]})

        storage.read_edges.side_effect = read_edges
        nav = GDSNavigator.__new__(GDSNavigator)
        nav._storage = storage
        monkeypatch.setattr(
            GDSNavigator, "_resolve_anchor_pattern_for_scoring", lambda self, pid: "acc"
        )
        monkeypatch.setattr(
            GDSNavigator,
            "check_anomaly_batch",
            lambda self, pid, keys, max_keys=500: {"anomalous_count": 1},
        )
        out = nav.contagion_score("A", "tx")
        storage.get_adjacency.assert_not_called()
        assert out["total_counterparties"] == 3  # B, C, D — A itself excluded
        assert out["anomalous_counterparties"] == 1


class TestCounterpartiesSelfTransfers:
    def test_self_transfers_are_not_listed_as_a_counterparty(self, monkeypatch) -> None:
        from unittest.mock import MagicMock

        from hypertopos.engine.adjacency import AdjacencyIndex
        from hypertopos.navigation.navigator import GDSNavigationError

        adj = AdjacencyIndex.from_edge_lists(
            ["A", "A", "A", "B"],
            ["A", "B", "B", "A"],
            [1.0, 2.0, 3.0, 4.0],
            [5.0, 1.0, 1.0, 1.0],
            ["E1", "E2", "E3", "E4"],
        )
        storage = MagicMock()
        storage._adjacency_cache = {"tx": adj}
        storage.get_adjacency.return_value = adj
        nav = GDSNavigator.__new__(GDSNavigator)
        nav._storage = storage
        monkeypatch.setattr(
            GDSNavigator, "_resolve_anchor_pattern_for_scoring", lambda self, pid: None
        )

        def _no_geometry(self, pid):
            raise GDSNavigationError("no geometry")

        monkeypatch.setattr(GDSNavigator, "_resolve_version", _no_geometry)
        out = nav._find_counterparties_via_edges("A", "accounts", "tx")
        assert [e["key"] for e in out["outgoing"]] == ["B"]
        assert [e["key"] for e in out["incoming"]] == ["B"]
        assert out["summary"]["self_transfers"] == 1


def _forecast_nav(pattern, solid):
    """A navigator whose storage holds ``solid``'s slices as the entity's raw history."""
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    import numpy as np
    import pyarrow as pa

    from hypertopos.engine.geometry import shapes_from_deltas

    deltas = np.stack([np.asarray(sl.delta_snapshot, dtype=np.float64) for sl in solid.slices])
    # Raw snapshots are exact; undo the float noise of the delta round trip.
    shapes = np.round(shapes_from_deltas(deltas, pattern), 6)
    history = pa.table(
        {
            "timestamp": [sl.timestamp for sl in solid.slices],
            "shape_snapshot": [list(map(float, row)) for row in shapes],
        }
    )
    storage = MagicMock()
    storage.read_sphere.return_value = SimpleNamespace(patterns={"p": pattern})
    storage.read_temporal.return_value = history
    nav = GDSNavigator.__new__(GDSNavigator)
    nav._storage = storage
    nav._manifest = MagicMock()
    nav._temporal_data_end = lambda _pid: None
    return nav


def _forecast_solid(deltas, is_anomaly, delta_norm):
    from datetime import UTC, datetime
    from types import SimpleNamespace

    import numpy as np

    slices = [
        SimpleNamespace(
            slice_index=i,
            delta_snapshot=np.array(d, dtype=np.float32),
            timestamp=datetime(2024, 1, 1 + i, tzinfo=UTC),
        )
        for i, d in enumerate(deltas)
    ]
    return SimpleNamespace(
        primary_key="E",
        pattern_id="p",
        slices=slices,
        base_polygon=SimpleNamespace(is_anomaly=is_anomaly, delta_norm=delta_norm),
    )


def _forecast_pattern(theta, theta_norm, score_dims, mu, sigma, data_end=None):
    from types import SimpleNamespace

    import numpy as np

    return SimpleNamespace(
        temporal_data_end=data_end,
        theta=np.array(theta),
        theta_norm=theta_norm,
        score_dims=score_dims,
        mu=np.array(mu, dtype=np.float32),
        sigma_diag=np.array(sigma, dtype=np.float32),
        dimension_weights=None,
    )


class TestSolidForecastSubspace:
    def test_sliced_dims_are_compared_with_their_own_threshold(self) -> None:
        import numpy as np

        # Slices carry 2 dims; the pattern has 3 (the third is edge-derived).
        solid = _forecast_solid([[v, v] for v in (1.0, 1.5, 2.0, 2.5)], False, 4.0)
        pattern = _forecast_pattern([1.0, 1.0, 10.0], 10.1, None, [0.0] * 3, [1.0] * 3)

        out = _forecast_nav(pattern, solid).solid_forecast(solid, "p")
        assert out["forecast_dims"] == 2
        assert out["forecast_theta_norm"] == round(float(np.sqrt(2.0)), 4)
        assert out["forecast_is_anomaly"] is True
        # The current state is judged in the full space.
        assert out["current_is_anomaly"] is False

    def test_theta_forecast_reports_the_stored_verdict_as_current(self) -> None:
        """A grouped θ pattern flags the row against its group θ (here lower than
        the population θ): the present state is that stored flag."""
        solid = _forecast_solid([[v, v] for v in (1.0, 1.5, 2.0, 2.5)], True, 4.0)
        pattern = _forecast_pattern([3.0, 4.0], 5.0, None, [0.0, 0.0], [1.0, 1.0])

        out = _forecast_nav(pattern, solid).solid_forecast(solid, "p")
        assert out["current_is_anomaly"] is True  # population θ would say False (4 < 5)

    def test_calibrated_forecast_takes_the_stored_verdict(self) -> None:
        import numpy as np

        solid = _forecast_solid([[x, x] for x in (5.0, 6.0, 7.0, 8.0)], True, 1.0)
        pattern = _forecast_pattern([10.0, 10.0], 14.1, ("a", "b"), [0.0, 0.0], [1.0, 1.0])

        out = _forecast_nav(pattern, solid).solid_forecast(solid, "p")
        assert out["current_is_anomaly"] is True  # theta rule would say False (1.0 < 14.1)
        assert "forecast_is_anomaly" not in out
        assert out["last_slice_delta_norm"] == round(float(np.hypot(8.0, 8.0)), 4)

    def test_forecast_skips_inactive_slices(self) -> None:
        import numpy as np

        # mu = 0.5, sigma = 0.1: shape 0 (no events) is delta -5 on both dims.
        absence = [-5.0, -5.0]
        seq = [[0.0, 0.0], absence, [1.0, 1.0], absence, [2.0, 2.0], absence]
        solid = _forecast_solid(seq, False, 1.0)
        pattern = _forecast_pattern([10.0, 10.0], 14.1, ("a", "b"), [0.5, 0.5], [0.1, 0.1])

        out = _forecast_nav(pattern, solid).solid_forecast(solid, "p")
        # last ACTIVE slice is [2, 2]; the absence vector [-5, -5] is skipped
        assert out["last_slice_delta_norm"] == round(float(np.hypot(2.0, 2.0)), 4)

    def test_forecast_ignores_slice_past_data_end(self) -> None:
        from datetime import UTC, datetime

        import numpy as np

        # Daily windows; the data ends at noon of the last window (day 5), so
        # that window holds half a day and is not extrapolated from.
        end = datetime(2024, 1, 5, 12, tzinfo=UTC)
        solid = _forecast_solid([[x, x] for x in (1.0, 2.0, 3.0, 4.0, 0.5)], False, 1.0)
        pattern = _forecast_pattern(
            [10.0, 10.0], 14.1, ("a", "b"), [0.0, 0.0], [1.0, 1.0], data_end=end
        )
        out = _forecast_nav(pattern, solid).solid_forecast(solid, "p")
        assert out["last_slice_delta_norm"] == round(float(np.hypot(4.0, 4.0)), 4)
        assert out["predicted_delta_norm"] > out["last_slice_delta_norm"]

        # Without the censored slice fewer than three remain: no forecast.
        short = _forecast_solid([[x, x] for x in (1.0, 2.0, 3.0)], False, 1.0)
        pattern = _forecast_pattern(
            [10.0, 10.0],
            14.1,
            ("a", "b"),
            [0.0, 0.0],
            [1.0, 1.0],
            data_end=datetime(2024, 1, 3, 12, tzinfo=UTC),
        )
        assert _forecast_nav(pattern, short).solid_forecast(short, "p") is None


class TestGeometricPathDedupe:
    def test_same_key_path_found_through_two_meeting_points_is_returned_once(
        self, monkeypatch
    ) -> None:
        from unittest.mock import MagicMock

        from hypertopos.engine.adjacency import AdjacencyIndex

        adj = AdjacencyIndex.from_edge_lists(
            ["A", "B", "C"], ["B", "C", "D"], [1.0, 2.0, 3.0], [1.0, 1.0, 1.0], ["E1", "E2", "E3"]
        )
        storage = MagicMock()
        storage.has_edge_table.return_value = True
        storage.get_adjacency.return_value = adj
        nav = GDSNavigator.__new__(GDSNavigator)
        nav._storage = storage
        monkeypatch.setattr(
            GDSNavigator, "_resolve_anchor_pattern_for_scoring", lambda self, pid: None
        )
        out = nav.find_geometric_path("A", "D", "tx", max_depth=4, scoring="shortest")
        keys = [tuple(p["keys"]) for p in out["paths"]]
        assert keys == [("A", "B", "C", "D")]


class TestLeadLagBudgetMessage:
    def test_budget_error_does_not_suggest_the_cohort_already_in_use(self) -> None:
        from types import SimpleNamespace
        from unittest.mock import MagicMock

        import numpy as np
        import pytest

        pat = SimpleNamespace(pattern_type="anchor", mu=np.zeros(40))
        sphere = MagicMock()
        sphere.patterns = {"a": pat, "b": pat}
        storage = MagicMock()
        storage.read_sphere.return_value = sphere
        storage.count_geometry_rows.return_value = 5_000_000
        nav = GDSNavigator.__new__(GDSNavigator)
        nav._storage = storage
        nav._manifest = SimpleNamespace(pattern_versions={"a": 1, "b": 1})
        with pytest.raises(ValueError, match="budget") as exc:
            nav.find_lead_lag("a", "b", cohort="fixed")
        assert "cohort='fixed'" not in str(exc.value)
        assert "entity_key=" not in str(exc.value)


class TestConsensusIncludesFocalEntity:
    @staticmethod
    def _nav():
        from test_navigation import (
            Contract,
            _make_multi_detector_manifest,
            _MockEngine,
            _MockStorageMultiDetector,
        )

        class _SamplingStorage(_MockStorageMultiDetector):
            """Honours sample_size by keeping the first rows, like a sample that
            happened to miss the last entity."""

            def read_geometry(self, *args, sample_size=None, point_keys=None, **kwargs):
                tbl = super().read_geometry(*args, point_keys=point_keys, **kwargs)
                if sample_size and point_keys is None:
                    tbl = tbl.slice(0, sample_size)
                return tbl

        return GDSNavigator(
            engine=_MockEngine(),
            storage=_SamplingStorage(),
            manifest=_make_multi_detector_manifest(),
            contract=Contract("m-multi", []),
        )

    def test_focal_entity_outside_sample_is_scored(self) -> None:
        nav = self._nav()
        without = nav.classify_detector_consensus("acc_pat", sample_size=2, top_n=50)
        assert "E" not in {r["primary_key"] for r in without}
        with_focal = nav.classify_detector_consensus(
            "acc_pat", sample_size=2, top_n=50, include_keys=["E"]
        )
        assert "E" in {r["primary_key"] for r in with_focal}


def _history_nav(shapes, pattern):
    """A navigator whose storage holds one entity's raw temporal history."""
    from datetime import UTC, datetime
    from types import SimpleNamespace

    import pyarrow as pa

    stamps = [datetime(2024, 1, 1 + 2 * i, tzinfo=UTC) for i in range(len(shapes))]
    table = pa.table({"timestamp": stamps, "shape_snapshot": [list(map(float, s)) for s in shapes]})
    nav = object.__new__(GDSNavigator)
    nav._storage = SimpleNamespace(
        read_temporal=lambda *a, **k: table,
        read_sphere=lambda: SimpleNamespace(patterns={"p": pattern}),
    )
    nav._manifest = SimpleNamespace(agent_id=None)
    nav._temporal_data_end = lambda _pid: None
    return nav, stamps


def _solid_over(nav_stamps, shapes, pattern, keep):
    """The solid build_solid returns for the windows ``keep`` (a time filter)."""
    from types import SimpleNamespace

    import numpy as np

    from hypertopos.engine.geometry import slice_deltas

    deltas = slice_deltas(np.asarray(shapes, dtype=np.float64), pattern).astype(np.float32)
    slices = [
        SimpleNamespace(
            slice_index=i,
            timestamp=nav_stamps[i],
            delta_snapshot=deltas[i],
            delta_norm_snapshot=0.0,
        )
        for i in keep
    ]
    base = SimpleNamespace(is_anomaly=False, delta_norm=0.0)
    return SimpleNamespace(primary_key="E", pattern_id="p", slices=slices, base_polygon=base)


def _two_dim_pattern():
    from types import SimpleNamespace

    import numpy as np

    return SimpleNamespace(
        pattern_id="p",
        temporal_data_end=None,
        mu=np.array([0.23116264, 0.41627613], dtype=np.float32),
        sigma_diag=np.array([0.19061434, 0.20716552], dtype=np.float32),
        dimension_weights=None,
        score_dims=("a", "b"),
    )


def test_solid_active_mask_marks_empty_windows():
    """Empty windows are inactive (read from the raw history, no float32 round trip)."""
    pattern = _two_dim_pattern()
    shapes = [[0.25, 0.5], [0.0, 0.0], [0.875, 0.5], [0.0, 0.0]]
    nav, stamps = _history_nav(shapes, pattern)
    solid = _solid_over(stamps, shapes, pattern, keep=range(4))
    assert nav.solid_active_mask(solid, pattern).tolist() == [True, False, True, False]


def test_solid_active_mask_of_time_filtered_solid_uses_full_history():
    """A solid cut to its silent tail: every slice is inactive, no forecast."""
    pattern = _two_dim_pattern()
    # A broadcast dim (b = 0.5 in every window) and an active start, then silence.
    shapes = [[0.25, 0.5], [0.5, 0.5], [0.75, 0.5]] + [[0.0, 0.5]] * 4
    nav, stamps = _history_nav(shapes, pattern)
    tail = _solid_over(stamps, shapes, pattern, keep=range(3, 7))
    assert nav.solid_active_mask(tail, pattern).tolist() == [False] * 4
    assert nav.solid_forecast(tail, "p") is None


def test_emerging_scan_uses_the_entity_forecast():
    """include_emerging reads the same forecast as get_solid: active slices only,
    the partial last window left out, the present judged by the stored verdict."""
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    import pyarrow as pa

    nav = GDSNavigator.__new__(GDSNavigator)
    nav._storage = MagicMock()
    nav._storage.read_geometry.return_value = pa.table({"primary_key": ["A", "B"]})
    nav._engine = MagicMock()
    nav._engine.build_solid.side_effect = lambda pk, *_: SimpleNamespace(primary_key=pk)
    nav._manifest = None
    forecasts = {
        "A": {
            "forecast_is_anomaly": True,
            "current_is_anomaly": False,
            "predicted_delta_norm": 9.0,
            "current_delta_norm": 2.0,
            "reliability": "high",
        },
        "B": None,
    }
    nav.solid_forecast = lambda solid, pid: forecasts[solid.primary_key]  # type: ignore[method-assign]
    pattern = SimpleNamespace(score_dims=None, theta_norm=5.0)
    out = nav._find_emerging("p", 1, pattern, True, 0, 10)
    assert out == [
        {
            "primary_key": "A",
            "current_delta_norm": 2.0,
            "predicted_delta_norm": 9.0,
            "reliability": "high",
        }
    ]


def test_emerging_entry_keeps_the_forecast_caveats():
    """A stale or sub-space forecast keeps its explanation in the emerging list."""
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    import pyarrow as pa

    nav = GDSNavigator.__new__(GDSNavigator)
    nav._storage = MagicMock()
    nav._storage.read_geometry.return_value = pa.table({"primary_key": ["A"]})
    nav._engine = MagicMock()
    nav._engine.build_solid.side_effect = lambda pk, *_: SimpleNamespace(primary_key=pk)
    nav._manifest = None
    forecast = {
        "forecast_is_anomaly": True,
        "current_is_anomaly": False,
        "predicted_delta_norm": 9.0,
        "current_delta_norm": 2.0,
        "reliability": "low",
        "forecast_dims": 2,
        "forecast_theta_norm": 1.4142,
        "stale_warning": "last active slice is old",
    }
    nav.solid_forecast = lambda solid, pid: forecast  # type: ignore[method-assign]
    out = nav._find_emerging("p", 1, SimpleNamespace(score_dims=None), True, 0, 10)
    assert out is not None
    assert out[0]["forecast_theta_norm"] == 1.4142
    assert out[0]["forecast_dims"] == 2
    assert out[0]["stale_warning"] == "last active slice is old"
