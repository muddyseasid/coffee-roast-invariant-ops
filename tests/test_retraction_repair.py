"""Regression tests for retraction boundary repair and cross-epoch replay receipts."""

from __future__ import annotations

import unittest

from coffee_roast_invariant.pipeline import RoastBatchPipeline
from coffee_roast_invariant.roast_ckpt_store import VersionConflictError
from coffee_roast_invariant.roast_parity_suite import RoastParitySuiteService
from coffee_roast_invariant.roaster_drum_intake import RoastTelemetryPoint


def _retag(points, lot_code: str):
    """Move telemetry points onto a dedicated lot for precisely scoped retraction."""
    return [
        RoastTelemetryPoint(
            pt.drum_id, lot_code, pt.tick_ms, pt.bean_temp_c, pt.exhaust_airflow_cfm,
            pt.rate_of_rise_cpm, pt.first_crack_offset_s, pt.batch_weight_kg,
        )
        for pt in points
    ]


class TestRetractionRepair(unittest.TestCase):
    """Verify retracted roasts cannot taint new predictions and replays reproduce receipts."""

    def setUp(self) -> None:
        suite = RoastParitySuiteService()
        stream = suite.generate_synthetic_roast_stream(num_items=48, seed=1505)
        self.part1, self.part2, self.part3 = stream[0:16], stream[16:32], stream[32:48]
        self.smoky2 = _retag(self.part2, "SMOKY-LOT")

    def test_retracted_lot_does_not_taint_next_prediction(self) -> None:
        pipe = RoastBatchPipeline(db_path=":memory:")
        try:
            pipe.ingest_batch("b1", self.part1, expected_version=0)
            pipe.ingest_batch("b2", self.smoky2, expected_version=1)
            ret = pipe.retract_drum_lot("DRUM-D4", lot_code="SMOKY-LOT", reason="smoky_defect_cupping")
            self.assertEqual(ret["affected_boundary"], 2)
            self.assertTrue(ret["pending_repair"])

            b3 = pipe.ingest_batch("b3", self.part3)
            note = b3["retraction_repair"]
            self.assertIsNotNone(note)
            self.assertEqual(note["boundary_version"], 2)
            self.assertEqual(note["restored_version"], 1)
            self.assertEqual(note["new_profile_epoch"], 2)
            self.assertEqual(b3["version"], 2)
            self.assertEqual(b3["profile_epoch"], 2)

            ref = RoastBatchPipeline(db_path=":memory:")
            try:
                ref.ingest_batch("b1", self.part1, expected_version=0)
                r3 = ref.ingest_batch("b3", self.part3, expected_version=1)
            finally:
                ref.close()
            for field in ("weights", "caramelization_index", "step_index", "quarantined_drums"):
                self.assertEqual(b3["checkpoint"][field], r3["checkpoint"][field], field)
            self.assertEqual(b3["reduction"]["grad_vector"], r3["reduction"]["grad_vector"])
        finally:
            pipe.close()

    def test_drum_wide_retraction_judges_boundary_back_to_genesis(self) -> None:
        pipe = RoastBatchPipeline(db_path=":memory:")
        try:
            pipe.ingest_batch("b1", self.part1, expected_version=0)
            pipe.ingest_batch("b2", self.part2, expected_version=1)
            ret = pipe.retract_drum_lot("DRUM-D4", reason="smoky_defect_cupping")
            self.assertEqual(ret["affected_boundary"], 1)

            b3 = pipe.ingest_batch("b3", self.part3)
            self.assertEqual(b3["retraction_repair"]["restored_version"], 0)

            gen = RoastBatchPipeline(db_path=":memory:")
            try:
                g3 = gen.ingest_batch("b3", self.part3, expected_version=0)
            finally:
                gen.close()
            for field in ("weights", "caramelization_index", "step_index"):
                self.assertEqual(b3["checkpoint"][field], g3["checkpoint"][field], field)
        finally:
            pipe.close()

    def test_successive_ingests_after_repair_stay_consistent(self) -> None:
        pipe = RoastBatchPipeline(db_path=":memory:")
        try:
            pipe.ingest_batch("b1", self.part1, expected_version=0)
            pipe.ingest_batch("b2", self.smoky2, expected_version=1)
            pipe.retract_drum_lot("DRUM-D4", lot_code="SMOKY-LOT", reason="smoky_defect_cupping")
            b3 = pipe.ingest_batch("b3", self.part3)
            self.assertIsNotNone(b3["retraction_repair"])

            b4 = pipe.ingest_batch("b4", _retag(self.part1, "LOT-4"))
            b5 = pipe.ingest_batch("b5", _retag(self.part2, "LOT-5"))
            self.assertIsNone(b4["retraction_repair"])
            self.assertIsNone(b5["retraction_repair"])
            self.assertEqual((b4["version"], b5["version"]), (3, 4))

            state = pipe.get_checkpoint_state()
            self.assertEqual(state["active_version"], 4)
            self.assertIsNone(state["pending_repair"])
            self.assertEqual(state["total_retractions"], 1)
        finally:
            pipe.close()

    def test_stale_expected_version_after_repair_conflicts_then_retries(self) -> None:
        pipe = RoastBatchPipeline(db_path=":memory:")
        try:
            pipe.ingest_batch("b1", self.part1, expected_version=0)
            pipe.ingest_batch("b2", self.smoky2, expected_version=1)
            pipe.retract_drum_lot("DRUM-D4", lot_code="SMOKY-LOT", reason="smoky_defect_cupping")
            with self.assertRaises(VersionConflictError):
                pipe.ingest_batch("b3", self.part3, expected_version=2)
            out = pipe.ingest_batch("b3", self.part3)
            self.assertTrue(out["committed"])
            self.assertEqual(out["version"], 2)
        finally:
            pipe.close()

    def test_retraction_between_stage_and_commit_reepochs_staged_samples(self) -> None:
        pipe = RoastBatchPipeline(db_path=":memory:")
        try:
            pipe.ingest_batch("b1", self.part1, expected_version=0)
            pipe.ingest_batch("b2", self.smoky2, expected_version=1)
            pipe.stage_micro_batch(self.part3)
            pipe.retract_drum_lot("DRUM-D4", lot_code="SMOKY-LOT", reason="smoky_defect_cupping")
            out = pipe.commit_staged_batch("b3")
            self.assertTrue(out["committed"])
            self.assertEqual(out["profile_epoch"], 2)
            self.assertEqual(out["reduction"]["active_count"], 16)
            self.assertEqual(out["retraction_repair"]["restored_version"], 1)
        finally:
            pipe.close()

    def test_cross_epoch_replay_reproduces_first_receipt(self) -> None:
        pipe = RoastBatchPipeline(db_path=":memory:")
        try:
            pipe.ingest_batch("k1", self.part1, expected_version=0)
            first = pipe.ingest_batch("k2", self.part2, expected_version=1)
            pipe.rollback_version(1)

            replay = pipe.ingest_batch("k2", self.part2, expected_version=1)
            self.assertTrue(replay["committed"])
            self.assertFalse(replay["idempotent_replay"])
            self.assertEqual(replay["checkpoint"]["status"], "ACTIVE")
            for field in (
                "version", "batch_key", "payload_hash", "step_index", "active_count",
                "caramelization_index", "weights", "quarantined_drums",
            ):
                self.assertEqual(replay["checkpoint"][field], first["checkpoint"][field], field)

            state = pipe.get_checkpoint_state()
            self.assertEqual(state["active_version"], 2)
            self.assertEqual(state["checkpoint"]["batch_key"], "k2")
            self.assertEqual(state["checkpoint"]["status"], "ACTIVE")

            duplicate = pipe.ingest_batch("k2", self.part2)
            self.assertTrue(duplicate["idempotent_replay"])
            self.assertEqual(duplicate["version"], 2)
            self.assertEqual(pipe.get_checkpoint_state()["active_version"], 2)
        finally:
            pipe.close()

    def test_duplicate_ingest_preserves_quarantine_and_weight_trajectory(self) -> None:
        suite = RoastParitySuiteService()
        anomalous = suite.generate_synthetic_roast_stream(num_items=32, seed=2026, include_anomalous_drum=True)
        follow_up = suite.generate_synthetic_roast_stream(num_items=48, seed=1505)[32:48]

        pipe = RoastBatchPipeline(db_path=":memory:")
        try:
            first = pipe.ingest_batch("dup-1", anomalous, expected_version=0)
            self.assertEqual(first["scorch_verdict"]["quarantined_drums"], ["DRUM-D4"])
            replay = pipe.ingest_batch("dup-1", anomalous, expected_version=0)
            self.assertTrue(replay["idempotent_replay"])
            state = pipe.get_checkpoint_state()
            self.assertEqual(list(pipe.scorch_gate.quarantined_drums), state["checkpoint"]["quarantined_drums"])
            with_dup = pipe.ingest_batch("next-1", follow_up)
        finally:
            pipe.close()

        clean = RoastBatchPipeline(db_path=":memory:")
        try:
            clean.ingest_batch("dup-1", anomalous, expected_version=0)
            without_dup = clean.ingest_batch("next-1", follow_up, expected_version=1)
        finally:
            clean.close()
        self.assertEqual(with_dup["checkpoint"]["weights"], without_dup["checkpoint"]["weights"])

    def test_thousand_batch_load_stays_within_time_and_memory_limits(self) -> None:
        suite = RoastParitySuiteService()
        report = suite.run_benchmark(num_items=4000, batch_size=4, seed=1505)
        self.assertEqual(report.batches_run, 1000)
        self.assertGreater(report.throughput_items_per_sec, 0.0)
        self.assertLess(report.peak_memory_kib, 32768.0)
        self.assertEqual(len(report.final_digest), 64)


if __name__ == "__main__":
    unittest.main()
