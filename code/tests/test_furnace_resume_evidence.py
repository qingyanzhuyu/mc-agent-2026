"""Offline evidence checks for the two-process furnace trial."""
import importlib.util
import unittest
from pathlib import Path


spec = importlib.util.spec_from_file_location(
    "furnace_resume_evidence",
    Path(__file__).resolve().parents[2] / "tools/test-island/furnace_resume_evidence.py",
)
resume = importlib.util.module_from_spec(spec)
spec.loader.exec_module(resume)

BATCH = {
    "pos": [8, 56, 0], "station_kind": "furnace", "count": 2, "returns_empty_bucket": False,
    "dimension": "overworld", "input_item": "raw_iron", "expected_output": "iron_ingot", "consumer": "smelt_iron",
}
TARGET = {"pos": BATCH["pos"]}
TAKE = {"target": TARGET, "ops": [{"op": "take", "from": "output", "item": "minecraft:iron_ingot"}]}


def window(raw, ingots, *, burning=False, station="furnace"):
    return {
        "window": station,
        "sections": {
            "input": [{"name": "minecraft:raw_iron", "count": raw}] if raw else [],
            "output": [{"name": "iron_ingot", "count": ingots}] if ingots else [],
            "fuel": [],
        },
        "info": {"burning": burning, "progress": 0.5 if burning else 0},
    }


def row(seq, path, result, body=None, *, error=None, thread="main"):
    return {
        "seq": seq, "t": 100 + seq, "thread": thread, "path": path, "body": body, "ok": error is None,
        **({"result": result} if error is None else {"error": {"code": error, "extra": result}}),
    }


def inv(seq, ingots, **kwargs):
    return row(seq, "inventory", {"items": [{"name": "iron_ingot", "count": ingots}] if ingots else []}, **kwargs)


def view(seq, raw, ingots, **kwargs):
    return row(seq, "window/view", window(raw, ingots, **kwargs), {"target": TARGET})


def took(amount):
    return {"op": "take", "from": "output", "took": {"minecraft:iron_ingot": amount}}


class ResumeEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.evidence = {"after_seq": 2, "starting_ingots": 1, "startup_window": window(1, 1),
                         "start_lease": {**BATCH, "ready_at_wall": 1}, "end_lease": None}
        self.timeline = [
            {"event": "run_start", "t": 100},
            {"event": "skill_start", "skill": "smelt_iron", "elapsed_s": 2, "args": {"collect_only": True}},
            {"event": "skill_start", "skill": "smelt_iron", "elapsed_s": 3, "args": {}},
            {"event": "step", "skill": "smelt_iron", "op": "dig"},
        ]

    def analyze(self, *tape):
        return resume.analyze_resume(iter(self.timeline), iter(tape), self.evidence, BATCH)

    def test_bridge_retries_and_delayed_inventory_with_distinct_dispatch_metrics(self):
        other = {"target": {"pos": [12, 56, 0]}}
        report = self.analyze(
            row(2, "window/view", window(1, 1), {"target": TARGET}),
            row(3, "window/view", window(0, 1), other),
            inv(4, 1), view(5, 1, 1), row(6, "window/act", window(1, 0), TAKE),
            inv(7, 1), inv(8, 3, thread="monitor"), inv(9, 2),
            row(10, "window/act", {}, TAKE, error="window_timeout"),
            row(11, "window/act", window(0, 0), TAKE), inv(12, 3),
        )
        self.assertEqual(report["first_campaign_furnace_open"]["seq"], 3)
        self.assertEqual(report["first_same_furnace_open"]["seq"], 5)
        self.assertEqual(report["first_collect_only"], self.timeline[1])
        self.assertEqual(report["first_regular_smelt"], self.timeline[2])
        self.assertEqual(report["first_smelt_iron_dig"], self.timeline[3])
        self.assertEqual(report["first_ingots_in_inventory_after_s"], 9)
        self.assertEqual((report["outcome"], report["collected"]), ("restored_and_collected", 2))
        self.assertTrue(report["restored"])
        self.assertTrue(report["lease_cleared"])

    def test_spec_completed_prefix_without_slots_does_not_leave_stale_terminal_view(self):
        self.evidence["start_lease"] = None
        ops = [*TAKE["ops"], {"op": "take", "from": "fuel", "item": "bucket"}]
        report = self.analyze(
            view(3, 0, 2), row(4, "window/act", {"done": [took(2)], "failed_op": 1},
                               {**TAKE, "ops": ops}, error="inventory_full"), inv(5, 3),
        )
        self.assertEqual((report["outcome"], report["collected"]), ("old_furnace_collection", 2))
        self.assertFalse(report["restored"])
        self.assertIsNone(report["lease_cleared"])
        self.assertEqual(report["window_source"], 3)  # Historical slots are not a terminal observation.

    def test_spec_receipt_and_post_slots_must_agree(self):
        for result in (
            {"done": [took(1)], "window": window(0, 0)},
            {"done": [took(2), took(2)], "window": window(0, 0)},
            {"done": [{**took(2), "from": "input"}], "window": window(0, 0)},
            {"done": [took(2)], "window": window(0, 0), "failed_op": 0},
        ):
            with self.subTest(result=result):
                report = self.analyze(row(3, "window/act", result, TAKE), inv(4, 3))
                self.assertEqual((report["outcome"], report["collected"]), ("batch_not_verified", 0))
        result = {"done": [took(2)], "window": window(0, 0)}
        self.assertEqual(self.analyze(row(3, "window/act", result, TAKE), inv(4, 3))["collected"], 2)

    def test_unreceipted_failure_does_not_let_slot_only_retry_claim_earlier_loss(self):
        failed = row(3, "window/act", {}, TAKE, error="network")
        retry_slots = row(5, "window/act", window(0, 0), TAKE)
        report = self.analyze(failed, retry_slots, inv(6, 3))
        self.assertEqual((report["outcome"], report["collected"]), ("batch_not_verified", 0))
        report = self.analyze(failed, view(4, 0, 2), retry_slots, inv(6, 3))
        self.assertEqual((report["outcome"], report["collected"]), ("restored_and_collected", 2))
        retry_receipt = row(5, "window/act", {"done": [took(2)], "window": window(0, 0)}, TAKE)
        self.assertEqual(self.analyze(failed, retry_receipt, inv(6, 3))["collected"], 2)

    def test_receiptless_error_with_post_slots_cannot_prove_removal(self):
        report = self.analyze(row(3, "window/act", window(0, 0), TAKE, error="timeout"), inv(4, 3))
        self.assertEqual((report["outcome"], report["collected"]), ("batch_not_verified", 0))

    def test_conservation_alone_cannot_hide_raw_input_reappearing(self):
        report = self.analyze(view(3, 0, 2), row(4, "window/act", window(1, 0), TAKE), inv(5, 2))
        self.assertEqual((report["outcome"], report["collected"]), ("batch_not_verified", 0))

    def test_unchanged_retry_slots_do_not_claim_inventory_gain_twice(self):
        report = self.analyze(
            row(3, "window/act", window(1, 0), TAKE), row(4, "window/act", window(1, 0), TAKE),
            inv(5, 2), inv(6, 3),
        )
        self.assertEqual((report["outcome"], report["collected"]), ("input_present_no_burn_observed", 1))
        self.assertEqual(report["first_ingots_in_inventory_after_s"], 5)

    def test_receipt_cannot_take_less_than_an_already_observed_whole_stack(self):
        report = self.analyze(view(3, 0, 2), row(4, "window/act", {"done": [took(1)]}, TAKE), inv(5, 2))
        self.assertEqual((report["outcome"], report["collected"]), ("batch_not_verified", 0))

    def test_two_distinct_removals_can_have_two_delayed_inventory_updates(self):
        report = self.analyze(
            row(3, "window/act", window(1, 0), TAKE), inv(4, 1),
            row(5, "window/act", window(0, 0), TAKE), inv(6, 2), inv(7, 3),
        )
        self.assertEqual((report["outcome"], report["collected"]), ("restored_and_collected", 2))
        self.assertEqual(report["first_ingots_in_inventory_after_s"], 6)

    def test_exact_gain_after_unrelated_action_or_excess_gain_is_not_attributable(self):
        chest_take = {"target": {"pos": [9, 56, 0]}, "ops": [{"op": "take", "from": "container"}]}
        for intervening in (
            (row(4, "window/act", {"window": "chest"}, chest_take), inv(5, 3)),
            (row(4, "shoot", {}, {"entity_id": 1}), inv(5, 3)),
            (inv(5, 4), inv(6, 3)),
        ):
            with self.subTest(intervening=intervening):
                report = self.analyze(row(3, "window/act", window(0, 0), TAKE), *intervening)
                self.assertEqual((report["outcome"], report["collected"]), ("batch_not_verified", 0))

    def test_untracked_same_furnace_actions_do_not_become_main_thread_slot_evidence(self):
        for prior in (
            row(3, "window/act", window(0, 0), TAKE, thread="monitor"),
            row(3, "window/act", window(0, 0), {**TAKE, "target": {"block": "furnace"}}),
        ):
            with self.subTest(prior=prior):
                report = self.analyze(prior, inv(4, 1), row(5, "window/act", window(0, 0), TAKE), inv(6, 3))
                self.assertEqual((report["outcome"], report["collected"]), ("batch_not_verified", 0))

    def test_dimension_mismatch_is_not_same_window_even_at_same_coordinates(self):
        for transition in (
            row(3, "status", {"ready": True, "dimension": "minecraft:the_nether"}, thread="monitor"),
            row(3, "move_to", {"dimension_changed": {"from": "overworld", "to": "the_nether"}}),
        ):
            with self.subTest(transition=transition):
                report = self.analyze(transition, row(4, "window/act", window(0, 0), TAKE), inv(5, 3))
                self.assertEqual((report["outcome"], report["collected"]), ("batch_not_verified", 0))
                self.assertIsNone(report["first_same_furnace_open"])

    def test_late_scope_loss_invalidates_earlier_apparent_collection(self):
        report = self.analyze(
            row(3, "window/act", window(0, 0), TAKE), inv(4, 3),
            row(5, "status", {"ready": True, "dimension": "the_nether"}, thread="monitor"),
        )
        self.assertEqual((report["outcome"], report["collected"]), ("batch_not_verified", 0))
        self.assertIsNone(report["first_ingots_in_inventory_after_s"])

    def test_exclusive_lower_inclusive_upper_bound_ignores_follow_on_gain(self):
        self.evidence["through_seq"] = 4

        def tape():
            yield row(2, "status", {"ready": True, "dimension": "the_nether"})
            yield row(3, "window/act", window(0, 0), TAKE)
            yield inv(4, 1)
            self.fail("read beyond the inclusive tape bound")

        report = resume.analyze_resume(self.timeline, tape(), self.evidence, BATCH)
        self.assertEqual((report["outcome"], report["collected"]), ("batch_not_verified", 0))
        self.assertEqual(report["first_same_furnace_open"]["seq"], 3)
        self.assertIsNone(report["first_ingots_in_inventory_after_s"])
        self.assertEqual(self.analyze(row(3, "window/act", window(0, 0), TAKE), inv(4, 3))["collected"], 2)

    def test_start_only_and_terminal_probe_have_different_meanings(self):
        self.evidence.update(start_lease=None, startup_window=window(2, 0))
        self.assertEqual(self.analyze()["outcome"], "no_later_window_observed")
        self.evidence["final_window"] = window(2, 0, burning=True)
        self.assertEqual(self.analyze()["outcome"], "still_cooking")
        self.evidence["final_window"] = window(0, 2)
        report = self.analyze()
        self.assertEqual((report["outcome"], report["window_source"]), ("ready_output_untracked", "final_probe"))
        self.evidence.update(startup_window=window(0, 2), final_window=None)
        self.assertEqual(self.analyze()["outcome"], "ready_at_restart_untracked")

    def test_reduced_lease_tracks_only_the_remainder(self):
        self.evidence.update(end_lease={**BATCH, "count": 1}, final_window=window(0, 1))
        tape = (row(3, "window/act", window(1, 0), TAKE), inv(4, 2))
        report = self.analyze(*tape)
        self.assertEqual((report["outcome"], report["collected"]), ("ready_output_uncollected", 1))
        self.assertFalse(report["lease_cleared"])
        self.evidence["end_lease"] = {**BATCH, "count": 1, "consumer": "other"}
        self.assertEqual(self.analyze(*tape)["outcome"], "ready_output_untracked")

    def test_iron_search_and_real_ore_dig_have_independent_metrics(self):
        report = self.analyze(
            row(3, "find_blocks", {}, {"types": ["stone"]}),
            row(4, "find_blocks", {}, {"types": ["minecraft:deepslate_iron_ore"]}),
            row(5, "dig", {"dug": "stone"}), row(6, "dig", {"gained": {"minecraft:raw_iron": 1}}),
        )
        self.assertEqual(report["first_iron_search"]["seq"], 4)
        self.assertEqual(report["first_iron_ore_dig"]["seq"], 6)

    def test_target_and_refill_guard_follow_bridge_routing(self):
        def put(target, section):
            return resume.is_refill({"target": target, "ops": [{"op": "put", "to": section}]}, BATCH)

        self.assertEqual(resume.target_pos({"x": 8, "y": 56, "z": 0}), BATCH["pos"])
        self.assertIsNone(resume.target_pos({"target": {**TARGET, "entity_id": 0}}))
        self.assertIsNone(resume.target_pos({"target": {**TARGET, "block": "chest"}}))
        self.assertTrue(put({"pos": [8.5, 56, 0]}, "container"))
        self.assertTrue(put({"block": "minecraft:blast_furnace"}, "container"))
        self.assertTrue(put({"pos": [9, 56, 0]}, "fuel"))
        self.assertFalse(put({"block": "chest", **TARGET}, "container"))
        self.assertTrue(resume.iron_take(TAKE))
        self.assertFalse(resume.is_refill(TAKE, BATCH))
