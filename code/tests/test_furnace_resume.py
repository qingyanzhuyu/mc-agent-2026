"""Offline orchestration checks for the isolated C-270 runner."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch


TOOLS = Path(__file__).resolve().parents[2] / "tools" / "test-island"
sys.path.insert(0, str(TOOLS))
try:
    import furnace_resume as runner
finally:
    sys.path.remove(str(TOOLS))

BATCH = {"pos": [8, 56, 0], "dimension": "overworld", "station_kind": "furnace", "count": 2,
         "input_item": "raw_iron", "expected_output": "iron_ingot", "consumer": "smelt_iron",
         "returns_empty_bucket": False}
MARKER = {"event": "step", "skill": "smelt_iron", "op": "smelt_lease_started", "record": {"result": BATCH}}


class FurnaceResumeTest(unittest.TestCase):
    def arm(self, role, *, saved=False, ingots=1, clean=True, load_rc=0, resume_rc=17):
        calls = []
        with TemporaryDirectory() as temp:
            arm = Path(temp)
            checkpoint = arm / "checkpoint.json"
            config = {"role": role, "player": "test_bot", "world_snapshot_id": "iron_vein-snapshot"}

            def phase(_args, _tree, _arm, stage, manifest):
                calls.append(stage)
                self.assertEqual(manifest["checkpoint"], str(checkpoint))
                self.assertEqual(manifest["player"], config["player"])
                self.assertEqual(manifest["world_snapshot_id"], config["world_snapshot_id"])
                run = arm / stage
                run.mkdir()
                argv = runner.phase_args(manifest | {"stage": stage, "seconds": 180}, run)
                self.assertEqual(argv[argv.index("--checkpoint") + 1], str(checkpoint))
                if stage == "resume":
                    self.assertEqual(manifest["batch"], BATCH)
                    self.assertEqual((arm / "checkpoint-before-restart.json").read_bytes(), checkpoint.read_bytes())
                    self.assertFalse(set(argv) & {"--goal", "--skill", "--skill-args"})
                    return {"returncode": resume_rc, "end": {"deaths": 0, "stop_reason": "death_stopped"},
                            "disconnected": True, "evidence": {}}
                self.assertEqual(argv[argv.index("--goal") + 1], "smelt_iron")
                if load_rc:
                    return {"returncode": load_rc}
                leases = [{**BATCH, "started_at_wall": 90, "ready_at_wall": 120}] if saved else []
                if saved:
                    (run / "card_hits.jsonl").write_text(json.dumps({"card": "C-260", "what": runner.WRITE_HIT}) + "\n",
                                                        encoding="utf-8")
                runner.write_json(checkpoint, {"schema_version": 1, "furnace_leases": leases})
                view = {"window": "furnace", "sections": {"input": [{"name": "raw_iron", "count": 1}],
                        "fuel": [], "output": [{"name": "iron_ingot", "count": ingots}] if ingots else []}}
                return {"returncode": 0, "disconnected": clean, "timeline": [MARKER],
                        "end": {"deaths": 0, "stop_reason": "pair_loaded", "elapsed_s": 18},
                        "evidence": {"batch": BATCH, "world": {"dimension": "overworld"}, "loaded_ingots": 1,
                                     "before_stop_window": view}}

            with patch.object(runner, "restore_snapshot", side_effect=lambda *_: calls.append("restore")), \
                 patch.object(runner, "check_target", return_value="127.0.0.1:25565"), \
                 patch.object(runner, "run_phase", side_effect=phase), \
                 patch.object(runner.time, "sleep", side_effect=calls.append), \
                 patch.object(runner.time, "time", return_value=100):
                report = runner.run_arm(SimpleNamespace(reconnect_seconds=31), arm, arm, config)
        return report["comparison_issue"], calls

    def test_verified_arm_restarts_same_checkpoint_without_a_second_restore(self):
        for role, saved in (("base", False), ("card", True)):
            with self.subTest(role=role):
                self.assertEqual(self.arm(role, saved=saved), ("resume_process_failed", ["restore", "load", 31, "resume"]))

    def test_card_without_persisted_batch_and_baseline_with_it_are_rejected(self):
        self.assertEqual(self.arm("card"), ("checkpoint_batch_missing", ["restore", "load"]))
        self.assertEqual(self.arm("base", saved=True), ("baseline_has_checkpoint_lease", ["restore", "load"]))

    def test_unverified_batch_disconnect_or_crash_never_restarts(self):
        for kwargs, issue in (({"ingots": 0}, "no_verified_uncollected_lease"),
                              ({"clean": False}, "load_disconnect_unconfirmed"),
                              ({"load_rc": 17}, "load_process_failed")):
            with self.subTest(issue=issue):
                self.assertEqual(self.arm("card", saved=True, **kwargs), (issue, ["restore", "load"]))

    def test_clean_exit_code_alone_does_not_make_resume_comparable(self):
        self.assertEqual(self.arm("base", resume_rc=0), ("resume_end_unverified", ["restore", "load", 31, "resume"]))

    def test_disconnect_must_follow_evidence_and_only_one_real_connect(self):
        def row(seq, path, **extra):
            return {"seq": seq, "path": path, "ok": True, "result": {"ok": True, **extra}}

        connect, repeat, disconnect = row(1, "connect"), row(2, "connect", already_connected=True), row(7, "disconnect")
        self.assertTrue(runner.clean_session([connect, repeat, disconnect], 6))
        self.assertFalse(runner.clean_session([connect, row(3, "connect"), disconnect], 6))
        self.assertFalse(runner.clean_session([connect, disconnect, row(8, "connect")], 6))
        self.assertFalse(runner.clean_session([connect, disconnect], 7))

    def test_pair_requires_matching_setup_and_card_recovery_but_not_baseline_failure(self):
        for matched, hit, passed in ((True, True, True), (True, False, False), (False, True, False)):
            with self.subTest(matched=matched, hit=hit), TemporaryDirectory() as temp:
                root = Path(temp)
                trees = {role: root / f"{role}-tree" for role in ("base", "card")}

                def arm(_args, tree, folder, manifest):
                    role = manifest["role"]
                    self.assertEqual(tree, trees[role])
                    self.assertEqual(folder, root / role)
                    self.assertEqual(manifest["world_snapshot_id"], "one-snapshot")
                    loaded = {"start": {"food": 20}, "world": {"dimension": "overworld"}, "batch": BATCH,
                              "loaded_ingots": (2 if role == "card" and not matched else 1)}
                    return {"comparison_issue": None, "load": {"evidence": loaded}, "checkpoint_after": [],
                            "restore_hits": [runner.RESTORE_HIT] if hit and role == "card" else [],
                            "metrics": {"outcome": "restored_and_collected" if role == "card" else "old_furnace_collection"}}

                with patch.object(runner, "run_arm", side_effect=arm), patch.object(runner.time, "sleep"), \
                     patch("builtins.print"):
                    rc = runner.run_pair(SimpleNamespace(reconnect_seconds=31), root, trees,
                                         {"base": "abc", "card": "def"}, {"world_snapshot_id": "one-snapshot"})
                report = runner.read_json(root / "report.json")
                self.assertEqual(report["comparable"], matched)
                self.assertEqual(report["passed"], passed)
                self.assertEqual(rc, int(not passed))
