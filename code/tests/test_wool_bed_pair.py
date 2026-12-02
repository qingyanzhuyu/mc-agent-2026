import json
import os
import sys
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

_TOOLS = Path(__file__).resolve().parents[2] / "tools" / "test-island"
with patch.object(sys, "path", [str(_TOOLS), *sys.path]):
    import rcon_ctl as rcon
    import wool_bed_pair as pair


class WoolBedFixtureTests(unittest.TestCase):
    def test_opportunity_is_the_only_difference_between_scenes(self):
        args = ("wool_bot", 20, 64, -20)
        wool = rcon.build_scene_commands(rcon.WOOL_SCENE, *args)
        barren = rcon.build_scene_commands(rcon.NO_WOOL_SCENE, *args)
        summons = [line for line in wool if " run summon minecraft:sheep " in line]
        self.assertEqual(len(summons), 3)
        self.assertEqual([line for line in wool if line not in summons], barren)
        self.assertTrue(all("Age:0,Color:0b,Sheared:0b" in line and "NoAI" not in line for line in summons))
        self.assertEqual(wool[-2:], ["execute in minecraft:overworld run time set 8000",
                                    "gamerule minecraft:advance_time true"])
        staged = rcon.build_scene_commands(rcon.WOOL_SCENE, *args, stage=True)
        self.assertNotIn("gamerule minecraft:advance_time true", staged)
        self.assertEqual(sum("NoAI:1b" in line for line in staged), 3)

    def test_setup_rejects_remote_rcon_before_opening_socket(self):
        with patch.object(rcon, "RconClient") as connect, patch("sys.stderr"), self.assertRaises(SystemExit):
            rcon.main(["--host", "apiin.nmo.net.cn", "scene", rcon.WOOL_SCENE,
                       "--exclusive", "--player", "wool_bot"])
        connect.assert_not_called()

    def test_pair_rejects_official_endpoints_before_restore(self):
        for host in ("apiin.nmo.net.cn", "mc-api.windywindie.top", "127.0.0.1@example.org"):
            with self.subTest(host=host), patch.object(pair.subprocess, "run") as restore:
                with self.assertRaises(ValueError):
                    pair.run_pair(rcon.WOOL_SCENE, None, None, None, None, None, None,
                                  "wool_bot", (0, 64, 0), f"http://{host}/api/v1")
                restore.assert_not_called()

    def test_wrong_adult_flock_cannot_pass_read_only_rcon_checks(self):
        def command(cmd):
            if cmd.startswith("gamerule"):
                name = cmd.split(":")[-1]
                return "Rule is currently set to: " + rcon.WOOL_RULES.get(name, "false")
            if cmd.endswith("query day"):
                return "The time is 0"
            if cmd.endswith("query daytime"):
                return "The time is 8000"
            if "if entity @a" in cmd:
                return "Test passed, count: 1"
            if "Age:0" in cmd:
                return "Test passed, count: 2"
            return "Test passed, count: 3"

        with self.assertRaisesRegex(rcon.RconError, "羊群不符"):
            rcon.verify_wool_archive(command, rcon.WOOL_SCENE, "wool_bot", (0, 64, 0))


class WoolBedEvidenceTests(unittest.TestCase):
    @staticmethod
    def fixture():
        status = {"username": "wool_bot", "pos": [0.5, 64, 0.5], "ready": True, "health": 20,
                  "food": 20, "gamemode": "survival", "dimension": "overworld", "on_ground": True,
                  "raining": False, "thundering": False, "time_of_day": 8000}
        items = [{"name": name, "count": count, "slot": i + 36}
                 for i, (name, count) in enumerate(rcon.WOOL_KIT.items())]
        adv = {"ready": True, "advancements": [{"id": id_, "status": "completed"}
                                              for id_ in rcon.WOOL_PREREQS]}
        flock = [{"name": "sheep", "id": i + 4, "pos": [dx + 0.5, 64, dz + 0.5], "dist": 9}
                 for i, (dx, dz) in enumerate(rcon.WOOL_FLOCK)]
        return status, {"items": items}, adv, {"entities": flock}

    def test_staging_rejects_wrong_opportunity_and_stale_progress(self):
        status, inv, adv, entities = self.fixture()
        pair.check_staged(rcon.WOOL_SCENE, "wool_bot", (0, 64, 0), status, inv, adv, entities)
        with self.assertRaisesRegex(ValueError, "flock"):
            pair.check_staged(rcon.NO_WOOL_SCENE, "wool_bot", (0, 64, 0), status, inv, adv, entities)
        adv["advancements"].append({"id": pair.SLEEP_ADV, "status": "completed"})
        with self.assertRaisesRegex(ValueError, "advancements"):
            pair.check_staged(rcon.WOOL_SCENE, "wool_bot", (0, 64, 0), status, inv, adv, entities)

    def test_replay_counts_verified_wool_and_bed_and_clips_unfinished_shelter_at_dawn(self):
        status, inv, adv, entities = self.fixture()
        start = {"event": "run_start", "t": 1000, "source": "local-target", "world_snapshot_id": "snap",
                 "git": {"commit": "abcdeff", "dirty": False}, "pos": status["pos"],
                 "meta": {"mode": "campaign", "strategy": "rule", "use_llm": False, "bot_user": "wool_bot",
                          "base": "http://127.0.0.1/api/v1"}}
        timeline = [start,
                    dict(event="skill_start", elapsed_s=9, skill="gather_food", args={"for_wool": True}),
                    dict(event="step", elapsed_s=10, skill="gather_food", op="wool_pickup", record={"gained": 1}),
                    dict(event="step", elapsed_s=11, skill="gather_food", op="move_to",
                         record={"reason": "wool_mine_return"}),
                    dict(event="skill_start", elapsed_s=13, skill="night_shelter", args={}),
                    dict(event="run_end", elapsed_s=27, stop_reason="keyboard_interrupt", goals_reached={})]

        def row(t, path, result, body=None, ok=True):
            return {"t": 1000 + t, "thread": "main", "path": path, "body": body,
                    "ok": ok, "result": result, "error": {"code": "no_window"} if not ok else {}}

        mixed = [{"name": name, "slot": i, "count": count}
                 for i, (name, count) in enumerate((("white_wool", 2), ("black_wool", 1)))]
        tape = [row(-1, "status", dict(status, time_of_day=8020)), row(-0.5, "inventory", inv),
                row(2, "get_entities", entities, {"types": ["sheep", "hostile"]}),
                row(3, "get_entities", entities, {"types": ["wandering_trader", "villager", "sheep"]}),
                row(4, "inventory", {"items": mixed}),
                row(5, "inventory", {"items": [{"name": "white_wool", "count": 3, "slot": 1}]}),
                row(6, "craft", {}, {"item": "white_bed"}, ok=False),
                row(7, "craft", {"crafted": "white_bed", "gained": 1}, {"item": "white_bed"}),
                row(25, "advancements", {"ready": True, "advancements": [
                    {"id": pair.SLEEP_ADV, "status": "completed", "completed_at": 1018000}]}),
                row(26, "inventory", {"items": [{"name": "white_wool", "count": 5, "slot": 1}]})]
        prepared = pair.check_staged(rcon.WOOL_SCENE, "wool_bot", (0, 64, 0), status, inv, adv, entities)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, rows in (("timeline", timeline), ("http_tape", tape), ("progress_curve", [{"elapsed_s": 8}])):
                (root / (name + ".jsonl")).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
            observed = pair.summarize_arm(root, prepared, "snap", "abcdeff123", start["meta"]["base"], 1020)
            self.assertEqual(observed["first_roadside_sheep"]["elapsed_s"], 3)
            self.assertEqual(observed["scan_wool"][0]["elapsed_s"], 2)
            self.assertEqual(observed["first_same_color_three"], {"elapsed_s": 5, "item": "white_wool", "count": 3})
            self.assertEqual(observed["peak_wool_by_color"], {"white_wool": 3, "black_wool": 1})
            self.assertEqual(observed["first_bed_craft"]["elapsed_s"], 7)
            self.assertEqual(observed["sleep_progress"]["completed_elapsed_s"], 18)
            self.assertEqual(observed["night_shelter_s"], 15)
            self.assertEqual(len(observed["dedicated_hunt"]), 1)
            self.assertEqual(len(observed["wool_returns"]), 1)
            self.assertEqual(len(observed["wool_pickup"]), 1)

    def test_mismatched_first_ready_tick_rejects_pair(self):
        base = {"ready_tick": 8020}
        pair.check_pair_start(base, {"ready_tick": 8050})
        with self.assertRaisesRegex(ValueError, "daytime"):
            pair.check_pair_start(base, {"ready_tick": 8130})

    def test_second_restore_with_different_kit_slots_never_starts_or_publishes(self):
        status, inv, adv, flock = self.fixture()
        first = pair.check_staged(rcon.WOOL_SCENE, "wool_bot", (0, 64, 0), status, inv, adv, flock)
        inv["items"][0] = {**inv["items"][0], "slot": 12}
        second = pair.check_staged(rcon.WOOL_SCENE, "wool_bot", (0, 64, 0), status, inv, adv, flock)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            snap = root / "world.tar"
            snap.write_bytes(b"fixture archive")
            with (
                patch.dict(os.environ, {"RCON_HOST": "127.0.0.1", "RCON_PASS": "test", "MCAGENT_CARD_HITS": ""}),
                patch.object(pair, "_verify_workspace", side_effect=["abc000", "def111"]),
                patch.object(pair.subprocess, "run") as restore,
                patch.object(pair, "_stage_from_bridge", side_effect=[nullcontext(first), nullcontext(second)]),
                patch.object(pair, "RconClient"),
                patch.object(pair, "verify_wool_archive"),
                patch.object(pair, "release_wool_archive"),
                patch.object(pair, "_campaign", return_value=1020) as launch,
                patch.object(pair, "summarize_arm", return_value={"staged": first, "sleep_progress": {"t": 1}}),
                self.assertRaisesRegex(ValueError, "differs between arms"),
            ):
                pair.run_pair(rcon.WOOL_SCENE, root / "base", root / "card", snap, root / "restore", root / "out",
                              root / "project", "wool_bot", (0, 64, 0), "http://127.0.0.1/api/v1")
            self.assertEqual([call.args[0][1] for call in restore.call_args_list], [str(snap), str(snap)])
            launch.assert_called_once()
            self.assertEqual(list((root / "out").rglob("report.json")), [])
