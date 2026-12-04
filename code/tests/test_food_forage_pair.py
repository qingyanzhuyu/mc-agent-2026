"""Offline tests of forage pickup, local shortage fixtures and paired evidence."""
import importlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from mcagent.skills.food_forage import collect_visible_drops, forage_move
from mcagent.skills.testing import GridWorld, drive


TOOLS = Path(__file__).resolve().parents[2] / "tools" / "test-island"
sys.path.insert(0, str(TOOLS))
try:
    pair = importlib.import_module("food_forage_pair")
    scene = importlib.import_module("food_forage_scene")
    rcon = importlib.import_module("rcon_ctl")
finally:
    sys.path.remove(str(TOOLS))

PLAYER = "forage_bot"
ORIGIN = (128, 70, -128)
API = "http://127.0.0.1:8787/api/v1"
SNAP = "fixture-sha256-" + "a" * 64


def bag(**counts):
    return {"items": [{"name": item, "count": count, "slot": i}
                      for i, (item, count) in enumerate(counts.items(), 9)], "armor": {}}


class FoodPickupTest(unittest.TestCase):
    def test_custom_approach_waits_for_pickup_within_remaining_deadline(self):
        drop = [1.5, 64.0, 0.5]
        world = GridWorld(blocks={(1, 63, 0): "stone"})
        ex, state = world.session()
        entity = {"id": 1, "type": "item", "name": "item", "item": "applex1", "pos": drop}

        def approach(pos):
            return (yield from forage_move(ex, pos, rng=0, timeout=0.25, reason="food_pickup"))

        def pickup_ready(delay):
            self.assertEqual(delay, 0.25)
            self.assertEqual(world.st["pos"], drop)
            self.assertEqual(state.count("apple"), 0)
            world.items["apple"] = 1

        with (patch.object(world, "get_entities", return_value={"entities": [entity]}, create=True),
              patch("mcagent.skills.food_forage.monotonic", return_value=10.0),
              patch("mcagent.skills.food_forage.sleep", side_effect=pickup_ready)):
            drive(collect_visible_drops(ex, state, {"apple"}, deadline=10.25,
                                        radius=2, max_targets=1, approach=approach), ex)

        self.assertEqual(state.count("apple"), 1)


class FoodSceneTest(unittest.TestCase):
    def test_land_sources_are_isolated_and_deep_control_has_roof(self):
        commands = rcon.build_scene_commands("food_carrot", PLAYER, *ORIGIN)
        self.assertEqual(sum("carrots[age=7]" in cmd for cmd in commands), 6)
        self.assertFalse(any("kelp" in cmd or "bread" in cmd or cmd.startswith("summon") for cmd in commands))
        commands = rcon.build_scene_commands("food_kelp", PLAYER, *ORIGIN)
        self.assertIn("execute in minecraft:overworld run setblock 130 70 -128 minecraft:furnace[lit=false]", commands)
        self.assertGreaterEqual(sum("kelp[age=25]" in cmd for cmd in commands), 8)
        self.assertFalse(any("carrots" in cmd for cmd in commands))
        self.assertEqual(scene.SCENES["food_empty_mine"].expected_kit(), {"stone_sword": 1})
        self.assertIn("execute in minecraft:overworld run fill 125 61 -131 131 64 -125 minecraft:stone",
                      rcon.build_scene_commands("food_empty_mine", PLAYER, *ORIGIN))

    def test_rcon_witness_rejects_missing_mature_crop(self):
        def reply(cmd):
            if cmd == "tick query":
                return "The game is running normally"
            if cmd.startswith("gamerule"):
                return f"rule is currently set to: {scene.RULES[cmd.split(':')[-1]]}"
            return "Test failed" if "carrots[age=7]" in cmd else "The time is 1000"

        with self.assertRaisesRegex(ValueError, "terrain"):
            scene.verify_scene(reply, "food_carrot", PLAYER, ORIGIN)


class FoodPairTest(unittest.TestCase):
    def argv(self, root, snapshot):
        return ["--scene", "food_carrot", "--project", str(root), "--base", str(root / "base"),
                "--card", str(root / "card"), "--snapshot", str(snapshot), "--restore-hook", str(root / "restore"),
                "--player", PLAYER, "--origin", *map(str, ORIGIN), "--output", str(root / "food-pairs")]

    def test_official_api_rejected_before_any_restore(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(pair, "run_process") as run:
            root = Path(directory)
            with self.assertRaisesRegex(ValueError, "loopback"):
                pair.run_pair(pair.parser().parse_args(self.argv(root, root / "snapshot") + [
                    "--api-base", "https://apiin.nmo.net.cn/api/v1"]))
            run.assert_not_called()

    def test_restores_same_archive_and_starts_ordinary_campaign_twice(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            snapshot = root / "snapshot"
            snapshot.write_bytes(b"fixture archive")
            argv = self.argv(root, snapshot) + ["--api-base", API]
            args = pair.parser().parse_args(argv)
            args.restore_hook.touch(mode=0o700)
            for workspace in (args.base, args.card):
                entry = workspace / "code" / "mcagent" / "loop" / "__main__.py"
                entry.parent.mkdir(parents=True)
                entry.touch()
            calls = []

            def launch(cmd, *, cwd, **kwargs):
                calls.append((cmd, cwd))
                return 0

            with (patch.dict(pair.os.environ, {"RCON_PASS": "test", "RCON_HOST": "127.0.0.1"}),
                  patch.object(pair, "run_process", side_effect=launch), patch.object(pair, "verify_bridge"),
                  patch.object(pair, "RconClient"), patch.object(pair, "verify_scene", return_value={"food": 12}),
                  patch.object(pair, "read_arm", return_value={"start": {"food": 12}, "acceptance": "passed"})):
                report, code = pair.run_pair(args)
            with report.open(encoding="utf-8") as stream:
                result = json.load(stream)
            self.assertEqual((code, result["comparison"]), (0, "comparable"))
            for i, workspace in enumerate((args.base, args.card)):
                self.assertEqual(calls[2 * i][0], [str(args.restore_hook), str(snapshot), PLAYER])
                cmd, cwd = calls[2 * i + 1]
                self.assertEqual(cwd, workspace / "code")
                self.assertEqual(cmd[cmd.index("--mode") + 1], "campaign")
                self.assertEqual(cmd[cmd.index("--world-snapshot") + 1], result["world_snapshot_id"])
                self.assertNotIn("--skill", cmd)
                self.assertNotIn("--goal", cmd)


def attempt(start, end, *, skill="gather_food", args=None, reason="补粮", **outcome):
    return [
        {"event": "skill_start", "elapsed_s": start, "skill": skill, "source": "rule", "reason": reason,
         "args": {"cook": True, "hunt": True, "target_restore": 32} if args is None else args},
        {"event": "skill_end", "elapsed_s": end, "skill": skill, "outcome": "completed", **outcome},
    ]


class FoodEvidenceTest(unittest.TestCase):
    def read(self, name, activity, calls, *, wrong_food=None):
        spec = scene.SCENES[name]
        pos = list(scene.start_pos(name, ORIGIN))
        status = {"username": PLAYER, "pos": pos, "dimension": "overworld", "gamemode": "survival",
                  "ready": True, "alive": True, "on_ground": True, "health": 20, "food": spec.food,
                  "saturation": 0, "time_of_day": 1000, "is_day": True, "raining": False}
        if wrong_food is not None:
            status["food"] = wrong_food
        meta = {"mode": "campaign", "strategy": "rule", "min_verified": "offline", "bot_user": PLAYER,
                "base": API, "max_seconds": 120, "use_llm": False}
        rows = {
            "timeline": [{"event": "run_start", "t": 1000, "source": "local-target", "git": "b5501ee",
                          "world_snapshot_id": SNAP, "meta": meta, "pos": pos}, *activity,
                         {"event": "run_end", "elapsed_s": 122, "deaths": 0, "stop_reason": "max_seconds_reached"}],
            "progress_curve": [{"elapsed_s": 2, "goals_reached": [], "deaths": 0}, {"elapsed_s": 122}],
            "http_tape": [{"t": 1000 + t, "seq": i, "ms": 50, "path": path, "body": body,
                           "thread": "main", "ok": True, "result": result}
                          for i, (t, path, body, result) in enumerate([
                              (-0.2, "status", None, status), (-0.1, "inventory", None, bag(**spec.expected_kit())),
                              *calls,
                          ], 1)],
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for log, entries in rows.items():
                (root / f"{log}.jsonl").write_text("\n".join(map(json.dumps, entries)), encoding="utf-8")
            return pair.read_arm(root, name, SNAP, PLAYER, ORIGIN, API, 120)

    def test_wrong_hunger_after_campaign_connect_invalidates_start(self):
        with self.assertRaisesRegex(ValueError, "start status"):
            self.read("food_carrot", [], [], wrong_food=20)

    def test_dig_receipt_is_not_inventory(self):
        arm = self.read("food_carrot", attempt(3, 6), [
            (1.5, "dig", {"pos": [127, 70, -128], "collect": True}, {"dug": "carrots", "gained": {"carrot": 3}}),
            (1.7, "inventory", None, bag(stone_sword=1)),
        ])
        self.assertEqual(arm["stages"]["source"]["status"], "observed")
        self.assertEqual(arm["stages"]["inventory_gain"]["status"], "not_reached")
        self.assertEqual(arm["stages"]["reserve"]["status"], "skipped")

    def test_kelp_return_needs_later_lease_and_bag_delta(self):
        target = {"pos": list(scene.station_pos("food_kelp", ORIGIN))}
        ready = "熟食熔炉租约已就绪，回炉取回熟肉防遗弃"
        activity = attempt(3, 9) + attempt(16, 24, args={"hunt": False, "cook": True}, reason=ready)
        activity += attempt(25, 30, skill="eat_food", args={})
        for collected in (False, True):
            with self.subTest(collected=collected):
                arm = self.read("food_kelp", activity, [
                    (1.5, "dig", {"pos": [127, 69, -128]}, {"dug": "kelp", "gained": {"kelp": 9}}),
                    (1.7, "inventory", None, bag(stone_sword=1, coal=4, kelp=9)),
                    (3, "window/act", {"target": target, "ops": [{"op": "put", "item": "kelp", "to": "input", "count": 9}]},
                     {"window": "furnace", "sections": {"input": [{"name": "kelp", "count": 9}]}}),
                    (4, "inventory", None, bag(stone_sword=1, coal=2)),
                    (15, "window/act", {"target": target, "ops": [{"op": "take", "item": "dried_kelp", "from": "output"}]},
                     {"window": "furnace", "sections": {"output": []}}),
                    (16, "inventory", None, bag(stone_sword=1, coal=2, **({"dried_kelp": 9} if collected else {}))),
                    (24, "use_item", {"item": "dried_kelp"}, {"used": "dried_kelp", "food_before": 12, "food": 13}),
                ])
                self.assertEqual(arm["stages"]["furnace_load"]["status"], "observed")
                self.assertEqual(arm["stages"]["lease_pickup"]["status"], "observed" if collected else "not_reached")
                self.assertEqual(arm["acceptance"], "passed" if collected else "not_reached")

    def test_scan_while_still_under_roof_fails_negative_control(self):
        arm = self.read("food_empty_mine", attempt(3, 5), [
            (1.5, "find_blocks", {"types": ["hay_block", "sweet_berry_bush"]}, {"blocks": []}),
            (1.7, "inventory", None, bag(stone_sword=1)),
        ])
        self.assertEqual(arm["acceptance"], "failed")
        self.assertIn("underground_surface_food", arm["violations"][0])

    def test_missing_dispatch_is_not_a_negative_control_pass(self):
        arm = self.read("food_empty_surface", [], [(1.7, "inventory", None, bag(stone_sword=1))])
        self.assertEqual(arm["stages"]["dispatch"]["reason"], "no_dispatch")
        self.assertNotEqual(arm["acceptance"], "passed")
