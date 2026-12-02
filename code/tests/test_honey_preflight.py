from contextlib import contextmanager
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

TOOLS = Path(__file__).resolve().parents[2] / "tools" / "test-island"
sys.path.insert(0, str(TOOLS))
try:
    import honey_preflight as preflight
    from rcon_ctl import build_scene_commands, honey_kit, honey_layout
finally:
    sys.path.remove(str(TOOLS))


ORIGIN = (128, 72, -128)
PLAYER = "honey_bot"
LAYOUT = honey_layout(ORIGIN)
NEST = list(LAYOUT["nest"])
FIRE = list(LAYOUT["fire"])
FURNACE = {"pos": list(LAYOUT["furnace"])}


def status():
    return {"username": PLAYER, "ready": True, "gamemode": "survival", "health": 20, "food": 20,
            "on_ground": True, "time_of_day": 1000, "raining": False, "dimension": "overworld",
            "pos": [128.5, 72, -127.5]}


def inventory(**counts):
    return {"items": [{"slot": i, "name": item, "count": count} for i, (item, count) in enumerate(counts.items())]}


def hive(level):
    return {"name": "bee_nest", "pos": NEST, "properties": {"honey_level": level}}


class FixtureTest(unittest.TestCase):
    def test_unripe_treatment_changes_only_the_nest(self):
        full = build_scene_commands("honey_full", PLAYER, *ORIGIN)
        unripe = build_scene_commands("honey_unripe", PLAYER, *ORIGIN)
        self.assertEqual([line.replace("honey_level=5", "honey_level=0") for line in full], unripe)
        self.assertEqual(sum("honey_level=5" in line for line in full), 1)
        for item in ("glass", "glass_bottle", "campfire", "honeycomb"):
            self.assertFalse(any(f"give {PLAYER} minecraft:{item} " in line for line in full))
        wax = build_scene_commands("honey_wax_full", PLAYER, *ORIGIN)
        for item in ("shears", "copper_block", "iron_axe"):
            self.assertTrue(any(f"give {PLAYER} minecraft:{item} " in line for line in wax))
        self.assertFalse(any(f"give {PLAYER} minecraft:honeycomb " in line for line in wax))

    def test_pair_comparison_ignores_only_treatment(self):
        common = {"status": status(), "inventory": inventory(coal=2), "advancements": []}
        full = {**common, "nest": hive(5)}
        unripe = {**common, "nest": hive("0")}
        preflight.check_pair_start(full, unripe)
        unripe["inventory"] = inventory(coal=2, glass_bottle=1)
        with self.assertRaisesRegex(ValueError, "inventory"):
            preflight.check_pair_start(full, unripe)

    def test_rejects_nonlocal_endpoint_before_running_hook(self):
        with patch.object(preflight.subprocess, "run") as run:
            for api in ("https://apiin.nmo.net.cn/api/v1", "http://127.0.0.1@other.test/api/v1",
                        "http://127.0.0.1:8787/api/v1?x=1"):
                with self.subTest(api=api), self.assertRaisesRegex(ValueError, "local-target"):
                    preflight.run_pair(None, None, None, None, None, PLAYER, ORIGIN, api, 180, output=None)
            run.assert_not_called()

    def test_restore_and_treat_only_unripe_then_run_wax_from_its_own_archive(self):
        levels, campaign_starts, restores = [], [], []
        level = 5

        def restore(args, **kwargs):
            nonlocal level
            restores.append(Path(args[1]).name)
            level = 5

        def set_block(command):
            nonlocal level
            self.assertIn("honey_level=0", command)
            level = 0

        @contextmanager
        def session(url, player):
            def observe(path, body=None):
                scene = "honey_wax_full" if restores[-1] == "wax" else "honey_full"
                return {"status": status(), "inventory": inventory(**honey_kit(scene)),
                        "advancements": {"ready": True, "advancements": []}, "get_block": hive(level),
                        "find_blocks": {"blocks": [hive(level)]}}[path]
            yield observe, {"token": "test"}

        def campaign(workspace, project, run_dir, scene, seconds, env, token, snapshot_id):
            levels.append(level)
            campaign_starts.append(json.loads((run_dir / "prepared.json").read_text(encoding="utf-8")))

        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as tmp:
            root = Path(tmp)
            honey, wax = root / "honey", root / "wax"
            honey.write_bytes(b"honey archive")
            wax.write_bytes(b"wax archive")
            with (patch.dict(preflight.os.environ, {"RCON_HOST": "127.0.0.1", "RCON_PASS": "test"}),
                  patch.object(preflight.subprocess, "run", side_effect=restore),
                  patch.object(preflight, "_session", session),
                  patch.object(preflight, "RconClient") as rcon,
                  patch.object(preflight, "verify_honey_scene", return_value={"nest": "verified"}),
                  patch.object(preflight, "_campaign", side_effect=campaign),
                  patch.object(preflight, "_summarize", return_value={"result": "fail", "git": "same"})):
                rcon.return_value.__enter__.return_value.command.side_effect = set_block
                report = preflight.run_pair(root, root, honey, wax, root / "restore", PLAYER, ORIGIN,
                                            "http://127.0.0.1:8787/api/v1", 180, output=root / "pair")
            self.assertFalse(json.loads(report.read_text(encoding="utf-8"))["pair_pass"])
        self.assertEqual(restores, ["honey", "honey", "wax"])
        self.assertEqual(levels, [5, 0, 5])
        full, unripe, wax_start = campaign_starts
        for field in ("world_snapshot_id", "player_snapshot_id"):
            self.assertEqual(full[field], unripe[field])
            self.assertNotEqual(full[field], wax_start[field])


class EvidenceTest(unittest.TestCase):
    def evidence(self, scene, calls, *, timeline=(), stop="max_seconds_reached"):
        rows = [{"seq": i, "t": 100 + i, "thread": "main", "path": path, "body": body,
                 "ok": ok, "result" if ok else "error": result}
                for i, (path, body, ok, result) in enumerate(calls, 1)]
        return preflight.collect_evidence(scene, LAYOUT, rows, timeline, 100, 0,
                                          {"stop_reason": stop, "deaths": 0})

    def test_unobserved_empty_arm_is_not_a_pass_and_failed_move_is_activity(self):
        seen = ("get_block", {"pos": NEST}, True, hive(0))
        self.assertEqual(self.evidence("honey_unripe", [])["result"], "not_observed")
        self.assertEqual(self.evidence("honey_unripe", [seen])["result"], "pass")
        move = ("move_to", dict(zip("xyz", NEST)), False, {"code": "stalled", "message": "original"})
        report = self.evidence("honey_unripe", [seen, move])
        self.assertEqual(report["result"], "fail")
        self.assertEqual(report["hive_actions"][0]["error"]["message"], "original")

    def test_find_blocks_summary_does_not_confirm_the_honey_level(self):
        summary = ("find_blocks", {"radius": 16}, True, {"blocks": {"bee_nest": {"count": 1, "nearest": NEST}}})
        self.assertEqual(self.evidence("honey_unripe", [summary])["result"], "not_observed")
        states = ("find_blocks", {"types": ["bee_nest"]}, True, {"blocks": [hive(0)]})
        self.assertEqual(self.evidence("honey_unripe", [summary, states])["result"], "pass")

    def test_reports_ordered_bottle_smoke_and_advancement_evidence(self):
        calls = [
            ("window/act", {"target": FURNACE, "ops": [{"op": "put", "to": "input", "item": "sand"}]}, True, {}),
            ("window/view", {"target": FURNACE}, True, {"sections": {"output": [{"name": "glass", "count": 3}]}}),
            ("craft", {"item": "glass_bottle"}, True, {}),
            ("inventory", None, True, inventory(glass_bottle=3)),
            ("place", {"pos": FIRE, "item": "campfire"}, True, {}),
            *( ("get_block", {"pos": list(pos)}, True, {"name": "air"}) for pos in LAYOUT["smoke_gap"] ),
            ("get_block", {"pos": FIRE}, True, {"name": "campfire", "properties": {"lit": True}}),
            ("interact", {"pos": NEST, "item": "glass_bottle"}, True, {"changed": True}),
            ("inventory", None, True, inventory(glass_bottle=2, honey_bottle=1)),
            ("advancements", None, True, {"ready": True, "advancements": [
                {"id": "minecraft:husbandry/safely_harvest_honey", "status": "completed"}]}),
        ]
        report = self.evidence("honey_full", calls, stop="goal_reached")
        self.assertEqual(report["result"], "pass")
        self.assertTrue(report["glass_bottle_in_bag"])
        self.assertTrue(report["smoke_column"])
        self.assertTrue(report["advancements"]["safely_harvest_honey"])
        without_lit = [call for call in calls if call[2] is not True or call[3].get("name") != "campfire"]
        self.assertEqual(self.evidence("honey_full", without_lit)["result"], "fail")

    def test_wax_off_must_be_on_same_copper_and_must_follow_honeycomb_pickup(self):
        pos = [128, 72, -127]
        calls = [
            ("interact", {"pos": NEST, "item": "shears"}, True, {}),
            ("inventory", None, True, inventory(honeycomb=3)),
            ("interact", {"pos": pos, "item": "honeycomb"}, True, {"after": {"name": "waxed_copper_block"}}),
            ("interact", {"pos": pos, "item": "iron_axe"}, True, {"after": {"name": "copper_block"}}),
            ("advancements", None, True, {"ready": True, "advancements": [
                {"id": f"minecraft:husbandry/{goal}", "status": "completed"} for goal in ("wax_on", "wax_off")]}),
        ]
        self.assertEqual(self.evidence("honey_wax_full", calls)["result"], "pass")
        calls[3][1]["pos"] = [127, 72, -128]
        self.assertEqual(self.evidence("honey_wax_full", calls)["result"], "fail")

    def test_goal_miss_preserves_unedited_reason(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as tmp:
            root = Path(tmp)
            (root / "incidents").mkdir()
            detail = {"summary": "原始阻塞理由", "last_replan": {"error_msg": "原始失败"}}
            (root / "incidents" / "INC-001-goal_miss-test.json").write_text(
                json.dumps({"goal_id": "safely_harvest_honey", "detail": detail}), encoding="utf-8")
            self.assertEqual(preflight.goal_misses(root, ("safely_harvest_honey",)),
                             {"safely_harvest_honey": detail})
