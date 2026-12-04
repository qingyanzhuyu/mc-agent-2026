from contextlib import contextmanager
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from mcagent.client import ApiError
from mcagent.runtime import EnvBlocked
from mcagent.skills import t2_overworld
from mcagent.skills.recipes import RECIPES, has_craft_materials
from mcagent.skills.t2_overworld import HarvestHoneyAndWax
from mcagent.skills.testing import drive
from mcagent.skills.world_memo import memo_for
from test_stage2_overworld import OverworldTestWorld, _flat_floor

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


class FullHoneyWorld(OverworldTestWorld):
    def inventory(self, timeout=10):
        inv = super().inventory(timeout)
        inv["items"] = [
            {"name": name, "count": min(64, qty - offset), "slot": slot}
            for slot, (name, qty, offset) in enumerate(
                (name, qty, offset) for name, qty in self.items.items() for offset in range(0, qty, 64)
            )
        ]
        inv["empty_slots"] = 36 - len(inv["items"])
        return inv

    def craft(self, item, count=1, *, stop_on=None):
        if item == "oak_planks" and not self.items.get(item) and self.inventory()["empty_slots"] == 0:
            raise ApiError("inventory_full", "no room in the inventory for oak_planks",
                           {"gained": 0, "empty_slots": 0})
        return super().craft(item, count, stop_on=stop_on)

    def drop(self, item, count=1, *, stop_on=None):
        self.calls.append(("drop", {"item": item, "count": count}))
        self.items[item] -= count
        return {"dropped": item, "count": count}


class HoneySkillTests(unittest.TestCase):
    def test_honey_recipes_match_vanilla_batch_and_ingredients(self):
        logs = {"oak_log": 1, "birch_wood": 1, "stripped_warped_stem": 1}
        for item, stock, output in (
            ("campfire", {**logs, "stick": 3, "coal": 1}, 1),
            ("campfire", {**logs, "stick": 3, "charcoal": 1}, 1),
            ("glass_bottle", {"glass": 3}, 3),
            ("copper_block", {"copper_ingot": 9}, 1),
        ):
            with self.subTest(item=item, stock=stock):
                self.assertTrue(has_craft_materials(item, stock))
                self.assertTrue(RECIPES[item].requires_table)
                self.assertEqual(RECIPES[item].output, output)
                for ingredient, count in stock.items():
                    self.assertFalse(has_craft_materials(item, stock | {ingredient: count - 1}))

    def test_fresh_honey_level_resolves_partial_scan_hit(self):
        nest = (2, 66, 0)
        world = OverworldTestWorld(blocks={nest: "bee_nest"}, honey_levels={nest: "5"})
        ex, state = world.session()
        scan = {"blocks": [{"name": "bee_nest", "pos": list(nest)}]}
        with patch.object(t2_overworld, "scan_blocks", return_value=scan):
            with self.assertRaises(StopIteration) as result:
                next(HarvestHoneyAndWax()._find_full_nest(ex, state, 32))
        self.assertEqual(result.exception.value, nest)

    def test_honey_level_refresh_is_bounded_to_three_nearest_nests(self):
        nests = [(x, 66, 0) for x in range(2, 6)]
        world = OverworldTestWorld(blocks=dict.fromkeys(nests, "beehive"),
                                   honey_levels=dict(zip(nests, (0, 1, 4, 5))))
        ex, state = world.session()
        scan = {"blocks": [{"name": "beehive", "pos": list(pos)} for pos in reversed(nests)]}
        with (patch.object(t2_overworld, "scan_blocks", return_value=scan),
              patch.object(world, "get_block", wraps=world.get_block) as read_block):
            with self.assertRaisesRegex(EnvBlocked, "蜜量未知"):
                next(HarvestHoneyAndWax()._find_full_nest(ex, state, 32))
        self.assertEqual([tuple(call.args[0]) for call in read_block.call_args_list], nests[:3])

    def test_unripe_nest_is_skipped_until_its_own_cooldown_expires(self):
        nest = (2, 66, 0)
        world = OverworldTestWorld(blocks=_flat_floor() | {nest: "bee_nest"},
                                   items={"campfire": 1, "glass_bottle": 1}, honey_levels={nest: 0})
        ex, state = world.session()
        memo = memo_for(state)
        now = 1000.0
        with patch.object(memo, "_clock", new=lambda: now):
            with self.assertRaises(EnvBlocked):
                drive(HarvestHoneyAndWax(), ex, state)
            self.assertTrue(memo.is_blocked(nest, dimension="overworld", category="bee_nest",
                                            error_code="unripe_nest"))

            world.honey_levels[nest] = 5
            now += 119.0
            with self.assertRaises(EnvBlocked):
                drive(HarvestHoneyAndWax(), ex, state)
            self.assertEqual(state.count("honey_bottle"), 0)

            now += 1.0
            drive(HarvestHoneyAndWax(), ex, state)
            self.assertEqual(state.count("honey_bottle"), 1)

    def test_unripe_nest_patrols_to_another_nest_or_biome_and_harvests(self):
        near, cooled, full = (2, 66, 0), (-24, 64, 0), (42, 66, 0)
        for kind in ("bee_nest", "flower_forest", "meadow"):
            with self.subTest(kind=kind):
                world = OverworldTestWorld(
                    blocks=_flat_floor(x0=-28, x1=46) | {near: "bee_nest", full: "beehive"},
                    items={"campfire": 1, "glass_bottle": 1}, honey_levels={near: 4, full: "5"},
                )
                ex, state = world.session()
                memo = memo_for(state)
                memo.record_landmark("bee_nest", cooled)
                memo.mark_unreachable(cooled, category="bee_nest", error_code="unripe_nest", cooldown_s=120.0)
                memo.record_landmark(kind, full if kind == "bee_nest" else (40, 64, 0))

                drive(HarvestHoneyAndWax(radius=20), ex, state)

                first_move = next(args["pos"] for op, args in world.calls if op == "move_to")
                self.assertGreater(first_move[0], 0)
                self.assertEqual([tuple(args["pos"]) for op, args in world.calls
                                  if op == "interact" and args["item"] == "glass_bottle"], [full])
                self.assertEqual(state.count("honey_bottle"), 1)

    def test_wax_on_crafts_shears_and_copper_and_scrapes_if_carrying_an_axe(self):
        nest, fire = (2, 66, 0), (2, 64, 0)
        for has_axe in (False, True):
            with self.subTest(has_axe=has_axe):
                blocks = _flat_floor() | {nest: "bee_nest", (-2, 64, 0): "crafting_table"}
                items = {"iron_ingot": 2, "copper_ingot": 9, "oak_log": 3, "stick": 3, "coal": 1}
                if has_axe:
                    items["iron_axe"] = 1
                world = OverworldTestWorld(blocks=blocks, items=items, honey_levels={nest: 5},
                                           scan_honey_levels={})
                ex, state = world.session()
                skill = HarvestHoneyAndWax(mode="wax_on")
                self.assertTrue(skill.can_start(state))
                drive(skill, ex, state)

                ops = [(op, args["item"], args.get("pos")) for op, args in world.calls
                       if op in ("craft", "place", "interact")]
                copper = next(pos for op, item, pos in ops if (op, item) == ("place", "copper_block"))
                expected = [
                    ("craft", "shears", None), ("craft", "campfire", None),
                    ("place", "campfire", list(fire)), ("interact", "shears", list(nest)),
                    ("craft", "copper_block", None), ("place", "copper_block", copper),
                    ("interact", "honeycomb", copper),
                ]
                if has_axe:
                    expected.append(("interact", "iron_axe", copper))
                self.assertEqual(ops, expected)
                self.assertEqual(world.blocks[tuple(copper)], "copper_block" if has_axe else "waxed_copper_block")
                self.assertEqual(state.count("honeycomb"), 2)

    def test_wax_on_clears_room_for_campfire_planks_before_crafting(self):
        nest = (2, 66, 0)
        blocks = _flat_floor() | {nest: "bee_nest", (-2, 64, 0): "crafting_table"}
        items = {"shears": 1, "copper_ingot": 9, "stick": 2, "coal": 2, "acacia_planks": 1,
                 "oak_log": 3, "birch_log": 1, "cobblestone": 382, "moss_block": 23 * 64}
        world = FullHoneyWorld(blocks=blocks, items=items, honey_levels={nest: 5})
        ex, state = world.session()

        drive(HarvestHoneyAndWax(mode="wax_on"), ex, state)

        ops = [(op, args["item"]) for op, args in world.calls if op in ("drop", "craft")]
        self.assertEqual(ops[:4],
                         [("drop", "cobblestone"), ("craft", "oak_planks"), ("craft", "stick"), ("craft", "campfire")])
        self.assertIn("waxed_copper_block", world.blocks.values())

    def test_honey_crafts_three_bottles_and_places_campfire_before_harvest(self):
        nest, fire = (2, 66, 0), (2, 64, 0)
        blocks = _flat_floor() | {nest: "beehive", (-2, 64, 0): "crafting_table"}
        items = {"glass": 3, "oak_log": 3, "stick": 3, "charcoal": 1}
        world = OverworldTestWorld(blocks=blocks, items=items, honey_levels={nest: "5"})
        ex, state = world.session()
        drive(HarvestHoneyAndWax(mode="honey"), ex, state)
        self.assertEqual((state.count("glass_bottle"), state.count("honey_bottle")), (2, 1))
        self.assertEqual([(op, args["item"], args["pos"]) for op, args in world.calls
                          if op in ("place", "interact")],
                         [("place", "campfire", list(fire)), ("interact", "glass_bottle", list(nest))])
