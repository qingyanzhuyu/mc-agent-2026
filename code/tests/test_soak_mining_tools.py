"""INC-001 local-target: lost/switched tools must stop or recover before mining stone.

Tool changes here are explicit fault injections, not Minecraft physics simulation.
The captured incident lost its full-durability wooden pick after the first soil dig.
"""
import unittest

from mcagent.client import ApiError
from mcagent.loop import reset_world_memo
from mcagent.runtime import Replan
from mcagent.skills import make
from mcagent.skills.base import _COOLDOWN
from mcagent.skills.mining import MiningToolUnavailable, mine_step
from mcagent.skills.testing import drive
from tests.test_loop_soak import RichGridWorld


class ToolChangeWorld(RichGridWorld):
    def __init__(self, *, blocks=None, items=None, after_equip=None, after_dig=None):
        super().__init__(
            blocks=blocks or {(2, 64, 0): "stone", (3, 64, 0): "stone"},
            items=items or {"wooden_pickaxe": 1, "oak_log": 1},
        )
        self.after_equip = after_equip
        self.after_dig = after_dig
        self.dig_tools = []
        self.stone_drops = []
        self.held = "wooden_pickaxe"
        self.st["held"] = {"name": self.held}

    def inventory(self, timeout=10):
        inv = super().inventory(timeout=timeout)
        inv["held"] = {"name": self.held} if self.held else None
        return inv

    def equip(self, item, slot="hand", *, stop_on=None):
        super().equip(item, slot, stop_on=stop_on)
        self.held = item
        if self.after_equip:
            self.after_equip(self)
        return {"held": {"name": item}}

    def dig(self, pos, collect=True, *, stop_on=None, tool=None):
        if tool is not None:
            self.held = tool
        self.dig_tools.append(self.held)
        result = super().dig(pos, collect=collect, stop_on=stop_on)
        result["tool"] = self.held or "hand"
        if self.after_dig:
            self.after_dig(self, result)
        if result.get("dug") == "stone" and not collect and not result.get("warning"):
            self.stone_drops.append({"id": len(self.stone_drops) + 1, "item": "cobblestonex1",
                                     "pos": [p + 0.5 for p in pos]})
        elif result.get("dug") == "stone" and collect:
            self.items["cobblestone"] += len(self.stone_drops)
            self.stone_drops.clear()
        return result

    def get_entities(self, radius=32, types=None):
        return {"entities": self.stone_drops[:] if types == ["item"] else []}

    def move_to(self, x=None, z=None, y=None, entity_id=None, rng=1, pos=None, timeout=None, *, stop_on=None):
        if entity_id is not None:
            drop = next(row for row in self.stone_drops if row["id"] == entity_id)
            self.stone_drops.remove(drop)
            self.items["cobblestone"] = self.items.get("cobblestone", 0) + 1
            return {"pos": list(self.st["pos"])}
        return super().move_to(x, z, y, entity_id, rng, pos, timeout, stop_on=stop_on)


def lose_pick(world):
    world.items.pop("wooden_pickaxe", None)
    world.held = "oak_log"


class MiningToolsTests(unittest.TestCase):
    def setUp(self):
        reset_world_memo()
        _COOLDOWN.clear()

    def tearDown(self):
        reset_world_memo()
        _COOLDOWN.clear()

    def test_stair_iron_pick_break_does_not_trigger_stone_replacement(self):
        def break_iron(world, _receipt):
            world.items.pop("iron_pickaxe")
            world.held = None

        world = ToolChangeWorld(
            blocks={(1, 65, 0): "stone", (1, 64, 0): "stone", (1, 62, 0): "stone",
                    (0, 63, 0): "stone", (0, 64, 1): "crafting_table"},
            items={"iron_pickaxe": 1, "cobblestone": 3, "stick": 2},
            after_dig=break_iron,
        )
        ex, state = world.session()
        with self.assertRaises(MiningToolUnavailable):
            drive(mine_step(ex, state, (1, 63, 0), plug_caves=False, spare_pick_reserved=()), ex)
        self.assertEqual(world.dig_tools, ["iron_pickaxe"])
        self.assertEqual(world.blocks[(1, 64, 0)], "stone")
        self.assertFalse(any(op == "craft" for op, _ in world.calls))

    def test_tool_lost_after_soil_dig_stops_before_next_stair_action(self):
        world = ToolChangeWorld(
            blocks={(1, 63, 0): "dirt", (1, 62, 0): "dirt", (2, 62, 0): "stone"},
            after_dig=lambda w, r: lose_pick(w),
        )
        ex, state = world.session()
        with self.assertRaisesRegex(Replan, "背包已无镐"):
            drive(make("mine_stone", {"count": 2}), ex, state)
        self.assertEqual(ex.acts, ["dig"])
        self.assertEqual(world.blocks[(2, 62, 0)], "stone")

    def test_tool_lost_after_initial_equip_is_not_used_for_surface_stone(self):
        world = ToolChangeWorld(after_equip=lose_pick)
        world.held = None
        world.st["held"] = None
        ex, state = world.session()
        with self.assertRaisesRegex(Replan, "背包已无镐"):
            drive(make("mine_stone"), ex, state)
        self.assertEqual(ex.acts, ["equip"])
        self.assertEqual(world.dig_tools, [])

    def test_initial_equip_must_survive_inventory_read_before_stair_dig(self):
        # ep-0001: equip acknowledges the wooden pick, but status still has an
        # empty hand. Use soil support to exercise the equipment gate alone.
        for lose_from_bag, reason in ((True, "背包已无镐"), (False, "手持未确认")):
            with self.subTest(lose_from_bag=lose_from_bag):
                def reject_equip(world):
                    if lose_from_bag:
                        world.items.pop("wooden_pickaxe")
                    world.held = None

                world = ToolChangeWorld(
                    blocks={(1, 63, 0): "dirt", (1, 62, 0): "dirt", (2, 62, 0): "stone"},
                    after_equip=reject_equip,
                )
                world.held = None
                world.st["held"] = None
                ex, state = world.session()
                with self.assertRaisesRegex(Replan, reason):
                    drive(make("mine_stone", {"count": 1}), ex, state)
                self.assertEqual(ex.acts, ["equip"])
                self.assertEqual(world.blocks[(1, 63, 0)], "dirt")

    def test_confirmed_inventory_hand_allows_mining_when_status_hand_is_null(self):
        world = ToolChangeWorld()
        world.held = None
        world.st["held"] = None
        ex, state = world.session()
        drive(make("mine_stone", {"count": 1}), ex, state)
        self.assertEqual(ex.acts, ["equip", "dig"])
        self.assertEqual(world.dig_tools, ["wooden_pickaxe"])
        self.assertEqual(state.count("cobblestone"), 1)

    def test_last_pick_breaks_after_stone_and_stale_status_cannot_authorize_next_dig(self):
        world = ToolChangeWorld(after_dig=lambda w, r: lose_pick(w))
        ex, state = world.session()
        with self.assertRaisesRegex(Replan, "背包已无镐"):
            drive(make("mine_stone", {"count": 2}), ex, state)
        self.assertEqual(ex.acts, ["dig", "move_to"])  # Pick up the first drop, never cut again.
        self.assertEqual(state.st["held"]["name"], "wooden_pickaxe")
        self.assertEqual(state.count("cobblestone"), 1)

    def test_stone_pick_is_named_even_when_gateway_would_choose_iron(self):
        class AutoPickWorld(ToolChangeWorld):
            def dig(self, pos, collect=True, *, stop_on=None, tool=None):
                return super().dig(pos, collect=collect, stop_on=stop_on, tool=tool or "iron_pickaxe")

        world = AutoPickWorld(items={"iron_pickaxe": 1, "copper_pickaxe": 1, "stone_pickaxe": 1})
        world.held = "copper_pickaxe"
        world.st["held"] = {"name": world.held}
        ex, state = world.session()
        drive(make("mine_stone", {"count": 1}), ex, state)
        self.assertEqual(world.dig_tools, ["stone_pickaxe"])
        self.assertEqual(state.count("cobblestone"), 1)

    def test_backup_pick_is_equipped_when_first_pick_disappears(self):
        world = ToolChangeWorld(
            items={"wooden_pickaxe": 1, "stone_pickaxe": 1},
            after_dig=lambda w, r: (w.items.pop("stone_pickaxe", None), setattr(w, "held", "oak_log")),
        )
        world.held = "stone_pickaxe"
        world.st["held"] = {"name": "stone_pickaxe"}
        ex, state = world.session()
        steps = drive(make("mine_stone", {"count": 2}), ex, state)
        self.assertEqual([s["op"] for s in steps], ["dig", "move_to", "equip", "dig"])
        self.assertEqual(steps[1]["reason"], "batch_pickup")
        self.assertEqual(world.dig_tools, ["stone_pickaxe", "wooden_pickaxe"])
        self.assertEqual(state.count("cobblestone"), 2)

    def test_inventory_held_switch_overrides_stale_status(self):
        world = ToolChangeWorld(after_dig=lambda w, r: setattr(w, "held", "oak_log"))
        ex, state = world.session()
        steps = drive(make("mine_stone", {"count": 2}), ex, state)
        self.assertEqual([s["op"] for s in steps], ["dig", "move_to", "equip", "dig"])
        self.assertEqual(world.dig_tools, ["wooden_pickaxe", "wooden_pickaxe"])

    def test_equip_acknowledgment_without_confirmed_held_pick_stops(self):
        world = ToolChangeWorld(after_equip=lambda w: setattr(w, "held", "oak_log"))
        world.held = "oak_log"
        ex, state = world.session()
        with self.assertRaisesRegex(Replan, "手持未确认"):
            drive(make("mine_stone"), ex, state)
        self.assertEqual(ex.acts, ["equip"])
        self.assertEqual(world.dig_tools, [])

    def test_server_warning_is_yielded_and_stops_repeated_attempts(self):
        def warn(world, result):
            result["warning"] = "injected unsuitable harvest tool"

        world = ToolChangeWorld(after_dig=warn)
        ex, state = world.session()
        skill = make("mine_stone", {"count": 2})
        with self.assertRaisesRegex(Replan, "工具告警"):
            drive(skill, ex, state)
        self.assertEqual(ex.acts, ["dig"])
        self.assertIn("warning", skill.last["result"])

    def test_failed_surface_move_yields_before_another_candidate(self):
        class FailedMoveWorld(ToolChangeWorld):
            def move_to(self, *args, **kwargs):
                if kwargs["pos"] == [5, 64, 0]:
                    self.calls.append(("move_to", kwargs))
                    raise ApiError("path_not_found", "injected navigation failure")
                result = super().move_to(*args, **kwargs)
                # 成功靠近矿旁，不把稀疏替身放进即将挖的支撑列。
                self.st["pos"][0] -= 1.0
                return {**result, "pos": list(self.st["pos"])}

        world = FailedMoveWorld(blocks={(5, 64, 0): "stone", (6, 64, 0): "stone", (9, 64, 0): "stone"})
        ex, state = world.session()
        steps = drive(make("mine_stone", {"count": 1}), ex, state)
        self.assertEqual(ex.acts, ["move_to", "move_to", "dig"])
        self.assertEqual(steps[0]["error_code"], "path_not_found")
        self.assertEqual(steps[1]["pos"], [9, 64, 0])
        self.assertEqual(world.blocks[(6, 64, 0)], "stone")

    def test_failed_surface_dig_yields_before_another_candidate(self):
        class FailedDigWorld(ToolChangeWorld):
            def dig(self, pos, **kwargs):
                if pos == [2, 64, 0]:
                    self.calls.append(("dig", {"pos": pos}))
                    raise ApiError("unreachable", "injected dig failure")
                return super().dig(pos, **kwargs)

        world = FailedDigWorld()
        ex, state = world.session()
        steps = drive(make("mine_stone", {"count": 1}), ex, state)
        self.assertEqual(ex.acts, ["dig", "dig"])
        self.assertEqual(steps[0]["error_code"], "unreachable")

    def test_failed_stair_move_yields_before_digging_alternate_stair(self):
        class FailedStairWorld(ToolChangeWorld):
            def move_to(self, *args, **kwargs):
                if kwargs["pos"] == [1.5, 63.0, 0.5]:
                    self.calls.append(("move_to", kwargs))
                    raise ApiError("path_not_found", "injected stair navigation failure")
                return super().move_to(*args, **kwargs)

        world = FailedStairWorld(blocks={
            (1, 63, 0): "dirt", (1, 62, 0): "dirt",
            (2, 61, 0): "stone",
            (0, 63, 1): "dirt", (0, 62, 1): "dirt",
            (0, 61, 2): "stone",
        })
        ex, state = world.session()
        steps = drive(make("mine_stone", {"count": 1}), ex, state)
        self.assertEqual(ex.acts, ["dig", "move_to", "dig", "move_to", "dig"])
        self.assertEqual(steps[1]["error_code"], "path_not_found")
        self.assertEqual(steps[2]["pos"], [0, 63, 1])
        self.assertEqual(world.blocks[(2, 61, 0)], "stone")

        # A fresh dispatch from the same approach must not try the failed east landing again.
        world.st["pos"] = [0.5, 64, 0.5]
        world.blocks[(0, 61, 2)] = "stone"
        before = len(world.calls)
        drive(make("mine_stone", {"count": 1}), ex, state)
        self.assertEqual(
            [args["pos"] for op, args in world.calls[before:] if op == "move_to"],
            [[0.5, 63, 1.5]],
        )


if __name__ == "__main__":
    unittest.main()
