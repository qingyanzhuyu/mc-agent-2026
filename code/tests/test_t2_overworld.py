import unittest
from types import SimpleNamespace
from unittest.mock import patch

from mcagent.client import ApiError
from mcagent.runtime import EnvBlocked, Replan
from mcagent.skills.t2_overworld import _ensure_campfire_under_nest, _smelt_copper_ingots
from mcagent.skills.testing import GridWorld, drive
from mcagent.skills.world_memo import memo_for

from test_copper_age_smelting import CopperFurnaceWorld, FURNACE


class WaxFurnaceWorld(CopperFurnaceWorld):
    def find_blocks(self, types=None, radius=16, limit=20, *, properties=None, mature=None):
        return super().find_blocks(types, radius, limit)

    def wax_clock(self):
        def advance(seconds):
            self.now += seconds

        return patch("mcagent.skills.t2_overworld.time", SimpleNamespace(sleep=advance))


class WaxCopperSmeltingTests(unittest.TestCase):
    def test_narrow_recess_smelt_reopens_once_and_reclaims_the_portable_furnace(self):
        blocks = {(x, y, z): "stone" for x in range(-1, 2) for y in range(63, 67)
                  for z in range(-1, 2) if (x, y, z) not in {(0, 64, 0), (0, 65, 0)}}
        world = WaxFurnaceWorld({"raw_copper": 3, "coal": 1, "furnace": 1, "stone_pickaxe": 1},
                                blocks=blocks, smelt_after=30)
        ex, state = world.session()
        original_view = world.window_view
        missed = []

        def window_view(target, **kwargs):
            if world.input_at is not None and world.now > world.input_at and not missed:
                missed.append(tuple(target["pos"]))
                raise ApiError("no_window")
            return original_view(target, **kwargs)

        with world.wax_clock(), patch.object(world, "window_view", side_effect=window_view):
            drive(_smelt_copper_ingots(ex, state, 3, 16), ex)

        placed, = [tuple(args["pos"]) for op, args in world.calls if op == "place"]
        self.assertEqual(missed, [placed])
        self.assertEqual([tuple(args["pos"]) for op, args in world.calls if op == "dig"], [placed, placed])
        self.assertEqual(set(blocks) - set(world.blocks), {placed})
        self.assertEqual(state.count("copper_ingot"), 3)
        self.assertEqual(state.count("furnace"), 1)
        self.assertNotIn(placed, memo_for(state).stations("furnace"))
        self.assertEqual(world.ops, [("put", "raw_copper", placed), ("put", "coal", placed),
                                     ("take", "copper_ingot", placed)])

    def test_existing_furnace_poll_reopens_at_most_once_and_only_if_still_present(self):
        for disappears in (False, True):
            with self.subTest(disappears=disappears):
                world = WaxFurnaceWorld({"raw_copper": 1, "coal": 1}, smelt_after=10)
                ex, state = world.session()
                original_view = world.window_view
                failed_views = []

                def window_view(target, **kwargs):
                    if world.input_at is not None and world.now > world.input_at:
                        failed_views.append(tuple(target["pos"]))
                        if disappears:
                            del world.blocks[FURNACE]
                        raise ApiError("no_window")
                    return original_view(target, **kwargs)

                with world.wax_clock(), patch.object(world, "window_view", side_effect=window_view):
                    with self.assertRaisesRegex(Replan, "no_window"):
                        drive(_smelt_copper_ingots(ex, state, 1, 16), ex)

                self.assertEqual(failed_views, [FURNACE] * (1 if disappears else 2))
                self.assertEqual(world.ops, [("put", "raw_copper", FURNACE), ("put", "coal", FURNACE)])
                self.assertFalse(any(op in ("place", "dig") for op, _ in world.calls))


class NestCampfireWorld(GridWorld):
    campfire_lit = True

    def get_block(self, pos):
        block = super().get_block(pos)
        if block["name"] == "campfire":
            block["properties"] = {"lit": self.campfire_lit}
        return block


class NestCampfirePlatformTests(unittest.TestCase):
    nest = (0, 75, 0)
    fire = (0, 70, 0)
    pad = (0, 69, 0)
    leaf = (0, 73, 0)

    def setUp(self):
        protection = patch("mcagent.loop.starter_skills.PROTECTED_ZONES", [])
        protection.start()
        self.addCleanup(protection.stop)

    def test_suspended_nest_uses_only_the_blocks_needed_to_reach_its_column(self):
        for anchor_x, items, pads in (
            (1, {"cobblestone": 1}, [("cobblestone", self.pad)]),
            (2, {"cobblestone": 1, "oak_planks": 1},
             [("cobblestone", (1, 69, 0)), ("oak_planks", self.pad)]),
        ):
            with self.subTest(anchor_x=anchor_x):
                anchor = (anchor_x, 69, 0)
                # The one-block case starts across the fire cell's edge even
                # though the player's feet are in the neighboring block.
                start_x = 1.15 if anchor_x == 1 else 2.5
                world = NestCampfireWorld(
                    pos=(start_x, 70.0, 0.5),
                    blocks={self.nest: "bee_nest", self.leaf: "oak_leaves", anchor: "stone"},
                    items={"campfire": 1, **items},
                )
                ex, state = world.session()

                with patch("mcagent.skills.t2_overworld.card_hit") as hit:
                    drive(_ensure_campfire_under_nest(ex, state, self.nest), ex)

                self.assertEqual(
                    [(args["item"], tuple(args["pos"])) for op, args in world.calls if op == "place"],
                    [*pads, ("campfire", self.fire)],
                )
                if anchor_x == 1:
                    self.assertIn("move_to", ex.acts)
                self.assertEqual(world.get_block(self.fire), {"name": "campfire", "properties": {"lit": True}})
                self.assertEqual(world.blocks[anchor], "stone")
                self.assertTrue(all((0, y, 0) not in world.blocks for y in range(71, 75)))
                self.assertTrue(all(world.items[item] == 0 for item in items))
                self.assertIn("C-1184", [call.args[0] for call in hit.call_args_list])

    def test_unsafe_or_unaffordable_platform_still_cools_without_editing(self):
        for anchor_x, anchor, items, protected in (
            (3, "stone", {"cobblestone": 2}, False),  # Outside the two-block budget.
            (1, "stone_slab", {"cobblestone": 2}, False),
            (1, "lava", {"cobblestone": 2}, False),
            (2, "stone", {"cobblestone": 1}, False),
            (1, "stone", {"cobblestone": 2}, True),
        ):
            with self.subTest(anchor_x=anchor_x, anchor=anchor, items=items, protected=protected):
                world = NestCampfireWorld(
                    pos=(3.5, 70.0, 0.5),
                    blocks={self.nest: "bee_nest", (3, 69, 0): "stone", (anchor_x, 69, 0): anchor},
                    items={"campfire": 1, **items},
                )
                ex, state = world.session()

                with patch("mcagent.skills.t2_overworld.is_protected_cell",
                           side_effect=lambda pos: protected and pos == self.pad):
                    with self.assertRaises(EnvBlocked) as blocked:
                        drive(_ensure_campfire_under_nest(ex, state, self.nest), ex)

                self.assertEqual(blocked.exception.wake_on, "cooldown")
                self.assertTrue(memo_for(state).is_region_blocked("nest_campfire:overworld", self.nest))
                self.assertFalse(any(op in ("place", "dig") for op, _ in world.calls))

    def test_rechecks_support_and_smoke_before_placing_fire(self):
        for support_lost in (True, False):
            with self.subTest(support_lost=support_lost):
                world = NestCampfireWorld(
                    pos=(1.5, 70.0, 0.5),
                    blocks={self.nest: "bee_nest", (1, 69, 0): "stone"},
                    items={"campfire": 1, "cobblestone": 1},
                )
                ex, state = world.session()

                def change_after_pad_placement():
                    for step in _ensure_campfire_under_nest(ex, state, self.nest):
                        yield step
                        if step.get("op") == "place" and tuple(step["pos"]) == self.pad:
                            if support_lost:
                                del world.blocks[self.pad]
                                world.invalidate_block_cache(self.pad)
                            else:
                                world.blocks[self.leaf] = "stone"
                                world.invalidate_block_cache(self.leaf)

                with self.assertRaises(EnvBlocked):
                    drive(change_after_pad_placement(), ex)

                self.assertEqual([args["item"] for op, args in world.calls if op == "place"], ["cobblestone"])
                self.assertEqual(world.items["campfire"], 1)

    def test_unlit_fire_does_not_complete_platform(self):
        world = NestCampfireWorld(
            pos=(1.5, 70.0, 0.5),
            blocks={self.nest: "bee_nest", (1, 69, 0): "stone"},
            items={"campfire": 1, "cobblestone": 1},
        )
        world.campfire_lit = False
        ex, state = world.session()

        with patch("mcagent.skills.t2_overworld.card_hit") as hit:
            with self.assertRaisesRegex(EnvBlocked, "未确认营火点燃"):
                drive(_ensure_campfire_under_nest(ex, state, self.nest), ex)

        self.assertEqual(world.blocks[self.fire], "campfire")
        self.assertNotIn("C-1184", [call.args[0] for call in hit.call_args_list])
