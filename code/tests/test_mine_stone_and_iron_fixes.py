"""Offline regressions for surface and stair mining at riverbanks, on wet ground and under canopies."""
from contextlib import closing
from itertools import islice
import unittest
from unittest.mock import patch

from mcagent.client import ApiError
from mcagent.loop.starter_skills import MineStone, StoneSiteBlocked, reset_world_memo
from mcagent.runtime import EnvBlocked, Replan
from mcagent.skills.iron import SmeltIron, _exhausted_shafts_for, _iron_route_cooling
from mcagent.skills.mine_return import return_to_surface_from_mine
from mcagent.skills.mine_shaft import shaft_entry_cooling
from mcagent.skills.mining import mine_step
from mcagent.skills.sightline import block_cell
from mcagent.skills.testing import GridWorld, drive
from mcagent.skills.voxel_cache import voxel_cache_for
from mcagent.skills.world_memo import memo_for
from tests.test_iron import ProspectingWorld
from tests.test_loop_soak import MineStoneGridWorld, RichGridWorld
from tests.test_starter_skills import StoneWorld


class _Riverbank(GridWorld):
    def __init__(self, *, flood_after=None, flooded_cell=None, wet_flag=None):
        super().__init__(blocks={(1, 62, 0): "bedrock", (1, 63, 0): "gravel", (1, 65, 0): "gravel"},
                         items={"stone_pickaxe": 1})
        self.st["held"] = {"name": "stone_pickaxe"}
        self.waterlogged = {}
        self.flood_after = flood_after
        self.flooded_cell = flooded_cell
        self.wet_flag = wet_flag

    def find_blocks(self, **kwargs):
        return {"blocks": []}

    def get_block(self, pos):
        if tuple(pos) in self.waterlogged:
            return {"name": "oak_stairs", "properties": {"waterlogged": self.waterlogged[tuple(pos)]}}
        return super().get_block(pos)

    def dig(self, pos, collect=True, *, stop_on=None):
        result = super().dig(pos, collect=collect, stop_on=stop_on)
        if tuple(pos) == self.flood_after:
            if self.flooded_cell is not None:
                self.blocks[self.flooded_cell] = "water"
            if self.wet_flag:
                self.st[self.wet_flag] = True
        return result

    def move_to(self, *args, **kwargs):
        result = super().move_to(*args, **kwargs)
        if self.flood_after is None and self.wet_flag:
            self.st[self.wet_flag] = True
        return result

    def cuts_and_steps(self):
        return [(op, tuple(args["pos"])) for op, args in self.calls if op in {"dig", "move_to"}]


class MineStoneRiverbankTests(unittest.TestCase):
    def setUp(self):
        reset_world_memo()
        self.addCleanup(reset_world_memo)

    def test_shallow_stone_preserves_the_dirt_berm_in_its_line_of_sight(self):
        berm = (-25598, 60, 15390)
        behind_berm = (-25598, 60, 15391)
        dry_stone = (-25598, 60, 15384)
        for wet in (False, True):
            with self.subTest(wet=wet):
                world = RichGridWorld(pos=(-25597.5, 59, 15388.5), blocks={
                    berm: "dirt", behind_berm: "stone", dry_stone: "stone",
                    (-25599, 60, 15390): "water" if wet else "air",
                }, items={"stone_pickaxe": 1})
                world.st["held"] = {"name": "stone_pickaxe"}
                ex, state = world.session()

                with patch.object(world, "move_to", side_effect=ApiError("path_not_found", "no detour")):
                    drive(MineStone(count=1), ex, state)

                digs = [tuple(args["pos"]) for op, args in world.calls if op == "dig"]
                self.assertEqual(digs, [dry_stone] if wet else [berm, behind_berm])
                self.assertEqual(state.count("cobblestone"), 1)

    def test_shallow_stone_skips_the_closest_stone_if_it_borders_fluid(self):
        berm = (-25598, 60, 15390)
        dry_stone = (-25598, 60, 15385)
        for cell, fluid in (
            ((-25599, 60, 15390), "water"),
            ((-25598, 59, 15390), "flowing_water"),
            ((-25598, 61, 15390), "lava"),
            ((-25597, 61, 15390), "flowing_water"),
            ((-25598, 62, 15391), "water"),
        ):
            with self.subTest(cell=cell, fluid=fluid):
                world = RichGridWorld(pos=(-25597.5, 59, 15388.5), blocks={
                    berm: "stone", dry_stone: "stone", cell: fluid,
                }, items={"stone_pickaxe": 1})
                world.st["held"] = {"name": "stone_pickaxe"}
                ex, state = world.session()

                drive(MineStone(count=1), ex, state)

                digs = [tuple(args["pos"]) for op, args in world.calls if op == "dig"]
                self.assertEqual(digs, [dry_stone])
                self.assertEqual(state.count("cobblestone"), 1)

    def test_stone_batch_cannot_extend_into_a_wet_berm(self):
        first, berm, dry_stone = (1, 62, 0), (2, 62, 0), (-2, 62, 0)
        world = RichGridWorld(pos=(0.5, 61, 0.5), blocks={
            first: "stone", berm: "stone", dry_stone: "stone", (3, 62, 0): "water",
        }, items={"stone_pickaxe": 1})
        world.st["held"] = {"name": "stone_pickaxe", "durability": [32, 131]}
        ex, state = world.session()

        drive(MineStone(count=2), ex, state)

        digs = [tuple(args["pos"]) for op, args in world.calls if op == "dig"]
        self.assertEqual(digs, [first, dry_stone])
        self.assertEqual(state.count("cobblestone"), 2)

    def test_river_next_to_middle_cut_blocks_start_of_stair(self):
        world = _Riverbank()
        world.blocks[1, 64, -1] = "water"
        ex, state = world.session()

        self.assertFalse(MineStone._safe_stair_column(ex, 1, 63, 0, voxel_cache_for(state), "overworld"))
        with self.assertRaises(Replan):
            drive(MineStone(count=1), ex, state)
        self.assertEqual(world.cuts_and_steps(), [])

    def test_column_checks_waterlogging_but_excludes_previous_stair_column(self):
        for value in (True, "true"):
            for wet_cell in ((1, 64, 0), (2, 63, 0), (1, 65, 1)):
                with self.subTest(value=value, wet_cell=wet_cell):
                    world = _Riverbank()
                    world.waterlogged[wet_cell] = value
                    world.waterlogged[0, 64, 0] = True
                    ex, state = world.session()
                    vc = voxel_cache_for(state)
                    self.assertFalse(MineStone._safe_stair_column(
                        ex, 1, 63, 0, vc, "overworld", prev_cell=(0, 64, 0),
                    ))
                    del world.waterlogged[wet_cell]
                    self.assertTrue(MineStone._safe_stair_column(
                        ex, 1, 63, 0, vc, "overworld", prev_cell=(0, 64, 0), force=True,
                    ))

    def test_side_water_revealed_after_first_cut_stops_further_digging(self):
        first = (1, 65, 0)
        world = _Riverbank(flood_after=first, flooded_cell=(1, 64, 1))
        ex, state = world.session()

        with self.assertRaisesRegex(Replan, "阶梯.*流体"):
            drive(MineStone(count=1), ex, state)
        self.assertEqual(world.cuts_and_steps(), [("dig", first)])

    def test_side_water_after_unconfirmed_cut_stops_recovery_move(self):
        first = (1, 65, 0)
        world = _Riverbank()
        world.blocks[0, 63, 1] = "bedrock"  # A dry recovery stance would otherwise be available.
        ex, state = world.session()

        def unconfirmed(pos, **kwargs):
            world.calls.append(("dig", {"pos": pos}))
            world.blocks[1, 64, 1] = "water"
            raise ApiError("dig_unconfirmed", "block still exists")

        with patch.object(world, "dig", side_effect=unconfirmed):
            with self.assertRaisesRegex(Replan, "阶梯.*流体"):
                drive(MineStone(count=1), ex, state)
        self.assertEqual(world.cuts_and_steps(), [("dig", first)])

    def test_water_after_last_cut_stops_step_into_column(self):
        first, last = (1, 65, 0), (1, 63, 0)
        world = _Riverbank(flood_after=last, flooded_cell=last)
        ex, state = world.session()

        with self.assertRaisesRegex(Replan, "阶梯.*流体"):
            drive(MineStone(count=1), ex, state)
        self.assertEqual(world.cuts_and_steps(), [("dig", first), ("dig", last)])

    def test_wet_status_stops_digging_or_saving_the_landing_as_a_shaft(self):
        first, last = (1, 65, 0), (1, 63, 0)
        for flag in ("in_water", "submerged"):
            for flooded_after in (first, None):
                with self.subTest(flag=flag, flooded_after=flooded_after):
                    world = _Riverbank(flood_after=flooded_after, wet_flag=flag)
                    ex, state = world.session()

                    with self.assertRaisesRegex(Replan, "采石.*入水"):
                        drive(MineStone(count=1), ex, state)
                    actions = [("dig", first)]
                    if flooded_after is None:
                        actions += [("dig", last), ("move_to", (1.5, 63.0, 0.5))]
                    self.assertEqual(world.cuts_and_steps(), actions)
                    self.assertIsNone(memo_for(state).get_mine_shaft(dimension="overworld"))


class MineStoneSurfaceStanceTests(unittest.TestCase):
    def setUp(self):
        reset_world_memo()
        self.addCleanup(reset_world_memo)

    def test_wet_or_airborne_start_does_not_approach_or_dig_exposed_stone(self):
        near, far = (1, 65, 0), (6, 64, 0)
        for status in ({"in_water": True}, {"submerged": True}, {"in_lava": True},
                       {"in_vehicle": {"id": 1, "name": "boat"}}, {}):
            for target in (near, far):
                with self.subTest(status=status, target=target):
                    world = MineStoneGridWorld({target: "stone"})
                    world.st.update(status, on_ground=False)
                    ex, state = world.session()

                    with (
                        patch("mcagent.skills.field.time"),
                        patch.object(world, "status", wraps=world.status) as status_read,
                        self.assertRaises(EnvBlocked),
                    ):
                        drive(MineStone(count=1), ex, state)
                    if status:
                        status_read.assert_called_once()
                    self.assertEqual(ex.acts, [])
                    self.assertEqual(world.blocks[target], "stone")

    def test_stone_started_after_dry_downstep_waits_for_landing(self):
        target = (1, 65, 0)
        for wet_landing in (False, True):
            with self.subTest(wet_landing=wet_landing):
                world = MineStoneGridWorld({target: "stone"})
                world.st["pos"] = [0.5, 65.0, -0.5]
                ex, state = world.session()
                ex.move_to(pos=[0.5, 64.0, 0.5])
                world.st.update(pos=[0.5, 64.9, 0.5], on_ground=False, in_water=False)

                def land(_delay):
                    world.st.update(pos=[0.5, 64.0, 0.5], on_ground=True, in_water=wet_landing)

                with patch("mcagent.skills.field.time.sleep", side_effect=land):
                    if wet_landing:
                        with self.assertRaises(EnvBlocked):
                            drive(MineStone(count=1), ex, state)
                        self.assertEqual(ex.acts, ["move_to"])
                        self.assertEqual(world.blocks[target], "stone")
                    else:
                        drive(MineStone(count=1), ex, state)
                        self.assertEqual(ex.acts, ["move_to", "dig"])
                        self.assertEqual(state.count("cobblestone"), 1)

    def test_dry_downstep_settles_after_approach_and_mines_stone(self):
        target = (6, 64, 0)
        world = MineStoneGridWorld({target: "stone"})
        ex, state = world.session()
        skill = MineStone(count=1)
        self.assertFalse(skill.step(ex, state))
        self.assertEqual(ex.acts, ["move_to"])
        world.st.update(pos=[4.5, 63.9, 0.5], in_water=False, submerged=False, on_ground=False)
        frames = iter((63.9, 63.5, 63.0))
        read_status = world.status

        def status(timeout=10):
            if (y := next(frames, None)) is not None:
                world.st.update(pos=[4.5, y, 0.5], on_ground=y == 63.0)
            return read_status(timeout=timeout)

        with (
            patch.object(world, "status", side_effect=status),
            patch("mcagent.loop.starter_skills.time") as clock,
        ):
            clock.monotonic.return_value = 0.0
            drive(skill, ex, state)
        self.assertEqual(ex.acts, ["move_to", "dig"])
        self.assertEqual(state.count("cobblestone"), 1)

    def test_wet_or_airborne_approach_result_does_not_dig(self):
        target = (6, 64, 0)
        for status in ({"in_water": True}, {"submerged": True}, {"on_ground": False}):
            with self.subTest(status=status):
                world = MineStoneGridWorld({target: "stone"})
                ex, state = world.session()
                skill = MineStone(count=1)
                self.assertFalse(skill.step(ex, state))
                self.assertEqual(ex.acts, ["move_to"])
                # Even a successful approach can end in water or before landing.
                world.st.update(pos=[4.5, 64.0, 0.5], **status)

                with patch("mcagent.loop.starter_skills.time") as clock:
                    clock.monotonic.return_value = 0.0

                    def advance(delay):
                        clock.monotonic.return_value += delay

                    clock.sleep.side_effect = advance
                    with self.assertRaises(EnvBlocked):
                        drive(skill, ex, state)
                    if status.get("on_ground") is False:
                        self.assertGreater(clock.monotonic.return_value, 0)
                        self.assertLessEqual(clock.monotonic.return_value, 0.6)
                    else:
                        clock.sleep.assert_not_called()
                self.assertEqual(ex.acts, ["move_to"])
                self.assertEqual(world.blocks[target], "stone")

    def test_safety_intent_during_landing_wait_stops_surface_mining(self):
        target = (6, 64, 0)
        world = MineStoneGridWorld({target: "stone"})
        ex, state = world.session()
        skill = MineStone(count=1)
        self.assertFalse(skill.step(ex, state))
        self.assertEqual(ex.acts, ["move_to"])
        world.st.update(pos=[4.5, 63.9, 0.5], on_ground=False)

        def land_with_hazard(_delay):
            world.st.update(pos=[4.5, 63.0, 0.5], on_ground=True)
            state.set_safety_intent({"severity": "urgent"})

        with patch("mcagent.loop.starter_skills.time") as clock:
            clock.monotonic.return_value = 0.0
            clock.sleep.side_effect = land_with_hazard
            with self.assertRaisesRegex(Replan, "抢占"):
                drive(skill, ex, state)
        self.assertEqual(ex.acts, ["move_to"])
        self.assertEqual(world.blocks[target], "stone")

    def test_flooding_without_displacement_stops_remaining_batch_cuts(self):
        first, second = (1, 65, 0), (2, 65, 0)
        world = MineStoneGridWorld({first: "stone", second: "stone"}, pick_uses={"stone_pickaxe": 25})
        ex, state = world.session()
        skill = MineStone(count=2)
        self.assertFalse(skill.step(ex, state))
        self.assertEqual(skill.last["pos"], list(first))
        world.st["in_water"] = True

        with self.assertRaises(EnvBlocked):
            drive(skill, ex, state)
        self.assertEqual(ex.acts, ["dig"])
        self.assertEqual(world.blocks[second], "stone")

    def test_unconfirmed_cut_does_not_retry_from_wet_recovery_stance(self):
        target = (3, 65, 0)
        world = MineStoneGridWorld({(0, 63, 0): "dirt", (1, 63, 0): "dirt", target: "stone"})
        ex, state = world.session()
        skill = MineStone(count=1)
        with patch.object(world, "dig", side_effect=ApiError("dig_unconfirmed", "block still exists")):
            self.assertFalse(skill.step(ex, state))
        self.assertFalse(skill.step(ex, state))
        self.assertEqual(ex.acts, ["dig", "move_to"])
        world.st["submerged"] = True

        with self.assertRaises(EnvBlocked):
            drive(skill, ex, state)
        self.assertEqual(ex.acts, ["dig", "move_to"])
        self.assertEqual(world.blocks[target], "stone")

    def test_unconfirmed_cut_retries_after_dry_recovery_move_lands(self):
        target = (3, 65, 0)
        world = MineStoneGridWorld({(0, 63, 0): "dirt", (1, 63, 0): "dirt", target: "stone"})
        ex, state = world.session()
        skill = MineStone(count=1)
        with patch.object(world, "dig", side_effect=ApiError("dig_unconfirmed", "block still exists")):
            self.assertFalse(skill.step(ex, state))
        with patch("mcagent.skills.nav.sleep"):
            self.assertFalse(skill.step(ex, state))
        self.assertEqual(ex.acts, ["dig", "move_to"])
        landing = world.st["pos"]
        world.st.update(pos=[landing[0], landing[1] + 0.4, landing[2]], on_ground=False)

        def land(_delay):
            world.st.update(pos=landing, on_ground=True)

        with patch("mcagent.skills.field.time.sleep", side_effect=land):
            drive(skill, ex, state)
        self.assertEqual(ex.acts, ["dig", "move_to", "dig"])
        self.assertEqual(state.count("cobblestone"), 1)

    def test_water_after_equipping_for_line_of_sight_cut_stops_the_cut(self):
        blocker, target = (1, 65, 0), (3, 65, 0)
        world = MineStoneGridWorld({blocker: "oak_log", target: "stone"})
        world.items["wooden_axe"] = 1
        ex, state = world.session()
        skill = MineStone(count=1)
        self.assertFalse(skill.step(ex, state))
        self.assertEqual(ex.acts, ["equip"])
        self.assertEqual(world.st["held"]["name"], "wooden_axe")
        world.st["in_water"] = True

        with self.assertRaises(EnvBlocked):
            drive(skill, ex, state)
        self.assertEqual(ex.acts, ["equip"])
        self.assertEqual(world.blocks[blocker], "oak_log")


class MineStoneDryDigdownTests(unittest.TestCase):
    def setUp(self):
        reset_world_memo()
        self.addCleanup(reset_world_memo)

    def test_low_canopy_is_reported_only_when_support_is_not_continuous(self):
        for cover in ("mangrove_leaves", "mangrove_roots"):
            for gap in ("water", "air", "mangrove_leaves", "dirt"):
                with self.subTest(cover=cover, gap=gap):
                    world = RichGridWorld(pos=(0.5, 72, 0.5), items={"wooden_pickaxe": 1}, blocks={
                        (0, 71, 0): cover, (0, 70, 0): "dirt", (0, 69, 0): gap, (0, 68, 0): "dirt",
                    })
                    world.st["held"] = {"name": "wooden_pickaxe"}
                    ex, state = world.session()

                    with self.assertRaises(StoneSiteBlocked) as caught:
                        drive(MineStone(count=1), ex, state)

                    self.assertEqual(caught.exception.canopy_cell, None if gap == "dirt" else (0, 72, 0))
                    self.assertEqual(ex.acts, [])

    def test_mud_height_opens_the_stair_one_block_below_feet(self):
        world = StoneWorld({(0, 62, 0): "mud", (1, 62, 0): "mud", (1, 61, 0): "dirt", (2, 60, 0): "stone"})
        world.st["pos"] = [0.5, 62.875, 0.5]
        ex, state = world.session()

        steps = drive(MineStone(count=1), ex, state)

        self.assertEqual([(s["op"], s["pos"]) for s in steps], [
            ("dig", [1, 62, 0]), ("move_to", [1.5, 62.0, 0.5]), ("dig", [2, 60, 0]),
        ])
        self.assertNotIn("mud", world.items)
        self.assertEqual(world.blocks[1, 61, 0], "dirt")
        self.assertEqual(state.count("cobblestone"), 1)

    def test_peeling_soil_does_not_equip_a_pick_over_the_current_tool(self):
        world = StoneWorld({})
        world.items["wooden_shovel"] = 1
        world.st["held"] = {"name": "wooden_shovel"}
        ex, state = world.session()
        skill = MineStone(count=1)

        for name in ("mud", "muddy_mangrove_roots", "clay", "rooted_dirt"):
            with self.subTest(name=name):
                self.assertEqual(drive(skill._prepare_stair_pickaxe(ex, state, name, [1, 63, 0]), ex), [])

    def test_shallow_side_stone_is_dug_without_moving_or_cutting_support(self):
        world = StoneWorld({(0, 62, 0): "mud", (0, 61, 0): "stone", (2, 61, 0): "stone"})
        world.st["pos"] = [0.5, 62.875, 0.5]
        ex, state = world.session()

        steps = drive(MineStone(count=1), ex, state)

        self.assertEqual([(s["op"], s["pos"]) for s in steps], [("dig", [2, 61, 0])])
        self.assertEqual(world.blocks[0, 61, 0], "stone")
        self.assertEqual(state.count("cobblestone"), 1)

    def _marsh(self):
        water = {(x, 62, z) for x, z in ((1, 0), (-1, 0), (0, 1), (0, -1))}
        # The flooded columns have solid floors: a floor-only preflight would accept them.
        blocks = {(x, 61, z): "dirt" for x, _, z in water}
        blocks.update(dict.fromkeys(water, "water"))
        blocks[0, 62, 0] = "mud"
        for x in range(6, 12):
            for z in range(-1, 2):
                for y in range(60, 65):
                    blocks[x, y, z] = "mud" if y >= 63 else "dirt"
        blocks[10, 61, 0] = "stone"
        world = StoneWorld(blocks)
        world.st["pos"] = [0.5, 62.875, 0.5]
        return world, water

    def test_moves_to_dry_high_ground_then_cuts_through_soil_to_stone(self):
        world, water = self._marsh()
        ex, state = world.session()

        steps = drive(MineStone(count=1), ex, state)

        self.assertEqual(world.moves[0], ((6.5, 65.0, 0.5), 12.0))
        self.assertEqual(steps[0]["op"], "move_to")
        cuts = [s for s in steps if s["op"] == "dig"]
        self.assertGreaterEqual(len({s["pos"][1] for s in cuts}), 4)
        self.assertTrue(all(s["pos"][0] >= 7 for s in cuts))
        self.assertEqual(cuts[-1]["pos"], [10, 61, 0])
        self.assertEqual(state.count("cobblestone"), 1)
        self.assertTrue(all(world.blocks[cell] == "water" for cell in water))

    def test_move_receipt_without_actual_landing_does_not_start_stair(self):
        world, _ = self._marsh()
        ex, state = world.session()

        with patch.object(world, "move_to", side_effect=lambda *args, **kw: {"pos": kw["pos"]}) as move:
            with self.assertRaises(StoneSiteBlocked):
                drive(MineStone(count=1), ex, state)

        destinations = {tuple(call.kwargs["pos"]) for call in move.call_args_list}
        self.assertEqual(len(destinations), 3)
        self.assertEqual(ex.acts, ["move_to"] * 3)

    def test_rejects_dry_landing_if_adjacent_stair_face_is_waterlogged(self):
        floor, side = (6, 63, 0), (7, 63, 1)
        world = StoneWorld({floor: "grass_block", (7, 62, 0): "dirt", side: "mangrove_roots"})
        original_get = world.get_block

        def get_block(pos):
            if tuple(pos) == side:
                return {"name": "mangrove_roots", "properties": {"waterlogged": "true"}}
            return original_get(pos)

        ex, state = world.session()
        with patch.object(world, "get_block", side_effect=get_block):
            with self.assertRaises(StoneSiteBlocked):
                drive(MineStone(count=1), ex, state)
        self.assertEqual(ex.acts, [])


class _FullStoneBagWorld(MineStoneGridWorld):
    def __init__(self, blocks, *, items, unscanned=()):
        super().__init__({(0, 63, 0): "dirt", **blocks}, pick_uses={"stone_pickaxe": 64}, unscanned=unscanned)
        self.items = {
            "stone_pickaxe": 1, **items,
            "iron_ingot": 64 * (35 - len(items)),
        }
        self.st.update(dimension="overworld", is_day=True, time_of_day=1000)

    def inventory(self, timeout=10):
        inv = super().inventory(timeout)
        stacks = [
            {**stack, "count": min(64, stack["count"] - offset)}
            for stack in inv["items"] for offset in range(0, stack["count"], 64)
        ]
        for slot, stack in enumerate(stacks):
            stack["slot"] = slot
        return {**inv, "items": stacks, "empty_slots": 36 - len(stacks)}

    def drop(self, item, count, *, stop_on=None):
        self.items[item] -= count
        return {"inventory": self.inventory()}

    def dig(self, pos, collect=True, *, stop_on=None):
        name = self.blocks[tuple(pos)]
        product = {"stone": "cobblestone", "deepslate": "cobbled_deepslate", "iron_ore": "raw_iron"}.get(name, name)
        room = self.inventory()["empty_slots"] > 0 or self.items.get(product, 0) % 64 > 0
        result = super().dig(pos, collect=collect and room, stop_on=stop_on)
        if name == "deepslate" and collect and room:
            self.items[name] -= 1
            self.items[product] = self.items.get(product, 0) + 1
        return result


class MineStonePickupSpaceTests(unittest.TestCase):
    def setUp(self):
        reset_world_memo()
        self.addCleanup(reset_world_memo)

    def test_full_bag_clears_whitelisted_junk_then_picks_up_stone(self):
        world = _FullStoneBagWorld({(1, 65, 0): "stone"}, items={"dirt": 64, "leaf_litter": 4})
        ex, state = world.session()
        self.assertEqual(state.inventory["empty_slots"], 0)

        steps = drive(MineStone(count=1), ex, state)

        self.assertEqual([step["op"] for step in steps], ["drop", "dig"])
        self.assertEqual(steps[0]["item"], "leaf_litter")
        self.assertEqual(state.count("cobblestone"), 1)
        self.assertEqual(state.count("dirt"), 64)

    def test_unmergeable_full_bag_blocks_without_breaking_stone(self):
        target = (1, 65, 0)
        for stack in ({}, {"cobblestone": 64}, {"raw_iron": 4}):
            with self.subTest(stack=stack):
                world = _FullStoneBagWorld({target: "stone"}, items=stack)
                ex, state = world.session()

                with self.assertRaises(EnvBlocked) as caught:
                    drive(MineStone(count=1), ex, state)

                self.assertEqual(caught.exception.missing_predicate, "stone_pickup_space")
                self.assertEqual(caught.exception.wake_on, "inventory_changed")
                self.assertEqual(world.blocks[target], "stone")
                self.assertEqual(ex.acts, [])

    def test_full_bag_with_one_merge_left_does_not_cut_a_second_block(self):
        first, second = (1, 65, 0), (2, 65, 0)
        world = _FullStoneBagWorld({first: "stone", second: "stone"}, items={"cobblestone": 63})
        ex, state = world.session()

        with self.assertRaises(EnvBlocked):
            drive(MineStone(count=2), ex, state)

        self.assertEqual(state.count("cobblestone"), 64)
        self.assertEqual(world.blocks[second], "stone")
        self.assertEqual(ex.acts, ["dig"])

    def test_full_bag_can_merge_cobbled_deepslate_without_dropping_junk(self):
        world = _FullStoneBagWorld(
            {(1, 65, 0): "deepslate"}, items={"cobbled_deepslate": 10, "leaf_litter": 4},
        )
        ex, state = world.session()

        drive(MineStone(count=1), ex, state)

        self.assertEqual(state.count("cobbled_deepslate"), 11)
        self.assertEqual(state.count("leaf_litter"), 4)
        self.assertEqual(ex.acts, ["dig"])

    def test_stair_cut_requires_stone_space_even_with_room_in_an_ore_stack(self):
        target = (1, 64, 0)
        world = _FullStoneBagWorld(
            {target: "stone", (1, 62, 0): "dirt", (0, 63, 0): "dirt"},
            items={"raw_iron": 4, "leaf_litter": 1}, unscanned=(target,),
        )
        ex, state = world.session()

        steps = drive(MineStone(count=1), ex, state)

        self.assertEqual([(step["op"], step.get("pos")) for step in steps], [
            ("drop", None), ("dig", list(target)),
        ])
        self.assertEqual(state.count("cobblestone"), 1)

    def test_iron_fills_last_slot_without_letting_bonus_copper_waste_its_drops(self):
        stone, iron = (1, 65, 0), (-1, 65, 0)
        copper = {(1, 64, 0): "copper_ore", (0, 64, 1): "copper_ore"}
        world = _FullStoneBagWorld(
            {stone: "stone", iron: "iron_ore", **copper}, items={"leaf_litter": 1, "vine": 2},
        )
        ex, state = world.session()

        steps = drive(MineStone(count=1), ex, state)

        self.assertEqual([(step["op"], step.get("pos")) for step in steps], [
            ("drop", None), ("dig", list(iron)), ("drop", None), ("dig", list(stone)),
        ])
        self.assertTrue(all(world.blocks[cell] == "copper_ore" for cell in copper))
        self.assertEqual(state.count("raw_iron"), 1)
        self.assertEqual(state.count("cobblestone"), 1)


class _SparePickTunnel(RichGridWorld):
    landing = (1, 23, 0)
    recess = (0, 24, 1)

    def __init__(self, *, remaining, pick="copper_pickaxe", break_on_first_cut=False,
                 adjacent="stone", other_pick_remaining=None, open_retreat=True):
        blocks = {(x, y, z): "stone"
                  for x in range(-2, 3) for y in range(22, 28) for z in range(-2, 3)}
        del blocks[0, 24, 0], blocks[0, 25, 0]
        if open_retreat:
            for y in range(25, 28):
                del blocks[-1, y, 0]
        blocks[self.recess] = adjacent
        items = {pick: 1, "cobblestone": 12, "oak_log": 2}
        if other_pick_remaining is not None:
            items["stone_pickaxe"] = 1
        super().__init__(pos=(0.5, 24.0, 0.5), blocks=blocks, items=items)
        self.held = self.original_pick = pick
        self.remaining = remaining
        self.other_pick_remaining = other_pick_remaining
        self.break_on_first_cut = break_on_first_cut

    def inventory(self, timeout=10):
        inv = super().inventory(timeout=timeout)
        for row in inv["items"]:
            if row["name"] == self.original_pick:
                row["durability_used"] = (190 if self.original_pick == "copper_pickaxe" else 250) - self.remaining
            elif row["name"] == "stone_pickaxe" and self.other_pick_remaining is not None:
                row["durability"] = [self.other_pick_remaining, 131]
        inv["held"] = next((row.copy() for row in inv["items"] if row["name"] == self.held), None)
        return inv

    def equip(self, item, slot="hand", *, stop_on=None):
        result = super().equip(item, slot, stop_on=stop_on)
        if slot == "hand":
            self.held = item
        return result

    def dig(self, pos, collect=True, *, tool=None, stop_on=None):
        tool = tool or self.held
        result = super().dig(pos, collect, stop_on=stop_on)
        if self.break_on_first_cut and tuple(pos) == (1, 25, 0):
            del self.items[tool]
            self.held = None
        return {**result, "tool": tool}


class MineStepSparePickTests(unittest.TestCase):
    def setUp(self):
        reset_world_memo()
        self.addCleanup(reset_world_memo)

    def _descend(self, world, *, reserved=((-1, 0),), stone_picks=1, **kwargs):
        ex, state = world.session()
        steps = drive(mine_step(ex, state, world.landing, plug_caves=False,
                                spare_pick_reserved=reserved, **kwargs), ex)
        self.assertEqual(state.pos, [1.5, 23.0, 0.5])
        self.assertEqual(state.count("stone_pickaxe"), stone_picks)
        return steps

    def test_low_copper_pick_carves_side_recess_before_first_stair_cut(self):
        world = _SparePickTunnel(remaining=6, open_retreat=False)

        steps = self._descend(world, reserved=((-1, 0), (0, -1)))

        cut, = [step["pos"] for step in steps if step.get("reason") == "temp_station_site"]
        placed, = [step["pos"] for step in steps if step["op"] == "place"]
        reclaimed, = [step["pos"] for step in steps if step.get("reason") == "temp_station_reclaim"]
        self.assertEqual(cut, placed)
        self.assertEqual(reclaimed, placed)
        self.assertNotIn(tuple(placed), world.blocks)
        self.assertEqual(world.items["crafting_table"], 1)
        self.assertEqual(world.blocks[(0, 24, -1)], "stone")
        self.assertEqual(world.blocks[(0, 23, 0)], "stone")

    def test_spare_pick_rechecks_table_drop_after_the_block_is_gone(self):
        world = _SparePickTunnel(remaining=6)
        world.items["stone_axe"] = 1
        ex, state = world.session()
        memo_for(state).set_spawn([0, 64, 0])
        dig = world.dig

        def dig_with_late_drop(pos, collect=True, *, tool=None, stop_on=None):
            if world.blocks.get(tuple(pos)) == "crafting_table":
                return {**dig(pos, collect=False, tool=tool, stop_on=stop_on), "gained": {}}
            return dig(pos, collect, tool=tool, stop_on=stop_on)

        def settle(_delay):
            world.items["crafting_table"] += 1

        with patch.object(world, "dig", side_effect=dig_with_late_drop), \
                patch("mcagent.skills.workstations.sleep", side_effect=settle):
            drive(mine_step(ex, state, world.landing, plug_caves=False,
                            spare_pick_reserved=((-1, 0), (0, -1))), ex)

        self.assertEqual(state.count("crafting_table"), 1)
        self.assertEqual(state.count("stone_pickaxe"), 1)
        self.assertEqual(block_cell(state.pos), world.landing)

    def test_combined_durability_above_threshold_does_not_use_materials(self):
        world = _SparePickTunnel(remaining=6, other_pick_remaining=3)

        steps = self._descend(world)

        self.assertEqual([s["op"] for s in steps], ["dig", "dig", "dig", "move_to"])
        self.assertEqual(world.items["oak_log"], 2)

    def test_at_threshold_adds_one_pick_even_with_a_worn_stone_pick_in_stock(self):
        world = _SparePickTunnel(remaining=6, other_pick_remaining=2, adjacent="crafting_table")

        steps = self._descend(world, stone_picks=2)

        self.assertLess(
            next(i for i, s in enumerate(steps) if s["op"] == "craft" and s["item"] == "stone_pickaxe"),
            next(i for i, s in enumerate(steps) if s["op"] == "dig"),
        )

    def test_copper_or_iron_pick_break_recovers_at_existing_table(self):
        for pick in ("copper_pickaxe", "iron_pickaxe"):
            with self.subTest(pick=pick):
                world = _SparePickTunnel(remaining=9, pick=pick, break_on_first_cut=True,
                                         adjacent="crafting_table")
                if pick == "iron_pickaxe":
                    # A stone cut now replenishes a cheap pick before the forced break.
                    world.blocks[1, 25, 0] = "gold_ore"

                steps = self._descend(world)

                self.assertEqual([s["result"]["tool"] for s in steps if s["op"] == "dig"],
                                 [pick, "stone_pickaxe", "stone_pickaxe"])
                self.assertFalse(any(s["op"] == "place" for s in steps))

    def test_broken_pick_reuses_air_without_digging_a_recess_by_hand(self):
        world = _SparePickTunnel(remaining=9, break_on_first_cut=True, adjacent="dirt")

        steps = self._descend(world, reserved=((-1, 0), (0, -1)))

        self.assertFalse(any(s.get("reason") == "temp_station_site" for s in steps))
        digs = [s for s in steps if s["op"] == "dig" and s.get("reason") != "temp_station_reclaim"]
        self.assertEqual([(tuple(s["pos"]), s["result"]["tool"]) for s in digs],
                         [((1, 25, 0), "copper_pickaxe"),
                          ((1, 24, 0), "stone_pickaxe"), (world.landing, "stone_pickaxe")])
        self.assertEqual(world.blocks[world.recess], "dirt")
        self.assertEqual(world.items["crafting_table"], 1)


class IronDeadEndShaftTests(unittest.TestCase):
    def test_blocked_old_shaft_is_not_reentered_after_surface_relocation(self):
        for entry_y, bottom_y in ((64, 26), (72, 28), (64, 30)):
            with self.subTest(entry_y=entry_y, bottom_y=bottom_y):
                # The dogleg drops more levels than its net horizontal displacement.
                detour = (entry_y - bottom_y - 20) // 2
                route = [(0, entry_y - z, z) for z in range(detour + 1)]
                route += [(x, entry_y - detour - x, detour) for x in range(1, 21)]
                route += [(20, bottom_y + z, z) for z in range(detour - 1, -1, -1)]
                entry, bottom = route[0], route[-1]
                blocks = {(x, y - 1, z): "stone" for x, y, z in route}
                blocks.update({(x, y + dy, z): "air" for x, y, z in route for dy in range(3)})
                for x, z in ((19, 0), (21, 0), (20, -1), (20, 1)):
                    blocks[x, bottom_y - 2, z] = "bedrock"
                blocks.update({(x, y + 3, z): "stone" for x, y, z in route[1:]})
                # One chunk away from the entrance there is a workable new stair.
                blocks[0, entry_y - 1, -16] = "stone"
                blocks.update({(1, y, -16): "stone" for y in range(entry_y - 2, entry_y + 2)})
                world = ProspectingWorld(blocks=blocks, items={"stone_pickaxe": 2, "coal": 1, "furnace": 1})
                world.st.update(pos=[0.5, float(entry_y), 0.5], dimension="overworld",
                                held={"name": "stone_pickaxe"})
                ex, state = world.session()
                memo_for(state).set_mine_shaft(entry, lowest_pos=bottom, route=route)

                with self.assertRaisesRegex(EnvBlocked, r"走完 0/\d+ 级") as blocked:
                    drive(SmeltIron(count=1), ex, state)

                self.assertEqual(block_cell(state.pos), bottom)
                self.assertEqual(blocked.exception.wake_on, "chunk_moved")
                self.assertNotIn("dig", ex.acts)
                self.assertTrue(shaft_entry_cooling(state, entry, dimension="overworld"))
                self.assertTrue(_iron_route_cooling(state, entry, "overworld"))
                expected_chunks = {(0, 0), (1, 0)} if bottom_y <= 28 else set()
                self.assertEqual(_exhausted_shafts_for(world, "overworld"), expected_chunks)

                drive(return_to_surface_from_mine(ex, state, max_climb_steps=0), ex)
                self.assertEqual(block_cell(state.pos), entry)
                world.st["pos"] = [0.5, float(entry_y), -15.5]
                ex.acts.clear()

                with closing(SmeltIron(count=1).run(ex, state)) as flow:
                    first, = drive(islice(flow, 1), ex)
                self.assertEqual(first["op"], "dig")
                self.assertEqual(tuple(first["pos"]), (1, entry_y + 1, -16))
                self.assertEqual(ex.acts, ["dig"])
