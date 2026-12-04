"""Offline drive coverage for the local water kit used before long mining descents."""
import unittest
from unittest.mock import patch

from mcagent.loop.reserve import ReservationBook, bind_reservation_book
from mcagent.runtime import EnvBlocked, Replan
from mcagent.skills.iron_lava import FillLavaBucket, _fill_underground
from mcagent.skills.mine_water import prepare_mine_water
from mcagent.skills.scripted_world import ScriptedWorld
from mcagent.skills.sightline import block_cell
from mcagent.skills.testing import GridWorld, drive
from mcagent.skills.world_memo import memo_for

_SOURCE = (0, 64, 2)
_TABLE = (-1, 64, 0)


class WaterWorld(ScriptedWorld):
    passive_dig_drops = frozenset({"crafting_table"})

    def __init__(self, *, water="water", level=0, table=False, portable=False, completed=()):
        items = {"bucket": 1, "iron_ingot": 3}
        blocks = {(0, 63, 0): "stone"}
        if water:
            blocks[_SOURCE] = water
        if table:
            blocks[_TABLE] = "crafting_table"
        if portable:
            items["crafting_table"] = 1
            blocks[(1, 63, 0)] = "stone"
        super().__init__(blocks=blocks, items=items)
        self.st["dimension"] = "overworld"
        self.level = level
        self.queue("advancements", {"ready": True, "advancements": [
            {"id": f"minecraft:story/{name}", "status": "completed"} for name in completed
        ]})

    def get_block(self, pos):
        seen = super().get_block(pos)
        if seen.get("name") in ("water", "water_cauldron"):
            return {**seen, "properties": {"level": self.level}}
        return seen

    @staticmethod
    def find_water(world, *, types, **_):
        assert set(types) == {"water", "water_cauldron"}
        # The candidate may lack block states; the fresh point read supplies the level.
        name = world.blocks.get(_SOURCE)
        return {"blocks": [{"name": name, "pos": list(_SOURCE)}] if name else []}

    @staticmethod
    def find_table(world, *, types, **_):
        assert types == ["crafting_table"]
        return {"blocks": [{"name": "crafting_table", "pos": list(pos)}
                           for pos, block in world.blocks.items() if block == "crafting_table"]}

    @staticmethod
    def craft_bucket(world, *, item, count, **_):
        assert (item, count) == ("bucket", 1)
        assert world.items["bucket"] == 1 and world.items["iron_ingot"] == 3
        assert "crafting_table" in world.blocks.values()
        world.items.update(bucket=2, iron_ingot=0)
        return {"crafted": "bucket", "gained": 1}

    @staticmethod
    def fill_bucket(world, *, pos, item, stop_on, **_):
        assert pos == list(_SOURCE) and item == "bucket" and stop_on == ("hurt", "death")
        assert world.items["bucket"] > 0
        world.items["bucket"] -= 1
        world.items["water_bucket"] = 1
        world.blocks.pop(_SOURCE)
        return {"changed": True}


class PrepareMineWaterTests(unittest.TestCase):
    def test_crafts_a_second_bucket_before_filling_and_keeps_a_spare(self):
        world = WaterWorld(table=True)
        world.queue("find_blocks", world.find_water, world.find_table)
        world.queue("craft", world.craft_bucket)
        world.queue("interact", world.fill_bucket)
        ex, state = world.session()

        with patch("mcagent.skills.mine_water.card_hit") as marker:
            steps = drive(prepare_mine_water(ex, state, state.st), ex)
        self.assertEqual(ex.acts, ["craft", "interact"])
        self.assertEqual([step["op"] for step in steps], ["craft", "interact"])
        self.assertEqual((state.count("bucket"), state.count("water_bucket"), state.count("iron_ingot")), (1, 1, 0))
        self.assertEqual(world.blocks[_TABLE], "crafting_table")
        marker.assert_called_once_with("C-982", "下矿前装好一桶水")
        world.assert_exhausted()

    def test_mine_descent_scoops_remembered_water_without_scanning(self):
        world = WaterWorld()
        del world.items["iron_ingot"]
        world.queue("interact", world.fill_bucket)
        ex, state = world.session()
        memo = memo_for(state)
        memo.ingest_find_blocks({"blocks": [{"pos": _SOURCE, "name": "water", "properties": {"level": 0}}]})

        drive(prepare_mine_water(ex, state, state.st), ex)

        self.assertEqual((state.count("water_bucket"), state.count("bucket")), (1, 0))
        self.assertNotIn("find_blocks", [op for op, _ in world.calls])
        self.assertEqual(memo.query("water")[0].water_access, "surface")
        world.assert_exhausted()

    def test_reclaims_only_the_portable_table_it_placed(self):
        world = WaterWorld(portable=True)
        world.queue("find_blocks", world.find_water, world.find_table)
        world.queue("craft", world.craft_bucket)
        world.queue("interact", world.fill_bucket)
        ex, state = world.session()

        drive(prepare_mine_water(ex, state, state.st), ex)
        self.assertEqual(ex.acts, ["place", "craft", "dig", "interact"])
        self.assertEqual(state.count("crafting_table"), 1)
        self.assertNotIn("crafting_table", world.blocks.values())
        self.assertEqual((state.count("bucket"), state.count("water_bucket")), (1, 1))
        world.assert_exhausted()

    def test_no_craft_or_station_search_if_water_cannot_be_collected_here(self):
        for situation in ("no source", "flowing", "blocked", "unsafe footing"):
            with self.subTest(situation=situation):
                world = WaterWorld(water=None if situation == "no source" else "water",
                                   level=3 if situation == "flowing" else 0, table=True)
                if situation == "blocked":
                    world.blocks.update({(0, y, 1): "stone" for y in (64, 65, 66)})
                if situation == "unsafe footing":
                    world.blocks[(0, 63, 0)] = "lava"
                world.queue("find_blocks", world.find_water)
                ex, state = world.session()

                drive(prepare_mine_water(ex, state, state.st), ex)
                self.assertEqual(ex.acts, [])
                self.assertEqual((state.count("bucket"), state.count("iron_ingot")), (1, 3))
                world.assert_exhausted()

    def test_fills_original_bucket_when_table_is_out_of_reach(self):
        world = WaterWorld()
        world.blocks[(0, 64, -8)] = "crafting_table"
        world.queue("find_blocks", world.find_water, world.find_table)
        world.queue("interact", world.fill_bucket)
        ex, state = world.session()

        drive(prepare_mine_water(ex, state, state.st), ex)
        self.assertEqual(ex.acts, ["interact"])
        self.assertEqual((state.count("bucket"), state.count("water_bucket"), state.count("iron_ingot")), (0, 1, 3))
        world.assert_exhausted()

    def test_does_not_spend_the_iron_pick_reserve(self):
        world = WaterWorld(table=True)
        world.queue("find_blocks", world.find_water)
        world.queue("interact", world.fill_bucket)
        ex, state = world.session()
        bind_reservation_book(state, ReservationBook())

        drive(prepare_mine_water(ex, state, state.st), ex)
        self.assertEqual(ex.acts, ["interact"])
        self.assertEqual(state.count("iron_ingot"), 3)
        world.assert_exhausted()

    def test_under_roof_near_recorded_entrance_can_fill_from_full_cauldron(self):
        world = WaterWorld(water="water_cauldron", level=3, completed=("lava_bucket",))
        world.items["bucket"] = 2
        world.blocks[(0, 66, 0)] = "stone"
        world.queue("find_blocks", world.find_water)
        world.queue("interact", world.fill_bucket)
        ex, state = world.session()
        memo_for(state).set_mine_shaft((-2, 65, 0), lowest_pos=(1, 62, 0))

        drive(prepare_mine_water(ex, state, state.st), ex)
        self.assertEqual(ex.acts, ["interact"])
        self.assertEqual((state.count("bucket"), state.count("water_bucket")), (1, 1))
        world.assert_exhausted()

    def test_no_supply_actions_when_both_advancements_are_complete(self):
        world = WaterWorld(table=True, completed=("lava_bucket", "form_obsidian"))
        ex, state = world.session()

        drive(prepare_mine_water(ex, state, state.st), ex)
        self.assertEqual(ex.acts, [])
        world.assert_exhausted()

    def test_interrupted_craft_does_not_fall_back_to_the_original_bucket(self):
        world = WaterWorld(table=True)
        world.queue("find_blocks", world.find_water, world.find_table)
        world.queue("craft", {"interrupted_by": "hurt"})
        ex, state = world.session()

        with self.assertRaisesRegex(Replan, "中断"):
            drive(prepare_mine_water(ex, state, state.st), ex)
        self.assertEqual(ex.acts, ["craft"])
        self.assertEqual(state.count("water_bucket"), 0)
        world.assert_exhausted()

    def test_receipt_alone_does_not_report_a_water_bucket(self):
        world = WaterWorld()
        world.items["iron_ingot"] = 0
        world.queue("find_blocks", world.find_water)
        world.queue("interact", {"changed": True})
        ex, state = world.session()

        with patch("mcagent.skills.mine_water.card_hit") as marker:
            drive(prepare_mine_water(ex, state, state.st), ex)
        self.assertEqual(ex.acts, ["interact"])
        marker.assert_not_called()
        world.assert_exhausted()


class ExpeditionWorld(GridWorld):
    def __init__(self, start, source, *, night=False, rock=True, **items):
        super().__init__(pos=(start[0] + 0.5, start[1], start[2] + 0.5),
                         blocks={source: "lava"}, items={"cobblestone": 16, **items})
        self.source, self.rock, self.held = source, rock, None
        self.st.update(dimension="overworld", is_day=not night, time_of_day=18000 if night else 6000, on_ground=True)
        self.open_stance(start)
        for dy in (1, 2, 3):
            self.blocks[source[0], source[1] + dy, source[2]] = "air"

    def open_stance(self, cell, *, headroom=2):
        x, y, z = cell
        self.blocks[x, y - 1, z] = "stone"
        for dy in range(headroom):
            self.blocks[x, y + dy, z] = "air"

    def get_block(self, pos):
        pos = tuple(pos)
        name = self.blocks.get(pos, "stone" if self.rock else "air")
        return {"name": name, "properties": {"level": 0} if name in ("lava", "water") else {},
                "diggable": name not in ("lava", "water", "bedrock"), "harvest_tool_ok": True}

    def find_blocks(self, types=None, **_):
        return {"blocks": []}  # The target is known only from the memo, not from the initial scan.

    def inventory(self, timeout=10):
        inv = super().inventory(timeout)
        inv["held"] = next((item for item in inv["items"] if item["name"] == self.held), None)
        return inv

    def equip(self, item, slot="hand", *, stop_on=None):
        receipt = super().equip(item, slot, stop_on=stop_on)
        self.held = item
        return receipt

    def dig(self, pos, collect=True, *, tool=None, stop_on=None):
        cell = tuple(pos)
        name = self.get_block(cell)["name"]
        self.assert_cut(cell, name)
        self.blocks[cell] = name
        receipt = super().dig(pos, collect, tool=tool, stop_on=stop_on)
        self.blocks[cell] = "air"
        return receipt

    def assert_cut(self, cell, name):
        assert name not in ("lava", "water", "bedrock"), cell

    def move_to(self, x=None, z=None, y=None, entity_id=None, rng=1, pos=None, timeout=None, *, stop_on=None):
        cx, cy, cz = block_cell(pos)
        assert self.get_block((cx, cy - 1, cz))["name"] == "stone", pos
        assert all(self.get_block((cx, cy + dy, cz))["name"] == "air" for dy in (0, 1)), pos
        return super().move_to(pos=pos, rng=rng, timeout=timeout, stop_on=stop_on)

    def interact(self, pos=None, entity_id=None, item=None, *, stop_on=None):
        cell = tuple(pos)
        assert item == "bucket" and self.get_block(cell)["name"] == "lava", (cell, item)
        self.calls.append(("interact", {"pos": pos, "item": item}))
        self.items.update(bucket=0, lava_bucket=1)
        self.blocks[cell] = "air"
        return {"changed": True}

    def advancements(self, **_):
        return {"advancements": []}


class LavaExpeditionTests(unittest.TestCase):
    def test_underground_lava_route_packs_water_before_leaving(self):
        start, water, lava = (0, 36, 0), (0, 36, 2), (3, 35, 0)

        class WaterThenLava(ExpeditionWorld):
            def interact(self, pos=None, entity_id=None, item=None, *, stop_on=None):
                cell = tuple(pos)
                if cell == water:
                    assert item == "bucket" and self.get_block(cell)["name"] == "water"
                    self.calls.append(("interact", {"pos": pos, "item": item}))
                    self.items.update(water_bucket=1, bucket=1)
                    self.blocks[cell] = "air"
                    return {"target": pos, "changed": True}
                assert self.items["water_bucket"] == 1
                return super().interact(pos=pos, entity_id=entity_id, item=item, stop_on=stop_on)

        world = WaterThenLava(start, lava, bucket=2)
        world.open_stance((0, 36, 1))
        world.open_stance((1, 36, 0))
        world.open_stance((2, 36, 0))
        world.blocks[water] = "water"
        ex, state = world.session()
        memo_for(state).ingest_find_blocks({"blocks": [
            {"pos": water, "name": "water", "properties": {"level": 0}},
        ]})

        drive(_fill_underground(ex, state, (lava,), covered_only=True), ex, state)

        self.assertEqual((state.count("water_bucket"), state.count("lava_bucket")), (1, 1))
        self.assertEqual([tuple(q["pos"]) for op, q in world.calls if op == "interact"], [water, lava])

    def test_long_route_uses_saved_shaft_then_cuts_at_the_lowest_tread(self):
        start, source = (0, 46, 0), (70, -60, 0)
        world = ExpeditionWorld(start, source, bucket=1, iron_pickaxe=1)
        shaft = [(min(i, 70), 46 - i, max(0, i - 70)) for i in range(105)]
        for tread in shaft:
            world.open_stance(tread, headroom=3)
        ex, state = world.session()
        memo = memo_for(state)
        memo.set_mine_shaft(start, lowest_pos=shaft[-1], route=shaft)
        memo.record_seen("lava_source", "lava", source)

        drive(FillLavaBucket(), ex, state, max_steps=700)

        self.assertEqual(state.count("lava_bucket"), 1)
        first_dig = next(i for i, (op, _) in enumerate(world.calls) if op == "dig")
        last_move = [q["pos"] for op, q in world.calls[:first_dig] if op == "move_to"][-1]
        self.assertEqual(block_cell(last_move), shaft[-1])
        self.assertTrue(all(q["pos"][1] in (-58, -57) for op, q in world.calls if op == "dig"))

    def test_new_stair_reaches_y_plus_one_and_works_after_dark_below_ground(self):
        start, source = (0, -47, 0), (34, -60, 0)
        world = ExpeditionWorld(start, source, night=True, bucket=1, iron_pickaxe=1)
        ex, state = world.session()
        memo_for(state).record_seen("lava", "lava", source)

        drive(FillLavaBucket(), ex, state, max_steps=400)

        heights = [block_cell(q["pos"])[1] for op, q in world.calls if op == "move_to"]
        self.assertEqual(heights[:12], list(range(-48, -60, -1)))
        self.assertTrue(all(y == -59 for y in heights[12:]))
        self.assertEqual(state.count("lava_bucket"), 1)

    def test_does_not_set_off_from_surface_after_dark(self):
        start, source = (0, 64, 0), (70, -60, 0)
        world = ExpeditionWorld(start, source, night=True, rock=False, bucket=1, iron_pickaxe=1)
        ex, state = world.session()
        memo_for(state).record_seen("lava_source", "lava", source)

        with self.assertRaises(Replan):
            drive(FillLavaBucket(), ex, state)
        self.assertEqual(ex.acts, [])

    def test_first_route_miss_cools_source_and_uses_second_candidate(self):
        start, blocked, usable = (0, -59, 0), (4, -60, 0), (0, -60, 35)
        world = ExpeditionWorld(start, usable, bucket=1, iron_pickaxe=1)
        for x in range(1, 12):
            for z in range(-10, 11):
                world.blocks[x, -59, z] = world.blocks[x, -58, z] = "bedrock"
        ex, state = world.session()
        memo = memo_for(state)
        memo.record_seen("lava_source", "lava", blocked)
        memo.record_seen("lava", "lava", usable)

        drive(FillLavaBucket(), ex, state, max_steps=400)

        self.assertTrue(memo.lava_cooling(blocked))
        self.assertFalse(memo.lava_cooling(usable))
        self.assertEqual(state.count("lava_bucket"), 1)

    def _surface_bank_world(self, *banks, night=False):
        start = (0, 64, 0)
        world = ExpeditionWorld(start, banks[-1][1], night=night, rock=False, bucket=1)
        for x in range(max(stance[0] for stance, _ in banks) + 1):
            world.open_stance((x, 64, 0))
        ex, state = world.session()
        memo = memo_for(state)
        for index, (stance, source) in enumerate(banks):
            world.blocks[source] = "lava"
            # Prefer the last pool in the ledger's status ranking, independent of distance.
            memo.observe_lava(source, world.get_block(source), fresh=index == len(banks) - 1)
            memo.record_lava_stance(source, stance, route_kind="surface", sky=True)
        return world, ex, state

    def test_day_surface_bucket_uses_verified_bank_35_blocks_away_before_wide_scan(self):
        stance, source = (35, 64, 0), (35, 64, 2)
        world, ex, state = self._surface_bank_world((stance, source))
        world.find_blocks = lambda **_: self.fail("已核验的地表岸位应先于岩浆宽扫")

        drive(FillLavaBucket()._fill(ex, state), ex, state)

        moves = [block_cell(req["pos"]) for op, req in world.calls if op == "move_to"]
        self.assertEqual(moves[-1], stance)
        self.assertEqual([tuple(req["pos"]) for op, req in world.calls if op == "interact"], [source])
        self.assertEqual(state.count("lava_bucket"), 1)

    def test_day_surface_bucket_cools_spent_source_and_tries_next_verified_bank(self):
        near, spent = (35, 64, 0), (35, 64, 2)
        far, source = (54, 64, 0), (54, 64, 2)
        world, ex, state = self._surface_bank_world((near, spent), (far, source))
        world.blocks[spent] = "air"
        world.find_blocks = lambda **_: self.fail("第二处已核验的岸位应先于岩浆宽扫")

        drive(FillLavaBucket()._fill(ex, state), ex, state)

        moves = [block_cell(req["pos"]) for op, req in world.calls if op == "move_to"]
        self.assertLess(moves.index(near), moves.index(far))
        self.assertTrue(memo_for(state).lava_cooling(spent))
        self.assertEqual([tuple(req["pos"]) for op, req in world.calls if op == "interact"], [source])
        self.assertEqual(state.count("lava_bucket"), 1)

    def test_night_surface_bucket_does_not_visit_distant_verified_bank(self):
        stance, source = (35, 64, 0), (35, 64, 2)
        _, ex, state = self._surface_bank_world((stance, source), night=True)
        # A stale nearby lead lets dispatch start the skill, but cannot supply a bucket.
        memo_for(state).record_seen("lava_source", "lava", (2, 64, 0))

        with self.assertRaises(EnvBlocked):
            drive(FillLavaBucket()._fill(ex, state), ex, state)

        self.assertEqual(ex.acts, [])
        self.assertEqual(state.count("bucket"), 1)

    def test_day_surface_bucket_does_not_prioritize_verified_bank_beyond_64_blocks(self):
        stance, source = (65, 64, 0), (65, 64, 2)
        world, ex, state = self._surface_bank_world((stance, source))
        nearby = (2, 64, 2)
        world.blocks[nearby] = "lava"
        world.find_blocks = lambda **_: {"blocks": [{**world.get_block(nearby), "pos": nearby}]}

        drive(FillLavaBucket()._fill(ex, state), ex, state)

        self.assertEqual(ex.acts, ["interact"])
        self.assertEqual(tuple(world.calls[-1][1]["pos"]), nearby)

    def test_visible_surface_source_keeps_near_field_priority(self):
        start, source, deep = (0, 64, 0), (2, 63, 0), (70, -60, 0)
        world = ExpeditionWorld(start, source, rock=False, bucket=1, iron_pickaxe=1)
        world.open_stance((1, 64, 0))
        world.find_blocks = lambda **_: {"blocks": [{"name": "lava", "pos": source, "properties": {"level": 0}}]}
        ex, state = world.session()
        memo_for(state).record_seen("lava_source", "lava", deep)

        drive(FillLavaBucket(), ex, state)
        self.assertEqual(state.count("lava_bucket"), 1)
        self.assertNotIn("dig", ex.acts)
