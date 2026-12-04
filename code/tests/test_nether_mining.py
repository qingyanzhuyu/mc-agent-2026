from math import dist
import unittest
from unittest.mock import patch

from mcagent.client import ApiError
from mcagent.runtime import EnvBlocked, Replan
from mcagent.skills import lava_expedition, lava_mine_route
from mcagent.skills.scripted_world import ScriptedWorld
from mcagent.skills.nether import MineObsidian
from mcagent.skills.nether_mining import _fetch_water, _require_cast_water
from mcagent.skills.sightline import block_cell
from mcagent.skills.testing import GridWorld, drive
from mcagent.skills.world_memo import memo_for
from tests.test_iron_lava import ExpeditionWorld
from tests.test_nether import NetherWorld, _dig, _equip, _gateway_pour_target, _place


class ObsidianSourceTests(unittest.TestCase):
    def test_mines_untested_memo_ore_without_a_fresh_scan_hit(self):
        stale, ore = (1, 64, 0), (2, 64, 0)
        world = NetherWorld(items={"diamond_pickaxe": 1}, extra={ore: "obsidian"})
        world.queue("equip", _equip)
        world.queue("dig", _dig)
        ex, state = world.session()
        memo = memo_for(state)
        for cell in (stale, ore):
            memo.record_seen("obsidian", "obsidian", cell)

        steps = drive(MineObsidian(), ex, state)

        self.assertEqual([tuple(r["pos"]) for r in steps if r["op"] == "dig"], [ore])
        self.assertEqual(state.count("obsidian"), 1)
        self.assertFalse(memo.query("obsidian"))

    def test_visits_a_memo_deposit_outside_the_live_obsidian_scan(self):
        ore = (150, 76, 0)
        floor = {(x, 63 + x // 12, z): "stone" for x in range(-4, 154) for z in range(-2, 3)}
        world = NetherWorld(items={"diamond_pickaxe": 1}, extra={**floor, ore: "obsidian"})
        world.st.update(is_day=True, time_of_day=4500)
        world.move_to = lambda *args, **kw: GridWorld.move_to(world, *args, **kw)
        world.queue("equip", _equip)
        world.queue("dig", _dig)
        ex, state = world.session()
        memo_for(state).record_seen("obsidian", "obsidian", ore)

        steps = drive(MineObsidian(), ex, state)

        self.assertEqual(state.count("obsidian"), 1)
        self.assertGreater(world.st["pos"][0], 147)
        self.assertEqual(tuple(steps[-1]["pos"]), ore)

    def test_uses_a_visible_source_upstream_of_a_memo_flow(self):
        flow, source = (4, 63, 0), (3, 63, 0)
        world = NetherWorld(items={"diamond_pickaxe": 1, "bucket": 1, "water_bucket": 1},
                            extra={flow: "lava", source: "lava", (3, 62, 0): "stone"})
        world.properties.update({flow: {"level": 1}, source: {"level": 0}})
        water = None

        def pour(world, *, pos, item, **_):
            nonlocal water
            water = tuple(pos)
            self.assertEqual(item, "water_bucket")
            self.assertEqual(_gateway_pour_target(world, water), water)
            self.assertEqual(sum(abs(a - b) for a, b in zip(water, source)), 2)
            world.blocks.update({source: "obsidian", water: "water", flow: "cobblestone"})
            world.properties[water] = {"level": 0}
            world.items.update(bucket=2, water_bucket=0)
            return {"target": pos, "changed": True}

        def recover(world, *, pos, item, **_):
            self.assertEqual((tuple(pos), item), (water, "bucket"))
            world.blocks.pop(water)
            world.items.update(bucket=1, water_bucket=1)
            return {"target": pos, "changed": True}

        world.queue("interact", pour, recover)
        world.queue("equip", _equip)
        world.queue("dig", _dig)
        ex, state = world.session()
        memo_for(state).ingest_find_blocks({"blocks": [{"name": "lava", "pos": flow,
                                                        "properties": {"level": 1}}]})

        steps = drive(MineObsidian(), ex, state)

        self.assertEqual(state.count("obsidian"), 1)
        self.assertEqual(state.count("water_bucket"), 1)
        self.assertEqual([tuple(r["pos"]) for r in steps if r["op"] == "dig"], [source])

    def test_partial_lava_landmark_trip_casts_from_a_verified_higher_bank(self):
        self._cast_after_partial_lava_trip(dry_stairs=True)

    def test_partial_lava_landmark_trip_cannot_cast_without_a_dry_ascent(self):
        self._cast_after_partial_lava_trip(dry_stairs=False)

    def _cast_after_partial_lava_trip(self, *, dry_stairs):
        anchor, source = (42, 66, 0), (38, 66, 0)
        floor = {(x, 63, z): "stone" for x in range(43) for z in range(-2, 3)}
        if dry_stairs:
            floor[(33, 64, 0)] = "stone"
        floor.update({(x, 65, 0): "stone" for x in range(34, 39)})
        world = NetherWorld(items={"diamond_pickaxe": 1, "bucket": 1, "water_bucket": 1},
                            extra={**floor, source: "lava"}, observed=(source,))
        world.properties[source] = {"level": 0}
        world.st.update(is_day=True, time_of_day=4500)
        partial = [27.5, 64, 0.5]

        def move(*args, pos, **kwargs):
            if block_cell(pos) == anchor:
                world.st["pos"] = list(partial)
                raise ApiError("path_not_found", "fixture reached the valley, not the mapped lava cell")
            return GridWorld.move_to(world, *args, pos=pos, **kwargs)

        def pour(world, *, pos, item, **_):
            self.assertEqual(item, "water_bucket")
            self.assertEqual(tuple(_gateway_pour_target(world, pos)), tuple(pos))
            self.assertEqual(world.st["pos"][1], 66)
            world.blocks.update({source: "obsidian", tuple(pos): "water"})
            world.properties[tuple(pos)] = {"level": 0}
            world.items.update(bucket=2, water_bucket=0)
            return {"target": list(pos), "changed": True}

        def recover(world, *, pos, item, **_):
            self.assertEqual(item, "bucket")
            self.assertEqual(world.blocks.pop(tuple(pos)), "water")
            world.items.update(bucket=1, water_bucket=1)
            return {"target": list(pos), "changed": True}

        world.move_to = move
        ex, state = world.session()
        memo_for(state).record_landmark("surface_lava", anchor)
        if not dry_stairs:
            with self.assertRaisesRegex(EnvBlocked, "黑曜石实持 0/1"):
                drive(MineObsidian(), ex, state)
            self.assertNotIn("interact", ex.acts)
            self.assertEqual(world.blocks[source], "lava")
            return

        world.queue("interact", pour, recover)
        world.queue("equip", _equip)
        world.queue("dig", _dig)

        steps = drive(MineObsidian(), ex, state)

        self.assertTrue(any(r.get("error_code") == "path_not_found" for r in steps))
        self.assertEqual([tuple(r["pos"]) for r in steps if r["op"] == "dig"], [source])
        self.assertEqual(state.count("obsidian"), 1)
        self.assertEqual(state.count("water_bucket"), 1)
        world.assert_exhausted()

    def test_casts_and_mines_carried_lava_in_a_dry_mold_away_from_any_pool(self):
        for fetch_water in (False, True):
            with self.subTest(fetch_water=fetch_water):
                self._cast_carried_lava(fetch_water)

    def _cast_carried_lava(self, fetch_water):
        world = NetherWorld(items={"diamond_pickaxe": 1, "lava_bucket": 1,
                                   "water_bucket": 1, "cobblestone": 20},
                            extra={(x, 63, z): "stone" for x in range(-8, 9) for z in range(-8, 9)})
        world.move_to = lambda *args, **kw: GridWorld.move_to(world, *args, **kw)
        world.place = lambda item, pos, **kw: _place(world, item=item, pos=pos, **kw)
        world.dig = lambda pos, **kw: GridWorld.dig(world, pos, **kw)
        world.queue("equip", _equip)
        target = None
        spring = (1, 63, -1)
        if fetch_water:
            world.items.update(water_bucket=0, bucket=1)
            world.blocks[spring] = "water"
            world.properties[spring] = {"level": 0}

            def scoop(world, *, pos, item, **_):
                self.assertEqual((tuple(pos), item), (spring, "bucket"))
                world.blocks.pop(spring)
                world.items.update(bucket=0, water_bucket=1)
                return {"target": list(spring), "changed": True}

            world.queue("interact", scoop)

        def bucket(world, *, pos, item, **_):
            nonlocal target
            cell = tuple(pos)
            if item == "lava_bucket":
                target = cell
                x, y, z = cell
                self.assertEqual(_gateway_pour_target(world, cell), cell)
                self.assertTrue(all(world.get_block(p)["name"] != "air" for p in
                                    ((x, y - 1, z), (x - 1, y, z), (x + 1, y, z),
                                     (x, y, z - 1), (x, y, z + 1))))
                world.blocks[cell] = "lava"
                world.properties[cell] = {"level": 0}
                world.items.update(lava_bucket=0, bucket=1)
            elif item == "water_bucket":
                cell = _gateway_pour_target(world, cell)
                self.assertEqual(cell, (target[0], target[1] + 2, target[2]))
                self.assertEqual(world.blocks[target], "lava")
                world.blocks[target] = "obsidian"
                world.blocks[cell] = "water"
                world.properties[cell] = {"level": 0}
                world.items.update(water_bucket=0, bucket=2)
            else:
                self.assertEqual(world.blocks.pop(cell), "water")
                world.items.update(water_bucket=1, bucket=1)
            return {"target": list(cell), "changed": True}

        world.queue("interact", bucket, bucket, bucket)
        ex, state = world.session()
        if fetch_water:
            memo_for(state).ingest_find_blocks({"blocks": [{"name": "water", "pos": spring,
                                                            "properties": {"level": 0}}]})

        drive(MineObsidian(), ex, state)

        self.assertEqual(state.count("obsidian"), 1)
        self.assertEqual(state.count("water_bucket"), 1)
        self.assertEqual(world.items["cobblestone"], 20)
        self.assertEqual(world.get_block(target)["name"], "air")
        world.assert_exhausted()


class ExpeditionCastingWorld(ExpeditionWorld):
    passive_dig_drops = frozenset({"obsidian"})

    def __init__(self, *, source_y=-60, start_y=None, empty_bucket=True):
        self.sources = [(34 + i * 2, source_y, 0) for i in range(10)]
        super().__init__((0, source_y + 1 if start_y is None else start_y, 0), self.sources[0],
                         diamond_pickaxe=1, bucket=int(empty_bucket), lava_bucket=int(not empty_bucket),
                         water_bucket=1)
        for x, y, z in self.sources:
            self.blocks[x, y, z] = "lava"
            self.blocks[x, y + 1, z] = self.blocks[x, y + 2, z] = "air"
        # The bank provides a supported, dry upper lip beside each source.
        for x in range(32, 54):
            self.open_stance((x, source_y + 1, 1))
        self.water = None

    def find_blocks(self, types=None, **_):
        if block_cell(self.st["pos"])[0] < 26:
            return {"blocks": []}
        return {"blocks": [{"pos": p, **self.get_block(p)} for p in self.sources
                           if self.blocks[p] in (types or ())]}

    def interact(self, pos=None, entity_id=None, item=None, *, stop_on=None):
        p = tuple(pos)
        self.calls.append(("interact", {"pos": pos, "item": item}))
        if item == "water_bucket":
            assert self.water is None and self.get_block(p)["name"] == "air", p
            self.water = p
            self.items["water_bucket"] -= 1
            self.items["bucket"] += 1
            self.blocks[p] = "water"
            for source in self.sources:
                if self.blocks[source] == "lava" and sum(abs(a - b) for a, b in zip(p, source)) <= 2:
                    self.blocks[source] = "obsidian"
        else:
            assert item == "bucket" and p == self.water, p
            self.water = None
            self.blocks[p] = "air"
            self.items["water_bucket"] += 1
            self.items["bucket"] -= 1
        return {"target": list(p), "changed": True}


class ObsidianExpeditionTests(unittest.TestCase):
    def test_casts_remembered_lava_and_collects_portal_stock(self):
        world = ExpeditionCastingWorld()
        ex, state = world.session()
        memo_for(state).record_seen("lava_source", "lava", world.source)

        records = drive(MineObsidian(count=10), ex, state, max_steps=650)

        self.assertEqual(state.count("obsidian"), 10)
        self.assertEqual(state.count("water_bucket"), 1)
        casts = [q["item"] for op, q in world.calls if op == "interact"]
        self.assertEqual(casts, ["water_bucket", "bucket"] * (len(casts) // 2))
        self.assertGreater(len(casts), 2)
        mined = {tuple(r["pos"]) for r in records if r["op"] == "dig" and r.get("item") == "obsidian"}
        self.assertEqual(mined, set(world.sources))

    def test_surface_start_reaches_remembered_positive_y_cave_lava(self):
        world = ExpeditionCastingWorld(source_y=33, start_y=54)
        ex, state = world.session()
        memo_for(state).record_seen("lava_source", "lava", world.source)

        records = drive(MineObsidian(), ex, state, max_steps=650)

        self.assertIn(34, [r["pos"][1] for r in records if r["op"] == "move_to"])
        self.assertGreaterEqual(state.count("obsidian"), 1)
        self.assertEqual(state.count("water_bucket"), 1)

    def test_casting_expedition_does_not_require_an_empty_bucket_before_pouring(self):
        world = ExpeditionCastingWorld(empty_bucket=False)
        ex, state = world.session()
        memo_for(state).record_seen("lava_source", "lava", world.source)

        drive(MineObsidian(), ex, state, max_steps=650)

        self.assertGreaterEqual(state.count("obsidian"), 1)
        self.assertEqual((state.count("water_bucket"), state.count("lava_bucket"), state.count("bucket")), (1, 1, 0))

    def recorded_casting_world(self):
        world = ExpeditionCastingWorld()
        route = [(x, -59, 0) for x in range(30)]
        for cell in route:
            world.open_stance(cell)
        ex, state = world.session()
        memo = memo_for(state)
        memo.set_mine_shaft(route[0], lowest_pos=route[-1], route=route)
        memo.record_seen("lava_source", "lava", world.source)
        return world, ex, state, memo

    def test_two_misses_cut_from_last_reachable_tread_and_cast(self):
        world, ex, state, _ = self.recorded_casting_world()
        misses = []

        def step(ex, state, pos, **_):
            if block_cell(pos) == (2, -59, 0):
                misses.append(block_cell(state.pos))
                yield {"op": "control", "result": {"pos": state.pos}}
            else:
                yield {"op": "move_to", "result": ex.move_to(pos=pos, rng=0)}

        with (patch.object(lava_mine_route.nav_control, "available", return_value=True),
              patch.object(lava_mine_route.nav_control, "control_step_to", step),
              patch.object(lava_mine_route, "sleep")):
            drive(MineObsidian(), ex, state, max_steps=400)
        self.assertEqual(misses, [(1, -59, 0), (1, -59, 0)])
        first_cut = next(q for op, q in world.calls if op == "dig")
        self.assertIn(tuple(first_cut["pos"]), {(1, y, z) for y in (-59, -58) for z in (-1, 1)})
        self.assertEqual(world.blocks[1, -60, 0], "stone")
        self.assertGreaterEqual(state.count("obsidian"), 1)
        self.assertEqual(state.count("water_bucket"), 1)

    def test_third_failure_in_rolling_window_skips_to_other_memo_source(self):
        world, ex, state, memo = self.recorded_casting_world()
        alternate = world.sources[1]
        memo.record_seen("lava_source", "lava", alternate)
        # The only exit from the initial tread is the recorded edge; the
        # recovery cutter cannot use that edge after a two-miss quarantine.
        for x, z in ((-1, 0), (0, -1), (0, 1)):
            for y in (-59, -58):
                world.blocks[x, y, z] = "bedrock"
        attempts = 0

        def step(ex, state, pos, **_):
            nonlocal attempts
            if block_cell(pos) == (1, -59, 0):
                attempts += 1
                if attempts <= 8:
                    yield {"op": "control", "result": {"pos": state.pos}}
                    return
            yield {"op": "move_to", "result": ex.move_to(pos=pos, rng=0)}

        now = 100.0
        with (patch.object(lava_mine_route.nav_control, "available", return_value=True),
              patch.object(lava_mine_route.nav_control, "control_step_to", step),
              patch.object(lava_mine_route, "sleep"),
              patch.object(lava_expedition, "monotonic", side_effect=lambda: now),
              patch.object(memo, "_clock", lambda: now)):
            for now in (100.0, 500.0, 701.0):
                with self.assertRaises(EnvBlocked):
                    drive(MineObsidian(), ex, state)
                self.assertFalse(lava_expedition.expedition_cooling(memo, world.source))
            now = 821.0  # The 120 s resource cooldown has elapsed; the last route miss still counts.
            drive(MineObsidian(), ex, state, max_steps=400)
            self.assertTrue(lava_expedition.expedition_cooling(memo, world.source))
            self.assertFalse(lava_expedition.expedition_cooling(memo, alternate))
        self.assertEqual(attempts, 9)
        self.assertGreaterEqual(state.count("obsidian"), 1)


class WaterBankWorld(ScriptedWorld):
    def __init__(self, water, *interactions):
        blocks = {(x, 63, z): "stone" for x in range(-2, 33) for z in (-1, 0, 1)}
        blocks.update(dict.fromkeys(water, "water"))
        super().__init__(blocks=blocks, items={"bucket": 1})
        self.water = water
        self.st.update(dimension="overworld", is_day=True, time_of_day=6000)
        self.queue("interact", *(interactions or (self.scoop,)))

    def get_block(self, pos):
        block = super().get_block(pos)
        if block["name"] == "water":
            block["properties"] = {"level": self.water[tuple(pos)]}
        return block

    def find_blocks(self, types=None, radius=16, limit=20, properties=None, **_):
        self.calls.append(("find_blocks", {"radius": radius}))
        hits = [(dist(self.st["pos"], [v + 0.5 for v in p]), p)
                for p, level in self.water.items() if self.blocks.get(p) in types
                and (not properties or level == properties["level"])]
        return {"blocks": [{"pos": p, **self.get_block(p)} for distance, p in sorted(hits)
                           if distance <= radius][:limit]}

    @staticmethod
    def scoop(world, *, pos, item, **_):
        x, y, z = block_cell(world.st["pos"])
        assert item == "bucket" and world.water[tuple(pos)] == 0
        assert world.get_block((x, y, z))["name"] == "air"
        assert world.get_block((x, y - 1, z))["name"] == "stone"
        world.items.update(bucket=0, water_bucket=1)
        del world.blocks[tuple(pos)]
        return {"target": pos, "changed": True}


class ObsidianWaterLedgerTests(unittest.TestCase):
    def test_reuses_a_distant_water_bank_or_discovers_it_with_the_existing_wide_scan(self):
        source = (28, 63, 0)
        for remembered in (False, True):
            with self.subTest(remembered=remembered):
                world = WaterBankWorld({(20, 63, 0): 1, source: 0})
                ex, state = world.session()
                memo = memo_for(state)
                if remembered:
                    memo.ingest_find_blocks({"blocks": [
                        {"name": "water", "pos": source, "properties": {"level": 0}},
                    ]})

                drive(MineObsidian(fill_bucket=True), ex, state)

                self.assertEqual(state.count("water_bucket"), 1)
                self.assertEqual([(e.pos, e.water_access) for e in memo.query("water")], [(source, "surface")])
                self.assertEqual(block_cell(world.st["pos"]), (0, 64, 0))
                radii = [req["radius"] for op, req in world.calls if op == "find_blocks"]
                self.assertEqual(96 in radii, not remembered)
                if remembered:
                    self.assertFalse(radii)
                world.assert_exhausted()

    def test_a_dried_representative_does_not_poison_a_live_source_in_the_same_cluster(self):
        dry, refill = (2, 63, 0), (3, 63, 0)
        world = WaterBankWorld({refill: 0})
        ex, state = world.session()
        memo = memo_for(state)
        memo.ingest_find_blocks({"blocks": [{"name": "water", "pos": dry, "properties": {"level": 0}}]})

        drive(MineObsidian(fill_bucket=True), ex, state)

        self.assertEqual(state.count("water_bucket"), 1)
        self.assertEqual([e.pos for e in memo.query("water")], [refill])
        world.assert_exhausted()

    def test_stacked_buckets_make_room_using_emergency_stone_quota(self):
        source = (1, 63, 0)

        class FullBagBank(WaterBankWorld):
            def inventory(self, timeout=10):
                slots = [{"name": name, "count": min(64, qty - offset), "slot": slot}
                         for slot, (name, qty, offset) in enumerate(
                             (name, qty, offset) for name, qty in self.items.items()
                             for offset in range(0, qty, 64))]
                return {"items": slots, "empty_slots": 36 - len(slots)}

            def drop(self, item, count, *, stop_on=None):
                self.calls.append(("drop", {"item": item, "count": count}))
                self.items[item] -= count
                return {"inventory": self.inventory()}

        def scoop(world, *, pos, item, **kwargs):
            self.assertEqual(world.inventory()["empty_slots"], 1)
            WaterBankWorld.scoop(world, pos=pos, item=item, **kwargs)
            world.items["bucket"] = 1  # Only one of the two stacked buckets is filled.
            return {"target": pos, "changed": True}

        world = FullBagBank({source: 0}, scoop)
        world.items.update(bucket=2, cobblestone=128, diamond=33 * 64)
        ex, state = world.session()
        self.assertEqual(state.inventory["empty_slots"], 0)

        drive(_require_cast_water(ex, state), ex)

        self.assertEqual(ex.acts, ["drop", "interact"])
        self.assertEqual(state.count("cobblestone"), 64)
        self.assertEqual(state.count("diamond"), 33 * 64)
        self.assertEqual((state.count("bucket"), state.count("water_bucket")), (1, 1))

    def test_unchanged_scoop_cools_only_that_cell_and_tries_its_neighbor(self):
        first, second = (1, 63, 0), (2, 63, 0)
        world = WaterBankWorld({first: 0, second: 0}, {"changed": False}, WaterBankWorld.scoop)
        ex, state = world.session()

        with patch("mcagent.skills.nether_mining.time.sleep"):
            drive(_fetch_water(ex, state, "overworld", allow_no_gain=True, approach=True), ex)
            self.assertEqual(state.count("water_bucket"), 1)

            # A later trip with another empty bucket must not immediately re-try the failed cell.
            world.items.update(bucket=1, water_bucket=0)
            world.blocks[second] = "water"
            state.invalidate_inventory()
            state.refresh_inventory(ex.client)
            world.queue("interact", WaterBankWorld.scoop)
            drive(_fetch_water(ex, state, "overworld", allow_no_gain=True, approach=True), ex)

        self.assertEqual(state.count("water_bucket"), 1)
        self.assertEqual([tuple(req["pos"]) for op, req in world.calls if op == "interact"],
                         [first, second, second])
        world.assert_exhausted()

    def test_memo_scoop_miss_does_not_cool_the_neighboring_water_bank(self):
        first, second = (1, 63, 0), (2, 63, 0)
        world = WaterBankWorld({first: 0, second: 0}, {"changed": False}, WaterBankWorld.scoop)
        ex, state = world.session()
        memo_for(state).confirm_water_source(first, access="surface")

        with patch("mcagent.skills.nether_mining.time.sleep"):
            drive(_require_cast_water(ex, state), ex)

        self.assertEqual(state.count("water_bucket"), 1)
        self.assertEqual([tuple(req["pos"]) for op, req in world.calls if op == "interact"], [first, second])
        world.assert_exhausted()

    def test_late_inventory_confirmation_does_not_send_a_second_scoop(self):
        first, second = (1, 63, 0), (2, 63, 0)
        world = WaterBankWorld({first: 0, second: 0}, {"changed": False})
        ex, state = world.session()

        def settle(_):
            del world.blocks[first]
            world.items.update(bucket=0, water_bucket=1)

        with patch("mcagent.skills.nether_mining.time.sleep", side_effect=settle):
            drive(_fetch_water(ex, state, "overworld", approach=True), ex)

        self.assertEqual(state.count("water_bucket"), 1)
        self.assertEqual(ex.acts, ["interact"])
        self.assertEqual([entry.pos for entry in memo_for(state).query("water")], [first])

    def test_unconfirmed_scoops_only_replan_after_exhausting_candidates(self):
        first, second = (1, 63, 0), (2, 63, 0)
        for allow_no_gain in (False, True):
            with self.subTest(allow_no_gain=allow_no_gain):
                world = WaterBankWorld({first: 0, second: 0}, *({"changed": False},) * 2)
                ex, state = world.session()
                flow = _fetch_water(ex, state, "overworld", allow_no_gain=allow_no_gain)
                with patch("mcagent.skills.nether_mining.time.sleep"):
                    if allow_no_gain:
                        drive(flow, ex)
                    else:
                        with self.assertRaisesRegex(Replan, "舀水后未确认"):
                            drive(flow, ex)
                self.assertEqual([tuple(req["pos"]) for op, req in world.calls if op == "interact"], [first, second])
                self.assertEqual((state.count("bucket"), state.count("water_bucket")), (1, 0))
