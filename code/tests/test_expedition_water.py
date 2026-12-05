"""C-258: exercise the crossing action contract without simulating boat physics."""
from __future__ import annotations

import math
import unittest
from unittest.mock import patch

from mcagent.client import ApiError
from mcagent.loop.goals import GOAL_MAP, eval_item_expr, goal_opportunity_available
from mcagent.loop.policy import RulePlanner
from mcagent.runtime import EnvBlocked, Replan
from mcagent.skills.expedition import OverworldExpedition, VILLAGE_HANDOFF, village_lead
from mcagent.skills.expedition_water import cross_water
from mcagent.skills.iron_lava import FillLavaBucket
from mcagent.skills.landmark_nav import LandmarkRouteBlocked, goto_known_landmark_or_biome
from mcagent.skills.sightline import block_cell, eye_to_block_dist
from mcagent.skills.t2_workstations import TradeVillager
from mcagent.skills.testing import GridWorld, drive
from mcagent.skills.village_run import village_run_anchor
from mcagent.skills.world_memo import memo_for


class WaterWorld(GridWorld):
    def __init__(self, *, width=6, items=None, mode=""):
        super().__init__(items=items)
        self.st.update(dimension="overworld", in_water=False, submerged=False,
                       in_vehicle=None, yaw=0.)
        self.width = width
        self.mode = mode
        self.overrides = {}
        self.boat = self.drop = None
        self.steers = 0

    def get_block(self, pos):
        x, y, _ = cell = block_cell(pos)
        if cell in self.overrides:
            return self.overrides[cell]
        floor = "water" if 0 < x <= self.width else "grass_block"
        name = self.blocks.get(cell, floor if y == 63 else "air")
        return {"name": name, "properties": {"level": 0} if name == "water" else {}}

    def find_blocks(self, types=None, radius=16, limit=20, properties=None, mature=None):
        return {"blocks": [{"name": name, "pos": list(cell)} for cell, name in self.blocks.items()
                           if name in types and math.dist(cell, self.st["pos"]) <= radius][:limit]}

    def get_entities(self, radius=32, types=None):
        return {"entities": [dict(row) for row in (self.boat, self.drop)
                             if row and row["name"] in types and math.dist(row["pos"], self.st["pos"]) <= radius]}

    def craft(self, item, count=1, *, stop_on=None):
        self.calls.append(("craft", {"item": item}))
        self._assert_dry()
        material, spent, gained = {
            "oak_planks": ("oak_log", 1, 4), "crafting_table": ("oak_planks", 4, 1),
            "oak_boat": ("oak_planks", 5, 1),
        }[item]
        assert count == 1 and self.items.get(material, 0) >= spent
        if item == "oak_boat":
            assert "crafting_table" in self.blocks.values()
        self.items[material] -= spent
        self.items[item] = self.items.get(item, 0) + gained
        return {"crafted": item, "gained": gained}

    def use_item(self, item, target=None, ms=None, timeout_ms=None, source=None, *, stop_on=None):
        self.calls.append(("use_item", {"item": item, "target": target}))
        self._assert_dry()
        assert stop_on == ("hurt", "death") and target == {"pos": [2, 63, 0]}
        self._need(item)
        self.items[item] -= 1
        self.boat = {"id": 71, "name": item, "pos": [2.5, 63.9, .5]}
        if self.mode == "control_steer":
            return {"used": item, "thrown": True}
        return {"used": {"name": item, "count": 1}, "entity": {"id": 71, "name": item}}

    def interact(self, pos=None, entity_id=None, item=None, *, stop_on=None):
        self.calls.append(("interact", {"entity_id": entity_id}))
        self._assert_dry()
        assert entity_id == self.boat["id"] and stop_on == ("hurt", "death")
        vehicle = {"id": entity_id, "name": self.boat["name"]}
        if self.mode != "stale_mount":
            self.st.update(in_vehicle=vehicle, on_ground=False, pos=list(self.boat["pos"]))
        return {"in_vehicle": vehicle}

    def move_to(self, x=None, z=None, y=None, entity_id=None, rng=1, pos=None, timeout=None, *, stop_on=None):
        self.calls.append(("move_to", {"x": x, "z": z, "range": rng}))
        assert self.st["in_vehicle"]["id"] == 71 and stop_on == ("hurt", "death") and timeout <= 12
        assert rng == 1.5
        assert pos is None and entity_id is None
        self.steers += 1
        toward_far = x > self.st["pos"][0]
        y = self.boat["pos"][1]
        dest = [x - rng if toward_far else x + rng, y, z]
        assert 1 <= dest[0] < self.width + 1, "steering inside dry land"
        self.st["yaw"] = -math.pi / 2 if toward_far else math.pi / 2
        if self.mode == "control_steer":
            raise ApiError("path_not_found", "gateway only pathfinds")
        if toward_far and self.mode in {"stall", "lost", "hurt"}:
            self.st["pos"] = self.boat["pos"] = [4.5, y, .5]
            if self.mode == "lost":
                self.st.update(in_vehicle=None, in_water=True)
            if self.mode == "hurt":
                return {"interrupted_by": "hurt"}
            raise ApiError("drive_timeout", "boat stopped mid-channel")
        if self.mode == "changed_far_bank" and toward_far:
            self.overrides[(self.width + 1, 63, 0)] = {"name": "air"}
        if self.mode == "stranded" and not toward_far:
            raise ApiError("drive_timeout", "boat cannot return")
        self.st["pos"] = self.boat["pos"] = dest
        return {"drove": True, "pos": list(dest)}

    def look(self, yaw=None, pitch=None, *, pos=None, entity_id=None):
        self.calls.append(("look", {"yaw": yaw}))
        self.st["yaw"] = yaw
        return {"yaw": yaw}

    def dismount(self, *, stop_on=None):
        self.calls.append(("dismount", {"pos": list(self.st["pos"])}))
        x, _, z = self.st["pos"]
        assert self.st["in_vehicle"]["id"] == 71 and stop_on == ("hurt", "death")
        near = 1 <= x < 2
        assert near or self.width <= x < self.width + 1, "offshore dismount"
        assert math.isclose(self.st["yaw"], math.pi / 2 if near else -math.pi / 2)
        dry = self.mode != "bad_landing"
        dest = [.5 if near else self.width + 1.5, 64., z] if dry else [x, 63.5, z]
        self.st.update(in_vehicle=None, in_water=not dry, on_ground=dry, pos=dest)
        return {"dismounted": True, "pos": dest}

    def attack(self, entity_id, timeout_ms=20000, *, max_hits=None, interval_ms=None, chase=True,
               feedback=None, stop_on=None):
        self.calls.append(("attack", {"entity_id": entity_id, "chase": chase}))
        self._assert_dry()
        assert self.boat["id"] == entity_id and chase is False and stop_on == ("hurt", "death")
        boat, self.boat = self.boat, None
        x, y, z = self.st["pos"]
        drop_pos = boat["pos"] if self.mode == "wet_drop" else [x + .55, y, z]
        self.drop = {"id": 72, "name": "item", "item": f"{boat['name']}x1", "pos": drop_pos}
        return {"killed": True, "hits": 3}

    def control(self, **keys):
        self.calls.append(("control", keys))
        if self.st["in_vehicle"]:
            assert self.mode == "control_steer" and keys.get("forward") and not keys.get("sneak")
            assert keys.get("stop_on") == ("hurt", "death") and 50 <= keys["ms"] <= 400
            x, y, z = self.st["pos"]
            # Script the server's successive position observations, not vehicle physics.
            berth = self.width + .25
            self.st["pos"] = self.boat["pos"] = [min(berth, x + 1.5), y, z]
            return {"pos": self.st["pos"]}
        self._assert_dry()
        assert keys.get("forward") and keys.get("sneak") and not keys.get("jump")
        assert keys.get("stop_on") == ("hurt", "death") and 50 <= keys["ms"] <= 250
        assert self.drop and block_cell(self.drop["pos"])[0] > self.width
        self.st["pos"] = self.drop["pos"]
        self.items["oak_boat"] = self.items.get("oak_boat", 0) + 1
        self.drop = None
        return {"pos": list(self.st["pos"])}

    def _assert_dry(self):
        assert self.st["on_ground"] and not self.st["in_water"] and not self.st["in_vehicle"]
        assert not 0 < block_cell(self.st["pos"])[0] <= self.width

    def cross(self, *, safe=None, direction=(1, 0), avoid_lava=False):
        ex, state = self.session()
        result = []

        def flow():
            result.append((yield from cross_water(ex, state, direction, safe=safe, avoid_lava=avoid_lava)))

        records = drive(flow(), ex)
        assert len(ex.acts) == len([row for row in records if row["op"] != "look"])
        return result[0], records, state


class LavaAcrossWaterTests(unittest.TestCase):
    class World(WaterWorld):
        source = (38, 63, 0)

        def __init__(self, *, blocked):
            super().__init__(items={"oak_boat": 1, "bucket": 1})
            self.st.update(pos=[-0.5, 64.0, 0.5], is_day=True, time_of_day=1000)
            self.blocks[self.source] = "lava"
            if blocked:
                self.blocks.update({(3, 64, z): "stone" for z in range(-4, 5)})

        def get_block(self, pos):
            x, y, z = cell = block_cell(pos)
            if cell == self.source and cell in self.blocks:
                return {"name": "lava", "properties": {"level": 0}}
            # The straight long-hop corridor is water, but the far bank
            # connects to the pool by a dry strip just off that corridor.
            if y == 63 and 9 <= x < 30 and abs(z) < 2:
                return {"name": "water", "properties": {"level": 0}}
            return super().get_block(pos)

        def find_blocks(self, types=None, radius=16, limit=20, **_):
            return super().find_blocks(types, radius, limit)

        def move_to(self, x=None, z=None, y=None, entity_id=None, rng=1, pos=None, timeout=None, *, stop_on=None):
            if self.st["in_vehicle"]:
                return super().move_to(x, z, y, entity_id, rng, pos, timeout, stop_on=stop_on)
            self._assert_dry()
            tx, ty, tz = block_cell(pos)
            assert self.get_block((tx, ty - 1, tz))["name"] == "grass_block"
            if self.st["pos"][0] < 0:
                assert (tx, ty, tz) == (0, 64, 0)
            return GridWorld.move_to(self, pos=pos, rng=rng, stop_on=stop_on)

        def interact(self, pos=None, entity_id=None, item=None, *, stop_on=None):
            if entity_id is not None:
                return super().interact(pos, entity_id, item, stop_on=stop_on)
            self._assert_dry()
            assert tuple(pos) == self.source and item == "bucket"
            assert self.items["bucket"] == 1
            self.blocks.pop(self.source)
            self.items.update(bucket=0, lava_bucket=1)
            return {"changed": True}

        def advancements(self, **_):
            return {"ready": True, "advancements": []}

    def test_uses_observed_shore_crossing_before_rescanning_remembered_lava(self):
        for blocked in (False, True):
            with self.subTest(blocked=blocked):
                world = self.World(blocked=blocked)
                ex, state = world.session()
                memo = memo_for(state)
                memo.record_landmark("surface_lava", world.source)
                if blocked:
                    # Resource-backed source cells are not surface-lava landmarks.
                    neighbor = (39, 63, 0)
                    memo.ingest_find_blocks({"blocks": [{"pos": neighbor, "name": "lava",
                                                         "properties": {"level": 0}}]})
                    with self.assertRaises(LandmarkRouteBlocked):
                        drive(FillLavaBucket(), ex, state)
                    self.assertEqual(ex.acts, [])
                    self.assertEqual(state.count("bucket"), 1)
                    self.assertTrue(memo.is_blocked(world.source, category="landmark"))
                    self.assertTrue(memo.is_blocked(neighbor, category="landmark"))
                    self.assertIn(neighbor, [entry.pos for entry in memo.query("lava_source")])
                else:
                    steps = drive(FillLavaBucket(), ex, state)
                    self.assertIn("dismount", ex.acts)
                    self.assertEqual(state.count("lava_bucket"), 1)
                    self.assertTrue(steps[-1]["inventory_confirmed"])


class ExpeditionWaterTests(unittest.TestCase):
    def test_build_table_from_logs_craft_sail_and_recover_on_dry_land(self):
        world = WaterWorld(items={"oak_log": 3})
        ok, records, state = world.cross()
        self.assertTrue(ok)
        self.assertEqual([row["op"] for row in records], [
            "craft", "craft", "craft", "craft", "place", "craft",
            "use_item", "interact", "move_to", "dismount", "attack", "control",
        ])
        self.assertEqual(state.count("oak_boat"), 1)
        self.assertEqual(state.pos, world.st["pos"])
        self.assertTrue(state.st["on_ground"])
        self.assertFalse(state.st["in_water"])
        self.assertGreater(block_cell(state.pos)[0], world.width)

    def test_reuses_reachable_table_for_planks(self):
        world = WaterWorld(items={"oak_planks": 5})
        world.blocks[(0, 64, 1)] = "crafting_table"
        ok, records, _ = world.cross()
        self.assertTrue(ok)
        self.assertEqual([r["item"] for r in records if r["op"] == "craft"], ["oak_boat"])
        self.assertNotIn("place", [op for op, _ in world.calls])

    def test_unproven_water_never_crafts_deploys_or_swims(self):
        for width, overrides in (
            (2, {}), (64, {}),
            (6, {(4, 63, 1): {"name": "water", "properties": {"level": 2}}}),
            (6, {(2, 64, -1): {"name": "lily_pad"}}),
            (6, {(4, 63, 0): {}}),
            (6, {(7, 63, 0): {"name": "lava"}}),
            (6, {(8, 63, 0): {"name": "air"}}),
            (6, {(0, 63, 0): {"name": "oak_slab", "properties": {"waterlogged": True}}}),
        ):
            with self.subTest(width=width, overrides=overrides):
                world = WaterWorld(width=width, items={"oak_log": 3})
                world.overrides.update(overrides)
                self.assertFalse(world.cross()[0])
                self.assertEqual(world.calls, [])

    def test_expedition_declines_lava_adjacent_dry_banks_without_changing_default_crossing(self):
        for bank_x in (0, 7):
            with self.subTest(bank_x=bank_x):
                world = WaterWorld(items={"oak_boat": 1})
                world.overrides[(bank_x, 62, 1)] = {"name": "flowing_lava"}
                self.assertFalse(world.cross(avoid_lava=True)[0])
                self.assertEqual(world.calls, [])
                self.assertTrue(world.cross()[0])

    def test_expedition_reobserves_far_bank_lava_before_dismounting(self):
        class ChangingBank(WaterWorld):
            def move_to(self, *args, **kwargs):
                receipt = super().move_to(*args, **kwargs)
                if self.steers == 1:
                    self.overrides[(self.width + 1, 63, 1)] = {"name": "lava"}
                return receipt

        world = ChangingBank(items={"oak_boat": 1})
        ok, records, state = world.cross(avoid_lava=True)
        self.assertFalse(ok)
        self.assertEqual(world.steers, 2)
        self.assertEqual([r["op"] for r in records].count("dismount"), 1)
        self.assertEqual(block_cell(state.pos), (0, 64, 0))

    def test_control_steers_when_gateway_only_pathfinds(self):
        world = WaterWorld(items={"oak_boat": 1}, mode="control_steer")
        ok, records, state = world.cross()
        self.assertTrue(ok)
        ops = [row["op"] for row in records]
        self.assertIn("control", ops[ops.index("move_to") + 1:ops.index("dismount")])
        self.assertEqual(block_cell(records[ops.index("dismount")]["result"]["pos"])[0], world.width + 1)
        self.assertFalse(state.st["in_water"])
        self.assertEqual(state.count("oak_boat"), 1)

    def test_safety_gate_before_departure_and_on_both_sides(self):
        world = WaterWorld(items={"oak_boat": 1})
        self.assertFalse(world.cross(safe=lambda st: False)[0])
        self.assertEqual(world.calls, [])
        dry_banks = []

        def safe(st):
            if st["on_ground"] and not st["in_vehicle"]:
                dry_banks.append(block_cell(st["pos"])[0])
            return True

        self.assertTrue(world.cross(safe=safe)[0])
        self.assertEqual(set(dry_banks) - {world.width + 2}, {0, world.width + 1})

    def test_soft_abort_retreats_without_reapplying_gate_or_recovering(self):
        world = WaterWorld(items={"oak_boat": 1})
        closed = []

        def safe(st):
            if world.steers:
                closed.append(st["in_vehicle"])
                return False
            return True

        ok, records, state = world.cross(safe=safe)
        self.assertFalse(ok)
        self.assertEqual(len(closed), 1)
        self.assertTrue(closed[0])
        self.assertEqual([r["op"] for r in records], ["use_item", "interact", "move_to", "move_to", "dismount"])
        self.assertEqual(block_cell(state.pos), (0, 64, 0))

    def test_recoverable_failure_returns_false_only_after_confirmed_retreat(self):
        for mode in ("stall", "changed_far_bank"):
            with self.subTest(mode=mode):
                world = WaterWorld(items={"oak_boat": 1}, mode=mode)
                ok, _, state = world.cross()
                self.assertFalse(ok)
                self.assertEqual(block_cell(state.pos), (0, 64, 0))
                self.assertTrue(state.st["on_ground"])

    def test_hard_interruption_stale_mount_or_failed_landing_never_force_dismount(self):
        for mode in ("stale_mount", "hurt", "lost", "bad_landing"):
            with self.subTest(mode=mode):
                world = WaterWorld(items={"oak_boat": 1}, mode=mode)
                with self.assertRaises(Replan):
                    world.cross()
                ops = [op for op, _ in world.calls]
                if mode == "bad_landing":
                    self.assertEqual(ops[-1], "dismount")
                else:
                    self.assertNotIn("dismount", ops)
                self.assertNotIn("control", ops)

    def test_retreat_failure_keeps_riding(self):
        world = WaterWorld(items={"oak_boat": 1}, mode="stranded")
        with self.assertRaises(Replan):
            world.cross(safe=lambda st: not world.steers)
        self.assertIsNotNone(world.st["in_vehicle"])
        self.assertNotIn("dismount", [op for op, _ in world.calls])

    def test_cancellation_yield_does_not_dismount(self):
        world = WaterWorld(items={"oak_boat": 1})
        ex, state = world.session()
        flow = cross_water(ex, state, (1, 0))
        while next(flow)["op"] != "move_to":
            pass
        flow.close()
        self.assertIsNotNone(world.st["in_vehicle"])
        self.assertNotIn("dismount", [op for op, _ in world.calls])

    def test_drop_still_over_water_is_not_chased(self):
        world = WaterWorld(items={"oak_boat": 1}, mode="wet_drop")
        ok, records, state = world.cross()
        self.assertTrue(ok)
        self.assertEqual(records[-1]["op"], "attack")
        self.assertEqual(state.count("oak_boat"), 0)


class FrontierExpeditionTests(unittest.TestCase):
    class Coast(GridWorld):
        def find_blocks(self, **kwargs):
            return {"blocks": []}

        def get_block(self, pos):
            block = super().get_block(pos)
            if block["name"] == "water":
                block["properties"] = {"level": 0}
            return block

        def status(self, timeout=10):
            st = super().status(timeout)
            x, _, z = st["pos"]
            st["biome"] = "savanna" if x > 4 else "taiga" if z < -4 else "meadow" if z > 4 else "plains"
            return st

    def test_lava_adjacent_mid_lane_tread_breaks_the_long_hop(self):
        class WalkableCoast(self.Coast):
            def control(self, **keys):
                self.calls.append(("control", keys))
                if not keys.get("forward"):
                    assert keys == {"wait": False}
                    return {}
                assert keys["sneak"] and keys["stop_on"] == ("hurt", "death")
                assert math.isclose(keys["yaw"], -math.pi / 2)
                # Script one dry tread per press; no pathfinder simulation.
                self.st["pos"][0] += 1.
                return {"pos": list(self.st["pos"])}

        for fluid in ("lava", "flowing_lava"):
            with self.subTest(fluid=fluid):
                floor = {(x, 63, 0): "grass_block" for x in range(13)}
                floor[(5, 62, 1)] = fluid  # Below the diagonal side of tread 4, not at the destination.
                world = WalkableCoast(blocks=floor, items={"iron_pickaxe": 1, "bread": 4})
                world.st.update(dimension="overworld", is_day=True)
                ex, state = world.session()
                memo_for(state).record_landmark("taiga", (40, 64, 0), meta={"radar": True})

                with self.assertRaises(EnvBlocked):
                    drive(OverworldExpedition(), ex, state)
                self.assertEqual(ex.acts, ["control"] * 6)  # Three verified presses and their releases.
                self.assertEqual(block_cell(state.pos), (3, 64, 0))

    def test_blocked_east_hint_rotates_south_and_only_cools_local_expedition(self):
        floor = {(0, 63, z): "grass_block" for z in range(13)}
        floor.update({(x, y, z): "water" for x in range(1, 24) for y in (62, 63) for z in (-1, 0, 1)})
        world = self.Coast(blocks=floor, items={"iron_pickaxe": 1, "bread": 4, "oak_boat": 1})
        world.st.update(dimension="overworld", is_day=True)
        ex, state = world.session()
        memo = memo_for(state)
        east, north = (40, 64, 0), (0, 64, -64)
        memo.record_landmark("birch_forest", east, meta={"radar": True})
        memo.record_landmark("desert", north, meta={"radar": True})

        with patch("mcagent.skills.expedition.monotonic", return_value=0.0) as clock:
            steps = drive(OverworldExpedition(), ex, state)
            self.assertEqual([s["pos"] for s in steps], [(.5, 64, 12.5)])
            self.assertEqual(memo.query_unvisited_radar_direction((.5, 64, .5)).pos, east)

            # Both directions now have a route. A repeat from the same launch site must
            # pass over the nearest (cooled) hint, then be able to use it after expiry.
            world.blocks.update({(x, 63, 0): "grass_block" for x in range(1, 13)})
            world.blocks.update({(0, 63, z): "grass_block" for z in range(-12, 0)})
            world.invalidate_block_cache(full=True)
            for elapsed, landing in ((90.0, (.5, 64, -11.5)), (181.0, (12.5, 64, .5))):
                with self.subTest(elapsed=elapsed):
                    clock.return_value = elapsed
                    world.st["pos"] = [.5, 64, .5]
                    steps = drive(OverworldExpedition(), ex, state)
                    self.assertEqual([s["pos"] for s in steps], [landing])

    def test_exhausted_compass_waits_at_same_launch_site_until_sectors_expire(self):
        world = self.Coast(blocks={(0, 63, 0): "grass_block"}, items={"iron_pickaxe": 1, "bread": 4})
        world.st.update(dimension="overworld", is_day=True)
        ex, state = world.session()

        with patch("mcagent.skills.expedition.monotonic", return_value=0.0) as clock:
            with self.assertRaises(EnvBlocked) as blocked:
                drive(OverworldExpedition(), ex, state)
            self.assertEqual(blocked.exception.wake_on, "cooldown")

            world.blocks.update({(x, 63, 0): "grass_block" for x in range(1, 13)})
            world.invalidate_block_cache(full=True)
            clock.return_value = 90.0
            with self.assertRaises(EnvBlocked) as cooling:
                drive(OverworldExpedition(), ex, state)
            self.assertEqual(cooling.exception.wake_on, "cooldown")
            self.assertEqual(world.calls, [])

            clock.return_value = 180.0
            drive(OverworldExpedition(), ex, state)
            self.assertEqual(state.pos, [12.5, 64, .5])

    def test_second_bearing_can_cross_verified_water(self):
        class Shore(WaterWorld):
            def status(self, timeout=10):
                st = super().status(timeout)
                if st["pos"][0] >= self.width + 1 and not st["in_vehicle"]:
                    st["biome"] = "beach"
                return st

        world = Shore(items={"iron_pickaxe": 1, "bread": 4, "oak_boat": 1})
        world.st.update(biome="plains", is_day=True)
        world.overrides[(0, 63, -1)] = {"name": "air"}
        ex, state = world.session()
        memo_for(state).record_landmark("taiga", (1, 64, -48), meta={"radar": True})

        steps = drive(OverworldExpedition(), ex, state)
        self.assertEqual(steps[0]["op"], "use_item")
        self.assertIn("dismount", [s["op"] for s in steps])
        self.assertGreater(block_cell(state.pos)[0], world.width)
        self.assertTrue(state.st["on_ground"])


class VillageApproachTests(unittest.TestCase):
    class Road(GridWorld):
        def find_blocks(self, types=None, radius=16, limit=20, properties=None, mature=None):
            return {"blocks": [{"name": name, "pos": list(pos)} for pos, name in self.blocks.items()
                               if name in types and math.dist(pos, self.st["pos"]) <= radius][:limit]}

    def _road(self, distance=70, *, gear="iron_pickaxe", bread=4, village_block="hay_block", **status):
        floor = {(x, 63, 0): "grass_block" for x in range(distance + 1)}
        floor[(distance, 64, 0)] = village_block
        floor[(3, 64, 2)] = "crying_obsidian"  # Unrelated discovery must not end a short village escort.
        world = self.Road(blocks=floor, items={gear: 1, "bread": bread})
        world.st.update(dimension="overworld", biome="plains", is_day=True, time_of_day=2000)
        world.st.update(status)
        ex, state = world.session()
        village = (distance, 64, 0)
        memo_for(state).record_landmark("village", village, meta={"block": village_block})
        return ex, state, village

    def test_trade_goal_escorts_to_handoff_before_dispatching_trade(self):
        ex, state, village = self._road()
        trade = GOAL_MAP["trade"]
        planner = RulePlanner(ledger=(trade,), target_goal="trade", recon_interval_s=0)
        self.assertTrue(goal_opportunity_available(trade, state))
        self.assertTrue(OverworldExpedition(destination="village").can_start(state))

        skill, why = planner.expand_objective_skill(state)
        self.assertIsInstance(skill, OverworldExpedition, why)
        self.assertEqual(skill.args["destination"], "village")
        drive(skill, ex, state)
        self.assertLessEqual(eye_to_block_dist(state.st, village), VILLAGE_HANDOFF)
        self.assertGreater(eye_to_block_dist(state.st, village), VILLAGE_HANDOFF - 12)
        self.assertTrue(memo_for(state).has_landmark("ruined_portal"))

        skill, why = planner.expand_objective_skill(state)
        self.assertIsNotNone(skill, why)
        self.assertEqual(skill.name, "trade_villager")

    def test_short_escort_passes_the_edge_villager_before_handing_off_at_bell(self):
        ex, state, bell = self._road(90, village_block="bell")
        edge = (70, 64, 0)
        memo_for(state).record_landmark("village", edge, meta={"entity": "villager"})
        self.assertEqual(village_lead(state, state.st), bell)
        self.assertEqual(village_run_anchor(state, state.st), bell)

        trade = GOAL_MAP["trade"]
        planner = RulePlanner(ledger=(trade,), target_goal="trade", recon_interval_s=0)
        skill, why = planner.expand_objective_skill(state)
        self.assertIsInstance(skill, OverworldExpedition, why)
        self.assertEqual(skill.args["destination"], "village")
        drive(skill, ex, state)
        self.assertLessEqual(eye_to_block_dist(state.st, bell), VILLAGE_HANDOFF)
        skill, why = planner.expand_objective_skill(state)
        self.assertIsNotNone(skill, why)
        self.assertEqual(skill.name, "trade_villager")

    def test_anchor_preference_is_limited_to_usable_fixed_blocks_in_radar_range(self):
        world = self.Road()
        world.st["dimension"] = "overworld"
        _, state = world.session()
        memo = memo_for(state)
        edge, other = (20, 64, 0), (34, 64, 0)
        bell, lectern, hay = (45, 64, 0), (65, 64, 0), (85, 64, 0)
        far_bell = (140, 64, 0)
        for pos, meta in (
            (edge, {"entity": "villager"}), (other, {"entity": "villager"}),
            (bell, {"block": "bell"}), (lectern, {"block": "lectern"}),
            (hay, {"block": "hay_block"}), (far_bell, {"block": "bell"}),
        ):
            memo.record_landmark("village", pos, meta=meta)
        for pos, expected in ((bell, bell), (lectern, lectern), (hay, hay), (edge, edge)):
            with self.subTest(anchor=expected):
                self.assertEqual(village_lead(state, state.st), expected)
                self.assertEqual(village_run_anchor(state, state.st), expected)
                memo.mark_unreachable(pos, category="landmark", cooldown_s=120)

    def test_unsafe_approach_does_not_open_trade_or_start_an_expedition(self):
        for status in (
            {"is_day": False, "time_of_day": 14000},
            {"health": 10},
            {"nearest_hostile": {"name": "zombie", "dist": 6}},
            {"in_water": True},
        ):
            with self.subTest(status=status):
                _, state, _ = self._road(**status)
                self.assertFalse(goal_opportunity_available(GOAL_MAP["trade"], state))
                self.assertFalse(OverworldExpedition(destination="village").can_start(state))

    def test_low_health_day_visit_does_not_relax_expedition_gate(self):
        _, state, _ = self._road(health=11)
        self.assertTrue(goal_opportunity_available(GOAL_MAP["trade"], state))
        self.assertFalse(OverworldExpedition(destination="village").can_start(state))

    def test_safe_day_without_expedition_supplies_dispatches_trade_visit_directly(self):
        trade = GOAL_MAP["trade"]
        for supplies in ({"bread": 0}, {"gear": "stone_pickaxe"}):
            with self.subTest(supplies=supplies):
                _, state, _ = self._road(**supplies)
                self.assertFalse(OverworldExpedition(destination="village").can_start(state))
                skill, why = RulePlanner(ledger=(trade,), target_goal="trade").expand_objective_skill(state)
                self.assertIsNotNone(skill, why)
                self.assertEqual(skill.name, "trade_villager")

    def test_iron_armor_without_pick_allows_village_but_not_frontier(self):
        _, state, _ = self._road(gear="iron_chestplate")
        self.assertTrue(goal_opportunity_available(GOAL_MAP["trade"], state))
        self.assertTrue(OverworldExpedition(destination="village").can_start(state))
        self.assertFalse(OverworldExpedition(destination="frontier").can_start(state))

    def test_village_beyond_short_escort_dispatches_trade_visit_directly(self):
        _, state, _ = self._road(127)
        trade = GOAL_MAP["trade"]
        self.assertTrue(OverworldExpedition(destination="village").can_start(state))
        skill, why = RulePlanner(ledger=(trade,), target_goal="trade").expand_objective_skill(state)
        self.assertIsNotNone(skill, why)
        self.assertEqual(skill.name, "trade_villager")

    def test_far_remembered_village_dispatches_expedition_then_trade(self):
        ex, state, village = self._road(240)
        trade = GOAL_MAP["trade"]
        planner = RulePlanner(ledger=(trade,), target_goal="trade", recon_interval_s=0)
        self.assertTrue(goal_opportunity_available(trade, state))
        self.assertTrue(OverworldExpedition(destination="village").can_start(state))
        self.assertFalse(eval_item_expr(state, "@trade_village_nearby")[0])

        skill, why = planner.expand_objective_skill(state)
        self.assertIsInstance(skill, OverworldExpedition, why)
        self.assertEqual(skill.args["destination"], "village")
        drive(skill, ex, state)
        self.assertLessEqual(eye_to_block_dist(state.st, village), VILLAGE_HANDOFF)

        skill, why = planner.expand_objective_skill(state)
        self.assertIsNotNone(skill, why)
        self.assertEqual(skill.name, "trade_villager")

    def test_far_village_iron_armor_without_pick_dispatches_expedition(self):
        _, state, _ = self._road(240, gear="iron_chestplate")
        self.assertTrue(OverworldExpedition(destination="village").can_start(state))
        skill, why = RulePlanner(ledger=(GOAL_MAP["trade"],), target_goal="trade").expand_objective_skill(state)
        self.assertIsInstance(skill, OverworldExpedition, why)
        self.assertEqual(skill.args["destination"], "village")

    def test_far_village_without_expedition_supplies_dispatches_direct_trade(self):
        ex, state, village = self._road(240, gear="stone_pickaxe")
        trade = GOAL_MAP["trade"]
        self.assertFalse(OverworldExpedition(destination="village").can_start(state))
        self.assertTrue(eval_item_expr(state, "@trade_village_nearby")[0])
        skill, why = RulePlanner(ledger=(trade,), target_goal="trade").expand_objective_skill(state)
        self.assertIsInstance(skill, TradeVillager, why)

        drive(goto_known_landmark_or_biome(
            ex, state, "village", only_anchor=village, min_dist=0, max_legs=12,
        ), ex)
        self.assertLessEqual(eye_to_block_dist(state.st, village), 8)

    def test_far_village_night_holds_trade_goal_instead_of_stop_loss(self):
        _, state, _ = self._road(240, is_day=False, time_of_day=14000)
        trade = GOAL_MAP["trade"]
        planner = RulePlanner(ledger=(trade,), target_goal="trade", recon_interval_s=0)
        self.assertFalse(goal_opportunity_available(trade, state))
        blocked = planner.blocked_targets(state, "trade")
        self.assertIn("trade", blocked)
        self.assertEqual(blocked["trade"].wake_on, "day")
        self.assertFalse(planner.targets_exhausted(state))


if __name__ == "__main__":
    unittest.main()
