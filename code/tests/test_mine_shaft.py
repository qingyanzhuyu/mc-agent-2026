"""矿井水平步进、鱼骨支道与顺采失败的离线回归。"""
from __future__ import annotations

import math
import time
import unittest
from unittest.mock import patch

from mcagent.client import ApiError
from mcagent.runtime import Replan
from mcagent.skills import mine_shaft
from mcagent.skills.base import failure
from mcagent.skills.gravel import GravelSweep
from mcagent.skills.mine_shaft import BranchProgress, branch_mine_level, horizontal_step
from mcagent.skills.mining import MineStepUnsafe
from mcagent.skills.scripted_world import ScriptedWorld
from mcagent.skills.sightline import block_cell
from mcagent.skills.testing import GridWorld, drive
from mcagent.skills.world_memo import memo_for


class BranchWorld(GridWorld):
    def __init__(self, *, mob=None, wall=False):
        blocks = {
            (x, y, z): "stone"
            for x in range(-1, 3) for y in range(63, 67) for z in (-1, 0, 1)
        }
        del blocks[0, 64, 0], blocks[0, 65, 0]
        if not wall:
            del blocks[0, 64, -1], blocks[0, 65, -1]
        super().__init__(blocks=blocks, items={"stone_pickaxe": 1})
        self.mob = mob
        self.empty_status_reads = 0

    def status(self, timeout=10):
        if self.empty_status_reads:
            self.empty_status_reads -= 1
            return {}
        st = super().status(timeout)
        if self.mob is not None:
            # §3.1 reports distance but no position; §3.5 provides the coordinates.
            st["nearest_hostile"] = {"id": 1, "name": "zombie", "dist": round(math.dist(st["pos"], self.mob), 1)}
        return st

    def get_entities(self, radius, types):
        return {"entities": [{"id": 1, "name": "zombie", "type": "hostile", "pos": list(self.mob)}]}


def guarded_step(ex, state, before_dig=lambda _: iter(())):
    return horizontal_step(ex, state, (1, 64, 0), before_dig=before_dig)


class CoalDetourWorld(GridWorld):
    coal = (-5, 17, 0)
    approach = (-1, 16, 0)

    def __init__(self, error):
        blocks = {
            (x, y, z): "stone"
            for x in range(-6, 5)
            for y in range(15, 20)
            for z in range(-17, 18)
        }
        for x in range(-4, 1):
            del blocks[x, 16, 0], blocks[x, 17, 0]
        blocks[self.coal] = "coal_ore"
        super().__init__(pos=(0.5, 16, 0.5), blocks=blocks, items={"stone_pickaxe": 1})
        self.st["dimension"] = "overworld"
        self.error = error
        self.failed_approaches = []
        self.on_failure = None

    def find_blocks(self, *, types, radius, limit):
        if self.blocks.get(self.coal) == "coal_ore" and math.dist(self.st["pos"], self.coal) <= radius:
            return {"blocks": [{"name": "coal_ore", "pos": list(self.coal)}]}
        return {"blocks": []}

    def move_to(self, *args, pos=None, **kwargs):
        if block_cell(pos) == self.approach:
            self.failed_approaches.append(block_cell(self.st["pos"]))
            if self.on_failure is not None:
                self.on_failure()
            raise self.error
        return super().move_to(*args, pos=pos, **kwargs)


class OpenCorridorWorld(GridWorld):
    def __init__(self, changes):
        blocks = {
            (x, y, z): "stone"
            for x in (-1, 0, 1)
            for y in range(63, 68)
            for z in range(18)
            if (x, y, z) != (1, 63, 0)
        }
        blocks.update({(0, y, z): "air" for y in (64, 65) for z in range(9)})
        blocks.update(changes)
        super().__init__(blocks=blocks, items={"stone_pickaxe": 1})

    def find_blocks(self, *, types, radius, limit):
        return {"blocks": [
            {"name": name, "pos": list(cell)} for cell, name in self.blocks.items()
            if name in types and math.dist(self.st["pos"], cell) <= radius
        ][:limit]}

    def section_blocks(self, _ex, cells, **kwargs):
        return {cell: self.get_block(cell) for cell in cells}


class BranchTravelTests(unittest.TestCase):
    def run_branch(self, world, **kwargs):
        ex, state = world.session()
        hits = []

        def search():
            hits.extend((yield from branch_mine_level(
                ex, state, level_y=64, target_ores=("iron_ore",), scan_radius=3,
                collect_bonus=False, track_primary_shaft=False, **kwargs,
            )))

        with patch.object(mine_shaft, "section_mining_blocks", side_effect=world.section_blocks):
            steps = drive(search(), ex)
        return hits, steps

    def test_reuses_eight_open_cells_then_cuts_each_new_cell(self):
        world, progress = OpenCorridorWorld({}), BranchProgress()
        edges = []
        hits, steps = self.run_branch(world, progress=progress, on_landing=lambda a, b: edges.append((a, b)))
        moves = [block_cell(step["pos"]) for step in steps if step["op"] == "move_to"]
        digs = [tuple(step["pos"]) for step in steps if step["op"] == "dig"]
        self.assertEqual(hits, [])
        self.assertEqual(moves, [(0, 64, z) for z in (*range(8, 17), 0)])
        self.assertEqual(digs, [(0, y, z) for z in range(9, 17) for y in (65, 64)])
        self.assertEqual(progress.cut_cells, 8)
        self.assertEqual(edges, [((0, 64, z - 1), (0, 64, z)) for z in range(1, 17)])

    def test_stops_alongside_exposed_ore_outside_the_initial_scan(self):
        ore = (1, 65, 5)
        world = OpenCorridorWorld({ore: "iron_ore"})
        hits, steps = self.run_branch(world)
        self.assertEqual(hits, [list(ore)])
        self.assertEqual([block_cell(step["pos"]) for step in steps], [(0, 64, 5)])
        self.assertEqual(block_cell(world.status()["pos"]), (0, 64, 5))

    def test_stops_before_missing_floor_water_or_cave_at_fourth_cell(self):
        for cell, name in (((0, 63, 4), "air"), ((1, 64, 4), "water"), ((1, 65, 4), "cave_air")):
            with self.subTest(cell=cell, name=name):
                world, progress = OpenCorridorWorld({cell: name}), BranchProgress()
                hits, steps = self.run_branch(world, progress=progress)
                self.assertEqual(hits, [])
                self.assertEqual([(step["op"], block_cell(step["pos"])) for step in steps],
                                 [("move_to", (0, 64, 3)), ("move_to", (0, 64, 0))])
                self.assertTrue(progress.advanced)
                self.assertEqual(progress.cut_cells, 0)
                self.assertIn((0, 65, 3), progress.known_air)
                self.assertNotIn((0, 64, 4), progress.known_air)

    def test_does_not_record_an_unconfirmed_batch_landing(self):
        class ShortLanding(OpenCorridorWorld):
            def move_to(self, *args, pos, **kwargs):
                return super().move_to(*args, pos=[pos[0], pos[1], pos[2] - 1], **kwargs)

        world, progress = ShortLanding({}), BranchProgress()
        edges = []
        with self.assertRaises(MineStepUnsafe):
            self.run_branch(world, progress=progress, on_landing=lambda a, b: edges.append((a, b)))
        self.assertEqual(edges, [])
        self.assertNotIn((0, 64, 8), progress.known_air)
        self.assertFalse(any(op == "dig" for op, _ in world.calls))


class DescentFluidTests(unittest.TestCase):
    origin = (0, 64, 0)
    landing = (1, 63, 0)
    water = (1, 65, 0)

    def world(self, *, floor="stone", stock=5):
        return GridWorld(blocks={(0, 63, 0): floor, self.water: "water"},
                         items={"cobblestone": stock})

    def plug(self, world, *, protected=(), budget=6, guard=None):
        ex, state = world.session()
        return drive(mine_shaft.plug_descent_fluids(
            ex, state, self.origin, self.landing, protected=protected, max_blocks=budget, guard=guard,
        ), ex)

    def scoop_world(self, *, stock=10, filled=0, level=0, source=water):
        flow = (1, 64, 0)
        world = ScriptedWorld(blocks={(0, 63, 0): "stone", source: "water", flow: "water"},
                              items={"cobblestone": stock, "bucket": 1, "water_bucket": filled})
        get_block = world.get_block

        def observe(pos):
            block = get_block(pos)
            if block["name"] == "water":
                block["properties"] = {"level": level if tuple(pos) == source else 1}
            return block

        world.get_block = observe
        return world, flow

    def scoop(self, world, *, pos, item, **_):
        self.assertEqual((tuple(pos), item), (self.water, "bucket"))
        world.blocks.pop(self.water)
        world.items["bucket"] -= 1
        world.items["water_bucket"] += 1
        return {"target": pos, "used": {"bucket": 1}, "gained": {"water_bucket": 1}}

    def test_scoops_before_plug_budget_and_waits_for_flow_to_drain(self):
        for stock, budget in ((10, 6), (0, 0)):
            with self.subTest(stock=stock, budget=budget):
                world, flow = self.scoop_world(stock=stock)
                world.queue("interact", self.scoop)

                def drain(_):
                    if self.water not in world.blocks:
                        world.blocks.pop(flow)

                with patch.object(mine_shaft, "sleep", drain):
                    steps = self.plug(world, budget=budget)
                self.assertEqual([step["op"] for step in steps], ["scoop_water"])
                self.assertEqual((world.items["bucket"], world.items["water_bucket"]), (0, 1))
                self.assertEqual(world.items["cobblestone"], stock)
                self.assertNotIn(flow, world.blocks)

    def test_plugs_residual_flow_after_scoop(self):
        world, flow = self.scoop_world()
        world.queue("interact", self.scoop)
        with patch.object(mine_shaft, "sleep"):
            steps = self.plug(world)
        self.assertEqual([step["op"] for step in steps], ["scoop_water", "place"])
        self.assertEqual(world.blocks[flow], "cobblestone")

    def test_existing_water_bucket_or_only_flow_uses_plugs(self):
        for filled, level in ((1, 0), (0, 2)):
            with self.subTest(filled=filled, level=level):
                world, flow = self.scoop_world(filled=filled, level=level)
                with patch.object(mine_shaft, "sleep"):
                    steps = self.plug(world)
                self.assertEqual([step["op"] for step in steps], ["place", "place"])
                self.assertEqual([world.blocks[cell] for cell in (self.water, flow)], ["cobblestone"] * 2)
                self.assertEqual((world.items["bucket"], world.items["water_bucket"]), (1, filled))

    def test_unisolated_lava_next_to_source_prevents_scoop(self):
        for source, lava in ((self.water, (1, 66, 0)), ((1, 65, 1), (1, 66, 1))):
            with self.subTest(lava=lava):
                world, _ = self.scoop_world(source=source)
                world.blocks[lava] = "lava"
                with patch.object(mine_shaft, "sleep"):
                    steps = self.plug(world)
                self.assertNotIn("scoop_water", [step["op"] for step in steps])
                self.assertEqual(world.blocks[lava], "lava")
                self.assertEqual((world.items["bucket"], world.items["water_bucket"]), (1, 0))

    def test_does_not_scoop_through_rock_or_from_wet_footing(self):
        source = (2, 65, 0)
        world, _ = self.scoop_world(source=source)
        world.blocks[1, 65, 0] = "stone"
        self.plug(world)
        self.assertEqual(world.blocks[source], "water")

        world, _ = self.scoop_world()
        world.st["in_water"] = True
        steps = self.plug(world)
        self.assertEqual(steps[-1]["result"]["why"], "stance")
        self.assertEqual(world.blocks[self.water], "water")

    def test_failed_or_unconfirmed_scoop_falls_back_to_plugs(self):
        for receipt in (ApiError("cannot_interact", "water not collected"),
                        {"changed": True, "used": {"bucket": 1}, "gained": {"water_bucket": 1}}):
            with self.subTest(receipt=receipt):
                world, flow = self.scoop_world()
                world.queue("interact", receipt)
                with patch.object(mine_shaft, "sleep"):
                    steps = self.plug(world)
                self.assertEqual([step["op"] for step in steps], ["scoop_water", "place", "place"])
                self.assertEqual([world.blocks[cell] for cell in (self.water, flow)], ["cobblestone"] * 2)

    def test_plug_skip_reasons_leave_target_untouched(self):
        for why in ("no_stock", "budget", "protected", "stance", "lava_isolation",
                    "guard", "overlap", "reach", "no_item", "verify"):
            with self.subTest(why=why):
                stock = 0 if why == "no_stock" else 5
                budget = 0 if why == "budget" else 6
                world = self.world(floor="air" if why == "stance" else "stone", stock=stock)
                cell, liquid = self.water, "lava" if why == "lava_isolation" else "water"
                if why == "overlap":
                    world.st["pos"][0] = 0.85
                if why == "reach":
                    # The tread and the wall conceal the lowest cut from both positions.
                    cell = self.landing
                    world.blocks[1, 64, 0] = world.blocks[self.water] = "stone"
                world.blocks[cell] = liquid
                if why in ("no_item", "verify"):
                    def place(item, pos, **kwargs):
                        if why == "no_item":
                            world.items[item] = 0
                            raise ApiError("missing_item", item)
                        return {"placed": item}  # Receipt without the block changing.
                    world.place = place
                steps = self.plug(world, budget=budget,
                                  protected=(cell,) if why == "protected" else (),
                                  guard=(lambda *_: False) if why == "guard" else None)
                attempted = why in ("no_item", "verify")
                self.assertEqual([step["op"] for step in steps], ["place", "plug_skip"] if attempted else ["plug_skip"])
                self.assertEqual(steps[-1]["result"], {
                    "why": why, "landing": self.landing, "targets": 1,
                    "stock": 0 if why == "no_item" else stock,
                    "remaining": budget - attempted,
                })
                self.assertEqual(world.blocks[cell], liquid)

    def test_plugs_from_dry_gravel_sand_or_stair_footing(self):
        for floor in ("dirt", "gravel", "sand", "stone_brick_stairs"):
            with self.subTest(floor=floor):
                world = self.world(floor=floor)
                steps = self.plug(world)
                self.assertEqual([step["op"] for step in steps], ["place"])
                self.assertEqual(world.blocks[self.water], "cobblestone")
                self.assertEqual(world.blocks[0, 63, 0], floor)

    def test_waterlogged_stair_is_not_a_dry_plug_footing(self):
        world = self.world(floor="stone_brick_stairs")
        get_block = world.get_block

        def observe(pos):
            block = get_block(pos)
            if block["name"] == "stone_brick_stairs":
                block["properties"] = {"waterlogged": True}
            return block

        world.get_block = observe
        steps = self.plug(world)
        self.assertEqual([(step["op"], step["result"]["why"]) for step in steps], [("plug_skip", "stance")])
        self.assertEqual(world.blocks[self.water], "water")

    def test_gateway_reach_miss_retries_from_same_tread(self):
        world = self.world()
        place = world.place

        def place_from_back(item, pos, **kwargs):
            if world.st["pos"][0] >= 0.5:
                raise ApiError("out_of_reach", "placement face blocked from this position")
            return place(item, pos, **kwargs)

        world.place = place_from_back
        steps = self.plug(world, budget=2)
        self.assertEqual([step["op"] for step in steps], ["place", "move_to", "place"])
        self.assertEqual(block_cell(world.st["pos"]), self.origin)
        self.assertEqual(world.blocks[self.water], "cobblestone")
        self.assertEqual(world.items["cobblestone"], 4)

    def test_over_stock_plugs_source_and_waits_for_flow_recheck(self):
        for drains in (True, False):
            with self.subTest(drains=drains):
                world = self.world()
                flows = {(1, 64, 0), (1, 63, 0), (2, 64, 0), (2, 65, 0),
                         (1, 65, 1), (1, 65, -1), (2, 63, 0)}
                world.blocks.update(dict.fromkeys(flows, "water"))
                get_block = world.get_block

                def observe(pos):
                    block = get_block(pos)
                    if block["name"] == "water":
                        block["properties"] = {"level": "0" if tuple(pos) == self.water else 1}
                    return block

                def update_flow(_):
                    if drains and world.blocks[self.water] == "cobblestone":
                        for cell in flows:
                            world.blocks[cell] = "air"

                world.get_block = observe
                with patch.object(mine_shaft, "sleep", update_flow):
                    steps = self.plug(world)
                self.assertEqual([tuple(step["pos"]) for step in steps if step["op"] == "place"], [self.water])
                skips = [step["result"] for step in steps if step["op"] == "plug_skip"]
                self.assertEqual(skips, [] if drains else [{
                    "why": "budget", "landing": self.landing, "targets": 7, "stock": 4, "remaining": 5,
                }])
                self.assertTrue(all(world.blocks[cell] == ("air" if drains else "water") for cell in flows))


class SavedShaftEntryTests(unittest.TestCase):
    route = [(x, 70 - x, 0) for x in range(20)]

    def shaft(self, changes, *, start=0):
        blocks = {(x, y - 1, z): "stone" for x, y, z in self.route}
        blocks.update(changes)
        x, y, z = self.route[start]
        world = GridWorld(pos=(x + 0.5, y, z + 0.5), blocks=blocks, items={"stone_pickaxe": 1})
        ex, state = world.session()
        memo_for(state).set_mine_shaft(self.route[0], lowest_pos=self.route[-1], lowest_y=self.route[-1][1],
                                       heading=(1, 0), route=self.route)
        return world, ex, state

    def test_reopens_third_tread_of_saved_route_and_keeps_descending(self):
        blocked = self.route[2]
        world, ex, state = self.shaft({blocked: "cobblestone"})
        steps = drive(mine_shaft.navigate_to_shaft(ex, state, target_y=self.route[-1][1]), ex)
        self.assertNotIn("shaft_nav_fallback", [step["op"] for step in steps])
        self.assertEqual([tuple(step["pos"]) for step in steps if step["op"] == "dig"], [blocked])
        self.assertIn(self.route[3], [block_cell(step["pos"]) for step in steps if step["op"] == "move_to"])
        self.assertEqual(block_cell(world.st["pos"]), self.route[-1])
        self.assertEqual(mine_shaft.saved_shaft_route(memo_for(state).get_mine_shaft()), self.route)

    def test_reopens_two_consecutive_treads_including_snow_in_descent_headroom(self):
        x, y, z = self.route[1]
        snow = (x, y + 2, z)
        blocked = self.route[2]
        world, ex, state = self.shaft({snow: "snow", blocked: "gravel"})
        steps = drive(mine_shaft.navigate_to_shaft(ex, state, target_y=self.route[-1][1]), ex)
        self.assertEqual([tuple(step["pos"]) for step in steps if step["op"] == "dig"], [snow, blocked])
        self.assertEqual(block_cell(world.st["pos"]), self.route[-1])

    def test_unrepairable_or_deep_obstruction_preserves_fallback(self):
        x, y, z = first = self.route[1]
        for start, changes in (
            (0, {first: "bedrock"}),
            (0, {first: "water"}),
            (0, {first: "cobblestone", (x, y, z + 1): "lava"}),
            (0, {first: "cobblestone", (x, y - 1, z): "air"}),
            (0, {cell: "cobblestone" for cell in self.route[1:4]}),
            (6, {self.route[7]: "cobblestone"}),
        ):
            with self.subTest(start=start, changes=changes):
                world, ex, state = self.shaft(changes, start=start)
                steps = drive(mine_shaft.navigate_to_shaft(ex, state, target_y=self.route[-1][1]), ex)
                self.assertEqual(steps[-1]["op"], "shaft_nav_fallback")
                self.assertEqual(ex.acts, [])
                self.assertEqual(block_cell(world.st["pos"]), self.route[start])

    def test_preemption_after_cut_stops_before_descending(self):
        world, ex, state = self.shaft({self.route[1]: "cobblestone"})
        dig = world.dig

        def preempt_after_dig(*args, **kwargs):
            result = dig(*args, **kwargs)
            ex._preempt_epoch += 1
            return result

        with patch.object(world, "dig", side_effect=preempt_after_dig):
            with self.assertRaisesRegex(Replan, "抢占"):
                drive(mine_shaft.navigate_to_shaft(ex, state, target_y=self.route[-1][1]), ex)
        self.assertEqual(ex.acts, ["dig"])
        self.assertEqual(block_cell(world.st["pos"]), self.route[0])


class GravelSweepTests(unittest.TestCase):
    class FallingRoof(GridWorld):
        target = (1, 64, 0)
        roof = (1, 65, 0)

        def __init__(self, material):
            super().__init__(blocks={(0, 63, 0): "stone", (1, 63, 0): "stone",
                                     self.target: "gravel", self.roof: material})
            self.st["dimension"] = "overworld"
            self.falling = None

        def find_blocks(self, **kwargs):
            return {"blocks": [{"name": "gravel", "pos": self.target}]}

        def get_entities(self, radius, types=None):
            if types == ["falling_block"]:
                return {"entities": [{"name": "falling_block", "pos": [1.5, 64.8, 0.5]}] if self.falling else []}
            return {"entities": [{"id": 1, "name": "item", "item": "gravel", "pos": [1.5, 64, 0.5]}]}

        def dig(self, pos, *args, **kwargs):
            result = super().dig(pos, *args, **kwargs)
            if tuple(pos) == self.target and self.roof in self.blocks:
                self.falling = self.blocks.pop(self.roof)
            return result

        def settle(self, _seconds):
            if self.falling:
                self.blocks[self.target], self.falling = self.falling, None

        def move_to(self, *args, pos=None, **kwargs):
            if block_cell(pos) == self.target:
                if self.falling or self.target in self.blocks:
                    raise AssertionError("pickup entered the column before it settled and was cleared")
                self.items["gravel"] = 1
            return super().move_to(*args, pos=pos, **kwargs)

    def test_clears_refilled_gravel_or_sand_before_pickup(self):
        for material in ("gravel", "sand"):
            with self.subTest(material=material):
                world = self.FallingRoof(material)
                ex, state = world.session()
                with patch("mcagent.skills.gravel.sleep", side_effect=world.settle):
                    steps = drive(GravelSweep().collect(ex, state, state.st), ex)
                self.assertEqual([step["op"] for step in steps], ["dig", "dig", "move_to", "move_to"])
                self.assertEqual([tuple(step["pos"]) for step in steps[:2]], [world.target] * 2)
                self.assertEqual(state.count("gravel"), 1)
                self.assertEqual(block_cell(state.pos), (0, 64, 0))

    def test_does_not_enter_column_while_roof_keeps_falling(self):
        world = self.FallingRoof("sand")
        ex, state = world.session()
        with patch("mcagent.skills.gravel.sleep"):
            with self.assertRaisesRegex(Replan, "落稳"):
                drive(GravelSweep().collect(ex, state, state.st), ex)
        self.assertEqual(ex.acts, ["dig"])
        self.assertEqual(block_cell(state.pos), (0, 64, 0))


class MineShaftTests(unittest.TestCase):
    def test_horizontal_step_enters_each_newly_cut_cell(self):
        ranges = []

        class NearStoppingWorld(GridWorld):
            def move_to(self, *args, rng=1, pos=None, **kwargs):
                ranges.append(rng)
                # API §4.1：宽松移动在距离内可原地返回成功，即使还在上一格。
                dist = math.dist(self.st["pos"], pos)
                if rng >= 1 and dist <= rng:
                    return {"pos": list(self.st["pos"]), "dist": dist}
                return super().move_to(*args, rng=rng, pos=pos, **kwargs)

        blocks = {
            (x, y, z): "stone"
            for x in range(25599, 25604)
            for y in range(15, 19)
            for z in range(25592, 25595)
        }
        del blocks[25602, 16, 25593], blocks[25602, 17, 25593]
        world = NearStoppingWorld(pos=(25602.3, 16, 25593.5), blocks=blocks, items={"stone_pickaxe": 1})
        ex, state = world.session()

        for target in ((25601, 16, 25593), (25600, 16, 25593)):
            steps = drive(horizontal_step(ex, state, target), ex)
            self.assertEqual(block_cell(world.status()["pos"]), target)
            self.assertEqual([s["op"] for s in steps if s["op"] != "equip"], ["dig", "dig", "move_to"])
        self.assertEqual(len(ranges), 2)
        self.assertTrue(all(rng <= 0.3 for rng in ranges), ranges)

    def test_guarded_step_allows_wall_or_vertical_gap(self):
        for mob, wall in (((0.5, 64, -6.7), True), ((0.5, 60, -5.5), False), ((0.5, 68, -5.5), False)):
            with self.subTest(mob=mob, wall=wall):
                world = BranchWorld(mob=mob, wall=wall)
                ex, state = world.session()
                steps = drive(guarded_step(ex, state), ex)
                self.assertEqual(block_cell(world.st["pos"]), (1, 64, 0))
                self.assertEqual([s["op"] for s in steps if s["op"] != "equip"], ["dig", "dig", "move_to"])

    def test_guarded_step_stops_for_hostile_with_direct_access(self):
        world = BranchWorld(mob=(0.5, 64, -6.7))
        ex, state = world.session()
        with self.assertRaisesRegex(Replan, "直通近敌"):
            drive(guarded_step(ex, state), ex)
        self.assertEqual(ex.acts, [])

    def test_guarded_step_retries_empty_status_after_a_cut(self):
        class BriefStatusGapWorld(BranchWorld):
            def dig(self, *args, **kwargs):
                result = super().dig(*args, **kwargs)
                self.empty_status_reads = 1
                return result

        world = BriefStatusGapWorld()
        ex, state = world.session()
        steps = drive(guarded_step(ex, state), ex)
        self.assertEqual(block_cell(world.st["pos"]), (1, 64, 0))
        self.assertEqual([s["op"] for s in steps if s["op"] != "equip"], ["dig", "dig", "move_to"])

    def test_guarded_step_without_status_does_not_mine(self):
        world = BranchWorld()
        ex, state = world.session()
        world.empty_status_reads = 2
        with self.assertRaisesRegex(Replan, "/status 补读"):
            drive(guarded_step(ex, state), ex)
        self.assertEqual(ex.acts, [])

    def test_guarded_step_stops_if_safety_or_footing_changes_before_cut(self):
        for hazard, reason in (
            ("preempt", "安全抢占"), ("urgent", "安全抢占"), ("hurt", "受伤"),
            ("airborne", "干燥落地"), ("support", "脚下支撑"),
        ):
            with self.subTest(hazard=hazard):
                world = BranchWorld(mob=(0.5, 64, -6.7), wall=True)
                ex, state = world.session()

                def before_dig(_):
                    if hazard == "preempt":
                        ex._preempt_epoch += 1
                    elif hazard == "urgent":
                        state.set_safety_intent({"severity": "urgent", "kind": "flee"})
                    elif hazard == "hurt":
                        state.last_hurt_at = time.monotonic()
                        state.last_hurt_info = {"source": "mob"}
                    elif hazard == "airborne":
                        world.st["on_ground"] = False
                    else:
                        del world.blocks[0, 63, 0]
                    yield from ()

                with self.assertRaisesRegex(Replan, reason):
                    drive(guarded_step(ex, state, before_dig), ex)
                self.assertEqual(ex.acts, [])

    def test_unreachable_coal_at_first_scan_does_not_stop_or_retry_during_both_ribs(self):
        for code, pos in (("path_not_found", None), ("path_not_found", [0.2, 16, 0.5]),
                          ("out_of_reach", None)):
            with self.subTest(code=code, pos=pos):
                world = CoalDetourWorld(ApiError(code))
                if pos is not None:
                    world.on_failure = lambda: world.st.update(pos=pos)
                ex, state = world.session()

                steps = drive(branch_mine_level(
                    ex, state, level_y=16, target_ores=("iron_ore",), bonus_ores=("coal_ore",),
                    track_primary_shaft=False,
                ), ex)

                self.assertEqual(steps[0]["error_code"], code)
                self.assertEqual(world.failed_approaches, [(0, 16, 0)])
                digs = {tuple(step["pos"]) for step in steps if step["op"] == "dig"}
                self.assertLessEqual({(0, y, sign * n) for n in range(1, 17)
                                      for sign in (-1, 1) for y in (16, 17)}, digs)
                self.assertEqual(world.blocks[world.coal], "coal_ore")

    def test_coal_approach_failure_never_resumes_cutting_from_a_different_cell(self):
        world = CoalDetourWorld(ApiError("path_not_found"))
        world.on_failure = lambda: world.st.update(pos=[-0.5, 16, 0.5])
        ex, state = world.session()

        with self.assertRaises(Replan):
            drive(branch_mine_level(
                ex, state, level_y=16, target_ores=("iron_ore",), bonus_ores=("coal_ore",),
                track_primary_shaft=False,
            ), ex)

        self.assertEqual(ex.acts, ["move_to"])

    def test_coal_approach_failure_preserves_safety_interruption(self):
        world = CoalDetourWorld(ApiError("path_not_found", extra={"cause": "hurt"}))
        ex, state = world.session()

        with self.assertRaises(Replan) as raised:
            drive(branch_mine_level(
                ex, state, level_y=16, target_ores=("iron_ore",), bonus_ores=("coal_ore",),
                track_primary_shaft=False,
            ), ex)

        self.assertEqual(failure(raised.exception)[1]["cause"], "hurt")
        self.assertEqual(ex.acts, ["move_to"])
