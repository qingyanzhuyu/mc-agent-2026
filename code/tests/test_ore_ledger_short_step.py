"""Offline contracts for the bounded, dry ore sweep and its walk-only route."""
from __future__ import annotations

import unittest

from mcagent.client import ApiError
from mcagent.runtime import Replan
from mcagent.skills.base import rec
from mcagent.skills.mine_return import record_mine_trail
from mcagent.skills.ore_ledger import (
    mine_reachable_ores_and_record,
    query_harvestable_memo_ores,
    record_ore_observations,
    walk_dry_ore_route,
)
from mcagent.skills.sightline import block_cell, eye_to_block_dist
from mcagent.skills.testing import GridWorld, drive
from mcagent.skills.world_memo import memo_for


class OreWorld(GridWorld):
    def __init__(self, blocks, *, floor=None, pos=(0.6, 64.0, 0.5), items=None):
        if floor is None:
            floor = dict.fromkeys(((x, 63, z) for x in range(-7, 8) for z in range(-7, 8)), "stone")
        super().__init__(pos=pos, blocks={**floor, **blocks}, items=items or {"stone_pickaxe": 1})
        self.st["dimension"] = "overworld"
        self.held = None
        self.waterlogged = set()
        self.unknown = set()
        self.digs = []
        self.drops = {}
        self.drop_on_ground = False
        self.refused_dig = None
        self.after_move = None
        self.after_equip = None
        self.after_dig = None

    def rows(self, *cells):
        return [{"name": self.blocks[cell], "pos": cell} for cell in cells]

    def find_blocks(self, **kwargs):
        raise AssertionError("Explicit observations must take precedence over scans")

    def get_blocks_batch(self, positions, **kwargs):
        return {tuple(pos): self.get_block(pos) for pos in positions}

    def get_block(self, pos):
        cell = tuple(pos)
        if cell in self.unknown:
            return {}
        block = super().get_block(pos)
        if cell in self.waterlogged:
            block["properties"] = {"waterlogged": True}
        return block

    def inventory(self, timeout=10):
        return {**super().inventory(timeout), "held": {"name": self.held} if self.held else None}

    def equip(self, item, slot="hand", *, stop_on=None):
        receipt = super().equip(item, slot, stop_on=stop_on)
        self.held = item
        if self.after_equip is not None:
            self.after_equip()
        return receipt

    def dig(self, pos, collect=True, *, stop_on=None):
        cell = tuple(pos)
        name = self.blocks[cell]
        self.digs.append((cell, collect, self.held))
        assert self.held in {"wooden_pickaxe", "stone_pickaxe", "iron_pickaxe"}
        if name == "iron_ore":
            assert self.held in {"stone_pickaxe", "iron_pickaxe"}
        if name == "diamond_ore":
            assert self.held == "iron_pickaxe"
        if not collect:
            assert eye_to_block_dist(self.st, cell) <= 4.2
        if cell == self.refused_dig:
            raise ApiError("protected_region", "ore is protected")
        receipt = super().dig(pos, collect=False, stop_on=stop_on)
        drop = {"iron_ore": "raw_iron", "diamond_ore": "diamond"}.get(name, "coal")
        if self.drop_on_ground and not collect:
            self.drops.setdefault((cell[0], 64, cell[2]), []).append(drop)
        else:
            self.items[drop] = self.items.get(drop, 0) + 1
            receipt["gained"] = {drop: 1}
        if self.after_dig is not None:
            self.after_dig(cell)
        return receipt

    def move_to(self, x=None, z=None, y=None, entity_id=None, rng=1, pos=None, timeout=None, *, stop_on=None):
        src, dst = block_cell(self.st["pos"]), block_cell(pos)
        assert src[1] == dst[1] and abs(src[0] - dst[0]) + abs(src[2] - dst[2]) == 1
        assert rng == 0 and 0 < timeout <= 5 and stop_on == ("hurt", "death")
        for bx, by, bz in (src, dst):
            assert self.get_block((bx, by, bz))["name"] == "air"
            assert self.get_block((bx, by + 1, bz))["name"] == "air"
            assert self.get_block((bx, by - 1, bz))["name"] in {"stone", "iron_ore"}
        receipt = super().move_to(pos=pos, rng=rng, timeout=timeout, stop_on=stop_on)
        for drop in self.drops.pop(dst, ()):
            self.items[drop] = self.items.get(drop, 0) + 1
        if self.after_move is not None:
            self.after_move(src, dst)
        return receipt


class OreLedgerShortStepTests(unittest.TestCase):
    def run_flow(self, generator, ex):
        result = []
        start = len(ex.acts)

        def flow():
            result.append((yield from generator))

        steps = drive(flow(), ex)
        self.assertEqual([step["op"] for step in steps], ex.acts[start:])
        return result[0], steps

    def sweep(self, world, *cells, **options):
        ex, state = world.session()
        count, steps = self.run_flow(
            mine_reachable_ores_and_record(ex, state, blocks=world.rows(*cells), **options), ex,
        )
        return count, steps, state

    def test_steps_collect_and_retrace_exact_entry_while_extending_connected_vein(self):
        seed, diagonal, diamond = (5, 65, 0), (5, 66, 1), (5, 65, -1)
        blocks = {seed: "coal_ore", diagonal: "deepslate_coal_ore", diamond: "diamond_ore"}
        self.assertEqual(self.sweep(OreWorld(blocks), seed)[:2], (0, []))

        origin = (0.6, 64.0, 0.5)
        world = OreWorld(blocks, pos=origin)
        world.drop_on_ground = True
        count, steps, state = self.sweep(world, seed, allow_step=True, allow_scan=True)
        self.assertEqual(count, 2)
        self.assertEqual(world.digs, [(seed, False, "stone_pickaxe"), (diagonal, False, "stone_pickaxe")])
        self.assertEqual(steps[0]["reason"], "ore_sweep_step")
        self.assertTrue(any(step.get("reason") == "ore_sweep_pickup" for step in steps))
        self.assertEqual(steps[-1]["reason"], "ore_sweep_return")
        self.assertEqual(tuple(world.st["pos"]), origin)
        self.assertGreaterEqual(state.count("coal"), 1)
        self.assertFalse(memo_for(state).query("coal_ore"))
        self.assertEqual(world.blocks[diamond], "diamond_ore")
        self.assertFalse(query_harvestable_memo_ores(state, ("diamond_ore",)))
        world.items["iron_pickaxe"] = 1
        state.invalidate_inventory()
        state.refresh_inventory(world)
        self.assertEqual(query_harvestable_memo_ores(state, ("diamond_ore",)), [("diamond_ore", diamond)])

    def test_default_collects_in_place_and_tier_gates_other_sightings(self):
        coal, iron = (2, 65, 0), (3, 65, 0)
        world = OreWorld({coal: "coal_ore", iron: "iron_ore"}, items={"wooden_pickaxe": 1})
        count, steps, state = self.sweep(world, coal, iron)
        self.assertEqual(count, 1)
        self.assertEqual([step["op"] for step in steps], ["equip", "dig"])
        self.assertEqual(world.digs, [(coal, True, "wooden_pickaxe")])
        self.assertEqual(state.count("coal"), 1)
        self.assertEqual(memo_for(state).query("iron_ore")[0].pos, iron)

    def test_in_place_dig_stops_after_safe_point_six_block_drift(self):
        first, other = (2, 65, 0), (0, 65, 3)
        for options in ({}, {"collect_in_place": False}):
            with self.subTest(options=options):
                world = OreWorld(dict.fromkeys((first, other), "coal_ore"))
                world.after_dig = lambda _: world.st.update(pos=[1.2, 64.0, 0.5])
                count, steps, state = self.sweep(world, first, other, **options)
                self.assertEqual(count, 1)
                self.assertEqual([step["op"] for step in steps], ["equip", "dig"])
                self.assertEqual(state.count("coal"), 1)
                self.assertEqual([ore.pos for ore in memo_for(state).query("coal_ore")], [other])

    def test_in_place_cut_in_step_mode_can_stop_on_next_dry_stair(self):
        ore = (2, 65, 0)
        world = OreWorld({ore: "coal_ore"}, pos=(0.4, 64.0, 0.5),
                         floor={(0, 63, 0): "stone", (1, 62, 0): "stone"})
        world.after_dig = lambda _: world.st.update(pos=[1.5, 63.0, 0.5])
        count, steps, state = self.sweep(world, ore, allow_step=True)
        self.assertEqual(count, 1)
        self.assertEqual([step["op"] for step in steps], ["equip", "dig"])
        self.assertEqual(block_cell(state.pos), (1, 63, 0))

    def test_in_place_drift_requires_safe_landing_and_unchanged_context(self):
        ore = (2, 65, 0)
        for condition in ("no_support", "falling", "water", "hurt", "dimension", "preempted"):
            with self.subTest(condition=condition):
                world = OreWorld({ore: "coal_ore"})
                ex, state = world.session()

                def after_dig(_):
                    world.st["pos"] = [1.2, 64.0, 0.5]
                    if condition == "no_support":
                        world.blocks.pop((1, 63, 0))
                    elif condition == "preempted":
                        ex._preempt_epoch += 1
                    else:
                        world.st.update({"falling": {"on_ground": False}, "water": {"in_water": True},
                                         "hurt": {"health": 19}, "dimension": {"dimension": "the_nether"}}[condition])

                world.after_dig = after_dig
                with self.assertRaises(Replan):
                    drive(mine_reachable_ores_and_record(
                        ex, state, blocks=world.rows(ore), collect_in_place=False,
                    ), ex)
                self.assertEqual(ex.acts, ["equip", "dig"])

    def test_drift_after_a_planned_step_does_not_skip_verified_return(self):
        ore = (5, 65, 0)
        world = OreWorld({ore: "coal_ore"})

        def after_dig(_):
            world.st["pos"][0] += 0.6

        world.after_dig = after_dig
        count, steps, state = self.sweep(world, ore, allow_step=True)
        self.assertEqual(count, 1)
        self.assertEqual([step["pos"] for step in steps if step.get("reason") == "ore_sweep_return"],
                         [[1.5, 64.0, 0.5], [0.6, 64.0, 0.5]])
        self.assertEqual(tuple(state.pos), (0.6, 64.0, 0.5))

    def test_covered_diagonal_is_not_mined_or_recorded(self):
        seed, hidden = (1, 65, 0), (2, 66, 1)
        blocks = dict.fromkeys(((1, 66, 1), (3, 66, 1), (2, 65, 1), (2, 67, 1), (2, 66, 0), (2, 66, 2)), "stone")
        blocks.update({seed: "coal_ore", hidden: "coal_ore"})
        world = OreWorld(blocks)
        count, _, state = self.sweep(world, seed, allow_step=True)
        self.assertEqual(count, 1)
        self.assertEqual(world.blocks[hidden], "coal_ore")
        self.assertFalse(memo_for(state).query("coal_ore"))

    def test_per_vein_and_overall_caps_are_independent(self):
        first, connected, separate = (1, 65, 0), (2, 65, 0), (0, 65, 3)
        blocks = dict.fromkeys((first, connected, separate), "coal_ore")
        world = OreWorld(blocks)
        self.assertEqual(self.sweep(world, first, separate, allow_step=True, vein_cap=1)[0], 2)
        self.assertEqual([cell for cell, _, _ in world.digs], [first, separate])
        world = OreWorld(blocks)
        self.assertEqual(self.sweep(world, first, separate, allow_step=True, max_mine=1)[0], 1)
        self.assertEqual([cell for cell, _, _ in world.digs], [first])

        blocks = {(x, 65, z): "coal_ore" for x in range(-2, 3) for z in range(3) if (x, z) != (0, 0)}
        world = OreWorld(blocks)
        self.assertEqual(self.sweep(world, first, allow_step=True, max_mine=20, vein_cap=20)[0], 12)
        self.assertEqual(len(world.digs), 12)

    def test_failed_dig_also_spends_the_overall_action_cap(self):
        seed, other = (1, 65, 0), (0, 65, 3)
        world = OreWorld(dict.fromkeys((seed, other), "coal_ore"))
        world.refused_dig = seed
        count, steps, _ = self.sweep(world, seed, other, allow_step=True, max_mine=1)
        self.assertEqual(count, 0)
        self.assertEqual(world.digs, [(seed, False, "stone_pickaxe")])
        self.assertEqual(steps[-1]["error_code"], "protected_region")

    def test_unverified_path_or_fluid_adjacency_never_moves_or_digs(self):
        far = (5, 65, 0)
        origin_floor = {(0, 63, 0): "stone"}
        self.assertEqual(self.sweep(OreWorld({far: "iron_ore"}, floor=origin_floor), far, allow_step=True)[:2], (0, []))
        self.assertEqual(self.sweep(OreWorld({far: "iron_ore"}), far, allow_step=True, step_radius=4.0)[:2], (0, []))
        near, face = (2, 65, 0), (2, 65, 1)
        obscured = OreWorld({near: "iron_ore", (1, 65, 0): "stone"}, floor=origin_floor)
        self.assertEqual(self.sweep(obscured, near, allow_step=True)[:2], (0, []))
        for hazard in ("water", "lava", "waterlogged", "unknown", "gravel"):
            with self.subTest(hazard=hazard):
                world = OreWorld({near: "iron_ore"})
                if hazard == "waterlogged":
                    world.blocks[face] = "oak_stairs"
                    world.waterlogged.add(face)
                elif hazard == "unknown":
                    world.unknown.add(face)
                elif hazard == "gravel":
                    world.blocks[(near[0], near[1] + 1, near[2])] = hazard
                else:
                    world.blocks[face] = hazard
                count, steps, state = self.sweep(world, near, allow_step=True)
                self.assertEqual((count, steps), (0, []))
                self.assertEqual(memo_for(state).query("iron_ore")[0].pos, near)

    def test_protects_off_center_and_recorded_return_footing(self):
        off_center, recorded = (-1, 63, 0), (2, 63, 0)
        world = OreWorld({off_center: "iron_ore", recorded: "iron_ore"}, pos=(0.2, 64.0, 0.5))
        ex, state = world.session()
        record_mine_trail(state, [(2.5, 66.0, 0.5), (2.5, 64.0, 0.5)], scope=state.world_scope())
        self.assertEqual(self.run_flow(mine_reachable_ores_and_record(
            ex, state, blocks=world.rows(off_center, recorded), allow_step=True,
        ), ex), (0, []))

    def test_revalidates_guard_and_equip_before_consuming_durability(self):
        ore, face = (2, 65, 0), (2, 65, 1)
        world = OreWorld({ore: "iron_ore"}, items={"stone_pickaxe": 1, "iron_pickaxe": 1})
        ex, state = world.session()

        def guard(cell):
            self.assertEqual(cell, ore)
            yield rec("equip", ex.equip("iron_pickaxe"))
            world.blocks[face] = "water"

        result, steps = self.run_flow(mine_reachable_ores_and_record(
            ex, state, blocks=world.rows(ore), allow_step=True, before_dig=guard,
        ), ex)
        self.assertEqual(result, 0)
        self.assertEqual([step["op"] for step in steps], ["equip"])
        self.assertFalse(world.digs)

        for options in ({}, {"allow_step": True}):
            with self.subTest(options=options):
                world = OreWorld({ore: "iron_ore"})
                world.after_equip = lambda: world.st.update(nearest_hostile={"dist": 7.9})
                result, steps, _ = self.sweep(world, ore, **options)
                self.assertEqual(result, 0)
                self.assertEqual([step["op"] for step in steps], ["equip"])
                self.assertFalse(world.digs)

    def test_memo_candidates_and_after_mine_use_refreshed_inventory(self):
        first, stale = (1, 65, 0), (2, 65, 0)
        world = OreWorld({first: "iron_ore"}, items={"stone_pickaxe": 1, "iron_pickaxe": 1})
        ex, state = world.session()
        record_ore_observations(state, (*world.rows(first), {"name": "iron_ore", "pos": stale}))
        hits = query_harvestable_memo_ores(state, ("iron_ore",))

        def after_mine():
            self.assertEqual(state.count("raw_iron"), 1)
            yield rec("equip", ex.equip("iron_pickaxe"))

        count, steps = self.run_flow(mine_reachable_ores_and_record(
            ex, state, candidates=hits, eligible_ores=("minecraft:iron_ore",),
            allowed_picks=("stone_pickaxe",), collect_in_place=False, after_mine=after_mine,
        ), ex)
        self.assertEqual(count, 1)
        self.assertEqual([step["op"] for step in steps], ["equip", "dig", "equip"])
        self.assertEqual(world.digs, [(first, False, "stone_pickaxe")])
        self.assertFalse(memo_for(state).query("iron_ore"))

    def test_after_mine_upgrade_and_before_dig_veto_use_new_tier(self):
        iron, diamond, coal = (1, 65, 0), (2, 65, 0), (1, 65, 1)
        world = OreWorld({iron: "iron_ore", diamond: "diamond_ore", coal: "coal_ore"})
        ex, state = world.session()
        prepared = []

        def before_dig(cell):
            prepared.append(cell)
            if cell == iron:
                yield rec("equip", ex.equip("stone_pickaxe"))
            return cell != coal

        def after_mine():
            if state.count("raw_iron") == 1 and state.count("iron_pickaxe") == 0:
                world.items["iron_pickaxe"] = 1
                yield rec("equip", ex.equip("iron_pickaxe"))

        count, _ = self.run_flow(mine_reachable_ores_and_record(
            ex, state, blocks=world.rows(iron, diamond, coal), allow_step=True,
            before_dig=before_dig, after_mine=after_mine,
        ), ex)
        self.assertEqual(count, 2)
        self.assertEqual(prepared, [iron, diamond, coal])
        self.assertEqual(world.digs, [(iron, False, "stone_pickaxe"), (diamond, False, "iron_pickaxe")])
        self.assertEqual(world.blocks[coal], "coal_ore")

    def test_no_pickup_option_does_not_walk_toward_a_drop(self):
        ore = (2, 65, 0)
        world = OreWorld({ore: "iron_ore"})
        world.drop_on_ground = True
        count, steps, state = self.sweep(world, ore, allow_step=True, collect_in_place=False)
        self.assertEqual(count, 1)
        self.assertEqual([step["op"] for step in steps], ["equip", "dig"])
        self.assertEqual(state.count("raw_iron"), 0)

    def test_lost_return_support_replans_instead_of_walking_blind(self):
        seed = (5, 65, 0)
        world = OreWorld({seed: "iron_ore"})
        world.after_dig = lambda _: world.blocks.pop((0, 63, 0))
        with self.assertRaisesRegex(Replan, "返回矿道起点"):
            self.sweep(world, seed, allow_step=True, max_mine=1)
        self.assertEqual([op for op, _ in world.calls], ["move_to", "equip", "dig"])

    def test_walk_only_marks_footing_and_rejects_unsafe_resume(self):
        world = OreWorld({})
        ex, state = world.session()
        protected = set()
        result, steps = self.run_flow(walk_dry_ore_route(ex, state, (2, 64, 0), floor_guard=protected), ex)
        self.assertTrue(result)
        self.assertEqual([step["op"] for step in steps], ["move_to", "move_to"])
        self.assertEqual(protected, {(0, 63, 0), (1, 63, 0), (2, 63, 0)})
        self.assertEqual(block_cell(world.st["pos"]), (2, 64, 0))
        self.assertFalse(self.run_flow(walk_dry_ore_route(ex, state, (1, 63, 0)), ex)[0])

        world = OreWorld({(5, 65, 0): "iron_ore"})
        ex, state = world.session()
        world.after_move = lambda _src, _dst: world.st.update(pos=[1.5, 63.0, 0.5])
        with self.assertRaises(Replan):
            drive(mine_reachable_ores_and_record(ex, state, blocks=world.rows((5, 65, 0)), allow_step=True), ex)
        self.assertEqual(ex.acts, ["move_to"])
        self.assertFalse(world.digs)

    def test_positive_route_reach_walks_to_eye_range_without_digging(self):
        target = (5, 65, 0)
        world = OreWorld({target: "iron_ore"})
        ex, state = world.session()
        reached, steps = self.run_flow(walk_dry_ore_route(ex, state, target, reach=4.5, max_radius=2), ex)
        self.assertTrue(reached)
        self.assertEqual([step["pos"] for step in steps], [[1.5, 64.0, 0.5]])
        self.assertEqual(world.blocks[target], "iron_ore")
