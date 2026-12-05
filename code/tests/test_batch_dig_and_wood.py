"""Batch sequencing and navigation fault injection; no pickup-physics simulation."""
import unittest
from unittest.mock import patch

from mcagent.client import ApiError
from mcagent.loop.starter_skills import GatherWood, MineStone, reset_world_memo
from mcagent.runtime import EnvBlocked, Replan
from mcagent.skills import nav
from mcagent.skills.batch_dig import batch_dig_and_collect
from mcagent.skills.testing import drive
from mcagent.skills.voxel_cache import voxel_cache_for
from mcagent.skills.world_memo import memo_for
from tests.test_loop_soak import RichGridWorld


class BatchWorld(RichGridWorld):
    def __init__(self, blocks, *, items=None, remaining=25):
        super().__init__(blocks=blocks, items=items)
        if self.items.get("wooden_pickaxe"):
            self.st["held"] = {"name": "wooden_pickaxe", "durability": [remaining, 59]}
        self.digs = []
        self.moves = []
        self.drop_observations = 0
        self.inventory_reads = []
        self.visible_drops = []
        self.move_failures = {}
        self.dig_failures = {}
        self.extra_cobble_on_collect = {}
        self.cobble_on_move = {}

    def inventory(self, timeout=10):
        self.inventory_reads.append(len(self.digs))
        return {**super().inventory(timeout), "held": self.st.get("held")}

    def dig(self, pos, collect=True, *, stop_on=None):
        cell = tuple(pos)
        self.digs.append((cell, collect))
        if cell in self.dig_failures:
            raise ApiError(self.dig_failures[cell], "injected dig failure")
        result = super().dig(pos, collect=collect, stop_on=stop_on)
        if held := self.st.get("held"):
            result["tool"] = held["name"]
        if collect and cell in self.extra_cobble_on_collect:
            self.items["cobblestone"] += self.extra_cobble_on_collect[cell]
        return result

    def move_to(self, x=None, z=None, y=None, entity_id=None, rng=1, pos=None, timeout=None, *, stop_on=None):
        target = tuple(pos) if pos is not None else entity_id
        self.moves.append((target, timeout))
        if target in self.move_failures:
            raise ApiError(self.move_failures[target], "injected move failure")
        if entity_id is not None:
            if entity_id in self.cobble_on_move:
                self.items["cobblestone"] = self.cobble_on_move[entity_id]
            return {"pos": list(self.st["pos"])}
        return super().move_to(x, z, y, entity_id, rng, pos, timeout, stop_on=stop_on)

    def get_entities(self, radius=32, types=None):
        self.drop_observations += 1
        return {"entities": self.visible_drops}


class BatchDigAndWoodTests(unittest.TestCase):
    def setUp(self):
        reset_world_memo()
        self.addCleanup(reset_world_memo)

    def test_completed_batches_including_singleton_do_not_look_for_drops(self):
        cells = [(2, 64, z) for z in (-2, -1, 0, 1, 2)]
        world = BatchWorld(dict.fromkeys(cells, "stone"))
        world.visible_drops = [{"id": 17, "item": "cobblestonex1", "pos": [2.5, 64, 0.5]}]
        ex, state = world.session()
        steps = drive(batch_dig_and_collect(ex, state, cells), ex)
        self.assertEqual(world.digs, list(zip(cells, (False, False, False, True, True))))
        self.assertEqual(ex.acts, [step["op"] for step in steps])
        self.assertEqual(world.drop_observations, 0)
        self.assertEqual(world.moves, [])

    def test_live_occlusion_interrupts_batch_and_pickup_has_one_short_attempt(self):
        first, last = (1, 65, 0), (3, 65, 0)
        world = BatchWorld(dict.fromkeys((first, last), "stone"))
        world.visible_drops = [
            {"id": 16, "item": "dirtx1", "pos": [1.25, 65, 0.5]},
            {"id": 17, "item": "cobblestonex1", "pos": [1.5, 65, 0.5]},
            {"id": 18, "item": "cobblestonex1", "pos": [1.6, 65, 0.5]},
        ]
        world.move_failures[17] = "timeout"
        ex, state = world.session()
        flow = batch_dig_and_collect(ex, state, [first, last])
        self.assertEqual(next(flow)["op"], "dig")
        world.blocks[(2, 65, 0)] = "obsidian"
        steps = drive(flow, ex)
        self.assertEqual(world.digs, [(first, False)])
        self.assertEqual(world.moves, [(17, 1.5)])
        self.assertEqual([(s["op"], s["error_code"]) for s in steps], [("move_to", "timeout")])

    def test_failed_final_dig_yields_before_pickup_and_preserves_error(self):
        first, last = (1, 65, 0), (2, 65, 0)
        world = BatchWorld(dict.fromkeys((first, last), "stone"))
        world.dig_failures[last] = "out_of_reach"
        world.visible_drops = [{"id": 17, "item": "cobblestonex1", "pos": [1.5, 65, 0.5]}]
        world.cobble_on_move[17] = 1
        ex, state = world.session()
        flow = batch_dig_and_collect(ex, state, [first, last])
        self.assertEqual(next(flow)["op"], "dig")
        self.assertEqual(next(flow)["error_code"], "out_of_reach")
        self.assertEqual(world.moves, [])
        state.refresh_inventory(world)
        self.assertEqual(state.count("cobblestone"), 0)
        self.assertEqual(next(flow)["op"], "move_to")
        self.assertEqual(world.moves, [(17, 1.5)])
        with self.assertRaisesRegex(Replan, "out_of_reach"):
            next(flow)
        state.refresh_inventory(world)
        self.assertEqual(state.count("cobblestone"), 1)

    def test_safety_interrupt_on_last_dig_does_not_chase_prefix(self):
        first, last = (1, 65, 0), (2, 65, 0)
        world = BatchWorld(dict.fromkeys((first, last), "stone"))
        world.dig_failures[last] = "interrupted"
        ex, state = world.session()
        with self.assertRaisesRegex(Replan, "interrupted"):
            drive(batch_dig_and_collect(ex, state, [first, last]), ex)
        self.assertEqual(world.digs, [(first, False), (last, True)])
        self.assertEqual(world.drop_observations, 0)

    def test_stone_batches_an_exposed_chain_whose_far_cells_are_initially_occluded(self):
        face = [(x, 65, 0) for x in range(1, 5)]
        unsafe = [(0, 63, 0), (1, 65, 1)]
        world = BatchWorld({**dict.fromkeys(face + unsafe, "stone"), (1, 64, 1): "lava"},
                           items={"wooden_pickaxe": 1})
        world.st["held"] = {"name": "wooden_pickaxe", "durability_used": 34}
        world.extra_cobble_on_collect[face[-1]] = 3
        ex, state = world.session()
        drive(MineStone(count=4), ex, state)
        self.assertEqual(world.digs, list(zip(face, (False, False, False, True))))
        self.assertFalse(set(world.inventory_reads) & {1, 2, 3})
        self.assertEqual(state.count("cobblestone"), 4)
        self.assertTrue(all(pos in world.blocks for pos in unsafe))

    def test_stone_skips_the_nearest_camp_support(self):
        support, spare = (1, 64, 0), (0, 64, 3)
        for station in ("chest", "crafting_table", "furnace", "red_bed"):
            with self.subTest(station=station):
                world = BatchWorld({support: "stone", spare: "stone", (1, 65, 0): station},
                                   items={"wooden_pickaxe": 1})
                ex, state = world.session()

                drive(MineStone(count=1), ex, state)

                self.assertEqual(world.digs, [(spare, True)])
                self.assertEqual(state.count("cobblestone"), 1)

    def test_stone_does_not_clear_camp_support_to_reach_another_target(self):
        support, hidden, spare = (1, 65, 0), (2, 65, 0), (0, 65, 3)
        world = BatchWorld({**dict.fromkeys((support, hidden, spare), "stone"), (1, 66, 0): "chest"},
                           items={"wooden_pickaxe": 1})
        world.move_failures[hidden] = "path_not_found"
        ex, state = world.session()

        drive(MineStone(count=1), ex, state)

        self.assertEqual(world.digs, [(spare, True)])
        self.assertEqual(state.count("cobblestone"), 1)

    def test_stone_excludes_camp_support_when_expanding_a_batch(self):
        first, support, spare = (1, 65, 0), (2, 65, 0), (0, 65, 3)
        world = BatchWorld({**dict.fromkeys((first, support, spare), "stone"), (2, 66, 0): "chest"},
                           items={"wooden_pickaxe": 1})
        ex, state = world.session()

        drive(MineStone(count=2), ex, state)

        self.assertEqual(world.digs, [(first, True), (spare, True)])
        self.assertEqual(state.count("cobblestone"), 2)

    def test_stone_cools_failed_cell_after_recovery_retry_and_digs_alternative(self):
        first, spare, next_spare = (2, 64, 0), (0, 65, 3), (0, 65, 4)
        world = BatchWorld({first: "stone", spare: "stone", (0, 63, 0): "dirt", (1, 63, 0): "dirt"},
                           items={"wooden_pickaxe": 1})
        world.dig_failures[first] = "dig_unconfirmed"
        ex, state = world.session()

        drive(MineStone(count=1), ex, state)

        self.assertEqual(world.digs, [(first, True), (first, True), (spare, True)])
        self.assertEqual(state.count("cobblestone"), 1)
        self.assertTrue(voxel_cache_for(state).is_unreachable(
            "mine_stone", first, dimension="overworld", stance_cell=(1, 64, 0),
        ))
        world.blocks[next_spare] = "stone"
        drive(MineStone(count=1), ex, state)
        self.assertEqual(world.digs[3:], [(next_spare, True)])
        self.assertEqual(state.count("cobblestone"), 2)

    def test_stone_preserves_unconfirmed_error_when_no_candidate_remains(self):
        first = (1, 63, 0)
        world = BatchWorld({first: "stone", (1, 62, 0): "dirt"}, items={"wooden_pickaxe": 1})
        world.dig_failures[first] = "dig_unconfirmed"
        ex, state = world.session()

        with self.assertRaisesRegex(Replan, "dig_unconfirmed"):
            drive(MineStone(count=1), ex, state)
        with self.assertRaises(EnvBlocked):
            drive(MineStone(count=1), ex, state)
        self.assertEqual(world.digs, [(first, True)])

    def test_stone_keeps_collected_prefix_when_batch_tail_is_unconfirmed(self):
        first, last = (1, 65, 0), (2, 65, 0)
        world = BatchWorld(dict.fromkeys((first, last), "stone"), items={"wooden_pickaxe": 1})
        world.dig_failures[last] = "dig_unconfirmed"
        world.visible_drops = [{"id": 17, "item": "cobblestonex1", "pos": [1.5, 65, 0.5]}]
        world.cobble_on_move[17] = 1
        ex, state = world.session()

        drive(MineStone(count=2), ex, state)

        self.assertEqual(world.digs, [(first, False), (last, True)])
        self.assertEqual(state.count("cobblestone"), 1)
        self.assertTrue(voxel_cache_for(state).is_unreachable("mine_stone", last, stance_cell=(0, 64, 0)))
        self.assertFalse(voxel_cache_for(state).is_unreachable("mine_stone", first))

    def test_stone_collects_before_last_tool_use(self):
        first, second = (1, 65, 0), (2, 65, 0)
        world = BatchWorld(dict.fromkeys((first, second), "stone"),
                           items={"wooden_pickaxe": 1}, remaining=1)
        ex, state = world.session()
        skill = MineStone(count=2)
        self.assertFalse(skill.step(ex, state))
        self.assertEqual(world.digs, [(first, True)])
        skill.abort()

    def test_failed_high_log_does_not_cool_a_lower_log(self):
        high, low = (7, 68, 0), (7, 64, 0)
        stance = (6.5, 66, 0.5)
        world = BatchWorld({high: "oak_log", (7, 67, 0): "dirt", (6, 65, 0): "dirt"})
        world.move_failures[stance] = "read_timeout"
        ex, state = world.session()
        first = GatherWood(count=1)
        self.assertFalse(first.step(ex, state))
        self.assertEqual(first.last["error_code"], "read_timeout")
        first.abort()
        with self.assertRaisesRegex(Replan, "冷却"):
            drive(GatherWood(count=1), ex, state)
        world.blocks[low] = "oak_log"
        world.st["pos"] = [7.5, 64.0, 2.5]
        drive(GatherWood(count=1), ex, state)
        self.assertEqual(world.moves, [(stance, 10.0)])
        self.assertEqual(world.digs, [(low, True)])

    def test_wood_cools_single_dig_and_its_upper_trunk_even_after_finding_wood(self):
        first, upper, spare, later = (2, 64, 0), (2, 65, 0), (0, 64, 3), (0, 64, -3)
        world = BatchWorld({
            **dict.fromkeys((first, upper, spare), "birch_log"), (0, 63, 0): "dirt", (2, 63, 0): "dirt",
        })
        world.st["pos"] = [0.4, 64.0, 0.5]
        world.dig_failures[first] = "dig_unconfirmed"
        ex, state = world.session()

        drive(GatherWood(count=1), ex, state)

        self.assertEqual(world.moves, [((0.5, 64.0, 0.5), 3)])
        self.assertEqual(world.digs, [(first, True), (first, True), (spare, True)])
        self.assertEqual(state.count("birch_log"), 1)
        for cell in (first, upper):
            self.assertTrue(voxel_cache_for(state).is_unreachable(
                "gather_wood", cell, dimension="overworld", stance_cell=(0, 64, 0),
            ))
            self.assertTrue(memo_for(state).is_blocked(
                cell, dimension="overworld", category="wood", error_code="dig_unconfirmed",
            ))

        world.st["pos"] = [0.5, 64.0, -0.5]
        world.blocks[later] = "birch_log"
        drive(GatherWood(count=1), ex, state)
        self.assertEqual(world.digs[3:], [(later, True)])
        self.assertEqual(state.count("birch_log"), 2)

    def test_wood_batch_first_cut_retries_once_then_switches_trees(self):
        first, upper = (2, 64, 0), (2, 65, 0)
        spares = (0, 64, 3), (0, 64, -3)
        for night_start in (False, True):
            with self.subTest(night_start=night_start):
                world = BatchWorld({
                    **dict.fromkeys((first, upper, *spares), "birch_log"),
                    (0, 63, 0): "dirt", (2, 63, 0): "dirt",
                })
                world.st.update(time_of_day=14000, nearest_hostile=None)
                world.dig_failures[first] = "dig_unconfirmed"
                ex, state = world.session()

                drive(GatherWood(count=2, night_start=night_start), ex, state)

                self.assertEqual(world.moves, [((0.5, 64.0, 0.5), 3)])
                self.assertEqual(world.digs[:2], [(first, False), (first, False)])
                self.assertCountEqual(world.digs[2:], [(cell, True) for cell in spares])
                self.assertEqual(state.count("birch_log"), 2)
                self.assertTrue(memo_for(state).is_blocked(
                    first, dimension="overworld", category="wood", error_code="dig_unconfirmed",
                ))

    def test_wood_cools_exhausted_unconfirmed_log_even_from_another_stance(self):
        first = (2, 64, 0)
        world = BatchWorld({first: "oak_log", (0, 63, 0): "dirt", (1, 63, 0): "dirt"})
        world.dig_failures[first] = "dig_unconfirmed"
        ex, state = world.session()

        with self.assertRaisesRegex(Replan, "dig_unconfirmed"):
            drive(GatherWood(count=1), ex, state)
        self.assertTrue(memo_for(state).is_blocked(
            first, dimension="overworld", category="wood", error_code="dig_unconfirmed",
        ))

        world.st["pos"] = [0.5, 64.0, -0.5]
        with self.assertRaises(EnvBlocked):
            drive(GatherWood(count=1), ex, state)
        self.assertEqual(world.digs, [(first, True), (first, True)])

    def test_wood_keeps_per_log_collection_across_trunk_gaps(self):
        trunk = [(2, y, 0) for y in (64, 66, 68)]
        world = BatchWorld(dict.fromkeys(trunk, "oak_log"))
        ex, state = world.session()
        drive(GatherWood(count=3), ex, state)
        self.assertEqual(world.digs, [(pos, True) for pos in trunk])
        self.assertEqual(state.count("oak_log"), 3)
        self.assertEqual(world.drop_observations, 0)

    def test_relaxed_wood_route_reaches_second_log_after_stalled_cluster(self):
        first, same_cluster, second, third = (7, 64, 1), (8, 66, 0), (15, 66, 0), (22, 66, 0)
        world = BatchWorld(dict.fromkeys((first, same_cluster, second, third), "oak_log"))
        world.move_failures.update({first: "stalled", second: "stalled"})
        ex, state = world.session()
        cache = voxel_cache_for(state)
        with (patch.object(nav, "recover_move", return_value=iter(())) as recovery,
              patch.object(cache, "_clock", return_value=0.0) as clock):
            drive(GatherWood(count=1), ex, state)

            # 第一棵直达 stalled 后，放宽分段沿原木顶上的普通实心格接近并砍到第二棵。
            recovery.assert_called_once()
            self.assertEqual(world.digs, [(second, True)])
            self.assertEqual(state.count("oak_log"), 1)
            self.assertEqual(world.moves[0][0], first)
            self.assertIn((7.5, 65, 1.5), [pos for pos, _ in world.moves])
            self.assertIn((15.5, 66, 0.5), [pos for pos, _ in world.moves])
            self.assertTrue(all(0 < seconds <= 12 for _, seconds in world.moves))

            # 第一棵仍记录真正的 stalled 冷却；第二棵由放宽分段走到，不再误记。
            cache.clear_stance_blacklist_if_moved([100, 64, 100])
            clock.return_value = 119.9
            self.assertTrue(all(cache.is_unreachable("gather_wood", (first[0] + dx, first[1] + dy, first[2] + dz))
                                for dx in range(-2, 3) for dy in range(-4, 5) for dz in range(-2, 3)))
            self.assertFalse(cache.is_unreachable("gather_wood", third))
            clock.return_value = 120.0
            self.assertFalse(cache.is_unreachable("gather_wood", first))
            self.assertFalse(cache.is_unreachable("gather_wood", same_cluster))

    def test_stationary_stalled_log_cools_full_volume_for_120s_when_no_route_exists(self):
        target = (15, 66, 0)
        world = BatchWorld({target: "oak_log"})
        world.move_failures[target] = "stalled"
        ex, state = world.session()
        cache = voxel_cache_for(state)
        with (patch.object(nav, "recover_move", return_value=iter(())) as recovery,
              patch.object(cache, "_clock", return_value=0.0) as clock):
            with self.assertRaises(EnvBlocked) as caught:
                drive(GatherWood(count=1), ex, state)
            self.assertEqual(caught.exception.missing_predicate, "reachable_log_route")
            self.assertEqual(caught.exception.wake_on, "cell_or_inventory_changed")
            recovery.assert_called_once()
            self.assertEqual([pos for pos, _ in world.moves], [target])
            x, y, z = target
            cache.clear_stance_blacklist_if_moved([100, 64, 100])
            clock.return_value = 119.9
            self.assertTrue(all(cache.is_unreachable("gather_wood", (x + dx, y + dy, z + dz))
                                for dx in range(-2, 3) for dy in range(-4, 5) for dz in range(-2, 3)))
            clock.return_value = 120.0
            self.assertFalse(cache.is_unreachable("gather_wood", target))
