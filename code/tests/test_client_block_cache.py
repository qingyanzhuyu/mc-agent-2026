"""Offline block-cache traces across Client, Executor, and the State cache."""
from collections import Counter
from math import floor
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from mcagent.client import ApiError, Client, Config
from mcagent.runtime import Executor, Replan, State
from mcagent.skills.observations import observe_block
from mcagent.skills.voxel_cache import track_local_mutation, voxel_cache_for


class ClientBlockCacheTests(unittest.TestCase):
    def setUp(self):
        self.blocks = {}
        self.reads = Counter()
        self.status = {"ready": True, "alive": True, "dimension": "overworld", "pos": [-0.5, 64, 0.5]}
        self.receipts = {}
        self.now = 100.0
        self.client = Client(Config("http://example.invalid", "", "", block_cache_ttl_s=0.3))
        self.addCleanup(self.client.session.close)
        self.client.call = self.gateway
        self.state = State()
        self.ex = Executor(self.client, self.state, log=lambda *_: None)
        clock = patch("mcagent.client.time.monotonic", side_effect=lambda: self.now)
        clock.start()
        self.addCleanup(clock.stop)

    def gateway(self, route, body=None, **kwargs):
        if route == "get_block":
            cell = tuple(map(floor, body["pos"]))
            self.reads[cell] += 1
            return dict(self.blocks.get(cell, {"name": "stone"}))
        if route == "status":
            return self.status.copy()
        if route == "inventory":
            return {"items": []}
        result = self.receipts[route]
        if isinstance(result, Exception):
            raise result
        return result

    def test_dry_writes_keep_stone_walls_and_refresh_target_and_falling_column(self):
        target, wall, diagonal, far = (-1, 64, 0), (0, 64, 0), (0, 65, 1), (5, 64, 0)
        falling = [(-1, y, 0) for y in range(65, 69)]
        cells = (target, wall, diagonal, far, *falling)
        self.blocks[falling[0]] = {"name": "sand"}
        self.client.get_blocks_batch(cells, max_workers=1)
        generation = self.client._block_cache_gen
        for action, name in (("dig", "air"), ("place", "dirt")):
            self.blocks.update({pos: {"name": name} for pos in (target, *falling)})
            self.receipts[action] = {"dug": "stone"} if action == "dig" else {"placed": name, "pos": list(target)}
            if action == "dig":
                self.ex.dig([-0.5, 64.9, 0.2])
            else:
                self.ex.place("dirt", [-0.5, 64.9, 0.2])
            seen = self.client.get_blocks_batch(cells, max_workers=1)
            self.assertEqual([seen[pos]["name"] for pos in (target, *falling)], [name] * 5)
            self.assertEqual([self.reads[pos] for pos in (wall, diagonal, far)], [1, 1, 1])
            self.assertEqual(self.client._block_cache_gen, generation)
        self.assertEqual([self.reads[pos] for pos in (target, *falling)], [3] * 5)

    def test_redstone_neighbor_uses_one_ring_waterlogged_neighbor_uses_two(self):
        target, trigger = (0, 64, 0), (1, 65, 1)
        one, two, outside = (-1, 63, -1), (-2, 62, -2), (-3, 64, 0)
        for block, second_ring_name in (
            ({"name": "redstone_wire", "properties": {"power": 1}}, "stone"),
            ({"name": "oak_slab", "properties": {"waterlogged": True}}, "water"),
        ):
            with self.subTest(block=block):
                self.client.invalidate_block_cache()
                self.blocks.clear()
                self.blocks[trigger] = block
                for cell in (trigger, one, two, outside):
                    self.client.get_block(cell)
                for cell in (one, two, outside):
                    self.blocks[cell] = {"name": "water"}
                self.receipts["dig"] = {"dug": "stone"}
                self.ex.dig(target)
                self.assertEqual(self.client.get_block(one)["name"], "water")
                self.assertEqual(self.client.get_block(two)["name"], second_ring_name)
                self.assertEqual(self.client.get_block(outside)["name"], "stone")

    def test_different_target_sources_and_automatic_placement(self):
        near_player, target, actual_place, far = (1, 64, 2), (5, 64, 0), (6, 64, 0), (15, 64, 0)
        self.client.status()
        for cell in (near_player, target, actual_place, far):
            self.client.get_block(cell)
            self.blocks[cell] = {"name": "air"}
        self.receipts["place"] = {"placed": "torch", "pos": list(actual_place)}
        self.ex.place("torch")
        self.assertEqual(self.client.get_block(near_player)["name"], "air")
        self.assertEqual(self.client.get_block(actual_place)["name"], "air")
        self.assertEqual(self.client.get_block(far)["name"], "stone")
        self.assertEqual(self.reads[target], 1)
        self.receipts["use_item"] = {}
        self.ex.use_item("oak_boat", target={"pos": list(target)})
        self.assertEqual(self.client.get_block(target)["name"], "air")
        self.assertEqual(self.reads[near_player], 2)
        self.blocks[near_player] = {"name": "dirt"}
        self.receipts["interact"] = ApiError("cannot_interact")
        with self.assertRaises(Replan):
            self.ex.interact(entity_id=1)
        self.assertEqual(self.client.get_block(near_player)["name"], "dirt")
        self.assertEqual(self.client.get_block(far)["name"], "stone")

    def test_explicit_local_radius_and_full_override(self):
        one, two = (-2, 65, 1), (-3, 66, 2)
        self.client.get_block(one)
        self.client.get_block(two)
        self.blocks.update({one: {"name": "air"}, two: {"name": "air"}})
        gen = self.client._block_cache_gen
        self.client.invalidate_block_cache((-0.5, 64.8, 0.5))
        self.assertEqual(self.client.get_block(one)["name"], "air")
        self.assertEqual(self.client.get_block(two)["name"], "stone")
        self.assertEqual(self.client._block_cache_gen, gen)
        self.client.invalidate_block_cache(one, radius=0, full=True)
        self.assertEqual(self.client.get_block(two)["name"], "air")
        self.assertEqual(self.client._block_cache_gen, gen + 1)

    def test_status_lifecycle_clears_even_if_death_happens_between_polls(self):
        self.client.status()
        cell = (20, 64, 0)
        for change in ({"dimension": "the_nether"}, {"ready": False}, {"ready": True},
                       {"last_death": {"t": 1791881333488}}):
            with self.subTest(change=change):
                self.blocks[cell] = {"name": "stone"}
                self.client.get_block(cell, max_age_s=0)
                self.blocks[cell] = {"name": "netherrack"}
                self.client.status()  # Same world and lifecycle, still cached.
                self.assertEqual(self.client.get_block(cell)["name"], "stone")
                self.status.update(change)
                self.client.status()
                self.assertEqual(self.client.get_block(cell)["name"], "netherrack")

    def test_action_lifecycle_receipts_invalidate_before_next_status(self):
        cell = (10, 64, 0)
        for outcome in ({"dimension_changed": {"from": "overworld", "to": "the_nether"}},
                        {"interrupted_by": "death"}, ApiError("dead", extra={"cause": "death"})):
            with self.subTest(outcome=outcome):
                self.blocks[cell] = {"name": "stone"}
                self.client.get_block(cell, max_age_s=0)
                self.blocks[cell] = {"name": "netherrack"}
                self.receipts["move_to"] = outcome
                if isinstance(outcome, ApiError):
                    with self.assertRaises(Replan):
                        self.ex.move_to(pos=cell, retries=0)
                else:
                    self.ex.move_to(pos=cell)
                self.assertEqual(self.client.get_block(cell)["name"], "netherrack")

    def test_tiers_and_force_through_both_cache_layers(self):
        stone, air, water, leaves = ((n, 64, 0) for n in range(4))
        for cell, name in zip((stone, air, water, leaves), ("stone", "cave_air", "water", "oak_leaves")):
            self.blocks[cell] = {"name": name}
            self.client.get_block(cell)
            self.blocks[cell] = {"name": "dirt"}
        self.now += 2
        self.assertEqual(self.client.get_block(water)["name"], "dirt")
        self.assertEqual(self.client.get_block(leaves)["name"], "dirt")
        self.assertEqual(self.client.get_block(air)["name"], "cave_air")
        self.now += 3
        self.assertEqual(self.client.get_block(air)["name"], "dirt")
        self.assertEqual(self.client.get_block(stone)["name"], "stone")
        self.assertEqual(observe_block(self.ex, stone)["name"], "stone")
        self.assertEqual(observe_block(self.ex, stone, force=True)["name"], "dirt")
        self.blocks[stone] = {"name": "gravel"}
        self.assertEqual(self.client.get_block(stone)["name"], "dirt")
        self.now += 12
        self.assertEqual(self.client.get_block(stone)["name"], "dirt")
        self.now += 3
        self.assertEqual(self.client.get_block(stone)["name"], "gravel")
        self.assertEqual(observe_block(SimpleNamespace(client=self.client), stone, force=True)["name"], "gravel")
        self.assertEqual(self.reads[stone], 4)

    def test_tracked_dig_extends_client_footprint_from_state_only_fluid(self):
        target, fluid, flooded, outside = (0, 64, 0), (1, 64, 0), (2, 64, 0), (3, 64, 0)
        # A find_blocks observation can be present in State but absent from Client's cache.
        cache = voxel_cache_for(self.state)
        cache.ingest_find_blocks({"blocks": [{"name": "water", "pos": fluid}]}, client=self.client)
        for cell in (flooded, outside):
            observe_block(self.ex, cell)
            self.blocks[cell] = {"name": "water"}
        self.receipts["dig"] = {"dug": "stone"}
        with track_local_mutation(self.ex, self.state, target):
            self.ex.dig(target)
        self.assertEqual(self.client.get_block(flooded)["name"], "water")
        self.assertEqual(observe_block(self.ex, flooded)["name"], "water")
        self.assertEqual(observe_block(self.ex, outside)["name"], "stone")
        self.assertEqual(self.reads[outside], 1)

    def test_untracked_interact_invalidates_state_observation_without_evicting_far_client_entry(self):
        door, far = (0, 64, 0), (12, 64, 0)
        self.blocks[door] = {"name": "oak_door", "properties": {"open": False}}
        self.assertFalse(observe_block(self.ex, door)["properties"]["open"])
        observe_block(self.ex, far)
        self.blocks[door] = {"name": "oak_door", "properties": {"open": True}}
        self.receipts["interact"] = {"changed": True}
        self.ex.interact(pos=door)
        self.assertTrue(observe_block(self.ex, door)["properties"]["open"])
        self.assertEqual(observe_block(self.ex, far)["name"], "stone")
        self.assertEqual(self.reads[far], 1)

    def test_lru_retains_a_batch_hit_when_capacity_is_reached(self):
        cells = [(n, 64, 0) for n in range(4097)]
        self.client.get_blocks_batch(cells[:4096], max_workers=1)
        self.client.get_blocks_batch([cells[0]])
        self.client.get_block(cells[-1])
        self.client.get_block(cells[0])
        self.client.get_block(cells[1])
        self.assertEqual((self.reads[cells[0]], self.reads[cells[1]]), (1, 2))
