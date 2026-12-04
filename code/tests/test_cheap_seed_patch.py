import math
import unittest
from unittest.mock import patch

from mcagent.skills.observations import CachedTerrain, observe_block
from mcagent.skills.scripted_world import ScriptedWorld
from mcagent.skills.survival_farm import PlantSeed, SeedWorkInterrupted, planting_opportunity_seen
from mcagent.skills.testing import drive
from mcagent.skills.voxel_cache import voxel_cache_for
from test_survival import PLANT, entities, plant, progress


_GRASS = {(24, 64, 0): "short_grass", (25, 64, 0): "tall_grass",
          (24, 64, 1): "fern", (25, 64, 1): "large_fern"}
_SPARE = (31, 64, 0)
_FIELD = (23, 63, 2)


class CheapSeedPatchTests(unittest.TestCase):
    def patch_world(self, count, *, spare=False, hurt=False):
        floor = dict.fromkeys(((x, 63, z) for x in range(-2, 34) for z in range(-2, 4)), "stone")
        world = ScriptedWorld(blocks={**floor, **_GRASS, _FIELD: "farmland"}, items={"stone_hoe": 1})
        world.st["dimension"] = "overworld"
        if spare:
            world.blocks[_SPARE] = "short_grass"
        drops = {}
        seed_sources = set(tuple(_GRASS)[:count])

        def find(w, *, types, radius, limit, **_):
            def distance(pos):
                return math.dist(w.st["pos"], pos)

            matching = (pos for pos, name in w.blocks.items() if name in types and distance(pos) <= radius)
            return {"blocks": [{"pos": pos, "name": w.blocks[pos]} for pos in sorted(matching, key=distance)[:limit]]}

        def cut(w, *, pos, collect, stop_on):
            self.assertFalse(collect)
            self.assertEqual(stop_on, ("hurt", "death"))
            pos = tuple(pos)
            if pos in seed_sources:
                entity_id = 1 + len(drops)
                x, y, z = pos
                drops[entity_id] = {"id": entity_id, "pos": [x + 0.5, y, z + 0.5],
                                    "type": "item", "name": "item", "item": "minecraft:wheat_seedsx1"}
            return {"dug": w.blocks.pop(pos)}

        def arrive(w, *, pos, entity_id, stop_on, **_):
            self.assertEqual(stop_on, ("hurt", "death"))
            if entity_id is not None:
                pos = drops.pop(entity_id)["pos"]
                w.items["wheat_seeds"] = w.items.get("wheat_seeds", 0) + 1
            elif hurt and pos[0] > 27:
                w.st["health"] = 19
            w.st["pos"] = list(pos)
            return {"pos": list(pos)}

        world.queue("advancements", progress(), *([] if hurt else [progress(PLANT)]))
        world.queue("find_blocks", *([find] * (2 if hurt else 3)))
        world.queue("dig", *([cut] * len(_GRASS)))
        world.queue("get_entities", entities(), lambda w, **_: entities(*drops.values()))
        world.queue("move_to", *([arrive] * (1 + count + hurt)))
        if not hurt:
            world.queue("interact", plant)
        return world

    def test_collects_three_real_seeds_at_distant_patch_before_planting_once(self):
        world = self.patch_world(3, spare=True)
        ex, state = world.session()
        with patch("mcagent.skills.survival_farm.card_hit") as hit:
            steps = drive(PlantSeed(), ex, state)

        world.assert_exhausted()
        scan = next(req for op, req in world.calls if op == "find_blocks" and "fern" in req["types"])
        self.assertEqual(set(scan["types"]), set(_GRASS.values()))
        self.assertEqual(scan["radius"], 32)
        self.assertTrue(0 < scan["limit"] <= 64)
        self.assertEqual({tuple(req["pos"]) for op, req in world.calls if op == "dig"}, set(_GRASS))
        self.assertEqual(ex.acts, ["move_to"] + ["dig"] * 4 + ["move_to"] * 3 + ["interact"])
        self.assertEqual(state.count("wheat_seeds"), 2)
        self.assertEqual(world.blocks[_SPARE], "short_grass")
        self.assertEqual(world.blocks[(23, 64, 2)], "wheat")
        self.assertEqual(steps[-1]["result"], {"crop": "wheat", "advancement_confirmed": True})
        self.assertEqual(len({call.args[1] for call in hit.call_args_list if call.args[0] == "C-1234"}), 2)

    def test_exhausted_search_still_plants_with_one_or_two_seeds(self):
        for count in (1, 2):
            with self.subTest(count=count):
                world = self.patch_world(count)
                ex, state = world.session()
                steps = drive(PlantSeed(), ex, state)

                world.assert_exhausted()
                self.assertEqual(state.count("wheat_seeds"), count - 1)
                self.assertEqual(world.blocks[(23, 64, 2)], "wheat")
                self.assertTrue(steps[-1]["result"]["advancement_confirmed"])

    def test_hurt_while_searching_for_more_seeds_does_not_plant_partial_stock(self):
        world = self.patch_world(1, spare=True, hurt=True)
        ex, state = world.session()
        with self.assertRaisesRegex(SeedWorkInterrupted, "受伤"):
            drive(PlantSeed(), ex, state)

        world.assert_exhausted()
        self.assertEqual(state.count("wheat_seeds"), 1)
        self.assertNotIn("interact", ex.acts)
        self.assertNotIn((23, 64, 2), world.blocks)

    def test_new_cached_grass_wakes_planting_only_within_the_wider_radius(self):
        for x, should_wake in ((24, True), (34, False)):
            with self.subTest(x=x):
                blocks = dict.fromkeys(((dx, 63, z) for dx in range(x - 1, x + 2) for z in range(-1, 2)), "stone")
                blocks[(x, 64, 0)] = "large_fern"
                world = ScriptedWorld(blocks=blocks, items={"stone_hoe": 1})
                world.st["dimension"] = "overworld"
                ex, state = world.session()
                terrain = CachedTerrain(voxel_cache_for(state), "overworld")
                status = state.snapshot()
                self.assertFalse(planting_opportunity_seen(terrain, state, status, "reachable_wheat_seeds", 0))
                for dx in range(x - 1, x + 2):
                    for y in range(63, 67):
                        for z in range(-1, 2):
                            observe_block(ex, (dx, y, z), force=True)
                self.assertEqual(planting_opportunity_seen(terrain, state, status, "reachable_wheat_seeds", 0),
                                 should_wake)
