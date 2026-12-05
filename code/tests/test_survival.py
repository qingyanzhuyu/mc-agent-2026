"""Explicit observations for P3. No simulated advancement is inferred from an action."""
import time
import unittest
from unittest.mock import patch

from mcagent.client import ApiError
from mcagent.loop.policy import RulePlanner
from mcagent.runtime import EnvBlocked, Replan, Safety, safety_proximity_hostile
from mcagent.skills import make, surface_return
from mcagent.skills.field import scan_entities
from mcagent.skills.observations import observe_block
from mcagent.skills.scripted_world import ScriptedWorld
from mcagent.skills.survival_camp import SleepInBed, wake_from_bed
from mcagent.skills.survival_farm import BreedAnimal, PlantSeed
from mcagent.skills.survival_fish import CatchFish
from mcagent.skills.testing import drive
from mcagent.skills.voxel_cache import voxel_cache_for
from mcagent.skills.workstations import TempStationUnavailable
from mcagent.skills.world_memo import memo_for
from test_sprint1_survival_food import FoodWorld, _animal


PLANT = "minecraft:husbandry/plant_seed"
BREED = "minecraft:husbandry/breed_an_animal"
SLEEP = "minecraft:adventure/sleep_in_bed"
FISH = "minecraft:husbandry/fishy_business"
FIELD = (2, 63, 0)
BED = (2, 64, 0)
WATER = (2, 63, 0)


def progress(goal=None):
    return {"ready": True, "advancements": [{"id": goal, "status": "completed"}] if goal else []}


def blocks(*rows):
    return {"blocks": [{"name": name, "pos": pos} for pos, name in rows]}


def entities(*rows):
    return {"entities": list(rows)}


def chicken(id_, pos, **extra):
    return {"id": id_, "pos": pos, "type": "animal", "name": "chicken", "health": 4, **extra}


FIRST = chicken(11, (1.5, 64, 0.5))
SECOND = chicken(12, (2.5, 64, 0.5))


class SurvivalWorld(ScriptedWorld):
    def __init__(self, items=None, extra=None, *, worn_armor=None, **status):
        floor = {(x, 63, z): "stone" for x in range(-3, 5) for z in range(-3, 4)}
        super().__init__(blocks={**floor, **(extra or {})}, items=items)
        self.st.update({"dimension": "overworld", "is_day": False, "is_sleeping": False, **status})
        self.worn_armor = worn_armor

    def inventory(self, timeout=10):
        inv = super().inventory(timeout)
        if self.worn_armor is not None:
            inv["armor"] = self.worn_armor
        return inv


def plant(world, *, pos, item, **_):
    x, y, z = pos
    world.items[item] -= 1
    world.blocks[(x, y + 1, z)] = "pumpkin_stem" if item == "pumpkin_seeds" else "wheat"
    return {"changed": True, "used": {item: 1}}


def cut_grass(world, *, pos, **_):
    return {"dug": world.blocks.pop(tuple(pos))}


def place_table(world, *, item, pos, **_):
    if tuple(pos) in world.blocks:
        raise AssertionError(f"放置前目标格不为空: {pos}")
    world.items[item] -= 1
    world.blocks[tuple(pos)] = item
    return {"placed": item, "pos": pos}


def reclaim_table(world, *, pos, collect, **_):
    removed = world.blocks.pop(tuple(pos))
    assert collect and removed == "crafting_table"
    world.items["crafting_table"] += 1
    return {"dug": "crafting_table"}


def craft_hoe(world, *, item, **_):
    world.items["oak_planks"] -= 2
    world.items["stick"] -= 2
    world.items[item] = 1
    return {"crafted": item}


def till(world, *, pos, **_):
    world.blocks[tuple(pos)] = "farmland"
    return {"block": "farmland", "changed": True}


def feed(world, *, entity_id, item, **_):
    world.items[item] -= 1
    return {"entity": {"id": entity_id, "name": "chicken"}, "used": {item: 1}}


def place_bed(world, *, item, pos, **_):
    x, y, z = pos
    world.items[item] -= 1
    world.blocks[(x, y, z)] = world.blocks[(x + 1, y, z)] = item
    return {"placed": item, "pos": pos}


def sleep(world, **_):
    world.st["is_sleeping"] = True
    return {"slept": True}


def catch(world, **_):
    world.items["salmon"] = world.items.get("salmon", 0) + 1
    return {"caught": {"name": "minecraft:salmon"}, "wait_ms": 30000}


class NeutralHostileSafetyTests(unittest.TestCase):
    def setUp(self):
        self.piglin = {"id": 73, "name": "minecraft:zombified_piglin", "dist": 7.0}
        self.world = SurvivalWorld(is_day=True, nearest_hostile=self.piglin)
        _, self.state = self.world.session()
        self.safety = Safety(self.state.config)

    def proximity(self, **kwargs):
        return safety_proximity_hostile(self.state, self.state.st, **kwargs)

    def flees(self):
        return [h for h in self.safety.hazards(self.state) if h["kind"] == "flee"]

    def hurt(self, source, **details):
        self.state.drain(self.world)
        self.world.queue("events", {"last_seq": 1, "events": [
            {"seq": 1, "type": "hurt", "source": source, "health": 18, "damage": 2, **details},
        ]})
        self.state.drain(self.world)
        self.state.set_status({**self.state.st, "health": 18})

    def test_unhurt_piglin_at_seven_blocks_does_not_trigger_flee(self):
        self.assertEqual(self.proximity(filter_neutral=True), {})
        self.assertEqual(self.flees(), [])
        self.assertEqual(self.proximity(filter_neutral=False), self.piglin)

    def test_confirmed_attacking_piglin_still_triggers_distance_flee(self):
        self.hurt("mob_attack", source_entity={"id": 73, "name": "zombified_piglin"})
        self.assertEqual(self.proximity(filter_neutral=True), self.piglin)
        self.assertEqual([(h["hostile"], h["dist"]) for h in self.flees()],
                         [("minecraft:zombified_piglin", 7.0)])

    def test_cached_creeper_is_not_masked_by_neutral_piglin(self):
        self.state.record_entity_observation(self.state.world_scope(), time.monotonic(),
                                             self.state.pos, 14, ("hostile",), [
            {**self.piglin, "type": "hostile", "pos": [7.5, 64.0, 0.5]},
            {"id": 74, "name": "creeper", "type": "hostile", "pos": [8.5, 64.0, 0.5]},
        ])
        self.assertEqual([(h["hostile"], h["dist"]) for h in self.flees()], [("creeper", 8.0)])

    def test_nearest_spider_uses_day_flag_or_time_of_day(self):
        spider = {"id": 75, "name": "spider", "dist": 7.0}
        for is_day, tod, neutral in ((True, 15000, True), (False, 1000, False),
                                     (None, 1000, True), (None, 15000, False)):
            with self.subTest(is_day=is_day, tod=tod):
                self.state.set_status({**self.state.st, "nearest_hostile": spider,
                                       "is_day": is_day, "time_of_day": tod})
                self.assertEqual(self.proximity(), {} if neutral else spider)

    def test_fall_does_not_turn_likely_piglin_into_attacker(self):
        self.hurt("fall", likely_attacker=self.piglin)
        self.assertEqual(self.flees(), [])

    def test_unattributed_mob_hit_still_triggers_generic_flee(self):
        self.hurt("mob_attack", likely_attacker=self.piglin)
        self.assertEqual([(h["hostile"], h.get("hurt_triggered")) for h in self.flees()],
                         [("hostile", True)])


class SurvivalTests(unittest.TestCase):
    def run_skill(self, world, name, **kwargs):
        ex, state = world.session()
        steps = drive(make(name, kwargs), ex, state)
        world.assert_exhausted()
        return ex.acts, steps

    def assert_blocked(self, world, name, predicate, volume, wake_on="chunk_moved", **kwargs):
        with self.assertRaises(EnvBlocked) as ctx:
            self.run_skill(world, name, **kwargs)
        exc = ctx.exception
        self.assertEqual((exc.missing_predicate, exc.searched_volume, exc.wake_on), (predicate, volume, wake_on))

    def assert_aborted(self, world, name, steps, expected, **kwargs):
        ex, state = world.session()
        skill = make(name, kwargs)
        for _ in range(steps):
            self.assertFalse(skill.step(ex, state))
        skill.abort()
        skill.abort()
        self.assertEqual(ex.acts, expected)
        self.assertIsNone(skill._flow)
        world.assert_exhausted()

    def plant_world(self, base="farmland", items=None):
        world = SurvivalWorld(items if items is not None else {"wheat_seeds": 3}, extra={FIELD: base})
        world.queue("find_blocks", blocks((FIELD, base)))
        return world

    def plant_with_owned_table(self, extra, *, isolated=False, **status):
        plot = (0, 63, 6) if isolated else (0, 63, 2)
        if isolated:
            outside = {(x, y, z): "void_air" for x in range(-5, 6) for y in range(60, 70) for z in range(-5, 6)}
            # The plot has a valid stand, but cannot support a station at the starting stance.
            extra = {**outside, (0, 63, 0): "stone", (0, 64, 0): "air", (0, 65, 0): "air",
                     (1, 63, 6): "stone", **extra}
        world = SurvivalWorld(
            {"wheat_seeds": 1, "crafting_table": 1, "oak_planks": 2, "stick": 2},
            extra={plot: "dirt", **extra}, **status,
        )
        world.queue("advancements", progress())
        world.queue("find_blocks", blocks((plot, "dirt")), blocks())
        return world, plot

    def test_plant_places_owned_table_through_leaf_litter_or_prefers_safe_air(self):
        leaves = dict.fromkeys(((1, 64, 0), (-1, 64, 0), (0, 64, 1), (0, 64, -1)), "leaf_litter")
        for needs_clear in (True, False):
            with self.subTest(needs_clear=needs_clear):
                extra = leaves.copy()
                if not needs_clear:
                    del extra[(-1, 64, 0)]
                world, plot = self.plant_with_owned_table(extra)
                world.queue("advancements", progress(PLANT))
                world.queue("find_blocks", blocks((plot, "dirt")))
                if needs_clear:
                    world.queue("dig", cut_grass)
                world.queue("place", place_table)
                world.queue("craft", craft_hoe)
                world.queue("dig", reclaim_table)
                world.queue("interact", till, plant)

                actions, steps = self.run_skill(world, "plant_seed")

                self.assertEqual(actions, (["dig"] if needs_clear else []) +
                                 ["place", "craft", "dig", "interact", "interact"])
                placed = next(req for op, req in world.calls if op == "place")
                table_pos = tuple(placed["pos"])
                self.assertNotIn(table_pos, world.blocks)
                dig_calls = [req for op, req in world.calls if op == "dig"]
                self.assertEqual(tuple(dig_calls[-1]["pos"]), table_pos)
                self.assertTrue(dig_calls[-1]["collect"])
                self.assertEqual(world.items["crafting_table"], 1)
                if needs_clear:
                    self.assertEqual(tuple(dig_calls[0]["pos"]), table_pos)
                    self.assertFalse(dig_calls[0]["collect"])
                else:
                    self.assertEqual(table_pos, (-1, 64, 0))
                self.assertEqual(world.items["wooden_hoe"], 1)
                self.assertEqual(world.items["wheat_seeds"], 0)
                self.assertEqual(world.blocks[(plot[0], plot[1] + 1, plot[2])], "wheat")
                self.assertEqual(steps[-1]["result"], {"crop": "wheat", "advancement_confirmed": True})

    def test_plant_replans_on_no_temporary_table_site_without_digging_or_placing(self):
        wet = (0, 64, -1)
        world, _ = self.plant_with_owned_table({
            (1, 64, 0): "leaf_litter", (1, 65, 0): "air", (1, 63, 0): "stone",  # Overlaps the player.
            (-1, 64, 0): "air", (-1, 65, 0): "air",                            # No support.
            wet: "leaf_litter", (0, 65, -1): "air", (0, 63, -1): "stone",
        }, isolated=True, pos=[0.8, 64.0, 0.5])
        world.queue("find_blocks", blocks())
        get_block = world.get_block

        def with_waterlogged(pos):
            block = get_block(pos)
            if tuple(pos) == wet:
                block["properties"] = {"waterlogged": "true"}
            return block

        ex, state = world.session()
        with (patch.object(world, "get_block", side_effect=with_waterlogged),
              self.assertRaises(TempStationUnavailable) as ctx):
            drive(make("plant_seed", {}), ex, state)

        world.assert_exhausted()
        self.assertEqual(ex.acts, [])
        self.assertFalse(ctx.exception.missing_supplies)
        self.assertEqual((state.count("wheat_seeds"), state.count("crafting_table"),
                          state.count("oak_planks"), state.count("stick")), (1, 1, 2, 2))

    def test_plant_does_not_place_if_leaf_litter_remains_after_dig(self):
        cover = (1, 64, 0)
        world, _ = self.plant_with_owned_table({
            cover: "leaf_litter", (1, 63, 0): "stone", (1, 65, 0): "air",
        }, isolated=True)
        world.queue("find_blocks", blocks())
        world.queue("dig", {"dug": "leaf_litter"})
        ex, state = world.session()
        with self.assertRaises(TempStationUnavailable):
            drive(make("plant_seed", {}), ex, state)
        world.assert_exhausted()
        self.assertEqual(ex.acts, ["dig"])
        self.assertEqual(world.blocks[cover], "leaf_litter")
        self.assertEqual(state.count("crafting_table"), 1)

    def test_plant_reuses_farmland_and_verifies_seed_debit_and_crop(self):
        world = self.plant_world()
        world.queue("advancements", progress(), progress(PLANT))
        world.queue("interact", plant)
        actions, steps = self.run_skill(world, "plant_seed")
        self.assertEqual(actions, ["interact"])
        self.assertEqual(steps[-1]["result"], {"crop": "wheat", "advancement_confirmed": True})
        self.assertEqual(world.items["wheat_seeds"], 2)

    def test_plant_tills_with_copper_hoe_then_rechecks(self):
        world = self.plant_world("dirt", {"wheat_seeds": 1, "copper_hoe": 1})
        world.queue("advancements", progress(), progress())
        world.queue("interact", till, plant)
        actions, steps = self.run_skill(world, "plant_seed")
        self.assertEqual(actions, ["interact", "interact"])
        self.assertFalse(steps[-1]["result"]["advancement_confirmed"])
        self.assertEqual([req["item"] for op, req in world.calls if op == "interact"], ["copper_hoe", "wheat_seeds"])

    def test_plant_missing_hoe_and_ingredients_replan(self):
        world = self.plant_world("dirt", {"wheat_seeds": 1})
        world.queue("advancements", progress())
        with self.assertRaisesRegex(Replan, "缺材料"):
            self.run_skill(world, "plant_seed")

    def test_plant_no_site_reports_required_predicate(self):
        world = SurvivalWorld({"wheat_seeds": 1})
        world.queue("advancements", progress())
        world.queue("find_blocks", blocks())
        self.assert_blocked(world, "plant_seed", "reachable_planting_site:farmland",
                            "半径 12 格内最多 10 个候选", "site_seen")

    def test_plant_seed_skips_dig_unconfirmed_grass_candidate(self):
        g1, g2 = (1, 64, 0), (0, 64, 1)
        world = SurvivalWorld({}, extra={g1: "short_grass", g2: "short_grass", FIELD: "farmland"})
        world.queue("advancements", progress(), progress(PLANT))
        world.queue("find_blocks", blocks(), blocks((g1, "short_grass"), (g2, "short_grass")),
                    blocks((FIELD, "farmland")))
        world.queue("get_entities", entities())

        def dig_grass(w, *, pos, **_):
            w.blocks.pop(tuple(pos))
            w.items["wheat_seeds"] = 1
            return {"dug": "short_grass", "gained": {"wheat_seeds": 1}}

        world.queue(
            "dig",
            ApiError("dig_unconfirmed", "unconfirmed", {"pos": list(g1), "eye_dist": 4.9}),
            dig_grass,
        )
        world.queue("interact", plant)
        _, steps = self.run_skill(world, "plant_seed")
        dig_steps = [s for s in steps if s["op"] == "dig"]
        self.assertEqual([s.get("error_code") for s in dig_steps], ["dig_unconfirmed", None])
        self.assertTrue(steps[-1]["result"]["advancement_confirmed"])

    def test_plant_grass_without_seed_drop_is_not_completion(self):
        grass, carved = (2, 64, 0), (-1, 64, 0)
        world = SurvivalWorld(extra={grass: "short_grass", carved: "carved_pumpkin"})
        world.queue("advancements", progress())
        world.queue("find_blocks", blocks((carved, "carved_pumpkin")), blocks((grass, "short_grass")))
        world.queue("get_entities", entities())

        world.queue("dig", cut_grass)
        self.assert_blocked(world, "plant_seed", "reachable_wheat_seeds",
                            "半径 32 格内最多 32 个候选", "site_seen")
        world.assert_exhausted()
        self.assertEqual(world.blocks[carved], "carved_pumpkin")

    def test_plant_sweeps_once_after_six_cuts_and_once_after_partial_batch(self):
        grass = dict.fromkeys(((0, 64, -1), (1, 64, -1), (2, 64, -1), (0, 64, 1),
                               (-1, 64, 0), (-1, 64, -1), (-1, 64, 1)), "short_grass")
        grass[(-1, 64, 1)] = "tall_grass"
        world = SurvivalWorld(extra={**grass, FIELD: "farmland"})
        world.queue("advancements", progress(), progress(PLANT))
        world.queue("find_blocks", blocks(), blocks(*grass.items()), blocks((FIELD, "farmland")))
        world.queue("dig", *([cut_grass] * len(grass)))
        drop_pos = (-0.5, 64, 0.5)

        def drop(id_, item):
            return {"id": id_, "pos": drop_pos, "type": "item", "name": "item", "item": item}

        def pick_up(w, *, entity_id, rng, **_):
            self.assertEqual((entity_id, rng), (15, 0.5))
            w.st["pos"] = list(drop_pos)
            w.items["wheat_seeds"] = 1
            return {"pos": list(drop_pos)}

        world.queue("get_entities", entities(drop(14, "stickx1")), entities(drop(15, "minecraft:wheat_seedsx1")))
        world.queue("move_to", pick_up)
        world.queue("interact", plant)
        actions, steps = self.run_skill(world, "plant_seed")
        self.assertEqual(actions, ["dig"] * 7 + ["move_to", "interact"])
        self.assertEqual([op for op, _ in world.calls if op in {"dig", "get_entities", "move_to"}],
                         ["dig"] * 6 + ["get_entities", "dig", "get_entities", "move_to"])
        digs = [req for op, req in world.calls if op == "dig"]
        self.assertEqual({tuple(req["pos"]) for req in digs}, set(grass))
        self.assertTrue(all(req["collect"] is False and req["stop_on"] == ("hurt", "death") for req in digs))
        self.assertTrue(steps[-1]["result"]["advancement_confirmed"])

    def test_plant_recovers_landing_after_patch_timeout_without_retrying_the_stand(self):
        cluster = {(x, 64, 0): "short_grass" for x in (8, 9, 10)}
        grass, field = (-8, 64, 0), (-7, 63, 1)
        floor = {(x, 63, z): "stone" for x in range(-10, 13) for z in range(-2, 3)}
        world = SurvivalWorld(extra={**floor, **cluster, grass: "short_grass", field: "farmland"})
        world.queue("advancements", progress(), progress(PLANT))
        world.queue("find_blocks", blocks(), blocks((grass, "short_grass"), *cluster.items()),
                    blocks((field, "farmland")))
        world.queue("interact", plant)
        ex, state = world.session()

        def move_timeout(w, *, pos, rng, **_):
            self.assertEqual(rng, 1)
            self.assertGreater(pos[0], 0)  # Move toward the dense patch first.
            w.st.update(pos=[-6.5, 64.8, 0.5], on_ground=False)
            state.set_status(w.status())  # The monitor last saw the bot mid-jump.
            raise ApiError("timeout", "ReadTimeout")

        def land(_):
            world.st.update(pos=[-6.5, 64.0, 0.5], on_ground=True)

        def cut_and_get_seed(w, *, pos, **kw):
            self.assertTrue(w.st["on_ground"])
            self.assertEqual(tuple(pos), grass)
            w.items["wheat_seeds"] = 3
            return cut_grass(w, pos=pos, **kw)

        world.queue("move_to", move_timeout)
        world.queue("get_entities", entities())  # No seeds at the starting stance before approaching.
        world.queue("dig", cut_and_get_seed)
        with patch("mcagent.skills.field.time.sleep", side_effect=land):
            steps = drive(make("plant_seed", {}), ex, state)
        world.assert_exhausted()
        self.assertEqual(ex.acts, ["move_to", "dig", "interact"])
        self.assertEqual(steps[0]["error_code"], "timeout")
        self.assertTrue(steps[-1]["result"]["advancement_confirmed"])

    def test_plant_prefers_uncarved_pumpkin_and_crafts_one_batch_before_scanning_grass(self):
        pumpkin, carved = (1, 64, 0), (0, 64, -1)
        world = SurvivalWorld(extra={pumpkin: "pumpkin", carved: "carved_pumpkin", FIELD: "farmland"})
        world.queue("advancements", progress(), progress(PLANT))
        world.queue("find_blocks", blocks((carved, "carved_pumpkin"), (pumpkin, "pumpkin")),
                    blocks((FIELD, "farmland")))

        def harvest(w, *, pos, collect, **_):
            self.assertEqual(tuple(pos), pumpkin)
            self.assertTrue(collect)
            w.items["pumpkin"] = 1
            return {"dug": w.blocks.pop(tuple(pos)), "gained": {"pumpkin": 1}}

        def craft_seeds(w, *, item, count, **_):
            self.assertEqual((item, count), ("pumpkin_seeds", 1))
            w.items["pumpkin"] -= 1
            w.items[item] = 4
            return {"crafted": item, "gained": 4, "used_table": False}

        world.queue("dig", harvest)
        world.queue("craft", craft_seeds)
        world.queue("interact", plant)
        actions, steps = self.run_skill(world, "plant_seed")
        self.assertEqual(actions, ["dig", "craft", "interact"])
        scan = next(req for op, req in world.calls if op == "find_blocks")
        self.assertEqual((scan["types"], scan["radius"]), (["carved_pumpkin", "pumpkin"], 16))
        self.assertEqual(steps[-1]["result"], {"crop": "pumpkin_stem", "advancement_confirmed": True})
        self.assertEqual(world.items["pumpkin_seeds"], 3)

    def test_plant_success_receipt_without_crop_fails(self):
        world = self.plant_world()
        world.queue("advancements", progress())
        world.queue("interact", {"changed": True, "above": {"after": "wheat"}})
        with self.assertRaisesRegex(Replan, "未同时确认新作物"):
            self.run_skill(world, "plant_seed")

    def test_abort_plant_after_tilling_does_not_seed(self):
        world = self.plant_world("dirt", {"wheat_seeds": 1, "wooden_hoe": 1})
        world.queue("advancements", progress())
        world.queue("interact", till)
        self.assert_aborted(world, "plant_seed", 1, ["interact"])
        self.assertEqual(world.items["wheat_seeds"], 1)

    def breeding_world(self, *, confirmed=None, extra_polls=0, action_count=2):
        world = SurvivalWorld({"wheat_seeds": 3}, is_day=True, time_of_day=6000)
        world.queue("advancements", progress(), *([progress(confirmed)] * extra_polls))
        world.queue("get_entities", *([entities(FIRST, SECOND)] * (1 + 2 * action_count)))
        world.queue("interact", *([feed] * action_count))
        return world

    def test_breed_requires_safe_daylight_on_the_overworld_surface(self):
        for case, status in (
            ("low health", {"health": 8}),
            ("dusk", {"time_of_day": 12600}),
            ("night", {"is_day": False, "time_of_day": 16000}),
            ("underground", {"pos": [0.5, 13, 0.5]}),
            ("sealed", {}),
            ("safety intent", {}),
            ("nearby hostile", {"nearest_hostile": {"name": "zombie", "dist": 7.0}}),
            ("nether", {"dimension": "the_nether"}),
        ):
            with self.subTest(case=case):
                daylight = {"is_day": True, "time_of_day": 6000}
                world = SurvivalWorld({"wheat": 2}, **(daylight | status))
                _, state = world.session()
                if case == "underground":
                    memo_for(state).set_mine_shaft((0, 64, 0), lowest_pos=(0, 13, 0))
                elif case == "sealed":
                    state.set_sealed_shelter({"dim": "overworld", "pos": world.st["pos"]})
                elif case == "safety intent":
                    state.set_safety_intent({"kind": "flee"})

                self.assertTrue(BreedAnimal.blocked(state))
                self.assertFalse(make("breed_animal", {"animal": "sheep"}).can_start(state))

    def test_breed_two_distinct_parents_and_read_advancement(self):
        world = self.breeding_world(confirmed=BREED, extra_polls=1)
        actions, steps = self.run_skill(world, "breed_animal")
        self.assertEqual(actions, ["interact", "interact"])
        self.assertEqual([req["entity_id"] for op, req in world.calls if op == "interact"], [11, 12])
        self.assertTrue(steps[-1]["result"]["advancement_confirmed"])
        self.assertEqual(world.items["wheat_seeds"], 1)

    def test_breed_sheep_with_wheat_from_one_hay_block(self):
        sheep = [_animal("sheep", i, pos) for i, pos in ((21, FIRST["pos"]), (22, SECOND["pos"]))]
        world = SurvivalWorld({"hay_block": 1}, is_day=True, time_of_day=6000, health=12)
        world.queue("advancements", progress(), progress(BREED))
        world.queue("get_entities", *([entities(*sheep)] * 5))

        def unpack(w, *, item, count, **_):
            self.assertEqual((item, count), ("wheat", 1))
            w.items["hay_block"] -= 1
            w.items["wheat"] = 9
            return {"crafted": item, "gained": 9}

        world.queue("craft", unpack)
        world.queue("interact", feed, feed)
        ex, state = world.session()
        skill = make("breed_animal", {})
        self.assertFalse(BreedAnimal.blocked(state))
        self.assertTrue(skill.can_start(state))
        steps = drive(skill, ex, state)
        world.assert_exhausted()
        self.assertEqual(ex.acts, ["craft", "interact", "interact"])
        self.assertEqual([(req["entity_id"], req["item"]) for op, req in world.calls if op == "interact"],
                         [(21, "wheat"), (22, "wheat")])
        self.assertEqual((state.count("hay_block"), state.count("wheat")), (0, 7))
        self.assertTrue(steps[-1]["result"]["advancement_confirmed"])

    def test_breed_prefers_fed_chicken_pair_over_nearer_sheep(self):
        sheep = [_animal("sheep", i, pos) for i, pos in ((21, FIRST["pos"]), (22, SECOND["pos"]))]
        chickens = [chicken(11, (2.0, 64, 0.5)), chicken(12, (2.8, 64, 0.5))]
        world = SurvivalWorld({"wheat": 2, "wheat_seeds": 2}, is_day=True, time_of_day=6000)
        world.queue("advancements", progress(), progress(BREED))
        world.queue("get_entities", entities(*chickens, *sheep), *([entities(*chickens)] * 4))
        world.queue("interact", feed, feed)
        self.run_skill(world, "breed_animal")
        self.assertEqual((world.items["wheat"], world.items["wheat_seeds"]), (2, 0))

    def test_breed_sheep_harvests_only_enough_ripe_wheat_and_replants(self):
        young, ripe, without_props, surplus = ((x, 64, z) for x, z in ((-1, 0), (0, 1), (1, 1), (2, 1)))
        crops = {young: 5, ripe: 7, without_props: "7", surplus: 7}

        class WheatField(SurvivalWorld):
            def get_block(self, pos):
                row = super().get_block(pos)
                if row["name"] == "wheat":
                    row["properties"] = {"age": crops[tuple(pos)]}
                return row

        world = WheatField({"wheat_seeds": 2}, is_day=True, time_of_day=6000, extra={
            **dict.fromkeys(crops, "wheat"), **{(x, y - 1, z): "farmland" for x, y, z in crops},
        })
        sheep = [_animal("sheep", i, pos) for i, pos in ((21, FIRST["pos"]), (22, SECOND["pos"]))]
        world.queue("advancements", progress(), progress(BREED))
        chickens = (chicken(11, (3.5, 64, 0.5)), chicken(12, (4.5, 64, 0.5)))
        world.queue("get_entities", entities(*sheep, *chickens), *([entities(*sheep)] * 4))
        scan = blocks(*((pos, "wheat") for pos in crops))
        for row in scan["blocks"]:
            if row["pos"] != without_props:
                row["properties"] = {"age": crops[row["pos"]]}
        world.queue("find_blocks", scan)

        def harvest(w, *, pos, collect, **_):
            self.assertTrue(collect)
            w.blocks.pop(tuple(pos))
            for item in ("wheat", "wheat_seeds"):
                w.items[item] = w.items.get(item, 0) + 1
            return {"dug": "wheat", "gained": {"wheat": 1, "wheat_seeds": 1}}

        world.queue("dig", harvest, harvest)
        world.queue("interact", plant, plant, feed, feed)
        _, steps = self.run_skill(world, "breed_animal", animal="sheep")
        self.assertEqual({tuple(req["pos"]) for op, req in world.calls if op == "dig"}, {ripe, without_props})
        self.assertEqual([(req["entity_id"], req["item"]) for op, req in world.calls
                          if op == "interact" and req["entity_id"] is not None], [(21, "wheat"), (22, "wheat")])
        self.assertTrue(all(world.blocks[pos] == "wheat" for pos in crops))
        self.assertEqual((world.items["wheat"], world.items["wheat_seeds"]), (0, 2))
        self.assertTrue(steps[-1]["result"]["advancement_confirmed"])

    def test_breed_rescans_for_parents_after_reaching_a_known_sheep_flock(self):
        for anchor in (6, 20):
            with self.subTest(anchor=anchor):
                world = SurvivalWorld({"wheat": 2}, is_day=True, time_of_day=6000,
                                      extra={(x, 63, z): "stone" for x in range(anchor - 1, anchor + 5)
                                             for z in range(-1, 2)})
                sheep = [_animal("sheep", i, (anchor + offset, 64, 0.5))
                         for i, offset in ((21, 1.5), (22, 2.5))]

                def observe_flock(w, **_):
                    return entities(*sheep) if w.st["pos"][0] >= anchor - 1 else entities()

                world.queue("advancements", progress(), progress(BREED))
                world.queue("get_entities", *([observe_flock] * 6))
                world.queue("interact", feed, feed)
                ex, state = world.session()
                memo = memo_for(state)
                memo.record_landmark("sheep_flock", (anchor, 64, 0))
                memo.record_landmark("sheep", (4, 64, 0))
                memo.mark_unreachable((4, 64, 0), category="landmark", cooldown_s=30)
                steps = drive(make("breed_animal", {}), ex, state)
                world.assert_exhausted()
                self.assertEqual(ex.acts, ["move_to", "interact", "interact"])
                self.assertEqual([(req["entity_id"], req["item"]) for op, req in world.calls if op == "interact"],
                                 [(21, "wheat"), (22, "wheat")])
                self.assertTrue(steps[-1]["result"]["advancement_confirmed"])

    def test_breed_does_not_leave_unsafe_positions_for_a_known_flock(self):
        anchor = (20, 64, 0)
        for case, status in (
            ("mine", {"pos": [0.5, 61, 0.5]}),
            ("sealed shelter", {}),
            ("safety intent", {}),
            ("weak at night", {"time_of_day": 15000, "is_day": False, "health": 9}),
        ):
            with self.subTest(case=case):
                day = {"is_day": True, "time_of_day": 6000}
                world = SurvivalWorld({"wheat": 2}, extra={(20, 63, 0): "stone"}, **(day | status))
                world.queue("advancements", progress())
                world.queue("get_entities", entities())
                ex, state = world.session()
                memo = memo_for(state)
                memo.record_landmark("sheep_flock", anchor)
                if case == "mine":
                    memo.set_mine_shaft((0, 64, 0), lowest_pos=(0, 61, 0))
                elif case == "sealed shelter":
                    state.set_sealed_shelter({"pos": world.st["pos"]})
                elif case == "safety intent":
                    state.set_safety_intent({"kind": "flee"})

                with self.assertRaises(EnvBlocked) as ctx:
                    drive(make("breed_animal", {}), ex, state)
                self.assertEqual((ctx.exception.missing_predicate, ctx.exception.wake_on),
                                 ("reachable_pair:auto", "entity_seen"))
                self.assertEqual(ex.acts, [])
                world.assert_exhausted()

    def test_breed_prunes_empty_flock_and_visits_another_in_the_same_attempt(self):
        empty, occupied = (10, 64, 0), (20, 64, 0)
        world = SurvivalWorld({"wheat": 2}, is_day=True, time_of_day=6000,
                              extra={(x, 63, z): "stone" for x in range(9, 25) for z in range(-1, 2)})
        sheep = [_animal("sheep", i, (x, 64, 0.5)) for i, x in ((21, 21.5), (22, 22.5))]

        def observe_flock(w, **_):
            return entities(*sheep) if w.st["pos"][0] >= 19 else entities()

        world.queue("advancements", progress(), progress(BREED))
        world.queue("get_entities", *([observe_flock] * 8))
        world.queue("interact", feed, feed)
        ex, state = world.session()
        memo = memo_for(state)
        for pos in (empty, occupied):
            memo.record_landmark("sheep_flock", pos)

        now = 100.0
        with patch.object(memo, "_clock", new=lambda: now):
            steps = drive(make("breed_animal", {}), ex, state)
            self.assertNotIn(empty, memo.landmarks("sheep_flock"))
            self.assertIn(occupied, memo.landmarks("sheep_flock"))
            for elapsed, expected in ((599, True), (600, False)):
                now = 100.0 + elapsed
                self.assertEqual(memo.is_blocked(empty, category="landmark", error_code="empty_flock_anchor"), expected)

        world.assert_exhausted()
        self.assertEqual([tuple(req["pos"]) for op, req in world.calls if op == "move_to"],
                         [(10.5, 64, 0.5), (20.5, 64, 0.5)])
        self.assertEqual([(req["entity_id"], req["item"]) for op, req in world.calls if op == "interact"],
                         [(21, "wheat"), (22, "wheat")])
        self.assertTrue(steps[-1]["result"]["advancement_confirmed"])

    def test_breed_visits_flock_instead_of_trying_to_feed_local_pigs_without_feed(self):
        world = SurvivalWorld({"wheat": 2}, is_day=True, time_of_day=6000,
                              extra={(x, 63, z): "stone" for x in range(19, 25) for z in range(-1, 2)})
        pigs = [_animal("pig", i, pos) for i, pos in ((31, FIRST["pos"]), (32, SECOND["pos"]))]
        sheep = [_animal("sheep", i, (x, 64, 0.5)) for i, x in ((21, 21.5), (22, 22.5))]
        world.queue("advancements", progress(), progress(BREED))
        world.queue("get_entities", entities(*pigs), *([entities(*sheep)] * 5))
        world.queue("interact", feed, feed)
        ex, state = world.session()
        memo_for(state).record_landmark("sheep", (20, 64, 0), dimension="overworld")
        drive(make("breed_animal", {}), ex, state)
        world.assert_exhausted()
        self.assertEqual(ex.acts, ["move_to", "interact", "interact"])
        self.assertEqual([(req["entity_id"], req["item"]) for op, req in world.calls if op == "interact"],
                         [(21, "wheat"), (22, "wheat")])

    def test_breed_without_a_pair_or_flock_waits_for_entity_evidence(self):
        world = SurvivalWorld({"wheat": 2})
        world.queue("advancements", progress())
        world.queue("get_entities", entities())
        ex, state = world.session()
        skill = make("breed_animal", {})
        with self.assertRaises(EnvBlocked) as ctx:
            drive(skill, ex, state)
        self.assertEqual((ctx.exception.missing_predicate, ctx.exception.wake_on),
                         ("reachable_pair:auto", "entity_seen"))
        self.assertEqual(ex.acts, [])
        world.assert_exhausted()
        planner = RulePlanner()
        planner.record_environment_block(skill, ctx.exception, state)
        self.assertIsNotNone(planner.environment_block(skill.goal))

        world.items = {"hay_block": 1}
        state.set_inventory(world.inventory())
        for x in range(3):
            for y in range(63, 66):
                observe_block(ex, (x, y, 0), force=True)
        world.queue("get_entities", entities(_animal("sheep", 21, FIRST["pos"]), _animal("sheep", 22, SECOND["pos"])))
        scan_entities(ex, state, "sheep")
        planner.refresh_environment_blocks(state)
        self.assertIsNone(planner.environment_block(skill.goal))

    def test_breed_accepts_new_nearby_juvenile_but_not_as_server_progress(self):
        world = self.breeding_world(extra_polls=1)
        world.queue("get_entities", entities(FIRST, SECOND, chicken(13, (2.1, 64, 0.5), baby=True)))
        _, steps = self.run_skill(world, "breed_animal")
        self.assertEqual(steps[-1]["result"], {"advancement_confirmed": False, "observed_offspring": True})

    def test_breed_missing_compatible_food_replans(self):
        world = SurvivalWorld({"wheat": 1})
        world.queue("advancements", progress())
        world.queue("get_entities", entities(_animal("cow", 21, FIRST["pos"]), _animal("cow", 22, SECOND["pos"])))
        world.queue("find_blocks", blocks())
        with self.assertRaisesRegex(Replan, "两份 wheat"):
            self.run_skill(world, "breed_animal", animal="cow")

    def test_breed_duplicate_entity_or_juvenile_is_environment_blocked(self):
        for other in (FIRST, chicken(12, (2.5, 64, 0.5), baby=True)):
            with self.subTest(other=other):
                world = SurvivalWorld({"wheat_seeds": 2})
                world.queue("advancements", progress())
                world.queue("get_entities", entities(FIRST, other))
                self.assert_blocked(world, "breed_animal", "reachable_pair:auto",
                                    "半径 32 格内最多 40 个候选", "entity_seen")

    def test_breed_waits_for_delayed_server_progress_after_two_feeds(self):
        world = self.breeding_world()
        elapsed = 0.0

        def tick(seconds):
            nonlocal elapsed
            elapsed += seconds

        def delayed_progress(_world, **_):
            return progress(BREED if elapsed >= 3 else None)

        world.queue("advancements", *([delayed_progress] * 3))
        world.queue("get_entities", entities(FIRST, SECOND), entities(FIRST, SECOND))
        with patch("mcagent.skills.survival_farm.sleep", side_effect=tick):
            actions, steps = self.run_skill(world, "breed_animal")
        self.assertEqual(actions, ["interact", "interact"])
        self.assertTrue(steps[-1]["result"]["advancement_confirmed"])

    def test_breed_two_successful_feeds_without_breeding_fail(self):
        world = self.breeding_world(extra_polls=3)
        world.queue("get_entities", *([entities(FIRST, SECOND)] * 3))
        with patch("mcagent.skills.survival_farm.sleep"), self.assertRaisesRegex(Replan, "尚未观察到繁殖"):
            self.run_skill(world, "breed_animal")

    def test_abort_breed_leaves_second_parent_unfed(self):
        world = self.breeding_world(action_count=1)
        self.assert_aborted(world, "breed_animal", 1, ["interact"])
        self.assertEqual(world.items["wheat_seeds"], 2)

    def bed_world(self, **status):
        world = SurvivalWorld(extra={BED: "white_bed", (3, 64, 0): "white_bed"}, **status)
        world.queue("find_blocks", blocks((BED, "white_bed")))
        return world

    def test_sleep_reuses_existing_bed_and_reads_sleeping_state(self):
        world = self.bed_world()
        world.queue("advancements", progress(), progress())
        world.queue("interact", sleep)
        actions, steps = self.run_skill(world, "sleep_in_bed")
        self.assertEqual(actions, ["interact"])
        self.assertTrue(steps[-1]["result"]["observed_sleeping"])

    def test_sleep_crafts_same_color_bed_then_rechecks_both_halves(self):
        table = (-2, 64, 0)
        world = SurvivalWorld(
            {"white_wool": 3, "red_wool": 1, "oak_planks": 3}, extra={table: "crafting_table"},
            armor_points=0,
            worn_armor={"head": {"name": "copper_helmet"}, "chest": {"name": "copper_chestplate"}},
        )
        world.queue("advancements", progress(), progress(SLEEP))
        world.queue("find_blocks", blocks(), {"blocks": [{"pos": list(table)}]})

        def craft_bed(world, *, item, **_):
            self.assertEqual(item, "white_bed")
            world.items["white_wool"] -= 3
            world.items["oak_planks"] -= 3
            world.items[item] = 1
            return {"crafted": item, "gained": 1}

        world.queue("craft", craft_bed)
        world.queue("place", place_bed)
        world.queue("interact", sleep)
        actions, _ = self.run_skill(world, "sleep_in_bed")
        self.assertEqual(actions, ["craft", "place", "interact"])
        self.assertEqual(world.items["red_wool"], 1)

    def test_sleep_mixed_wool_cannot_make_a_bed(self):
        world = SurvivalWorld({"white_wool": 2, "red_wool": 1, "oak_planks": 3}, armor_points=3)
        world.queue("advancements", progress())
        world.queue("find_blocks", blocks())
        with self.assertRaisesRegex(Replan, "3 块同色羊毛"):
            self.run_skill(world, "sleep_in_bed")

    def test_sleep_daytime_waits_for_night_and_threat_replans(self):
        daytime = SurvivalWorld(is_day=True)
        daytime.queue("advancements", progress())
        self.assert_blocked(daytime, "sleep_in_bed", "sleep_at_night", "当前主世界 /status 昼夜快照", "night")
        night = SurvivalWorld(nearest_hostile={"name": "skeleton", "dist": 6})
        night.queue("advancements", progress())
        with self.assertRaisesRegex(Replan, "敌对生物"):
            self.run_skill(night, "sleep_in_bed")

    def test_sleep_receipt_without_sleep_witness_fails(self):
        world = self.bed_world()
        world.queue("advancements", progress(), progress())
        world.queue("interact", {"slept": True})
        with self.assertRaisesRegex(Replan, "未复核到睡眠"):
            self.run_skill(world, "sleep_in_bed")

    def test_sleep_early_night_12542_woke_reentry_daytime_receipt_and_cannot_sleep(self):
        early = SurvivalWorld(is_day=True, time_of_day=12600, extra={BED: "white_bed", (3, 64, 0): "white_bed"})
        early.queue("advancements", progress(), progress(SLEEP))
        early.queue("find_blocks", blocks((BED, "white_bed")))
        early.queue("interact", sleep)
        actions, steps = self.run_skill(early, "sleep_in_bed")
        self.assertEqual(actions, ["interact"])
        self.assertTrue(steps[-1]["result"]["advancement_confirmed"])

        woke_world = self.bed_world()
        woke_world.queue("advancements", progress(), progress(), progress(SLEEP))
        woke_world.queue("interact", {"woke": True}, sleep)
        actions2, steps2 = self.run_skill(woke_world, "sleep_in_bed")
        self.assertEqual(actions2, ["interact", "interact"])
        self.assertTrue(steps2[-1]["result"]["advancement_confirmed"])

        daytime_race = self.bed_world()
        daytime_race.queue("advancements", progress())

        def turned_day(w, **_):
            w.st.update(is_day=True, time_of_day=100)
            return {"slept": False, "interacted": True, "daytime": True}

        daytime_race.queue("interact", turned_day)
        self.assert_blocked(daytime_race, "sleep_in_bed", "sleep_at_night", "当前主世界 /status 昼夜快照", "night")

        cannot_world = self.bed_world()
        cannot_world.queue("advancements", progress())
        cannot_world.queue("interact", ApiError("cannot_sleep", "did not leave bed within 2s"))
        with self.assertRaisesRegex(Replan, "cannot_sleep"):
            self.run_skill(cannot_world, "sleep_in_bed")

        wake_ok = SurvivalWorld(is_sleeping=True, extra={BED: "white_bed", (3, 64, 0): "white_bed"})

        def leave_bed(w, **_):
            w.st["is_sleeping"] = False
            return {"woke": True}

        wake_ok.queue("interact", leave_bed)
        ex, state = wake_ok.session()
        drive(wake_from_bed(ex, state, BED), ex)
        self.assertFalse(state.st["is_sleeping"])
        wake_ok.assert_exhausted()

    def test_abort_sleep_after_place_preserves_bed_and_does_not_interact(self):
        world = SurvivalWorld({"red_bed": 1})
        world.queue("advancements", progress())
        world.queue("find_blocks", blocks())
        world.queue("place", place_bed)
        self.assert_aborted(world, "sleep_in_bed", 1, ["place"])
        self.assertEqual(world.blocks[BED], "red_bed")

    def fish_world(self, *, extra=None):
        world = SurvivalWorld({"fishing_rod": 1, "salmon": 1}, extra={WATER: "water", **(extra or {})})
        world.queue("find_blocks", blocks((WATER, "water")))
        return world

    def test_fish_blocks_prepared_angler_in_deep_mine_but_not_at_entrance(self):
        world = SurvivalWorld({"string": 2, "stick": 3}, pos=[0.5, 13, 0.5])
        _, state = world.session()
        memo_for(state).set_mine_shaft((0, 64, 0), lowest_pos=(0, 13, 0))

        self.assertTrue(surface_return.is_underground(state))
        self.assertIn("地下矿道", CatchFish.blocked(state))
        state.set_status({**world.status(), "pos": [0.5, 64, 0.5]})
        self.assertEqual(CatchFish.blocked(state), "")

    def test_fish_in_mine_needs_confirmed_castable_water_not_just_a_sighting(self):
        ceiling = (2, 68, 0)
        world = SurvivalWorld({"fishing_rod": 1}, extra={WATER: "water", ceiling: "stone"})
        ex, state = world.session()
        surface_return.remember_underground(state)
        for x in range(3):
            for y in range(63, 72):
                observe_block(ex, (x, y, 0), force=True)

        self.assertIn("地下矿道", CatchFish.blocked(state))
        del world.blocks[ceiling]
        observe_block(ex, ceiling, force=True)
        self.assertEqual(CatchFish.blocked(state), "")

    def test_fish_reuses_rod_and_checks_delta_and_45_second_request(self):
        world = self.fish_world()
        world.queue("advancements", progress(), progress(FISH))
        world.queue("use_item", catch)
        actions, steps = self.run_skill(world, "catch_fish")
        self.assertEqual(actions, ["use_item"])
        req = next(req for op, req in world.calls if op == "use_item")
        self.assertEqual((req["timeout_ms"], req["target"], req["stop_on"]), (45000, {"pos": list(WATER)}, ("hurt", "death")))
        self.assertEqual(steps[-1]["result"], {"caught": "salmon", "gained": 1, "advancement_confirmed": True})

    def test_fish_records_casts_false_bites_and_handles_timeout_cannot_use_interrupted(self):
        world = self.fish_world()
        world.queue("advancements", progress(), progress(FISH))

        def recast_catch(w, **_):
            w.items["cod"] = 1
            return {"used": "fishing_rod", "caught": "cod", "wait_ms": 14200, "casts": 2, "false_bites": 1}

        world.queue("use_item", recast_catch)
        _, steps = self.run_skill(world, "catch_fish")
        self.assertEqual((steps[-1]["casts"], steps[-1]["false_bites"], steps[-1]["wait_ms"]), (2, 1, 14200))

        for error, expected in (
            (ApiError("timeout", "no bite", {"casts": 3, "false_bites": 2, "in_water": True}), "casts=3.*false_bites=2"),
            (ApiError("cannot_use", "no bobber"), "cannot_use"),
            (ApiError("interrupted", "hurt", {"cause": "hurt", "casts": 1, "inner_code": "timeout"}), "cause=hurt.*casts=1"),
        ):
            with self.subTest(code=error.code):
                err_world = self.fish_world()
                err_world.queue("advancements", progress())
                err_world.queue("use_item", error)
                with self.assertRaisesRegex(Replan, expected):
                    self.run_skill(err_world, "catch_fish")

    def test_fish_missing_rod_and_string_replan(self):
        world = SurvivalWorld({"stick": 3, "string": 1})
        world.queue("advancements", progress())
        with self.assertRaisesRegex(Replan, "2 根线"):
            self.run_skill(world, "catch_fish")

    def test_fish_water_without_clear_surface_is_environment_blocked(self):
        world = self.fish_world(extra={(2, 68, 0): "stone"})
        world.queue("advancements", progress())
        self.assert_blocked(world, "catch_fish", "reachable_open_water", "半径 16 格内最多 10 个候选", "site_seen")

    def test_fish_rejects_garbage_empty_payload_and_unconfirmed_old_fish(self):
        for caught in ("leather", "enchanted_book", None, "salmon"):
            with self.subTest(caught=caught):
                world = self.fish_world()
                world.queue("advancements", progress(), *([progress()] if caught == "salmon" else []))
                world.queue("use_item", {"caught": caught})
                with self.assertRaisesRegex(Replan, "未确认|未获"):
                    self.run_skill(world, "catch_fish")

    def test_abort_fish_clears_observed_active_rod_once(self):
        world = self.fish_world()
        world.queue("advancements", progress())

        def incomplete(world, **_):
            world.st["using_item"] = {"name": "fishing_rod", "elapsed_ms": 1000}
            return {"caught": None}

        world.queue("use_item", incomplete)
        self.assert_aborted(world, "catch_fish", 1, ["use_item"])
        self.assertEqual([op for op, _ in world.calls if op == "stop"], ["stop"])

    def test_goals_with_existing_server_progress_issue_no_action(self):
        for skill, goal in (("plant_seed", PLANT), ("breed_animal", BREED), ("sleep_in_bed", SLEEP), ("catch_fish", FISH)):
            with self.subTest(skill=skill):
                world = SurvivalWorld()
                world.queue("advancements", progress(goal))
                self.assertEqual(self.run_skill(world, skill), ([], []))

    def test_material_declarations_match_seed_split_bed_and_rod_paths(self):
        world = SurvivalWorld({"wheat_seeds": 3, "white_wool": 3, "oak_planks": 3, "fishing_rod": 1})
        _, state = world.session()
        self.assertEqual(PlantSeed.material_plan({}, state), (("wheat_seeds", 1, "consume"),))
        self.assertEqual(BreedAnimal.material_plan({}, state), (("wheat_seeds", 2, "consume"),))
        self.assertEqual(SleepInBed.material_plan({}, state), (("white_wool", 3, "consume"), ("oak_planks", 3, "consume")))
        self.assertEqual(CatchFish.material_plan({}, state), (("fishing_rod", 1, "borrow"),))
        self.assertEqual(world.calls, [])

    def test_pure_material_plan_holds_one_hoe_or_shearing_route(self):
        world = SurvivalWorld({"wheat_seeds": 1, "stick": 2, "oak_planks": 3, "red_wool": 2, "shears": 1})
        _, state = world.session()
        self.assertEqual(PlantSeed.material_plan({}, state),
                         (("wheat_seeds", 1, "consume"), ("stick", 2, "consume"), ("oak_planks", 2, "consume")))
        self.assertEqual(SleepInBed.material_plan({}, state),
                         (("shears", 1, "borrow"), ("red_wool", 2, "consume"), ("oak_planks", 3, "consume")))
        self.assertEqual(world.calls, [])

    def test_not_ready_status_or_scan_replans_for_farm_camp_and_fish(self):
        for skill_cls, skill_name, items in (
            (PlantSeed, "plant_seed", {"wheat_seeds": 1}),
            (BreedAnimal, "breed_animal", {"wheat_seeds": 2}),
            (SleepInBed, "sleep_in_bed", {"white_bed": 1}),
            (CatchFish, "catch_fish", {"fishing_rod": 1}),
        ):
            with self.subTest(skill=skill_name):
                world = SurvivalWorld(items, ready=False, is_day=True)
                world.queue("advancements", progress())
                ex, state = world.session()
                self.assertTrue(skill_cls.blocked(state))
                with self.assertRaisesRegex(Replan, "not_ready|尚未就绪"):
                    drive(make(skill_name, {}), ex, state)
                world.assert_exhausted()

        race_world = SurvivalWorld({"wheat_seeds": 2}, ready=True)
        race_world.queue("advancements", progress())
        race_world.queue("get_entities", ApiError("not_ready", "dimension transition"))
        with self.assertRaisesRegex(Replan, "not_ready"):
            self.run_skill(race_world, "breed_animal")

    def test_plant_blocked_accepts_raw_logs_from_prep_wood(self):
        for items, expect_unblocked in (
            ({"oak_log": 2}, True),
            ({"oak_log": 1, "stick": 2}, True),
            ({"oak_log": 1}, True),  # 1 log -> 4 planks -> 2 planks + 4 sticks
            ({"stick": 1}, False),
            ({}, False),
        ):
            with self.subTest(items=items):
                world = SurvivalWorld(items)
                _, state = world.session()
                self.assertEqual(PlantSeed.blocked(state) == "", expect_unblocked)

    def test_plant_objective_is_blocked_in_known_mine_until_return_to_entrance(self):
        entry, bottom = (0, 64, 0), (4, 60, 0)
        world = SurvivalWorld({"wheat_seeds": 1, "stone_hoe": 1, "stone_pickaxe": 1},
                              pos=[4.5, 60, 0.5], is_day=True)
        _, state = world.session()
        memo_for(state).set_mine_shaft(entry, lowest_pos=bottom)
        planner = RulePlanner(target_goal="plant_seed")

        skill, reason = planner.expand_objective_skill(state)
        self.assertIsNone(skill)
        self.assertIn("地下矿道", reason)
        self.assertIn("地下矿道", PlantSeed.blocked(state))

        state.set_status({**world.status(), "pos": [0.5, 64, 0.5]})
        self.assertIsInstance(planner.expand_objective_skill(state)[0], PlantSeed)

    def test_plant_allows_verified_surface_even_if_old_shaft_matches(self):
        exit_cell = (4, 60, 0)
        world = SurvivalWorld({"wheat_seeds": 1, "stone_hoe": 1}, pos=[4.5, 60, 0.5])
        _, state = world.session()
        memo_for(state).set_mine_shaft((0, 64, 0), lowest_pos=exit_cell)
        surface_return._confirm(state, surface_return._mine(state, create=True), exit_cell)

        self.assertEqual(PlantSeed.blocked(state), "")

    def test_plant_nether_wart_ignores_overworld_shaft_at_same_coordinates(self):
        world = SurvivalWorld({"nether_wart": 1}, dimension="the_nether", pos=[4.5, 60, 0.5])
        _, state = world.session()
        memo_for(state).set_mine_shaft((0, 64, 0), lowest_pos=(4, 60, 0))

        self.assertEqual(PlantSeed.blocked(state), "")

    def test_plant_crafts_planks_sticks_table_and_hoe_from_raw_logs(self):
        world = SurvivalWorld({"wheat_seeds": 1, "oak_log": 2}, extra={FIELD: "dirt"})
        world.queue("advancements", progress(), progress(PLANT))
        world.queue(
            "find_blocks",
            blocks((FIELD, "dirt")),      # initial _planting_site
            blocks(),                     # craft_recipe(wooden_hoe) table check -> none
            blocks((FIELD, "dirt")),      # post-hoe _planting_site
        )

        def craft_step(w, *, item, count=1, **_):
            if item == "oak_planks":
                w.items["oak_log"] -= 1
                w.items["oak_planks"] = w.items.get("oak_planks", 0) + 4
            elif item == "stick":
                w.items["oak_planks"] -= 2
                w.items["stick"] = w.items.get("stick", 0) + 4
            elif item == "crafting_table":
                w.items["oak_planks"] -= 4
                w.items["crafting_table"] = w.items.get("crafting_table", 0) + 1
            elif item == "wooden_hoe":
                return craft_hoe(w, item=item)
            return {"crafted": item}

        world.queue("craft", craft_step, craft_step, craft_step, craft_step, craft_step)
        world.queue("place", place_table)
        world.queue("interact", till, plant)
        actions, steps = self.run_skill(world, "plant_seed")
        self.assertIn("place", actions)
        self.assertEqual(actions.count("interact"), 2)
        self.assertEqual(steps[-1]["result"], {"crop": "wheat", "advancement_confirmed": True})
        self.assertEqual(world.items.get("wooden_hoe"), 1)
        self.assertEqual(world.items.get("wheat_seeds"), 0)

    def test_plant_allows_standing_on_passable_short_grass_and_mid_jump_landing(self):
        from unittest import mock

        grass_stand = (1, 64, 0)
        world = SurvivalWorld(
            {"wheat_seeds": 1},
            extra={FIELD: "farmland", grass_stand: "short_grass"},
        )
        world.st["pos"] = [0.5, 64.0, 0.5]
        world.queue("advancements", progress(), progress(PLANT))
        world.queue("find_blocks", blocks((FIELD, "farmland")))

        # Simulate mid-jump landing on first status check after move_to, then grounded on next poll
        status_polls = {"n": 0, "target": [1.5, 64.0, 0.5]}
        orig_status = world.status

        def status_with_settle(timeout=10):
            st = orig_status(timeout)
            t = status_polls["target"]
            if status_polls["n"] == 1:
                status_polls["n"] += 1
                return {**st, "pos": [t[0], t[1] + 0.9, t[2]], "on_ground": False}
            if status_polls["n"] >= 2:
                return {**st, "pos": list(t), "on_ground": True}
            return st

        world.status = status_with_settle

        def move_to_grass(w, *, pos, **_):
            status_polls["target"] = list(pos)
            status_polls["n"] = 1
            air_pos = [pos[0], pos[1] + 0.9, pos[2]]
            w.st["pos"] = air_pos
            return {"pos": air_pos}

        # Put short_grass on ALL 4 neighbors of FIELD so whichever stand is chosen has short_grass!
        for nb in ((1, 64, 0), (3, 64, 0), (2, 64, 1), (2, 64, -1)):
            world.blocks[nb] = "short_grass"
        world.queue("move_to", move_to_grass)
        world.queue("interact", plant)
        world.st["pos"] = [-2.5, 64.0, 0.5]
        with mock.patch("mcagent.skills.field.time.sleep", return_value=None):
            actions, steps = self.run_skill(world, "plant_seed")
        self.assertEqual(actions, ["move_to", "interact"])
        self.assertEqual(steps[-1]["result"], {"crop": "wheat", "advancement_confirmed": True})


class GatherFoodTests(unittest.TestCase):
    def test_harvests_static_food_before_hunting_nearby_prey(self):
        cow = _animal("cow", 1, (6.5, 64, 0.5))
        bush = (2, 64, 0)
        for world, item in (
            (FoodWorld(entities=[cow], blocks={bush: "sweet_berry_bush"},
                       block_props={bush: {"age": 2}}), "sweet_berries"),
            (FoodWorld(entities=[cow, {"id": 2, "type": "item", "name": "item", "item": "carrotx2",
                                       "pos": [17.5, 64, 0.5]}],
                       blocks={(17, 63, 0): "grass_block"}), "carrot"),
        ):
            with self.subTest(item=item):
                ex, state = world.session()
                drive(make("gather_food", {"target_restore": 4, "cook": False}), ex, state)
                self.assertGreaterEqual(state.count(item), 2)
                self.assertNotIn("attack", ex.acts)

    def test_near_prey_beats_far_sheep_even_when_wool_is_needed(self):
        world = FoodWorld(entities=[_animal("sheep", 1, (31.5, 64, 0.5)), _animal("cow", 2)])
        ex, state = world.session()
        drive(make("gather_food", {"target_restore": 4, "cook": False}), ex, state)
        self.assertEqual(state.count("beef"), 2)
        self.assertEqual([req["entity_id"] for op, req in world.calls if op == "attack"], [2])

    def test_two_low_displacement_failures_allow_only_one_short_recovery_stride(self):
        class StuckWorld(FoodWorld):
            def move_to(self, x=None, z=None, **kw):
                dest = kw["pos"]
                self.calls.append(("move_to", {"pos": dest}))
                if dest[0] == 4.5:
                    self.st["pos"][0] -= 1
                    return {"pos": dest}  # Receipt is not evidence of actual displacement.
                self.st["pos"][0] += 0.5
                raise ApiError("stalled", "no motion")

        world = StuckWorld(
            pos=(8.5, 64, 0.5),
            blocks={(-1, 63, 0): "grass_block", (4, 63, 0): "grass_block"},
            entities=[_animal("cow", i, (x, 64, 0.5)) for i, x in enumerate((15.5, 18.5, 21.5), 1)],
        )
        ex, state = world.session()
        skill = make("gather_food", {"target_restore": 4, "cook": False})
        with self.assertRaises(EnvBlocked) as blocked:
            drive(skill, ex, state)
        self.assertEqual([req["pos"][0] for op, req in world.calls if op == "move_to"], [15.5, 18.5, 4.5])
        self.assertEqual(blocked.exception.wake_on, "food_source_moved")
        planner = RulePlanner()
        planner.record_environment_block(skill, blocked.exception, state)
        state.set_status({**state.snapshot(), "pos": [6.5, 64, 0.5]})
        planner.refresh_environment_blocks(state)
        self.assertIsNotNone(planner.environment_block(skill.goal))
        state.set_status({**state.snapshot(), "pos": [16.5, 64, 0.5]})
        planner.refresh_environment_blocks(state)
        self.assertIsNotNone(planner.environment_block(skill.goal))
        state.set_status({**state.snapshot(), "pos": [32.5, 64, 0.5]})
        planner.refresh_environment_blocks(state)
        self.assertIsNotNone(planner.environment_block(skill.goal))
        state.set_status({**state.snapshot(), "pos": [56.5, 64, 0.5]})
        planner.refresh_environment_blocks(state)
        self.assertIsNone(planner.environment_block(skill.goal))

    def test_recovery_with_three_blocks_of_progress_keeps_the_shared_prey_limit(self):
        class AdvancingWorld(FoodWorld):
            def move_to(self, x=None, z=None, **kw):
                dest = kw["pos"][0]
                self.calls.append(("move_to", {"pos": kw["pos"]}))
                if dest == -3.5:
                    self.st["pos"][0] -= 3
                    raise ApiError("stalled", "recovery moved three blocks before stalling")
                if dest > 12.5:
                    self.st["pos"][0] += 2
                raise ApiError("path_not_found", "blocked")

        world = AdvancingWorld(
            blocks={(-4, 63, 0): "grass_block"},
            entities=[_animal("cow", i, (x, 64, 0.5)) for i, x in
                      enumerate((8.5, 12.5, 16.5, 20.5, 24.5, 28.5), 1)],
        )
        ex, state = world.session()
        with self.assertRaises(EnvBlocked):
            drive(make("gather_food", {"target_restore": 4, "cook": False}), ex, state)
        self.assertEqual([req["pos"][0] for op, req in world.calls if op == "move_to"], [8.5, 12.5, -3.5, 16.5, 20.5])

    def test_second_attempt_inherits_first_attempt_and_stride_time(self):
        elapsed = 0.0

        class SlowWorld(FoodWorld):
            def move_to(self, x=None, z=None, **kw):
                nonlocal elapsed
                dest, timeout = kw["pos"], kw["timeout"]
                elapsed += timeout
                self.calls.append(("timed_move", (dest[0], timeout)))
                if dest[0] == 24.5:
                    return super().move_to(x, z, **kw)
                raise ApiError("stalled", "no motion")

        world = SlowWorld(blocks={(24, 63, 0): "grass_block"},
                          entities=[_animal("cow", 1, (8.5, 64, 0.5)), _animal("cow", 2, (62.5, 64, 0.5))])
        world.st["food"] = 17
        ex, state = world.session()
        with (patch("mcagent.skills.survival_food.monotonic", side_effect=lambda: elapsed),
              patch("mcagent.skills.food_forage.monotonic", side_effect=lambda: elapsed),
              self.assertRaises(EnvBlocked)):
            drive(make("gather_food", {"target_restore": 4, "cook": False}), ex, state)
        self.assertEqual([req for op, req in world.calls if op == "timed_move"], [(8.5, 6), (24.5, 6), (62.5, 8)])
        self.assertEqual(elapsed, 20)

    def test_unripe_bush_and_unreachable_hay_are_skipped_until_blacklist_expires(self):
        class BlockedHayWorld(FoodWorld):
            def move_to(self, x=None, z=None, **kw):
                self.calls.append(("blocked_move", {"pos": kw["pos"]}))
                raise ApiError("path_not_found", "blocked")

        bush, hay = (2, 64, 0), (10, 64, 0)
        world = BlockedHayWorld(blocks={bush: "sweet_berry_bush", hay: "hay_block"},
                                block_props={bush: {"age": 1}})
        ex, state = world.session()
        elapsed = 0.0
        with (patch.object(voxel_cache_for(state), "_clock", side_effect=lambda: elapsed),
              patch("mcagent.skills.food_forage.monotonic", side_effect=lambda: elapsed)):
            for _ in range(2):
                with self.assertRaises(EnvBlocked):
                    drive(make("gather_food", {"target_restore": 4, "cook": False}), ex, state)
                world.block_props[bush] = {"age": 3}
            self.assertNotIn("interact", ex.acts)
            elapsed = 120
            with self.assertRaises(EnvBlocked):
                drive(make("gather_food", {"target_restore": 4, "cook": False}), ex, state)
            self.assertNotIn("interact", ex.acts)
            elapsed = 180
            drive(make("gather_food", {"target_restore": 4, "cook": False}), ex, state)
        self.assertEqual(state.count("sweet_berries"), 3)
