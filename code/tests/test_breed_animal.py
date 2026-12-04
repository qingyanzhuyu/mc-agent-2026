"""C-1251: observed herds, verified luring, and parent preservation."""
import math
import time
import unittest
from unittest.mock import patch

from mcagent.runtime import EnvBlocked
from mcagent.skills import make
from mcagent.skills.testing import drive
from mcagent.skills.world_memo import harvest_passive_landmarks, memo_for
from test_sprint1_survival_food import FoodWorld, _animal
from test_survival import BREED, SurvivalWorld, progress


class Pasture(SurvivalWorld):
    def __init__(self, parents, items, *, visible_from=-10, extra=None, follow=True):
        floor = {(x, 63, z): "grass_block" for x in range(-4, 55) for z in range(-3, 4)}
        super().__init__(items, floor | (extra or {}), is_day=True, time_of_day=6000)
        self.parents = parents
        self.held = None
        self.feeds = []
        self.visible_from = visible_from
        self.follow = follow

    def get_entities(self, radius=32, types=None):
        return {"entities": [p for p in self.parents if self.st["pos"][0] >= self.visible_from
                             and math.dist(self.st["pos"], p["pos"]) <= radius
                             and (not types or p["name"] in types)]}

    def equip(self, item, slot="hand", *, stop_on=None):
        super().equip(item, slot, stop_on=stop_on)
        self.held = item
        return {"held": {"name": item}}

    def move_to(self, *args, **kwargs):
        old = self.st["pos"]
        receipt = super().move_to(*args, **kwargs)
        if self.follow and self.held == "wheat_seeds":
            # The second chicken follows short steps, stopping 2.5 blocks short of the player.
            p = self.parents[1]
            if math.dist(old, p["pos"]) <= 5 and math.dist(old, self.st["pos"]) <= 4:
                here = self.st["pos"]
                distance = math.dist(p["pos"], here)
                if distance > 2.5:
                    p["pos"] = [a + (b - a) * (1 - 2.5 / distance) for a, b in zip(p["pos"], here)]
        return receipt

    def interact(self, pos=None, entity_id=None, item=None, **_):
        self.assert_ready_to_feed(entity_id)
        self.items[item] -= 1
        self.feeds.append((entity_id, item))
        return {"used": {item: 1}}

    def assert_ready_to_feed(self, entity_id):
        if math.dist(*(p["pos"] for p in self.parents)) > 3:
            raise AssertionError("parents fed before being brought together")
        if math.dist(self.st["pos"], next(p["pos"] for p in self.parents if p["id"] == entity_id)) > 3:
            raise AssertionError("attempted remote feeding")

    def advancements(self, **_):
        return progress(BREED if len(self.feeds) == 2 else None)

    def find_blocks(self, types=None, radius=16, limit=20, **_):
        return {"blocks": [{"name": name, "pos": pos} for pos, name in self.blocks.items()
                           if name in (types or ()) and math.dist(pos, self.st["pos"]) <= radius][:limit]}


class BreedAnimalTests(unittest.TestCase):
    def test_lures_chickens_fifteen_blocks_apart_before_feeding(self):
        for follows in (True, False):
            with self.subTest(follows=follows):
                world = Pasture([_animal("chicken", 11, (5.5, 64, 0.5)), _animal("chicken", 12, (20.5, 64, 0.5))],
                                {"wheat_seeds": 2}, follow=follows)
                ex, state = world.session()
                with patch("mcagent.skills.survival_farm.sleep"):
                    if follows:
                        steps = drive(make("breed_animal", {}), ex, state)
                        self.assertTrue(steps[-1]["result"]["advancement_confirmed"])
                        self.assertEqual(world.feeds, [(11, "wheat_seeds"), (12, "wheat_seeds")])
                    else:
                        with self.assertRaisesRegex(EnvBlocked, "引不过来"):
                            drive(make("breed_animal", {}), ex, state)
                        self.assertEqual(world.feeds, [])
                self.assertEqual(ex.acts[0], "equip")
                self.assertGreaterEqual(ex.acts.count("move_to"), 2)

    def test_approaches_an_already_assembled_pair_twenty_blocks_away(self):
        world = Pasture([_animal("pig", 21, (20.5, 64, 0.5)), _animal("pig", 22, (21.5, 64, 0.5))],
                        {"carrot": 2})
        ex, state = world.session()
        drive(make("breed_animal", {}), ex, state)
        self.assertEqual(ex.acts[0], "move_to")
        self.assertEqual(world.feeds, [(21, "carrot"), (22, "carrot")])

    def test_uses_cow_flock_from_previous_observation(self):
        world = Pasture([_animal("cow", 21, (21.5, 64, 0.5)), _animal("cow", 22, (22.5, 64, 0.5))],
                        {"wheat": 2}, visible_from=17)
        ex, state = world.session()
        harvest_passive_landmarks(state, entities=world.parents)
        skill = make("breed_animal", {})
        self.assertTrue(skill.can_start(state))
        drive(skill, ex, state)
        self.assertEqual(ex.acts[0], "move_to")
        self.assertEqual(world.feeds, [(21, "wheat"), (22, "wheat")])

    def test_harvests_remembered_hay_and_unpacks_it_to_feed(self):
        hay = (4, 64, 0)
        world = Pasture([_animal("cow", 21, (1.5, 64, 0.5)), _animal("cow", 22, (2.5, 64, 0.5))],
                        {}, extra={hay: "hay_block"})
        ex, state = world.session()
        memo_for(state).ingest_find_blocks({"blocks": [{"name": "hay_block", "pos": hay}]})

        def unpack(w, *, item, count, **_):
            self.assertEqual((item, count, w.items["hay_block"]), ("wheat", 1, 1))
            w.items["hay_block"] -= 1
            w.items["wheat"] = 9
            return {"crafted": item, "gained": 9}

        world.queue("craft", unpack)
        skill = make("breed_animal", {"animal": "cow"})
        self.assertTrue(skill.can_start(state))
        drive(skill, ex, state)
        self.assertNotIn(hay, world.blocks)
        self.assertEqual(world.feeds, [(21, "wheat"), (22, "wheat")])
        self.assertEqual(state.count("wheat"), 7)

    def test_food_hunt_leaves_two_adults_even_if_there_is_a_lamb(self):
        for adults, completed, expected in ((2, False, 0), (3, False, 1), (2, True, 2)):
            with self.subTest(adults=adults, completed=completed):
                flock = [_animal("sheep", i, (1.5 + 0.5 * i, 64, 0.5)) for i in range(1, adults + 1)]
                flock.append(_animal("sheep", 10, (1.5, 64, 0.5), baby=True))
                world = FoodWorld(items={"stone_sword": 1}, entities=flock, food=12, bred=completed)
                ex, state = world.session()
                hunt = make("gather_food", {})
                drive(hunt._hunt_animals(ex, state, set(), 0, time.monotonic() + 5,
                                         before_forage=state.snapshot(), epoch=ex._preempt_epoch, seen_prey=set()), ex)
                attacked = [req["entity_id"] for op, req in world.calls if op == "attack"]
                self.assertEqual(len(attacked), expected)

    def test_cools_empty_cow_flock_before_visiting_next(self):
        empty, occupied = (9, 64, 0), (25, 64, 0)
        world = Pasture([_animal("cow", 21, (26.5, 64, 0.5)), _animal("cow", 22, (27.5, 64, 0.5))],
                        {"wheat": 2}, visible_from=21)
        ex, state = world.session()
        memo = memo_for(state)
        for pos in (empty, occupied):
            memo.record_landmark("cow_flock", pos)
        drive(make("breed_animal", {}), ex, state)
        self.assertTrue(memo.is_blocked(empty, category="landmark", error_code="empty_flock_anchor"))
        self.assertIn(occupied, memo.landmarks("cow_flock"))
        self.assertEqual(world.feeds, [(21, "wheat"), (22, "wheat")])
