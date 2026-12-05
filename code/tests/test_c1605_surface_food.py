"""C-1605: open old mine treads and emergency hunting on slopes."""
import unittest
from time import monotonic
from unittest.mock import patch

from mcagent.client import ApiError
from mcagent.skills import make, mine_return, surface_return
from mcagent.skills.sightline import block_cell
from mcagent.skills.testing import GridWorld, drive
from mcagent.skills.world_memo import memo_for
from test_sprint1_survival_food import FoodWorld, _animal, _hostile


def pasture_support(animals):
    return {(x, y - 1, z): "grass_block" for x, y, z in (block_cell(a["pos"]) for a in animals)}


class OldMineTreadTests(unittest.TestCase):
    def test_distant_confirmed_exit_does_not_hide_open_surface_tread(self):
        for roof, error, surface_y, underground in (
            ("air", None, 80, False),
            ("stone", None, 80, True),
            ("air", "timeout", 80, True),
            ("air", None, 88, True),
        ):
            with self.subTest(roof=roof, error=error, surface_y=surface_y):
                world = GridWorld(pos=(0.5, 84, 0.5), blocks={(0, 86, 0): roof})
                ex, state = world.session()
                memo_for(state).remember_mine_segment((-6, 90, 0), lowest_pos=state.pos)
                with patch.object(surface_return, "confirmed_surface", return_value=(10, surface_y, 0)):
                    if error:
                        with patch.object(world, "get_block", side_effect=ApiError(error)):
                            self.assertTrue(mine_return.is_underground_in_mine(ex, state))
                    else:
                        self.assertEqual(mine_return.is_underground_in_mine(ex, state), underground)


class EmergencyHuntTests(unittest.TestCase):
    def hunt(self, animals, *, health, food, supplies=None, fallback_herd=False, bred=False):
        world = FoodWorld(pos=(0.5, 84, 0.5), items={"stone_sword": 1, **(supplies or {})},
                          blocks=pasture_support(animals), entities=animals, health=health, food=food, bred=bred)
        ex, state = world.session()
        hunt = make("gather_food", {})
        drive(hunt._hunt_animals(ex, state, set(), 0, monotonic() + 5, before_forage=state.snapshot(),
                                 epoch=ex._preempt_epoch, seen_prey=set(), fallback_herd=fallback_herd), ex)
        return [req["entity_id"] for op, req in world.calls if op == "attack"], state

    def test_crisis_without_ready_food_hunts_nearest_parent_once(self):
        animals = [_animal("cow", 2, (2, 91, 0.5)), _animal("sheep", 1, (2.8, 90, 1.7))]
        for health, food, fallback_herd in ((5.2, 13, False), (5.2, 18, False), (20, 15, False), (5.2, 13, True)):
            with self.subTest(health=health, food=food, fallback_herd=fallback_herd):
                attacked, state = self.hunt(animals, health=health, food=food, fallback_herd=fallback_herd)
                self.assertEqual(attacked, [1])
                self.assertGreater(state.count("mutton"), 0)

    def test_ready_food_and_noncrisis_each_keep_parent_protection(self):
        animals = [_animal("cow", 1, (2.5, 84, 0.5)), _animal("sheep", 2, (3.5, 84, 0.5))]
        for health, food, supplies in ((20, 20, {"bread": 1}), (5.2, 13, {"bread": 1}), (20, 16, {})):
            with self.subTest(health=health, food=food, supplies=supplies):
                attacked, _ = self.hunt(animals, health=health, food=food, supplies=supplies)
                self.assertEqual(attacked, [])

    def test_legal_prey_takes_priority_over_a_closer_protected_parent(self):
        animals = [_animal("sheep", 1, (1.5, 84, 0.5))]
        animals.extend(_animal("cow", eid, (eid + 2.5, 84, 0.5)) for eid in (2, 3, 4))
        attacked, _ = self.hunt(animals, health=5.2, food=13)
        self.assertEqual(attacked, [2])

    def test_normal_hunt_accepts_24_block_rise_but_not_25(self):
        animals = [
            _animal("cow", 1, (1.5, 109, 0.5)),  # Closer in 3D, but too high.
            _animal("cow", 2, (10.5, 108, 0.5)),
        ]
        attacked, _ = self.hunt(animals, health=20, food=16, bred=True)
        self.assertEqual(attacked, [2])

    def test_emergency_slope_limit_still_excludes_juveniles_and_threats(self):
        animals = [
            _animal("sheep", 1, (1.5, 84, 0.5), baby=True),
            _animal("cow", 2, (14.5, 84, 0.5)),
            _hostile("zombie", 10, (15.5, 84, 0.5)),
            _animal("sheep", 3, (1.5, 117, 0.5)),  # Too high, but nearer than the legal slope target.
            _animal("cow", 4, (10.5, 116, 0.5)),
        ]
        attacked, state = self.hunt(animals, health=5.2, food=13)
        self.assertEqual(attacked, [4])
        self.assertGreater(state.count("beef"), 0)

    def test_gather_food_cooks_meat_after_hunting_from_open_old_tread(self):
        sheep = _animal("sheep", 1, (2.5, 90, 0.5))
        world = FoodWorld(pos=(0.5, 84, 0.5), items={"stone_sword": 1, "coal": 1}, entities=[sheep],
                          blocks={(0, 83, 0): "grass_block", (3, 90, 0): "furnace", **pasture_support([sheep])},
                          health=5.2, food=13, bred=False)
        ex, state = world.session()
        memo_for(state).remember_mine_segment((-6, 90, 0), lowest_pos=state.pos)
        with patch.object(surface_return, "confirmed_surface", return_value=(10, 80, 0)):
            drive(make("gather_food", {"cook": True, "target_restore": 12}), ex, state)
        self.assertEqual(state.count("cooked_mutton"), 2)
