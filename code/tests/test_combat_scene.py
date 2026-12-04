import unittest
from unittest.mock import patch

from mcagent.runtime import EnvBlocked, Replan
from mcagent.skills.combat import HuntMob
from mcagent.skills.combat_scene import check_solo_hunt
from mcagent.skills.testing import drive
from test_combat import CombatWorld, mob


class DayHuntTests(unittest.TestCase):
    def test_day_only_relaxation_reaches_actual_hunt(self):
        target = mob("zombie")
        extra = mob("skeleton", identifier=92, pos=(12.5, 64, 0.5))
        for day in (True, False):
            with self.subTest(day=day):
                world = CombatWorld({"stone_sword": 1}, held="stone_sword", entities=[target, extra])
                del world.blocks[1, 65, 2], world.blocks[1, 65, 3]
                world.st["is_day"] = day
                world.st["nearest_hostile"] = {"id": extra["id"], "name": extra["name"], "dist": 12}
                ex, state = world.session()
                if day:
                    world.attack_result(progress=("minecraft:adventure/kill_a_mob",))
                    drive(HuntMob(), ex, state)
                    self.assertEqual(ex.acts, ["attack"])
                else:
                    with self.assertRaises(EnvBlocked):
                        drive(HuntMob(), ex, state)
                    self.assertEqual(ex.acts, [])

    def test_day_recheck_uses_two_samples_and_only_exempts_open_sun(self):
        target = mob("spider")
        for name, before, after, roof, blocked in (
            ("zombie", 8, 7, False, False),
            ("zombie", 8, 7, True, True),
            ("zombie", 5, 5, False, True),
            ("silverfish", 7, 7.5, False, False),
            ("silverfish", 7, 6.5, False, True),
            ("creeper", 7, 7.5, False, True),
        ):
            with self.subTest(name=name, after=after, roof=roof):
                first = mob(name, identifier=92, pos=(0.5, 64, 0.5 + before))
                second = mob(name, identifier=92, pos=(0.5, 64, 0.5 + after))
                world = CombatWorld({"stone_sword": 1}, entities=[target, second])
                if roof:
                    world.blocks[(0, 67, int(second["pos"][2]))] = "stone"
                world.st["is_day"] = True
                ex, state = world.session()
                with patch("mcagent.skills.day_hunt.sleep"):
                    if blocked:
                        with self.assertRaisesRegex(Replan, "威胁"):
                            check_solo_hunt(ex, state, target, status=state.snapshot(), entities=[target, first],
                                            day_hunt=True)
                    else:
                        check_solo_hunt(ex, state, target, status=state.snapshot(), entities=[target, first],
                                        day_hunt=True)

    def test_spider_hunt_paths_to_neutral_spider_one_block_up_at_hp_13(self):
        target = mob("spider", pos=(9.5, 65, 0.5), category="other")
        class DayCombatWorld(CombatWorld):
            def attack(self, entity_id, timeout_ms, *, weapon, **kwargs):
                if weapon != "stone_sword":
                    raise AssertionError(f"unexpected weapon: {weapon}")
                return super().attack(entity_id, timeout_ms, **kwargs)

        world = DayCombatWorld({"stone_sword": 1}, held="stone_sword", entities=[target])
        world.st.update(health=13, is_day=True)
        world.blocks.update({(x, 64, z): "stone" for x in range(6, 14) for z in range(-4, 5)})

        def approach(w, *, pos, rng, **_):
            self.assertEqual((pos, rng), (target["pos"], 2))
            w.st["pos"] = [7.5, 65, 0.5]
            return {"pos": w.st["pos"], "dist": 2}

        world.queue("move_to", approach)
        world.attack_result(loot={"string": 2})
        ex, state = world.session()
        drive(HuntMob(target="spider", drop="string", count=2), ex, state)
        self.assertEqual(ex.acts, ["move_to", "attack"])
        self.assertEqual(state.count("string"), 2)
