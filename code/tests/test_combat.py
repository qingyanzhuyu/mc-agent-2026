"""离线的战斗夹具。世界变化由用例的回执明确安排。"""
import unittest
from copy import deepcopy
from time import monotonic
from unittest.mock import patch

from mcagent.client import ApiError
from mcagent.loop.goals import GoalSpec
from mcagent.loop.policy import CampaignPlanner, RulePlanner
from mcagent.loop.starter_skills import CraftGear
from mcagent.loop.strategy_async import clone_state_for_worker
from mcagent.runtime import EnvBlocked, Replan, SafetyMonitor, State
from mcagent.skills import base as skill_base
from mcagent.skills import make
from mcagent.skills.combat import DeflectSkeletonArrow, FireCrossbow, HuntMob, ShootMob, _kill_criteria
from mcagent.skills.combat_scene import DEFLECT, KILL_MOB, OL_BETSY, SHOOT_ARROW
from mcagent.skills.safety_escape import EmergencyEscape
from mcagent.skills.scripted_world import ScriptedWorld
from mcagent.skills.testing import drive


def mob(name="skeleton", *, identifier=91, pos=(5.5, 64, 0.5), category="hostile"):
    return {"name": name, "id": identifier, "pos": list(pos), "dist": 5,
            "type": category, "health": 16}


class CombatWorld(ScriptedWorld):
    def __init__(self, items=None, *, entities=(), held=None, offhand=None):
        blocks = {(x, 63, z): "stone" for x in range(-4, 16) for z in range(-4, 5)}
        blocks.update({(1, 65, z): "stone" for z in (2, 3)})
        super().__init__(blocks=blocks, items=items)
        self.st.update(dimension="overworld", is_day=False)
        self.entities = list(entities)
        self.seen = set()
        self.held = held
        self.offhand = offhand
        self.visible_blocks = []
        self.control_supported = False

    def supports(self, route):
        return self.control_supported if route == "control" else None

    def inventory(self, timeout=10):
        snapshot = super().inventory(timeout)
        if self.held:
            snapshot["held"] = {"name": self.held, "count": 1}
        if self.offhand:
            snapshot["offhand"] = {"name": self.offhand, "count": 1, "slot": 45}
            for stack in snapshot["items"]:
                if stack["name"] == self.offhand:
                    stack["slot"] = 45
        return snapshot

    def get_entities(self, radius=32, types=None):
        def observe(radius, types):
            return {"entities": deepcopy([row for row in self.entities
                                          if not types or row["type"] in types or row["name"] in types])}
        return self._reply("get_entities", dict(radius=radius, types=types), fallback=observe)

    def find_blocks(self, types=None, radius=16, limit=20, properties=None, mature=None):
        return {"blocks": [{"pos": list(pos), "name": self.blocks[pos]}
                           for pos in self.visible_blocks if not types or self.blocks[pos] in types][:limit]}

    def advancements(self, status="completed", include_recipes=False):
        return self._reply("advancements", dict(status=status, include_recipes=include_recipes),
                           fallback=lambda **_: _progress(*sorted(self.seen)))

    def stops(self):
        return [op for op, _ in self.calls if op == "stop"]

    def stop(self):
        self.st.update(busy=None, using_item=None)
        return super().stop()

    def equip_expected(self):
        def equip(world, item, slot, **_):
            if slot == "off-hand":
                world.offhand = item
            else:
                world.held = item
            return {"equipped": {"name": item}}
        self.queue("equip", equip)

    def shot(self, ammo="arrow", *, progress=(), spent=1, using=False):
        def shoot(world, **request):
            if spent:
                world.items[ammo] -= spent
            world.seen.update(progress)
            if using:
                world.st["using_item"] = {"name": request["weapon"]}
            return {"fired": True, "used": {ammo: spent}, "aim": {"predicted_miss": 0.0}}
        self.queue("shoot", shoot)

    def attack_result(self, *, progress=(), loot=None, killed=True, busy=False):
        def attack(world, entity_id, **_):
            if killed:
                world.entities = [row for row in world.entities if row["id"] != entity_id]
            world.seen.update(progress)
            for name, count in (loot or {}).items():
                world.items[name] = world.items.get(name, 0) + count
            if busy:
                world.st["busy"] = "attack"
            return {"killed": True, "hits": 1}
        self.queue("attack", attack)

    def shield_pulse(self, *, progress=(), damaged=False, disappear=False, using=False):
        def use(world, **_):
            world.st["blocking"] = True
            if using:
                world.st["using_item"] = {"name": "shield"}
            if damaged:
                world.st["health"] -= 1
            if disappear:
                world.entities = []
            world.seen.update(progress)
            return {"used": "shield", "blocked_ms": 1100}
        self.queue("use_item", use)
        if "posture" not in self._replies:
            def lower(world, shield=None, **_):
                world.st["blocking"] = bool(shield)
                return {"blocking": world.st["blocking"]}
            self.queue("posture", lower)

    def workbench(self):
        table = (0, 64, -2)
        self.blocks[table] = "crafting_table"
        self.visible_blocks.append(table)

    def craft_batch(self, product, ingredients, output=1):
        def craft(world, item, count, **_):
            if (item, count) != (product, 1):
                raise AssertionError(f"未预期的配方请求 {item=} {count=}")
            for name, quantity in ingredients.items():
                world.items[name] -= quantity
            world.items[product] = world.items.get(product, 0) + output
            return {"crafted": item, "gained": output}
        self.queue("craft", craft)


def _progress(*ids):
    return {"ready": True, "advancements": [{"id": key, "status": "completed"} for key in ids]}


class CombatTestCase(unittest.TestCase):
    def setUp(self):
        clock = patch("mcagent.skills.combat_scene.time.sleep", return_value=None)
        clock.start()
        self.addCleanup(clock.stop)

    def run_skill(self, world, skill):
        ex, state = world.session()
        records = drive(skill, ex, state)
        world.assert_exhausted()
        return ex, state, records

    def assert_env(self, world, skill, missing, wake="chunk_moved"):
        ex, state = world.session()
        with self.assertRaises(EnvBlocked) as caught:
            drive(skill, ex, state)
        self.assertEqual(caught.exception.missing_predicate, missing)
        self.assertIn("20 格", caught.exception.searched_volume)
        self.assertEqual(caught.exception.wake_on, wake)
        self.assertEqual(ex.acts, [])

    def assert_replan(self, world, skill, error, actions=()):
        ex, state = world.session()
        with self.assertRaisesRegex(Replan, error):
            drive(skill, ex, state)
        self.assertEqual(ex.acts, list(actions))
        world.assert_exhausted()


def progress_records(records):
    return [row["result"] for row in records if row["op"] == "combat_progress"]


class CounterattackTests(CombatTestCase):
    def encounter(self, self_hp, target_hp, *, offhand=None):
        target = mob("zombie", pos=(2.5, 64, 0.5))
        if target_hp is None:
            del target["health"]
        else:
            target["health"] = target_hp
        items = {"stone_sword": 1}
        if offhand == "totem_of_undying":
            items.update(shield=1, totem_of_undying=1)
        world = CombatWorld(items, entities=(target,), held="stone_sword", offhand=offhand)
        world.control_supported = True  # Emergency retreat still uses /control.
        world.blocks.update({(x, 63, z): "stone" for x in range(-12, 0) for z in range(-8, 9)})
        world.st.update(health=self_hp, held={"name": "stone_sword"},
                        offhand={"name": offhand} if offhand else None,
                        nearest_hostile={"id": target["id"], "name": target["name"], "dist": 2})
        return world

    def exchange(self, world, self_hp, target_hp=None, *, killed=False):
        def attack(w, entity_id, max_hits, **_):
            target, = w.entities
            self.assertEqual(entity_id, target["id"])
            w.st["health"] = self_hp
            if target_hp is not None:
                target["health"] = target_hp
            if killed:
                w.entities.clear()
                w.st["nearest_hostile"] = None
            return {"killed": killed, "hits": 1 if killed else max_hits}
        world.queue("attack", attack)

    def retreat(self, world, self_hp):
        def sprint(w, **_):
            self.assertEqual(w.st["health"], self_hp)
            x, y, z = w.st["pos"]
            w.st["pos"] = [x - 2.5, y, z]
            w.st["nearest_hostile"]["dist"] += 2.5
            return {"pos": w.st["pos"], "moved": 2.5}
        world.queue("control", sprint, sprint, sprint)

    def test_unshielded_retreats_before_cooldown_at_three_hp_lost_without_progress(self):
        for target_hp, offhand in ((None, None), (20, None), (None, "totem_of_undying")):
            with self.subTest(target_hp=target_hp, offhand=offhand):
                world = self.encounter(16.4, target_hp, offhand=offhand)
                self.exchange(world, 13.4)
                self.retreat(world, 13.4)

                with patch("mcagent.skills.combat_eval.wait_attack_cooldown") as cooldown:
                    ex, _, _ = self.run_skill(world, EmergencyEscape(intent="flee"))

                self.assertEqual(ex.acts[:2], ["attack", "control"])
                self.assertEqual(ex.acts.count("attack"), 1)
                cooldown.assert_not_called()

    def test_unshielded_retreats_at_four_hp_lost_over_two_rounds_without_a_finisher(self):
        world = self.encounter(16.4, 20)
        self.exchange(world, 14.4, 15)
        self.exchange(world, 12.4, 12)
        self.retreat(world, 12.4)

        with patch("mcagent.skills.combat_eval.wait_attack_cooldown") as cooldown:
            ex, _, _ = self.run_skill(world, EmergencyEscape(intent="flee"))

        self.assertEqual(ex.acts[:3], ["attack", "attack", "control"])
        self.assertEqual(ex.acts.count("attack"), 2)
        cooldown.assert_called_once()

    def test_unshielded_counts_cooldown_damage_with_unknown_target_hp(self):
        # G-837: 17 HP before the first exchange; 12.5 HP when the next swing was ready.
        world = self.encounter(17, None)
        self.exchange(world, 15.2)
        self.retreat(world, 12.5)

        def take_damage(*_):
            world.st["health"] = 12.5

        with patch("mcagent.skills.combat_eval.wait_attack_cooldown", side_effect=take_damage):
            ex, _, _ = self.run_skill(world, EmergencyEscape(intent="flee"))

        self.assertEqual(ex.acts[:2], ["attack", "control"])
        self.assertEqual(ex.acts.count("attack"), 1)

    def test_unshielded_allows_one_observed_finishing_swing_after_losing_four_hp(self):
        world = self.encounter(18, 20)
        self.exchange(world, 16, 10)
        self.exchange(world, 14, 3)
        self.exchange(world, 11, killed=True)

        with patch("mcagent.skills.combat_eval.wait_attack_cooldown"):
            ex, _, _ = self.run_skill(world, EmergencyEscape(intent="flee"))

        self.assertEqual(ex.acts, ["attack", "attack", "attack"])
        self.assertEqual([req["max_hits"] for op, req in world.calls if op == "attack"], [2, 2, 1])

    def test_kill_receipt_clears_the_threat_even_without_target_hp(self):
        world = self.encounter(17, None)
        self.exchange(world, 12.5, killed=True)
        ex, _, _ = self.run_skill(world, EmergencyEscape(intent="flee"))
        self.assertEqual(ex.acts, ["attack"])


class HuntMobTests(CombatTestCase):
    def test_criteria_loaded_and_registry(self):
        self.assertEqual(len(_kill_criteria()), 41)
        self.assertIn("parched", _kill_criteria())
        self.assertNotIn("cow", _kill_criteria())
        self.assertEqual(make("hunt_mob").verified, "live")

    def test_normal_melee_equip_then_reward(self):
        world = CombatWorld({"stone_sword": 1}, entities=[mob("spider")])
        world.control_supported = True
        world.equip_expected()

        def chase(w, forward, sprint, **_):
            self.assertTrue(forward and sprint)
            w.st["pos"] = [3.5, 64, 0.5]
            return {"pos": w.st["pos"]}

        def strike(w, hit, stop_on, **_):
            self.assertEqual((hit, stop_on), (1, ("death",)))
            target = w.entities.pop()
            w.items["string"] = 2
            w.seen.add(KILL_MOB)
            return {"hits": [{"entity": {"id": target["id"]}}], "hit_interval_ms": 625}

        world.queue("control", chase, strike)
        ex, state, records = self.run_skill(world, HuntMob())
        self.assertEqual(ex.acts, ["equip", "control", "control"])
        self.assertEqual(state.count("string"), 2)
        self.assertEqual(progress_records(records), [{KILL_MOB: True}])
        world.assert_exhausted()

    def test_first_kill_can_take_a_lone_zombie_without_cover(self):
        world = CombatWorld({"stone_sword": 1}, held="stone_sword", entities=[mob("zombie")])
        del world.blocks[1, 65, 2], world.blocks[1, 65, 3]
        world.attack_result(progress=(KILL_MOB,))
        ex, _, records = self.run_skill(world, HuntMob())
        self.assertEqual(ex.acts, ["attack"])
        self.assertEqual(progress_records(records), [{KILL_MOB: True}])

    def test_rules_dispatch_scanned_lone_zombie_before_soft_night_retreat(self):
        zombie = mob("zombie", pos=(7.5, 64, 0.5))
        world = CombatWorld({"stone_sword": 1}, held="stone_sword", entities=[zombie])
        del world.blocks[1, 65, 2], world.blocks[1, 65, 3]
        world.st["nearest_hostile"] = {"id": zombie["id"], "name": "zombie", "dist": 7}
        world.control_supported = True
        ex, state = world.session()
        state.record_entity_observation(state.world_scope(), monotonic(), state.pos, 32, ("hostile",), [zombie])

        def approach(w, **request):
            self.assertTrue(request["forward"])
            w.st["pos"] = [5.5, 64, 0.5]
            return {"pos": w.st["pos"]}

        def strike(w, **request):
            self.assertEqual(request["hit"], 1)
            w.entities.clear()
            w.seen.add(KILL_MOB)
            return {"hits": [{"entity": {"id": zombie["id"]}}]}

        world.queue("control", approach, strike)
        skill = RulePlanner().choose(state).skill
        self.assertIsInstance(skill, HuntMob)
        self.assertEqual(progress_records(drive(skill, ex, state)), [{KILL_MOB: True}])
        world.assert_exhausted()

    def test_open_ground_does_not_admit_a_second_hostile_creeper_or_low_health(self):
        for name, hp, extra in (("zombie", 20, [mob("skeleton", identifier=92, pos=(-12, 64, 0.5))]),
                                ("creeper", 20, []), ("zombie", 15, [])):
            with self.subTest(name=name, hp=hp, extra=extra):
                world = CombatWorld({"stone_sword": 1}, held="stone_sword", entities=[mob(name), *extra])
                del world.blocks[1, 65, 2], world.blocks[1, 65, 3]
                world.st["health"] = hp
                self.assert_env(world, HuntMob(target=name), f"safe_hostile:{name}", "entity_seen")

    def test_open_ground_stops_pursuit_on_new_hostile_or_hp_below_twelve(self):
        for low_hp in (False, True):
            with self.subTest(low_hp=low_hp):
                world = CombatWorld({"stone_sword": 1}, held="stone_sword", entities=[mob("zombie")])
                del world.blocks[1, 65, 2], world.blocks[1, 65, 3]

                def swing(w, **_):
                    if low_hp:
                        w.st["health"] = 11
                    else:
                        w.entities.append(mob("skeleton", identifier=92, pos=(-12, 64, 0.5)))
                    return {"killed": False, "hits": 1}

                world.queue("attack", swing)
                self.assert_replan(world, HuntMob(), "低于 12|第二只", ("attack", "move_to"))

    def hunt_planner(self, *, other_goals=(), clock=None):
        self.enterContext(patch.dict(skill_base._COOLDOWN, clear=True))
        kill = GoalSpec("hunt", "猎怪", "T1", 100, HuntMob.name,
                        done_advancements=(KILL_MOB,), stage="graduated")
        goals = (kill, *other_goals)
        options = {"clock": clock} if clock is not None else {}
        return CampaignPlanner(
            ledger=goals, target_goal=",".join(goal.id for goal in goals),
            registry={HuntMob.name: HuntMob, CraftGear.name: CraftGear},
            strategy="rule", **options,
        )

    def run_blocked_hunt(self, planner, ex, state):
        skill = planner.select(state, []).skill
        self.assertIsInstance(skill, HuntMob)
        with self.assertRaisesRegex(EnvBlocked, "无法复核当前脚下支撑") as caught:
            drive(skill, ex, state)
        self.assertEqual(ex.acts, [])
        planner.record_environment_block(skill, caught.exception, state)
        return caught.exception

    def test_rule_hunts_once_on_canopy_then_yields_and_rediscovers_from_dry_ground(self):
        world = CombatWorld({"stone_sword": 1, "oak_planks": 2}, entities=[mob("spider")], held="stone_sword")
        world.st["pos"] = [0.1, 64, 0.5]
        world.blocks.update({(0, 63, 0): "air", (-1, 63, 0): "oak_leaves"})
        ex, state = world.session()
        loot = GoalSpec("loot", "掉落物", "T1", 30, HuntMob.name,
                        skill_args=(("target", "spider"), ("drop", "string")),
                        done_items=("string>=1",), stage="graduated")
        sticks = GoalSpec("sticks", "木棍", "T1", 5, CraftGear.name,
                          skill_args=(("item", "stick"),), done_items=("stick>=1",), stage="graduated")
        now = [0.0]
        planner = self.hunt_planner(other_goals=(loot, sticks), clock=lambda: now[0])

        get_block = world.get_block

        def drift(pos):
            world.st["pos"][0] = 0.2  # 同脚格且碰撞箱仍只覆盖原来的两列。
            return get_block(pos)

        with patch.object(world, "get_block", side_effect=drift):
            blocked = self.run_blocked_hunt(planner, ex, state)
        self.assertEqual(blocked.missing_predicate, "solid_surface_stance")
        self.assertEqual(blocked.wake_on, "cell_or_inventory_changed")
        self.assertIn("(0, 64, 0)", blocked.searched_volume)
        for elapsed in (0.5, 8.1, 150.0):
            now[0] = elapsed
            world.st["pos"] = [0.2, 64, 0.5]  # 中心点仍在失败的脚格。
            state.set_status(world.status())
            self.assertEqual(set(planner.blocked_targets(state, "hunt,loot,sticks")), {"hunt", "loot"})
            decision = planner.select(state, [])
            self.assertIsInstance(decision.skill, CraftGear)
            self.assertFalse(decision.cooldown_blocked)
        self.assertEqual(ex.acts, [])
        world.st.update(dimension="the_nether")
        state.set_status(world.status())
        self.assertEqual(planner.blocked_targets(state, "hunt,loot"), {})
        world.st.update(dimension="overworld")
        state.set_status(world.status())
        self.assertEqual(set(planner.blocked_targets(state, "hunt,loot")), {"hunt", "loot"})

        world.craft_batch("stick", {"oak_planks": 2}, output=4)
        drive(decision.skill, ex, state)
        planner.record_skill_outcome(CraftGear.name, ok=True)

        world.st["pos"] = [0.5, 64, 1.5]  # 同区块的实底。
        state.set_status(world.status())
        self.assertEqual(planner.blocked_targets(state, "hunt,loot"), {})
        decision = planner.select(state, [])
        self.assertIsInstance(decision.skill, HuntMob)
        world.attack_result(progress=(KILL_MOB,), loot={"string": 1})
        drive(decision.skill, ex, state)
        self.assertEqual(ex.acts, ["craft", "attack"])
        world.assert_exhausted()

    def test_inventory_change_wakes_suspended_hunt(self):
        world = CombatWorld({"stone_sword": 1}, held="stone_sword")
        world.blocks[(0, 63, 0)] = "oak_leaves"
        ex, state = world.session()
        planner = self.hunt_planner()
        self.run_blocked_hunt(planner, ex, state)
        self.assertIsNone(planner.select(state, []).skill)
        world.items["shield"] = 1
        state.set_inventory(world.inventory())
        self.assertIsInstance(planner.select(state, []).skill, HuntMob)

    def test_drift_onto_an_unchecked_support_column_does_not_suspend_hunt(self):
        world = CombatWorld({"stone_sword": 1}, held="stone_sword")
        world.blocks[(0, 63, 0)] = "oak_leaves"
        ex, state = world.session()
        get_block = world.get_block

        def drift(pos):
            world.st["pos"][0] = 0.8  # 同脚格，但碰撞箱现在也覆盖隔壁的石头。
            return get_block(pos)

        with (patch.object(world, "get_block", side_effect=drift),
              self.assertRaisesRegex(Replan, "无法复核当前脚下支撑") as caught):
            drive(HuntMob(), ex, state)
        self.assertNotIsInstance(caught.exception, EnvBlocked)
        self.assertEqual(ex.acts, [])

    def test_new_solid_support_at_same_stance_wakes_without_treating_leaves_as_ground(self):
        world = CombatWorld({"stone_sword": 1}, entities=[mob("spider")], held="stone_sword")
        world.blocks[(0, 63, 0)] = "birch_leaves"
        ex, state = world.session()
        planner = self.hunt_planner()
        self.run_blocked_hunt(planner, ex, state)
        state.set_risk_context(void_guard=True)
        monitor = SafetyMonitor(world, state, ex)
        monitor.tick(force_status=True)
        self.assertIsNone(planner.select(state, []).skill)

        world.blocks[(0, 63, 0)] = "stone"
        state.set_support({})  # 模拟周边方块变化时既有的支撑缓存失效。
        monitor.tick(force_status=True)
        decision = planner.select(state, [])
        self.assertIsInstance(decision.skill, HuntMob)
        world.attack_result(progress=(KILL_MOB,))
        drive(decision.skill, ex, state)
        self.assertEqual(ex.acts, ["attack"])

    def test_unknown_support_does_not_suspend_hunt(self):
        world = CombatWorld({"stone_sword": 1}, held="stone_sword")
        world.st["pos"] = [0.1, 64, 0.5]
        world.queue("get_block", {"name": "air"}, ApiError("not_loaded", "corner unavailable"))
        ex, state = world.session()
        with self.assertRaisesRegex(Replan, "无法复核当前脚下支撑") as caught:
            drive(HuntMob(), ex, state)
        self.assertNotIsInstance(caught.exception, EnvBlocked)
        self.assertEqual(ex.acts, [])
        world.assert_exhausted()

    def test_damage_or_dimension_change_during_support_read_does_not_suspend(self):
        for changed in ({"health": 19}, {"dimension": "the_nether"}):
            with self.subTest(changed=changed):
                world = CombatWorld({"stone_sword": 1}, held="stone_sword")

                def displaced(world, **_):
                    world.st.update(changed)
                    return {"name": "birch_leaves"}

                world.queue("get_block", displaced)
                ex, state = world.session()
                with self.assertRaises(Replan) as caught:
                    drive(HuntMob(), ex, state)
                self.assertNotIsInstance(caught.exception, EnvBlocked)
                self.assertEqual(ex.acts, [])

    def test_support_lost_after_attack_stops_without_suspending_the_stance(self):
        world = CombatWorld({"stone_sword": 1}, entities=[mob("spider")], held="stone_sword")

        def lose_footing(world, **_):
            world.blocks[(0, 63, 0)] = "air"
            world.invalidate_block_cache()
            world.entities.clear()
            return {"killed": True, "hits": 1}

        world.queue("attack", lose_footing)
        ex, state = world.session()
        with self.assertRaisesRegex(Replan, "无法复核当前脚下支撑") as caught:
            drive(HuntMob(), ex, state)
        self.assertNotIsInstance(caught.exception, EnvBlocked)
        self.assertEqual(ex.acts, ["attack"])
        world.assert_exhausted()

    def test_missing_sword(self):
        self.assert_replan(CombatWorld(), HuntMob(), "近战剑")

    def test_any_still_requires_both_hostile_type_and_vanilla_species(self):
        world = CombatWorld({"stone_sword": 1}, entities=[
            mob("cow"), mob("spider", identifier=92, category="animal"),
        ])
        self.assert_env(world, HuntMob(), "safe_hostile:any", "entity_seen")

    def test_no_default_creeper_and_daytime_parched_eligible(self):
        world = CombatWorld({"stone_sword": 1}, entities=[mob("creeper")], held="stone_sword")
        world.st["is_day"] = True
        self.assert_env(world, HuntMob(), "safe_hostile:any", "entity_seen")
        world.entities = [mob("parched")]
        world.attack_result(progress=(KILL_MOB,))
        ex, _, _ = self.run_skill(world, HuntMob(target="parched"))
        self.assertEqual(ex.acts, ["attack"])

    def test_kill_receipt_with_live_mob_fails_and_retreats(self):
        world = CombatWorld({"stone_sword": 1}, entities=[mob()], held="stone_sword")
        world.attack_result(killed=False)
        self.assert_replan(world, HuntMob(), "未确认击杀", ("attack", "move_to"))

    def test_completed_kill_shortcuts_and_repeatable_loot_uses_stock_threshold(self):
        world = CombatWorld({"stone_sword": 1, "string": 2}, entities=[mob("spider")], held="stone_sword")
        world.seen.add(KILL_MOB)
        self.assertFalse(self.run_skill(world, HuntMob())[0].acts)
        world.attack_result(loot={"string": 2})
        args = dict(target="minecraft:spider", drop="string", count=4)
        ex, state, records = self.run_skill(world, HuntMob(**args))
        self.assertEqual(ex.acts, ["attack"])
        self.assertEqual(state.count("string"), 4)
        self.assertFalse(progress_records(records))
        self.assertFalse(self.run_skill(world, HuntMob(**args))[0].acts)

    def test_pickup_is_measured_separately(self):
        world = CombatWorld({"stone_sword": 1}, entities=[mob("spider")], held="stone_sword")

        def kill(world, **_):
            world.entities = [{"id": 12, "name": "item", "type": "item",
                               "pos": [0.5, 64, -1.5], "item": "stringx2"}]
            return {"killed": True}

        def pickup(world, **request):
            world.st["pos"] = list(request["pos"])
            world.items["string"] = 2
            return {"pos": world.st["pos"]}

        world.queue("attack", kill)
        world.queue("move_to", pickup)
        ex, _, records = self.run_skill(world, HuntMob(target="spider", drop="string", count=2))
        self.assertEqual(ex.acts, ["attack", "move_to"])
        self.assertEqual([row["result"] for row in records if row["op"] == "combat_drops"], [{}, {"string": 2}])

    def test_abort_stops_observed_leftover_pursuit(self):
        world = CombatWorld({"stone_sword": 1}, entities=[mob()], held="stone_sword")
        world.attack_result(busy=True)
        ex, state = world.session()
        skill = HuntMob()
        self.assertFalse(skill.step(ex, state))
        skill.abort()
        self.assertIsNone(world.st["busy"])
        self.assertEqual(ex.acts, ["attack"])

    def test_attack_no_such_entity_stalled_and_interrupted_by_stop(self):
        for err, expected in (
            (ApiError("no_such_entity", "entity 91 not visible"), "no_such_entity"),
            (ApiError("stalled", "stuck on boat"), "stalled"),
        ):
            with self.subTest(code=err.code):
                world = CombatWorld({"stone_sword": 1}, entities=[mob()], held="stone_sword")
                world.queue("attack", err)
                self.assert_replan(world, HuntMob(), expected, ("attack", "move_to"))

        stop_world = CombatWorld({"stone_sword": 1}, entities=[mob()], held="stone_sword")
        stop_world.queue("attack", {"killed": False, "hits": 2, "interrupted_by": "stop"})
        self.assert_replan(stop_world, HuntMob(), "interrupted_by=stop", ("attack",))


class DeflectTests(CombatTestCase):
    def test_completed_progress_blocks_with_shield_and_nearby_skeleton(self):
        world = CombatWorld({"shield": 1})
        world.st["nearest_hostile"] = {"name": "skeleton", "dist": 10}
        _, state = world.session()
        state.completed_advancements = {DEFLECT}
        for current in (state, clone_state_for_worker(state)):
            self.assertIn("已完成 deflect_arrow", DeflectSkeletonArrow.blocked(current))

    def test_nearby_skeleton_is_required_even_with_shield(self):
        world = CombatWorld({"shield": 1})
        for nearest in (None, {"name": "zombie", "dist": 5}, {"name": "skeleton", "dist": 24.1}):
            with self.subTest(nearest=nearest):
                world.st["nearest_hostile"] = nearest
                _, state = world.session()
                self.assertIn("未观察到骷髅", DeflectSkeletonArrow.blocked(state))

    def test_nearest_skeleton_allows_unfinished_deflection(self):
        world = CombatWorld({"shield": 1})
        world.st["nearest_hostile"] = {"name": "minecraft:skeleton", "dist": 10}
        _, state = world.session()
        self.assertEqual(DeflectSkeletonArrow.blocked(state), "")

    def test_recent_skeleton_scan_uses_current_position_and_reaches_worker(self):
        world = CombatWorld({"shield": 1})
        world.st["nearest_hostile"] = {"name": "zombie", "dist": 5}
        _, state = world.session()
        state.record_entity_observation(
            state.world_scope(), monotonic(), state.pos, 32, ("hostile",),
            [mob("parched", pos=(24.5, 64, 0.5))],
        )
        self.assertEqual(DeflectSkeletonArrow.blocked(state), "")
        self.assertEqual(DeflectSkeletonArrow.blocked(clone_state_for_worker(state)), "")

        world.st["pos"] = [-0.5, 64, 0.5]
        state.set_status(world.status())
        self.assertIn("未观察到骷髅", DeflectSkeletonArrow.blocked(state))

    def test_daytime_parched_equips_offhand_and_releases(self):
        world = CombatWorld({"shield": 1}, entities=[mob("parched")])
        world.st["is_day"] = True
        world.equip_expected()
        world.shield_pulse(progress=(DEFLECT,))
        ex, _, records = self.run_skill(world, DeflectSkeletonArrow())
        self.assertEqual(ex.acts, ["equip", "use_item"])
        request = next(args for op, args in world.calls if op == "use_item")
        self.assertEqual((request["target"], request["source"], request["stop_on"]),
                         ({"entity_id": 91}, "off-hand", ("hurt", "death")))
        self.assertFalse(world.st.get("blocking"))
        self.assertEqual(progress_records(records), [{DEFLECT: True}])

    def test_missing_shield_and_no_skeleton(self):
        self.assert_replan(CombatWorld(), DeflectSkeletonArrow(), "战斗备料还缺")
        world = CombatWorld({"shield": 1}, entities=[mob("zombie")])
        world.st["is_day"] = True
        self.assert_env(world, DeflectSkeletonArrow(), "safe_skeleton_arrow_lane", "night")

    def test_success_receipt_cannot_prove_block_and_wait_is_bounded(self):
        world = CombatWorld({"shield": 1}, entities=[mob()], offhand="shield")
        for _ in range(3):
            world.shield_pulse()
        self.assert_replan(world, DeflectSkeletonArrow(), "3 次上限", ("use_item", "use_item", "use_item", "move_to"))

    def test_unsafe_health_or_target_loss_releases_and_withdraws(self):
        for change in ("damaged", "disappear"):
            with self.subTest(change=change):
                world = CombatWorld({"shield": 1}, entities=[mob()], offhand="shield")
                if change == "damaged":
                    world.st["health"] = 14  # A hit takes health below the existing combat floor.
                world.shield_pulse(**{change: True})
                self.assert_replan(world, DeflectSkeletonArrow(), "生命|离开视野", ("use_item", "move_to"))
                self.assertFalse(world.st["blocking"])

    def test_abort_releases_shield_and_never_restarts_pulse(self):
        world = CombatWorld({"shield": 1}, entities=[mob()], offhand="shield")
        world.shield_pulse(using=True)
        ex, state = world.session()
        skill = DeflectSkeletonArrow()
        self.assertFalse(skill.step(ex, state))
        self.assertTrue(world.st["blocking"])
        skill.abort()
        self.assertFalse(world.st["blocking"])
        self.assertIsNone(world.st["using_item"])
        self.assertEqual(ex.acts, ["use_item"])

    def test_completed_progress_needs_no_shield(self):
        world = CombatWorld()
        world.seen.add(DEFLECT)
        self.assertFalse(self.run_skill(world, DeflectSkeletonArrow())[0].acts)

    def test_deflect_succeeds_after_knockback_push_and_halts_on_interrupted_by_stop(self):
        world = CombatWorld({"shield": 1}, entities=[mob()], offhand="shield")

        def pushed_block(w, **_):
            w.st["blocking"] = True
            w.st["pos"] = [-0.5, 64.0, 0.5]
            w.seen.add(DEFLECT)
            return {"used": "shield", "blocked_ms": 1100}

        world.queue("use_item", pushed_block)
        ex, _, records = self.run_skill(world, DeflectSkeletonArrow())
        self.assertEqual(ex.acts, ["use_item"])
        self.assertEqual(progress_records(records), [{DEFLECT: True}])
        self.assertFalse(world.st["blocking"])

        stop_world = CombatWorld({"shield": 1}, entities=[mob()], offhand="shield")
        stop_world.queue("use_item", {"used": "shield", "blocked_ms": 220, "interrupted_by": "stop"})
        self.assert_replan(stop_world, DeflectSkeletonArrow(), "interrupted_by=stop", ("use_item",))


class RangedTests(CombatTestCase):
    def test_bow_hit_reports_inventory_delta_and_progress(self):
        world = CombatWorld({"bow": 1, "arrow": 2}, entities=[mob()])
        world.shot(progress=(SHOOT_ARROW,))
        ex, state, records = self.run_skill(world, ShootMob())
        self.assertEqual(ex.acts, ["shoot"])
        self.assertEqual(state.count("arrow"), 1)
        shot = next(row for row in records if row["op"] == "combat_shot")
        self.assertEqual(shot["ammo_spent"], {"arrow": 1})
        self.assertEqual(progress_records(records), [{SHOOT_ARROW: True}])

    def test_daylight_builds_bow_and_shoots_observed_animal_without_cover(self):
        cow = mob("cow", category="animal")
        world = CombatWorld({"string": 3, "stick": 3, "arrow": 1}, entities=[cow])
        world.st["is_day"] = True
        world.blocks.pop((1, 65, 2))
        world.blocks.pop((1, 65, 3))
        world.workbench()
        world.craft_batch("bow", {"string": 3, "stick": 3})
        world.shot(progress=(SHOOT_ARROW,))
        ex, state, records = self.run_skill(world, ShootMob())
        self.assertEqual(ex.acts, ["craft", "shoot"])
        self.assertEqual((state.count("bow"), state.count("arrow")), (1, 0))
        request = next(args for op, args in world.calls if op == "shoot")
        self.assertEqual((request["entity_id"], request["pos"]), (cow["id"], None))
        self.assertEqual(progress_records(records), [{SHOOT_ARROW: True}])

    def test_daylight_builds_bow_and_arrows_to_hit_neutral_spider(self):
        spider = mob("spider", category="other")
        world = CombatWorld({"string": 3, "stick": 4, "flint": 1, "feather": 1}, entities=[spider])
        world.st["is_day"] = True
        world.workbench()
        world.craft_batch("bow", {"string": 3, "stick": 3})
        world.craft_batch("arrow", {"flint": 1, "stick": 1, "feather": 1}, output=4)
        world.shot(progress=(SHOOT_ARROW,))
        _, initial = world.session()
        self.assertIn(("stick", 4, "consume"), ShootMob.material_plan({}, initial))
        ex, state, records = self.run_skill(world, ShootMob())
        self.assertEqual(ex.acts, ["craft", "craft", "shoot"])
        self.assertEqual(state.count("arrow"), 3)
        request = next(args for op, args in world.calls if op == "shoot")
        self.assertEqual(request["entity_id"], spider["id"])
        self.assertEqual(progress_records(records), [{SHOOT_ARROW: True}])

    def test_crafts_bow_before_dispatching_skeleton_hunt_for_missing_ammo(self):
        from mcagent.loop.goals import GOAL_MAP, is_goal_achieved

        world = CombatWorld({"string": 3, "stick": 3, "flint": 1, "feather": 1, "stone_sword": 1},
                            entities=[mob()])
        world.st["is_day"] = True
        world.workbench()
        world.craft_batch("bow", {"string": 3, "stick": 3})
        goal = GOAL_MAP["shoot_arrow"]
        planner = RulePlanner(ledger=(goal,), target_goal=goal.id)
        _, initial = world.session()
        skill, reason = planner.expand_objective_skill(initial)
        self.assertIsNotNone(skill, reason)
        self.assertEqual(skill.name, "shoot_mob")
        self.assertEqual(set(ShootMob.material_plan({}, initial)), {
            ("stick", 3, "consume"), ("string", 3, "consume"),
        })
        ex, state, records = self.run_skill(world, skill)
        self.assertEqual(ex.acts, ["craft"])
        self.assertEqual((state.count("bow"), state.count("arrow")), (1, 0))
        self.assertEqual(progress_records(records), [])
        self.assertFalse(is_goal_achieved(goal, state, world.seen))
        resupply, reason = planner.expand_objective_skill(state)
        self.assertIsNotNone(resupply, reason)
        self.assertEqual(resupply.name, "hunt_mob")

    def test_shoot_mob_keeps_last_arrow_when_only_backstop_is_available(self):
        for weapon in ("bow", "crossbow"):
            with self.subTest(weapon=weapon):
                world = CombatWorld({weapon: 1, "arrow": 1})
                world.st["is_day"] = True
                world.blocks[(9, 65, 0)] = "stone"
                world.visible_blocks.append((9, 65, 0))
                self.assert_env(world, ShootMob(), "safe_combat_shot")
                self.assertEqual(world.items["arrow"], 1)

    def test_crafts_bow_but_keeps_arrow_if_there_is_no_safe_target(self):
        world = CombatWorld({"string": 3, "stick": 3, "arrow": 1})
        world.st["is_day"] = True
        world.workbench()
        world.craft_batch("bow", {"string": 3, "stick": 3})
        ex, state, records = self.run_skill(world, ShootMob())
        self.assertEqual(ex.acts, ["craft"])
        self.assertEqual((state.count("bow"), state.count("arrow")), (1, 1))
        self.assertEqual(progress_records(records), [])

    def test_daylight_shot_rejects_wet_retreat_or_player_in_lane(self):
        for hazard in ("retreat", "bystander"):
            with self.subTest(hazard=hazard):
                world = CombatWorld({"bow": 1, "arrow": 1}, entities=[mob("cow", category="animal")])
                world.st["is_day"] = True
                if hazard == "retreat":
                    world.blocks.update(dict.fromkeys(((-1, 64, 0), (0, 64, -1), (0, 64, 1)), "water"))
                else:
                    world.entities.append(mob("other_team", identifier=3, pos=(2.5, 64, 0.5), category="player"))
                self.assert_env(world, ShootMob(), "safe_combat_shot")
                self.assertEqual(world.items["arrow"], 1)

    def test_unconfirmed_daylight_shot_retreats_away_from_spider_on_open_ground(self):
        world = CombatWorld({"bow": 1, "arrow": 1}, entities=[mob("spider", category="other")])
        world.st["is_day"] = True
        world.blocks.pop((1, 65, 2))
        world.blocks.pop((1, 65, 3))
        world.shot()
        self.assert_replan(world, ShootMob(), "未在轮询预算内", ("shoot", "move_to"))
        self.assertLess(world.st["pos"][0], 0.5)

    def test_daylight_only_shot_does_not_relax_night_or_other_dimensions(self):
        for daytime, dimension in ((False, "overworld"), (True, "the_nether")):
            for name, category in (("cow", "animal"), ("spider", "other"), ("skeleton", "hostile")):
                with self.subTest(daytime=daytime, dimension=dimension, name=name):
                    world = CombatWorld({"bow": 1, "arrow": 1}, entities=[mob(name, category=category)])
                    world.st.update(is_day=daytime, dimension=dimension)
                    world.blocks.pop((1, 65, 2))
                    world.blocks.pop((1, 65, 3))
                    self.assert_env(world, ShootMob(), "safe_combat_shot")

    def test_fired_and_prediction_without_actual_hit_do_not_finish(self):
        world = CombatWorld({"bow": 1, "arrow": 1}, entities=[mob()])
        world.shot()
        self.assert_replan(world, ShootMob(), "未在轮询预算内", ("shoot", "move_to"))

    def test_crossbow_captures_independently_arriving_advancements(self):
        for skill in (ShootMob(), FireCrossbow()):
            with self.subTest(skill=skill.name):
                world = CombatWorld({"crossbow": 1, "arrow": 1}, entities=[mob()])
                world.shot()
                world.queue("advancements", _progress(), _progress(OL_BETSY), _progress(SHOOT_ARROW, OL_BETSY))
                ex, _, records = self.run_skill(world, skill)
                self.assertEqual(ex.acts, ["shoot"])
                self.assertEqual(progress_records(records), [
                    {SHOOT_ARROW: False, OL_BETSY: True}, {SHOOT_ARROW: True, OL_BETSY: True}])

    def test_missing_arrows_and_legacy_loaded_zero_ammo(self):
        for skill, weapon in ((ShootMob(), "bow"), (FireCrossbow(), "crossbow")):
            with self.subTest(skill=skill.name):
                self.assert_replan(CombatWorld({weapon: 1}, entities=[mob()]), skill, "还缺")

    def test_bystanders_and_covered_lanes_do_not_shoot(self):
        world = CombatWorld({"bow": 1, "arrow": 1}, entities=[
            mob(), mob("other_team", identifier=3, pos=(2.5, 64, 0.5), category="player")])
        self.assert_env(world, ShootMob(), "safe_combat_shot")
        world = CombatWorld({"bow": 1, "arrow": 1}, entities=[mob()])
        world.blocks[(2, 65, 0)] = "stone"
        self.assert_env(world, ShootMob(), "safe_combat_shot")

    def test_crossbow_without_target_or_backstop_yields_environment(self):
        self.assert_env(CombatWorld({"crossbow": 1, "arrow": 1}), FireCrossbow(), "safe_crossbow_backstop")

    def test_rocket_uses_solid_backstop_and_only_confirms_crossbow(self):
        world = CombatWorld({"crossbow": 1, "firework_rocket": 1})
        point = (9, 65, 0)
        world.blocks[point] = "obsidian"
        world.visible_blocks.append(point)
        world.shot("firework_rocket", progress=(OL_BETSY,))
        ex, _, records = self.run_skill(world, FireCrossbow())
        self.assertEqual(ex.acts, ["shoot"])
        request = next(args for op, args in world.calls if op == "shoot")
        self.assertEqual(request["pos"], [9.5, 65.5, 0.5])
        self.assertIsNone(request["entity_id"])
        self.assertEqual(progress_records(records), [{SHOOT_ARROW: False, OL_BETSY: True}])

    def test_fired_without_inventory_debit_rejected(self):
        world = CombatWorld({"crossbow": 1, "arrow": 1}, entities=[mob()])
        world.shot(progress=(OL_BETSY,), spent=0)
        self.assert_replan(world, FireCrossbow(), "弹药扣减", ("shoot", "move_to"))

    def test_abort_releases_latched_draw(self):
        for skill, weapon in ((ShootMob(), "bow"), (FireCrossbow(), "crossbow")):
            with self.subTest(skill=skill.name):
                world = CombatWorld({weapon: 1, "arrow": 1}, entities=[mob()])
                world.shot(using=True)
                ex, state = world.session()
                self.assertFalse(skill.step(ex, state))
                self.assertEqual(world.st["using_item"]["name"], weapon)
                skill.abort()
                self.assertIsNone(world.st["using_item"])
                self.assertEqual(ex.acts, ["shoot"])

    def test_already_confirmed_progress_does_not_fire(self):
        for skill, progress in ((ShootMob(), SHOOT_ARROW), (FireCrossbow(), OL_BETSY)):
            with self.subTest(skill=skill.name):
                world = CombatWorld()
                world.seen.add(progress)
                self.assertFalse(self.run_skill(world, skill)[0].acts)

    def test_crossbow_preparation_keeps_fishing_strings(self):
        world = CombatWorld({"stick": 4, "string": 4, "iron_ingot": 2, "oak_planks": 1, "arrow": 1}, entities=[mob()])
        world.workbench()
        world.craft_batch("tripwire_hook", {"stick": 1, "iron_ingot": 1, "oak_planks": 1}, output=2)
        world.craft_batch("crossbow", {"stick": 3, "string": 2, "iron_ingot": 1, "tripwire_hook": 1})
        world.shot(progress=(OL_BETSY, SHOOT_ARROW))
        ex, state, _ = self.run_skill(world, FireCrossbow())
        self.assertEqual(ex.acts, ["craft", "craft", "shoot"])
        self.assertEqual(state.count("tripwire_hook"), 1)
        self.assertEqual(state.count("string"), 2)

    def test_crossbow_crafts_sticks_and_hook_from_mixed_planks(self):
        world = CombatWorld({
            "oak_planks": 1, "spruce_planks": 1, "birch_planks": 1,
            "string": 2, "iron_ingot": 2, "arrow": 1,
        }, entities=[mob()])
        world.workbench()
        world.craft_batch("stick", {"oak_planks": 1, "spruce_planks": 1}, output=4)
        world.craft_batch("tripwire_hook", {"stick": 1, "iron_ingot": 1, "birch_planks": 1}, output=2)
        world.craft_batch("crossbow", {"stick": 3, "string": 2, "iron_ingot": 1, "tripwire_hook": 1})
        world.shot(progress=(OL_BETSY, SHOOT_ARROW))

        _, initial = world.session()
        self.assertEqual(FireCrossbow.blocked(initial), "")
        self.assertEqual(set(FireCrossbow.material_plan({}, initial)), {
            ("oak_planks", 1, "consume"), ("spruce_planks", 1, "consume"), ("birch_planks", 1, "consume"),
            ("string", 2, "consume"), ("iron_ingot", 2, "consume"), ("arrow", 1, "consume"),
        })
        ex, state, records = self.run_skill(world, FireCrossbow())
        self.assertEqual(ex.acts, ["craft", "craft", "craft", "shoot"])
        self.assertEqual(state.count("stick"), 0)
        self.assertEqual(state.count("string"), 0)
        self.assertEqual(state.count("tripwire_hook"), 1)
        self.assertEqual(state.count("crossbow"), 1)
        self.assertEqual(state.count("arrow"), 0)
        self.assertEqual(progress_records(records), [{SHOOT_ARROW: True, OL_BETSY: True}])

    def test_crossbow_tops_up_partial_sticks_with_existing_hook(self):
        world = CombatWorld({
            "stick": 2, "oak_planks": 2, "string": 2, "iron_ingot": 1, "tripwire_hook": 1, "arrow": 1,
        }, entities=[mob()])
        world.workbench()
        world.craft_batch("stick", {"oak_planks": 2}, output=4)
        world.craft_batch("crossbow", {"stick": 3, "string": 2, "iron_ingot": 1, "tripwire_hook": 1})
        world.shot(progress=(OL_BETSY, SHOOT_ARROW))

        ex, state, _ = self.run_skill(world, FireCrossbow())
        self.assertEqual(ex.acts, ["craft", "craft", "shoot"])
        self.assertEqual(state.count("stick"), 3)
        self.assertEqual(state.count("oak_planks"), 0)

    def test_arrow_recipe_four_outputs_then_uses_one(self):
        world = CombatWorld({"bow": 1, "flint": 1, "stick": 1, "feather": 1}, entities=[mob()])
        world.workbench()
        world.craft_batch("arrow", {"flint": 1, "stick": 1, "feather": 1}, output=4)
        world.shot(progress=(SHOOT_ARROW,))
        ex, state, _ = self.run_skill(world, ShootMob())
        self.assertEqual(ex.acts, ["craft", "shoot"])
        self.assertEqual(state.count("arrow"), 3)

    def test_ambiguous_crossbow_ammo_routes_to_bow_for_arrow_hit(self):
        world = CombatWorld({"arrow": 1, "crossbow": 1, "bow": 1, "firework_rocket": 1}, entities=[mob()])
        world.shot(progress=(SHOOT_ARROW,))
        ex, state, _ = self.run_skill(world, ShootMob())
        self.assertEqual(ex.acts, ["shoot"])
        self.assertEqual(state.count("firework_rocket"), 1)
        self.assertEqual(next(args for op, args in world.calls if op == "shoot")["weapon"], "bow")

    def test_interrupted_shot_clears_latched_using_item(self):
        world = CombatWorld({"bow": 1, "arrow": 1}, entities=[mob()])

        def cancelled(world, **_):
            world.st["using_item"] = {"name": "bow"}
            raise ApiError("interrupted", "hurt")

        world.queue("shoot", cancelled)
        self.assert_replan(world, ShootMob(), "hurt", ("shoot", "move_to"))
        self.assertIsNone(world.st["using_item"])

    def test_jumping_blocks_combat_and_stop_cause_skips_retreat_move(self):
        jumping_world = CombatWorld({"bow": 1, "arrow": 1}, entities=[mob()])
        jumping_world.st["jumping"] = True
        _, jump_state = jumping_world.session()
        self.assertIn("跳跃", ShootMob.blocked(jump_state))

        world = CombatWorld({"bow": 1, "arrow": 1}, entities=[mob()])
        world.queue("shoot", ApiError(
            "interrupted", "stopped by user", {"cause": "stop", "inner_code": "path_not_found"},
        ))
        ex, state = world.session()
        skill = ShootMob()
        seen = []
        with self.assertRaisesRegex(Replan, "stopped by user"):
            while not skill.step(ex, state):
                seen.append(skill.last)
        self.assertEqual(ex.acts, ["shoot"])
        self.assertEqual(seen[-1]["op"], "combat_interrupted")
        self.assertEqual((seen[-1]["cause"], seen[-1]["inner_code"]), ("stop", "path_not_found"))
        world.assert_exhausted()


class CombatMaterialTests(CombatTestCase):
    def test_material_plan_pure_only_active_recipe_and_gear(self):
        world = CombatWorld({"iron_ingot": 1, "oak_planks": 6, "stone_sword": 1})
        _, state = world.session()
        before = list(world.calls)
        self.assertEqual(set(DeflectSkeletonArrow.material_plan({}, state)),
                         {("oak_planks", 6, "consume"), ("iron_ingot", 1, "consume")})
        self.assertEqual(HuntMob.material_plan({}, state), (("stone_sword", 1, "borrow"),))
        self.assertEqual(world.calls, before)

    def test_ranged_loadout_uses_actual_recipe_without_reserving_rod(self):
        world = CombatWorld({"stick": 3, "string": 2, "iron_ingot": 1, "tripwire_hook": 1, "arrow": 1})
        _, state = world.session()
        expected = {("stick", 3, "consume"), ("string", 2, "consume"), ("iron_ingot", 1, "consume"),
                    ("tripwire_hook", 1, "consume"), ("arrow", 1, "consume")}
        self.assertEqual(set(FireCrossbow.material_plan({}, state)), expected)
        self.assertEqual(FireCrossbow.blocked(state), "")
        self.assertEqual(ShootMob.blocked(state), "")
        world.items = {"stick": 3, "string": 3, "arrow": 1}
        state.set_inventory(world.inventory())
        self.assertEqual(ShootMob.blocked(state), "")
        world.items["string"] = 2
        state.set_inventory(world.inventory())
        self.assertTrue(ShootMob.blocked(state))

    def test_crossbow_does_not_spend_the_hooks_plank_on_sticks(self):
        world = CombatWorld({"oak_planks": 2, "string": 2, "iron_ingot": 2, "arrow": 1}, entities=[mob()])
        world.workbench()
        self.assert_replan(world, FireCrossbow(), "还缺")

    def test_empty_uninitialized_menu_remains_blocked(self):
        for skill in (HuntMob, DeflectSkeletonArrow, FireCrossbow, ShootMob):
            self.assertTrue(skill.blocked(State()))

    def test_combat_scan_not_ready_replans_instead_of_env_blocked(self):
        world = CombatWorld({"stone_sword": 1}, held="stone_sword")
        world.queue("get_entities", ApiError("not_ready", "respawn chunks arriving"))
        self.assert_replan(world, HuntMob(), "not_ready", ())
