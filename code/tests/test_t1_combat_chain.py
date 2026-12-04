"""Offline cross-skill regressions with explicit advancement receipts."""

from mcagent.loop.goals import GOAL_MAP, goal_opportunity_available, is_goal_achieved
from mcagent.loop.policy import RulePlanner
from mcagent.skills import make
from mcagent.skills.combat_materials import blocked_loadout, crossbow_shot_ready, ranged_plan
from mcagent.skills.combat_scene import DEFLECT, KILL_MOB, OL_BETSY, SHOOT_ARROW
from mcagent.skills.testing import drive

from test_combat import CombatTestCase, CombatWorld, mob, progress_records


class T1CombatChainTests(CombatTestCase):
    def assert_observed_goals(self, world, state, expected):
        snapshot = world.advancements(status="completed", include_recipes=False)
        self.assertTrue(snapshot["ready"])
        confirmed = {row["id"] for row in snapshot["advancements"] if row["status"] == "completed"}
        for goal_id, achieved in expected.items():
            with self.subTest(goal=goal_id):
                self.assertEqual(is_goal_achieved(GOAL_MAP[goal_id], state, confirmed), achieved)

    def test_one_crossbow_arrow_satisfies_both_ledger_goals(self):
        target = mob()
        world = CombatWorld({"crossbow": 1, "arrow": 2}, entities=[target])
        executor, state = world.session()
        crossbow_goal = GOAL_MAP["ol_betsy"]
        hit_goal = GOAL_MAP["shoot_arrow"]
        self.assert_observed_goals(world, state, {"ol_betsy": False, "shoot_arrow": False})

        world.shot(progress=(OL_BETSY, SHOOT_ARROW))
        records = drive(make(crossbow_goal.skill, crossbow_goal.args_dict), executor, state)
        world.assert_exhausted()
        self.assertEqual(progress_records(records), [{OL_BETSY: True, SHOOT_ARROW: True}])
        self.assert_observed_goals(world, state, {"ol_betsy": True, "shoot_arrow": True})

        self.assertEqual(drive(make(hit_goal.skill, hit_goal.args_dict), executor, state), [])
        self.assertEqual(executor.acts, ["shoot"])
        self.assertEqual(state.count("arrow"), 1)
        request = next(args for op, args in world.calls if op == "shoot")
        self.assertEqual((request["weapon"], request["entity_id"]), ("crossbow", target["id"]))

    def test_shoot_arrow_replenishes_missing_ammo_before_dispatching_the_shot(self):
        world = CombatWorld({"bow": 1, "stone_sword": 1, "firework_rocket": 1}, entities=[mob()])
        world.st["is_day"] = True
        _, state = world.session()
        goal = GOAL_MAP["shoot_arrow"]
        planner = RulePlanner(ledger=(goal,), target_goal=goal.id)

        skill, reason = planner.expand_objective_skill(state)
        self.assertIsNotNone(skill, reason)
        self.assertEqual((skill.name, skill.args["target"], skill.args["drop"], skill.args["count"]),
                         ("hunt_mob", "skeleton", "arrow", 1))

        world.items["arrow"] = 1
        state.set_inventory(world.inventory())
        skill, reason = planner.expand_objective_skill(state)
        self.assertIsNotNone(skill, reason)
        self.assertEqual(skill.name, "shoot_mob")

    def test_local_arrow_batch_funds_shoot_arrow_and_bullseye_without_hunting(self):
        world = CombatWorld({"bow": 1, "firework_rocket": 1, "flint": 1, "feather": 1,
                             "oak_planks": 2, "target": 1, "iron_pickaxe": 1}, entities=[mob()])
        world.st["is_day"] = True
        world.blocks.update({(x, 63, z): "stone" for x in range(-34, 35) for z in range(-2, 3)})
        world.workbench()
        world.craft_batch("stick", {"oak_planks": 2}, output=4)
        world.craft_batch("arrow", {"flint": 1, "stick": 1, "feather": 1}, output=4)
        bullseye_adv = "minecraft:adventure/bullseye"
        world.shot(progress=(SHOOT_ARROW,))
        world.shot(progress=(bullseye_adv,))
        executor, state = world.session()
        shoot, bullseye = (GOAL_MAP[key] for key in ("shoot_arrow", "bullseye"))
        planner = RulePlanner(ledger=(shoot, bullseye), target_goal=shoot.id, min_verified="live")

        supply, reason = planner.expand_objective_skill(state)
        self.assertIsNotNone(supply, reason)
        drive(supply, executor, state)
        self.assertEqual(executor.acts, ["craft", "craft"])
        self.assertEqual(state.count("arrow"), 4)

        shot, reason = planner.expand_objective_skill(state)
        self.assertIsNotNone(shot, reason)
        drive(shot, executor, state)
        planner.record_skill_outcome(shot.name, ok=True, completed_advs={SHOOT_ARROW})
        planner.release_target_goal(state, stopped_out=False)
        target_shot, reason = planner.expand_objective_skill(state)
        self.assertIsNotNone(target_shot, reason)
        drive(target_shot, executor, state)

        entity_shot, block_shot = (request for op, request in world.calls if op == "shoot")
        self.assertEqual((entity_shot["weapon"], entity_shot["entity_id"]), ("bow", world.entities[0]["id"]))
        self.assertEqual(block_shot["weapon"], "bow")
        self.assertIsNotNone(block_shot["pos"])
        self.assertEqual((state.count("arrow"), state.count("firework_rocket")), (2, 1))
        self.assert_observed_goals(world, state, {"shoot_arrow": True, "bullseye": True})
        world.assert_exhausted()

    def test_ol_betsy_dispatches_with_craftable_arrows_and_no_skeleton(self):
        world = CombatWorld({"iron_pickaxe": 1, "string": 2, "iron_ingot": 1, "tripwire_hook": 1,
                             "flint": 1, "feather": 1, "stick": 4})
        world.st["is_day"] = True
        world.workbench()
        backstop = (9, 65, 0)
        world.blocks[backstop] = "stone"
        world.visible_blocks.append(backstop)
        world.craft_batch("crossbow", {"iron_ingot": 1, "stick": 3, "string": 2, "tripwire_hook": 1})
        world.craft_batch("arrow", {"flint": 1, "stick": 1, "feather": 1}, output=4)
        world.shot(progress=(OL_BETSY,))

        goal = GOAL_MAP["ol_betsy"]
        _, state = world.session()
        self.assertTrue(goal_opportunity_available(goal, state))
        self.assertTrue(crossbow_shot_ready(state))
        self.assertEqual(blocked_loadout(state, ranged_plan(state, crossbow_only=True)), "")

        planner = RulePlanner(ledger=(GOAL_MAP["smelt_iron"], goal), target_goal=goal.id)
        planner.record_skill_outcome("smelt_iron", ok=True, completed_advs={"minecraft:story/smelt_iron"})
        skill, reason = planner.expand_objective_skill(state)
        self.assertIsNotNone(skill, reason)
        self.assertEqual(skill.name, "fire_crossbow")
        executor, state, records = self.run_skill(world, skill)
        self.assertEqual(executor.acts, ["craft", "craft", "shoot"])
        self.assertEqual(state.count("arrow"), 3)
        self.assertEqual(progress_records(records), [{OL_BETSY: True, SHOOT_ARROW: False}])

    def test_daytime_betsy_uses_a_backstop_even_with_a_hostile_in_range(self):
        world = CombatWorld({"crossbow": 1, "arrow": 1}, entities=[mob(pos=(10.5, 64, 2.5))])
        world.st["is_day"] = True
        backstop = (9, 65, 0)
        world.blocks[backstop] = "stone"
        world.visible_blocks.append(backstop)
        world.shot(progress=(OL_BETSY,))

        _, state, records = self.run_skill(world, make("fire_crossbow", {}))
        shot = next(args for op, args in world.calls if op == "shoot")
        self.assertEqual((shot["entity_id"], shot["pos"]), (None, [9.5, 65.5, 0.5]))
        self.assertEqual(state.count("arrow"), 0)
        self.assertEqual(progress_records(records), [{OL_BETSY: True, SHOOT_ARROW: False}])

    def test_ol_betsy_ammo_gate_checks_wood_stock_and_inventory_freshness(self):
        goal = GOAL_MAP["ol_betsy"]
        for wood, ready in (({"oak_log": 1}, True), ({"oak_planks": 2}, True),
                            ({"oak_planks": 1}, False), ({}, False)):
            with self.subTest(wood=wood):
                _, state = CombatWorld({"crossbow": 1, "flint": 1, "feather": 1, **wood}).session()
                self.assertEqual(goal_opportunity_available(goal, state), ready)
                self.assertEqual(crossbow_shot_ready(state), ready)
                state.invalidate_inventory()
                self.assertFalse(goal_opportunity_available(goal, state))
                self.assertFalse(crossbow_shot_ready(state))

    def test_crossbow_readiness_checks_combined_stick_reservation_and_ammo_ambiguity(self):
        materials = {"string": 2, "iron_ingot": 1, "tripwire_hook": 1, "stick": 3, "flint": 1, "feather": 1}
        for stock in (materials, {**materials, "crossbow": 1, "spectral_arrow": 1, "firework_rocket": 1}):
            with self.subTest(stock=stock):
                _, state = CombatWorld(stock).session()
                self.assertFalse(crossbow_shot_ready(state))

    def test_craft_from_two_strings_and_logs_then_shoot_only_the_backstop(self):
        world = CombatWorld({"iron_ingot": 2, "string": 2, "arrow": 1, "oak_log": 2})
        world.st["is_day"] = True
        world.workbench()
        backstop = (9, 65, 0)
        world.blocks[backstop] = "stone"
        world.visible_blocks.append(backstop)
        world.craft_batch("oak_planks", {"oak_log": 1}, output=4)
        world.craft_batch("stick", {"oak_planks": 2}, output=4)
        world.craft_batch("tripwire_hook", {"iron_ingot": 1, "oak_planks": 1, "stick": 1}, output=2)
        world.craft_batch("crossbow", {"iron_ingot": 1, "stick": 3, "string": 2, "tripwire_hook": 1})
        world.shot(progress=(OL_BETSY,))

        goal = GOAL_MAP["ol_betsy"]
        executor, state, records = self.run_skill(world, make(goal.skill, goal.args_dict))
        self.assertEqual(executor.acts, ["craft", "craft", "craft", "craft", "shoot"])
        self.assertEqual((state.count("oak_log"), state.count("oak_planks"), state.count("tripwire_hook")), (1, 1, 1))
        self.assertEqual((state.count("crossbow"), state.count("string"), state.count("arrow")), (1, 0, 0))
        request = next(args for op, args in world.calls if op == "shoot")
        self.assertEqual((request["pos"], request["entity_id"]), ([9.5, 65.5, 0.5], None))
        self.assertEqual(progress_records(records), [{OL_BETSY: True, SHOOT_ARROW: False}])
        self.assert_observed_goals(world, state, {"ol_betsy": True, "shoot_arrow": False, "kill_a_mob": False})

    def test_skeleton_is_deflected_then_killed_in_the_same_world(self):
        target = mob()
        world = CombatWorld({"shield": 1, "stone_sword": 1}, entities=[target], held="stone_sword")
        executor, state = world.session()
        deflect_goal = GOAL_MAP["deflect_arrow"]
        kill_goal = GOAL_MAP["kill_a_mob"]
        self.assert_observed_goals(world, state, {"deflect_arrow": False, "kill_a_mob": False})

        world.equip_expected()
        world.shield_pulse(progress=(DEFLECT,), using=True)
        records = drive(make(deflect_goal.skill, deflect_goal.args_dict), executor, state)
        world.assert_exhausted()
        self.assertEqual(progress_records(records), [{DEFLECT: True}])
        self.assertEqual(world.entities, [target])
        self.assertFalse(world.st["blocking"])
        self.assertIsNone(world.st["using_item"])
        self.assert_observed_goals(world, state, {"deflect_arrow": True, "kill_a_mob": False})

        world.attack_result(progress=(KILL_MOB,))
        records = drive(make(kill_goal.skill, kill_goal.args_dict), executor, state)
        world.assert_exhausted()
        self.assertEqual(progress_records(records), [{KILL_MOB: True}])
        self.assertEqual(world.entities, [])
        self.assertEqual(executor.acts, ["equip", "use_item", "attack"])
        actions = [(op, args) for op, args in world.calls if op in {"use_item", "posture", "attack"}]
        self.assertEqual([op for op, _ in actions], ["use_item", "posture", "attack"])
        self.assertEqual(actions[0][1]["target"], {"entity_id": target["id"]})
        self.assertIs(actions[1][1]["shield"], False)
        self.assertEqual(actions[2][1]["entity_id"], target["id"])
        self.assert_observed_goals(world, state, {"deflect_arrow": True, "kill_a_mob": True})
