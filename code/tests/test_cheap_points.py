"""C-1234: spend a safe local opportunity before committing to a diamond trip."""
from time import monotonic
import unittest
from unittest.mock import patch

from mcagent.loop.goals import GOAL_MAP
from mcagent.loop.policy import CampaignPlanner, PlanDecision, RulePlanner
from mcagent.planner.objective import collect_objective_candidates
from mcagent.skills.base import _COOLDOWN
from mcagent.skills.combat import DeflectSkeletonArrow, HuntMob
from mcagent.skills.iron import SmeltIron
from mcagent.skills.testing import drive
from mcagent.skills.world_memo import memo_for
from test_combat import CombatWorld, DEFLECT, KILL_MOB, mob, progress_records


_OPENING = ("minecraft:story/smelt_iron", "minecraft:story/iron_tools")
_CHEAP = ("kill_a_mob", "obtain_armor", "plant_seed", "sleep_in_bed", "deflect_arrow")


class CheapPointsTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(_COOLDOWN, clear=True))

    def test_lone_zombie_six_blocks_away_is_hunted_in_a_dry_night_passage(self):
        zombie = mob("zombie", pos=(6.5, 64, 0.5))
        world = CombatWorld({"iron_pickaxe": 1, "stone_sword": 1}, held="stone_sword", entities=[zombie])
        world.st.update(health=14, nearest_hostile={"id": zombie["id"], "name": "zombie", "dist": 6},
                        time_of_day=15000)
        world.blocks.update({(x, 66, 0): "stone" for x in range(-4, 9)})
        world.control_supported = True
        ex, state = world.session()
        state.record_entity_observation(state.world_scope(), monotonic(), state.pos, 24, ("hostile",), [zombie])

        def approach(w, **request):
            self.assertTrue(request["forward"])
            w.st["pos"] = [4.5, 64, 0.5]
            return {"pos": w.st["pos"]}

        def strike(w, **request):
            self.assertEqual(request["hit"], 1)
            w.entities.clear()
            w.seen.add(KILL_MOB)
            return {"hits": [{"entity": {"id": zombie["id"]}}]}

        world.queue("control", approach, strike)
        planner = RulePlanner()
        planner.completed_advancements.update(_OPENING)
        skill = planner.choose(state).skill
        self.assertIsInstance(skill, HuntMob)
        self.assertEqual(progress_records(drive(skill, ex, state)), [{KILL_MOB: True}])
        world.assert_exhausted()

    def test_lone_skeleton_with_shield_scores_the_block_before_the_kill(self):
        skeleton = mob("skeleton", pos=(6.5, 64, 0.5))
        world = CombatWorld({"iron_pickaxe": 1, "stone_sword": 1, "shield": 1}, held="stone_sword",
                            offhand="shield", entities=[skeleton])
        world.st.update(nearest_hostile={"id": skeleton["id"], "name": "skeleton", "dist": 6},
                        time_of_day=15000)
        world.shield_pulse(progress=(DEFLECT,))
        ex, state = world.session()
        planner = RulePlanner()
        planner.completed_advancements.update(_OPENING)
        skill = planner.choose(state).skill
        self.assertIsInstance(skill, DeflectSkeletonArrow)
        self.assertEqual(progress_records(drive(skill, ex, state)), [{DEFLECT: True}])
        self.assertEqual(ex.acts, ["use_item"])
        world.assert_exhausted()

    def test_carried_ore_can_fund_the_helmet_before_the_diamond_trip(self):
        world = CombatWorld({"iron_pickaxe": 1, "iron_ingot": 3, "raw_iron": 2, "furnace": 1,
                            "crafting_table": 1, "coal": 8})
        world.st.update(is_day=True, time_of_day=4500)
        _, state = world.session()
        ledger = tuple(GOAL_MAP[gid] for gid in ("smelt_iron", "iron_tools", "mine_diamond", "obtain_armor"))
        planner = RulePlanner(ledger=ledger)
        planner.completed_advancements.update(_OPENING)
        choice = planner.choose(state)
        self.assertEqual((choice.skill.name, choice.skill.args["count"], choice.goal_work_for),
                         ("smelt_iron", 2, "obtain_armor"))

    def test_next_five_iron_make_helmet_and_then_diamond_can_resume(self):
        world = CombatWorld({"iron_pickaxe": 1, "iron_ingot": 5, "crafting_table": 1, "oak_planks": 16})
        world.st.update(is_day=True, time_of_day=4500)
        _, state = world.session()
        ledger = tuple(GOAL_MAP[gid] for gid in ("smelt_iron", "iron_tools", "mine_diamond", *_CHEAP))
        planner = RulePlanner(ledger=ledger)
        planner.completed_advancements.update(_OPENING)
        choice = planner.choose(state)
        self.assertEqual((choice.skill.name, choice.skill.args["item"], choice.goal_work_for),
                         ("craft_iron_gear", "iron_helmet", "obtain_armor"))
        candidates, _ = collect_objective_candidates(state, ledger=ledger, completed_advs=_OPENING)
        self.assertEqual(candidates[0].goal_id, "obtain_armor")
        for gid in _CHEAP:
            planner.completed_advancements.update(GOAL_MAP[gid].done_advancements)
        self.assertEqual(planner._rank(state, opportunity_reasons=[])[0].step_goal.id, "mine_diamond")

    def test_low_fuel_preempts_a_surface_batch_even_with_other_wood_stock(self):
        world = CombatWorld({"iron_pickaxe": 1, "raw_iron": 12, "furnace": 1, "stick": 40})
        world.st.update(is_day=True, time_of_day=4500)
        _, state = world.session()
        memo_for(state).set_camp((0, 64, 0))
        planner = CampaignPlanner(strategy="rule", mine_surface_observer=lambda _: True)
        mine = PlanDecision(SmeltIron(count=12), "rule", "load iron")
        choice = planner._apply_pre_mine_wood_gate(state, mine)
        self.assertEqual((choice.skill.name, choice.skill.args["count"]), ("gather_wood", 4))
        choice.skill.mark_failed(cooldown_s=30)
        self.assertIs(planner._apply_pre_mine_wood_gate(state, mine), mine)
        _COOLDOWN.clear()
        world.items["coal"] = 8
        state.set_inventory(world.inventory())
        self.assertIs(planner._apply_pre_mine_wood_gate(state, mine), mine)
