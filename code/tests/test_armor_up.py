import time
import unittest
from unittest.mock import patch

from mcagent.loop import CampaignPlanner, GOAL_MAP
from mcagent.loop.goals import rank_actionable_goals
from mcagent.runtime import Replan
from mcagent.skills import base, make
from mcagent.skills.furnace_lease import lease_book_for
from mcagent.skills.testing import GridWorld, drive
from mcagent.skills.world_memo import memo_for


IRON = {"minecraft:story/smelt_iron", "minecraft:story/iron_tools", "minecraft:story/obtain_armor"}
SHINY = "minecraft:story/shiny_gear"


class ArmorWorld(GridWorld):
    def __init__(self, ingots, *, diamonds=0, night=False):
        super().__init__(blocks={(0, 63, 0): "stone", (1, 64, 0): "crafting_table"}, items={
            "iron_ingot": ingots, "diamond": diamonds, "iron_pickaxe": 1, "stone_pickaxe": 1,
            "shield": 1, "bucket": 2, "stick": 2, "cooked_beef": 4, "oak_log": 10,
        })
        self.worn = {"feet": "iron_boots"}
        self.st.update(dimension="overworld", is_day=not night, time_of_day=16000 if night else 1000)

    def inventory(self, timeout=10):
        inv = super().inventory(timeout)
        for stack in inv["items"]:
            if stack["name"] == "iron_pickaxe":
                stack["durability"] = [230, 250]
        return {**inv, "empty_slots": 36 - len(inv["items"]), "armor": {
            slot: {"name": item, "count": 1} for slot, item in self.worn.items()
        }}

    def find_blocks(self, types=None, radius=16, limit=20, **kwargs):
        return {"blocks": [{"name": name, "pos": list(pos)} for pos, name in self.blocks.items()
                           if name in (types or ())]}

    def craft(self, item, count=1, **kwargs):
        material, cost = {
            "iron_chestplate": ("iron_ingot", 8), "iron_helmet": ("iron_ingot", 5),
            "iron_leggings": ("iron_ingot", 7), "diamond_boots": ("diamond", 4),
        }[item]
        assert count == 1 and self.items[material] >= cost
        self.items[material] -= cost
        self.items[item] = self.items.get(item, 0) + 1
        return {"crafted": item, "gained": 1}

    def equip(self, item, slot="hand", **kwargs):
        result = super().equip(item, slot, **kwargs)
        slot = "chest" if slot == "torso" else slot
        if old := self.worn.get(slot):
            self.items[old] = self.items.get(old, 0) + 1
        self.items[item] -= 1
        self.worn[slot] = item
        return result


class ArmorUpTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(base._COOLDOWN, clear=True))

    def ready(self, world, *, target=None):
        ex, state = world.session()
        memo_for(state).record_station("crafting_table", (1, 64, 0))
        planner = CampaignPlanner(strategy="rule", target_goal=target)
        planner.rules.completed_advancements.update(IRON)
        return planner, ex, state

    def test_chestplate_is_made_and_worn_before_daytime_diamond_departure(self):
        world = ArmorWorld(12)
        planner, ex, state = self.ready(world)
        decision = planner.select(state, [])
        self.assertEqual(decision.skill.args.get("item"), "iron_chestplate", decision.reason)
        drive(decision.skill, ex, state)
        self.assertEqual(ex.acts, ["craft", "equip"])
        self.assertEqual(world.worn["chest"], "iron_chestplate")
        self.assertEqual(state.count("iron_ingot"), 4)

    def test_three_ingots_do_not_fund_reinforcement(self):
        planner, _, state = self.ready(ArmorWorld(3), target="mine_diamond")
        decision = planner.select(state, [])
        self.assertEqual(decision.skill.name, "mine_diamond", decision.reason)
        self.assertEqual(state.count("iron_ingot"), 3)

    def test_night_equips_owned_piece_without_spending_iron(self):
        for target in (None, "mine_diamond"):
            with self.subTest(target=target):
                world = ArmorWorld(3, night=True)
                world.items.update(iron_chestplate=1, oak_log=0)
                del world.blocks[(1, 64, 0)]
                ex, state = world.session()
                planner = CampaignPlanner(strategy="rule", target_goal=target)
                planner.rules.completed_advancements.update(IRON)
                decision = planner.select(state, [])
                self.assertEqual(decision.skill.args.get("item"), "iron_chestplate", decision.reason)
                drive(decision.skill, ex, state)
                self.assertEqual(ex.acts, ["equip"])
                self.assertEqual(world.worn["chest"], "iron_chestplate")
                self.assertEqual(state.count("iron_ingot"), 3)

    def test_funded_night_armor_preempts_focused_mining_without_downgrading(self):
        world = ArmorWorld(12, night=True)
        world.worn["head"] = "diamond_helmet"
        planner, ex, state = self.ready(world, target="mine_diamond")
        decision = planner.select(state, [])
        self.assertEqual(decision.skill.args.get("item"), "iron_chestplate", decision.reason)
        drive(decision.skill, ex, state)
        self.assertEqual(world.worn, {"chest": "iron_chestplate", "head": "diamond_helmet", "feet": "iron_boots"})

    def test_night_uses_funded_iron_when_boot_craft_is_cooling(self):
        planner, ex, state = self.ready(ArmorWorld(12, diamonds=4, night=True), target="mine_diamond")
        make("craft_diamond_gear", {"item": "diamond_boots"}).mark_failed(cooldown_s=60)
        skill = planner.select(state, []).skill
        self.assertEqual(skill.args.get("item"), "iron_chestplate")
        drive(skill, ex, state)
        self.assertEqual(state.count("diamond"), 4)
        self.assertEqual(state.inventory["armor"]["chest"]["name"], "iron_chestplate")

    def test_remaining_pieces_follow_chest_head_legs_order(self):
        world = ArmorWorld(20)
        planner, ex, state = self.ready(world)
        for slot, item in (("chest", "iron_chestplate"), ("head", "iron_helmet"), ("legs", "iron_leggings")):
            decision = planner.select(state, [])
            self.assertEqual(decision.skill.args.get("item"), item, decision.reason)
            drive(decision.skill, ex, state)
            self.assertEqual(world.worn[slot], item)
        self.assertEqual(state.count("iron_ingot"), 0)

    def test_daytime_rebuild_equips_chest_and_legs_before_optional_gear(self):
        world = ArmorWorld(15, diamonds=3)
        world.worn.clear()
        world.items.pop("shield")
        world.items.pop("bucket")
        planner, ex, state = self.ready(world)

        for slot, item in (("chest", "iron_chestplate"), ("legs", "iron_leggings")):
            decision = planner.select(state, [])
            self.assertEqual(decision.skill.args.get("item"), item, decision.reason)
            drive(decision.skill, ex, state)
            self.assertEqual(world.worn[slot], item)
        self.assertEqual(state.count("iron_ingot"), 0)
        # Three diamonds fund a pick, but not until the armor advancement is earned.
        decision = planner.select(state, [])
        self.assertEqual((decision.skill.name, decision.skill.args.get("count")), ("mine_diamond", 4),
                         decision.reason)
        planner.rules.completed_advancements.add(SHINY)
        decision = planner.select(state, [])
        self.assertEqual((decision.skill.name, decision.skill.args.get("item")),
                         ("craft_diamond_gear", "diamond_pickaxe"), decision.reason)

    def test_ready_furnace_output_is_collected_before_reinforcement(self):
        planner, _, state = self.ready(ArmorWorld(5))
        lease_book_for(state).register_lease(
            (0, 64, 1), input_item="raw_iron", count=7, consumer="smelt_iron", ready_at=time.monotonic() - 1,
        )
        decision = planner.select(state, [])
        self.assertEqual(decision.skill.name, "smelt_iron", decision.reason)
        self.assertTrue(decision.skill.args["collect_only"])

    def test_execution_vetoes_reinforcement_when_a_bucket_is_lost_after_dispatch(self):
        world = ArmorWorld(12)
        planner, ex, state = self.ready(world)
        decision = planner.select(state, [])
        self.assertEqual(decision.skill.args.get("item"), "iron_chestplate", decision.reason)
        world.items["bucket"] = 1
        with self.assertRaisesRegex(Replan, "补甲"):
            drive(decision.skill, ex, state)
        self.assertEqual(ex.acts, [])

    def test_first_four_diamonds_are_worn_as_boots_even_if_shiny_already_scored(self):
        for already_scored in (False, True):
            with self.subTest(already_scored=already_scored):
                world = ArmorWorld(12, diamonds=4)
                planner, ex, state = self.ready(world)
                planner.rules.completed_advancements.add("minecraft:story/mine_diamond")
                if already_scored:
                    planner.rules.completed_advancements.add(SHINY)
                decision = planner.select(state, [])
                self.assertEqual(decision.skill.args.get("item"), "diamond_boots", decision.reason)
                drive(decision.skill, ex, state)
                self.assertEqual(ex.acts, ["craft", "equip"])
                self.assertEqual(world.worn["feet"], "diamond_boots")
                self.assertEqual(state.count("iron_boots"), 1)

    def test_ledger_places_funded_zero_score_armor_before_diamond_mining(self):
        planner, _, state = self.ready(ArmorWorld(12))
        ranked = rank_actionable_goals(state, tuple(GOAL_MAP[gid] for gid in (
            "smelt_iron", "iron_tools", "obtain_armor", "reinforce_iron_armor", "mine_diamond",
        )), completed_advs=planner.rules.completed_advancements)
        self.assertEqual(ranked[0].step_goal.id, "reinforce_iron_armor")
        self.assertEqual(ranked[0].path_score, 0)
