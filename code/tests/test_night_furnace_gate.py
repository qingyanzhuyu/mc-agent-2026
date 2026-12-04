"""Night smelting dispatch uses local furnace evidence, independently of lease pickup."""
import time
import unittest
from unittest.mock import patch

from mcagent.loop.policy import RulePlanner
from mcagent.runtime import EnvBlocked
from mcagent.skills.base import _COOLDOWN
from mcagent.skills.furnace_lease import lease_book_for
from mcagent.skills.mine_return import record_mine_trail
from mcagent.skills.testing import drive
from mcagent.skills.world_memo import memo_for
from tests.test_iron import IronWorld
from tests.test_loop_soak import RichGridWorld


class NightFurnaceGateTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(_COOLDOWN, clear=True))
        self.rules = RulePlanner()

    def start(self, world, *, mine=True):
        world.st.update(dimension="overworld", time_of_day=15000, is_day=False)
        if mine:
            for z in (0, 1):
                world.blocks[0, 66, z] = "stone"
        ex, state = world.session()
        if mine:
            # Record the worksite, but no adjacent uphill tread for a mine seal.
            record_mine_trail(
                state, [(0.5, 66, -1.5), (0.5, 64, 0.5), (0.5, 64, 1.5)],
                scope=state.world_scope(),
            )
        return ex, state

    def test_fund_furnace_at_local_table_then_dispatch_normal_smelt(self):
        table = (0, 64, -1)
        world = RichGridWorld(
            items={"stone_pickaxe": 1, "raw_iron": 2, "coal": 1, "cobblestone": 8},
            blocks={table: "crafting_table", (0, 63, 0): "stone"},
        )
        ex, state = self.start(world)
        self.rules = RulePlanner(read_block=world.get_block)
        memo_for(state).record_station("crafting_table", table)
        craft = self.rules.choose(state).skill
        self.assertEqual((craft.name, craft.args["item"]), ("craft_gear", "furnace"))
        drive(craft, ex, state)
        self.assertEqual(state.count("furnace"), 1)
        self.assertNotIn("move_to", ex.acts)
        self.assertEqual(self.rules.choose(state).skill.name, "smelt_iron")

    def test_active_iron_lease_prevents_duplicate_local_furnace(self):
        table, furnace = (0, 64, -1), (1, 64, 0)
        world = RichGridWorld(
            items={"stone_pickaxe": 1, "raw_iron": 2, "coal": 1, "cobblestone": 8},
            blocks={table: "crafting_table", furnace: "furnace", (0, 63, 0): "stone"},
        )
        _, state = self.start(world)
        memo = memo_for(state)
        memo.record_station("crafting_table", table)
        memo.record_station("furnace", furnace)
        lease_book_for(state).register_lease(furnace, input_item="raw_iron", count=1,
                                             consumer="smelt_iron", ready_at=time.monotonic() + 60)
        rules = RulePlanner(read_block=world.get_block)
        self.assertEqual(rules.choose(state).skill.name, "mine_stone")

    def test_miss_suppresses_one_step_retry_but_new_furnace_and_lease_are_usable(self):
        stale, remote, new = (1, 64, 0), (25, 64, 0), (0, 64, 2)
        world = IronWorld(items={"stone_pickaxe": 1, "raw_iron": 2, "coal": 1})
        ex, state = self.start(world)
        memo = memo_for(state)
        memo.record_station("furnace", stale)
        memo.record_station("furnace", remote)
        skill = self.rules.choose(state).skill
        self.assertEqual(skill.name, "smelt_iron")
        with self.assertRaises(EnvBlocked) as miss:
            drive(skill, ex, state)
        self.assertEqual(miss.exception.missing_predicate, "station_ready:furnace")
        self.assertNotIn("move_to", ex.acts)
        self.rules.record_environment_block(skill, miss.exception, state)

        world.st["pos"] = [0.5, 64, 1.5]
        state.set_status(world.status())
        self.assertEqual(self.rules.choose(state).skill.name, "mine_stone")

        world.blocks[new] = "furnace"
        memo.record_station("furnace", new)
        self.assertEqual(self.rules.choose(state).skill.name, "smelt_iron")
        lease_book_for(state).register_lease(new, input_item="raw_iron", count=1,
                                             consumer="smelt_iron", ready_at=0)
        pickup = self.rules.choose(state).skill
        self.assertEqual(pickup.name, "smelt_iron")
        self.assertTrue(pickup.args["collect_only"])

    def test_only_local_usable_furnace_evidence_can_substitute_for_carried_furnace(self):
        world = IronWorld(items={"stone_pickaxe": 1, "raw_iron": 1, "coal": 1})
        _, state = self.start(world)
        memo = memo_for(state)
        memo.record_station("furnace", (0, 64, -1), dimension="the_nether")
        memo.record_station("furnace", (20, 64, 0))
        memo.record_station("smoker", (-1, 64, 0))
        memo.record_station("furnace", (1, 64, 0))
        memo.mark_unreachable((1, 64, 0), category="station")
        self.assertEqual(self.rules.choose(state).skill.name, "mine_stone")
        memo.record_station("blast_furnace", (0, 64, -1))
        self.assertEqual(self.rules.choose(state).skill.name, "smelt_iron")

    def test_low_hp_meal_retains_hostile_hurt_and_critical_guards(self):
        for health, hostile, hurt, expected in (
            (10.0, None, False, "eat_food"),
            (9.9, None, False, "night_shelter"),
            (13.4, {"name": "zombie", "dist": 11.0}, False, "night_shelter"),
            (13.4, None, True, "night_shelter"),
        ):
            with self.subTest(health=health, hostile=hostile, hurt=hurt):
                world = RichGridWorld(items={"stone_pickaxe": 1, "bread": 1})
                world.st.update(health=health, food=17, nearest_hostile=hostile)
                _, state = self.start(world, mine=False)
                if hurt:
                    state.last_hurt_at = time.monotonic() - 1.0
                    state.last_hurt_info = {"source": "mob_attack"}
                self.assertEqual(RulePlanner().choose(state).skill.name, expected)
