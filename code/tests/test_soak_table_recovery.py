"""local-target INC-001: unreachable tables must not keep crafting in a loop."""
import unittest

from mcagent.client import ApiError
from mcagent.loop import RulePlanner, reset_world_memo
from mcagent.loop.gear_table_wait import observe_gear_table_wait
from mcagent.loop.goals import GOAL_MAP
from mcagent.loop.starter_skills import KNOWN_TABLES, has_known_table
from mcagent.planner import skill_choice
from mcagent.runtime import EnvBlocked, Replan
from mcagent.skills import make
from mcagent.skills.base import _COOLDOWN
from mcagent.skills.testing import drive
from mcagent.skills.world_memo import memo_for
from tests.test_loop_soak import RichGridWorld


class TableFailureWorld(RichGridWorld):
    def __init__(self, *, items, blocks=None, error="path_not_found", move_landings=None):
        super().__init__(items=items, blocks=blocks or {
            (6, 66, 0): "crafting_table",
            (1, 63, 0): "grass_block",
        })
        self.table_error = error
        self.move_landings = move_landings or {}

    def move_to(self, *args, **kwargs):
        if kwargs.get("pos") == [6, 66, 0]:
            self.calls.append(("move_to", {"pos": kwargs["pos"]}))
            raise ApiError(self.table_error, "injected table navigation failure")
        pos = kwargs.get("pos")
        if pos is not None and kwargs.get("rng") == 2:
            landing = self.move_landings.get(tuple(pos))
            if landing is not None:
                self.calls.append(("move_to", {"pos": list(pos)}))
                self.st["pos"] = list(landing)
                return {"pos": list(landing)}
        return super().move_to(*args, **kwargs)


class TableRecoveryTests(unittest.TestCase):
    def setUp(self):
        reset_world_memo()
        _COOLDOWN.clear()

    def tearDown(self):
        reset_world_memo()
        _COOLDOWN.clear()

    def test_portable_worksite_beats_unreachable_table_one_action_per_step(self):
        world = TableFailureWorld(items={"oak_planks": 4, "stick": 2, "cobblestone": 3})
        world.blocks[(0, 63, 0)] = "grass_block"
        ex, state = world.session()
        KNOWN_TABLES.append((6, 66, 0))
        # A temporary station may briefly use space along a mine route.
        memo_for(state).set_camp(state.pos, mine_entry=(1, 64, 0))
        steps = drive(make("craft_gear", {"item": "stone_pickaxe"}), ex, state)
        self.assertEqual([s["op"] for s in steps], ["craft", "place", "craft", "dig"])
        self.assertEqual(steps[-1]["pos"], steps[1]["pos"])
        self.assertEqual(state.count("stone_pickaxe"), 1)
        self.assertEqual(state.count("crafting_table"), 1)
        self.assertEqual(world.blocks[6, 66, 0], "crafting_table")

    def test_unreachable_table_blocks_all_table_dependent_recipes_without_blocking_wood_supply(self):
        world = TableFailureWorld(items={"oak_planks": 3, "stick": 2, "cobblestone": 7})
        ex, state = world.session()
        memo_for(state).record_station("crafting_table", (6, 66, 0))
        goals = ("prep_wood", "prep_wooden_pickaxe", "mine_stone", "upgrade_tools")
        planner = RulePlanner(target_goal="prep_wooden_pickaxe", ledger=tuple(GOAL_MAP[g] for g in goals))
        first = planner.choose(state).skill
        self.assertEqual(first.goal, "craft:wooden_pickaxe")
        with self.assertRaisesRegex(EnvBlocked, "木板不足") as raised:
            drive(first, ex, state)
        planner.record_environment_block(first, raised.exception, state)
        self.assertEqual(ex.acts, ["move_to"])
        self.assertFalse(has_known_table(state.pos))

        world.blocks.update({(4, y, 0): "stone" for y in (65, 66, 67)})
        for pos, cobble in (((0.5, 64, 0.5), 7), ((1.5, 64, 0.5), 64), ((3.5, 65, 0.5), 64)):
            with self.subTest(pos=pos, cobble=cobble):
                world.st["pos"] = list(pos)
                state.set_status(world.status())
                world.items["cobblestone"] = cobble
                state.set_inventory(world.inventory())
                observe_gear_table_wait(ex, state)
                self.assertEqual(planner.choose(state).skill.name, "gather_wood")
                other = planner.for_objective("upgrade_tools").choose_for_objective(state).skill
                self.assertEqual(other.name, "gather_wood")
                for item in ("wooden_pickaxe", "stone_pickaxe"):
                    choice = {"skill": "craft_gear", "args": {"item": item}}
                    self.assertFalse(skill_choice.validate_choice(choice, state)[0])
                menu = skill_choice.menu(state, {"craft_gear": type(first)})
                self.assertNotIn("- craft_gear(", menu)
        self.assertEqual(ex.acts, ["move_to"])

    def test_waiting_recipe_crafts_after_getting_wood_portable_table_or_local_access(self):
        for item in ("wooden_pickaxe", "stone_pickaxe"):
            for recovery in ("wood", "portable", "local_access"):
                with self.subTest(item=item, recovery=recovery):
                    reset_world_memo()
                    world = TableFailureWorld(items={"oak_planks": 3, "stick": 2, "cobblestone": 3})
                    world.blocks[0, 63, 0] = "grass_block"
                    ex, state = world.session()
                    skill = make("craft_gear", {"item": item})
                    with self.assertRaises(EnvBlocked) as raised:
                        drive(skill, ex, state)
                    planner = RulePlanner()
                    planner.record_environment_block(skill, raised.exception, state)
                    if recovery == "wood":
                        world.items["oak_log"] = 1
                    elif recovery == "portable":
                        world.items["crafting_table"] = 1
                    else:
                        # Direct reach from the new stance can override the failed approach.
                        table = (6, 66, 0)
                        world.st["pos"] = [3.5, 65.0, 0.5]
                        world.blocks[3, 64, 0] = "grass_block"
                        self.assertTrue(memo_for(state).is_blocked(table, category="station"))
                    state.set_status(world.status())
                    state.set_inventory(world.inventory())
                    observe_gear_table_wait(ex, state)
                    planner.refresh_environment_blocks(state)
                    self.assertIsNone(planner.environment_block(skill.goal))
                    choice = {"skill": "craft_gear", "args": {"item": item}}
                    candidate = skill_choice.from_choice(choice, state)
                    drive(candidate, ex, state)
                    self.assertEqual(state.count(item), 1)
                    self.assertEqual(ex.acts.count("move_to"), 1)

    def test_tries_next_table_without_spending_replacement_materials(self):
        world = TableFailureWorld(
            items={"stick": 2, "cobblestone": 3},
            blocks={
                **{(x, 63, 0): "grass_block" for x in range(10)},
                (6, 66, 0): "crafting_table",
                (9, 64, 0): "crafting_table",
            },
            move_landings={(9, 64, 0): (8.5, 64.0, 0.5)},
        )
        ex, state = world.session()
        steps = drive(make("craft_gear", {"item": "stone_pickaxe"}), ex, state)
        self.assertEqual([s["op"] for s in steps], ["move_to", "move_to", "craft"])
        self.assertEqual(state.count("stone_pickaxe"), 1)
        self.assertEqual(KNOWN_TABLES, [(9.0, 64.0, 0.0)])

    def test_other_failures_propagate_without_crafting_fallback(self):
        world = TableFailureWorld(items={"stick": 2, "cobblestone": 3},
                                  error="protected_region")
        ex, state = world.session()
        with self.assertRaisesRegex(Replan, "protected_region"):
            drive(make("craft_gear", {"item": "stone_pickaxe"}), ex, state)
        self.assertEqual(ex.acts, ["move_to"])

    def test_failed_move_refreshes_position_before_trying_next_table(self):
        class PartwayWorld(TableFailureWorld):
            def move_to(self, *args, **kwargs):
                if kwargs.get("pos") == [6, 66, 0]:
                    self.st["pos"] = [8.5, 64.0, 0.5]
                return super().move_to(*args, **kwargs)

        world = PartwayWorld(
            items={"stick": 2, "cobblestone": 3},
            blocks={
                **{(x, 63, 0): "grass_block" for x in range(10)},
                (6, 66, 0): "crafting_table",
                (9, 64, 0): "crafting_table",
            },
        )
        ex, state = world.session()
        steps = drive(make("craft_gear", {"item": "stone_pickaxe"}), ex, state)
        self.assertEqual([s["op"] for s in steps], ["move_to", "craft"])
        self.assertEqual(state.pos, [8.5, 64.0, 0.5])
        self.assertEqual(KNOWN_TABLES, [(9.0, 64.0, 0.0)])

    def test_successful_move_outside_existing_reuse_distance_is_not_cached(self):
        class ShortMoveWorld(TableFailureWorld):
            def move_to(self, *args, **kwargs):
                self.calls.append(("move_to", {"pos": kwargs["pos"]}))
                # 故障注入：返回成功但并未实际走近目标，不模拟服务端物理。
                return {"pos": list(self.st["pos"])}

        world = ShortMoveWorld(items={"stick": 2, "cobblestone": 3})
        world.blocks[(0, 63, 0)] = "grass_block"
        ex, state = world.session()
        KNOWN_TABLES.append((6, 66, 0))
        with self.assertRaises(EnvBlocked):
            drive(make("craft_gear", {"item": "stone_pickaxe"}), ex, state)
        self.assertEqual(ex.acts, ["move_to"])
        self.assertNotIn((6, 66, 0), KNOWN_TABLES)
        self.assertEqual(state.count("stone_pickaxe"), 0)

    def test_nearby_table_is_reused_without_replacement_materials(self):
        world = TableFailureWorld(items={"stick": 2, "cobblestone": 3},
                                  blocks={(3, 64, 0): "crafting_table"})
        ex, state = world.session()
        steps = drive(make("craft_gear", {"item": "stone_pickaxe"}), ex, state)
        self.assertEqual([s["op"] for s in steps], ["craft"])
        self.assertEqual(KNOWN_TABLES, [(3.0, 64.0, 0.0)])

    def test_abort_after_failed_move_preserves_inventory_and_forgets_failed_route(self):
        materials = {"stick": 2, "cobblestone": 3}
        world = TableFailureWorld(items=materials)
        ex, state = world.session()
        KNOWN_TABLES.append((6, 66, 0))
        skill = make("craft_gear", {"item": "stone_pickaxe"})
        self.assertFalse(skill.step(ex, state))
        self.assertEqual(skill.last["error_code"], "path_not_found")
        # The scheduler may preempt at this receipt without resuming the generator.
        skill.abort()
        self.assertEqual(ex.acts, ["move_to"])
        self.assertEqual(world.items, materials)
        self.assertEqual(world.blocks[6, 66, 0], "crafting_table")
        self.assertFalse(has_known_table(state.pos))

    def test_abort_after_temporary_placement_never_crafts_or_digs(self):
        world = TableFailureWorld(
            items={"crafting_table": 1, "stick": 2, "cobblestone": 3},
            blocks={(x, 63, 0): "grass_block" for x in (0, 1)},
        )
        ex, state = world.session()
        skill = make("craft_gear", {"item": "stone_pickaxe"})

        self.assertFalse(skill.step(ex, state))
        self.assertEqual(skill.last["op"], "place")
        table = tuple(skill.last["pos"])
        skill.abort()

        self.assertEqual(ex.acts, ["place"])
        self.assertEqual(world.blocks[table], "crafting_table")
        self.assertIn(table, memo_for(state).stations("crafting_table"))
        self.assertEqual(state.count("stone_pickaxe"), 0)


if __name__ == "__main__":
    unittest.main()
