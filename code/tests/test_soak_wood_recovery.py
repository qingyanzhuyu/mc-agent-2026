"""ep87 8d24eb84bd: try low trunks before exhausting the budget on canopies.

The first test uses the recorded stance and candidate positions. Its reachable
low trunk is an explicit fault injection: the incident does not establish that
a safe route to that trunk actually existed in the recorded world.
"""
import unittest

from mcagent.client import ApiError
from mcagent.loop import reset_world_memo
from mcagent.runtime import EnvBlocked, Replan
from mcagent.skills import make
from mcagent.skills.base import _COOLDOWN
from mcagent.skills.buried_landmark import BuriedRouteBlocked, BuriedTravel
from mcagent.skills.mining import try_craft_spare_stone_pick
from mcagent.skills.testing import drive
from tests.test_loop_soak import RichGridWorld


class WoodFailureWorld(RichGridWorld):
    def __init__(self, *, blocks, pos=(0.5, 64, 0.5), items=None, failures=None):
        super().__init__(pos=pos, blocks=blocks, items=items)
        self.failures = failures or {}

    def move_to(self, *args, **kwargs):
        target = tuple(kwargs["pos"])
        if target in self.failures:
            self.calls.append(("move_to", {"pos": list(target)}))
            raise ApiError(self.failures[target], "injected wood navigation failure")
        return super().move_to(*args, **kwargs)


class WoodRecoveryTests(unittest.TestCase):
    def setUp(self):
        reset_world_memo()
        _COOLDOWN.clear()

    def tearDown(self):
        reset_world_memo()
        _COOLDOWN.clear()

    def test_ep87_low_trunk_is_tried_before_high_canopies_exhaust_budget(self):
        high = [(-42, 75, 139), (-40, 80, 143), (-40, 81, 142),
                (-41, 81, 141), (-41, 81, 144), (-41, 82, 140),
                (-50, 74, 134), (-49, 78, 149)]
        blocked_low, reachable_low = (-20, 71, 134), (-17, 70, 130)
        blocks = {p: "oak_log" for p in high + [blocked_low, reachable_low]}
        failures = {p: "path_not_found" for p in high + [blocked_low]}
        world = WoodFailureWorld(pos=(-35.7, 69, 140.5), blocks=blocks,
                                 failures=failures, items={"birch_log": 1})
        ex, state = world.session()
        steps = drive(make("gather_wood", {"count": 1}), ex, state)
        self.assertEqual([s["op"] for s in steps], ["move_to", "move_to", "dig"])
        self.assertEqual(steps[0]["error_code"], "path_not_found")
        self.assertEqual([s["pos"] for s in steps[:2]], [list(blocked_low), list(reachable_low)])
        self.assertEqual(state.count("oak_log"), 1)
        self.assertTrue(all(p in world.blocks for p in high))

    def test_height_priority_precedes_species_without_excluding_canopies(self):
        world = WoodFailureWorld(blocks={(8, 70, 0): "birch_log", (15, 65, 0): "oak_log"},
                                 items={"birch_log": 1})
        ex, state = world.session()
        steps = drive(make("gather_wood", {"count": 1}), ex, state)
        self.assertEqual(steps[0]["pos"], [15, 65, 0])
        self.assertEqual(state.count("oak_log"), 1)
        # A tree on a hill remains a valid fallback through an observed stance.
        world = WoodFailureWorld(blocks={(8, 68, 0): "birch_log", (7, 65, 0): "dirt"})
        ex, state = world.session()
        steps = drive(make("gather_wood", {"count": 1}), ex, state)
        self.assertEqual(steps[0]["pos"], [7.5, 66, 0.5])
        self.assertEqual(state.count("birch_log"), 1)

    def test_failed_move_yields_before_fallback_and_abort_starts_no_new_action(self):
        world = WoodFailureWorld(blocks={(6, 64, 0): "oak_log", (12, 64, 0): "oak_log"},
                                 failures={(6, 64, 0): "move_timeout"})
        ex, state = world.session()
        skill = make("gather_wood", {"count": 1})
        self.assertFalse(skill.step(ex, state))
        self.assertEqual(ex.acts, ["move_to"])
        self.assertEqual(skill.last["error_code"], "move_timeout")
        skill.abort()
        self.assertEqual(ex.acts, ["move_to"])
        self.assertEqual(state.count("oak_log"), 0)

    def test_failed_dig_yields_before_trying_another_log(self):
        class DigFailureWorld(RichGridWorld):
            def dig(self, pos, **kwargs):
                if pos == [2, 64, 0]:
                    self.calls.append(("dig", {"pos": list(pos)}))
                    raise ApiError("unreachable", "injected dig failure")
                return super().dig(pos, **kwargs)

        world = DigFailureWorld(blocks={(2, 64, 0): "oak_log", (3, 64, 0): "oak_log"})
        ex, state = world.session()
        steps = drive(make("gather_wood", {"count": 1}), ex, state)
        self.assertEqual([s["op"] for s in steps], ["dig", "dig"])
        self.assertEqual(steps[0]["error_code"], "unreachable")
        self.assertEqual(state.count("oak_log"), 1)

    def test_stationary_unconfirmed_streak_ends_round_before_third_tree(self):
        first, second, third = (1, 64, 0), (0, 64, 2), (0, 64, -3)

        class DigFailureWorld(RichGridWorld):
            def dig(self, pos, **kwargs):
                if tuple(pos) in (first, second):
                    self.calls.append(("dig", {"pos": list(pos)}))
                    raise ApiError("dig_unconfirmed", "injected dig failure")
                return super().dig(pos, **kwargs)

        world = DigFailureWorld(blocks={
            **dict.fromkeys((first, second, third), "birch_log"), (0, 63, 0): "dirt",
        })
        ex, state = world.session()
        with self.assertRaisesRegex(Replan, "dig_unconfirmed"):
            drive(make("gather_wood", {"count": 1}), ex, state)
        self.assertEqual(
            [tuple(args["pos"]) for op, args in world.calls if op == "dig"],
            [first, first, second, second],
        )
        drive(make("gather_wood", {"count": 1}), ex, state)
        self.assertEqual(state.count("birch_log"), 1)
        self.assertNotIn(third, world.blocks)

    def test_wood_dig_checks_delayed_confirmation_before_realigning(self):
        first = (2, 64, 0)

        class DelayedConfirmationWorld(RichGridWorld):
            def dig(self, pos, **kwargs):
                super().dig(pos, **kwargs)
                raise ApiError("dig_unconfirmed", "injected late confirmation")

        world = DelayedConfirmationWorld(blocks={first: "birch_log", (0, 63, 0): "dirt"})
        ex, state = world.session()
        drive(make("gather_wood", {"count": 1}), ex, state)
        self.assertEqual(ex.acts, ["dig"])
        self.assertEqual(state.count("birch_log"), 1)

    def test_wood_recenters_and_retries_on_dry_leaf_litter(self):
        trunk = (2, 64, 0)

        class UnconfirmedOnceWorld(RichGridWorld):
            def dig(self, pos, **kwargs):
                if not any(op == "dig" for op, _ in self.calls):
                    self.calls.append(("dig", {"pos": list(pos)}))
                    raise ApiError("dig_unconfirmed", "injected dig failure")
                return super().dig(pos, **kwargs)

        world = UnconfirmedOnceWorld(pos=(0.4, 64, 0.5), blocks={
            trunk: "birch_log", (0, 64, 0): "leaf_litter", (0, 63, 0): "grass_block",
        })
        ex, state = world.session()
        drive(make("gather_wood", {"count": 1}), ex, state)

        self.assertEqual(
            [(op, tuple(args["pos"])) for op, args in world.calls if op in ("dig", "move_to")],
            [("dig", trunk), ("move_to", (0.5, 64, 0.5)), ("dig", trunk)],
        )
        self.assertEqual(state.count("birch_log"), 1)

    def test_wood_skips_out_of_reach_and_unconfirmed_without_safe_footing(self):
        first, spare = (2, 64, 0), (0, 64, 3)
        for code in ("out_of_reach", "dig_unconfirmed"):
            with self.subTest(code=code):
                class DigFailureWorld(RichGridWorld):
                    def dig(self, pos, **kwargs):
                        if tuple(pos) == first:
                            self.calls.append(("dig", {"pos": list(pos)}))
                            raise ApiError(code, "injected dig failure")
                        return super().dig(pos, **kwargs)

                world = DigFailureWorld(blocks={first: "birch_log", spare: "birch_log", (0, 63, 0): "water"})
                ex, state = world.session()
                drive(make("gather_wood", {"count": 1}), ex, state)
                self.assertEqual(
                    [(op, tuple(args["pos"])) for op, args in world.calls if op in ("dig", "move_to")],
                    [("dig", first), ("dig", spare)],
                )
                self.assertEqual(state.count("birch_log"), 1)

    def test_wood_does_not_retry_if_realign_does_not_land_on_dry_ground(self):
        first, spare = (2, 64, 0), (0, 64, 3)

        class UnsafeLandingWorld(RichGridWorld):
            def dig(self, pos, **kwargs):
                if tuple(pos) == first:
                    raise ApiError("dig_unconfirmed", "injected dig failure")
                return super().dig(pos, **kwargs)

            def move_to(self, *args, **kwargs):
                result = super().move_to(*args, **kwargs)
                self.st.update(in_water=in_water, on_ground=False)
                return result

        for in_water in (False, True):
            with self.subTest(in_water=in_water):
                world = UnsafeLandingWorld(blocks={first: "birch_log", spare: "birch_log", (0, 63, 0): "dirt"})
                ex, state = world.session()
                with self.assertRaisesRegex(Replan, "安全状态变化"):
                    drive(make("gather_wood", {"count": 1}), ex, state)
                self.assertEqual(ex.acts, ["dig", "move_to"])
                self.assertIn(spare, world.blocks)

    def test_all_failed_clusters_suspend_wood_and_keep_last_move_diagnostic(self):
        blocks = {(x, 64, 0): "oak_log" for x in range(6, 16)}
        world = WoodFailureWorld(blocks=blocks,
                                 failures={p: "path_not_found" for p in blocks})
        ex, state = world.session()
        skill = make("gather_wood", {"count": 1})
        with self.assertRaises(EnvBlocked):
            drive(skill, ex, state)
        # 同站位恢复后第三次寻路失败即挂起（C-1540），不再遍历剩余树簇。
        self.assertEqual([args["pos"] for name, args in world.calls if name == "move_to"],
                         [[6, 64, 0], [9, 64, 0], [12, 64, 0]])
        self.assertEqual(skill.last["error_code"], "path_not_found")
        self.assertEqual(state.count("oak_log"), 0)

    def test_safety_interruption_does_not_start_fallback(self):
        world = WoodFailureWorld(blocks={(6, 64, 0): "oak_log", (12, 64, 0): "oak_log"},
                                 failures={(6, 64, 0): "interrupted"})
        ex, state = world.session()
        with self.assertRaisesRegex(Replan, "interrupted"):
            drive(make("gather_wood", {"count": 1}), ex, state)
        self.assertEqual(ex.acts, ["move_to"])


class SurfaceFootingTests(unittest.TestCase):
    CASES = (
        ("grass_block", "leaf_litter", True),
        ("grass_block", "glow_lichen", False),  # waterlogged passable cover
        ("grass_block", "water", False),
        ("air", "leaf_litter", False),
    )

    def setUp(self):
        reset_world_memo()
        self.addCleanup(reset_world_memo)

    def world(self, floor, feet, *, items=None):
        class FootingWorld(RichGridWorld):
            def get_block(self, pos):
                block = super().get_block(pos)
                if block["name"] == "glow_lichen":
                    block["properties"] = {"waterlogged": True}
                return block

        return FootingWorld(blocks={(0, 63, 0): floor, (0, 64, 0): feet, (1, 63, 0): "stone"}, items=items)

    def test_mining_places_table_and_crafts_pick_only_on_dry_supported_footing(self):
        for floor, feet, allowed in self.CASES:
            with self.subTest(floor=floor, feet=feet):
                world = self.world(floor, feet, items={"crafting_table": 1, "cobblestone": 3, "stick": 2})
                ex, state = world.session()
                drive(try_craft_spare_stone_pick(ex, state), ex)
                if allowed:
                    self.assertIn(("place", {"item": "crafting_table", "pos": [1, 64, 0]}), world.calls)
                    self.assertEqual(state.count("stone_pickaxe"), 1)
                else:
                    self.assertEqual(ex.acts, [])

    def test_buried_route_starts_only_from_dry_supported_entry(self):
        entry, landing = (0, 64, 0), (1, 64, 0)
        for floor, feet, allowed in self.CASES:
            with self.subTest(floor=floor, feet=feet):
                ex, state = self.world(floor, feet).session()
                travel = BuriedTravel(ex, state, "trial_chambers", state.st)
                flow = travel.follow(state.st, (entry, landing))
                if allowed:
                    drive(flow, ex)
                    self.assertEqual(state.pos, [1.5, 64, 0.5])
                else:
                    with self.assertRaisesRegex(BuriedRouteBlocked, "结构入口净空或承重不安全"):
                        drive(flow, ex)
                    self.assertEqual(ex.acts, [])


if __name__ == "__main__":
    unittest.main()
