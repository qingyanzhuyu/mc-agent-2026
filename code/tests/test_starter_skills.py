import unittest
from functools import partial
from unittest.mock import patch

from requests import ReadTimeout

from mcagent.client import ApiError
from mcagent.loop.goals import check_item_expr
from mcagent.loop.policy import RulePlanner
from mcagent.loop.starter_skills import (
    GatherWood, KNOWN_TABLES, MineStone, _WoodDigs, _clear_los, _wood_water_cells, reset_world_memo,
)
from mcagent.runtime import EnvBlocked, Replan
from mcagent.skills.base import failure
from mcagent.skills.furnace_lease import lease_book_for
from mcagent.skills.reach import settle_dry_landing
from mcagent.skills.shelter_work import night_pickaxe_target
from mcagent.skills.testing import GridWorld, drive
from mcagent.skills.world_memo import WorldResourceMemo, memo_for
from tests.test_loop_soak import RichGridWorld


class _WoodBagWorld(RichGridWorld):
    """Two slots are enough to exercise a new stack vs a merge."""

    def inventory(self, timeout=10):
        stacks = [
            (name, min(64, count - offset))
            for name, count in self.items.items() for offset in range(0, count, 64)
        ]
        return {
            "items": [{"name": name, "count": count, "slot": i} for i, (name, count) in enumerate(stacks)],
            "empty_slots": 2 - len(stacks),
        }

    def room_for(self, name):
        return self.inventory()["empty_slots"] > 0 or bool(self.items.get(name, 0) % 64)

    def dig(self, pos, collect=True, *, stop_on=None):
        return super().dig(pos, collect=collect and self.room_for(self.get_block(pos)["name"]), stop_on=stop_on)

    def drop(self, item, count, *, stop_on=None):
        self.items[item] -= count
        return {"dropped": item, "count": count}


class WoodInventoryTests(unittest.TestCase):
    def setUp(self):
        reset_world_memo()
        self.addCleanup(reset_world_memo)

    def test_clear_los_cuts_grass_block_without_using_last_slot(self):
        blocker, target = (1, 65, 0), (2, 65, 0)
        world = _WoodBagWorld(blocks={blocker: "grass_block", target: "oak_log"}, items={"stone": 64})
        ex, state = world.session()

        with patch.object(world, "dig", wraps=world.dig) as dig:
            drive(_clear_los(ex, state, state.st, target, soft_only=True), ex)

        self.assertEqual(world.get_block(blocker)["name"], "air")
        dig.assert_called_once_with(list(blocker), collect=False, stop_on=None)
        self.assertEqual(state.refresh_inventory(world)["empty_slots"], 1)

    def test_full_bag_clears_before_cut_unless_this_log_can_merge(self):
        target = (2, 65, 0)
        for stocked, count, drop in (("birch_log", 7, True), ("oak_log", 64, True), ("oak_log", 63, False)):
            with self.subTest(stocked=stocked, count=count):
                world = _WoodBagWorld(
                    blocks={target: "oak_log"}, items={stocked: count, "leaf_litter": 5},
                )
                ex, state = world.session()

                steps = drive(GatherWood(count=1), ex, state)

                self.assertEqual([step["op"] for step in steps], ["drop", "dig"] if drop else ["dig"])
                self.assertEqual(state.count("oak_log"), (count if stocked == "oak_log" else 0) + 1)
                self.assertEqual(state.count("leaf_litter"), 0 if drop else 5)

    def test_full_bag_without_junk_leaves_log_unbroken(self):
        target = (2, 65, 0)
        world = _WoodBagWorld(blocks={target: "oak_log"}, items={"iron_ingot": 3, "bread": 5})
        ex, state = world.session()

        with self.assertRaises(EnvBlocked) as blocked:
            drive(GatherWood(count=1), ex, state)

        self.assertEqual(blocked.exception.wake_on, "inventory_changed")
        self.assertEqual(world.get_block(target)["name"], "oak_log")
        self.assertEqual(ex.acts, [])

    def _gather_batch_with_late_full_bag(self, drop_item):
        lower, upper, landing = (3, 66, 0), (3, 67, 0), [2.5, 64.0, 0.5]
        world = _WoodBagWorld(
            blocks={(0, 63, 0): "grass_block", (2, 63, 0): "grass_block", lower: "oak_log", upper: "oak_log"},
            items={"stone": 64},
        )
        ex, state = world.session()
        dig, move_to = world.dig, world.move_to

        def cut(pos, collect, *, stop_on):
            receipt = dig(pos, collect=collect, stop_on=stop_on)
            if tuple(pos) == upper:
                world.items["leaf_litter"] = 5  # Unrelated pickup consumes the last slot.
            return receipt

        def pick_up(*args, entity_id=None, pos=None, **kwargs):
            if entity_id == 1:
                if world.room_for("oak_log"):
                    world.items["oak_log"] = 2
                pos = landing
            return move_to(*args, pos=pos, **kwargs)

        with (patch.object(world, "dig", side_effect=cut),
              patch.object(world, "move_to", side_effect=pick_up),
              patch.object(world, "get_entities", return_value={
                  "entities": [{"id": 1, "pos": landing, "item": drop_item}],
              })):
            steps = drive(GatherWood(count=2)._gather_trunk(
                ex, state, lower, "oak_log", 2, dim="overworld", vc=None,
                wood_digs=_WoodDigs(ex, state, WorldResourceMemo(), None), excluded=lambda _: False,
            ), ex)

        return [step["op"] for step in steps], state

    def test_batch_clears_slot_filled_between_cut_and_pickup(self):
        actions, state = self._gather_batch_with_late_full_bag("oak_logx2")
        self.assertEqual(actions, ["dig", "dig", "drop", "move_to"])
        self.assertEqual(state.count("oak_log"), 2)

    def test_batch_does_not_clear_space_for_unrelated_drops(self):
        actions, state = self._gather_batch_with_late_full_bag("stickx2")
        self.assertEqual(actions, ["dig", "dig"])
        self.assertEqual(state.count("leaf_litter"), 5)


class WoodDigRecoveryTests(unittest.TestCase):
    target = (3, 64, 0)

    def _cut(self, *statuses, broken=True, collect=True):
        world = GridWorld(blocks={
            (0, 63, 0): "grass_block", (1, 63, 0): "grass_block",
            (1, 64, 0): "short_grass", (2, 62, 0): "grass_block",
            (4, 63, 0): "grass_block", self.target: "oak_log",
        })
        ex, state = world.session()
        self.memo = WorldResourceMemo()
        updates = iter(())
        read_status, dig = world.status, world.dig

        def unconfirmed(pos, collect, *, stop_on):
            nonlocal updates
            if broken:
                dig(pos, collect=collect, stop_on=stop_on)
            updates = iter(statuses)
            raise ApiError("dig_unconfirmed")

        def status():
            world.st.update(next(updates, {}))
            return read_status()

        result = {}

        def cut():
            result.update((yield from _WoodDigs(ex, state, self.memo, None).cut(
                self.target, "oak_log", collect=collect,
            )))

        with (patch.object(world, "dig", side_effect=unconfirmed),
              patch.object(world, "status", side_effect=status),
              patch("mcagent.skills.nav.sleep")):
            try:
                drive(cut(), ex)
            finally:
                self.assertEqual(ex.acts, ["dig"])
        return result, state.count("oak_log")

    def test_unconfirmed_cut_accepts_safe_pickup_shift_and_transient_airborne(self):
        for statuses in (
            ({"pos": [1.5, 64.0, 0.5]},),
            ({"on_ground": False}, {"on_ground": True}),
            ({"pos": [1.5, 64.2, 0.5], "on_ground": False},
             {"pos": [2.5, 63.0, 0.5], "on_ground": True}),
        ):
            with self.subTest(statuses=statuses):
                receipt, logs = self._cut(*statuses)
                self.assertEqual((receipt["dug"], receipt["remaining_block"], logs), ("oak_log", "air", 1))

    def test_unconfirmed_target_still_present_after_shift_is_cooled_without_retry(self):
        with self.assertRaises(Replan) as caught:
            self._cut({"pos": [1.5, 64.0, 0.5]}, broken=False)
        self.assertEqual(failure(caught.exception)[0], "dig_unconfirmed")
        self.assertTrue(self.memo.is_blocked(self.target, category="wood"))

    def test_late_break_collects_a_nearby_log_if_auto_pickup_missed(self):
        drop_id, landing = 12, [2.5, 64.0, 0.5]
        world = RichGridWorld(blocks={
            (1, 63, 0): "grass_block", (2, 63, 0): "grass_block", self.target: "oak_log",
        })
        ex, state = world.session()
        dig, move_to = world.dig, world.move_to

        def late_break(pos, collect, *, stop_on):
            dig(pos, collect=False, stop_on=stop_on)
            world.st["pos"] = [1.5, 64.0, 0.5]
            raise ApiError("dig_unconfirmed")

        def pick_up(*args, entity_id, pos, **kwargs):
            self.assertEqual(entity_id, drop_id)
            receipt = move_to(*args, pos=landing, **kwargs)
            world.items["oak_log"] = 1
            return receipt

        with (patch.object(world, "dig", side_effect=late_break),
              patch.object(world, "move_to", side_effect=pick_up),
              patch.object(world, "get_entities", return_value={
                  "entities": [{"id": drop_id, "pos": landing, "item": "oak_logx1"}],
              }),
              patch("mcagent.skills.nav.sleep")):
            drive(_WoodDigs(ex, state, WorldResourceMemo(), None).cut(self.target, "oak_log"), ex)

        self.assertEqual(ex.acts, ["dig", "move_to"])
        self.assertEqual(state.count("oak_log"), 1)

    def test_unconfirmed_recovery_rejects_unsafe_or_noncollecting_shifts(self):
        for status, collect in (
            ({"pos": [1.5, 64.0, 0.5], "in_water": True}, True),
            ({"pos": [1.5, 64.0, 0.5], "health": 19}, True),
            ({"pos": [1.5, 64.2, 0.5], "on_ground": False}, True),
            ({"pos": [1.5, 63.0, 0.5]}, True),  # No support below the reported feet.
            ({"pos": [4.5, 64.0, 0.5]}, True),
            ({"pos": [1.5, 64.0, 0.5]}, False),
        ):
            with self.subTest(status=status, collect=collect):
                with self.assertRaises(Replan) as caught:
                    self._cut(status, collect=collect)
                self.assertEqual(failure(caught.exception)[0], "replan")
                self.assertFalse(self.memo.is_blocked(self.target, category="wood"))

    def test_unconfirmed_recovery_rechecks_damage_after_landing(self):
        with self.assertRaises(Replan) as caught:
            self._cut({"on_ground": False}, {"on_ground": True, "health": 19})
        self.assertEqual(failure(caught.exception)[0], "replan")
        self.assertFalse(self.memo.is_blocked(self.target, category="wood"))


class WoodTrunkRecoveryTests(unittest.TestCase):
    lower, upper = (3, 66, 0), (3, 67, 0)

    def setUp(self):
        reset_world_memo()
        self.addCleanup(reset_world_memo)

    def _gather(self, after_cut, *statuses):
        world = self.world = RichGridWorld(blocks={
            (0, 63, 0): "grass_block", (1, 63, 0): "grass_block",
            (1, 64, 0): "short_grass", (-1, 62, 0): "grass_block",
            (2, 63, 0): "grass_block", self.lower: "oak_log", self.upper: "oak_log",
        })
        ex, self.state = world.session()
        cuts, updates = [], iter(())
        read_status, dig, move_to = world.status, world.dig, world.move_to
        drop = [2.5, 64.0, 0.5]

        def read():
            world.st.update(next(updates, {}))
            return read_status()

        def cut(pos, collect, *, stop_on):
            nonlocal updates
            result = dig(pos, collect=collect, stop_on=stop_on)
            if not collect:
                cuts.append(tuple(pos))
            if len(cuts) == after_cut:
                updates = iter(statuses)
            return result

        def entities(**kwargs):
            return {"entities": [{"id": 1, "pos": drop, "item": f"oak_logx{len(cuts)}"}] if cuts else []}

        def pick_up(*args, entity_id=None, pos=None, **kwargs):
            if entity_id == 1:
                world.items["oak_log"] = len(cuts)
                pos = drop
            return move_to(*args, pos=pos, **kwargs)

        with (patch.object(world, "status", side_effect=read),
              patch.object(world, "dig", side_effect=cut),
              patch.object(world, "get_entities", side_effect=entities),
              patch.object(world, "move_to", side_effect=pick_up),
              patch("mcagent.loop.starter_skills.settle_dry_landing",
                    partial(settle_dry_landing, sleep_fn=lambda _: None))):
            drive(GatherWood(count=2)._gather_trunk(
                ex, self.state, self.lower, "oak_log", 2, dim="overworld", vc=None,
                wood_digs=_WoodDigs(ex, self.state, WorldResourceMemo(), None), excluded=lambda _: False,
            ), ex)

    def test_batch_collects_after_transient_airborne_or_safe_shift(self):
        for after_cut in (1, 2):  # Before the next cut or before pickup.
            for statuses in (
                ({"on_ground": False}, {"on_ground": True}),
                ({"pos": [1.5, 64.0, 0.5]},),
            ):
                with self.subTest(after_cut=after_cut, statuses=statuses):
                    self._gather(after_cut, *statuses)
                    self.assertEqual(self.state.count("oak_log"), 2)

    def test_batch_uses_landing_position_to_skip_unreachable_top_but_collects_prefix(self):
        self._gather(1, {"on_ground": False}, {"pos": [-0.1, 63.0, 0.5], "on_ground": True})
        self.assertEqual(self.world.blocks[self.upper], "oak_log")
        self.assertEqual(self.state.count("oak_log"), 1)

    def test_batch_rejects_unsafe_stance_before_pickup(self):
        for statuses in (
            ({"on_ground": False},),
            ({"on_ground": False}, {"on_ground": True, "health": 19}),
            ({"pos": [1.5, 64.0, 1.5]},),  # Diagonal within range but no support.
            ({"pos": [2.5, 64.0, 0.5]},),  # Solid support but outside the original worksite.
        ):
            with self.subTest(statuses=statuses):
                with self.assertRaisesRegex(Replan, "同树干连挖站位或安全状态变化"):
                    self._gather(2, *statuses)
                self.assertEqual(self.state.count("oak_log"), 0)


class PickaxeTableReadinessTests(unittest.TestCase):
    _WOOD_EXPRS = ("@wood_for_pickaxe>=1", "@pickaxe_prep_ready>=1", "@gear_ready:wooden_pickaxe>=1")

    def setUp(self):
        reset_world_memo()
        self.addCleanup(reset_world_memo)

    def _assert_wood_ready(self, state, ready):
        for expr in self._WOOD_EXPRS:
            with self.subTest(expr=expr):
                self.assertEqual(check_item_expr(state, expr), ready)
        self.assertEqual(night_pickaxe_target(state, assume_no_table=False), "wooden_pickaxe" if ready else None)

    def test_two_logs_keep_wood_gathering_until_pick_and_table_are_funded(self):
        world = RichGridWorld(
            blocks={(x, 63, z): "dirt" for x in range(-2, 3) for z in range(-2, 3)},
            items={"mangrove_log": 2},
        )
        world.st.update(is_day=True, time_of_day=1000)
        ex, state = world.session()
        planner = RulePlanner(target_goal="prep_wooden_pickaxe")

        self._assert_wood_ready(state, False)
        self.assertEqual(planner.choose_for_objective(state).skill.name, "gather_wood")

        world.items["mangrove_log"] = 3
        state.set_inventory(world.inventory())
        self._assert_wood_ready(state, True)
        skill = planner.choose_for_objective(state).skill
        self.assertEqual((skill.name, skill.args["item"]), ("craft_gear", "wooden_pickaxe"))
        drive(skill, ex, state)
        self.assertEqual(state.count("wooden_pickaxe"), 1)

    def test_two_logs_can_use_a_ready_nearby_table_or_a_table_in_the_bag(self):
        world = RichGridWorld(items={"mangrove_log": 2})
        _, state = world.session()
        memo = memo_for(state)
        memo.record_station("crafting_table", (40, 64, 0))
        memo.record_station("crafting_table", (1, 64, 0), dimension="the_nether")
        self._assert_wood_ready(state, False)

        table = (1, 64, 0)
        memo.record_station("crafting_table", table)
        self._assert_wood_ready(state, True)
        memo.mark_unreachable(table, category="station", block="crafting_table", error_code="window_timeout")
        KNOWN_TABLES.append(table)
        self._assert_wood_ready(state, False)

        world.items["crafting_table"] = 1
        state.set_inventory(world.inventory())
        self._assert_wood_ready(state, True)

    def test_stone_pickaxe_budgets_its_own_sticks_and_table(self):
        world = RichGridWorld(items={"wooden_pickaxe": 1, "cobblestone": 3, "mangrove_planks": 5})
        _, state = world.session()
        self.assertFalse(check_item_expr(state, "@gear_ready:stone_pickaxe>=1"))
        self.assertIsNone(night_pickaxe_target(state, assume_no_table=False))
        world.items["mangrove_planks"] = 6
        state.set_inventory(world.inventory())
        self.assertTrue(check_item_expr(state, "@gear_ready:stone_pickaxe>=1"))
        self.assertEqual(night_pickaxe_target(state, assume_no_table=False), "stone_pickaxe")

    def test_night_pickaxe_reuses_a_registered_table_only_at_the_current_shelter(self):
        world = RichGridWorld(items={"mangrove_log": 2})
        _, state = world.session()
        state.set_sealed_shelter({"pos": state.pos, "dim": "overworld",
                                  "work_stations": {"crafting_table": (1, 64, 0)}})
        self.assertEqual(night_pickaxe_target(state, assume_no_table=False), "wooden_pickaxe")
        world.st["pos"] = [4.5, 64, 0.5]
        state.set_status(world.status())
        self.assertIsNone(night_pickaxe_target(state, assume_no_table=False))


class StoneWorld(RichGridWorld):
    def __init__(self, blocks, *, failures=None, landings=None):
        super().__init__(blocks=blocks, items={"wooden_pickaxe": 1})
        self.st["held"] = {"name": "wooden_pickaxe"}
        self.failures = failures or {}
        self.landings = landings or {}
        self.moves = []
        self.stone_scans = []

    def find_blocks(self, types=None, radius=16, limit=20):
        found = super().find_blocks(types=types, radius=radius, limit=limit)
        if types and "stone" in types:
            self.stone_scans.append(tuple(self.st["pos"]))
            # API §3.3: surrounded stone is not exposed until a neighbor is removed.
            found["blocks"] = [b for b in found["blocks"] if self._exposed(*b["pos"])]
        return found

    def _exposed(self, x, y, z):
        return any(self.blocks.get(p, "air") == "air" for p in (
            (x - 1, y, z), (x + 1, y, z), (x, y - 1, z),
            (x, y + 1, z), (x, y, z - 1), (x, y, z + 1),
        ))

    def move_to(self, x=None, z=None, y=None, entity_id=None, rng=1, pos=None, timeout=None, *, stop_on=None):
        key = tuple(pos)
        self.moves.append((key, timeout))
        if err := self.failures.get(key):
            raise err
        return super().move_to(x, z, y=y, entity_id=entity_id, rng=rng,
                               pos=self.landings.get(key, pos), timeout=timeout, stop_on=stop_on)


class MineStoneFurnaceLeaseTests(unittest.TestCase):
    def setUp(self):
        reset_world_memo()
        self.addCleanup(reset_world_memo)

    @staticmethod
    def _lease(state, pos):
        lease_book_for(state).register_lease(pos, input_item="beef", count=2, consumer="gather_food")

    @staticmethod
    def _stair_world(leased, stone):
        blocks = {(x, y, z): "terracotta" for x in range(-3, 4)
                  for y in range(60, 64) for z in range(-3, 4)}
        # Test lease protection independently of the observed station-block guard.
        blocks.update({leased: "terracotta", stone: "stone"})
        return StoneWorld(blocks)

    def test_surface_does_not_dig_at_a_leased_coordinate(self):
        leased, spare = (1, 64, 0), (0, 64, 2)
        world = StoneWorld({leased: "stone", spare: "stone"})
        ex, state = world.session()
        # The lease can outlive a replaced block until the station is re-observed.
        self._lease(state, leased)

        drive(MineStone(count=1), ex, state)

        self.assertEqual(world.blocks.get(leased), "stone")
        self.assertNotIn(spare, world.blocks)
        self.assertEqual(state.count("cobblestone"), 1)

    def test_shallow_approach_skips_the_leased_stance(self):
        leased, stone = (1, 63, 0), (2, 62, 0)
        world = StoneWorld({stone: "stone", (1, 62, 0): "terracotta", (2, 62, 1): "terracotta"})
        # Keep both side landings viable, but start outside direct dig reach.
        world.st["pos"] = [-1.5, 64.0, 0.5]
        ex, state = world.session()
        self._lease(state, leased)

        drive(MineStone(count=1), ex, state)

        self.assertEqual(world.moves[0][0], (2.5, 63.0, 1.5))
        self.assertEqual(state.count("cobblestone"), 1)

    def test_first_stair_avoids_leased_column_at_every_checked_height(self):
        for y in range(63, 67):
            with self.subTest(y=y):
                leased, stone = (1, y, 0), (-1, 62, 0)
                world = self._stair_world(leased, stone)
                ex, state = world.session()
                self._lease(state, leased)

                drive(MineStone(count=1), ex, state)

                self.assertEqual(world.moves[0][0], (-0.5, 63.0, 0.5))
                self.assertFalse(any(op == "dig" and opts["pos"][0] == 1 and opts["pos"][2] == 0
                                     for op, opts in world.calls))
                self.assertEqual(world.blocks.get(leased), "terracotta")
                self.assertEqual(state.count("cobblestone"), 1)

    def test_stair_turns_before_clearing_a_leased_later_step(self):
        leased, stone = (2, 63, 0), (1, 62, 1)
        world = self._stair_world(leased, stone)
        ex, state = world.session()
        self._lease(state, leased)

        drive(MineStone(count=1), ex, state)

        self.assertEqual(world.moves[0][0], (1.5, 63.0, 0.5))
        self.assertNotIn((2.5, 62.0, 0.5), [pos for pos, _ in world.moves])
        self.assertFalse(any(op == "dig" and opts["pos"][0] == 2 and opts["pos"][2] == 0
                             for op, opts in world.calls))
        self.assertEqual(world.blocks.get(leased), "terracotta")
        self.assertEqual(state.count("cobblestone"), 1)

    def test_stair_abandons_clearance_when_a_lease_appears_between_digs(self):
        first_cut, leased, stone = (1, 65, 0), (1, 64, 0), (-1, 62, 0)
        world = self._stair_world(leased, stone)
        world.blocks[first_cut] = "terracotta"
        ex, state = world.session()

        def run():
            for step in MineStone(count=1).run(ex, state):
                yield step
                if step["op"] == "dig" and tuple(step["pos"]) == first_cut:
                    self._lease(state, leased)

        drive(run(), ex)

        self.assertNotIn(first_cut, world.blocks)
        self.assertEqual(world.blocks.get(leased), "terracotta")
        self.assertEqual(world.moves[0][0], (-0.5, 63.0, 0.5))
        self.assertEqual(state.count("cobblestone"), 1)


class MineStoneStopLossTests(unittest.TestCase):
    def setUp(self):
        reset_world_memo()
        self.addCleanup(reset_world_memo)

    def test_mine_stone_leaves_a_built_camp_intact(self):
        wall, roof, natural = (1, 65, 0), (1, 66, 0), (0, 64, 3)
        world = StoneWorld({wall: "cobblestone", roof: "cobblestone", natural: "stone"})
        ex, state = world.session()
        memo_for(state).set_camp((3, 64, 0), shelter_tier=1)

        steps = drive(MineStone(count=1), ex, state)

        self.assertEqual([tuple(step["pos"]) for step in steps if step["op"] == "dig"], [natural])
        self.assertEqual(world.blocks[wall], "cobblestone")
        self.assertEqual(world.blocks[roof], "cobblestone")

    def test_two_remote_failures_switch_to_deep_stair_and_stop_at_quota(self):
        first, neighbor, second, spare = (6, 64, 0), (6, 64, 3), (0, 64, 10), (16, 64, 1)
        blocks = {(x, y, z): "terracotta" for x in range(-1, 11)
                  for y in range(54, 64) for z in range(-1, 2)}
        deep_stone, extra = (9, 55, 0), (9, 54, 0)
        blocks.update(dict.fromkeys((first, neighbor, second, spare, deep_stone, extra), "stone"))
        world = StoneWorld(blocks, failures={first: ReadTimeout(), second: ApiError("read_timeout")})
        ex, state = world.session()

        steps = drive(MineStone(count=1), ex, state)

        self.assertEqual([s["error_code"] for s in steps if "error_code" in s], ["timeout", "read_timeout"])
        self.assertEqual([op for op, _ in world.calls].count("stop"), 2)
        self.assertEqual(world.moves, [(first, 12.0), (second, 12.0)] + [
            ((i + 0.5, 64.0 - i, 0.5), 8.0) for i in range(1, 9)
        ])
        self.assertEqual(tuple(steps[-1]["pos"]), deep_stone)
        self.assertEqual(state.count("cobblestone"), 1)
        self.assertEqual(world.blocks[extra], "stone")
        self.assertEqual(world.stone_scans, [(0.5, 64.0, 0.5)] + [
            (i + 0.5, 64.0 - i, 0.5) for i in range(1, 9)
        ])

    def test_remote_cluster_survives_new_stance_and_skill_for_180_seconds(self):
        first, neighbor, outside = (6, 64, 0), (6, 63, 2), (8, 64, 2)
        # The tape preserves the error text but not the ReadTimeout exception cause.
        world = StoneWorld({first: "stone"}, failures={
            first: ApiError("network", "ReadTimeout: HTTPConnectionPool: Read timed out."),
            neighbor: ApiError("path_not_found"),
        })
        ex, state = world.session()
        now = 0.0
        memo = WorldResourceMemo(clock=lambda: now)
        with patch("mcagent.loop.starter_skills.memo_for", return_value=memo):
            skill = MineStone(count=1)
            self.assertFalse(skill.step(ex, state))
            self.assertEqual(skill.last["error_code"], "read_timeout")
            skill.abort()  # Safety may abort before the generator resumes.
            del world.blocks[first]
            world.blocks.update(dict.fromkeys((neighbor, outside), "stone"))
            world.st["pos"] = [-5.5, 64.0, 0.5]
            now = 179.0
            # A Manhattan distance of four is outside the first cluster.
            skill = MineStone(count=1)
            self.assertFalse(skill.step(ex, state))
            skill.abort()
            self.assertEqual(world.moves, [(first, 12.0), (outside, 12.0)])
            del world.blocks[outside]
            world.st["pos"] = [-5.5, 64.0, 0.5]
            with self.assertRaises(Replan):
                drive(MineStone(count=1), ex, state)
            self.assertEqual(world.moves, [(first, 12.0), (outside, 12.0)])
            now = 180.0
            with self.assertRaises(Replan):
                drive(MineStone(count=1), ex, state)
            self.assertEqual(world.moves[2:], [(neighbor, 12.0)])

    def test_successful_approach_resets_failure_streak(self):
        first, second, third, fourth = ((x, 64, 0) for x in (6, 10, 14, 18))
        world = StoneWorld(dict.fromkeys((first, second, third, fourth), "stone"),
                           failures=dict.fromkeys((first, third), ApiError("path_not_found")),
                           landings={second: (8.5, 64.0, 0.5), fourth: (16.5, 64.0, 0.5)})
        ex, state = world.session()

        drive(MineStone(count=2), ex, state)

        self.assertEqual(world.moves, [(p, 12.0) for p in (first, second, third, fourth)])
        self.assertEqual(state.count("cobblestone"), 2)

    def test_stone_scan_reused_until_candidates_are_exhausted(self):
        first, second, hidden = (1, 64, 0), (0, 64, 2), (2, 64, 0)
        blocks = dict.fromkeys((first, second, hidden), "stone")
        blocks.update(dict.fromkeys(((3, 64, 0), (2, 63, 0), (2, 65, 0), (2, 64, -1), (2, 64, 1)), "dirt"))
        world = StoneWorld(blocks)
        ex, state = world.session()

        drive(MineStone(count=3), ex, state)

        scans_and_digs = [(op, opts.get("pos")) for op, opts in world.calls
                          if op == "dig" or (op == "find_blocks" and "stone" in (opts["types"] or ()))]
        self.assertEqual(scans_and_digs, [("find_blocks", None), ("dig", list(first)), ("dig", list(second)),
                                         ("find_blocks", None), ("dig", list(hidden))])
        self.assertEqual(state.count("cobblestone"), 3)

    def test_stone_scan_refreshes_only_past_four_horizontal_blocks(self):
        first, second = (6, 64, 0), (8, 64, 1)
        for x, expected_scans in ((4.5, 1), (5.5, 2)):
            with self.subTest(x=x):
                world = StoneWorld(dict.fromkeys((first, second), "stone"),
                                   landings={first: (x, 64.0, 0.5)})
                ex, state = world.session()

                drive(MineStone(count=2), ex, state)

                self.assertEqual(len(world.stone_scans), expected_scans)
                self.assertEqual(state.count("cobblestone"), 2)

    def test_stair_timeout_does_not_continue_from_unreached_step(self):
        first_step = (1.5, 63.0, 0.5)
        blocks = {(1, 62, 0): "terracotta", (1, 63, 0): "terracotta",
                  (2, 61, 0): "terracotta", (2, 62, 0): "terracotta"}
        world = StoneWorld(blocks, failures={first_step: ApiError("timeout")})
        ex, state = world.session()

        with self.assertRaisesRegex(Replan, "附近未找到可安全挖掘"):
            drive(MineStone(count=1), ex, state)

        self.assertEqual(world.moves, [(first_step, 8.0)])
        self.assertEqual(world.blocks[(2, 62, 0)], "terracotta")

    def test_deep_stair_rejects_void_or_fluid_underfoot_and_gravity_or_fluid_above(self):
        for hazard, cell in (("air", (7, 56, 0)), ("flowing_water", (7, 56, 0)),
                             ("red_sand", (7, 60, 0)), ("lava", (7, 60, 0))):
            with self.subTest(hazard=hazard):
                # Isolate the original stair: no alternate dry-digdown floor on this ridge.
                blocks = {(x, y, 0): "calcite" for x in range(11) for y in range(54, 64)}
                blocks[cell] = hazard
                world = StoneWorld(blocks)
                ex, state = world.session()

                with self.assertRaisesRegex(Replan, "附近未找到可安全挖掘"):
                    drive(MineStone(count=1), ex, state)

                # The lava also borders step 6's head clearance, so it must stop one step earlier.
                first_unsafe_step = 6 if hazard == "lava" else 7
                self.assertEqual(world.moves, [
                    ((i + 0.5, 64.0 - i, 0.5), 8.0) for i in range(1, first_unsafe_step)
                ])
                self.assertEqual(world.blocks[(first_unsafe_step, 64 - first_unsafe_step, 0)], "calcite")
                self.assertEqual(world.blocks[(7, 57, 0)], "calcite")


def _no_climb_step(self, ex, state, cell):
    """寻路失败恢复替身：不发动作，直接报告没有可用的上阶逃生。"""
    if False:  # pragma: no cover - 只为保持生成器形态
        yield
    return False


class WoodFarMemoTests(unittest.TestCase):
    far = (120, 65, 0)

    def setUp(self):
        reset_world_memo()
        self.addCleanup(reset_world_memo)

    def test_far_untested_memo_log_skips_neighbor_and_canopy_probes(self):
        world = RichGridWorld(blocks={(0, 63, 0): "grass_block"})
        ex, state = world.session()
        memo = WorldResourceMemo()
        memo.ingest_find_blocks(
            {"blocks": [{"name": "oak_log", "pos": list(self.far), "dist": 120.0}]},
            dimension="overworld", origin=state.st,
        )
        self.assertEqual([e.status for e in memo.query("wood", include_unreachable=True)], ["untested"])

        with (patch("mcagent.loop.starter_skills.memo_for", return_value=memo),
              patch("mcagent.loop.starter_skills._wood_water_cells", wraps=_wood_water_cells) as water_cells):
            with self.assertRaisesRegex(EnvBlocked, "没有可砍的裸露原木"):
                drive(GatherWood(count=1), ex, state)

        water_cells.assert_not_called()
        self.assertEqual(ex.acts, [])


class WoodRouteGiveUpTests(unittest.TestCase):
    # Four logs inside the 32-block scan, each outside the failed cluster's cooldown box.
    positions = ((18, 65, 0), (-18, 65, 0), (0, 65, 18), (0, 65, -18))

    def setUp(self):
        reset_world_memo()
        self.addCleanup(reset_world_memo)

    def test_recovery_then_three_route_failures_give_up_before_remaining_candidates(self):
        blocks = {(0, 63, 0): "grass_block"}
        blocks.update(dict.fromkeys(self.positions, "oak_log"))
        world = RichGridWorld(blocks=blocks)
        ex, state = world.session()
        codes = ["path_not_found", "timeout", "path_not_found", "path_not_found"]
        calls = []

        def fail_move(*args, **kwargs):
            code = codes[len(calls)] if len(calls) < len(codes) else codes[-1]
            calls.append(code)
            err = Replan(f"模拟寻路失败: {code}")
            err.__cause__ = ApiError(code, f"模拟 {code}")
            raise err

        with (patch("mcagent.loop.starter_skills.move_or_fallback", side_effect=fail_move),
              patch.object(GatherWood, "_climb_path_failure_step", _no_climb_step)):
            with self.assertRaises(EnvBlocked) as blocked:
                drive(GatherWood(count=4), ex, state)

        self.assertEqual(calls, codes[:3])
        self.assertEqual(blocked.exception.missing_predicate, "reachable_log_route")
        self.assertEqual(blocked.exception.wake_on, "chunk_moved")
        self.assertIn("附近原木均无可达路线", str(blocked.exception))
