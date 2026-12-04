import math
import time
import unittest
from unittest.mock import patch

from mcagent.loop.policy import RulePlanner
from mcagent.runtime import Replan
from mcagent.skills.camp_base import ManageCampChest
from mcagent.skills.corpse_recovery import plan_corpse_recovery
from mcagent.skills.mine_return import record_mine_trail
from mcagent.skills.testing import GridWorld, drive
from mcagent.skills.voxel_cache import voxel_cache_for
from mcagent.skills.world_memo import memo_for


class CorpseWorld(GridWorld):
    def __init__(self, *, floor=(), drops=(), night=False):
        super().__init__(blocks={(x, y - 1, z): "stone" for x, y, z in floor})
        self.st.update(dimension="overworld", is_day=not night)
        self.drops = list(drops)
        self.armor = {}
        self.hostile_on_arrival = None

    def get_entities(self, radius=32, types=None):
        return {"entities": [
            {"id": entity_id, "type": "item", "name": "item", "pos": pos, "item": f"{item}x1"}
            for entity_id, item, pos in self.drops if math.dist(pos, self.st["pos"]) <= radius
        ] if not types or "item" in types else []}

    def move_to(self, x=None, z=None, y=None, entity_id=None, rng=1, pos=None, timeout=None, *, stop_on=None):
        if entity_id is not None:
            _, _, pos = next(drop for drop in self.drops if drop[0] == entity_id)
        receipt = super().move_to(pos=pos, rng=rng, timeout=timeout, stop_on=stop_on)
        self.calls[-1][1]["rng"] = rng
        for drop in self.drops[:]:
            if math.dist(drop[2], pos) <= 0.6:
                self.items[drop[1]] = self.items.get(drop[1], 0) + 1
                self.drops.remove(drop)
        if self.hostile_on_arrival == tuple(pos):
            self.st["nearest_hostile"] = {"id": 30, "name": "zombie", "dist": 4.0, "pos": [pos[0] + 4, pos[1], pos[2]]}
        return receipt

    def inventory(self, timeout=10):
        return {**super().inventory(timeout), "armor": self.armor.copy()}

    def equip(self, item, slot="hand", *, stop_on=None):
        result = super().equip(item, slot, stop_on=stop_on)
        if slot in ("head", "torso", "legs", "feet"):
            self.items[item] -= 1
            self.armor[slot] = {"name": item, "count": 1}
        return result


def record_loss(state, pos, *, age=30, cause="", dimension="overworld"):
    memo_for(state).record_death(pos, now=time.monotonic() - age, cause=cause, dimension=dimension,
                                 lost_items={"iron_pickaxe": 1, "iron_chestplate": 1})


def recovery_chosen(state, *, target=None):
    return RulePlanner(min_verified="offline", target_goal=target).choose(state)


class CorpseRecoveryTests(unittest.TestCase):
    def assert_recovers(self, decision):
        self.assertEqual(decision.skill.name, "manage_camp_chest")
        self.assertEqual(decision.skill.args, {"mode": "recover_corpse"})

    def assert_skips(self, decision):
        self.assertFalse(decision.skill and decision.skill.name == "manage_camp_chest"
                         and decision.skill.args["mode"] == "recover_corpse")

    def assert_recovery_deferred(self, state, failed_at, duration):
        with patch("mcagent.skills.corpse_recovery.monotonic") as now:
            for elapsed, allowed in ((0, False), (duration - 0.1, False), (duration, True)):
                with self.subTest(elapsed=elapsed):
                    now.return_value = failed_at + elapsed
                    self.assertEqual(plan_corpse_recovery(state, state.snapshot()) is not None, allowed)

    def test_empty_respawn_prioritizes_recovery_even_with_focused_goal(self):
        _, state = CorpseWorld().session()
        record_loss(state, (60, 64, 0))
        self.assert_recovers(recovery_chosen(state))
        self.assert_recovers(recovery_chosen(state, target="shiny_gear"))

    def test_range_cause_dimension_and_arrival_budget(self):
        for x, age, cause, dim, allowed in (
            (150, 30, "", "overworld", True), (200, 30, "", "overworld", False),
            (50, 30, "lava", "overworld", False), (50, 30, "fell out of the world", "overworld", False),
            (50, 30, "bot burned to death", "overworld", False),
            (50, 30, "", "the_nether", False), (80, 230, "", "overworld", False),
        ):
            with self.subTest(x=x, age=age, cause=cause, dim=dim):
                _, state = CorpseWorld().session()
                record_loss(state, (x, 64, 0), age=age, cause=cause, dimension=dim)
                (self.assert_recovers if allowed else self.assert_skips)(recovery_chosen(state))

    def test_night_near_only_and_active_threat_blocks_dispatch(self):
        for x, hostile, allowed in ((30, None, True), (60, None, False), (30, {"name": "zombie", "dist": 6}, False)):
            with self.subTest(x=x, hostile=hostile):
                world = CorpseWorld(night=True)
                world.st["nearest_hostile"] = hostile
                _, state = world.session()
                state._record_death()
                record_loss(state, (x, 64, 0))
                (self.assert_recovers if allowed else self.assert_skips)(recovery_chosen(state))

    def test_water_at_death_blocks_night_dispatch_even_with_dry_neighbor(self):
        death = (-5, 64, -2)
        for pos, name in ((death, "water"), ((-5, 63, -2), "minecraft:flowing_water")):
            with self.subTest(pos=pos, name=name):
                world = CorpseWorld(floor=[(-4, 64, -2)], night=True)
                world.blocks[pos] = name
                _, state = world.session()
                record_loss(state, death)
                voxel_cache_for(state).get_block(world, pos)
                self.assertIsNone(plan_corpse_recovery(state, state.snapshot()))
                self.assert_skips(recovery_chosen(state))
                self.assertIsNotNone(memo_for(state).get_last_death())

    def test_daytime_water_recovery_requires_dry_bank_and_does_not_step_into_water(self):
        death = (5, 64, 0)
        for bank_x in (4, 3, None):
            with self.subTest(bank_x=bank_x):
                bank = (bank_x + 0.5, 64, 0.5) if bank_x is not None else None
                drops = [(1, "iron_pickaxe", bank)] if bank else []
                world = CorpseWorld(floor=[(bank_x, 64, 0)] if bank else (),
                                    drops=[*drops, (2, "diamond_sword", (5.5, 64, 0.5))])
                world.blocks[death] = "water"
                ex, state = world.session()
                record_loss(state, death)
                if bank:
                    steps = drive(ManageCampChest(mode="recover_corpse"), ex, state)
                    self.assertEqual(steps[-1]["result"]["recovered"], ["iron_pickaxe"])
                    self.assertEqual([tuple(args["pos"]) for op, args in world.calls if op == "move_to"], [bank])
                else:
                    self.assertIsNone(plan_corpse_recovery(state, state.snapshot(), client=world))
                    with self.assertRaises(Replan):
                        drive(ManageCampChest(mode="recover_corpse"), ex, state)
                    self.assertFalse(any(op == "move_to" for op, _ in world.calls))

    def test_nondry_surface_death_falls_back_to_dry_ground_and_collects_nearby_drop(self):
        death = (6, 64, 0)
        drop = (5.5, 64, 1.5)
        world = CorpseWorld(floor=[*((x, 64, 0) for x in range(6)), (5, 64, 1)],
                            drops=[(1, "iron_pickaxe", drop)])
        world.blocks[death] = "oak_leaves"
        ex, state = world.session()
        record_loss(state, death)

        steps = drive(ManageCampChest(mode="recover_corpse"), ex, state)

        moves = [(tuple(args["pos"]), args["rng"]) for op, args in world.calls if op == "move_to"]
        landing, rng = moves[0]
        self.assertEqual(rng, 2)
        self.assertLessEqual(math.dist(landing, (6.5, 64, 0.5)), 2)
        self.assertNotEqual(landing, (6.5, 64, 0.5))
        self.assertEqual(moves[-1][0], drop)
        self.assertEqual(steps[-1]["result"]["recovered"], ["iron_pickaxe"])

    def test_blocked_route_defers_this_death_but_not_a_new_death(self):
        # No dry intermediate stance to a known dry destination beyond the short-hop range.
        world = CorpseWorld(floor=[(24, 64, 0)])
        ex, state = world.session()
        record_loss(state, (24, 64, 0))
        memo = memo_for(state)
        failed_at = time.monotonic()
        with patch("mcagent.skills.corpse_recovery.monotonic", return_value=failed_at):
            with self.assertRaisesRegex(Replan, "无已观察到的安全短跳落点"):
                drive(ManageCampChest(mode="recover_corpse"), ex, state)
        self.assert_recovery_deferred(state, failed_at, 60)
        self.assert_skips(recovery_chosen(state))
        memo.record_death((24, 64, 0), now=failed_at + 5, lost_items={"iron_pickaxe": 1})
        with patch("mcagent.skills.corpse_recovery.monotonic", return_value=failed_at + 5):
            self.assertIsNotNone(plan_corpse_recovery(state, state.snapshot()))

    def test_blocked_mine_route_stops_after_three_attempts_before_death_expires(self):
        route = ((0, 64, 0), (1, 63, 0))
        world = CorpseWorld(floor=route)
        world.blocks[route[-1]] = "stone"
        ex, state = world.session()
        memo = memo_for(state)
        failed_at = time.monotonic()
        memo.record_death(route[-1], now=failed_at - 30, mine_route=route, lost_items={"iron_pickaxe": 1})
        with patch("mcagent.skills.corpse_recovery.monotonic") as now:
            for elapsed in (0, 60, 120):
                now.return_value = failed_at + elapsed
                self.assertIsNotNone(plan_corpse_recovery(state, state.snapshot()))
                with self.assertRaisesRegex(Replan, "旧矿道有阻塞"):
                    drive(ManageCampChest(mode="recover_corpse"), ex, state)
                now.return_value += 59.9
                self.assertIsNone(plan_corpse_recovery(state, state.snapshot()))
            now.return_value = failed_at + 180
            self.assertIsNone(plan_corpse_recovery(state, state.snapshot()))
            memo.record_death(route[-1], now=now.return_value, mine_route=route, lost_items={"iron_pickaxe": 1})
            self.assertIsNotNone(plan_corpse_recovery(state, state.snapshot()))

    def test_deep_death_requires_route_and_walks_recorded_steps(self):
        # Turn before heading down: this death cannot be reached using a straight shaft guess.
        route = [(1, 64, 1), (1, 63, 2), *((i, 64 - i, 2) for i in range(2, 105))]
        drop = (104.5, -40, 2.5)
        world = CorpseWorld(floor=[(0, 64, 0), *route], drops=[(1, "iron_pickaxe", drop)])
        ex, state = world.session()
        record_loss(state, drop)
        self.assert_skips(recovery_chosen(state))
        memo_for(state).set_mine_shaft(route[0], lowest_y=-40, lowest_pos=route[-1], heading=(1, 0), route=route)
        skill = recovery_chosen(state).skill
        self.assertEqual(skill.args, {"mode": "recover_corpse"})
        steps = drive(skill, ex, state)
        positions = [tuple(args["pos"]) for name, args in world.calls if name == "move_to"]
        self.assertEqual(positions[0], (1.5, 64, 1.5))
        self.assertIn((1.5, 63, 2.5), positions)
        self.assertEqual(steps[-1]["result"]["recovered"], ["iron_pickaxe"])
        self.assertEqual(skill.verify_done(state), "")

    def test_live_mine_route_can_be_saved_at_death_not_reused_as_live_work(self):
        from mcagent.skills.mine_return import death_mine_route, recorded_mine_waypoints

        _, state = CorpseWorld().session()
        route = [(i + 0.5, 64 - i, 0.5) for i in range(12)]
        record_mine_trail(state, route, scope=state.world_scope(), dry_descent=True, surface_entry=True)
        state._record_death()
        self.assertEqual(death_mine_route(state, route[-1], "overworld"), tuple((i, 64 - i, 0) for i in range(12)))
        self.assertEqual(list(recorded_mine_waypoints(state)), [])

    def test_prioritizes_gear_equips_armor_before_next_pickup_and_reports_gains(self):
        world = CorpseWorld(floor=[(x, 64, 0) for x in range(13)], drops=[
            (1, "dirt", (7.5, 64, 0.5)), (2, "iron_chestplate", (8.5, 64, 0.5)),
            (3, "iron_pickaxe", (10.5, 64, 0.5)), (4, "diamond_sword", (12.5, 64, 0.5)),
        ])
        ex, state = world.session()
        record_loss(state, (5, 64, 0))
        steps = drive(ManageCampChest(mode="recover_corpse"), ex, state)
        pickup = [(name, tuple(args["pos"]) if name == "move_to" else (args["item"], args["slot"]))
                  for name, args in world.calls if name in ("move_to", "equip")]
        armor = pickup.index(("equip", ("iron_chestplate", "torso")))
        self.assertEqual(pickup[armor - 1], ("move_to", (8.5, 64, 0.5)))
        self.assertLess(armor, pickup.index(("move_to", (10.5, 64, 0.5))))
        self.assertLess(pickup.index(("equip", ("diamond_sword", "hand"))), pickup.index(("move_to", (7.5, 64, 0.5))))
        self.assertIn(("equip", ("iron_pickaxe", "hand")), pickup)
        self.assertEqual(steps[-1]["op"], "corpse_recovery")
        self.assertCountEqual(steps[-1]["result"]["recovered"], ["iron_chestplate", "iron_pickaxe", "diamond_sword", "dirt"])
        self.assertEqual(world.armor["torso"]["name"], "iron_chestplate")

    def test_threat_on_arrival_prevents_pickup(self):
        world = CorpseWorld(floor=[(x, 64, 0) for x in range(9)],
                            drops=[(1, "iron_pickaxe", (8.5, 64, 0.5))])
        world.hostile_on_arrival = (5.5, 64, 0.5)
        ex, state = world.session()
        record_loss(state, (5, 64, 0))
        failed_at = time.monotonic()
        with patch("mcagent.skills.corpse_recovery.monotonic", return_value=failed_at):
            with self.assertRaisesRegex(Replan, "回收装备途中遇近敌"):
                drive(ManageCampChest(mode="recover_corpse"), ex, state)
        self.assertEqual(state.count("iron_pickaxe"), 0)
        self.assertEqual(state.pos, [0.5, 64.0, 0.5])
        self.assertNotIn((8.5, 64, 0.5), [tuple(args["pos"]) for name, args in world.calls if name == "move_to"])
        self.assertIsNotNone(memo_for(state).get_last_death())
        world.st.pop("nearest_hostile")
        state.set_status(world.status())
        self.assert_recovery_deferred(state, failed_at, 30)
        self.assert_skips(recovery_chosen(state))
