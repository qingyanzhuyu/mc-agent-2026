"""Offline regressions for a daytime respawn bed, separate from scoring sleep."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import math
import time
import unittest
from unittest.mock import patch

from mcagent.client import ApiError
from mcagent.loop.bed_dispatch import _MAX_SLEEP_WAIT_S, choose_sleep_priority
from mcagent.loop.goals import GOAL_MAP
from mcagent.loop.policy import CampaignPlanner, RulePlanner
from mcagent.runtime import EnvBlocked, Replan, SafetyMonitor
from mcagent.skills import make
from mcagent.skills.base import failure
from mcagent.skills.field import LocalMoveMiss
from mcagent.skills.nav import NavRouteBlocked, move_segmented
from mcagent.skills.spawn_bed import BindSpawnBed
from mcagent.skills.survival_camp import _bed_head, known_bed_for_sleep
from mcagent.skills.testing import drive
from mcagent.skills.voxel_cache import voxel_cache_for
from mcagent.skills.world_memo import memo_for
from tests.test_sprint1_survival_food import FoodWorld


BIND = "bind_spawn_bed"
BED = "white_bed"
WORKPOINT = (0, 64, 0)
DAY_CLICK = {"slept": False, "interacted": True, "daytime": True}
RECIPE = {"white_wool": 3, "oak_planks": 3, "crafting_table": 1}
FACING = {(1, 0): "east", (-1, 0): "west", (0, 1): "south", (0, -1): "north"}


class SpawnBedWorld(FoodWorld):
    """A single native placement creates two oriented blocks; one dig drops one bed."""

    def __init__(self, *, click_receipt=None, inventory_size=None, **kwargs):
        super().__init__(is_sleeping=False, **kwargs)
        self.click_receipt = DAY_CLICK if click_receipt is None else click_receipt
        self.inventory_size = inventory_size

    def inventory(self, timeout=10):
        self.calls.append(("inventory", {BED: self.items.get(BED, 0)}))
        inventory = super().inventory(timeout)
        if self.inventory_size is not None:
            inventory["empty_slots"] = max(0, self.inventory_size - len(inventory["items"]))
        return inventory

    def get_block(self, pos):
        result = super().get_block(pos)
        self.calls.append(("get_block", {"pos": tuple(pos), "name": result["name"]}))
        return result

    def install_bed(self, foot, head):
        facing = FACING[head[0] - foot[0], head[2] - foot[2]]
        for cell, part in ((foot, "foot"), (head, "head")):
            self.blocks[cell] = BED
            self.block_props[cell] = {"part": part, "facing": facing, "occupied": False}

    def craft(self, item, count=1, *, stop_on=None):
        if item != BED:
            return super().craft(item, count, stop_on=stop_on)
        self.calls.append(("craft", {"item": item, "count": count}))
        assert "crafting_table" in self.blocks.values()
        for ingredient in ("white_wool", "oak_planks"):
            assert self.items.get(ingredient, 0) >= 3 * count
            self.items[ingredient] -= 3 * count
        self.items[BED] = self.items.get(BED, 0) + count
        return {"crafted": BED, "count": count, "gained": count}

    def place(self, item, pos=None, *, stop_on=None):
        if item != BED:
            return super().place(item, pos, stop_on=stop_on)
        foot = tuple(pos)
        head = _bed_head(self.status(), foot)
        if head is None or any(self.blocks.get(cell, "air") != "air" for cell in (foot, head)):
            raise ApiError("cannot_place", "native bed does not fit")
        receipt = super().place(item, pos, stop_on=stop_on)
        self.install_bed(foot, head)
        return receipt

    def dig(self, pos, collect=True, *, tool=None, stop_on=None):
        cell = tuple(pos)
        if self.blocks.get(cell) != BED:
            return super().dig(pos, collect, stop_on=stop_on)
        props = self.block_props[cell]
        dx, dz = next(delta for delta, facing in FACING.items() if facing == props["facing"])
        sign = 1 if props["part"] == "foot" else -1
        other = (cell[0] + sign * dx, cell[1], cell[2] + sign * dz)
        receipt = super().dig(pos, collect, stop_on=stop_on)
        self.blocks.pop(other, None)
        self.block_props.pop(other, None)
        return {**receipt, "gained": {BED: 1} if collect else {}}

    def interact(self, pos=None, entity_id=None, item=None, *, stop_on=None):
        assert self.st["dimension"] == "overworld"
        assert self.blocks.get(tuple(pos)) == BED
        self.calls.append(("interact", {"pos": tuple(pos)}))
        if self.click_receipt.get("slept") is True:
            self.st["is_sleeping"] = True
        return dict(self.click_receipt)


class SleepingBedWorld(SpawnBedWorld):
    def __init__(self):
        # The sleeping pose can report a foot position just outside the occupied head cell.
        super().__init__(pos=(0.5, 64, -0.6), is_day=False, time_of_day=15000)
        self.foot, self.head = (-1, 64, 0), (0, 64, 0)
        self.install_bed(self.foot, self.head)
        self.block_props[self.head]["occupied"] = True
        self.st["is_sleeping"] = True

    def interact(self, pos=None, entity_id=None, item=None, *, stop_on=None):
        if tuple(pos) != self.head or not self.st["is_sleeping"]:
            raise AssertionError("wake must click the occupied bed while still asleep")
        self.calls.append(("interact", {"pos": tuple(pos)}))
        self.block_props[self.head]["occupied"] = False
        self.st.update(is_sleeping=False, pos=[0.5, 64.0, -0.5])
        return {"woke": True}

    def move_to(self, *args, **kwargs):
        if self.st["is_sleeping"]:
            raise AssertionError("cannot move while asleep")
        return super().move_to(*args, **kwargs)


class SleepSafetyTests(unittest.TestCase):
    @staticmethod
    def hostile(name, dx, *, entity_id=10):
        return {"id": entity_id, "type": "hostile", "name": name,
                "pos": [0.5 + dx, 64, -0.6], "health": 20}

    def test_sleep_timeout_wakes_once_and_defers_sleep_until_next_night(self):
        for naturally_wakes in (False, True):
            with self.subTest(naturally_wakes=naturally_wakes):
                now = 0.0
                world = SleepingBedWorld()
                world.items.update(white_bed=1, bread=1)
                world.st.update(food=8, armor_points=6)
                ex, state = world.session()
                rules = RulePlanner(clock=lambda: now, station_client=world)
                rules._sleep_wait.observe_step(state, {"op": "interact", "result": {"slept": True}})
                self.assertEqual(rules.choose(state).reason, "已入睡，等服务端唤醒")

                now = _MAX_SLEEP_WAIT_S
                decision = rules.choose(state)
                self.assertIsNotNone(decision.skill, decision.reason)
                scan = world.find_blocks

                def scan_bed(**kwargs):
                    result = scan(**kwargs)
                    if naturally_wakes:
                        world.st["is_sleeping"] = False
                    return result

                with patch.object(world, "find_blocks", side_effect=scan_bed):
                    drive(decision.skill, ex, state)
                self.assertEqual(ex.acts, [] if naturally_wakes else ["interact"])
                self.assertFalse(state.st["is_sleeping"])
                state.refresh_inventory(world)
                self.assertEqual(rules.choose(state).skill.name, "eat_food")
                self.assertIsNone(choose_sleep_priority(rules, state, state.snapshot()))
                self.assertFalse(make("sleep_in_bed", {"repeat": True}).can_start(state))
                self.assertTrue(BindSpawnBed.blocked(state))

                world.st.update(is_day=True, time_of_day=1000)
                state.set_status(world.status())
                rules.choose(state)
                world.st.update(is_day=False, time_of_day=15000)
                state.set_status(world.status())
                self.assertEqual(choose_sleep_priority(rules, state, state.snapshot()).skill.name, "sleep_in_bed")
                self.assertFalse(BindSpawnBed.blocked(state))

    def test_sleep_timeout_uses_confirmed_bed_outside_two_block_scan(self):
        for clicked_part in ("head", "foot"):
            with self.subTest(clicked_part=clicked_part):
                now = 0.0
                world = SleepingBedWorld()
                world.head = (-1, 64, 0) if clicked_part == "foot" else (0, 64, 0)
                world.foot = (0, 64, 0) if clicked_part == "foot" else (-1, 64, 0)
                clicked = getattr(world, clicked_part)
                world.install_bed(world.foot, world.head)
                world.block_props[world.head]["occupied"] = True
                world.st.update(pos=[3.5, 64, 0.5], food=8)
                world.items["bread"] = 1
                ex, state = world.session()
                rules = RulePlanner(clock=lambda: now, station_client=world)
                rules._sleep_wait.observe_step(state, {"op": "interact", "pos": list(clicked),
                                                       "result": {"slept": True}})
                self.assertIsNone(rules.choose(state).skill)
                now = _MAX_SLEEP_WAIT_S
                decision = rules.choose(state)
                self.assertIsNotNone(decision.skill, decision.reason)

                def wake(pos=None, *args, **kwargs):
                    self.assertEqual(tuple(pos), clicked)
                    return SleepingBedWorld.interact(world, world.head, *args, **kwargs)

                with patch.object(world, "interact", side_effect=wake):
                    drive(decision.skill, ex, state)
                self.assertEqual(ex.acts, ["interact"])
                self.assertFalse(state.st["is_sleeping"])
                self.assertEqual(rules.choose(state).skill.name, "eat_food")

    def test_sleep_timeout_does_not_click_another_bed_or_resume_while_sleep_event_is_live(self):
        now = 0.0
        world = SleepingBedWorld()
        world.st["food"] = 8
        world.items["bread"] = 1
        ex, state = world.session()
        rules = RulePlanner(clock=lambda: now, station_client=world)
        state.drain(world)
        with patch.object(world, "events", return_value={"events": [{"type": "sleep", "seq": 1}], "last_seq": 1}):
            state.drain(world)
        rules._sleep_wait.observe_step(state, {"op": "interact", "pos": [3, 64, 0],
                                               "result": {"slept": True}})
        self.assertIsNone(rules.choose(state).skill)
        now = _MAX_SLEEP_WAIT_S
        decision = rules.choose(state)
        self.assertIsNotNone(decision.skill, decision.reason)
        drive(decision.skill, ex, state)
        self.assertEqual(ex.acts, [])
        self.assertIsNone(rules.choose(state).skill)

        with patch.object(world, "events", return_value={"events": [{"type": "wake", "seq": 2}], "last_seq": 2}):
            state.drain(world)
        self.assertEqual(rules.choose(state).skill.name, "eat_food")

    def test_approaching_creeper_wakes_and_moves_before_damage(self):
        world = SleepingBedWorld()
        ex, state = world.session()
        memo = memo_for(state)
        memo.set_respawn_bed(world.head, world.foot, BED)
        bound = memo.get_respawn_bed()
        monitor = SafetyMonitor(world, state, ex)

        world.st["nearest_hostile"] = {"id": 11, "name": "zombie", "dist": 7}
        zombie = self.hostile("zombie", -7, entity_id=11)
        world.entities = [zombie, self.hostile("creeper", 11)]
        monitor.tick(force_status=True)
        self.assertTrue(world.st["is_sleeping"])
        self.assertNotIn("stop", [op for op, _ in world.calls])

        world.entities = [zombie, self.hostile("creeper", 8)]
        monitor.tick(force_status=True)
        self.assertFalse(state.snapshot()["is_sleeping"])
        actions = [op for op, _ in world.calls if op in ("stop", "interact", "move_to")]
        self.assertEqual(actions, ["stop", "interact", "move_to"])
        self.assertLess(world.st["pos"][0], 0.5)
        self.assertIsNone(state.get_recent_hurt())
        self.assertEqual(memo.get_respawn_bed(), bound)

    def test_skeleton_at_six_blocks_wakes_but_a_natural_wake_is_not_clicked(self):
        for naturally_wakes in (False, True):
            with self.subTest(naturally_wakes=naturally_wakes):
                world = SleepingBedWorld()
                world.entities = [self.hostile("skeleton", 6)]
                ex, state = world.session()
                original_stop = world.stop

                def stop():
                    if naturally_wakes:
                        world.st["is_sleeping"] = False
                    return original_stop()

                with patch.object(world, "stop", side_effect=stop):
                    SafetyMonitor(world, state, ex).tick(force_status=True)
                self.assertFalse(world.st["is_sleeping"])
                self.assertEqual("interact" in ex.acts, not naturally_wakes)

    def test_close_zombie_does_not_dispatch_ordinary_escape_until_awake(self):
        world = SleepingBedWorld()
        world.entities = [self.hostile("zombie", 5.97)]
        world.st["nearest_hostile"] = {"id": 10, "name": "zombie", "dist": 5.97}
        _, state = world.session()
        planner = RulePlanner(station_client=world)

        decision = planner.choose(state)
        self.assertIsNone(decision.skill, decision.reason)

        world.st["is_sleeping"] = False
        state.set_status(world.status())
        decision = planner.choose(state)
        self.assertTrue(decision.safety_escape, decision.reason)
        self.assertEqual(decision.skill.name, "emergency_escape")

    def test_wake_timeout_retries_and_retreats_in_the_same_emergency(self):
        world = SleepingBedWorld()
        world.entities = [self.hostile("zombie", 5.97)]
        world.st["nearest_hostile"] = {"id": 10, "name": "zombie", "dist": 5.97}
        ex, state = world.session()
        original_interact = world.interact
        attempts = 0

        def interact(*args, **kwargs):
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                world.calls.append(("interact", {"pos": tuple(args[0])}))
                raise ApiError("cannot_sleep", "server did not let the bot leave the bed within 2 s")
            return original_interact(*args, **kwargs)

        with patch.object(world, "interact", side_effect=interact):
            SafetyMonitor(world, state, ex).tick(force_status=True)

        actions = [op for op, _ in world.calls if op in ("stop", "interact", "move_to")]
        self.assertEqual(actions, ["stop", "interact", "interact", "move_to"])
        self.assertFalse(state.snapshot()["is_sleeping"])
        self.assertLess(world.st["pos"][0], 0.5)

    def test_wake_timeout_after_leaving_bed_retreats_without_clicking_again(self):
        from mcagent.skills.sleep_safety import wake_and_retreat

        world = SleepingBedWorld()
        ex, state = world.session()
        original_interact = world.interact
        sleeper = tuple(world.st["pos"])
        scope = state.world_scope(), state.connection_epoch

        def interact(*args, **kwargs):
            original_interact(*args, **kwargs)
            raise ApiError("cannot_sleep", "wake confirmation timed out")

        with patch.object(world, "interact", side_effect=interact):
            drive(wake_and_retreat(ex, state, sleeper, scope, world.head, (6.47, 64, -0.6)), ex)

        self.assertEqual(ex.acts, ["interact", "move_to"])
        self.assertFalse(state.snapshot()["is_sleeping"])
        self.assertLess(world.st["pos"][0], 0.5)

    def test_two_wake_timeouts_leave_the_next_monitor_tick_eligible(self):
        world = SleepingBedWorld()
        world.entities = [self.hostile("zombie", 5.97)]
        ex, state = world.session()
        monitor = SafetyMonitor(world, state, ex)

        with patch("mcagent.runtime.time.monotonic", return_value=100.0):
            with patch.object(world, "interact", side_effect=ApiError("cannot_sleep")) as interact:
                monitor.tick(force_status=True)
                self.assertEqual(interact.call_count, 2)
                self.assertTrue(state.snapshot()["is_sleeping"])
                self.assertNotIn("move_to", ex.acts)
            monitor.tick(force_status=True)

        self.assertFalse(state.snapshot()["is_sleeping"])
        self.assertIn("move_to", ex.acts)


class SpawnBedTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict("mcagent.skills.base._COOLDOWN", clear=True))

    def test_blocked_station_or_camp_bed_does_not_admit_sleep_or_bind_without_materials(self):
        for camp_bed in (False, True):
            with self.subTest(camp_bed=camp_bed):
                world = SpawnBedWorld(is_day=False, time_of_day=15000, armor_points=6)
                _, state = world.session()
                memo = memo_for(state)
                foot = (2, 64, 0)
                if camp_bed:
                    memo.set_camp(WORKPOINT, bed=foot)
                else:
                    memo.record_station(BED, foot)
                rules = RulePlanner()
                self.assertIsNotNone(choose_sleep_priority(rules, state, state.snapshot()))
                self.assertEqual(BindSpawnBed.blocked(state), "")

                memo.mark_unreachable(foot, category="station", error_code="cannot_sleep")

                self.assertFalse(known_bed_for_sleep(state))
                self.assertIsNone(choose_sleep_priority(rules, state, state.snapshot()))
                self.assertTrue(BindSpawnBed.blocked(state))

    def test_sleep_ignores_distant_or_other_dimension_beds(self):
        for pos, dimension in (((49, 64, 0), "overworld"), ((2, 64, 0), "the_nether")):
            with self.subTest(pos=pos, dimension=dimension):
                _, state = SpawnBedWorld(dimension=dimension).session()
                memo_for(state).set_camp(WORKPOINT, bed=pos)
                self.assertFalse(known_bed_for_sleep(state))

    def test_missing_camp_bed_cools_bind_and_is_removed_from_both_ledgers(self):
        world = SpawnBedWorld()
        ex, state = world.session()
        memo = memo_for(state)
        foot = (2, 64, 0)
        memo.set_camp(WORKPOINT, bed=foot)
        self.assertEqual(BindSpawnBed.blocked(state), "")

        with self.assertRaises(EnvBlocked) as denied:
            drive(make(BIND, {}), ex, state)

        self.assertEqual(denied.exception.wake_on, "cooldown")
        self.assertGreater(denied.exception.retry_after_s, 0)
        self.assertIsNone(memo.get_camp()["bed"])
        self.assertNotIn(foot, memo.stations("bed"))
        self.assertFalse(known_bed_for_sleep(state))
        self.assertTrue(BindSpawnBed.blocked(state))
        self.assertEqual(ex.acts, [])

    def test_unloaded_bed_is_temporarily_blocked_without_removing_the_record(self):
        world = SpawnBedWorld()
        ex, state = world.session()
        memo = memo_for(state)
        foot = (2, 64, 0)
        memo.record_station(BED, foot)
        get_block = world.get_block

        def observe(pos):
            if tuple(pos) == foot:
                raise ApiError("not_loaded", "chunks loading")
            return get_block(pos)

        with patch.object(world, "get_block", side_effect=observe):
            with self.assertRaises(EnvBlocked):
                drive(make(BIND, {}), ex, state)

        self.assertIn(foot, memo.stations("bed"))
        self.assertFalse(known_bed_for_sleep(state))
        self.assertTrue(BindSpawnBed.blocked(state))

    def test_sleep_discovery_of_missing_bed_stops_both_skills_from_retrying(self):
        for foot, tick in (((2, 64, 0), 15000), ((8, 64, 0), 12400)):
            with self.subTest(tick=tick):
                world = SpawnBedWorld(is_day=tick < 12542, time_of_day=tick, armor_points=6)
                ex, state = world.session()
                memo = memo_for(state)
                memo.set_camp(foot, bed=foot)
                rules = RulePlanner()
                sleep = choose_sleep_priority(rules, state, state.snapshot())
                self.assertIsNotNone(sleep)

                with self.assertRaises(Replan):
                    drive(sleep.skill, ex, state)

                self.assertIsNone(choose_sleep_priority(rules, state, state.snapshot()))
                self.assertTrue(BindSpawnBed.blocked(state))
                self.assertEqual(ex.acts, [])

    def checkpoint(self, memo):
        path = Path(self.enterContext(TemporaryDirectory())) / "checkpoint.json"
        memo.save_checkpoint(path)
        return path

    def assert_bound(self, world, state, *, since):
        record = memo_for(state).get_respawn_bed()
        self.assertIsNotNone(record)
        head, foot = record["pos"], record["foot"]
        self.assertIsInstance(head, tuple)
        self.assertIsInstance(foot, tuple)
        self.assertEqual((record["bed"], record["dimension"]), (BED, "overworld"))
        self.assertLessEqual(since, record["bound_at"])
        self.assertLessEqual(record["bound_at"], time.time())
        self.assertEqual(world.blocks[head], BED)
        self.assertEqual(world.blocks[foot], BED)
        self.assertEqual(world.block_props[head]["part"], "head")
        self.assertEqual(world.block_props[foot]["part"], "foot")
        self.assertEqual([args["pos"] for op, args in world.calls if op == "place" and args["item"] == BED],
                         [list(foot)])
        clicked = [args["pos"] for op, args in world.calls if op == "interact"]
        self.assertEqual(len(clicked), 1)
        self.assertIn(clicked[0], (foot, head))
        self.assertFalse(state.snapshot()["is_sleeping"])
        return head, foot

    def test_daytime_crafts_and_binds_before_campaign_mines(self):
        world = SpawnBedWorld(items={**RECIPE, "stone_pickaxe": 1, "oak_log": 12, "cooked_beef": 6})
        ex, state = world.session()
        memo_for(state).set_mine_shaft(WORKPOINT)
        planner = CampaignPlanner(strategy="rule", ledger=(replace(GOAL_MAP["mine_stone"], prereq_goals=()),))

        choice = planner.select(state, [])
        self.assertIsNotNone(choice.skill, choice.reason)
        self.assertEqual((choice.skill.name, choice.skill.args), (BIND, {}))
        self.assertIsNone(choice.goal_work_for)
        started = int(time.time())
        drive(choice.skill, ex, state)

        self.assert_bound(world, state, since=started)
        self.assertEqual([(args["item"], args["count"]) for op, args in world.calls if op == "craft"], [(BED, 1)])
        self.assertEqual([state.count(item) for item in ("white_wool", "oak_planks", BED)], [0, 0, 0])
        resumed = planner.select(state, [])
        self.assertIsNotNone(resumed.skill, resumed.reason)
        self.assertEqual(resumed.skill.name, "mine_stone")

    def test_binds_existing_raised_bed_from_lower_safe_stance(self):
        foot, head = (4, 71, 0), (5, 71, 0)
        for support, landing, clicked in (
            ("moss_block", (3, 70, 0), foot),
            ("stone", (5, 70, 1), head),
        ):
            with self.subTest(clicked=clicked):
                world = SpawnBedWorld(pos=(0.5, 70, 0.5), blocks={
                    (0, 69, 0): "stone",
                    (4, 70, 0): "stone",
                    (5, 70, 0): "stone",
                    (landing[0], 69, landing[2]): support,
                })
                world.install_bed(foot, head)
                ex, state = world.session()
                memo = memo_for(state)
                memo.record_station(BED, foot)

                drive(make(BIND, {}), ex, state)

                self.assertEqual(ex.acts, ["move_to", "interact"])
                self.assertEqual(tuple(world.st["pos"]), (landing[0] + 0.5, 70, landing[2] + 0.5))
                self.assertEqual([args["pos"] for op, args in world.calls if op == "interact"], [clicked])
                record = memo.get_respawn_bed()
                self.assertEqual((record["foot"], record["pos"]), (foot, head))

    def test_lower_stance_does_not_allow_water_next_to_raised_bed(self):
        foot, head = (4, 71, 0), (5, 71, 0)
        world = SpawnBedWorld(pos=(0.5, 70, 0.5), blocks={
            (0, 69, 0): "stone", (4, 70, 0): "stone", (5, 70, 0): "stone",
            (3, 69, 0): "stone", (3, 70, 0): "water",
        })
        world.install_bed(foot, head)
        ex, state = world.session()
        memo = memo_for(state)
        memo.record_station(BED, foot)

        with self.assertRaisesRegex(Replan, "未确认安全交互站位"):
            drive(make(BIND, {}), ex, state)

        self.assertEqual(ex.acts, [])
        self.assertIsNone(memo.get_respawn_bed())

    def test_bootstraps_workbench_and_bed_from_logs(self):
        world = SpawnBedWorld(items={"white_wool": 3, "oak_log": 2})
        ex, state = world.session()
        started = time.time()
        drive(make(BIND, {}), ex, state)
        self.assert_bound(world, state, since=started)
        crafted = [args["item"] for action, args in world.calls if action == "craft"]
        self.assertEqual([item for item in crafted if item != "oak_planks"], ["crafting_table", BED])
        self.assertEqual(state.count("oak_log"), 0)

    def test_blocked_headroom_does_not_bind(self):
        roof = {(x, 66, z): "stone" for x in range(-12, 13) for z in range(-12, 13)}
        world = SpawnBedWorld(items={BED: 1}, blocks=roof)
        ex, state = world.session()
        memo = memo_for(state)
        memo.set_camp(WORKPOINT)
        try:
            drive(make(BIND, {}), ex, state)
        except Replan:
            pass
        self.assertIsNone(memo.get_respawn_bed())
        self.assertNotIn("interact", ex.acts)
        self.assertNotIn(BED, world.blocks.values())

    def test_sleep_replaces_destroyed_bound_bed_and_allows_rebind_after_relog(self):
        foot, head = (-4, 64, 0), (-5, 64, 0)
        world = SpawnBedWorld(items={BED: 1}, is_day=False, time_of_day=15000, click_receipt={"slept": True})
        ex, state = world.session()
        memo = memo_for(state)
        memo.set_camp(WORKPOINT, bed=head)
        memo.set_respawn_bed(head, foot, BED)
        memo.record_station(BED, foot)
        # Both previously bound cells now return loaded air.
        drive(make("sleep_in_bed", {"repeat": True}), ex, state)

        self.assertIsNone(memo.get_respawn_bed())
        self.assertTrue(all(cell not in memo.stations("bed") for cell in (foot, head)))
        self.assertTrue(state.snapshot()["is_sleeping"])
        replacement = next(args["pos"] for op, args in world.calls if op == "place" and args["item"] == BED)
        self.assertEqual(memo.get_camp()["bed"], replacement)
        path = self.checkpoint(memo)

        world.st.update(is_day=True, time_of_day=1000, is_sleeping=False)
        world.click_receipt = DAY_CLICK
        ex, state = world.session()
        restored = memo_for(state)
        self.assertTrue(restored.load_checkpoint(path))
        drive(make(BIND, {}), ex, state)
        self.assertEqual(restored.get_respawn_bed()["foot"], tuple(replacement))

    def test_dusk_travel_clears_destroyed_bed_without_placing_before_night(self):
        foot, head = (-7, 64, 0), (-8, 64, 0)
        world = SpawnBedWorld(items={BED: 1}, time_of_day=12400)
        ex, state = world.session()
        memo = memo_for(state)
        memo.set_respawn_bed(head, foot, BED)
        memo.record_station(BED, foot)

        with self.assertRaises(EnvBlocked) as denied:
            drive(make("sleep_in_bed", {"repeat": True}), ex, state)
        self.assertEqual(denied.exception.wake_on, "night")
        self.assertIsNone(memo.get_respawn_bed())
        self.assertEqual(ex.acts, [])

    def test_unconfirmed_destruction_keeps_binding_and_delays_sleep_retry(self):
        foot, head = (-4, 64, 0), (-5, 64, 0)
        for unloaded in (False, True):
            with self.subTest(unloaded=unloaded):
                world = SpawnBedWorld(items={BED: 1}, is_day=False, time_of_day=15000)
                if not unloaded:
                    world.blocks[foot] = BED
                ex, state = world.session()
                memo = memo_for(state)
                memo.set_respawn_bed(head, foot, BED)
                memo.record_station(BED, foot)
                old = memo.get_respawn_bed()
                get_block = world.get_block

                def observe(pos):
                    if unloaded and tuple(pos) == foot:
                        raise ApiError("not_loaded", "chunks loading")
                    return get_block(pos)

                with (patch.object(world, "get_block", side_effect=observe),
                      patch("mcagent.skills.survival_camp.monotonic", return_value=1000.0) as clock):
                    with self.assertRaisesRegex(Replan, "已绑定的重生床当前不可达"):
                        drive(make("sleep_in_bed", {"repeat": True}), ex, state)
                    rules = RulePlanner()
                    clock.return_value = 1029.0
                    self.assertIsNone(choose_sleep_priority(rules, state, state.snapshot()))
                    clock.return_value = 1030.0
                    self.assertEqual(choose_sleep_priority(rules, state, state.snapshot()).skill.name, "sleep_in_bed")
                self.assertEqual(memo.get_respawn_bed(), old)
                self.assertIn(foot, memo.stations("bed"))
                self.assertEqual(ex.acts, [])

    def test_sealed_shelter_does_not_dispatch_sleep_through_roof_or_wall(self):
        for pos, foot, head, seal in (
            ((0.5, 61, 0.5), (1, 64, 0), (0, 64, 0), {(0, 63, 0): "stone"}),
            ((0.5, 64, 0.5), (3, 64, 0), (2, 64, 0), {(1, 64, 0): "stone", (1, 65, 0): "stone"}),
        ):
            with self.subTest(pos=pos):
                world = SpawnBedWorld(pos=pos, blocks=seal, items={BED: 1}, is_day=False, time_of_day=15000)
                world.install_bed(foot, head)
                _, state = world.session()
                state.set_sealed_shelter({"pos": pos, "dim": "overworld"})
                memo = memo_for(state)
                memo.set_respawn_bed(head, foot, BED)
                memo.record_station(BED, head)
                rules = RulePlanner(read_block=world.get_block)

                self.assertIsNone(choose_sleep_priority(rules, state, state.snapshot()))
                self.assertIsNotNone(memo.get_respawn_bed())

                state.set_sealed_shelter(None)
                self.assertEqual(choose_sleep_priority(rules, state, state.snapshot()).skill.name, "sleep_in_bed")

    def track_distant_bed(self, world, memo):
        foot, head = (59, 64, 0), (60, 64, 0)
        world.install_bed(foot, head)
        memo.set_camp(WORKPOINT, bed=foot)
        memo.record_station(BED, head)
        memo.set_respawn_bed(head, foot, BED)
        return foot, head

    def test_locally_replaces_distant_binding_with_held_bed_or_wool(self):
        for items, crafts in (({BED: 1}, []), (RECIPE, [BED])):
            with self.subTest(items=items):
                world = SpawnBedWorld(items=items, inventory_size=len(items))
                ex, state = world.session()
                self.assertEqual(state.inventory["empty_slots"], 0)
                memo = memo_for(state)
                old_foot, old_head = self.track_distant_bed(world, memo)
                old = memo.get_respawn_bed()
                voxel_cache_for(state).mark_unreachable(BIND, old_foot, ttl_s=300)
                interact = world.interact

                def click_new(*args, **kwargs):
                    self.assertEqual(memo.get_respawn_bed(), old)
                    self.assertIn(old_foot, memo.stations("bed"))
                    return interact(*args, **kwargs)

                with patch.object(world, "interact", side_effect=click_new):
                    self.assertEqual(BindSpawnBed.blocked(state), "")
                    started = int(time.time())
                    drive(BindSpawnBed(), ex, state)

                head, foot = self.assert_bound(world, state, since=started)
                self.assertLessEqual(max(math.dist(cell, WORKPOINT) for cell in (head, foot)), 6)
                self.assertNotIn("dig", ex.acts)
                self.assertTrue(all(math.dist(args["pos"], WORKPOINT) <= 16
                                    for op, args in world.calls if op == "move_to"))
                self.assertEqual([args["item"] for op, args in world.calls if op == "craft"], crafts)
                self.assertEqual([world.blocks[old_foot], world.blocks[old_head]], [BED, BED])
                self.assertFalse({old_foot, old_head}.intersection(memo.stations("bed")))
                self.assertEqual(tuple(memo.get_camp()["bed"]), foot)

    def test_failed_replacement_click_keeps_old_binding_and_station(self):
        world = SpawnBedWorld(items={BED: 1}, click_receipt={**DAY_CLICK, "interacted": False})
        ex, state = world.session()
        memo = memo_for(state)
        old_foot, old_head = self.track_distant_bed(world, memo)
        old = memo.get_respawn_bed()

        with self.assertRaisesRegex(Replan, "点床未确认重生点绑定"):
            drive(BindSpawnBed(), ex, state)

        clicked, = [args["pos"] for op, args in world.calls if op == "interact"]
        self.assertLessEqual(math.dist(clicked, WORKPOINT), 6)
        self.assertEqual(memo.get_respawn_bed(), old)
        self.assertIn(old_foot, memo.stations("bed"))
        self.assertEqual(tuple(memo.get_camp()["bed"]), old_foot)
        self.assertEqual([world.blocks[old_foot], world.blocks[old_head]], [BED, BED])
        self.assertNotIn("dig", ex.acts)

        world.click_receipt = DAY_CLICK
        voxel_cache_for(state).mark_unreachable(BIND, old_foot, ttl_s=300)
        drive(BindSpawnBed(), ex, state)
        self.assertNotEqual(memo.get_respawn_bed()["pos"], old_head)
        self.assertEqual(ex.acts.count("place"), 1)
        self.assertNotIn("dig", ex.acts)

    def test_replacement_returns_to_workpoint_after_approaching_crafting_table(self):
        table = (11, 64, 0)
        table_stance = (9.5, 64, 0.5)
        world = SpawnBedWorld(items={"white_wool": 3, "oak_planks": 3}, blocks={table: "crafting_table"})
        ex, state = world.session()
        memo = memo_for(state)
        self.track_distant_bed(world, memo)
        memo.record_station("crafting_table", table)
        move = world.move_to

        def approach_table(*args, pos, **kwargs):
            if tuple(pos) == table:
                pos = list(table_stance)
            return move(*args, pos=pos, **kwargs)

        started = int(time.time())
        with patch.object(world, "move_to", side_effect=approach_table):
            drive(BindSpawnBed(), ex, state)

        moves = [tuple(args["pos"]) for op, args in world.calls if op == "move_to"]
        self.assertEqual(moves[:2], [table_stance, (0.5, 64, 0.5)])
        head, foot = self.assert_bound(world, state, since=started)
        self.assertLessEqual(max(math.dist(cell, WORKPOINT) for cell in (head, foot)), 6)

    def test_relocates_owned_bed_after_reloading_checkpoint(self):
        old_foot, old_head = (59, 64, 0), (60, 64, 0)
        floor = {(x, 63, z): "stone" for x in range(13, 66) for z in range(-5, 6)}
        world = SpawnBedWorld(blocks=floor)
        world.install_bed(old_foot, old_head)
        _, old_state = world.session()
        old_memo = memo_for(old_state)
        old_memo.set_mine_shaft((60, 64, 0))
        old_memo.set_respawn_bed(old_head, old_foot, BED)
        path = self.checkpoint(old_memo)

        ex, state = world.session()
        memo = memo_for(state)
        self.assertTrue(memo.load_checkpoint(path))
        memo.set_mine_shaft(WORKPOINT)
        self.assertEqual(state.count(BED), 0)
        started = int(time.time())
        with (patch("mcagent.skills.spawn_bed.move_segmented", wraps=move_segmented) as segmented,
              patch("mcagent.skills.spawn_bed.monotonic", return_value=100),
              patch("mcagent.skills.nav.monotonic", return_value=100)):
            drive(make(BIND, {}), ex, state)

        self.assertEqual(segmented.call_count, 2)
        for call in segmented.call_args_list:
            self.assertEqual(call.kwargs["max_hops"], 24)
            self.assertEqual(call.kwargs["deadline"], 135)

        head, foot = self.assert_bound(world, state, since=started)
        self.assertLessEqual(max(math.dist(cell, WORKPOINT) for cell in (head, foot)), 8)
        self.assertNotIn(old_head, world.blocks)
        self.assertNotIn(old_foot, world.blocks)
        self.assertNotIn("craft", ex.acts)
        self.assertEqual(ex.acts.count("dig"), 1)
        dig = next(i for i, (op, _) in enumerate(world.calls) if op == "dig")
        place = next(i for i, (op, args) in enumerate(world.calls) if op == "place" and args["item"] == BED)
        click = next(i for i, (op, _) in enumerate(world.calls) if op == "interact")
        self.assertIn(tuple(world.calls[dig][1]["pos"]), (old_head, old_foot))
        self.assertIn(("inventory", {BED: 1}), world.calls[dig + 1:place])
        confirmation = world.calls[place + 1:]
        self.assertIn(("inventory", {BED: 0}), confirmation)
        checked_cells = {args["pos"] for op, args in world.calls[place + 1:click]
                         if op == "get_block" and args["name"] == BED}
        self.assertTrue({head, foot} <= checked_cells)
        self.assertEqual(state.count(BED), 0)

    def test_unreachable_old_bed_defers_relocation_before_any_repeat_travel(self):
        old_foot, old_head = (94, 64, 0), (95, 64, 0)
        floor = {(x, 63, z): "stone" for x in range(13, 99) for z in range(-3, 4)}
        for code in ("timeout", "segmentedroutelimit"):
            with self.subTest(code=code):
                world = SpawnBedWorld(blocks=floor)
                world.install_bed(old_foot, old_head)
                ex, state = world.session()
                memo = memo_for(state)
                memo.set_mine_shaft(WORKPOINT)
                memo.set_respawn_bed(old_head, old_foot, BED)
                bound = memo.get_respawn_bed()

                with (patch.object(world, "move_to", side_effect=ApiError("timeout")) as move,
                      patch("mcagent.skills.spawn_bed.monotonic", return_value=100),
                      patch("mcagent.skills.nav.monotonic", return_value=100 if code == "timeout" else 134)):
                    with self.assertRaises(Replan) as failed:
                        drive(BindSpawnBed(), ex, state)
                    self.assertEqual(failure(failed.exception)[0], code)
                    self.assertEqual(move.call_count, int(code == "timeout"))
                    self.assertTrue(BindSpawnBed.blocked(state))
                    with self.assertRaises(Replan):
                        drive(BindSpawnBed(), ex, state)
                    self.assertEqual(move.call_count, int(code == "timeout"))

                self.assertEqual(memo.get_respawn_bed(), bound)
                self.assertEqual([world.blocks[old_foot], world.blocks[old_head]], [BED, BED])
                self.assertEqual(state.count(BED), 0)
                self.assertFalse(set(ex.acts) & {"dig", "place"})

    def test_local_work_stance_miss_binds_near_start_on_redispatch(self):
        origin = (0.5, 64, 0.5)
        work = (11, 64, 0)
        world = SpawnBedWorld(pos=origin, items={BED: 1})
        ex, state = world.session()
        memo = memo_for(state)
        memo.set_mine_shaft(work)

        def misses_stance(*args, pos, **kwargs):
            world.st["pos"] = [pos[0], pos[1] + 1.2, pos[2]]
            return {"pos": world.st["pos"]}

        with patch.object(world, "move_to", side_effect=misses_stance) as move:
            with self.assertRaises(LocalMoveMiss):
                drive(BindSpawnBed(), ex, state)
            move.assert_called_once()
            self.assertGreater(move.call_args.kwargs["pos"][0], 8)

        world.st["pos"] = list(origin)
        state.refresh_status(world, max_age_s=0)
        started = int(time.time())
        drive(BindSpawnBed(), ex, state)

        head, foot = self.assert_bound(world, state, since=started)
        self.assertLessEqual(max(math.dist(origin, cell) for cell in (head, foot)), 6)
        self.assertEqual(tuple(memo.get_mine_shaft()["entry"]), work)

    def test_failed_return_after_recovering_old_bed_binds_near_current_position(self):
        old_foot, old_head = (59, 64, 0), (60, 64, 0)
        floor = {(x, 63, z): "stone" for x in range(13, 66) for z in range(-5, 6)}
        world = SpawnBedWorld(blocks=floor)
        world.install_bed(old_foot, old_head)
        ex, state = world.session()
        memo = memo_for(state)
        memo.set_mine_shaft(WORKPOINT)
        memo.set_respawn_bed(old_head, old_foot, BED)
        move_to = world.move_to

        def fail_return(*args, **kwargs):
            if old_foot not in world.blocks:
                raise ApiError("timeout")
            return move_to(*args, **kwargs)

        with patch.object(world, "move_to", side_effect=fail_return):
            with self.assertRaises(NavRouteBlocked):
                drive(BindSpawnBed(), ex, state)
        self.assertIsNone(memo.get_respawn_bed())
        self.assertEqual(state.count(BED), 1)
        origin = tuple(world.st["pos"])
        started = int(time.time())

        drive(BindSpawnBed(), ex, state)

        head, foot = self.assert_bound(world, state, since=started)
        self.assertLessEqual(max(math.dist(origin, cell) for cell in (head, foot)), 6)
        self.assertEqual(tuple(memo.get_mine_shaft()["entry"]), WORKPOINT)

    def test_stale_ownership_does_not_dig_halves_of_different_beds(self):
        old_foot, old_head = (59, 64, 0), (60, 64, 0)
        floor = {(x, 63, z): "stone" for x in range(13, 66) for z in range(-5, 6)}
        world = SpawnBedWorld(blocks=floor)
        # Both memo cells still have the right color, but no longer form the owned pair.
        world.install_bed((58, 64, 0), old_foot)
        world.install_bed(old_head, (61, 64, 0))
        ex, state = world.session()
        memo = memo_for(state)
        memo.set_mine_shaft(WORKPOINT)
        memo.set_respawn_bed(old_head, old_foot, BED)
        before = dict(world.blocks)

        with self.assertRaisesRegex(Replan, "旧床朝向或占用状态不符"):
            drive(make(BIND, {}), ex, state)
        self.assertNotIn("dig", ex.acts)
        self.assertNotIn("interact", ex.acts)
        self.assertEqual(world.blocks, before)

    def test_checkpointed_protection_rejects_exact_halves_in_executor(self):
        foot, head, neighbor = (2, 64, 0), (3, 64, 0), (2, 64, 1)
        world = SpawnBedWorld(items={"cobblestone": 1})
        world.install_bed(foot, head)
        _, writer = world.session()
        saved = memo_for(writer)
        saved.set_respawn_bed(head, foot, "minecraft:white_bed", dimension="minecraft:overworld")
        path = self.checkpoint(saved)

        ex, state = world.session()
        memo = memo_for(state)
        self.assertTrue(memo.load_checkpoint(path))
        self.assertEqual(memo.get_respawn_bed(), saved.get_respawn_bed())
        self.assertIsNone(memo.get_respawn_bed(dimension="the_nether"))
        before = dict(world.blocks)
        for cell in (foot, head):
            with self.subTest(cell=cell):
                with self.assertRaises(Replan):
                    ex.dig(cell)
                with self.assertRaises(Replan):
                    ex.place("cobblestone", cell)
        self.assertEqual(world.blocks, before)
        self.assertFalse(any(op in ("dig", "place") for op, _ in world.calls))

        ex.place("cobblestone", neighbor)
        self.assertEqual(ex.dig(neighbor)["dug"], "cobblestone")
        memo.clear_respawn_bed()
        self.assertIsNone(memo.get_respawn_bed())
        self.assertEqual(ex.dig(head)["dug"], BED)

    def test_nether_direct_invocation_never_acts(self):
        world = SpawnBedWorld(items={**RECIPE, BED: 1}, dimension="the_nether")
        ex, state = world.session()
        memo = memo_for(state)
        memo.set_mine_shaft(WORKPOINT, dimension="the_nether")
        skill = make(BIND, {})
        self.assertFalse(skill.can_start(state))
        try:
            drive(skill, ex, state)
        except Replan:
            pass
        self.assertEqual(ex.acts, [])
        self.assertIsNone(memo.get_respawn_bed())
        self.assertIsNone(memo.get_respawn_bed(dimension="the_nether"))

    def test_daytime_denial_without_interaction_is_not_a_bind_receipt(self):
        world = SpawnBedWorld(items={BED: 1}, click_receipt={**DAY_CLICK, "interacted": False})
        ex, state = world.session()
        memo = memo_for(state)
        memo.set_camp(WORKPOINT)
        try:
            drive(make(BIND, {}), ex, state)
        except Replan:
            pass
        self.assertIn("interact", ex.acts)
        self.assertIsNone(memo.get_respawn_bed())
