"""Offline coverage for iron furnace lease persistence, recovery, and dispatch."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import call, patch

from requests import ReadTimeout

from mcagent.client import ApiError
from mcagent.loop.goals import GOAL_MAP
from mcagent.loop.policy import CampaignPlanner, RulePlanner
from mcagent.loop.reserve import ReservationBook
from mcagent.runtime import EnvBlocked, Replan
from mcagent.skills.furnace_lease import (
    FurnaceLeaseBook, IronWindowDeferred, collect_leased, lease_book_for, view_iron_lease,
)
from mcagent.skills.iron import SmeltIron, _nearby_iron_lease, has_ready_iron_lease
from mcagent.skills.surface_return import remember_underground
from mcagent.skills.testing import drive
from mcagent.skills.world_memo import WorldResourceMemo, memo_for
from test_hybrid_furnace_lease import FURNACE, FurnaceWorld, _station_view
from test_iron import IronWorld


class UndergroundIronDispatchTests(unittest.TestCase):
    furnace = (2, 21, 0)

    def setUp(self):
        self.now = 100.0
        self.world = FurnaceWorld([_station_view(output=2)], pos=(0.5, 21.0, 0.5), items={
            "iron_ingot": 2, "stone_pickaxe": 1, "stone_sword": 1,
            "cobblestone": 16, "oak_log": 3, "stick": 2, "crafting_table": 1,
        })
        self.world.blocks.update({self.furnace: "furnace", (0, 20, 0): "stone", (0, 21, -1): "crafting_table"})
        self.world.st.update(dimension="overworld", is_day=True, time_of_day=6000)
        self.ex, self.state = self.world.session()
        remember_underground(self.state)
        self.book = lease_book_for(self.state)
        self.enterContext(patch.object(self.book, "_clock", side_effect=lambda: self.now))
        self.enterContext(patch.dict("mcagent.skills.base._COOLDOWN", clear=True))

    def lease(self, *, eta=15.0, pos=furnace):
        return self.book.register_lease(pos, input_item="raw_iron", count=2, ready_at=self.now + eta)

    def planner(self, *, ledger=(), strategy="legacy"):
        planner = CampaignPlanner(ledger=ledger, strategy=strategy, clock=lambda: self.now)
        planner.rules.station_client = self.world
        return planner

    def test_iron_tools_waits_without_crafting_a_spare_furnace_then_collects(self):
        self.lease()
        goal = GOAL_MAP["iron_tools"]
        planner = self.planner(ledger=(goal, GOAL_MAP["prep_furnace"]), strategy="rule")
        supply, _, _, _ = planner.rules._diagnose_supply(goal, "iron_ingot>=3", "smelt_iron", {"count": 6}, self.state)
        self.assertIsNone(supply)
        waiting = planner.select(self.state, [])
        self.assertIsNone(waiting.skill)
        self.assertEqual(waiting.idle_wake_on, "iron_lease_ready")
        self.assertFalse(waiting.cooldown_blocked)
        self.now += 15
        pickup = planner.select(self.state, []).skill
        self.assertEqual(pickup.name, "smelt_iron")
        self.assertTrue(pickup.args["collect_only"])
        drive(pickup, self.ex, self.state)
        self.assertEqual(self.state.count("iron_ingot"), 4)
        gear = planner.select(self.state, []).skill
        self.assertEqual((gear.name, gear.args["item"]), ("craft_iron_gear", "iron_pickaxe"))

    def test_direct_prep_furnace_is_only_suppressed_without_unloaded_iron(self):
        self.lease()
        prep = GOAL_MAP["prep_furnace"]
        rules = self.planner().rules
        self.assertIsNone(rules._diagnose_goal_skill(prep, prep.args_dict, self.state)[0])
        for item in ("raw_iron", "raw_iron_block"):
            with self.subTest(input=item):
                self.world.items[item] = 1
                self.state.set_inventory(self.world.inventory())
                craft, _, _ = rules._diagnose_goal_skill(prep, prep.args_dict, self.state)
                self.assertEqual((craft.name, craft.args["item"]), ("craft_gear", "furnace"))
                del self.world.items[item]

    def test_wait_budget_does_not_restart_if_batch_eta_is_extended(self):
        lease = self.lease(eta=24.0)
        planner = self.planner()
        self.assertIsNone(planner.select(self.state, []).skill)
        self.now += 24
        lease.ready_at = self.now + 10
        self.assertIsNone(planner.select(self.state, []).skill)
        self.now += 1
        self.assertEqual(planner.select(self.state, []).skill.name, "return_to_surface")
        self.book.complete_lease(lease.pos)
        self.lease()
        self.assertEqual(planner.select(self.state, []).idle_wake_on, "iron_lease_ready")

    def test_ineligible_lease_does_not_prevent_underground_fallback(self):
        planner = self.planner()
        for parameters in ({"eta": 25.1}, {"pos": (2, 24, 0)}, {"pos": (7, 21, 0)}):
            with self.subTest(lease=parameters):
                lease = self.lease(**parameters)
                self.assertEqual(planner.select(self.state, []).skill.name, "return_to_surface")
                self.book.complete_lease(lease.pos)
        lease = self.lease()
        with patch.dict("mcagent.skills.base._COOLDOWN"):
            SmeltIron(collect_only=True).mark_failed(cooldown_s=60)
            self.assertEqual(planner.select(self.state, []).skill.name, "return_to_surface")
        planner.rules.record_environment_block(
            SmeltIron(collect_only=True),
            EnvBlocked("炉窗工位受阻", missing_predicate="station_ready:furnace",
                       searched_volume="近场炉位", wake_on="cooldown", retry_after_s=60),
            self.state,
        )
        self.assertEqual(planner.select(self.state, []).skill.name, "return_to_surface")
        self.book.complete_lease(lease.pos)

    def test_emergency_preempts_waiting_for_iron(self):
        self.lease()
        planner = self.planner()
        self.assertIsNone(planner.select(self.state, []).skill)
        self.state.set_status({**self.world.status(), "in_lava": True})
        self.assertEqual(planner.select(self.state, []).skill.name, "emergency_escape")


class FurnaceLeaseCheckpointTests(unittest.TestCase):
    def test_rebases_remaining_time_and_makes_overdue_batches_collectable(self):
        original = FurnaceLeaseBook(clock=lambda: 5000.0)
        original.register_lease(
            FURNACE, dimension="the_nether", station_kind="blast_furnace",
            input_item="raw_iron", count=8, started_at=4998.0,
            consumer="smelt_iron", returns_empty_bucket=True,
        )
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = Path(tmp) / "world.json"
            WorldResourceMemo().save_checkpoint(checkpoint, furnace_leases=original.export_leases(wall_now=10_000.0))
            payload = []
            self.assertTrue(WorldResourceMemo().load_checkpoint(checkpoint, furnace_leases_out=payload))

        for elapsed, remaining in ((30.0, 8.0), (60.0, 0.0)):
            with self.subTest(elapsed=elapsed):
                restored = FurnaceLeaseBook(clock=lambda: 100.0)
                restored.import_leases(payload, wall_now=10_000.0 + elapsed)
                batch, = restored.active_leases()
                self.assertEqual((batch.pos, batch.dimension, batch.station_kind), (FURNACE, "the_nether", "blast_furnace"))
                self.assertEqual((batch.input_item, batch.expected_output, batch.count), ("raw_iron", "iron_ingot", 8))
                self.assertEqual((batch.consumer, batch.returns_empty_bucket), ("smelt_iron", True))
                self.assertEqual((batch.started_at, batch.ready_at), (98.0 - elapsed, 100.0 + remaining))
                self.assertEqual(restored.ready_leases(), [] if remaining else [batch])

    def test_skips_invalid_and_stale_rows_without_discarding_bucket_only_lease(self):
        original = FurnaceLeaseBook(clock=lambda: 100.0)
        lease = original.register_lease(FURNACE, input_item="raw_iron", count=1, returns_empty_bucket=True)
        original.update_after_pickup(lease, count=0, wait_for_bucket=True, batch_done=True)
        row, = original.export_leases(wall_now=10_000.0)
        invalid = [
            {"dimension": None}, {"station_kind": "chest"}, {"count": True},
            {"returns_empty_bucket": False}, {"pos": [1, 64, 1.5]},
            {"pos": [1, 64, 10**500]}, {"expected_output": " "},
            {"ready_at_wall": float("nan")}, {"started_at_wall": 10**500},
            {"started_at_wall": 2799.0, "ready_at_wall": 2809.0},
            {"ready_at_wall": 9999.0}, {"ready_at_wall": 18_000.0},
        ]
        restored = FurnaceLeaseBook(clock=lambda: 100.0)
        restored.import_leases({"corrupt": row}, wall_now=10_000.0)
        restored.import_leases(
            [None, row, *({**row, "pos": [i + 10, 64, 0], **fields} for i, fields in enumerate(invalid))],
            wall_now=10_000.0,
        )
        batch, = restored.active_leases()
        self.assertEqual((batch.pos, batch.count, batch.returns_empty_bucket), (FURNACE, 0, True))


class IronPickupRouteBackoffTests(unittest.TestCase):
    def test_failed_far_lease_does_not_block_local_smelting(self):
        target = (41, 64, 0)
        world = FurnaceWorld([], items={"raw_iron": 4, "coal": 1})
        world.blocks[target] = "furnace"
        ex, state = world.session()
        book = lease_book_for(state)
        planner = RulePlanner(target_goal="iron_tools")
        with patch.object(book, "_clock", return_value=100.0) as clock:
            lease = book.register_lease(target, input_item="raw_iron", count=4, ready_at=100.0)
            pickup = planner.choose_proactive_survival(state).skill
            self.assertTrue(pickup.args["collect_only"])
            with (patch.object(world, "move_to", side_effect=ApiError("path_not_found", "旧炉无路")),
                  self.assertRaisesRegex(EnvBlocked, "path_not_found")):
                drive(pickup, ex, state)

            for elapsed in (30.0, 60.0, 120.0):
                with self.subTest(elapsed=elapsed):
                    clock.return_value = 100.0 + elapsed
                    self.assertFalse(has_ready_iron_lease(state))
                    self.assertIsNone(planner.choose_proactive_survival(state))
                    self.assertTrue(SmeltIron().can_start(state))

            # Beyond the failed origin and within 24 blocks, the old batch can still be collected.
            world.st["pos"] = [18.5, 64.0, 0.5]
            state.set_status(world.status())
            self.assertTrue(has_ready_iron_lease(state))
            self.assertIs(book.get_lease(target), lease)

    def test_pickup_failure_defers_target_after_moving_beyond_failed_origin(self):
        for rise, code in ((12, "timeout"), (12, "path_not_found"), (0, "timeout")):
            with self.subTest(rise=rise, code=code):
                target = (15, 17 + rise, 0)
                world = FurnaceWorld([], pos=(0.5, 17, 0.5), items={"raw_iron": 4, "coal": 1})
                world.blocks.update({(x, 16, 0): "stone" for x in range(15)})
                world.blocks[target] = "furnace"
                ex, state = world.session()
                book = lease_book_for(state)
                planner = RulePlanner(target_goal="iron_tools")

                def fail_move(*args, **kwargs):
                    if code == "timeout":
                        raise ApiError("network", "ReadTimeout: no HTTP response") from ReadTimeout()
                    raise ApiError(code, "这段路不通")

                with (patch.object(book, "_clock", return_value=100.0) as clock,
                      patch.object(world, "move_to", side_effect=fail_move) as move):
                    lease = book.register_lease(target, input_item="raw_iron", count=4, ready_at=100.0)
                    pickup = planner.choose_proactive_survival(state).skill
                    self.assertTrue(pickup.args["collect_only"])
                    with self.assertRaises(EnvBlocked) as blocked:
                        drive(pickup, ex, state)
                    self.assertEqual(blocked.exception.missing_predicate, "leased_furnace_reachable")
                    move.assert_called_once()
                    if rise:
                        self.assertLessEqual(move.call_args.kwargs["timeout"], 8.0)
                        self.assertNotEqual(tuple(move.call_args.kwargs["pos"]), target)

                    world.st["pos"] = [8.5, 17 + rise, 0.5]
                    state.set_status(world.status())
                    clock.return_value = 130.0
                    self.assertIsNone(planner.choose_proactive_survival(state))
                    self.assertIs(book.get_lease(target), lease)
                    clock.return_value = 160.0
                    self.assertTrue(planner.choose_proactive_survival(state).skill.args["collect_only"])


def open_timeout():
    return ApiError("window_timeout", "Event windowOpen did not fire within timeout of 20000ms")


class IronWindowRetryTests(unittest.TestCase):
    def setUp(self):
        self.make_furnace()
        self.sleep = self.enterContext(patch("mcagent.skills.furnace_lease.time.sleep"))

    def make_furnace(self):
        self.world = FurnaceWorld([])
        self.ex, self.state = self.world.session()
        self.book = lease_book_for(self.state)
        self.lease = self.book.register_lease(FURNACE, input_item="raw_iron", count=2, ready_at=0)
        self.target = {"pos": list(FURNACE)}
        self.no_window = ApiError("no_window", "furnace did not open a GUI")

    def observe(self):
        return view_iron_lease(self.ex, self.target, self.book, self.lease, state=self.state)

    def test_single_no_window_returns_the_reopened_view_without_backoff(self):
        partial = _station_view(input_count=1, output=1)

        def observe():
            self.assertEqual((yield from self.observe()), partial)

        with (
            patch.object(self.world, "window_view", side_effect=[self.no_window, partial]),
            patch.object(self.ex, "window_view", wraps=self.ex.window_view) as opens,
            patch.object(self.book, "record_iron_window_timeout", wraps=self.book.record_iron_window_timeout) as defer,
        ):
            drive(observe(), self.ex)

        self.sleep.assert_called_once_with(0.3)
        self.assertEqual(opens.call_args_list, [call(self.target, retries=0)] * 2)
        defer.assert_not_called()
        self.assertFalse(self.book.iron_window_deferred(self.lease))

    def test_two_no_window_receipts_defer_the_lease(self):
        with patch.object(self.world, "window_view", side_effect=self.no_window) as opens:
            with self.assertRaises(IronWindowDeferred):
                drive(self.observe(), self.ex)

        self.sleep.assert_called_once_with(0.3)
        self.assertEqual(opens.call_count, 2)
        self.assertTrue(self.book.iron_window_deferred(self.lease))
        self.assertIs(self.book.get_lease(FURNACE), self.lease)

    def test_no_window_does_not_reopen_or_defer_after_context_changes(self):
        for change, update in (
            ("movement", lambda: self.world.st.update(pos=[0.75, 64.0, 0.5])),
            ("dimension", lambda: self.world.st.update(dimension="the_nether")),
            ("hurt", lambda: self.world.st.update(health=19)),
            ("safe mode", lambda: setattr(self.state, "safe_mode_until", float("inf"))),
            ("preemption", lambda: self.ex.emergency("避险")),
        ):
            with self.subTest(change=change):
                self.make_furnace()
                self.sleep.side_effect = lambda _: update()
                with patch.object(self.world, "window_view", side_effect=[self.no_window, _station_view()]) as opens:
                    with self.assertRaises(Replan) as stopped:
                        drive(self.observe(), self.ex)
                self.assertNotIsInstance(stopped.exception, IronWindowDeferred)
                opens.assert_called_once()
                self.assertFalse(self.book.iron_window_deferred(self.lease))

    def test_each_active_smelting_poll_can_reopen_once(self):
        partial = _station_view(input_count=1, output=1)
        complete = _station_view(output=2)
        with patch.object(self.world, "window_view", side_effect=[
            partial, self.no_window, partial, self.no_window, complete,
        ]) as opens, patch.object(self.state._safety_wake, "wait", return_value=False):
            drive(SmeltIron(count=2)._poll_and_take(
                self.ex, self.state, FURNACE, self.target, 2, since=0, first_lease=self.lease,
            ), self.ex)

        self.assertEqual(opens.call_count, 5)
        self.assertEqual(self.sleep.call_args_list, [call(0.3), call(0.3)])
        self.assertEqual(self.state.count("iron_ingot"), 2)
        self.assertIsNone(self.book.get_lease(FURNACE))


class IronOutputRaceTests(unittest.TestCase):
    def test_no_output_settles_lease_after_one_fresh_view(self):
        for extra in ({}, {"failed_op": 0, "done": [], "window": _station_view()}):
            with self.subTest(extra=extra):
                world = FurnaceWorld([_station_view(output=2), _station_view(fuel="coal")], items={})
                ex, state = world.session()
                book = lease_book_for(state)
                lease = book.register_lease(FURNACE, input_item="raw_iron", count=2, ready_at=0)
                self.assertIs(_nearby_iron_lease(state, lead_s=2), lease)

                error = ApiError("no_output", "nothing matching iron_ingot to take from output", extra)
                with patch.object(world, "window_act", side_effect=error) as take:
                    drive(collect_leased(ex, state, lease), ex)
                take.assert_called_once()
                self.assertEqual([req["target"] for op, req in world.calls if op == "window_view"],
                                 [{"pos": list(FURNACE)}] * 2)
                self.assertIsNone(book.get_lease(FURNACE))
                self.assertIsNone(_nearby_iron_lease(state, lead_s=2))
                self.assertEqual(state.count("iron_ingot"), 0)

    def test_no_output_preserves_lease_when_work_remains_or_view_is_incomplete(self):
        for observed, wait_for_bucket in (
            (_station_view(input_count=1), False),
            (_station_view(output=1), False),
            (_station_view(fuel="bucket"), True),
            ({"window": "furnace", "sections": {"input": []}}, False),
            ({**_station_view(), "interrupted_by": "hurt"}, False),
        ):
            with self.subTest(observed=observed, wait_for_bucket=wait_for_bucket):
                world = FurnaceWorld([_station_view(output=2), observed])
                ex, state = world.session()
                book = lease_book_for(state)
                lease = book.register_lease(FURNACE, input_item="raw_iron", count=2, ready_at=0,
                                            returns_empty_bucket=wait_for_bucket)
                with patch.object(world, "window_act", side_effect=ApiError("no_output")) as take:
                    with self.assertRaisesRegex(Replan, "no_output"):
                        drive(collect_leased(ex, state, lease), ex)
                take.assert_called_once()
                self.assertIs(book.get_lease(FURNACE), lease)
                self.assertEqual((lease.count, lease.returns_empty_bucket), (2, wait_for_bucket))

    def test_collect_only_reclaims_furnace_on_same_trip_after_no_output(self):
        empty = _station_view()
        world = IronWorld(items={"stone_pickaxe": 1}, blocks={FURNACE: "furnace"},
                          views=[_station_view(output=2), empty])
        ex, state = world.session()
        memo_for(state).record_station("furnace", FURNACE, scope="field")
        book = lease_book_for(state)
        book.register_lease(FURNACE, input_item="raw_iron", count=2, ready_at=0)
        error = ApiError("no_output", extra={"failed_op": 0, "done": [], "window": empty})

        with patch.object(world, "window_act", side_effect=error):
            with self.assertRaisesRegex(Replan, "熔炉租约输出槽为空，未取到铁锭"):
                drive(SmeltIron(collect_only=True), ex, state)

        self.assertEqual(world.get_block(FURNACE)["name"], "air")
        self.assertEqual(world.items.get("furnace"), 1)
        self.assertFalse(SmeltIron(collect_only=True).can_start(state))

    def test_first_batch_no_output_allows_temporary_furnace_cleanup(self):
        empty = _station_view()
        world = FurnaceWorld([empty, _station_view(output=1), empty], items={
            "raw_iron": 1, "coal": 1, "furnace": 1, "iron_pickaxe": 1,
        })
        del world.blocks[FURNACE]
        ex, state = world.session()
        act = world.window_act

        def lose_output(target, ops, **kwargs):
            if ops[0].get("from") == "output":
                raise ApiError("no_output", extra={"failed_op": 0, "done": [], "window": empty})
            return act(target, ops, **kwargs)

        with patch.object(world, "window_act", side_effect=lose_output):
            with self.assertRaisesRegex(Replan, "未确认取回临时熔炉"):
                drive(SmeltIron(count=1), ex, state)

        self.assertEqual(world.items.get("furnace"), 1)
        self.assertNotIn("furnace", world.blocks.values())
        self.assertIsNone(_nearby_iron_lease(state))


class IronWindowBackoffTests(unittest.TestCase):
    def test_open_timeout_yields_priority_and_recovers_original_batch_after_backoff(self):
        world = FurnaceWorld([_station_view(output=3)], items={"iron_ingot": 1, "raw_iron": 6, "coal": 1})
        world.st["sneaking"] = True
        ex, state = world.session()
        book = lease_book_for(state)
        planner = RulePlanner(target_goal="iron_tools")
        reservations = ReservationBook()
        self.assertTrue(reservations.reserve(state, "smelt_iron", "raw_iron", 3))
        world.items["raw_iron"] = 3
        memo_for(state).record_station("furnace", FURNACE)
        with patch.object(book, "_clock", return_value=100.0) as clock:
            lease = book.register_lease(FURNACE, input_item="raw_iron", count=3, ready_at=90,
                                        consumer="smelt_iron", state=state, reservation_book=reservations)
            transit = reservations.entries
            for started, retry_after in ((100.0, 60), (180.0, 120)):
                clock.return_value = started

                def time_out(*args, **kwargs):
                    clock.return_value = started + 20
                    raise open_timeout()

                with patch.object(world, "window_view", side_effect=time_out) as opens:
                    skill = planner.choose_proactive_survival(state).skill
                    with self.assertRaisesRegex(Replan, "window_timeout"):
                        drive(skill, ex, state)
                    record = skill.last
                    self.assertEqual(
                        (record["op"], record["pos"], record["dimension"], record["backoff_s"], record["error_code"]),
                        ("iron_lease_window_deferred", list(FURNACE), "overworld", retry_after, "window_timeout"),
                    )
                    with patch.dict("mcagent.skills.base._COOLDOWN", clear=True):
                        skill.mark_failed()
                        self.assertFalse(skill.is_cooling())
                    self.assertIsNone(planner.choose_proactive_survival(state))
                    self.assertFalse(SmeltIron(collect_only=True).can_start(state))
                    with self.assertRaisesRegex(Replan, "附近没有到期"):
                        drive(SmeltIron(collect_only=True), ex, state)
                    with self.assertRaisesRegex(Replan, "租约"):
                        drive(SmeltIron(), ex, state)
                    opens.assert_called_once()
                self.assertIs(book.get_lease(FURNACE), lease)
                self.assertEqual((lease.count, lease.ready_at, lease.pickup_failures), (3, 90, 0))
                self.assertEqual(reservations.entries, transit)
                self.assertEqual(memo_for(state).stations("furnace"), [FURNACE])
                self.assertEqual(state.count("raw_iron"), 3)
                self.assertEqual(world.ops(), [])
                clock.return_value = started + 20 + retry_after - 0.1
                self.assertEqual(book.ready_leases(lead_s=2.0), [])
                self.assertIsNone(planner.choose_proactive_survival(state))
            clock.return_value = 320.0
            drive(planner.choose_proactive_survival(state).skill, ex, state)
        self.assertEqual(state.count("iron_ingot"), 4)
        self.assertEqual(world.ops(), [{"op": "take", "from": "output", "item": "iron_ingot", "count": 3}])
        self.assertIsNone(book.get_lease(FURNACE))

    def test_first_ingot_poll_defers_both_priority_and_ordinary_smelt(self):
        world = FurnaceWorld([_station_view(), _station_view(output=3)], items={"raw_iron": 3, "coal": 1})
        ex, state = world.session()
        book = lease_book_for(state)
        planner = RulePlanner(target_goal="iron_tools")
        observe = world.window_view
        with patch.object(book, "_clock", return_value=100.0) as clock:
            def initial_view_then_timeout(*args, **kwargs):
                if world.items.get("raw_iron"):
                    return observe(*args, **kwargs)
                clock.return_value = 120.0
                raise open_timeout()

            with patch.object(world, "window_view", side_effect=initial_view_then_timeout) as opens:
                with self.assertRaisesRegex(Replan, "window_timeout"):
                    drive(SmeltIron(count=3), ex, state)
                lease, = book.active_leases()
                self.assertEqual((lease.pos, lease.count, lease.pickup_failures), (FURNACE, 3, 0))
                clock.return_value = 179.9  # Later than batch readiness, but not the GUI deadline.
                self.assertIsNone(planner.choose_proactive_survival(state))
                self.assertFalse(SmeltIron(count=3).can_start(state))
                with self.assertRaises(Replan):
                    drive(SmeltIron(count=3), ex, state)
                self.assertEqual(opens.call_count, 2)  # Before loading, then once after loading.

            clock.return_value = 180.0
            drive(planner.choose_proactive_survival(state).skill, ex, state)
        self.assertIsNone(book.get_lease(FURNACE))
        self.assertEqual(state.count("iron_ingot"), 3)
        self.assertEqual([op["op"] for op in world.ops()], ["put", "put", "take"])

    def test_moving_to_another_reachable_stance_does_not_bypass_furnace_backoff(self):
        world = FurnaceWorld([_station_view(input_count=2, output=1)])
        ex, state = world.session()
        book = lease_book_for(state)
        planner = RulePlanner(target_goal="iron_tools")

        with patch.object(book, "_clock", return_value=100.0) as clock:
            lease = book.register_lease(FURNACE, input_item="raw_iron", count=3, ready_at=90)
            with patch.object(world, "window_view", side_effect=open_timeout()) as opens:
                with self.assertRaisesRegex(Replan, "window_timeout"):
                    drive(SmeltIron(collect_only=True), ex, state)
                world.st["pos"] = [2.5, 64, 2.5]
                state.set_status(world.status())
                self.assertIsNone(planner.choose_proactive_survival(state))
                with self.assertRaisesRegex(Replan, "开窗暂缓"):
                    drive(collect_leased(ex, state, lease), ex)
                opens.assert_called_once()

            clock.return_value = 160.0
            drive(planner.choose_proactive_survival(state).skill, ex, state)
            self.assertEqual((state.count("iron_ingot"), lease.count), (1, 2))
            clock.return_value = 161.0
            with patch.object(world, "window_view", side_effect=open_timeout()) as opens:
                with self.assertRaisesRegex(Replan, "window_timeout"):
                    drive(collect_leased(ex, state, lease), ex)
                opens.assert_called_once()
            self.assertEqual(book.ready_leases(now=220.9), [])
            self.assertEqual(book.ready_leases(now=221.0), [lease])

    def test_lost_furnace_after_backoff_is_removed_without_another_open(self):
        world = FurnaceWorld([])
        ex, state = world.session()
        book = lease_book_for(state)
        memo_for(state).record_station("furnace", FURNACE)
        planner = RulePlanner(target_goal="iron_tools")

        with patch.object(book, "_clock", return_value=100.0) as clock, patch.object(
            world, "window_view", side_effect=open_timeout(),
        ) as opens:
            book.register_lease(FURNACE, input_item="raw_iron", count=3, ready_at=0)
            with self.assertRaisesRegex(Replan, "window_timeout"):
                drive(planner.choose_proactive_survival(state).skill, ex, state)
            del world.blocks[FURNACE]
            clock.return_value = 160.0
            with self.assertRaisesRegex(Replan, "已不存在"):
                drive(planner.choose_proactive_survival(state).skill, ex, state)
            opens.assert_called_once()
            self.assertIsNone(planner.choose_proactive_survival(state))
        self.assertEqual(book.active_leases(), [])
        self.assertEqual(memo_for(state).stations("furnace"), [])
        self.assertEqual(world.ops(), [])

    def test_other_furnace_and_dimension_still_dispatch(self):
        world = FurnaceWorld([_station_view(output=1)])
        ex, state = world.session()
        book = lease_book_for(state)
        planner = RulePlanner(target_goal="iron_tools")
        other = (0, 64, 2)
        world.blocks[other] = "furnace"
        with patch.object(book, "_clock", return_value=100.0):
            timed_out = book.register_lease(FURNACE, input_item="raw_iron", count=3, ready_at=80)
            book.register_lease(other, input_item="raw_iron", count=1, ready_at=90)
            book.register_lease(FURNACE, dimension="the_nether", input_item="raw_iron", count=1, ready_at=90)
            with patch.object(world, "window_view", side_effect=open_timeout()), self.assertRaises(Replan):
                drive(planner.choose_proactive_survival(state).skill, ex, state)
            drive(planner.choose_proactive_survival(state).skill, ex, state)
            world.st["dimension"] = "the_nether"
            state.set_status(world.status())
            drive(planner.choose_proactive_survival(state).skill, ex, state)
        self.assertEqual([tuple(req["target"]["pos"]) for op, req in world.calls if op == "window_act"],
                         [other, FURNACE])
        self.assertEqual(book.active_leases(), [timed_out])

    def test_transport_and_safety_interrupts_do_not_start_window_backoff(self):
        def transport_timeout(*args, **kwargs):
            raise ApiError("network", "ReadTimeout: no HTTP response") from ReadTimeout()

        for error in (transport_timeout, ApiError("not_connected"), ApiError("bad_args", "invalid stop_on"),
                      ApiError("interrupted", "hurt", {"cause": "hurt"})):
            with self.subTest(error=error):
                world = FurnaceWorld([_station_view(output=3)])
                ex, state = world.session()
                book = lease_book_for(state)
                lease = book.register_lease(FURNACE, input_item="raw_iron", count=3, ready_at=0)
                planner = RulePlanner(target_goal="iron_tools")
                with patch.object(world, "window_view", side_effect=error) as opens, self.assertRaises(Replan):
                    drive(planner.choose_proactive_survival(state).skill, ex, state)
                opens.assert_called_once()
                self.assertEqual((lease.count, lease.pickup_failures), (3, 0))
                drive(planner.choose_proactive_survival(state).skill, ex, state)
                self.assertEqual(state.count("iron_ingot"), 3)

    def test_timeout_receipt_after_executor_preemption_does_not_start_window_backoff(self):
        world = FurnaceWorld([_station_view(output=3)])
        ex, state = world.session()
        book = lease_book_for(state)
        lease = book.register_lease(FURNACE, input_item="raw_iron", count=3, ready_at=0)

        def preempt_then_timeout(*args, **kwargs):
            ex.emergency("hurt")
            raise open_timeout()

        with patch.object(world, "window_view", side_effect=preempt_then_timeout) as opens:
            with self.assertRaises(Replan):
                drive(SmeltIron(collect_only=True), ex, state)
            opens.assert_called_once()
        self.assertEqual(book.ready_leases(), [lease])
        self.assertEqual((lease.count, lease.pickup_failures, world.ops()), (3, 0, []))

    def test_window_act_timeout_does_not_replay_take_or_defer_new_observation(self):
        world = FurnaceWorld([_station_view(output=3), _station_view()])
        ex, state = world.session()
        book = lease_book_for(state)
        book.register_lease(FURNACE, input_item="raw_iron", count=3, ready_at=0)
        planner = RulePlanner(target_goal="iron_tools")
        take = world.window_act

        def take_without_receipt(*args, **kwargs):
            take(*args, **kwargs)
            raise open_timeout()

        with patch.object(world, "window_act", side_effect=take_without_receipt) as acts:
            with self.assertRaisesRegex(Replan, "window_timeout"):
                drive(planner.choose_proactive_survival(state).skill, ex, state)
            acts.assert_called_once()
            with self.assertRaisesRegex(Replan, "熔炉租约输出槽为空，未取到铁锭"):
                drive(planner.choose_proactive_survival(state).skill, ex, state)
            acts.assert_called_once()
        self.assertEqual(state.count("iron_ingot"), 3)
        self.assertIsNone(book.get_lease(FURNACE))
