"""Offline coverage of first-ingot collection, shared slots, and asynchronous retrieval."""
from __future__ import annotations

import math
import time
import unittest
from unittest.mock import patch

from mcagent.client import ApiError
from mcagent.loop import LoopConfig, MainLoop
from mcagent.loop.goals import GOAL_MAP
from mcagent.loop.policy import CampaignPlanner, RulePlanner
from mcagent.runtime import EnvBlocked, Replan
from mcagent.skills import nav
from mcagent.skills.base import _COOLDOWN
from mcagent.skills.furnace import load_furnace
from mcagent.skills.furnace_lease import collect_leased, lease_book_for
from mcagent.skills.iron import SmeltIron, _collect_station, has_active_iron_lease, has_ready_iron_lease
from mcagent.skills.mine_return import record_mine_trail
from mcagent.skills.sightline import block_cell
from mcagent.skills.t2_overworld import _smelt_copper_ingots
from mcagent.skills.testing import drive
from mcagent.skills.world_memo import memo_for
from test_stage2_alt_routes import _AltIronWorld, _station_view
from test_safety_intent_loop import _MockEmergencyEscape

FURNACE = (2, 64, 0)


class FurnaceWorld(_AltIronWorld):
    def __init__(self, views, *, items=None, completed=False, pos=(0.5, 64.0, 0.5)):
        super().__init__(items={"raw_iron": 5, "coal": 1} if items is None else items,
                         blocks={FURNACE: "furnace"}, views=views, pos=pos)
        self.completed = completed
        self.event_log = []

    def wait_ready(self, timeout=120):
        return self.status()

    def events(self, since=0, limit=100):
        batch = [e for e in self.event_log if e["seq"] > since][:limit]
        return {"events": batch, "last_seq": batch[-1]["seq"] if batch else since}

    def mob_attack(self):
        self.st.update(health=17, nearest_hostile={"id": 42, "name": "zombie", "dist": 4})
        self.event_log.append({"seq": len(self.event_log) + 1, "type": "hurt", "source": "mob_attack",
                               "health": 17, "damage": 3})

    def find_blocks(self, types=None, radius=16, limit=20, *, properties=None, mature=None):
        return super().find_blocks(types, radius, limit)

    def advancements(self, **kwargs):
        return {"ready": True, "advancements": [
            {"id": "minecraft:story/smelt_iron", "status": "completed"},
        ] if self.completed else []}

    def ops(self):
        return [req["ops"][0] for op, req in self.calls if op == "window_act"]

    def move_to_observed_stance(self, *args, pos, rng, timeout, **kwargs):
        assert 0 < timeout <= 24.0
        # The range goal stops on a neighboring floor, not inside the furnace.
        landing = (3.5, 64.0, 0.5) if rng == 2 and block_cell(pos) == FURNACE else pos
        x, y, z = block_cell(landing)
        assert self.blocks.get((x, y - 1, z)) == "stone", landing
        assert (x, y, z) not in self.blocks and (x, y + 1, z) not in self.blocks, landing
        self.calls.append(("move_to", {"pos": list(pos)}))
        self.st["pos"] = list(landing)
        return {"pos": list(landing)}


def food_residue():
    view = _station_view()
    view["sections"]["output"] = [{"name": "cooked_beef", "count": 2}]
    return view


class NightDiamondIronPickupTests(unittest.TestCase):
    def setUp(self):
        class DiamondFurnaceWorld(FurnaceWorld):
            def inventory(self, timeout=10):
                inv = super().inventory(timeout)
                for row in inv["items"]:
                    if row["name"] == "iron_pickaxe":
                        row["durability"] = [250, 250]
                return inv

        self.enterContext(patch.dict(_COOLDOWN, clear=True))
        self.now = 100.0
        self.planner = CampaignPlanner(strategy="legacy", clock=lambda: self.now)
        self.world = DiamondFurnaceWorld(
            [_station_view(output=3)],
            items={"iron_pickaxe": 2, "shield": 1, "stone_sword": 1},
        )
        self.world.st.update(dimension="overworld", is_day=False, time_of_day=16000)
        self.ex, self.state = self.world.session()
        # Both the furnace stance and the far end are in a known mine at night.
        record_mine_trail(
            self.state,
            [(0.5, 67 - step, -2.5 + step) for step in range(3)] + [(x + 0.5, 64, 0.5) for x in range(10)],
            scope=self.state.world_scope(),
        )
        self.book = lease_book_for(self.state)
        self.enterContext(patch.object(self.book, "_clock", side_effect=lambda: self.now))

    def lease(self, *, pos=FURNACE, eta=7.0, dimension="overworld"):
        return self.book.register_lease(
            pos, input_item="raw_iron", count=3, ready_at=self.now + eta, dimension=dimension,
        )

    def select(self):
        return self.planner.select(self.state, [])

    def test_wait_then_collect_iron_before_departing_for_diamonds(self):
        self.lease()
        wait = self.select()
        self.assertIsNone(wait.skill)
        self.assertEqual(wait.source, "idle")
        self.assertFalse(wait.cooldown_blocked)
        self.now += 7
        pickup = self.select().skill
        self.assertEqual(pickup.name, "smelt_iron")
        self.assertTrue(pickup.args["collect_only"])
        drive(pickup, self.ex, self.state)
        self.assertEqual(self.state.count("iron_ingot"), 3)
        self.assertEqual(self.select().skill.name, "mine_diamond")

    def test_ineligible_lease_does_not_hold_deep_mining(self):
        cases = (
            {"pos": (8, 64, 0)}, {"pos": (2, 61, 0)}, {"eta": 12.1},
            {"dimension": "the_nether"},
        )
        for kwargs in cases:
            with self.subTest(lease=kwargs):
                lease = self.lease(**kwargs)
                self.assertEqual(self.select().skill.name, "mine_diamond")
                self.book.complete_lease(lease.pos, dimension=lease.dimension)

    def test_route_miss_or_pickup_backoff_does_not_hold_deep_mining(self):
        lease = self.lease()
        self.assertIsNone(self.select().skill)
        self.book.record_iron_window_timeout(lease)
        self.assertEqual(self.select().skill.name, "mine_diamond")

        lease = self.lease()
        self.book.record_iron_pickup_failure(lease, origin=(0, 64, 0))
        self.now += 110  # The batch is mature, but departure should not wait on the failed route.
        self.assertEqual(self.select().skill.name, "mine_diamond")

        self.lease()
        self.book.record_iron_approach_failure(FURNACE, dimension="overworld", origin=(0, 64, 0))
        self.assertEqual(self.select().skill.name, "mine_diamond")

    def test_furnace_skill_cooldown_does_not_hold_deep_mining(self):
        self.lease()
        SmeltIron(collect_only=True).mark_failed(cooldown_s=60)
        self.assertEqual(self.select().skill.name, "mine_diamond")

    def test_partial_pickup_cannot_extend_the_departure_wait_budget(self):
        self.lease(eta=12)
        self.assertIsNone(self.select().skill)
        self.now += 11.5
        self.world.views = [_station_view(input_count=2, output=1)]
        pickup = self.select().skill
        self.assertTrue(pickup.args["collect_only"])
        drive(pickup, self.ex, self.state)
        self.assertEqual(self.state.count("iron_ingot"), 1)
        self.assertIsNone(self.select().skill)
        self.now += 0.5
        self.assertEqual(self.select().skill.name, "mine_diamond")
        self.assertEqual(self.select().skill.name, "mine_diamond")

    def test_walking_out_of_pickup_neighborhood_ends_the_wait(self):
        self.lease()
        self.assertIsNone(self.select().skill)
        self.world.st["pos"] = [9.5, 64.0, 0.5]
        self.state.set_status(self.world.status())
        self.assertEqual(self.select().skill.name, "mine_diamond")

    def test_local_craft_and_sudden_hazard_take_priority_over_wait(self):
        self.lease()
        self.assertIsNone(self.select().skill)
        self.world.items.update(iron_pickaxe=1, iron_ingot=3, stick=2, crafting_table=1)
        self.state.set_inventory(self.world.inventory())
        craft = self.select().skill
        self.assertEqual((craft.name, craft.args["item"]), ("craft_iron_gear", "bucket"))

        self.world.st["in_lava"] = True
        self.state.set_status(self.world.status())
        escape = self.select()
        self.assertTrue(escape.safety_escape)
        self.assertEqual(escape.skill.name, "emergency_escape")


class HybridFurnaceTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("mcagent.skills.iron.POLL_SECONDS", 0.01))

    def test_first_batch_clears_leftover_food_then_takes_first_ingot(self):
        world = FurnaceWorld([
            food_residue(), _station_view(), _station_view(input_count=5),
            _station_view(input_count=4, output=1),
        ])
        ex, state = world.session()
        # Omit async_lease as the normal story goal does.
        skill = SmeltIron(**{**GOAL_MAP["smelt_iron"].args_dict, "count": 5})
        drive(skill, ex, state)
        self.assertEqual(world.ops(), [
            {"op": "take", "from": "output", "item": "cooked_beef", "count": 2},
            {"op": "put", "to": "input", "item": "raw_iron", "count": 5},
            {"op": "put", "to": "fuel", "item": "coal", "count": 1},
            {"op": "take", "from": "output", "item": "iron_ingot", "count": 1},
        ])
        self.assertEqual((state.count("cooked_beef"), state.count("iron_ingot")), (2, 1))
        lease, = lease_book_for(state).active_leases(dimension="overworld")
        self.assertEqual(lease.count, 4)
        self.assertEqual(lease.ready_at - lease.started_at, 50)
        self.assertEqual(skill.verify_done(state, {}), "")

    def test_first_ingot_wait_yields_on_new_melee_before_reopening_or_taking(self):
        for first_poll in (_station_view(input_count=5), _station_view(input_count=4, output=1)):
            with self.subTest(out=first_poll["sections"]["output"]):
                world = FurnaceWorld([_station_view(), first_poll, _station_view(input_count=4, output=1)])
                ex, state = world.session()
                book = lease_book_for(state)
                view = world.window_view
                in_flight = []

                def struck_after_first_poll(*args, **kwargs):
                    receipt = view(*args, **kwargs)
                    if len(world.views) == 1:
                        lease = book.get_lease(FURNACE)
                        in_flight.append((lease, lease.count, lease.ready_at))
                        world.mob_attack()
                    return receipt

                with patch.object(world, "window_view", side_effect=struck_after_first_poll):
                    with self.assertRaisesRegex(Replan, "熔炼等待.*近战"):
                        drive(SmeltIron(count=5), ex, state)

                self.assertEqual([op for op, _ in world.calls if op.startswith("window_")],
                                 ["window_view", "window_act", "window_act", "window_view"])
                lease, count, ready_at = in_flight[0]
                self.assertIs(book.get_lease(FURNACE), lease)
                self.assertEqual((lease.count, lease.ready_at), (count, ready_at))
                self.assertEqual(state.safety_intent["kind"], "flee")

    def test_urgent_safety_signal_wakes_nonleased_wait_and_leaves_batch_for_recovery(self):
        world = FurnaceWorld([_station_view(), _station_view(input_count=5), _station_view(output=5)])
        ex, state = world.session()

        def signal_during_wait(timeout):
            state.set_safety_intent({"kind": "flee", "severity": "urgent", "why": "近身苦力怕"})
            return True

        with patch.object(state._safety_wake, "wait", side_effect=signal_during_wait):
            with self.assertRaisesRegex(Replan, "熔炼等待.*安全"):
                drive(SmeltIron(count=5, async_lease=False), ex, state)
        self.assertEqual([op for op, _ in world.calls if op.startswith("window_")],
                         ["window_view", "window_act", "window_act", "window_view"])
        self.assertEqual(lease_book_for(state).active_leases(), [])

        state.set_safety_intent(None)
        drive(SmeltIron(count=5, async_lease=False), ex, state)
        self.assertEqual([op["op"] for op in world.ops()], ["put", "put", "take"])
        self.assertEqual(state.count("iron_ingot"), 5)

    def test_old_unread_melee_is_not_treated_as_a_hit_during_this_batch(self):
        world = FurnaceWorld([_station_view(), _station_view(input_count=5), _station_view(input_count=4, output=1)])
        ex, state = world.session()
        state.drain(world)
        world.mob_attack()

        drive(SmeltIron(count=5), ex, state)

        self.assertEqual(state.count("iron_ingot"), 1)
        self.assertEqual(lease_book_for(state).get_lease(FURNACE).count, 4)

    def test_wait_timeout_rechecks_melee_and_current_hostile_distance_before_opening(self):
        for dist in (5, 5.1):
            with self.subTest(dist=dist):
                world = FurnaceWorld([_station_view(), _station_view(input_count=5),
                                      _station_view(input_count=4, output=1)])
                ex, state = world.session()

                def hit_without_signal(timeout):
                    world.mob_attack()
                    world.st["nearest_hostile"]["dist"] = dist
                    return False

                with patch.object(state._safety_wake, "wait", side_effect=hit_without_signal):
                    if dist == 5:
                        with self.assertRaisesRegex(Replan, "熔炼等待.*近战"):
                            drive(SmeltIron(count=5), ex, state)
                    else:
                        drive(SmeltIron(count=5), ex, state)
                self.assertEqual(sum(op == "window_view" for op, _ in world.calls), 2 if dist == 5 else 3)
                self.assertEqual(state.count("iron_ingot"), 0 if dist == 5 else 1)

    def test_main_loop_hands_off_to_escape_without_furnace_failure(self):
        world = FurnaceWorld([_station_view(), _station_view(input_count=5), _station_view(input_count=4, output=1)])
        ex, state = world.session()
        view = world.window_view

        def struck_after_first_poll(*args, **kwargs):
            receipt = view(*args, **kwargs)
            if len(world.views) == 1:
                world.mob_attack()
            return receipt

        planner = CampaignPlanner(mode="focus", focus_skill="smelt_iron", focus_args={"count": 5},
                                  registry={"smelt_iron": SmeltIron, "emergency_escape": _MockEmergencyEscape},
                                  min_verified="offline", target_goal="smelt_iron")
        loop = MainLoop(world, state, ex, planner,
                        config=LoopConfig(mode="focus", max_steps=5, max_seconds=2, enable_monitor=False, enable_mob_relog=False,
                                          enable_roadside_scan=False), log=lambda *_: None)
        with patch.object(world, "window_view", side_effect=struck_after_first_poll), patch.dict(_COOLDOWN, clear=True):
            result = loop.run()
            self.assertNotIn(SmeltIron.furnace_scope, _COOLDOWN)
        self.assertEqual([op for op, _ in world.calls if op.startswith("window_") or op == "move_to"],
                         ["window_view", "window_act", "window_act", "window_view", "move_to"])
        self.assertEqual(result.skills_replan, 0)
        self.assertFalse(planner.rules.ep_goal_fails)
        self.assertEqual(lease_book_for(state).get_lease(FURNACE).count, 5)

    def test_mixed_fuels_load_all_ten_before_returning_for_async_pickup(self):
        world = FurnaceWorld(
            [_station_view(), _station_view(input_count=8), _station_view(output=8), _station_view()],
            items={"raw_iron": 10, "coal": 1, "oak_planks": 2},
        )
        ex, state = world.session()
        book = lease_book_for(state)
        with patch.object(book, "_clock", return_value=100.0) as clock:
            drive(SmeltIron(count=10), ex, state)
            self.assertEqual(state.count("raw_iron"), 0)
            self.assertEqual(state.count("iron_ingot"), 8)
            lease, = book.active_leases()
            self.assertEqual((lease.pos, lease.count), (FURNACE, 2))
            self.assertTrue(has_active_iron_lease(state))
            self.assertFalse(has_ready_iron_lease(state))

            world.views = [_station_view(output=2)]
            clock.return_value = lease.ready_at
            self.assertTrue(has_ready_iron_lease(state))
            drive(SmeltIron(collect_only=True), ex, state)

        self.assertEqual(state.count("iron_ingot"), 10)
        self.assertFalse(has_active_iron_lease(state))
        self.assertEqual(world.ops(), [
            {"op": "put", "to": "input", "item": "raw_iron", "count": 8},
            {"op": "put", "to": "fuel", "item": "coal", "count": 1},
            {"op": "take", "from": "output", "item": "iron_ingot", "count": 8},
            {"op": "put", "to": "input", "item": "raw_iron", "count": 2},
            {"op": "put", "to": "fuel", "item": "oak_planks", "count": 2},
            {"op": "take", "from": "output", "item": "iron_ingot", "count": 2},
        ])
        self.assertEqual([req["target"]["pos"] for op, req in world.calls if op == "window_act"],
                         [list(FURNACE)] * len(world.ops()))

    def test_later_batch_needs_no_output_poll(self):
        for ingots, completed in ((1, False), (0, True)):
            with self.subTest(ingots=ingots, completed=completed):
                world = FurnaceWorld([_station_view()], completed=completed,
                                     items={"raw_iron": 5, "coal": 1, "iron_ingot": ingots})
                ex, state = world.session()
                skill = SmeltIron(count=5)
                drive(skill, ex, state)
                self.assertEqual(sum(op == "window_view" for op, _ in world.calls), 1)
                self.assertEqual([op["op"] for op in world.ops()], ["put", "put"])
                self.assertEqual(state.count("iron_ingot"), ingots)
                book = lease_book_for(state)
                lease, = book.active_leases()
                self.assertEqual(lease.count, 5)
                before = {"iron_ingot": ingots}
                self.assertEqual(skill.verify_done(state, before), "")
                self.assertTrue(SmeltIron(count=5).verify_done(state, before))
                book.complete_lease(lease.pos, dimension=lease.dimension)
                self.assertTrue(skill.verify_done(state, before))

    def test_full_inventory_leaves_output_and_raw_unmodified(self):
        world = FurnaceWorld([food_residue()])
        ex, state = world.session()

        def cannot_take(target, ops, **kwargs):
            if ops[0].get("from") == "output":
                raise ApiError("inventory_full", "no fit")
            self.fail(f"changed furnace despite full output: {ops}")

        world.window_act = cannot_take
        with self.assertRaisesRegex(Replan, "inventory_full"):
            drive(load_furnace(ex, state, {"pos": list(FURNACE)}, raw_item="raw_iron", raw_count=5,
                               fuel_item="coal", fuel_count=1, output_item="iron_ingot"), ex, state)
        self.assertEqual(state.count("raw_iron"), 5)
        self.assertEqual(world.last_view["sections"]["output"], food_residue()["sections"]["output"])

    def test_pickup_preempts_target_and_ignores_earlier_distant_lease(self):
        start = (19.5, 64.0, 0.5)
        world = FurnaceWorld([_station_view(output=4)], pos=start)
        world.blocks.update({(x, 63, 0): "stone" for x in range(10, 20)})
        ex, state = world.session()
        book = lease_book_for(state)
        with (patch.object(book, "_clock", return_value=100.0),
              patch.object(world, "move_to", side_effect=world.move_to_observed_stance)):
            book.register_lease((90, 64, 0), input_item="raw_iron", count=4, ready_at=90)
            nearby = book.register_lease(FURNACE, input_item="raw_iron", count=4, ready_at=102.5)
            planner = CampaignPlanner(target_goal="iron_tools")
            self.assertIsNone(planner.rules.choose_proactive_survival(state))
            nearby.ready_at = 102.0
            decision = planner.select(state, [])
            self.assertTrue(decision.skill.args["collect_only"])
            steps = drive(decision.skill, ex, state)
        moves = [s for s in steps if s["op"] == "move_to"]
        self.assertGreater(len(moves), 1)
        self.assertEqual(block_cell(moves[-1]["pos"]), FURNACE)
        previous = start
        for hop in moves:
            self.assertLessEqual(math.dist(previous, hop["pos"]), 10.0)
            previous = hop["result"]["pos"]
        self.assertEqual(state.pos, [3.5, 64.0, 0.5])
        self.assertEqual(world.ops(), [{"op": "take", "from": "output", "item": "iron_ingot", "count": 4}])
        self.assertEqual(state.count("iron_ingot"), 4)
        self.assertEqual([lease.pos for lease in book.active_leases()], [(90, 64, 0)])

    def test_destroyed_station_stops_priority_pickup_on_first_attempt(self):
        missing_target = "containerToOpen is neither a block nor an entity"
        for error in (None, ApiError("bad_args", missing_target)):
            with self.subTest(error=error):
                world = FurnaceWorld([])
                ex, state = world.session()
                book = lease_book_for(state)
                book.register_lease(FURNACE, input_item="raw_iron", count=5, ready_at=0)
                other = book.register_lease(FURNACE, dimension="the_nether", input_item="raw_iron", count=1)
                memo = memo_for(state)
                memo.record_station("furnace", FURNACE)
                memo.record_station("furnace", FURNACE, dimension="the_nether")
                if error is None:
                    del world.blocks[FURNACE]
                planner = RulePlanner(target_goal="iron_tools")
                with patch.object(world, "window_view", side_effect=error) as open_window:
                    with self.assertRaises(Replan):
                        drive(planner.choose_proactive_survival(state).skill, ex, state)
                    self.assertEqual(open_window.call_count, int(error is not None))
                self.assertIsNone(planner.choose_proactive_survival(state))
                self.assertEqual(book.active_leases(), [other])
                self.assertEqual(memo.stations("furnace"), [])
                self.assertEqual(memo.stations("furnace", dimension="the_nether"), [FURNACE])

    def test_unknown_block_or_other_bad_args_does_not_discard_batch(self):
        for source, error in (("get_block", ApiError("not_loaded")),
                              ("window_view", ApiError("bad_args", "invalid stop_on"))):
            with self.subTest(source=source):
                world = FurnaceWorld([])
                ex, state = world.session()
                book = lease_book_for(state)
                lease = book.register_lease(FURNACE, input_item="raw_iron", count=5)
                memo_for(state).record_station("furnace", FURNACE)
                with patch.object(world, source, side_effect=error):
                    with self.assertRaises(Replan):
                        drive(collect_leased(ex, state, lease), ex)
                self.assertIs(book.get_lease(FURNACE), lease)
                self.assertEqual(memo_for(state).stations("furnace"), [FURNACE])

    def test_iron_collection_rechecks_station_before_post_take_view(self):
        world = FurnaceWorld([])
        ex, state = world.session()
        memo_for(state).record_station("furnace", FURNACE)
        take = world.window_act

        def take_then_break(*args, **kwargs):
            receipt = take(*args, **kwargs)
            del world.blocks[FURNACE]
            return receipt

        with patch.object(world, "window_act", side_effect=take_then_break), self.assertRaises(Replan):
            drive(_collect_station(ex, state, {"pos": list(FURNACE)}, item="iron_ingot",
                                   view=_station_view(output=1)), ex)
        self.assertEqual(world.items.get("iron_ingot"), 1)
        self.assertNotIn("window/view", ex.acts)
        self.assertEqual(memo_for(state).stations("furnace"), [])

    def test_early_arrival_takes_available_iron_then_yields_until_final_ingot(self):
        world = FurnaceWorld([_station_view(input_count=1, output=3), _station_view(output=1)])
        ex, state = world.session()
        book = lease_book_for(state)
        planner = RulePlanner(target_goal="iron_tools")
        with patch.object(book, "_clock", return_value=100.0) as clock:
            lease = book.register_lease(FURNACE, input_item="raw_iron", count=4, ready_at=101.5)
            decision = planner.choose_proactive_survival(state)
            self.assertIsNotNone(decision)
            drive(decision.skill, ex, state)
            self.assertEqual((state.count("iron_ingot"), lease.count), (3, 1))
            self.assertIsNone(planner.choose_proactive_survival(state))
            clock.return_value = 104.0
            drive(planner.choose_proactive_survival(state).skill, ex, state)
        self.assertEqual([op["count"] for op in world.ops()], [3, 1])
        self.assertEqual(state.count("iron_ingot"), 4)
        self.assertEqual(book.active_leases(), [])

    def test_two_stalled_pickups_release_lease_and_stop_priority_dispatch(self):
        world = FurnaceWorld([_station_view()], items={
            "raw_iron": 4, "coal": 1, "iron_ingot": 1, "furnace": 1,
        }, pos=(8.5, 64, 0.5))
        ex, state = world.session()
        book = lease_book_for(state)
        planner = RulePlanner(target_goal="iron_tools")
        memo = memo_for(state)
        memo.record_station("furnace", FURNACE)
        with (patch.object(book, "_clock", return_value=100.0) as clock,
              patch("mcagent.runtime.time", wraps=time) as executor_clock,
              patch.object(world, "move_to", side_effect=ApiError("stalled", "stalled_early")) as move):
            # Expire both the lease retry and the Executor's same-origin stall cache.
            executor_clock.monotonic.side_effect = lambda: time.monotonic() + clock.return_value - 100.0
            lease = book.register_lease(FURNACE, input_item="raw_iron", count=4, ready_at=100.0)
            for attempt in range(2):
                decision = planner.choose_proactive_survival(state)
                self.assertIsNotNone(decision)
                self.assertTrue(decision.skill.args["collect_only"])
                with self.assertRaisesRegex(Replan, "stalled_early"):
                    drive(decision.skill, ex, state)
                self.assertIsNone(planner.choose_proactive_survival(state))
                if attempt == 0:
                    self.assertIs(book.get_lease(FURNACE), lease)
                    clock.return_value = 219.9
                    world.st["pos"] = [9.5, 64, 0.5]
                    state.set_status(world.status())
                    self.assertFalse(has_ready_iron_lease(state))
                    self.assertTrue(SmeltIron().can_start(state))
                    world.st["pos"] = [8.5, 64, 0.5]
                    state.set_status(world.status())
                    clock.return_value = 220.0
            self.assertIsNone(book.get_lease(FURNACE))
            self.assertIsNone(planner.choose_proactive_survival(state))
            self.assertTrue(SmeltIron().can_start(state))
            world.views[:] = [_station_view(), _station_view(output=4), _station_view()]
            drive(SmeltIron(count=4), ex, state)
            clock.return_value = 459.9
            self.assertTrue(book.iron_approach_deferred(FURNACE, dimension="overworld", origin=(8, 64, 0)))
            clock.return_value = 460.0
            self.assertFalse(book.iron_approach_deferred(FURNACE, dimension="overworld", origin=(8, 64, 0)))
        self.assertEqual(move.call_count, 2)
        local, = [tuple(req["pos"]) for op, req in world.calls if op == "place"]
        self.assertNotEqual(local, FURNACE)
        self.assertEqual(world.ops(), [
            {"op": "put", "to": "input", "item": "raw_iron", "count": 4},
            {"op": "put", "to": "fuel", "item": "coal", "count": 1},
            {"op": "take", "from": "output", "item": "iron_ingot", "count": 4},
        ])
        self.assertEqual([tuple(req["target"]["pos"]) for op, req in world.calls if op == "window_act"],
                         [local, local, local])
        self.assertIn(FURNACE, memo.stations("furnace"))
        self.assertEqual(world.blocks[FURNACE], "furnace")
        self.assertEqual(state.count("iron_ingot"), 5)

    def test_collect_lease_six_steps_up_from_unrecorded_side_branch(self):
        target = (7, 70, 0)
        for interrupted in (False, True):
            with self.subTest(interrupted=interrupted):
                world = FurnaceWorld([_station_view(output=4)], pos=(0.5, 64, 1.4), items={})
                world.blocks.clear()
                world.blocks[0, 63, 1] = "stone"
                world.blocks.update({(x, 63 + x, 0): "stone" for x in range(7)})
                world.blocks.update({(x, 67 + x, 0): "stone" for x in range(7)})
                world.blocks[target] = "furnace"
                ex, state = world.session()
                book = lease_book_for(state)
                lease = book.register_lease(target, input_item="raw_iron", count=4, ready_at=0)
                # The spine was recorded, but the bot is on an unrecorded side tread.
                spine = [(x + 0.5, 64 + x, 0.5) for x in range(6, -1, -1)]
                record_mine_trail(state, spine, scope=state.world_scope())

                def walk_stairs(*args, pos, rng, **kwargs):
                    if not 0 < pos[1] - world.st["pos"][1] <= 2:
                        raise ApiError("path_not_found", "这段阶梯太高，无法一次走完")
                    if interrupted:
                        raise ApiError("interrupted", "hurt")
                    landing = spine[0] if rng == 2 and block_cell(pos) == target else tuple(pos)
                    self.assertIn(landing, spine)
                    return world.move_to_observed_stance(pos=landing, rng=0, **kwargs)

                with (patch.object(world, "move_to", side_effect=walk_stairs),
                      patch.object(world, "control", create=True, return_value={"pos": list(state.pos)}),
                      patch("mcagent.skills.reach_check.nav_control.available", return_value=True)):
                    if interrupted:
                        with self.assertRaisesRegex(Replan, "interrupted"):
                            drive(SmeltIron(collect_only=True), ex, state)
                        self.assertEqual(lease.pickup_failures, 0)
                        self.assertEqual(world.ops(), [])
                    else:
                        drive(SmeltIron(collect_only=True), ex, state)
                        self.assertEqual(state.pos, list(spine[0]))
                        self.assertEqual(state.count("iron_ingot"), 4)
                        self.assertIsNone(book.get_lease(target))
                        self.assertEqual(world.ops(), [
                            {"op": "take", "from": "output", "item": "iron_ingot", "count": 4},
                        ])
                self.assertTrue({"dig", "place"}.isdisjoint(ex.acts))

    def test_cross_layer_lease_does_not_go_direct_when_segments_fail(self):
        for failure_mode in ("blacklist", "no_waypoint"):
            with self.subTest(failure_mode=failure_mode):
                world = FurnaceWorld([_station_view(output=4)], pos=(3.5, 92, 0.5))
                ex, state = world.session()
                book = lease_book_for(state)
                lease = book.register_lease(FURNACE, input_item="raw_iron", count=4, ready_at=0.0)
                if failure_mode == "blacklist":
                    nav._blacklist_hop(state, "overworld", FURNACE, FURNACE)
                with patch.object(world, "move_to") as move, self.assertRaises(EnvBlocked):
                    drive(SmeltIron(collect_only=True), ex, state)
                move.assert_not_called()
                self.assertEqual(world.ops(), [])
                self.assertEqual(lease.pickup_failures, 1)

    def test_same_layer_lease_gateway_retry_respects_deadline_and_timeout_cap(self):
        for elapsed in (6.0, 18.0):
            with self.subTest(elapsed=elapsed):
                world = FurnaceWorld([_station_view(output=4)], pos=(20.5, 64, 0.5))
                ex, state = world.session()
                lease_book_for(state).register_lease(FURNACE, input_item="raw_iron", count=4, ready_at=0.0)
                now = 100.0

                def blocked(*args, **kwargs):
                    nonlocal now
                    now += elapsed
                    yield from ()
                    raise nav.SegmentedRouteLimit("分段移动耗尽路点或时间预算")

                with (patch.object(nav, "move_segmented", side_effect=blocked),
                      patch("mcagent.skills.iron.time", wraps=time) as iron_clock,
                      patch("mcagent.skills.reach_check.monotonic", side_effect=lambda: now),
                      patch.object(world, "move_to", side_effect=world.move_to_observed_stance) as move):
                    iron_clock.monotonic.side_effect = lambda: now
                    if elapsed == 18.0:
                        with self.assertRaises(EnvBlocked):
                            drive(SmeltIron(collect_only=True), ex, state)
                        move.assert_not_called()
                    else:
                        drive(SmeltIron(collect_only=True), ex, state)
                        move.assert_called_once()
                        self.assertEqual(move.call_args.kwargs["timeout"], 10.0)
                        self.assertEqual(state.count("iron_ingot"), 4)

    def test_cached_pickup_route_miss_does_not_spend_lease_failure_budget(self):
        world = FurnaceWorld([_station_view()], pos=(8.5, 64, 0.5))
        ex, state = world.session()
        book = lease_book_for(state)
        lease = book.register_lease(FURNACE, input_item="raw_iron", count=4, ready_at=0.0)

        def cached_miss(_ex, _state, target, **kwargs):
            self.assertEqual(tuple(target), FURNACE)
            yield from ()
            return {"ok": False, "reason": "unreachable_recent", "msg": "最近不可达"}

        with patch("mcagent.skills.iron.move_or_fallback", side_effect=cached_miss):
            with self.assertRaises(EnvBlocked) as blocked:
                drive(SmeltIron(collect_only=True), ex, state)
        self.assertEqual(blocked.exception.missing_predicate, "leased_furnace_reachable")
        self.assertEqual(blocked.exception.wake_on, "cooldown")
        self.assertIs(book.get_lease(FURNACE), lease)
        self.assertEqual((lease.pickup_failures, lease.ready_at), (0, 0.0))
        self.assertEqual(ex.acts, [])

    def test_stalled_observed_and_known_furnaces_fall_through_in_one_dispatch(self):
        known_bad, known_good = (26, 64, 0), (28, 64, 0)
        world = FurnaceWorld([_station_view()], items={"raw_iron": 4, "coal": 1, "iron_ingot": 1},
                             pos=(8.5, 64, 0.5))
        world.blocks.update({known_bad: "furnace", known_good: "furnace"})
        ex, state = world.session()
        memo = memo_for(state)
        for pos in (FURNACE, known_bad, known_good):
            memo.record_station("furnace", pos)
        move = world.move_to

        def try_move(*args, **kwargs):
            target = tuple(kwargs["pos"])
            if target == known_bad:
                # A nominally successful move that stopped short of interaction range.
                return {"pos": list(world.st["pos"])}
            if target != known_good:
                raise ApiError("stalled", "stalled_early")
            return move(*args, **kwargs)

        with patch.object(world, "move_to", side_effect=try_move) as attempts:
            drive(SmeltIron(count=4), ex, state)
        self.assertEqual([tuple(c.kwargs["pos"]) for c in attempts.call_args_list],
                         [FURNACE, known_bad, known_good])
        self.assertEqual([tuple(req["target"]["pos"]) for op, req in world.calls if op == "window_act"],
                         [known_good, known_good])
        self.assertCountEqual(memo.stations("furnace"), [FURNACE, known_bad, known_good])

    def test_normal_route_failure_recovers_old_output_after_reach_move_expiry_or_dimension_change(self):
        for reason, start, new_start, delta, dimension, should_move in (
            ("sightline", (8.5, 64, 0.5), (5.5, 64, 0.5), 0, "overworld", False),
            ("vertical departure", (13.5, 64, 0.5), (13.5, 70, 0.5), 0, "overworld", True),
            ("expiry", (8.5, 64, 0.5), (8.5, 64, 0.5), 120, "overworld", True),
            ("dimension", (8.5, 64, 0.5), (8.5, 64, 0.5), 0, "the_nether", True),
        ):
            with self.subTest(reason=reason):
                world = FurnaceWorld([_station_view(output=4)], pos=start,
                                     items={"raw_iron": 4, "coal": 1, "iron_ingot": 1})
                ex, state = world.session()
                book = lease_book_for(state)
                memo_for(state).record_station("furnace", FURNACE)
                with patch.object(book, "_clock", return_value=100.0) as clock:
                    with patch.object(world, "move_to", side_effect=ApiError("path_not_found")) as move:
                        with self.assertRaises(EnvBlocked) as blocked:
                            drive(SmeltIron(count=4), ex, state)
                        self.assertEqual(blocked.exception.wake_on, "cell_or_inventory_changed")
                        world.st["pos"] = [start[0], 69, start[2]]  # Still within six 3D feet cells.
                        clock.return_value = 219.0
                        with self.assertRaises(EnvBlocked):
                            drive(SmeltIron(count=4), ex, state)
                        self.assertEqual(move.call_count, 1)
                        world.items.pop("raw_iron")
                        with self.assertRaisesRegex(Replan, "缺石镐"):
                            drive(SmeltIron(count=4), ex, state)
                        self.assertEqual(move.call_count, 1)
                    world.st.update(pos=list(new_start), dimension=dimension)
                    clock.return_value = 100.0 + (delta or 119)
                    if reason == "vertical departure":
                        # This stance can descend in bounded observed hops, not one blind six-block drop.
                        stairs = (64, 64, 65, 65, 66, 66, 67, 67, 68, 69, 70)
                        world.blocks.update({(x, y - 1, 0): "stone" for x, y in enumerate(stairs, start=3)})
                        world.invalidate_block_cache(full=True)
                    with patch.object(world, "move_to", side_effect=world.move_to_observed_stance):
                        drive(SmeltIron(count=4), ex, state)
                destinations = [block_cell(req["pos"]) for op, req in world.calls if op == "move_to"]
                if reason == "vertical departure":
                    self.assertEqual(destinations, [(9, 67, 0), FURNACE])
                else:
                    self.assertEqual(destinations, [FURNACE] if should_move else [])
                self.assertEqual(state.pos, [3.5, 64.0, 0.5] if should_move else list(new_start))
                self.assertEqual(state.count("iron_ingot"), 5)
                self.assertEqual(world.ops(), [{"op": "take", "from": "output", "item": "iron_ingot", "count": 4}])

    def test_normal_approach_interruption_does_not_switch_candidates_or_poison_route(self):
        for failure in (ApiError("interrupted", "hurt"), ApiError("not_connected"),
                        {"interrupted_by": "hurt", "pos": [8.5, 64, 0.5]}):
            with self.subTest(failure=failure):
                world = FurnaceWorld([_station_view()], pos=(8.5, 64, 0.5),
                                     items={"raw_iron": 4, "coal": 1, "iron_ingot": 1, "furnace": 1})
                ex, state = world.session()
                with patch.object(world, "move_to", side_effect=[failure]) as move:
                    with self.assertRaises(Replan):
                        drive(SmeltIron(count=4), ex, state)
                    move.assert_called_once()
                self.assertFalse(any(op in ("place", "window_view") for op, _ in world.calls))
                drive(SmeltIron(count=4), ex, state)
                self.assertEqual([tuple(req["pos"]) for op, req in world.calls if op == "move_to"], [FURNACE])
                self.assertEqual([tuple(req["target"]["pos"]) for op, req in world.calls if op == "window_act"],
                                 [FURNACE, FURNACE])

    def test_partial_pickup_resets_route_failure_streak(self):
        start = (12.5, 64, 0.5)
        world = FurnaceWorld([_station_view(input_count=1, output=3)], pos=start)
        ex, state = world.session()
        book = lease_book_for(state)
        with patch.object(book, "_clock", return_value=100.0) as clock:
            lease = book.register_lease(FURNACE, input_item="raw_iron", count=4, ready_at=100.0)

            def miss():
                with patch.object(world, "move_to", side_effect=ApiError("path_not_found", "no route")):
                    with self.assertRaisesRegex(Replan, "path_not_found"):
                        drive(SmeltIron(collect_only=True), ex, state)

            miss()
            clock.return_value = 130.0
            world.st["pos"] = [3.5, 64, 0.5]
            state.set_status(world.status())
            drive(SmeltIron(collect_only=True), ex, state)
            self.assertEqual((state.count("iron_ingot"), lease.count), (3, 1))
            world.st["pos"] = list(start)
            state.set_status(world.status())
            clock.return_value = 220.0
            miss()
            self.assertIs(book.get_lease(FURNACE), lease)

    def test_interruption_does_not_consume_route_failure_budget(self):
        world = FurnaceWorld([_station_view(output=4)], pos=(12.5, 64, 0.5))
        ex, state = world.session()
        book = lease_book_for(state)
        book.register_lease(FURNACE, input_item="raw_iron", count=4, ready_at=0)
        with patch.object(world, "move_to", side_effect=ApiError("interrupted", "hurt")):
            for _ in range(3):
                with self.assertRaisesRegex(Replan, "interrupted"):
                    drive(SmeltIron(collect_only=True), ex, state)
        drive(SmeltIron(collect_only=True), ex, state)
        self.assertEqual(state.count("iron_ingot"), 4)

    def test_copper_smelting_leaves_finished_iron_batch_for_pickup(self):
        world = FurnaceWorld([_station_view(output=4)], items={"raw_copper": 1, "coal": 1})
        ex, state = world.session()
        book = lease_book_for(state)
        lease = book.register_lease(FURNACE, input_item="raw_iron", count=4)
        drive(_smelt_copper_ingots(ex, state, 1, 16), ex, state)
        self.assertEqual(world.ops(), [])
        self.assertIs(book.get_lease(FURNACE), lease)
