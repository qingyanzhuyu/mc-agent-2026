"""Starvation may not strand a healthy bot on a verified mine-exit tread."""
import unittest
from tempfile import TemporaryDirectory

from mcagent.client import ApiError
from mcagent.loop import brake_ledger
from mcagent.loop.auditor import SoakObserver
from mcagent.loop.policy import RulePlanner
from mcagent.runtime import Replan
from mcagent.skills import mine_exit_steps, mine_return, surface_return
from mcagent.skills.registry import make
from mcagent.skills.scripted_world import ScriptedWorld
from mcagent.skills.testing import drive
from tests.test_underground_surface_return_gate import CutPillarWorld, PillarExitWorld


START = (0.5, 59, 0.5)
ROOFED_START = {(0, 58, 0): "stone", (0, 64, 0): "stone"}


def session(*, control=False, blocks=ROOFED_START):
    world = ScriptedWorld(pos=START, blocks=blocks)
    world.supports = lambda name: control
    world.st.update(food=0, health=12.0, dimension="overworld")
    ex, state = world.session()
    state.drain(world)  # Establish the event cursor before injecting live damage.
    return world, ex, state


def record_hurt(world, state, source, *, damage=1, **extra):
    seq = state.last_seq + 1
    world.queue("events", {"events": [{"type": "hurt", "seq": seq, "source": source,
                                      "health": world.st["health"], "damage": damage, **extra}],
                           "last_seq": seq})
    state.drain(world)


class SurfaceReturnBackoffTest(unittest.TestCase):
    def test_banned_pending_return_yields_to_mining_and_rechecks_before_ban_expires(self):
        world, _, state = session()
        world.st.update(food=20, health=20)
        state.set_status(world.status())
        state.set_inventory({"items": [{"name": "iron_pickaxe", "count": 1}]})
        surface_return.remember_underground(state)
        surface_return._mine(state).pending = True
        rules = RulePlanner(ledger=(), clock=lambda: 100.0)
        for _ in range(3):
            ban = brake_ledger.record_failure(state, "return_to_surface", "replan", "stalled",
                                               "无安全短阶", None, now=100.0)
        self.assertEqual(ban.action, "area_ban")
        self.assertIsNone(rules._required_surface_return(state))
        self.assertFalse(surface_return.return_pending(state))
        forced = rules._choose_surface_return(state, "地表工作")
        self.assertTrue(forced.env_stalled)
        self.assertFalse(forced.cooldown_blocked)
        self.assertEqual(forced.cooldown_remaining_s, 15.0)
        self.assertTrue(brake_ledger.area_banned("return_to_surface", state, now=100.0))

    def test_drop_junk_and_furnace_do_not_wake_a_released_hold(self):
        from unittest.mock import patch

        world, ex, state = session()
        world.st.update(food=20, health=20)
        world.items.update(iron_pickaxe=1, dirt=2)
        state.set_status(world.status())
        state.set_inventory(world.inventory())
        surface_return.remember_underground(state)
        mine = surface_return._mine(state)
        mine.pending = False
        cell, furnace = (0, 59, 0), (1, 59, 0)
        hold = mine.hold = surface_return._Hold(
            cell, "无安全退路", blocks={furnace: ("air", True, False)},
            stock=tuple(mine_exit_steps.pick_stock(state)), placeable=2, inventory=state.inventory,
            no_route_with_pick=True, retry_count=2, parked_at=500.0,
        )
        mine.retry_count = 2
        del world.items["dirt"]
        world.blocks[furnace] = "furnace"
        # Observe before the C-1340 timed retry, so only changed evidence could reopen it.
        with patch.object(surface_return, "monotonic", return_value=501.0):
            surface_return.observe_surface_return(ex, state)
            self.assertTrue(surface_return.return_deferred(state))
        self.assertIs(mine.hold, hold)
        self.assertEqual(mine.retry_count, 2)


class StarvingMineExitTest(unittest.TestCase):
    def test_starvation_tick_during_movement_does_not_end_the_surface_skill(self):
        for control in (False, True):
            with self.subTest(control=control):
                world, ex, state = session(control=control, blocks={**ROOFED_START, (1, 59, 0): "stone"})
                surface_return.remember_underground(state)
                record_hurt(world, state, "starve")
                self.assertEqual(surface_return.ReturnToSurface.blocked(state), "")

                def climb(w, *, pos, stop_on, **_):
                    w.st["health"] -= 1
                    record_hurt(w, state, "starve")
                    if "hurt" in (stop_on or ("hurt", "death")):
                        raise ApiError("interrupted", "hurt", {"cause": "hurt"})
                    w.st["pos"] = list(pos)
                    return {"pos": list(pos)}

                if control:
                    def jump(w, **keys):
                        return climb(w, pos=(1.5, 60, 0.5), stop_on=keys.get("stop_on"))

                    world.queue("control", jump, {"released": True})
                else:
                    world.queue("move_to", climb)

                records = drive(surface_return.ReturnToSurface(), ex, state)

                self.assertEqual(records[-1]["op"], "surface_confirmed")
                self.assertEqual(surface_return.confirmed_surface(state), (1, 60, 0))
                self.assertEqual(state.hp, 11.0)
                world.assert_exhausted()

    def test_guard_accepts_individual_ticks_before_events_arrive_and_updates_baseline(self):
        world, ex, state = session()
        guard = surface_return._Guard(ex, state)
        self.assertEqual(mine_exit_steps.exit_stop_on(state), ("death",))
        world.st["nearest_hostile"] = {"name": "zombie", "dist": 16.1}
        for hp in (11, 10):
            world.st["health"] = hp
            self.assertEqual(guard.check()["health"], hp)

    def test_limits_keep_hurt_stop_and_abort_at_the_next_check(self):
        for status in ({"health": 4}, {"food": 1}, {"nearest_hostile": {"name": "zombie", "dist": 16}},
                       {"in_water": True}, {"submerged": True}, {"in_lava": True}, {"on_fire": True}):
            with self.subTest(status=status):
                world, ex, state = session()
                guard = surface_return._Guard(ex, state)
                world.st.update(status)
                state.refresh_status(world, max_age_s=0)
                self.assertEqual(mine_exit_steps.exit_stop_on(state), ("hurt", "death"))
                if "food" in status:
                    world.st["health"] -= 1
                with self.assertRaisesRegex(Replan, "返表遇险"):
                    guard.check()

    def test_other_damage_and_large_health_loss_are_not_starvation(self):
        for source, damage, extra in ((None, 2, {}), ("mob_attack", 1, {}), ("fall", 1, {}),
                                      ("lava", 1, {}), ("in_fire", 1, {}), ("drown", 1, {}),
                                      ("in_wall", 1, {}), ("starve", 1, {"source_entity": {"id": 3}}),
                                      ("starve", 2, {})):
            with self.subTest(source=source, damage=damage, extra=extra):
                world, ex, state = session()
                guard = surface_return._Guard(ex, state)
                world.st["health"] -= damage
                if source:
                    record_hurt(world, state, source, damage=damage, **extra)
                    self.assertEqual(mine_exit_steps.exit_stop_on(state), ("hurt", "death"))
                with self.assertRaisesRegex(Replan, "返表遇险"):
                    guard.check()

    def test_partial_movement_receipt_is_checked_against_live_health_and_cause(self):
        dest = (1, 60, 0)
        for cause, source in (("hurt", "starve"), ("hurt", "arrow"), ("hurt", None), ("stop", "starve")):
            with self.subTest(cause=cause, source=source):
                world, ex, state = session(blocks={**ROOFED_START, (1, 59, 0): "stone"})
                record_hurt(world, state, "starve")  # An old starvation tick cannot excuse a new unknown hit.
                guard = surface_return._Guard(ex, state)

                def partial(w, **_):
                    w.st["health"] -= 1
                    if source:
                        record_hurt(w, state, source)
                    return {"pos": list(START), "interrupted_by": cause}

                world.queue("move_to", partial)
                outcome = []

                def attempt():
                    outcome.append((yield from mine_exit_steps.execute_step(
                        guard, (0, 59, 0), mine_exit_steps.Step(dest), set())))

                if cause == "hurt" and source == "starve":
                    drive(attempt(), ex)
                    self.assertEqual(outcome, [((0, 59, 0), "短阶未登上")])
                else:
                    with self.assertRaises(Replan):
                        drive(attempt(), ex)
                world.assert_exhausted()


class PillarSupportTest(unittest.TestCase):
    def test_interactive_support_rejects_open_and_cut_pillar_plans(self):
        for world_type, planner in (
            (PillarExitWorld, lambda ex, cell: mine_exit_steps.pillar_landings(ex, cell, 24, sky_open=True)),
            (CutPillarWorld, lambda ex, cell: mine_exit_steps.cut_pillar_landings(
                ex, cell, 24, [("stone_pickaxe", 30)])),
        ):
            for material in ("minecraft:furnace", "crafting_table", "blast_furnace", "smoker",
                             "chest", "trapped_chest", "barrel", "ender_chest", "anvil"):
                with self.subTest(world=world_type.__name__, material=material):
                    world = world_type()
                    origin = mine_exit_steps.block_cell(world.st["pos"])
                    ex, _ = world.session()
                    self.assertTrue(list(planner(ex, origin)))  # The stone column is otherwise viable.
                    support = mine_exit_steps.above(origin, -1)
                    world.blocks[support] = material
                    world.invalidate_block_cache(support)
                    self.assertEqual(list(planner(ex, origin)), [])

    def test_return_to_surface_steps_off_workstation_and_pillars_from_stone(self):
        for material in ("furnace", "crafting_table"):
            with self.subTest(material=material):
                world = CutPillarWorld()
                start = (-0.5, 40, 0.5)
                world.st["pos"] = list(start)
                world.blocks[-1, 39, 0] = material
                del world.blocks[-1, 40, 0]
                del world.blocks[-1, 41, 0]
                world.edges.add((start, world.bottom))
                ex, state = world.session()
                surface_return.remember_underground(state)

                drive(surface_return.ReturnToSurface(), ex, state)

                self.assertEqual(world.moves, [world.bottom, world.rim])
                self.assertEqual(world.placed, [("cobblestone", (0, y, 0)) for y in range(40, 64)])
                self.assertEqual(world.blocks[-1, 39, 0], material)

    def test_execute_pillar_rejects_workstation_replacing_planned_support(self):
        world = PillarExitWorld()
        ex, state = world.session()
        origin = mine_exit_steps.block_cell(world.st["pos"])
        dest = next(mine_exit_steps.pillar_landings(ex, origin, 24, sky_open=True))
        world.blocks[mine_exit_steps.above(origin, -1)] = "furnace"

        drive(mine_exit_steps.execute_pillar(surface_return._Guard(ex, state), origin, dest), ex, state)

        self.assertEqual(world.placed, [])
        self.assertEqual(tuple(world.st["pos"]), mine_exit_steps.center(origin))

    def test_first_gateway_place_error_blocks_pad_and_releases_jump(self):
        class FailingPlace(CutPillarWorld):
            def place(self, item, pos=None, *, stop_on=None):
                self.attempts.append(tuple(pos))
                if len(self.attempts) == 1:
                    raise ApiError(self.code, "placement rejected")
                return super().place(item, pos, stop_on=stop_on)

        for code in ("use_window_api", "ERR_ASSERTION"):
            with self.subTest(code=code):
                world = FailingPlace()
                world.code, world.attempts = code, []
                ex, state = world.session()
                origin = mine_exit_steps.block_cell(world.bottom)
                dest, cut_top = next(mine_exit_steps.cut_pillar_landings(ex, origin, 24, [("stone_pickaxe", 30)]))

                def run():
                    return drive(mine_exit_steps.execute_pillar(
                        surface_return._Guard(ex, state), origin, dest, cut_top=cut_top), ex, state)

                self.assertEqual(run()[-1]["error_code"], code)
                self.assertFalse(world.st["jumping"])
                self.assertEqual(list(mine_exit_steps.cut_pillar_landings(
                    ex, origin, 24, [("stone_pickaxe", 30)], state=state)), [])
                run()
                self.assertEqual(world.attempts, [origin])


class ClimbDigAuditTest(unittest.TestCase):
    def test_stair_clearance_records_no_collection_and_does_not_warn(self):
        world, ex, state = session(blocks={
            **ROOFED_START, (1, 59, 0): "stone", (1, 60, 0): "snow_block", (1, 61, 0): "dirt",
        })

        def clearance(w, *, pos, **_):
            block = w.blocks.pop(tuple(pos))
            result = {"dug": block}
            if block == "snow_block":
                result["warning"] = "no proper tool: block drops nothing"
            return result

        world.queue("dig", clearance, clearance)
        steps = drive(mine_return._climb_out_stairs(ex, state, target_y=60, max_steps=1), ex, state)
        digs = [step for step in steps if step["op"] == "dig"]
        self.assertCountEqual([step["result"]["dug"] for step in digs], ["snow_block", "dirt"])
        with TemporaryDirectory() as tmp:
            auditor = SoakObserver(tmp)
            skill = make("scout_island", {"radius": 12})
            auditor.on_skill_start(skill, "focus", "mining exit", state)
            for step in digs:
                self.assertIs(step.get("collect"), False)
                auditor.on_step(skill, step, state)
            self.assertNotIn("DIG_TOOL_WARNING", {inc["code"] for inc in auditor._incidents.values()})
        self.assertEqual(state.pos, [1.5, 60.0, 0.5])


class ShortTreadPlacementTest(unittest.TestCase):
    def test_rejected_pad_is_skipped_and_existing_stair_remains_usable(self):
        origin = (0, 59, 0)
        pad = (1, 59, 0)
        alternate = (-1, 60, 0)
        for code in ("ERR_ASSERTION", "use_window_api"):
            with self.subTest(code=code):
                world = ScriptedWorld(pos=START, items={"cobblestone": 4}, blocks={
                    **ROOFED_START, (1, 58, 0): "stone", (-1, 59, 0): "stone",
                })
                world.supports = lambda name: False
                world.queue("place", ApiError(code, "placement rejected"))
                ex, state = world.session()
                guard = surface_return._Guard(ex, state)
                step = mine_exit_steps.Step((1, 60, 0), pad=pad)
                outcomes = []

                def climb():
                    for candidate in (step, step, mine_exit_steps.Step(alternate)):
                        outcomes.append((yield from mine_exit_steps.execute_step(guard, origin, candidate, set())))

                records = drive(climb(), ex, state)
                self.assertEqual([(r["pos"], r["error_code"]) for r in records if r["op"] == "place"],
                                 [(list(pad), code)])
                self.assertEqual(outcomes, [(origin, "垫脚未确认"), (origin, "短阶需要的挖放或移动格仍在退避"),
                                            (alternate, None)])
                self.assertEqual(tuple(world.st["pos"]), mine_exit_steps.center(alternate))
                world.assert_exhausted()
