"""Regressions for returning to the surface and handing off to surface skills."""
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from mcagent.client import ApiError
from mcagent.runtime import EnvBlocked, Replan
from mcagent.skills import mine_exit_steps as steps, mine_return, surface_return
from mcagent.skills.scripted_world import ScriptedWorld
from mcagent.skills.sightline import block_cell
from mcagent.skills.survival_farm import PlantSeed
from mcagent.skills.testing import GridWorld, drive
from mcagent.skills.world_memo import WorldResourceMemo, memo_for
from tests.test_underground_surface_return_gate import CutPillarWorld


EXIT = (-0.5, 63, 0.5)
EXIT_CELL = (-1, 63, 0)
OLD_ENTRY = (-7.5, 70, 0.5)


def park_return(test, world, ex, state, *, refuge_entry_y=None):
    x, y, z = block_cell(state.pos)
    world.blocks.update({
        (x + dx, y + dy, z + dz): "stone"
        for dx in range(-2, 3) for dz in range(-2, 3) for dy in range(-1, 4)
        if dx != 0 or dz != 0 or dy not in (0, 1)
    })
    world.blocks[(x, y + 2, z)] = "bedrock"  # Keep this setup blocked even with three-rock bare stairs.
    surface_return.remember_underground(state, refuge_entry_y=refuge_entry_y)
    with test.assertRaises(EnvBlocked):
        drive(surface_return.ReturnToSurface(), ex, state)
    test.assertTrue(surface_return.return_pending(state))


class StaleSurfaceReturnTest(unittest.TestCase):
    def test_displacement_without_mine_evidence_clears_the_return(self):
        for dx, dy, pending in ((23, 0, True), (24, 0, False), (0, 15, True), (0, 16, False),
                                (0, -16, True)):
            with self.subTest(dx=dx, dy=dy):
                world = ScriptedWorld(pos=(0.5, 80, 0.5))
                ex, state = world.session()
                park_return(self, world, ex, state)
                world.st["pos"] = [0.5 + dx, 80 + dy, 0.5]
                state.set_status(world.status())
                self.assertIs(surface_return.is_underground(state), pending)
                self.assertIs(surface_return.return_pending(state), pending)
                if not pending:
                    self.assertIsNone(surface_return.surface_return_hold(state))

    def test_displaced_landing_in_a_recorded_mine_keeps_the_return(self):
        world = ScriptedWorld(pos=(0.5, 80, 0.5))
        ex, state = world.session()
        park_return(self, world, ex, state)
        landing = (24.5, 80, 0.5)
        mine_return.record_mine_trail(
            state, ((22.5, 82, 0.5), (23.5, 81, 0.5), landing), scope=state.world_scope(),
        )
        world.st["pos"] = list(landing)
        state.set_status(world.status())
        self.assertTrue(surface_return.is_underground(state))
        self.assertTrue(surface_return.return_pending(state))


class NightRefugeExitTest(unittest.TestCase):
    def test_wet_sea_exit_clears_the_hint_even_before_dry_landing(self):
        for flag in ("in_water", "submerged"):
            with self.subTest(flag=flag):
                world = ScriptedWorld(pos=(0.5, 59, 0.5), blocks={(0, 61, 0): "stone"})
                ex, state = world.session()
                surface_return.remember_underground(state, refuge_entry_y=64)
                self.assertTrue(surface_return.is_underground(state))
                world.st.update(pos=[6.5, 63, 0.5], on_ground=False, **{flag: True})
                state.set_status(world.status())

                surface_return.observe_surface_return(ex, state)

                self.assertFalse(surface_return.is_underground(state))
                self.assertEqual(surface_return.ReturnToSurface.blocked(state), "不在已知地下矿道")

    def test_shore_at_entry_height_clears_a_parked_return(self):
        world = ScriptedWorld(pos=(0.5, 59, 0.5))
        ex, state = world.session()
        park_return(self, world, ex, state, refuge_entry_y=63)
        # Near the entry and under threat: no full ascent or safe-landing confirmation is needed.
        world.st.update(pos=[6.5, 63, 0.5], on_ground=True, nearest_hostile={"name": "spider", "dist": 3})
        world.blocks[(6, 62, 0)] = "stone"
        state.set_status(world.status())

        surface_return.observe_surface_return(ex, state)

        self.assertFalse(surface_return.is_underground(state))
        self.assertFalse(surface_return.return_pending(state))
        self.assertIsNone(surface_return.surface_return_hold(state))

    def test_refuge_hint_survives_a_roof_or_an_unobserved_sky_cell(self):
        for unknown in (False, True):
            with self.subTest(unknown=unknown):
                world = ScriptedWorld(pos=(0.5, 59, 0.5), blocks={(6, 79, 0): "stone"})
                ex, state = world.session()
                surface_return.remember_underground(state, refuge_entry_y=64)
                world.st.update(pos=[6.5, 63, 0.5], on_ground=False, in_water=True)
                state.set_status(world.status())
                read = world.get_block

                def get_block(pos):
                    if unknown and tuple(pos) == (6, 65, 0):
                        raise ApiError("not_loaded", "no observation")
                    return read(pos)

                with patch.object(world, "get_block", side_effect=get_block):
                    surface_return.observe_surface_return(ex, state)

                self.assertTrue(surface_return.is_underground(state))


class CheckpointSurfaceReturnTest(unittest.TestCase):
    route = tuple((x, 66 - x, 0) for x in range(5)) + tuple((4, 62 - z, z) for z in range(1, 7))
    spine = (route[-1], (3, 56, 6), (2, 56, 6), (1, 56, 6))
    face = (spine[-1], (1, 56, 7), (0, 56, 7))
    corridor = (*route, *spine[1:], *face[1:])

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.checkpoint = Path(tmp.name) / "memo.json"
        memo = WorldResourceMemo()
        memo.set_mine_shaft(self.route[0], lowest_pos=self.route[-1], heading=(1, 0), route=self.route)
        self.assertTrue(memo.remember_diamond_spine(self.route[0], self.spine, face=self.face))
        memo.save_checkpoint(self.checkpoint)

    def restart(self, start):
        blocks = {(x, y - 1, z): "stone" for x, y, z in self.corridor}
        blocks.update({(x, y + 3, z): "stone" for x, y, z in self.corridor[1:]})
        world = ScriptedWorld(pos=(start[0] + 0.5, start[1], start[2] + 0.5), blocks=blocks)
        ex, state = world.session()
        self.assertTrue(memo_for(state).load_checkpoint(self.checkpoint))
        self.assertNotIn(state, mine_return.MINE_TRAILS)
        return world, ex, state

    def test_walks_back_from_checkpoint_without_excavating(self):
        for start in (self.route[-1], self.spine[-1], self.face[-1]):
            with self.subTest(start=start):
                world, ex, state = self.restart(start)
                self.assertEqual(surface_return.ReturnToSurface.blocked(state), "")
                records = drive(surface_return.ReturnToSurface(), ex, state)
                moves = [block_cell(req["pos"]) for op, req in world.calls if op == "move_to"]
                self.assertEqual(moves, list(reversed(self.corridor[:self.corridor.index(start)])))
                self.assertFalse({"dig", "place"}.intersection(ex.acts))
                self.assertEqual(records[-1]["op"], "surface_confirmed")
                self.assertEqual(block_cell(state.pos), self.route[0])

    def test_checkpoint_tread_with_lost_support_is_not_walked(self):
        start = self.face[-1]
        world, ex, state = self.restart(start)
        x, y, z = self.face[-2]
        del world.blocks[(x, y - 1, z)]
        with self.assertRaises(EnvBlocked):
            drive(surface_return.ReturnToSurface(), ex, state)
        self.assertEqual(block_cell(state.pos), start)
        self.assertNotIn("move_to", ex.acts)


class RecordedStairReconnectTest(unittest.TestCase):
    def test_reconnects_at_y35_through_a_flat_approach_to_the_bent_staircase(self):
        stair = [(x, 64 - x, 0) for x in range(21)] + [(20, 44 - z, z) for z in range(1, 18)]
        approach = [(x, 35, 9) for x in range(14, 20)]
        blocks = {(x, y - 1, z): "stone" for x, y, z in stair + approach}
        blocks.update({(x, y + 4, z): "stone" for x, y, z in stair[1:] + approach})
        # A shorter but unnecessary excavated tread is available next to the starting cell.
        blocks.update({(14, y, 10): "stone" for y in range(35, 39)})
        world = GridWorld(pos=(14.5, 35, 9.5), blocks=blocks,
                          items={"stone_pickaxe": 1, "cobblestone": 64})
        ex, state = world.session()
        points = [(x + 0.5, y, z + 0.5) for x, y, z in stair]
        mine_return.record_mine_trail(state, points, scope=state.world_scope(), dry_descent=True)
        surface_return.remember_underground(state)

        records = drive(surface_return.ReturnToSurface(), ex, state)

        moves = [block_cell(req["pos"]) for op, req in world.calls if op == "move_to"]
        self.assertEqual(moves[:len(approach)], [*approach[1:], (20, 35, 9)])
        self.assertIn((20, 44, 0), moves)
        self.assertFalse({"dig", "place"}.intersection(ex.acts))
        self.assertEqual(records[-1]["op"], "surface_confirmed")
        self.assertEqual(block_cell(state.pos), stair[0])


class BareStairSurfaceReturnTest(unittest.TestCase):
    def test_bare_stairs_continue_through_a_second_tread_with_three_rocks(self):
        first_cuts = [(0, 61, 0), (1, 61, 0)]
        second_cuts = [(1, 62, 0), (2, 61, 0), (2, 62, 0)]
        world = GridWorld(pos=(0.5, 59, 0.5), blocks={
            (0, 58, 0): "stone", (1, 59, 0): "stone", (2, 60, 0): "stone",
            **dict.fromkeys(first_cuts + second_cuts, "stone"),
        })
        ex, state = world.session()
        surface_return.remember_underground(state)

        records = drive(surface_return.ReturnToSurface(), ex, state)

        self.assertEqual([tuple(req["pos"]) for op, req in world.calls if op == "dig"],
                         first_cuts + second_cuts)
        self.assertEqual([block_cell(req["pos"]) for op, req in world.calls if op == "move_to"],
                         [(1, 60, 0), (2, 61, 0)])
        self.assertEqual(records[-1]["op"], "surface_confirmed")


class SurfaceReturnThreatTest(unittest.TestCase):
    def _stair(self, *, dy=6, name="skeleton", dist=9.7, wall="stone"):
        blocks = {(0, 39, 0): "stone", (0, 43, 0): "stone", (1, 40, 0): "stone"}
        if wall:
            blocks.update({(2, y, 0): wall for y in range(32, 50)})
        world = ScriptedWorld(pos=(0.5, 40, 0.5), blocks=blocks)
        world.supports = lambda _: False  # This fixture uses GridWorld.move_to, not /control.
        nearest = {"id": 42, "name": name, "dist": dist}
        mob = {**nearest, "pos": [0.5 + (dist ** 2 - dy ** 2) ** 0.5, 40 + dy, 0.5],
               "type": "hostile"}
        world.st.update(nearest_hostile=nearest, is_day=True)
        self.enterContext(patch.object(world, "get_entities", return_value={"entities": [mob]}))
        ex, state = world.session()
        surface_return.remember_underground(state)
        return world, ex, state

    def test_covered_skeleton_above_or_below_allows_the_next_tread(self):
        for dy in (-6, 6):
            with self.subTest(dy=dy):
                _, ex, state = self._stair(dy=dy)
                self.assertFalse(surface_return._danger(state, state.st, ex=ex))
                self.assertEqual(surface_return.ReturnToSurface.blocked(state), "")
                records = drive(surface_return.ReturnToSurface(), ex, state)
                self.assertEqual(records[-1]["op"], "surface_confirmed")
                self.assertEqual(surface_return.confirmed_surface(state), (1, 41, 0))

    def test_visible_threat_creeper_and_close_hostile_still_interrupt(self):
        for opts in ({"wall": None}, {"wall": "stone_slab"}, {"name": "creeper"}, {"dy": 0, "dist": 3.9}):
            with self.subTest(opts=opts):
                _, ex, state = self._stair(**opts)
                if opts.get("name") == "creeper":
                    state.config = replace(state.config, hostile_flee_dist=10.0)
                self.assertTrue(surface_return._danger(state, state.st, ex=ex))
                with self.assertRaisesRegex(Replan, "返表遇险") as err:
                    surface_return._Guard(ex, state).check()
                self.assertEqual(err.exception.__cause__.extra["cause"], "safety")

    def test_recent_hurt_and_health_loss_override_rock_cover(self):
        for recent in (True, False):
            with self.subTest(recent=recent):
                world, ex, state = self._stair()
                guard = surface_return._Guard(ex, state)
                if not recent:
                    world.st["health"] = 19
                with patch.object(state, "get_recent_hurt", return_value={"source": "arrow"} if recent else None):
                    if recent:
                        self.assertTrue(surface_return._danger(state, state.st, ex=ex))
                    with self.assertRaisesRegex(Replan, "返表遇险") as err:
                        guard.check()
                self.assertEqual(err.exception.__cause__.extra["cause"], "hurt")

    def test_unobserved_voxels_are_not_cover(self):
        for code in ("not_loaded", "rate_limited"):
            with self.subTest(code=code):
                world, ex, state = self._stair(wall=None)
                with patch.object(world, "get_block", side_effect=ApiError(code, "no observation")):
                    with self.assertRaisesRegex(Replan, "返表遇险"):
                        surface_return._Guard(ex, state).check()

    def test_neutral_and_lower_melee_do_not_block_return(self):
        for name, dy, distance in (("enderman", 0, 5), ("zombified_piglin", 0, 5),
                                   ("spider", 0, 5), ("zombie", -6, 8)):
            with self.subTest(name=name):
                _, ex, state = self._stair(name=name, dy=dy, dist=distance, wall=None)
                self.assertFalse(surface_return._danger(state, state.st, ex=ex))

    def test_repeated_hostile_stops_back_off_across_a_tread_move(self):
        world, ex, state = self._stair(wall=None)
        with patch.object(surface_return, "monotonic", return_value=100.0):
            for reason in ("", "返表遇敌短暂退避"):
                with self.assertRaisesRegex(Replan, "返表遇险"):
                    drive(surface_return.ReturnToSurface(), ex, state)
                self.assertEqual(surface_return.ReturnToSurface.blocked(state), reason)
            # One or two safe treads in the same encounter must not clear the retreat.
            world.st["pos"] = [0.5, 41, 0.5]
            state.set_status(world.status())
            self.assertEqual(surface_return.safety_retry_remaining(state), 15.0)
            self.assertEqual(surface_return.ReturnToSurface.blocked(state), "返表遇敌短暂退避")
            world.st.pop("nearest_hostile")
            state.set_status(world.status())
            self.assertIsNone(surface_return.safety_retry_remaining(state))
            self.assertEqual(surface_return.ReturnToSurface.blocked(state), "")

    def test_repeated_hostile_stops_expire_after_the_retry_window(self):
        _, ex, state = self._stair(wall=None)
        with patch.object(surface_return, "monotonic", return_value=100.0) as clock:
            for _ in range(2):
                with self.assertRaisesRegex(Replan, "返表遇险"):
                    drive(surface_return.ReturnToSurface(), ex, state)
            clock.return_value = 115.0
            self.assertIsNone(surface_return.safety_retry_remaining(state))
            self.assertEqual(surface_return.ReturnToSurface.blocked(state), "")

    def test_hostile_stop_after_a_safe_tread_still_starts_the_retreat(self):
        world, ex, state = self._stair(wall=None)
        mine = surface_return._mine(state, create=True)
        hostile = world.st.pop("nearest_hostile")
        with patch.object(surface_return, "monotonic", return_value=100.0):
            surface_return._Guard(ex, state, mine=mine).check()  # Safe tick, no stop yet.
            world.st["nearest_hostile"] = dict(hostile)
            world.st["pos"] = [0.5, 41, 0.5]
            world.st["on_ground"] = True
            state.set_status(world.status())
            with self.assertRaisesRegex(Replan, "返表遇险"):
                surface_return._Guard(ex, state, mine=mine).check()
            self.assertIsNone(surface_return.safety_retry_remaining(state))
            world.st["pos"] = [1.5, 41, 0.5]
            world.st["on_ground"] = True
            state.set_status(world.status())
            with self.assertRaisesRegex(Replan, "返表遇险"):
                surface_return._Guard(ex, state, mine=mine).check()
            self.assertEqual(surface_return.safety_retry_remaining(state), 15.0)
            self.assertEqual(surface_return.ReturnToSurface.blocked(state), "返表遇敌短暂退避")

    def test_non_hostile_interrupt_breaks_the_backoff_streak(self):
        for status in ({"in_water": True}, {"in_lava": True}, {"food": 0}, {"health": 19}):
            with self.subTest(status=status):
                world, ex, state = self._stair(wall=None)
                with self.assertRaisesRegex(Replan, "返表遇险"):
                    drive(surface_return.ReturnToSurface(), ex, state)
                before = world.status()
                world.st.update(status)
                with self.assertRaisesRegex(Replan, "返表遇险"):
                    drive(surface_return.ReturnToSurface(), ex, state)
                world.st.update({key: before[key] for key in status if key in before})
                for key in status.keys() - before.keys():
                    del world.st[key]
                with self.assertRaisesRegex(Replan, "返表遇险"):
                    drive(surface_return.ReturnToSurface(), ex, state)
                self.assertIsNone(surface_return.landing_retry_remaining(state))
                self.assertEqual(surface_return.ReturnToSurface.blocked(state), "")


class ShallowCutPillarReturnTest(unittest.TestCase):
    @staticmethod
    def world_at_rise(rise):
        world = CutPillarWorld(stock=16)
        start_y = 59
        rim_y = start_y + rise
        world.st["pos"] = [0.5, start_y, 0.5]
        world.rest_y = start_y
        world.blocks = {(0, start_y - 1, 0): "stone"}
        for x, z in ((0, 0), *steps.CARDINALS):
            bottom = start_y + 2 if x == z == 0 else start_y
            for y in range(bottom, rim_y):
                world.blocks[x, y, z] = "grass_block" if y == rim_y - 1 else "dirt"
        world.edges = {((0.5, rim_y, 0.5), (1.5, rim_y, 0.5))}
        return world

    def test_breaks_through_shallow_soil_to_open_sky(self):
        for rise in (3, 4, 5):
            with self.subTest(rise=rise):
                world = self.world_at_rise(rise)
                ex, state = world.session()
                surface_return.remember_underground(state)
                rim_y = 59 + rise

                records = drive(surface_return.ReturnToSurface(), ex, state)

                self.assertEqual(world.cuts, [(0, y, 0) for y in range(61, rim_y)])
                self.assertEqual(world.placed, [("cobblestone", (0, y, 0)) for y in range(59, rim_y)])
                self.assertEqual(records[-1]["op"], "surface_confirmed")
                self.assertEqual(surface_return.confirmed_surface(state), (1, rim_y, 0))

    def test_shallow_soil_landing_requires_sky_evidence(self):
        origin = (0, 59, 0)
        for evidence in ("not checked", "roofed", "unknown"):
            with self.subTest(evidence=evidence):
                world = self.world_at_rise(4)
                for x, z in steps.CARDINALS:
                    if evidence == "roofed":
                        world.blocks[x, 75, z] = "stone"
                    elif evidence == "unknown":
                        world.blocks[x, 75, z] = None
                ex, state = world.session()
                sky_open = None if evidence == "not checked" else lambda air: surface_return._open_cap_sky(ex, air)

                plans = list(steps.cut_pillar_landings(
                    ex, origin, 5, steps.pick_stock(state), state=state, sky_open=sky_open))

                self.assertEqual(plans, [])

    def test_known_shallow_landing_is_rechecked_before_selection(self):
        world = self.world_at_rise(4)
        ex, state = world.session()
        origin, known = (0, 59, 0), (1, 63, 0)
        open_sky = surface_return._open_cap_sky

        def roof_after_probe(executor, air, *, force):
            clear = open_sky(executor, air, force=force)
            if clear and air == known:
                for x, z in steps.CARDINALS:
                    world.blocks[x, 75, z] = "stone"
            return clear

        with patch.object(surface_return, "_open_cap_sky", side_effect=roof_after_probe):
            self.assertIsNone(surface_return._cut_pillar_exit(
                ex, state, origin, 5, steps.pick_stock(state), {known}))


class ShortTreadToolTest(unittest.TestCase):
    def test_tread_digs_conserve_diamond_only_with_a_safe_adequate_spare(self):
        origin, dest = (0, 40, 0), (1, 41, 0)
        cuts = (dest, steps.above(dest, 1))
        for spare, uses, food, head, safety_return, expected in (
            ("stone_pickaxe", 8, 20, "deepslate", False, "stone_pickaxe"),
            ("copper_pickaxe", 8, 20, "deepslate", False, "copper_pickaxe"),
            ("stone_pickaxe", 1, 20, "deepslate", False, "diamond_pickaxe"),
            ("stone_pickaxe", 8, 0, "deepslate", False, "diamond_pickaxe"),
            ("stone_pickaxe", 8, 20, "diamond_ore", False, "diamond_pickaxe"),
            ("stone_pickaxe", 8, 20, "deepslate", True, "diamond_pickaxe"),
        ):
            with self.subTest(spare=spare, uses=uses, food=food, head=head, safety_return=safety_return):
                class TreadWorld(ScriptedWorld):
                    def inventory(self, timeout=10):
                        inv = super().inventory(timeout)
                        for stack in inv["items"]:
                            if stack["name"] == spare:
                                stack["durability"] = [remaining[spare], 131 if spare == "stone_pickaxe" else 190]
                            else:
                                stack["durability"] = [remaining["diamond_pickaxe"], 1561]
                        return inv

                def dig(w, *, pos, tool=None, **_):
                    actual = tool or "diamond_pickaxe"  # Gateway auto mode uses the faster pick.
                    remaining[actual] -= 1
                    return {"dug": w.blocks.pop(tuple(pos)), "tool": actual}

                remaining = {spare: uses, "diamond_pickaxe": 20}
                world = TreadWorld(pos=steps.center(origin), items={spare: 1, "diamond_pickaxe": 1}, blocks={
                    steps.above(origin, -1): "stone", steps.above(dest, -1): "stone",
                    cuts[0]: "stone", cuts[1]: head,
                })
                world.supports = lambda name: False
                world.st["food"] = food
                world.queue("dig", dig, dig)
                ex, state = world.session()
                guard = surface_return._Guard(ex, state)
                tread = steps.Step(dest, cuts=cuts, hard=("stone", head))
                records = drive(steps.execute_step(guard, origin, tread, (), safety_return=safety_return), ex, state)
                self.assertEqual([row["result"]["tool"] for row in records if row["op"] == "dig"], [expected] * 2)
                self.assertEqual(remaining["diamond_pickaxe"], 18 if expected == "diamond_pickaxe" else 20)
                self.assertEqual(tuple(state.pos), steps.center(dest))
                world.assert_exhausted()


class ShortTreadRecoveryTest(unittest.TestCase):
    origin = (0, 40, 0)
    dest = (1, 41, 0)

    def move_step(self, world):
        ex, state = world.session()
        guard = surface_return._Guard(ex, state)
        landings = []

        def attempt():
            landings.append((yield from steps._move_step(guard, self.origin, self.dest, 6, clear_roof=False)))

        drive(attempt(), ex)
        world.assert_exhausted()
        moves = [(tuple(req["pos"]), req["rng"]) for op, req in world.calls if op == "move_to"]
        return landings[0], moves

    def test_pulse_landing_over_origin_finishes_on_the_tread(self):
        world = ScriptedWorld(pos=steps.center(self.origin),
                              blocks={(0, 39, 0): "stone", (1, 40, 0): "stone", (2, 40, 0): "stone"})

        def jump(w, **_):
            # The body catches the tread edge, but the feet's center is still over the original column.
            w.st["pos"] = [0.8, 41, 0.5]
            return {"pos": w.st["pos"]}

        def finish(w, *, pos, **_):
            w.st["pos"] = list(pos)
            return {"pos": pos}

        world.queue("control", jump, {"released": True})
        world.queue("move_to", finish)
        self.assertEqual(self.move_step(world), (self.dest, [(steps.center(self.dest), 0)]))

    def test_rejected_off_center_takeoff_recenters_before_precision_ascent(self):
        for tread_closes in (False, True):
            with self.subTest(tread_closes=tread_closes):
                # An overhang rejects the off-center pulse; the far drop also
                # rejects the default pulse from center, not the one-tread approach.
                world = ScriptedWorld(pos=(0.5, 40, 0.82),
                                      blocks={(0, 39, 0): "stone", (1, 40, 0): "stone", (0, 42, 1): "stone"})

                def move(w, *, pos, **_):
                    w.st["pos"] = list(pos)
                    if tread_closes:
                        w.blocks[steps.above(self.dest, 1)] = "stone"
                    return {"pos": pos}

                world.queue("move_to", move, *(() if tread_closes else (move,)))
                expected = [(steps.center(self.origin), 0)]
                if not tread_closes:
                    expected.append((steps.center(self.dest), 0))
                self.assertEqual(self.move_step(world), (self.origin if tread_closes else self.dest, expected))


class SurfaceReturnHandoffTest(unittest.TestCase):
    def test_plant_seed_at_confirmed_exit_below_old_trail_entry(self):
        field = (-1, 62, 1)
        world = ScriptedWorld(pos=EXIT, blocks={(-1, 62, 0): "stone", field: "farmland"}, items={"wheat_seeds": 1})
        ex, state = world.session()
        mine_bottom = (2.5, 59, 0.5)
        other_route = ((9.5, 70, 0.5), (10.5, 61, 0.5))
        mine_return.record_mine_trail(state, other_route, scope=state.world_scope())
        mine_return.record_mine_trail(state, (OLD_ENTRY, EXIT, mine_bottom), scope=state.world_scope())
        self.assertTrue(mine_return.is_underground_in_mine(ex, state))

        steps = drive(surface_return.ReturnToSurface(), ex, state)
        self.assertEqual(steps[-1]["pos"], list(EXIT_CELL))
        self.assertFalse(surface_return.is_underground(state))
        self.assertFalse(mine_return.is_underground_in_mine(ex, state))

        def plant(w, *, pos, item, **_):
            x, y, z = pos
            w.items[item] -= 1
            w.blocks[x, y + 1, z] = "wheat"
            return {"changed": True, "used": {item: 1}}

        progress = {"ready": True, "advancements": []}
        world.queue("advancements", progress, progress)
        world.queue("find_blocks", {"blocks": [{"name": "farmland", "pos": list(field)}]})
        world.queue("interact", plant)
        drive(PlantSeed(), ex, state)
        self.assertEqual(world.blocks[(-1, 63, 1)], "wheat")
        self.assertEqual(state.count("wheat_seeds"), 0)

        self.assertEqual([tuple(route) for route in mine_return.recorded_mine_waypoints(state)],
                         [other_route, (EXIT, mine_bottom)])
        world.st["pos"] = list(mine_bottom)
        state.refresh_status(ex.client, max_age_s=0)
        self.assertTrue(surface_return.is_underground(state))
        self.assertTrue(mine_return.is_underground_in_mine(ex, state))

    def test_confirmation_respects_shallow_roof_and_world_scope(self):
        world = ScriptedWorld(pos=EXIT, blocks={(-1, 62, 0): "stone", (2, 63, 0): "stone"})
        ex, state = world.session()
        roofed = (2.5, 60, 0.5)
        memo_for(state).set_mine_shaft((-8, 70, 0), lowest_pos=roofed, heading=(1, 0))
        drive(surface_return.ReturnToSurface(), ex, state)
        self.assertFalse(mine_return.is_underground_in_mine(ex, state))

        world.st["pos"] = [1.5, 61, 0.5]  # Same old shaft record, but this column is open.
        state.refresh_status(ex.client, max_age_s=0)
        self.assertFalse(mine_return.is_underground_in_mine(ex, state))

        world.st["pos"] = list(roofed)
        state.refresh_status(ex.client, max_age_s=0)
        self.assertTrue(mine_return.is_underground_in_mine(ex, state))

        for dim in ("the_nether", "overworld"):
            world.st.update(pos=list(EXIT), dimension=dim)
            state.refresh_status(ex.client, max_age_s=0)
        self.assertTrue(mine_return.is_underground_in_mine(ex, state))
