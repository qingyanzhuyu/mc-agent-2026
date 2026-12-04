"""Breakout acts on observed terrain and only commits verified outcomes."""
import math
import unittest
from unittest.mock import patch

from mcagent.loop import CampaignPlanner
from mcagent.loop.breakout_control import BreakoutConfig, BreakoutControl, chunk_of
from mcagent.loop.breakout_dispatch import choose_breakout, choose_breakout_defense
from mcagent.runtime import EnvBlocked, Replan
from mcagent.skills import breakout
from mcagent.skills.night_shelter import BURY_MODE, NightShelter, shelter_at_stance
from mcagent.skills.safety_escape import EmergencyEscape
from mcagent.skills.sightline import block_cell
from mcagent.skills.testing import GridWorld, drive
from mcagent.skills.world_memo import memo_for
from mcagent.skills.surface_return import remember_underground
from tests.test_cooldown_state_machine import _FakeClock
from tests.test_night_respawn_bury import CAP, D1, D2, RespawnWorld, edits, shaft
from tests.test_loop_soak import RichGridWorld


class TravelWorld(GridWorld):
    def __init__(self, blocks):
        super().__init__(blocks=blocks)
        self.st.update(dimension="overworld", is_day=True, time_of_day=1000)
        self.stall_after = None
        self.moves = 0

    def find_blocks(self, *, types, radius, limit):
        return {"blocks": [{"name": name, "pos": cell} for cell, name in self.blocks.items()
                           if name in types and math.dist(cell, self.st["pos"]) <= radius][:limit]}

    def move_to(self, *args, **kwargs):
        self.moves += 1
        if self.stall_after is not None and self.moves > self.stall_after:
            return {"pos": self.st["pos"].copy()}
        return super().move_to(*args, **kwargs)


class LowRoofWorld(TravelWorld):
    """Script control outcomes, not Minecraft physics; keep real action/geometry guards."""

    def __init__(self, roof, *, above="stone", pickaxe=False, second_shore=False, flood=False):
        blocks = {(0, 63, 0): "dirt", (0, 64, 0): "water", (0, 66, 0): roof,
                  (0, 67, 0): above, (1, 63, 0): "dirt", (1, 64, 0): "grass_block",
                  (2, 63, 0): "dirt", (2, 64, 0): "dirt"}
        if second_shore:
            blocks[-1, 64, 0] = "grass_block"
        super().__init__(blocks)
        self.st.update(in_water=True, submerged=False, on_ground=False)
        if pickaxe:
            self.items["stone_pickaxe"] = 1
        self.flood = flood
        self.digs = []
        self.presses = []
        self.landings = []

    def dig(self, pos, collect=True, *, tool=None, stop_on=None):
        self.digs.append((tuple(pos), tool, collect))
        result = super().dig(pos, collect=collect, tool=tool, stop_on=stop_on)
        if self.flood and tuple(pos) == (1, 64, 0):
            self.blocks[1, 64, 0] = "water"
        return result

    def control(self, **keys):
        if keys.get("forward"):
            self.presses.append((keys["jump"], round(math.sin(keys["yaw"]))))
            if self.landings:
                pos, wet = self.landings.pop(0)
                self.st.update(pos=list(pos), in_water=wet, on_ground=not wet)
        return {}


def road(length=72):
    return {(x, 63, 0): "stone" for x in range(-length, length + 1)}


class BreakoutDefenseTests(unittest.TestCase):
    def setUp(self):
        self.clock = _FakeClock(initial=0)
        self.world = RichGridWorld()
        self.enemy = {"name": "zombie", "id": 8, "type": "hostile", "dist": 2.8, "pos": [3.3, 64, 0.5]}
        self.world.st.update(dimension="overworld", nearest_hostile=self.enemy)
        self.rules = CampaignPlanner(strategy="legacy", clock=self.clock).rules
        self.control = self.rules.breakout = BreakoutControl(BreakoutConfig(), lambda *_: None)

    def start(self, *, hp=20, **items):
        self.world.st["health"] = hp
        self.world.items.update(items)
        ex, state = self.world.session()
        self.stall(state)
        return ex, state

    def stall(self, state):
        for _ in range(self.control.config.flee_count):
            self.control.flee(self.clock(), state.pos, state.pos, "水平位移不足")

    def test_no_sword_or_usable_blocks_hands_off_to_normal_escape(self):
        for items in ({}, {"stone_pickaxe": 1, "dirt": 16}):
            with self.subTest(items=items):
                self.setUp()
                _, state = self.start(**items)
                self.assertIsNone(choose_breakout_defense(self.rules, state))
                self.assertFalse(self.control.flee_pending(self.clock()))

    def test_failed_cover_and_missing_target_are_not_success_or_repeat_dispatch(self):
        for present in (True, False):
            with self.subTest(present=present):
                self.setUp()
                ex, state = self.start(cobblestone=16, stone_pickaxe=1)
                decision = choose_breakout_defense(self.rules, state)

                def fail_cover(*args, **kwargs):
                    yield from ()
                    return False

                with (patch.object(self.world, "get_entities", return_value={"entities": [self.enemy] if present else []}),
                      patch("mcagent.skills.stalled_defense.emergency_stalled_cover", side_effect=fail_cover) as cover,
                      patch("mcagent.skills.stalled_defense.time.sleep") as sleep):
                    with self.assertRaisesRegex(Replan, "破局 L5"):
                        drive(decision.skill, ex, state)
                self.assertEqual(cover.call_count, int(present))
                sleep.assert_not_called()
                self.assertFalse(ex.acts)
                self.clock.sleep(14)
                self.stall(state)
                self.assertIsNone(choose_breakout_defense(self.rules, state))
                self.clock.sleep(1)
                self.stall(state)
                self.assertIsNotNone(choose_breakout_defense(self.rules, state))

    def test_verified_cover_releases_l5_without_needing_displacement(self):
        ex, state = self.start(cobblestone=16, stone_pickaxe=1)
        decision = choose_breakout_defense(self.rules, state)

        def seal(*args, **kwargs):
            yield from ()
            return True

        with (patch.object(self.world, "get_entities", return_value={"entities": [self.enemy]}),
              patch("mcagent.skills.stalled_defense.emergency_stalled_cover", side_effect=seal)):
            drive(decision.skill, ex, state)
        self.assertEqual(decision.skill.verify_done(state), "")
        self.assertIsNone(choose_breakout_defense(self.rules, state))


class BreakoutTests(unittest.TestCase):
    def setUp(self):
        self.hit = self.enterContext(patch.object(breakout, "card_hit"))
        self.protected = self.enterContext(patch("mcagent.loop.starter_skills.PROTECTED_ZONES", []))

    def test_travel_avoids_visited_cells_and_commits_dry_arrival_after_bounded_hops(self):
        world = TravelWorld(road())
        ex, state = world.session()
        memo = memo_for(state)
        memo.mark_grid_visited((-65, 64, 0))
        memo.mark_grid_visited((-64, 64, 0))
        skill = breakout.BreakoutTravel()
        steps = drive(skill, ex, state)
        self.assertTrue(skill.arrived)
        self.assertGreaterEqual(skill.traveled, 64)
        self.assertLessEqual(skill.traveled, 128)
        self.assertGreater(state.pos[0], 64)
        self.assertTrue(memo.is_grid_visited(state.pos))
        self.assertGreater(len(steps), 1)
        prev = (0.5, 64, 0.5)
        for step in steps:
            self.assertEqual(step["op"], "move_to")
            self.assertLessEqual(math.dist(prev, step["pos"]), 10)
            prev = step["pos"]
        self.hit.assert_called_once()

    def test_l3_waits_for_urgent_safety_but_relocates_with_soft_heal(self):
        world = TravelWorld(road())
        world.st.update(health=7.728, food=6)
        ex, state = world.session()
        clock = _FakeClock(initial=0)
        rules = CampaignPlanner(strategy="legacy", clock=clock).rules
        config = BreakoutConfig()
        control = rules.breakout = BreakoutControl(config, lambda *_: None)
        for now in (clock(), config.score_relocate_s):
            control.observe(now, chunk_of(state), tuple(state.pos), {}, 0)
        clock.advance(config.score_relocate_s)

        state.set_safety_intent({"kind": "flee", "severity": "urgent"})
        self.assertIsNone(choose_breakout(rules, state))
        self.assertEqual(control.pending_level(clock()), 3)

        state.set_safety_intent({"kind": "heal", "severity": "soft"})
        decision = choose_breakout(rules, state)
        self.assertIsInstance(decision.skill, breakout.BreakoutTravel)
        drive(decision.skill, ex, state)
        self.assertTrue(decision.skill.arrived)
        self.assertGreaterEqual(decision.skill.traveled, config.relocate_min)

    def test_travel_rejects_urgent_safety_at_start_or_between_hops(self):
        for en_route in (False, True):
            with self.subTest(en_route=en_route):
                world = TravelWorld(road())
                ex, state = world.session()
                skill = breakout.BreakoutTravel()
                if en_route:
                    self.assertFalse(skill.step(ex, state))
                    self.assertGreater(world.moves, 0)
                moves_before = world.moves
                state.set_safety_intent({"kind": "flee", "severity": "urgent"})
                with self.assertRaisesRegex(Replan, "突围期间站位或安全状态已变化"):
                    drive(skill, ex, state)
                self.assertEqual(world.moves, moves_before)
                self.assertFalse(skill.arrived)

    def test_edges_restricted_corridors_and_wet_destinations_are_rejected(self):
        blocks = road()
        for x in range(64, 73):
            blocks[x, 64, 0] = "water"
        world = TravelWorld(blocks)
        ex, state = world.session()
        memo = memo_for(state)
        memo.record_void_edge((-45, 0))
        skill = breakout.BreakoutTravel()
        with self.assertRaises(EnvBlocked):
            drive(skill, ex, state)
        self.assertEqual(world.moves, 0)
        memo.prune_void_edges_near((-45, 0))
        self.protected.append((-45, 0))
        with self.assertRaises(EnvBlocked):
            drive(breakout.BreakoutTravel(), ex, state)
        self.assertEqual(world.moves, 0)
        self.hit.assert_not_called()

    def test_partial_progress_neither_visits_destination_nor_counts_as_arrival(self):
        world = TravelWorld({(x, 63, 0): "stone" for x in range(73)})
        ex, state = world.session()
        world.stall_after = 1
        skill = breakout.BreakoutTravel()
        with self.assertRaises(Replan):
            drive(skill, ex, state)
        self.assertGreater(skill.traveled, 0)
        self.assertFalse(skill.arrived)
        self.assertFalse(memo_for(state).is_grid_visited((70, 64, 0)))
        self.hit.assert_not_called()

    def test_landmark_nearest_then_next_after_verified_development(self):
        world = TravelWorld(road())
        ex, state = world.session()
        memo = memo_for(state)
        memo.record_landmark("village", (17, 64, 0))
        memo.record_landmark("ruined_portal", (-32, 64, 0))
        for kind in ("village", "ruined_portal"):
            skill = breakout.BreakoutTravel(landmark=True)
            drive(skill, ex, state)
            self.assertTrue(skill.arrived)
            self.assertEqual(skill.landmark_target[0], kind)
        with self.assertRaises(EnvBlocked):
            drive(breakout.BreakoutTravel(landmark=True), ex, state)
        self.assertEqual(self.hit.call_count, 2)

    def test_landmark_beyond_observation_radius_uses_only_short_dry_hops(self):
        world = TravelWorld(road(175))
        ex, state = world.session()
        memo_for(state).record_landmark("village", (160, 64, 0))
        skill = breakout.BreakoutTravel(landmark=True)
        steps = drive(skill, ex, state)
        self.assertTrue(skill.arrived)
        self.assertGreater(skill.traveled, 128)
        prev = (0.5, 64, 0.5)
        for step in steps:
            self.assertLessEqual(math.dist(prev, step["pos"]), 10)
            prev = step["pos"]

    def test_partial_landmark_route_is_not_developed(self):
        world = TravelWorld(road())
        ex, state = world.session()
        memo = memo_for(state)
        memo.record_landmark("surface_lava", (30, 64, 0))
        world.stall_after = 1
        skill = breakout.BreakoutTravel(landmark=True)
        with self.assertRaises(Replan):
            drive(skill, ex, state)
        self.assertEqual(skill.landmark_target[0], "lava")
        self.assertFalse(skill.arrived)
        self.assertFalse(memo.landmarks("breakout_developed_lava"))
        self.hit.assert_not_called()

    def test_l4_uses_local_control_and_verifies_dry_displacement(self):
        world = TravelWorld(road())
        ex, state = world.session()

        def control(_ex, _state, **_kwargs):
            world.st["pos"][0] += 1
            yield {"op": "control"}
            return True

        with patch.object(breakout.nav_control, "control_unstick", side_effect=control):
            skill = breakout.BreakoutTerrain()
            drive(skill, ex, state)
        self.assertTrue(skill.unstuck)
        self.assertEqual(world.moves, 0)
        self.hit.assert_called_once()

    def test_surface_cuts_copper_on_third_failed_dispatch_and_confirms_dry_ground(self):
        world = LowRoofWorld("copper_ore", pickaxe=True)
        ex, state = world.session()

        def blocked_shore(*args, **kwargs):
            yield {"op": "blocked_shore"}
            return False

        with patch("mcagent.skills.safety_escape._resolve_escape_hazard_step", return_value=blocked_shore):
            for _ in range(2):
                with self.assertRaisesRegex(Replan, "仍处于水中"):
                    drive(EmergencyEscape(intent="surface"), ex, state)
                self.assertFalse(world.digs)
            world.landings.append(((1.5, 65, 0.5), False))
            drive(EmergencyEscape(intent="surface"), ex, state)
        self.assertEqual(world.digs, [((0, 66, 0), "stone_pickaxe", False)])
        self.assertEqual(world.presses, [(True, -1)])
        self.assertIs(state.st["in_water"], False)
        self.assertEqual(world.moves, 0)

    def test_surface_does_not_carry_failures_into_another_water_cell(self):
        old = LowRoofWorld("copper_ore")
        world = LowRoofWorld("copper_ore")
        world.blocks.update({(x, y, z + 4): name for (x, y, z), name in old.blocks.items()})
        ex, state = world.session()

        def blocked_shore(*args, **kwargs):
            yield {"op": "blocked_shore"}
            return False

        with patch("mcagent.skills.safety_escape._resolve_escape_hazard_step", return_value=blocked_shore):
            for z in (0.5, 0.5, 4.5, 4.5):
                world.st["pos"][2] = z
                state.refresh_status(world, max_age_s=0)
                with self.assertRaisesRegex(Replan, "仍处于水中"):
                    drive(EmergencyEscape(intent="surface"), ex, state)
            self.assertFalse(world.digs)
            world.landings = [((1.5, 65, 4.5), False)]
            drive(EmergencyEscape(intent="surface"), ex, state)
        self.assertEqual(world.digs, [((0, 66, 4), "hand", False)])

    def test_l4_clears_the_bank_side_jump_blocker(self):
        world = LowRoofWorld("air")
        world.blocks[1, 66, 0] = "copper_ore"
        world.landings.append(((1.5, 65, 0.5), False))
        ex, state = world.session()
        drive(breakout.BreakoutTerrain(), ex, state)
        self.assertEqual(world.digs, [((1, 66, 0), "hand", False)])
        self.assertIs(state.st["in_water"], False)

    def test_l4_uses_level_notch_when_roof_falls_or_has_lava_above_it(self):
        for roof, above, flood in (("gravel", "stone", False), ("copper_ore", "lava", True)):
            with self.subTest(roof=roof, above=above):
                world = LowRoofWorld(roof, above=above, flood=flood)
                world.landings.append(((1.5, 64, 0.5), flood))
                if flood:
                    world.landings.append(((2.5, 65, 0.5), False))
                ex, state = world.session()
                skill = breakout.BreakoutTerrain()
                drive(skill, ex, state)
                self.assertEqual(world.digs, [((1, 64, 0), "hand", False)])
                self.assertEqual(world.blocks[0, 66, 0], roof)
                self.assertEqual(world.presses, [(False, -1), (True, -1)] if flood else [(False, -1)])
                self.assertTrue(skill.unstuck)
                self.assertIs(state.st["in_water"], False)

    def test_l4_tries_opposite_shore_after_first_control_stays_wet(self):
        world = LowRoofWorld("copper_ore", second_shore=True)
        world.landings = [((0.5, 64, 0.5), True), ((-0.5, 65, 0.5), False)]
        ex, state = world.session()
        drive(breakout.BreakoutTerrain(), ex, state)
        self.assertEqual(world.digs, [((0, 66, 0), "hand", False)])
        self.assertEqual(world.presses, [(True, -1), (True, 1)])
        self.assertEqual(block_cell(state.pos), (-1, 65, 0))

    def test_l4_will_not_dig_at_known_void_edge_or_enter_lava_after_edit(self):
        for void in (True, False):
            with self.subTest(void=void):
                world = LowRoofWorld("copper_ore")
                ex, state = world.session()
                if void:
                    memo_for(state).record_void_edge((0, 64, 0))
                else:
                    dig = world.dig

                    def expose_lava(*args, **kwargs):
                        result = dig(*args, **kwargs)
                        world.blocks[1, 65, 0] = "lava"
                        return result

                    world.dig = expose_lava
                with self.assertRaises(EnvBlocked):
                    drive(breakout.BreakoutTerrain(), ex, state)
                self.assertEqual(len(world.digs), 0 if void else 1)
                self.assertFalse(world.presses)

    def test_underground_local_step_cuts_or_pads_one_dry_side_column(self):
        dest = (1, 64, 0)
        head, floor = (1, 65, 0), (1, 63, 0)
        for pad in (False, True):
            with self.subTest(pad=pad):
                blocks = {(0, 63, 0): "stone", (0, 66, 0): "stone", (1, 66, 0): "stone",
                          (-1, 64, 0): "lava", (0, 64, -1): "water",
                          (1, 62, 0): "stone"}
                if not pad:
                    blocks.update({dest: "stone", head: "stone", floor: "stone"})
                world = TravelWorld(blocks)
                world.items.update(stone_pickaxe=1, dirt=1)
                ex, state = world.session()
                remember_underground(state)
                origin = tuple(state.pos)

                def step(_ex, _state, target, **kwargs):
                    self.assertEqual(block_cell(target), dest)
                    self.assertEqual(kwargs["max_steps"], 1)
                    self.assertNotIn(dest, world.blocks)
                    self.assertNotIn(head, world.blocks)
                    self.assertEqual(world.blocks[floor], "dirt" if pad else "stone")
                    world.st["pos"] = list(target)
                    yield {"op": "control"}
                    return True

                with (patch.object(breakout.nav_control, "available", return_value=True),
                      patch.object(breakout.nav_control, "control_step_to", side_effect=step)):
                    skill = breakout.BreakoutTerrain()
                    steps = drive(skill, ex, state)
                self.assertTrue(skill.unstuck)
                self.assertGreaterEqual(math.dist(origin, state.pos), 0.3)
                self.assertEqual([row["op"] for row in steps], ["place", "control"] if pad else ["dig", "dig", "control"])
                self.assertFalse(world.moves)

    def test_underground_rejects_liquid_behind_cut_or_protected_landing(self):
        dest = (1, 64, 0)
        for protected in (False, True):
            with self.subTest(protected=protected):
                blocks = {(0, 63, 0): "stone", (0, 66, 0): "stone", (1, 66, 0): "stone",
                          dest: "stone", (1, 63, 0): "stone"}
                if not protected:
                    blocks[(2, 64, 0)] = "lava"
                world = TravelWorld(blocks)
                world.items["stone_pickaxe"] = 1
                ex, state = world.session()
                remember_underground(state)
                with (patch.object(breakout.nav_control, "available", return_value=True),
                      patch.object(breakout, "is_protected_cell", side_effect=lambda cell: protected and cell == dest),
                      self.assertRaises(EnvBlocked)):
                    drive(breakout.BreakoutTerrain(), ex, state)
                self.assertFalse(ex.acts)

    def test_shore_step_edits_supported_water_then_uses_short_control_not_pathfinding(self):
        pad = (1, 64, 0)
        world = TravelWorld({(0, 64, 0): "water", pad: "water", (1, 63, 0): "stone"})
        world.items["dirt"] = 1
        world.st.update(in_water=True, submerged=False, on_ground=False)
        ex, state = world.session()

        def shore_control(_ex, _state, shore, **_kwargs):
            self.assertEqual(shore, (1, 65, 0))
            self.assertEqual(world.blocks[pad], "dirt")
            world.st.update(in_water=False, on_ground=True, pos=[1.5, 65, 0.5])
            yield {"op": "control"}
            return True

        with (patch.object(breakout.nav_control, "available", return_value=True),
              patch.object(breakout.nav_control, "control_shore_climb", side_effect=shore_control)):
            skill = breakout.BreakoutTerrain()
            steps = drive(skill, ex, state)
        self.assertEqual([step["op"] for step in steps], ["place", "control"])
        self.assertTrue(skill.unstuck)
        self.assertEqual(world.moves, 0)
        self.hit.assert_called_once()

    def test_a_control_receipt_without_movement_is_not_an_effective_unstick(self):
        world = TravelWorld(road())
        ex, state = world.session()

        def control(*_args, **_kwargs):
            yield {"op": "control"}
            return True

        with patch.object(breakout.nav_control, "control_unstick", side_effect=control):
            skill = breakout.BreakoutTerrain()
            with self.assertRaises(EnvBlocked):
                drive(skill, ex, state)
        self.assertFalse(skill.unstuck)
        self.assertEqual(world.moves, 0)
        self.hit.assert_not_called()

    def test_night_builds_exact_two_deep_seal_without_pathfinding_or_respawn(self):
        world = RespawnWorld(blocks=shaft(support=True))
        ex, state = world.session()
        skill = breakout.BreakoutTerrain(shelter_only=True)
        drive(skill, ex, state)
        self.assertEqual(edits(world), [("dig", D1), ("dig", D2), ("place", CAP)])
        self.assertNotIn("move_to", ex.acts)
        self.assertEqual(block_cell(state.pos), D2)
        info = shelter_at_stance(state, state.st)
        self.assertEqual(info["kind"], BURY_MODE)
        self.assertIs(info["breakout_night_work"], True)
        self.assertTrue(skill.unstuck)
        self.hit.assert_called_once()
        world.set_dawn(24000)
        drive(NightShelter(), ex, state)
        self.assertIsNone(state.get_sealed_shelter())
        self.assertEqual(block_cell(state.pos), CAP)

    def test_night_missing_pit_never_falls_back_to_open_route(self):
        world = RespawnWorld(blocks={**shaft(support=True), (0, 61, 0): "water"})
        ex, state = world.session()
        skill = breakout.BreakoutTerrain(shelter_only=True)
        with self.assertRaises(EnvBlocked):
            drive(skill, ex, state)
        self.assertFalse(ex.acts)
        self.assertFalse(skill.unstuck)
        self.hit.assert_not_called()

    def test_sealed_pit_dispatches_crafting_without_touching_walls_or_spending_exit_stock(self):
        class CraftWorld(RespawnWorld):
            craft = RichGridWorld.craft
            _need = RichGridWorld._need

        world = CraftWorld(blocks=shaft(support=True))
        world.items.update(oak_planks=4)
        ex, state = world.session()
        drive(breakout.BreakoutTerrain(shelter_only=True), ex, state)
        cp = CampaignPlanner(strategy="legacy", min_verified="offline")
        selected = cp.select(state, [])
        self.assertIsInstance(selected.skill, breakout.BreakoutPitCraft)
        before = edits(world)
        steps = drive(selected.skill, ex, state)
        self.assertEqual([step["op"] for step in steps], ["craft"])
        self.assertEqual(state.count("stick"), 4)
        self.assertEqual(edits(world), before)
        self.assertGreaterEqual(sum(breakout._bury_stock(state).values()), 2)
        self.assertTrue(shelter_at_stance(state, state.st)["breakout_night_work"])
