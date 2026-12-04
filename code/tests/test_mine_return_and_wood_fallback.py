"""Mine exits and repeated wood stock dispatch after failed mine exits."""
from __future__ import annotations

import unittest
from unittest.mock import patch

from mcagent.client import ApiError
from mcagent.loop.policy import CampaignPlanner, PlanDecision, RulePlanner
from mcagent.loop.starter_skills import CraftGear, GatherWood
from mcagent.runtime import EnvBlocked, Replan
from mcagent.skills import nav
from mcagent.skills.base import _COOLDOWN, rec
from mcagent.skills.batch_dig import FAST_DIG_REACH
from mcagent.skills.field import collect_drops
from mcagent.skills.mine_return import _climb_out_stairs, is_underground_in_mine
from mcagent.skills.reach_check import log_base_stance
from mcagent.skills.scripted_world import ScriptedWorld
from mcagent.skills.sightline import can_reach_block, eye_to_block_dist
from mcagent.skills.surface_return import is_underground, observe_surface_return, remember_underground
from mcagent.skills.t2_overworld import HarvestHoneyAndWax
from mcagent.skills.testing import GridWorld, drive
from mcagent.skills.voxel_cache import voxel_cache_for
from mcagent.skills.world_memo import memo_for
from tests.test_loop_soak import WoodPickupWorld
from tests.test_starter_sightline import SightlineSkillWorld

_WOOD_STOCK = "维持木料安全库存"
_CROSS = ((0, 0), (2, 0), (0, 2), (-2, 0), (0, -2))


class _BatchWorld(GridWorld):
    def get_blocks_batch(self, positions, **kwargs):
        return {cell: self.get_block(cell) for cell in positions}


class MineCeilingTests(unittest.TestCase):
    def test_high_overhang_with_open_side_is_not_a_mine(self):
        for world_cls in (GridWorld, _BatchWorld):
            for material in ("dirt", "stone"):
                for columns in (_CROSS[:1], _CROSS[:1] + _CROSS[2:]):
                    with self.subTest(world=world_cls.__name__, roof=material, columns=columns):
                        world = world_cls(pos=(0.5, 68, 0.5), blocks={(x, 70, z): material for x, z in columns})
                        ex, state = world.session()
                        self.assertFalse(is_underground_in_mine(ex, state))

    def test_high_cavern_has_a_natural_roof_out_to_twenty_blocks(self):
        for world_cls in (GridWorld, _BatchWorld):
            for side in ("stone", "oak_leaves"):
                with self.subTest(world=world_cls.__name__, side=side):
                    blocks = {(x - 1, 125, z - 1): "stone" for x, z in _CROSS}
                    blocks[-1, 125, -3] = side
                    ex, state = world_cls(pos=(-0.5, 105, -0.5), blocks=blocks).session()
                    self.assertEqual(is_underground_in_mine(ex, state), side == "stone")


class MineExitLedgeTests(unittest.TestCase):
    @staticmethod
    def _climb(world, target_y, *, max_steps=8):
        ex, state = world.session()
        result = []

        def climb():
            result.append((yield from _climb_out_stairs(ex, state, target_y=target_y, max_steps=max_steps)))

        return drive(climb(), ex), result[0]

    @staticmethod
    def _ledge_world():
        x, y, z = 25615, 80, 12789
        return GridWorld(pos=(x + 0.3, y, z + 0.8), items={"cobblestone": 4}, blocks={
            (x - 1, y - 1, z): "coal_ore",  # First placement overlaps the player.
            (x, y - 1, z + 1): "dirt",      # The nearest same-height landing.
            (x + 1, y, z + 1): "stone",     # Existing tread reachable from that landing.
        })

    def test_ledge_moves_to_solid_ground_before_climbing(self):
        world = self._ledge_world()

        _, escaped = self._climb(world, 83, max_steps=1)

        self.assertTrue(escaped)
        self.assertEqual([(op, args["pos"]) for op, args in world.calls], [
            ("move_to", [25615.5, 80.0, 12790.5]),
            ("move_to", [25616.5, 81.0, 12790.5]),
        ])

    def test_stalled_ledge_move_tries_other_directions(self):
        world = self._ledge_world()
        world.blocks[(25615, 79, 12788)] = "dirt"
        move_to = world.move_to
        short_moves = []

        def stall_level_move(*args, pos, **kwargs):
            if pos[1] == 80:
                short_moves.append(pos)
                raise ApiError("stalled", "ledge move did not change position")
            return move_to(*args, pos=pos, **kwargs)

        with patch.object(world, "move_to", side_effect=stall_level_move):
            steps, escaped = self._climb(world, 83)

        self.assertTrue(escaped)
        self.assertEqual(short_moves, [[25615.5, 80.0, 12790.5]])
        self.assertIn([25614, 80, 12789],
                      [s["pos"] for s in steps if s.get("error_code") == "step_up_overlap"])
        self.assertEqual(world.st["pos"], [25615.5, 81.0, 12788.5])

    def test_all_four_overlaps_exhaust_the_local_climb(self):
        floors = ((1, 79, 0), (-1, 79, 0), (0, 79, 1), (0, 79, -1))
        world = GridWorld(pos=(0.5, 80, 0.5), items={"cobblestone": 4},
                          blocks=dict.fromkeys((*floors, (0, 79, 0)), "stone"))

        # A single fixed AABB cannot overlap all four neighbors; inject each local rejection.
        with patch("mcagent.skills.mine_return.step_up_1x2", side_effect=nav.StepUpOverlap("blocked")):
            steps, escaped = self._climb(world, 83)

        self.assertIs(escaped, False)
        self.assertCountEqual([s["pos"] for s in steps
                               if s["op"] == "place" and s.get("error_code") == "step_up_overlap"],
                              [[x, y + 1, z] for x, y, z in floors])


class WoodTrunkBatchTests(unittest.TestCase):
    def _world(self, trunk, *, interrupt=None):
        trace = []

        class TrunkWorld(WoodPickupWorld):
            def dig(self, pos, collect=True, *, stop_on=None):
                trace.append(("dig", tuple(pos), collect, stop_on))
                if interrupt and tuple(pos) == trunk[1]:
                    return {"interrupted_by": interrupt}
                return super().dig(pos, collect=collect, stop_on=stop_on)

            def get_entities(self, radius=32, types=None):
                if types == ["item"]:
                    trace.append(("scan",))
                return super().get_entities(radius=radius, types=types)

            def move_to(self, *args, entity_id=None, **kwargs):
                trace.append(("move", entity_id))
                return super().move_to(*args, entity_id=entity_id, **kwargs)

        x, _, z = trunk[0]
        world = TrunkWorld(
            blocks={**dict.fromkeys(trunk, "oak_log"), (0, 63, 0): "dirt", (x, 63, z): "dirt"},
            pickup_pos=[x + 0.5, 64, z + 0.5],
        )
        world.st.update(dimension="overworld", time_of_day=14000, nearest_hostile=None)
        return world, trace

    def test_three_reachable_logs_defer_pickup_on_both_wood_paths(self):
        trunk = [(2, y, 0) for y in range(64, 67)]
        for night_start in (False, True):
            with self.subTest(night_start=night_start):
                world, trace = self._world(trunk)
                ex, state = world.session()
                drive(GatherWood(count=3, night_start=night_start), ex, state)
                self.assertEqual(trace, [
                    *(("dig", cell, False, ("hurt", "death")) for cell in trunk),
                    ("scan",), ("move", world.pickup_id),
                ])
                self.assertEqual(state.count("oak_log"), 3)

    def test_log_outside_fast_reach_keeps_single_pickup(self):
        lower, upper = (4, 64, 0), (4, 65, 0)
        world, trace = self._world([lower, upper])
        world.st["pos"][0] = 0.4  # Lower log is beyond FAST_DIG_REACH but within normal dig reach.
        ex, state = world.session()
        drive(GatherWood(count=2, night_start=True), ex, state)

        self.assertEqual(trace, [
            ("dig", upper, True, ("hurt", "death")), ("dig", lower, True, ("hurt", "death")),
        ])
        self.assertEqual(state.count("oak_log"), 2)

    def test_interrupted_cut_does_not_start_another_cut_or_pickup(self):
        trunk = [(2, y, 0) for y in range(64, 67)]
        for cause in ("hurt", "death"):
            with self.subTest(cause=cause):
                world, trace = self._world(trunk, interrupt=cause)
                ex, state = world.session()
                with self.assertRaisesRegex(Replan, cause):
                    drive(GatherWood(count=3), ex, state)
                self.assertEqual(trace, [
                    ("dig", trunk[0], False, ("hurt", "death")), ("dig", trunk[1], False, ("hurt", "death")),
                ])


class WoodStockFallbackTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(_COOLDOWN, clear=True))
        self.now = 100.0
        self.world = GridWorld(pos=(15.5, 68, 0.5), items={"stone_pickaxe": 1})
        self.world.st["dimension"] = "overworld"
        self.ex, self.state = self.world.session()
        self.planner = CampaignPlanner(strategy="rule", ledger=(), registry={"gather_wood": GatherWood},
                                       clock=lambda: self.now)

    def _choose(self, *, pos=None, dimension=None, **items):
        if pos is not None:
            self.world.st["pos"] = pos
        if dimension is not None:
            self.world.st["dimension"] = dimension
        self.world.items.update(items)
        self.state.set_status(self.world.status())
        self.state.set_inventory(self.world.inventory())
        return self.planner.select(self.state, [])

    def _stock_skill(self):
        decision = self._choose()
        self.assertEqual(decision.reason, _WOOD_STOCK)
        return decision.skill

    def _block(self, skill, predicate, *, wake_on="cell_or_inventory_changed"):
        self.planner.record_environment_block(skill, EnvBlocked(
            "当前站位无可通行路线", missing_predicate=predicate,
            searched_volume="当前站位附近", wake_on=wake_on,
        ), self.state)

    def test_stock_fallback_requires_overworld(self):
        for dim in ("the_nether", "minecraft:the_end", ""):
            with self.subTest(dim=dim):
                self.assertNotEqual(self._choose(dimension=dim).reason, _WOOD_STOCK)
        self.assertEqual(self._choose(dimension="minecraft:overworld").reason, _WOOD_STOCK)

    def test_known_shaft_depth_blocks_stock_but_the_entrance_does_not(self):
        memo_for(self.state).set_mine_shaft([10, 73, 0], lowest_y=63, lowest_pos=[20, 63, 0])
        self.assertNotEqual(self._choose().reason, _WOOD_STOCK)
        self.assertEqual(self._choose(pos=(10.5, 73, 0.5)).reason, _WOOD_STOCK)

    def test_mine_exit_failure_survives_inventory_and_cell_wake(self):
        # An explicitly requested wood task can also discover that the mine exit is blocked.
        self._block(GatherWood(count=1), "mine_exit_route")
        self.assertNotEqual(self._choose(cobblestone=1).reason, _WOOD_STOCK)
        self.assertIsNone(self.planner.rules.environment_block("acq:wood"))
        self.now += 180
        self.assertNotEqual(self._choose(pos=(16.5, 69, 0.5), cobblestone=2).reason, _WOOD_STOCK)
        # A parked surface route permits bounded local work without releasing the underground gate.
        waiting = self._choose(pos=(16.5, 78, 0.5))
        self.assertEqual(waiting.skill.name, "idle_ore")
        self.assertTrue(waiting.filler)
        self.assertTrue(waiting.objective_deferred)
        self.assertTrue(is_underground(self.state))
        self.world.blocks[16, 77, 0] = "grass_block"
        observe_surface_return(self.ex, self.state)
        self.assertEqual(self._choose().reason, _WOOD_STOCK)

    def test_two_stock_failures_back_off_across_inventory_and_chunk_wake(self):
        self._stock_skill()
        self.planner.record_skill_outcome("gather_wood", ok=False)
        self.now += 20
        self._block(self._stock_skill(), "exposed_log", wake_on="chunk_moved")

        self.now += 89
        self.assertNotEqual(self._choose(pos=(16.5, 68, 0.5), cobblestone=1).reason, _WOOD_STOCK)
        self.assertIsNotNone(self.planner.rules.environment_block("acq:wood"))
        self.assertEqual(self._choose(pos=(39.5, 68, 0.5)).reason, _WOOD_STOCK)
        self.assertIsNone(self.planner.rules.environment_block("acq:wood"))

        # Once the regional block wakes, test the independent same-site retry timer.
        self.planner.record_skill_outcome("gather_wood", ok=False)
        self._stock_skill()
        self.planner.record_skill_outcome("gather_wood", ok=False)
        self.now += 89
        self.assertNotEqual(self._choose(cobblestone=2).reason, _WOOD_STOCK)
        self.now += 1
        self._stock_skill()
        self.planner.record_skill_outcome("gather_wood", ok=False)
        self.assertNotEqual(self._choose(cobblestone=3).reason, _WOOD_STOCK)
        self.assertEqual(self._choose(pos=(56.5, 68, 0.5)).reason, _WOOD_STOCK)
        self.planner.record_skill_outcome("gather_wood", ok=False)
        self._stock_skill()  # Moving far enough resets the failure budget.
        self.planner.record_skill_outcome("gather_wood", ok=True)
        self._stock_skill()
        self.planner.record_skill_outcome("gather_wood", ok=False)
        self._stock_skill()  # Success breaks the streak.

    def test_toolless_recovery_is_not_subject_to_stock_backoff(self):
        for _ in range(2):
            self._stock_skill()
            self.planner.record_skill_outcome("gather_wood", ok=False)
        self.assertNotEqual(self._choose().reason, _WOOD_STOCK)
        self.assertEqual(self._choose(stone_pickaxe=0).reason, _WOOD_STOCK)

    def test_non_stock_outcomes_do_not_count_toward_the_streak(self):
        planner = RulePlanner(ledger=(), registry={"gather_wood": GatherWood}, clock=lambda: self.now)
        self.assertEqual(planner.choose(self.state).reason, _WOOD_STOCK)
        planner.record_skill_outcome("gather_wood", ok=False)
        planner.record_skill_outcome("gather_wood", ok=False)
        self.assertEqual(planner.choose(self.state).reason, _WOOD_STOCK)

    def test_async_replacement_of_stock_does_not_count_as_stock_failure(self):
        self._stock_skill()
        self.planner.record_skill_outcome("gather_wood", ok=False)
        replacement = GatherWood(count=1)
        with patch("mcagent.loop.strategy.poll_async_scheduler", return_value=PlanDecision(
            replacement, "llm", "补齐模型目标用料",
        )):
            self.assertIs(self._choose().skill, replacement)
        self.planner.record_skill_outcome("gather_wood", ok=False)
        self._stock_skill()

    def test_async_surface_choice_is_gated_at_the_tactical_dispatch_boundary(self):
        remember_underground(self.state)
        proposal = PlanDecision(HarvestHoneyAndWax(), "llm", "迟到的地表派发", llm_ms=15.0)
        with (
            patch("mcagent.loop.strategy.poll_async_scheduler", return_value=proposal),
            patch.object(self.planner.rules, "choose", return_value=PlanDecision(None, "idle", "无常规兜底")),
        ):
            decision = self.planner._strategy.select(self.state, [])
        self.assertIsNone(decision.skill)
        self.assertTrue(decision.env_stalled)
        self.assertIsNone(decision.idle_wake_on)
        self.assertTrue(decision.objective_deferred)
        self.assertEqual(decision.llm_ms, 15.0)

    def test_async_choice_rechecks_newly_missing_pick_before_dispatch(self):
        remember_underground(self.state)

        def finish_model(*_):
            self.world.items.pop("stone_pickaxe")
            self.state.set_inventory(self.world.inventory())
            return PlanDecision(CraftGear(item="stone_pickaxe"), "llm", "迟到的合成派发", llm_ms=15.0)

        with (
            patch("mcagent.loop.strategy.poll_async_scheduler", side_effect=finish_model),
            patch.object(self.planner.rules, "choose", return_value=PlanDecision(None, "idle", "无常规兜底")),
        ):
            decision = self.planner._strategy.select(self.state, [])
        self.assertTrue(decision.mine_recovery)
        self.assertEqual(decision.llm_ms, 15.0)

    def test_async_surface_proposal_cannot_run_during_parked_return(self):
        remember_underground(self.state)
        with patch("mcagent.loop.strategy.poll_async_scheduler", return_value=PlanDecision(
            GatherWood(count=1), "llm", "迟到的地表派发", llm_ms=15.0,
        )):
            decision = self.planner._strategy.select(self.state, [])
        self.assertIsNone(decision.skill)
        self.assertTrue(decision.env_stalled)
        self.assertIsNone(decision.idle_wake_on)
        self.assertEqual(decision.llm_ms, 15.0)

    def test_sync_llm_rule_fallback_preserves_parked_surface_return(self):
        planner = CampaignPlanner(strategy="rule", use_llm=True, ledger=(), registry={"gather_wood": GatherWood})
        remember_underground(self.state)
        with patch("mcagent.loop.strategy_async.skill_choice.choose", return_value=(None, ["无合法选择"], 1)) as model:
            decision = planner.select(self.state, [])
        model.assert_called_once()
        self.assertIsNone(decision.skill)
        self.assertTrue(decision.env_stalled)
        self.assertIsNone(decision.idle_wake_on)
        self.assertTrue(decision.objective_deferred)
        self.assertEqual(decision.llm_attempts, 1)

    def test_short_land_fallback_yields_to_mine_exit(self):
        planner = RulePlanner(ledger=())

        def choose():
            decision = planner._choose_explore_fallback(
                self.state, scout_radius=12, scout_reason="附近陆地", nearby_land_only=True,
            )
            return decision.skill.name

        self.assertEqual(choose(), "scout_island")
        remember_underground(self.state)
        self.assertEqual(choose(), "return_to_surface")


class WoodBaseStanceTests(unittest.TestCase):
    def test_mangrove_has_a_dry_stance_two_blocks_from_the_trunk(self):
        log = (0, 68, 0)
        for floor in ("mud", "mangrove_roots", "muddy_mangrove_roots"):
            with self.subTest(floor=floor):
                world = _BatchWorld(pos=(2.5, 64, 0.5), blocks={
                    log: "mangrove_log",
                    **{(0, y, 0): "mangrove_roots" for y in range(65, 68)},
                    (2, 63, 0): floor,
                })
                ex, state = world.session()
                stance = log_base_stance(ex, state, log, protected=lambda _: False)
                self.assertEqual(stance, (2.5, 64, 0.5))
                self.assertLessEqual(eye_to_block_dist(stance, log), FAST_DIG_REACH)
                self.assertTrue(can_reach_block(ex, stance, log, reach=FAST_DIG_REACH))

    def test_mangrove_approach_moves_to_footing_then_harvests(self):
        log = (0, 68, 0)
        world = SightlineSkillWorld(pos=(4.5, 64, 0.5), blocks={
            log: "mangrove_log",
            **{(0, y, 0): "mangrove_roots" for y in range(65, 68)},
            (2, 63, 0): "mud",
            (3, 63, 0): "mud",
            (4, 63, 0): "mud",
        })
        ex, state = world.session()
        steps = drive(GatherWood(count=1), ex, state)
        self.assertEqual([(step["op"], step["pos"]) for step in steps],
                         [("move_to", [2.5, 64, 0.5]), ("dig", list(log))])
        self.assertEqual(state.count("mangrove_log"), 1)

    def test_contiguous_trunk_can_be_cut_from_its_lower_base(self):
        log, base = (0, 70, 0), (0, 64, 0)
        world = _BatchWorld(pos=(2.5, 64, 2.5), blocks={
            **{(0, y, 0): "birch_log" for y in range(64, 71)},
            (1, 63, 1): "dirt",
            (2, 63, 2): "dirt",
        })
        ex, state = world.session()
        stance = log_base_stance(ex, state, log, protected=lambda _: False)
        self.assertEqual(stance, (1.5, 64, 1.5))
        self.assertGreater(eye_to_block_dist(stance, log), FAST_DIG_REACH)
        self.assertTrue(can_reach_block(ex, stance, base, reach=FAST_DIG_REACH))

    def test_mangrove_skips_wet_or_occluded_footing(self):
        log = (0, 68, 0)
        for obstacle in ("waterlogged", "wall"):
            with self.subTest(obstacle=obstacle):
                world = _BatchWorld(pos=(2.5, 64, 0.5), blocks={
                    log: "mangrove_log",
                    **{(0, y, 0): "muddy_mangrove_roots" for y in range(65, 68)},
                    (2, 63, 0): "mangrove_roots",
                    (-2, 63, 0): "mud",
                })
                if obstacle == "wall":
                    world.blocks.update({(1, y, 0): "stone" for y in range(64, 71)})

                def get_block(pos):
                    block = GridWorld.get_block(world, pos)
                    if obstacle == "waterlogged" and tuple(pos) == (2, 63, 0):
                        block["properties"] = {"waterlogged": True}
                    return block

                ex, state = world.session()
                with patch.object(world, "get_block", side_effect=get_block):
                    stance = log_base_stance(ex, state, log, protected=lambda _: False)
                self.assertEqual(stance, (-1.5, 64, 0.5))

    def test_floating_canopy_has_no_stance_with_ground_outside_eye_reach(self):
        log = (0, 71, 0)
        for blocks in ({}, {(1, 63, 0): "dirt", (2, 65, 2): "dirt"}):
            with self.subTest(blocks=blocks):
                world = _BatchWorld(blocks={log: "oak_log", **blocks})
                ex, state = world.session()
                self.assertIsNone(log_base_stance(ex, state, log, protected=lambda _: False))


class WoodShoreTests(unittest.TestCase):
    def test_failed_landing_blocks_remote_wood_until_a_local_change(self):
        world = SightlineSkillWorld(blocks={(12, 64, 0): "oak_log"})
        world.st.update(in_water=True, submerged=False, on_ground=False)
        ex, state = world.session()
        wood = GatherWood(count=1)
        with (patch("mcagent.skills.escape.escape_water_to_shore", return_value=iter(())) as shore,
              self.assertRaises(EnvBlocked) as caught):
            drive(wood, ex, state)
        shore.assert_called_once_with(ex, state)
        self.assertEqual(ex.acts, [])
        self.assertEqual(caught.exception.missing_predicate, "dry_wood_shore")
        self.assertEqual(caught.exception.wake_on, "cell_or_inventory_changed")

        planner = RulePlanner(ledger=())
        planner.record_environment_block(wood, caught.exception, state)
        self.assertIsNotNone(planner.environment_block("acq:wood"))
        world.st.update(in_water=False, on_ground=True)  # Landed in the same foot cell.
        state.set_status(world.status())
        planner.refresh_environment_blocks(state)
        self.assertIsNone(planner.environment_block("acq:wood"))

    def test_landing_then_wood_uses_new_position(self):
        world = SightlineSkillWorld(blocks={(20, 64, 0): "oak_log", (18, 63, 0): "dirt"})
        world.st.update(in_water=True, submerged=False, on_ground=False)
        ex, state = world.session()

        def land(ex, state):
            dest = [18.5, 64.0, 0.5]
            moved = ex.move_to(pos=dest, rng=0.4)
            world.st.update(in_water=False, on_ground=True)
            yield rec("move_to", moved, pos=dest)
            return True

        with patch("mcagent.skills.escape.escape_water_to_shore", side_effect=land):
            steps = drive(GatherWood(count=1), ex, state)
        self.assertEqual(ex.acts, ["move_to", "dig"])
        self.assertEqual(steps[-1]["pos"], [20, 64, 0])
        self.assertEqual(state.count("oak_log"), 1)

    def test_approach_that_ends_in_water_seeks_shore_before_retry(self):
        world = SightlineSkillWorld(blocks={(7, 64, 0): "oak_log", (15, 64, 0): "oak_log"})
        ex, state = world.session()

        def fall_in(*args, **kwargs):
            world.st.update(in_water=True, on_ground=False, pos=[2.5, 63.0, 0.5])
            raise ApiError("move_timeout", "fell in the water")

        with (patch.object(world, "move_to", side_effect=fall_in) as move,
              patch("mcagent.skills.escape.escape_water_to_shore", return_value=iter(())) as shore,
              self.assertRaises(EnvBlocked) as caught):
            drive(GatherWood(count=1), ex, state)
        shore.assert_called_once_with(ex, state)
        move.assert_called_once()  # C-381 may short-control toward shore, but cannot retry a tree.
        self.assertEqual(move.call_args.kwargs["pos"], [7, 64, 0])
        self.assertEqual(caught.exception.missing_predicate, "dry_wood_shore")

    def test_failed_landing_can_still_dig_a_reachable_log(self):
        world = SightlineSkillWorld(blocks={(2, 65, 0): "oak_log", (12, 64, 0): "birch_log"})
        world.st.update(in_water=True, submerged=False, on_ground=False)
        ex, state = world.session()
        with patch("mcagent.skills.escape.escape_water_to_shore", return_value=iter(())) as shore:
            drive(GatherWood(count=1), ex, state)
        shore.assert_called_once_with(ex, state)
        self.assertEqual(ex.acts, ["dig"])
        self.assertEqual(state.count("oak_log"), 1)

    def test_high_only_near_scan_expands_before_navigation(self):
        high, low = (10, 83, 0), (40, 65, 0)
        for has_low in (True, False):
            with self.subTest(has_low=has_low):
                blocks = {high: "birch_log", (10, 82, 0): "stone"}
                if has_low:
                    blocks[low] = "oak_log"
                world = SightlineSkillWorld(blocks=blocks)
                ex, state = world.session()
                if has_low:
                    drive(GatherWood(count=1), ex, state)
                else:
                    with self.assertRaises(EnvBlocked):
                        drive(GatherWood(count=1), ex, state)
                calls = [(op, args.get("radius") if op == "find_blocks" else args.get("pos"))
                         for op, args in world.calls if op in ("find_blocks", "move_to")]
                self.assertEqual(calls[:2], [("find_blocks", 32), ("find_blocks", 64)])
                self.assertEqual([pos for op, pos in calls if op == "move_to"], [list(low)] if has_low else [])
                self.assertEqual(state.count("oak_log"), int(has_low))

    def test_high_hit_with_a_low_contiguous_trunk_approaches_the_trunk_base(self):
        world = SightlineSkillWorld(
            blocks={(7, y, 0): "birch_log" for y in range(64, 81)},
            stuck_moves={(7, 64, 0): (6.5, 64.0, 0.5)},
        )
        ex, state = world.session()
        canopy = {"blocks": [{"name": "birch_log", "pos": [7, 80, 0]}]}
        with patch.object(world, "find_blocks", return_value=canopy):
            steps = drive(GatherWood(count=1), ex, state)
        self.assertEqual([(step["op"], step["pos"]) for step in steps],
                         [("move_to", [7, 64, 0]), ("dig", [7, 64, 0])])
        self.assertEqual(state.count("birch_log"), 1)

    def test_near_steep_birch_still_blocks_navigation(self):
        # The base is 19 blocks up and 14.7 blocks horizontally from the feet.
        base = (14, 83, 0)
        world = SightlineSkillWorld(pos=(-0.2, 64, 0.5), blocks={
            base: "birch_log", (14, 84, 0): "birch_log",
            (14, 82, 0): "dirt", (13, 82, 0): "dirt",
        })
        ex, state = world.session()
        with self.assertRaisesRegex(EnvBlocked, "高出站位超过十格"):
            drive(GatherWood(count=1), ex, state)
        self.assertEqual(ex.acts, [])
        self.assertTrue(voxel_cache_for(state).is_unreachable("gather_wood", base))

    def test_far_gentle_hillside_reaches_the_trunk_base(self):
        base = (40, 78, 0)
        for nearby_cliff in (False, True):
            with self.subTest(nearby_cliff=nearby_cliff):
                blocks = {(x, 64 + x * 13 // 40, 0): "dirt" for x in range(41)}
                blocks.update({base: "oak_log", (40, 79, 0): "oak_log"})
                if nearby_cliff:
                    blocks[(14, 84, 4)] = "birch_log"
                world = SightlineSkillWorld(pos=(0.5, 65, 0.5), blocks=blocks)
                ex, state = world.session()
                steps = drive(GatherWood(count=1), ex, state)
                moves = [s["pos"] for s in steps if s["op"] == "move_to"]
                self.assertGreater(len(moves), 1)
                self.assertGreaterEqual(moves[-1][1], 76)
                self.assertEqual((steps[-1]["op"], steps[-1]["pos"]), ("dig", list(base)))
                self.assertEqual(state.count("oak_log"), 1)

    def test_expanded_scan_prefers_low_trunk_over_gentle_hillside(self):
        high = (24, 78, 0)
        for low_y in (65, 75):
            with self.subTest(low_y=low_y):
                low = (-40, low_y, 0)
                blocks = {(-x, 64 + x * (low_y - 65) // 40, 0): "dirt" for x in range(41)}
                blocks.update({low: "oak_log", high: "birch_log", (24, 77, 0): "dirt", (23, 77, 0): "dirt"})
                world = SightlineSkillWorld(pos=(0.5, 65, 0.5), blocks=blocks)
                ex, state = world.session()
                steps = drive(GatherWood(count=1), ex, state)
                self.assertTrue(all(s["pos"][0] < 0 for s in steps if s["op"] == "move_to"))
                self.assertEqual((steps[-1]["op"], steps[-1]["pos"]), ("dig", list(low)))
                self.assertEqual(state.count("oak_log"), 1)

    def test_memo_high_trunk_uses_resolved_base_for_rise_limit(self):
        base, top = (40, 78, 0), (40, 91, 0)
        blocks = {(x, 64 + x * 13 // 40, 0): "dirt" for x in range(41)}
        blocks.update({(40, y, 0): "oak_log" for y in range(base[1], top[1] + 1)})
        world = SightlineSkillWorld(pos=(0.5, 65, 0.5), blocks=blocks)
        ex, state = world.session()
        memo_for(state).mark_reachable(top, category="wood", block="oak_log")
        with patch.object(world, "find_blocks", return_value={"blocks": []}):
            steps = drive(GatherWood(count=1), ex, state)
        self.assertEqual((steps[-1]["op"], steps[-1]["pos"]), ("dig", list(base)))
        self.assertEqual(state.count("oak_log"), 1)

    def test_far_steep_log_is_not_cached_as_unreachable(self):
        base = (16, 76, 0)
        blocks = {(x, 69 + (x - 1) * 6 // 15, 0): "dirt" for x in range(1, 17)}
        blocks.update({base: "birch_log", (0, 64, 0): "dirt"})
        world = SightlineSkillWorld(pos=(0.5, 65, 0.5), blocks=blocks)
        ex, state = world.session()
        with self.assertRaisesRegex(EnvBlocked, "高出站位超过十格"):
            drive(GatherWood(count=1), ex, state)
        self.assertEqual(ex.acts, [])
        self.assertFalse(voxel_cache_for(state).is_unreachable("gather_wood", base))

        world.st["pos"] = [1.5, 70, 0.5]  # Still within the voxel cache's 6-block clearing radius.
        steps = drive(GatherWood(count=1), ex, state)
        self.assertEqual((steps[-1]["op"], steps[-1]["pos"]), ("dig", list(base)))
        self.assertEqual(state.count("birch_log"), 1)

    def test_two_stationary_timeouts_only_require_relocation_at_the_shore(self):
        targets = ((6, 64, 0), (12, 64, 0))
        for shore in (False, True):
            with self.subTest(shore=shore):
                blocks = dict.fromkeys(targets, "oak_log")
                if shore:
                    blocks[(0, 63, 1)] = "water"
                world = SightlineSkillWorld(
                    blocks=blocks, items={"acacia_log": 2},
                    move_failures={targets[0]: "timeout", targets[1]: "move_timeout"},
                )
                ex, state = world.session()
                wood = GatherWood(count=1)
                with self.assertRaises(EnvBlocked) as caught:
                    drive(wood, ex, state)
                self.assertEqual(ex.acts, ["move_to", "move_to"])
                self.assertEqual(caught.exception.missing_predicate,
                                 "reachable_wood_site" if shore else "reachable_log_route")
                self.assertEqual(caught.exception.wake_on,
                                 "chunk_moved" if shore else "cell_or_inventory_changed")
                planner = RulePlanner(ledger=())
                planner.record_environment_block(wood, caught.exception, state)
                for x, blocked in ((0.5, True), (1.5, shore), (25.5, False)):
                    world.st["pos"] = [x, 64.0, 0.5]
                    state.set_status(world.status())
                    planner.refresh_environment_blocks(state)
                    self.assertEqual(planner.environment_block("acq:wood") is not None, blocked)

    def test_dry_stall_allows_prep_wood_to_resume_after_one_cell(self):
        near, far = (6, 64, 0), (12, 64, 0)
        world = SightlineSkillWorld(
            # Keep prep_wood needed even if a workbench can be reused.
            blocks={near: "acacia_log", far: "acacia_log"}, items={"acacia_log": 1},
            move_failures={near: "stalled", far: "stalled"},
        )
        ex, state = world.session()
        planner = RulePlanner(registry={"gather_wood": GatherWood}, target_goal="prep_wood")
        first = planner.choose_for_objective(state).skill
        shore_cell = (0, 63, 1)
        get_block = world.get_block

        def observe(pos):
            if tuple(pos) == shore_cell:
                return {"name": "oak_stairs", "properties": {"waterlogged": True}}
            return get_block(pos)

        # A single waterlogged solid beside the bot isn't a bay to relocate around.
        self.assertIsInstance(first, GatherWood)
        with (patch.object(world, "get_block", side_effect=observe),
              self.assertRaises(EnvBlocked) as caught):
            drive(first, ex, state)
        planner.record_environment_block(first, caught.exception, state)
        self.assertIsNone(planner.choose_for_objective(state).skill)

        # A single step exposes another trunk, still in the same chunk and inventory.
        new_trunk = (1, 64, 3)
        world.blocks[new_trunk] = "acacia_log"
        world.st["pos"] = [1.5, 64.0, 0.5]
        state.set_status(world.status())
        second = planner.choose_for_objective(state).skill
        self.assertIsInstance(second, GatherWood)
        steps = drive(second, ex, state)
        self.assertEqual([(step["op"], step["pos"]) for step in steps], [("dig", list(new_trunk))])
        self.assertEqual(state.count("acacia_log"), 2)


class FallingWoodPickupTests(unittest.TestCase):
    def test_observed_upper_trunk_drop_is_collected_under_the_tree(self):
        lower, upper = (2, 64, 0), (2, 65, 0)
        world = ScriptedWorld(blocks={
            (0, 63, 0): "dirt", (2, 63, 0): "dirt", lower: "oak_log", upper: "oak_log",
        })
        ex, state = world.session()
        drops = [{"id": 7, "item": "oak_logx2", "pos": [2.5, 65.2, 0.5]}]

        def arrive(w, *, pos, **_):
            w.st["pos"] = list(pos)
            return {"pos": pos}

        def land_drop(_delay):
            if world.st["pos"] == [2.5, 64, 0.5]:
                world.items["oak_log"] = 2

        def cut_and_collect():
            for pos in (lower, upper):
                yield rec("dig", ex.dig(pos, collect=False), pos=pos)
            yield from collect_drops(ex, state, "oak_log", count=2, observed=drops)

        world.queue("move_to", arrive)
        with patch("mcagent.skills.field.time.sleep", side_effect=land_drop):
            drive(cut_and_collect(), ex)
        self.assertEqual(ex.acts, ["dig", "dig", "move_to"])
        self.assertEqual(state.count("oak_log"), 2)

    def test_scanned_drop_can_land_three_blocks_below(self):
        world = ScriptedWorld(blocks={(0, 63, 0): "dirt", (2, 63, 0): "dirt"})
        ex, state = world.session()
        world.queue("get_entities", {"entities": [
            {"id": 7, "name": "item", "item": "oak_logx1", "pos": [2.5, 67.2, 0.5]},
        ]})

        def arrive(w, *, pos, **_):
            w.st["pos"] = list(pos)
            if pos == [2.5, 64, 0.5]:
                w.items["oak_log"] = 1
            return {"pos": pos}

        world.queue("move_to", arrive)
        with patch("mcagent.skills.field.time.sleep"):
            drive(collect_drops(ex, state, "oak_log", max_targets=1), ex)
        self.assertEqual(state.count("oak_log"), 1)

    def test_does_not_project_drops_through_liquid_or_beyond_three_blocks(self):
        for obstructed, drop_y in (("water", 67.2), ("lava", 67.2), ("air", 68.2)):
            with self.subTest(obstructed=obstructed, drop_y=drop_y):
                world = ScriptedWorld(blocks={
                    (0, 63, 0): "dirt", (2, 63, 0): "dirt", (2, 66, 0): obstructed,
                })
                ex, state = world.session()
                drops = [{"id": 7, "item": "oak_logx1", "pos": [2.5, drop_y, 0.5]}]
                drive(collect_drops(ex, state, "oak_log", observed=drops), ex)
                self.assertEqual(ex.acts, [])
