from __future__ import annotations

import unittest
from unittest.mock import patch

from mcagent.client import ApiError
from mcagent.runtime import EnvBlocked, Replan
from mcagent.skills.base import failure
from mcagent.skills.diamond_site import _DescentRejection, _observe_excavation
from mcagent.skills.iron import SmeltIron, _OreExclusions
from mcagent.skills.items import PASSABLE_COVER, SOLID_SUPPORT
from mcagent.skills.mine_shaft import horizontal_step
from mcagent.skills.mining import MineStepUnsafe, mine_step, safe_mine_column, try_craft_spare_stone_pick
from mcagent.skills.scripted_world import ScriptedWorld
from mcagent.skills.testing import GridWorld, drive
from test_diamond_mine_regression import IRON, STONE, MiningWorld
from test_iron_prospect_surface_retry import _ProspectWorld


class MossStairTests(unittest.TestCase):
    origin = (0, 81, 0)
    landing = (1, 80, 0)
    support = (1, 79, 0)
    cuts = ((1, 80, 0), (1, 81, 0), (1, 82, 0))

    def test_moss_block_stair_can_be_cut_and_supports_landing(self):
        world = GridWorld(
            pos=(0.5, 81.0, 0.5),
            blocks={
                (0, 80, 0): "stone", self.support: "moss_block", (1, 83, 0): "moss_block",
                **dict.fromkeys(self.cuts, "moss_block"),
            },
            items={"stone_pickaxe": 1},
        )
        ex, state = world.session()
        rejected = _DescentRejection()
        observed = _observe_excavation(ex, self.origin, self.cuts, (), landing=self.landing, rejected=rejected)
        self.assertIsNotNone(observed, rejected.reason)
        self.assertIn("moss_block", SOLID_SUPPORT)
        self.assertTrue(safe_mine_column(ex, self.landing))

        drive(mine_step(ex, state, self.landing, plug_caves=False), ex)

        self.assertEqual(state.pos, [1.5, 80.0, 0.5])
        self.assertEqual(world.blocks, {
            (0, 80, 0): "stone", self.support: "moss_block", (1, 83, 0): "moss_block",
        })

    def test_moss_carpet_cannot_support_stair_landing(self):
        world = GridWorld(
            pos=(0.5, 81.0, 0.5), blocks={(0, 80, 0): "stone", self.support: "moss_carpet"},
        )
        ex, _ = world.session()
        rejected = _DescentRejection()
        self.assertIn("moss_carpet", PASSABLE_COVER)
        self.assertNotIn("moss_carpet", SOLID_SUPPORT)
        self.assertFalse(safe_mine_column(ex, self.landing, ground_cover=True))
        self.assertIsNone(_observe_excavation(ex, self.origin, self.cuts, (), landing=self.landing, rejected=rejected))
        self.assertEqual(rejected.reason, "support")


class MineStepRecoveryTests(unittest.TestCase):
    target = (1, 65, 0)
    landing = (1, 63, 0)
    origin_floor = (0, 63, 0)

    def setUp(self):
        self.world = ScriptedWorld(
            blocks={self.origin_floor: "stone", (1, 62, 0): "stone", self.target: "grass_block"},
            items={"stone_pickaxe": 1},
        )
        self.ex, self.state = self.world.session()

    @staticmethod
    def allow_cut(_cell):
        yield from ()
        return True

    def run_step(self, **kwargs):
        return drive(mine_step(self.ex, self.state, self.landing, before_dig=self.allow_cut, **kwargs), self.ex)

    def interrupt_landing(self, *, grounded):
        landings = []

        def arrive_with_threat(world, *, pos, **_):
            world.st.update(pos=list(pos), on_ground=grounded)
            self.state.safety_intent = {"severity": "urgent"}
            return {"pos": list(pos)}

        self.world.queue("move_to", arrive_with_threat)
        with self.assertRaisesRegex(Replan, r"^interrupted: 探矿阶梯落地期间被安全调度抢占") as caught:
            self.run_step(after_step=landings.append)

        self.assertEqual(failure(caught.exception)[0], "interrupted")
        self.assertEqual(self.ex.acts.count("move_to"), 1)
        self.assertEqual(self.ex.acts[-1], "move_to")
        return [(s["pos"], s["on_ground"]) for s in landings]

    def test_urgent_safety_intent_records_grounded_landing_then_interrupts(self):
        self.assertEqual(self.interrupt_landing(grounded=True), [([1.5, 63.0, 0.5], True)])

    def test_urgent_safety_intent_does_not_record_airborne_landing(self):
        self.assertEqual(self.interrupt_landing(grounded=False), [])

    def test_supported_edge_recenters_before_cutting(self):
        self.world.st["pos"] = [0.5, 64.0, 0.95]

        steps = self.run_step()

        self.assertEqual(steps[0]["op"], "move_to")
        self.assertEqual(steps[0]["result"]["pos"], [0.5, 64.0, 0.5])
        self.assertNotIn(self.target, self.world.blocks)
        self.assertEqual(self.state.pos, [1.5, 63.0, 0.5])

    def test_ground_contact_on_neighbor_cannot_support_origin(self):
        self.world.st["pos"] = [0.5, 64.0, 0.95]
        del self.world.blocks[self.origin_floor]
        self.world.blocks[(0, 63, 1)] = "stone"

        with self.assertRaises(MineStepUnsafe) as caught:
            self.run_step()

        self.assertEqual(caught.exception.stage, "stance")
        self.assertEqual(self.ex.acts, [])
        self.assertEqual(self.world.blocks[self.target], "grass_block")

    def test_recenter_receipt_without_actual_motion_does_not_allow_cut(self):
        self.world.st["pos"] = [0.5, 64.0, 0.95]
        self.world.queue("move_to", {"pos": [0.5, 64.0, 0.5]})

        with self.assertRaises(MineStepUnsafe) as caught:
            self.run_step()

        self.assertEqual(caught.exception.stage, "stance")
        self.assertEqual(self.ex.acts, ["move_to"])
        self.assertEqual(self.world.blocks[self.target], "grass_block")

    def test_recenter_rechecks_floor_before_cutting(self):
        self.world.st["pos"] = [0.5, 64.0, 0.95]

        def recenter_and_lose_floor(world, *, pos, **_):
            world.st["pos"] = list(pos)
            world.blocks.pop(self.origin_floor)
            return {"pos": pos}

        self.world.queue("move_to", recenter_and_lose_floor)
        with self.assertRaises(MineStepUnsafe) as caught:
            self.run_step()

        self.assertEqual(caught.exception.stage, "stance")
        self.assertEqual(self.ex.acts, ["move_to"])
        self.assertEqual(self.world.blocks[self.target], "grass_block")

    def test_late_air_confirmation_continues_without_second_dig(self):
        def late_break(world, *, pos, **_):
            world.blocks.pop(tuple(pos))
            world.items["dirt"] = 1
            raise ApiError("dig_unconfirmed", "confirmation arrived late")

        self.world.queue("dig", late_break)
        after_cut = []

        def observe_cut():
            yield from ()
            after_cut.append(self.state.count("dirt"))

        self.run_step(after_dig=observe_cut)

        self.assertEqual(after_cut, [1])
        self.assertEqual(self.ex.acts, ["equip", "dig", "move_to"])
        self.assertEqual(self.state.pos, [1.5, 63.0, 0.5])

    def test_unchanged_block_is_dug_once_more_from_origin_without_collecting(self):
        def second_dig(world, *, pos, collect, tool, stop_on):
            self.assertEqual(tuple(pos), self.target)
            self.assertEqual(world.st["pos"], [0.5, 64.0, 0.5])
            self.assertFalse(collect)
            self.assertEqual(tool, "stone_pickaxe")
            self.assertEqual(stop_on, ("hurt", "death"))
            return {"dug": world.blocks.pop(tuple(pos)), "tool": "stone_pickaxe"}

        self.world.queue("dig", ApiError("dig_unconfirmed", "block remained"), second_dig)
        with patch("mcagent.skills.mining.time.sleep"):
            self.run_step()

        self.assertEqual(self.ex.acts, ["equip", "dig", "dig", "move_to"])
        self.assertEqual(self.state.pos, [1.5, 63.0, 0.5])
        self.assertEqual(self.world.blocks, {self.origin_floor: "stone", (1, 62, 0): "stone"})

    def test_surface_entry_retry_clears_only_unprotected_thin_snow(self):
        origin = (0, 64, 0)

        def block_with_layers(pos):
            block = read(pos)
            if tuple(pos) == origin and block["name"] == "snow":
                block["properties"] = {"layers": 1}
            return block

        def unconfirmed(world, *, pos, **_):
            self.assertEqual(tuple(pos), self.landing)
            world.st["pos"] = [0.5, 64.0, 0.8]
            raise ApiError("dig_unconfirmed", "block remained")

        def clear_snow(world, *, pos, collect, **_):
            self.assertEqual(tuple(pos), origin)
            self.assertEqual(world.st["pos"], [0.5, 64.0, 0.5])
            self.assertFalse(collect)
            return {"dug": world.blocks.pop(tuple(pos))}

        def retry_stair(world, *, pos, **_):
            self.assertEqual(tuple(pos), self.landing)
            self.assertEqual(world.st["pos"], [0.5, 64.0, 0.5])
            self.assertEqual(world.blocks.get(origin), "snow" if protected else None)
            return {"dug": world.blocks.pop(tuple(pos)), "tool": "stone_pickaxe"}

        for protected in (False, True):
            with self.subTest(protected=protected):
                world = ScriptedWorld(
                    blocks={self.origin_floor: "stone", origin: "snow",
                            (1, 62, 0): "stone", self.landing: "grass_block"},
                    items={"stone_pickaxe": 1},
                )
                ex, state = world.session()
                read = world.get_block
                digs = (unconfirmed, retry_stair) if protected else (unconfirmed, clear_snow, retry_stair)
                world.queue("dig", *digs)
                zones = [(origin[0], origin[2])] if protected else []
                with (
                    patch.object(world, "get_block", side_effect=block_with_layers),
                    patch("mcagent.loop.starter_skills.PROTECTED_ZONES", zones),
                    patch("mcagent.skills.mining.time.sleep"),
                ):
                    drive(mine_step(ex, state, self.landing, surface=False, recenter_unconfirmed=True,
                                    plug_caves=False, ground_cover=protected), ex)

                world.assert_exhausted()
                self.assertEqual(state.pos, [1.5, 63.0, 0.5])
                self.assertEqual(world.blocks[self.origin_floor], "stone")

    def test_stance_restore_returns_to_passable_ground_cover(self):
        origin = (0, 64, 0)
        self.world.blocks.update({origin: "short_grass", (0, 63, 1): "stone"})

        def cut_and_shift(world, *, pos, **_):
            world.st["pos"] = [0.5, 64.0, 1.5]
            return {"dug": world.blocks.pop(tuple(pos)), "tool": "stone_pickaxe"}

        self.world.queue("dig", cut_and_shift)
        drive(mine_step(self.ex, self.state, self.landing, plug_caves=False), self.ex)

        moves = [call["pos"] for method, call in self.world.calls if method == "move_to"]
        self.assertEqual(moves, [[0.5, 64.0, 0.5], [1.5, 63.0, 0.5]])
        self.assertEqual(self.world.blocks[origin], "short_grass")

    def test_preemption_during_wait_leaves_block_untouched(self):
        self.world.queue("dig", ApiError("dig_unconfirmed", "block remained"))
        with patch("mcagent.skills.mining.time.sleep", side_effect=lambda _: self.ex.emergency("test")):
            with self.assertRaises(Replan) as caught:
                self.run_step()

        self.assertNotIsInstance(caught.exception, MineStepUnsafe)
        self.assertEqual(self.ex.acts, ["equip", "dig"])
        self.assertEqual(self.world.blocks[self.target], "grass_block")

    def test_replaced_target_is_not_cut(self):
        def replace_target(_):
            self.world.blocks[self.target] = "stone"

        self.world.queue("dig", ApiError("dig_unconfirmed", "block remained"))
        with patch("mcagent.skills.mining.time.sleep", side_effect=replace_target):
            with self.assertRaises(MineStepUnsafe):
                self.run_step()

        self.assertEqual(self.ex.acts, ["equip", "dig"])
        self.assertEqual(self.world.blocks[self.target], "stone")

    def test_retry_respects_fresh_cut_budget(self):
        approvals = iter((True, False))

        def budget(_cell):
            yield from ()
            return next(approvals)

        self.world.queue("dig", ApiError("dig_unconfirmed", "block remained"))
        with patch("mcagent.skills.mining.time.sleep"), self.assertRaises(MineStepUnsafe) as caught:
            drive(mine_step(self.ex, self.state, self.landing, before_dig=budget), self.ex)

        self.assertEqual(caught.exception.stage, "budget")
        self.assertEqual(self.ex.acts, ["equip", "dig"])
        self.assertEqual(self.world.blocks[self.target], "grass_block")


class IronStairEntryRecoveryTests(unittest.TestCase):
    @staticmethod
    def prospect(ex, state):
        return drive(SmeltIron()._prospect(ex, state, _OreExclusions(), in_reach_only=False), ex)

    def test_supported_neighbor_reanchors_before_choosing_the_first_cut(self):
        for stand_y in (64, 63):
            with self.subTest(stand_y=stand_y):
                landing_y = stand_y - 1
                old_cut, new_cut = (1, 63, 0), (1, landing_y, 1)
                ore = (2, landing_y, 1)
                world = _ProspectWorld((0.5, 64, 0.95), {
                    old_cut: "stone", (1, 62, 0): "stone",
                    (0, stand_y - 1, 1): "stone", (1, landing_y - 1, 1): "stone",
                    new_cut: "stone", ore: "iron_ore",
                }, exposed_ore=ore)
                ex, state = world.session()

                self.prospect(ex, state)

                self.assertEqual(world.move_requests[0], ((0.5, float(stand_y), 1.5), 0))
                self.assertEqual(state.pos, [1.5, float(landing_y), 1.5])
                self.assertNotIn(new_cut, world.blocks)
                self.assertEqual(world.blocks[old_cut], "stone")
                self.assertEqual(world.blocks[(0, stand_y - 1, 1)], "stone")

    def test_unrecoverable_entry_waits_for_chunk_change(self):
        for neighbor, requests in (
            ({}, []),
            ({(0, 62, 1): "stone", (0, 65, 1): "stone"}, []),
            ({(0, 63, 1): "stone"}, [((0.5, 64.0, 1.5), 0)]),
        ):
            with self.subTest(neighbor=neighbor):
                target = (1, 63, 0)
                world = _ProspectWorld((0.5, 64, 0.95), {
                    target: "stone", (1, 62, 0): "stone", **neighbor,
                })
                ex, state = world.session()
                # An OK receipt on its own is not a verified reanchor.

                def stopped_short(*args, pos=None, rng=1, **kwargs):
                    world.move_requests.append((tuple(pos), rng))
                    return {"pos": pos}

                with patch.object(world, "move_to", new=stopped_short), self.assertRaises(EnvBlocked) as caught:
                    self.prospect(ex, state)

                self.assertEqual(caught.exception.missing_predicate, "dry_iron_shaft")
                self.assertEqual(caught.exception.wake_on, "chunk_moved")
                self.assertEqual(world.move_requests, requests)
                self.assertNotIn("dig", ex.acts)
                self.assertEqual(world.blocks[target], "stone")


class SparePickReturnTests(unittest.TestCase):
    home = [0.5, -35, 0.5]
    upper_step = [-1.5, -33, 0.5]

    def setUp(self):
        y = int(self.home[1])
        air = {(0, y + dy, 0) for dy in (0, 1, 2)}
        air.update({(-1, y + dy, 0) for dy in (1, 2, 3)})
        air.update({(-2, y + dy, 0) for dy in (2, 3)})
        air.update({(0, y + dy, 1) for dy in (0, 1)})
        blocks = {(x, by, z): "deepslate" for x in range(-2, 3) for by in range(y - 2, y + 5)
                  for z in range(-1, 3) if (x, by, z) not in air}
        self.world = MiningWorld(blocks, tools=[(IRON, 36), (STONE, 6)], held=1, pos=self.home,
                                 items={"crafting_table": 1, "cobblestone": 12, "stick": 4})
        self.ex, self.state = self.world.session()

    def descend(self):
        return drive(mine_step(self.ex, self.state, (1, -36, 0), plug_caves=False,
                               spare_pick_reserved={(-1, 0)}), self.ex)

    def reclaim_upstairs(self, **status):
        dig = self.world.dig

        def dig_and_collect(*args, **kwargs):
            receipt = dig(*args, **kwargs)
            if receipt.get("dug") == "crafting_table" and kwargs.get("collect"):
                # The table was recovered, but the player is now two treads up.
                self.world.st.update(pos=self.upper_step.copy(), **status)
            return receipt

        return patch.object(self.world, "dig", new=dig_and_collect)

    def test_reclaim_displacement_returns_to_origin_before_cutting(self):
        with self.reclaim_upstairs(), patch.object(self.world, "move_to", wraps=self.world.move_to) as move:
            self.descend()

        first_move = move.call_args_list[0].kwargs
        self.assertEqual(first_move["pos"], self.home)
        self.assertEqual(first_move["rng"], 0)
        self.assertEqual(first_move["timeout"], 8.0)
        self.assertEqual(first_move["stop_on"], ("hurt", "death"))
        self.assertEqual(self.state.pos, [1.5, -36, 0.5])
        self.assertNotIn((1, -36, 0), self.world.blocks)
        self.assertEqual(self.state.count("stone_pickaxe"), 2)

    def test_spare_craft_returns_success_after_reclaim_displacement(self):
        def craft():
            crafted = yield from try_craft_spare_stone_pick(
                self.ex, self.state, can_carve=True, preemptive=True, reserved_columns={(-1, 0), (1, 0)},
            )
            self.assertTrue(crafted)

        with self.reclaim_upstairs():
            drive(craft(), self.ex)
        self.assertEqual(self.state.pos, self.home)

    def test_failed_return_is_not_retried_and_does_not_cut(self):
        with self.reclaim_upstairs(), \
                patch.object(self.world, "move_to", side_effect=ApiError("path_not_found", "no route")) as move:
            with self.assertRaises(Replan):
                self.descend()

        move.assert_called_once()
        self.assertEqual(self.state.pos, self.upper_step)
        self.assertEqual(self.world.blocks[(1, -34, 0)], "deepslate")

    def test_return_receipt_alone_does_not_authorize_cutting(self):
        with self.reclaim_upstairs(), \
                patch.object(self.world, "move_to", return_value={"pos": self.home}) as move:
            with self.assertRaises(Replan):
                self.descend()

        move.assert_called_once()
        self.assertEqual(self.state.pos, self.upper_step)
        self.assertEqual(self.world.blocks[(1, -34, 0)], "deepslate")

    def test_reclaim_does_not_return_in_a_different_world_or_near_hostiles(self):
        for status in ({"dimension": "the_nether"}, {"nearest_hostile": {"dist": 3.0}}):
            with self.subTest(status=status):
                self.setUp()
                with self.reclaim_upstairs(**status), patch.object(self.world, "move_to") as move:
                    with self.assertRaises(Replan):
                        self.descend()
                move.assert_not_called()
                self.assertEqual(self.world.blocks[(1, -34, 0)], "deepslate")

    def displaced_restock(self, *_args, **_kwargs):
        self.world.st["pos"] = self.upper_step.copy()
        yield from ()
        return False

    def test_stair_recovers_displacement_left_by_restock(self):
        with patch("mcagent.skills.mining.restock_conservation_pick", new=self.displaced_restock):
            self.descend()
        self.assertEqual(self.state.pos, [1.5, -36, 0.5])

    def test_branch_recovers_displacement_left_by_restock(self):
        with patch("mcagent.skills.mine_shaft.restock_conservation_pick", new=self.displaced_restock):
            drive(horizontal_step(self.ex, self.state, (1, -35, 0), plug_caves=False,
                                  spare_pick_reserved={(-1, 0)}), self.ex)
        self.assertEqual(self.state.pos, [1.5, -35, 0.5])
