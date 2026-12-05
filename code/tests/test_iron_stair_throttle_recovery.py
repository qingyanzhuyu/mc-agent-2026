"""Iron stair scan cadence and bounded, dry stance recovery."""
from __future__ import annotations

import math
import unittest
from unittest.mock import patch

from mcagent.client import ApiError
from mcagent.runtime import EnvBlocked, Replan
from mcagent.skills.iron import (
    IRON_ORES, SmeltIron, _IRON_BRANCH_ROUNDS, _OreExclusions, _iron_route_cooling, _spent_shallow_shaft,
)
from mcagent.skills.mine_shaft import shaft_entry_cooling
from mcagent.skills.mining import mine_step
from mcagent.skills.scripted_world import ScriptedWorld
from mcagent.skills.sightline import block_cell
from mcagent.skills.testing import GridWorld, drive
from mcagent.skills.world_memo import memo_for


class ProspectWorld(GridWorld):
    def __init__(self, *, start_y, length, ore, exposed_by):
        blocks = {(0, start_y - 1, 0): "stone"}
        for x in range(1, length + 1):
            y = start_y - x
            blocks.update({(x, y + dy, 0): "stone" for dy in (-1, 0, 1, 2)})
        super().__init__((0.5, start_y, 0.5), blocks=blocks, items={"stone_pickaxe": 1})
        self.st["held"] = {"name": "stone_pickaxe"}
        self.ore = ore
        self.exposed_by = exposed_by
        self.iron_scans = []

    def find_blocks(self, types=None, radius=16, limit=20):
        if tuple(types or ()) != IRON_ORES:
            return {"blocks": []}
        self.iron_scans.append((math.floor(self.st["pos"][0]), radius))
        if self.exposed_by not in self.blocks and math.dist(self.st["pos"], self.ore) <= radius:
            return {"blocks": [{"name": "iron_ore", "pos": list(self.ore)}]}
        return {"blocks": []}


class UnconfirmedProspectWorld(ProspectWorld):
    def __init__(self, *, unconfirmed, late_break=(), **kwargs):
        super().__init__(**kwargs)
        self.unconfirmed = dict(unconfirmed)
        self.late_break = late_break

    def status(self, timeout=10):
        st = super().status(timeout)
        return {**st, "held": {**st["held"], "durability": [80, 131]}}

    def inventory(self, timeout=10):
        inv = super().inventory(timeout)
        for row in inv["items"]:
            if row["name"] == "stone_pickaxe":
                row["durability"] = [80, 131]
            elif row["name"] == "iron_pickaxe":
                row["durability"] = [200, 250]
        return inv

    def dig(self, pos, collect=True, *, tool=None, stop_on=None):
        cell = tuple(pos)
        if tool is not None:
            self._need(tool)
        if not self.unconfirmed.get(cell):
            result = super().dig(pos, collect=collect, stop_on=stop_on)
            self.calls[-1][1]["tool"] = result["tool"] = tool
            return result
        self.calls.append(("dig", {"pos": list(pos), "tool": tool}))
        self.unconfirmed[cell] -= 1
        if cell in self.late_break:
            del self.blocks[cell]
        self.st["pos"][0] = math.floor(self.st["pos"][0]) + 0.2
        raise ApiError("dig_unconfirmed", "missing server block update")


class IronStairScanTests(unittest.TestCase):
    def prospect(self, world):
        ex, state = world.session()
        found = []

        def run():
            found.extend((yield from SmeltIron()._prospect(ex, state, _OreExclusions(), in_reach_only=False)))

        drive(run(), ex)
        return found

    def test_regular_shaft_widens_after_every_four_landings(self):
        world = ProspectWorld(start_y=67, length=8, ore=(25, 59, 0), exposed_by=(8, 59, 0))
        self.assertEqual(self.prospect(world), [[25, 59, 0]])
        self.assertEqual(world.iron_scans, [
            (0, 64), (1, 8), (2, 8), (3, 8), (4, 8), (4, 32),
            (5, 8), (6, 8), (7, 8), (8, 8), (8, 32),
        ])

    def test_high_shaft_landing_scans_shallow_ore_beyond_eight_blocks(self):
        world = ProspectWorld(start_y=79, length=8, ore=(19, 71, 0), exposed_by=(8, 71, 0))
        self.assertEqual(self.prospect(world), [[19, 71, 0]])
        self.assertEqual(world.st["pos"], [8.5, 71.0, 0.5])
        # 0e0ba97 赛中把高处井梯的浅层扫铁半径从 16 扩到 30（_HIGH_ORE_RADIUS）
        self.assertEqual(world.iron_scans, [(x, 30) for x in range(9)])

    def test_ore_exposed_by_upper_cut_is_found_after_landing(self):
        world = ProspectWorld(start_y=64, length=1, ore=(2, 63, 0), exposed_by=(1, 65, 0))
        self.assertEqual(self.prospect(world), [[2, 63, 0]])
        self.assertEqual(world.iron_scans, [(0, 64), (1, 8)])
        self.assertEqual(world.st["pos"], [1.5, 63.0, 0.5])

    @staticmethod
    def mining_actions(world):
        return [(op, tuple(args["pos"])) for op, args in world.calls if op in ("dig", "move_to")]

    def test_unconfirmed_stair_cut_recenters_before_retry_and_lands(self):
        cut = (1, 65, 0)
        world = UnconfirmedProspectWorld(
            start_y=64, length=1, ore=(2, 63, 0), exposed_by=cut, unconfirmed={cut: 1},
        )
        world.items["iron_pickaxe"] = 1
        self.assertEqual(self.prospect(world), [[2, 63, 0]])
        self.assertEqual(self.mining_actions(world)[:3], [
            ("dig", cut), ("move_to", (0.5, 64.0, 0.5)), ("dig", cut),
        ])
        self.assertEqual([args["tool"] for op, args in world.calls if op == "dig"
                          and tuple(args["pos"]) == cut], ["stone_pickaxe", "stone_pickaxe"])
        self.assertEqual(world.st["pos"], [1.5, 63.0, 0.5])

    def test_stair_turns_after_retry_fails_or_same_footing_budget_is_used(self):
        cut, lower_cut, alternate = (1, 65, 0), (1, 64, 0), (-1, 65, 0)
        for failures in ({cut: 2}, {cut: 1, lower_cut: 1}):
            with self.subTest(failures=failures):
                world = UnconfirmedProspectWorld(
                    start_y=64, length=1, ore=(-2, 63, 0), exposed_by=alternate, unconfirmed=failures,
                )
                world.blocks.update({(-1, y, 0): "stone" for y in range(62, 66)})
                self.assertEqual(self.prospect(world), [[-2, 63, 0]])
                attempts = [("dig", cut), ("move_to", (0.5, 64.0, 0.5)), ("dig", cut)]
                if lower_cut in failures:
                    attempts.append(("dig", lower_cut))
                self.assertEqual(self.mining_actions(world)[:len(attempts) + 1], attempts + [("dig", alternate)])
                self.assertEqual(world.st["pos"], [-0.5, 63.0, 0.5])

    def test_confirmed_late_break_does_not_resync_or_retry(self):
        cut = (1, 65, 0)
        world = UnconfirmedProspectWorld(
            start_y=64, length=1, ore=(2, 63, 0), exposed_by=cut, unconfirmed={cut: 1}, late_break=(cut,),
        )
        self.assertEqual(self.prospect(world), [[2, 63, 0]])
        self.assertEqual(self.mining_actions(world), [
            ("dig", cut), ("dig", (1, 64, 0)), ("dig", (1, 63, 0)), ("move_to", (1.5, 63.0, 0.5)),
        ])

    def test_branch_cut_resyncs_once_before_extending_or_trying_other_rib(self):
        cut = (0, 17, 1)
        for failures, direction, late_break in ((1, 1, False), (2, -1, False), (1, 1, True)):
            with self.subTest(failures=failures, late_break=late_break):
                ore = (0, 16, direction * 2)
                world = UnconfirmedProspectWorld(
                    start_y=16, length=0, ore=ore, exposed_by=(0, 17, direction),
                    unconfirmed={cut: failures}, late_break=(cut,) if late_break else (),
                )
                world.items["iron_pickaxe"] = 1
                world.blocks.update({(x, y, z): "stone"
                                     for x in range(-2, 3) for y in range(15, 20) for z in range(-3, 4)
                                     if (x, y, z) not in ((0, 16, 0), (0, 17, 0))})
                world.blocks[ore] = "iron_ore"
                next_cut = (0, 16, 1) if direction == 1 else (0, 17, -1)
                self.assertEqual(self.prospect(world), [list(ore)])
                expected = [("dig", cut)]
                if not late_break:
                    expected.extend([("move_to", (0.5, 16.0, 0.5)), ("dig", cut)])
                expected.append(("dig", next_cut))
                self.assertEqual(self.mining_actions(world)[:len(expected)], expected)
                self.assertEqual([args["tool"] for op, args in world.calls if op == "dig"
                                  and tuple(args["pos"]) == cut], ["stone_pickaxe"] * (1 if late_break else 2))
                self.assertEqual(world.st["pos"], [0.5, 16.0, direction + 0.5])


SHALLOW_ROUTE = [(x, 20 - x, 0) for x in range(5)]  # (0,20,0) -> (4,16,0)
SHALLOW_ENTRY, SHALLOW_BOTTOM = SHALLOW_ROUTE[0], SHALLOW_ROUTE[-1]
SURFACE_STANCE = (0.5, 20.0, 4.5)


class ShallowShaftWorld(ScriptedWorld):
    """一口已采空的 Y=16 浅铁井：井梯干燥可走，井底没有可采的暴露铁矿。"""

    def __init__(self, *, branch_index=None):
        blocks = {(x, y - 1, z): "stone" for x, y, z in SHALLOW_ROUTE}
        super().__init__(SURFACE_STANCE, blocks=blocks, items={"stone_pickaxe": 2})
        self.st["held"] = {"name": "stone_pickaxe"}
        self.branch_index = dict(branch_index or {})

    def find_blocks(self, types=None, radius=16, limit=20, properties=None, mature=None):
        return {"blocks": []}

    def get_entities(self, radius=32, types=None):
        return {"entities": []}


class SpentShallowShaftTests(unittest.TestCase):
    """C-1487：Y=16 鱼骨耗尽后不要每次唤醒都白走 40 秒回同一死井底。"""

    def open_shaft(self, world):
        ex, state = world.session()
        memo_for(state).set_mine_shaft(
            SHALLOW_ENTRY, lowest_pos=SHALLOW_BOTTOM, branch_index=world.branch_index,
            route=[list(cell) for cell in SHALLOW_ROUTE],
        )
        return ex, state

    @staticmethod
    def prospect(ex, state):
        return SmeltIron(count=1)._prospect(ex, state, _OreExclusions(), in_reach_only=False)

    @staticmethod
    def walked(world):
        return [block_cell(args["pos"]) for op, args in world.calls if op == "move_to" and args.get("pos")]

    def test_empty_y16_branch_cools_the_mouth_after_rewalking_the_old_shaft(self):
        world = ShallowShaftWorld()
        ex, state = self.open_shaft(world)
        self.assertFalse(shaft_entry_cooling(state, SHALLOW_ENTRY, dimension="overworld"))

        with self.assertRaises(EnvBlocked) as raised:
            drive(self.prospect(ex, state), ex)

        self.assertIn("铁层支道搜索未发现", str(raised.exception))
        # 回归点：复走旧井底到 Y=16 后 searched_layer 为真，旧分支会跳过冷却。
        self.assertIn(SHALLOW_BOTTOM, self.walked(world))
        self.assertTrue(shaft_entry_cooling(state, SHALLOW_ENTRY, dimension="overworld"))
        self.assertTrue(_iron_route_cooling(state, SHALLOW_ENTRY, "overworld"))

    def test_exhausted_y16_mouth_is_not_rewalked_before_the_next_trip(self):
        world = ShallowShaftWorld(branch_index={"16": _IRON_BRANCH_ROUNDS})
        ex, state = self.open_shaft(world)
        self.assertEqual(
            _spent_shallow_shaft(state, memo_for(state).get_mine_shaft(), "overworld"), SHALLOW_ENTRY,
        )

        with self.assertRaises(EnvBlocked):
            drive(self.prospect(ex, state), ex)

        walked = set(self.walked(world))
        self.assertFalse(walked.intersection(SHALLOW_ROUTE))
        self.assertEqual(block_cell(state.pos), (0, 20, 4))
        self.assertFalse(shaft_entry_cooling(state, SHALLOW_ENTRY, dimension="overworld"))


class MineStepRecoveryTests(unittest.TestCase):
    def make_world(self):
        world = ScriptedWorld(
            items={"stone_pickaxe": 1},
            blocks={(-1, 64, 0): "stone", (0, 63, 0): "stone", (0, 63, 1): "stone",
                    **{(1, y, 0): "stone" for y in range(62, 66)}},
        )
        world.st["held"] = {"name": "stone_pickaxe"}
        return world

    @staticmethod
    def move_requests(world):
        return [(args["pos"], args["rng"], args["timeout"])
                for op, args in world.calls if op == "move_to"]

    @staticmethod
    def step_with_drift(ex, state, world, *, dig_y, drift, **status):
        for record in mine_step(ex, state, (1, 63, 0)):
            yield record
            if record["op"] == "dig" and record["pos"][1] == dig_y:
                world.st.update(pos=list(drift), **status)

    @staticmethod
    def arrive(world, *, pos, **_):
        world.st.update(pos=list(pos), on_ground=True)
        return {"pos": list(pos)}

    def test_realigns_from_previous_step_mid_cut_or_neighbor_before_descent(self):
        for dig_y, drift in ((65, (-0.1, 65.0, 0.5)), (63, (0.5, 64.0, 1.01))):
            with self.subTest(dig_y=dig_y, drift=drift):
                world = self.make_world()
                world.queue("move_to", self.arrive, self.arrive)
                ex, state = world.session()
                drive(self.step_with_drift(ex, state, world, dig_y=dig_y, drift=drift), ex)
                moves = self.move_requests(world)
                self.assertEqual(moves[0], ([0.5, 64.0, 0.5], 0, 6.0))
                self.assertEqual([pos for pos, _, _ in moves], [[0.5, 64.0, 0.5], [1.5, 63.0, 0.5]])
                self.assertEqual([args["pos"][1] for op, args in world.calls if op == "dig"], [65, 64, 63])

    def test_unsafe_offset_does_not_move_or_cut_further(self):
        for status, floor in (({"in_water": True}, "stone"), ({"on_ground": False}, "stone"), ({}, "air")):
            with self.subTest(status=status, floor=floor):
                world = self.make_world()
                world.blocks[(-1, 64, 0)] = floor
                ex, state = world.session()
                with self.assertRaises(Replan):
                    drive(self.step_with_drift(ex, state, world, dig_y=65, drift=(-0.1, 65.0, 0.5),
                                               **status), ex)
                self.assertEqual(ex.acts, ["dig"])

    def test_success_receipt_without_stance_change_does_not_resume_digging(self):
        world = self.make_world()
        world.queue("move_to", {"pos": [0.5, 64.0, 0.5]})
        ex, state = world.session()
        with self.assertRaisesRegex(Replan, "站位"):
            drive(self.step_with_drift(ex, state, world, dig_y=65, drift=(-0.1, 65.0, 0.5)), ex)
        self.assertEqual(ex.acts, ["dig", "move_to"])

    @staticmethod
    def still_falling(world, *, pos, **_):
        # G-084: the successful coarse move can report feet within the target cell mid-fall.
        world.st.update(pos=[pos[0], pos[1] + 0.9, pos[2]], on_ground=False)
        return {"pos": world.st["pos"]}

    def test_waits_for_ground_even_when_airborne_feet_are_already_in_target_cell(self):
        world = self.make_world()
        world.queue("move_to", self.still_falling)
        ex, state = world.session()
        observed = []

        with patch("mcagent.skills.mining.time") as clock:
            clock.sleep.side_effect = lambda _: self.arrive(world, pos=[1.5, 63.0, 0.5])
            drive(mine_step(ex, state, (1, 63, 0), after_step=observed.append), ex)

        self.assertEqual([(st["pos"], st["on_ground"]) for st in observed], [([1.5, 63.0, 0.5], True)])
        self.assertEqual(ex.acts.count("move_to"), 1)

    def test_coarse_move_still_above_landing_uses_one_precise_move(self):
        for aligned in (True, False):
            with self.subTest(aligned=aligned):
                world = self.make_world()

                def one_block_high(w, *, pos, **_):
                    w.st.update(pos=[pos[0], pos[1] + 1, pos[2]], on_ground=False)
                    return {"pos": w.st["pos"]}

                world.queue("move_to", one_block_high, self.arrive if aligned else self.still_falling)
                ex, state = world.session()
                observed = []
                flow = mine_step(ex, state, (1, 63, 0), after_step=observed.append)
                with patch("mcagent.skills.mining.time") as clock:
                    if aligned:
                        drive(flow, ex)
                    else:
                        with self.assertRaisesRegex(Replan, "未确认到达落脚点"):
                            drive(flow, ex)

                total_wait = sum(call.args[0] for call in clock.sleep.call_args_list)
                self.assertGreater(total_wait, 0)
                self.assertLessEqual(total_wait, 0.3 if aligned else 0.6)
                self.assertEqual(self.move_requests(world)[1:], [([1.5, 63.0, 0.5], 0.35, 4.0)])
                self.assertEqual([st["pos"] for st in observed], [[1.5, 63.0, 0.5]] if aligned else [])
