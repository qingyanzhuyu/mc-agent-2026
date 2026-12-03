"""矿井水平步进与顺采失败的离线回归。"""
from __future__ import annotations

import math
import time
import unittest

from mcagent.client import ApiError
from mcagent.runtime import Replan
from mcagent.skills.base import failure
from mcagent.skills.mine_shaft import branch_mine_level, horizontal_step
from mcagent.skills.sightline import block_cell
from mcagent.skills.testing import GridWorld, drive


class BranchWorld(GridWorld):
    def __init__(self, *, mob=None, wall=False):
        blocks = {
            (x, y, z): "stone"
            for x in range(-1, 3) for y in range(63, 67) for z in (-1, 0, 1)
        }
        del blocks[0, 64, 0], blocks[0, 65, 0]
        if not wall:
            del blocks[0, 64, -1], blocks[0, 65, -1]
        super().__init__(blocks=blocks, items={"stone_pickaxe": 1})
        self.mob = mob
        self.empty_status_reads = 0

    def status(self, timeout=10):
        if self.empty_status_reads:
            self.empty_status_reads -= 1
            return {}
        st = super().status(timeout)
        if self.mob is not None:
            # §3.1 reports distance but no position; §3.5 provides the coordinates.
            st["nearest_hostile"] = {"id": 1, "name": "zombie", "dist": round(math.dist(st["pos"], self.mob), 1)}
        return st

    def get_entities(self, radius, types):
        return {"entities": [{"id": 1, "name": "zombie", "type": "hostile", "pos": list(self.mob)}]}


def guarded_step(ex, state, before_dig=lambda _: iter(())):
    return horizontal_step(ex, state, (1, 64, 0), before_dig=before_dig)


class CoalDetourWorld(GridWorld):
    coal = (-5, 17, 0)
    approach = (-1, 16, 0)

    def __init__(self, error):
        blocks = {
            (x, y, z): "stone"
            for x in range(-6, 5)
            for y in range(15, 20)
            for z in range(-17, 18)
        }
        for x in range(-4, 1):
            del blocks[x, 16, 0], blocks[x, 17, 0]
        blocks[self.coal] = "coal_ore"
        super().__init__(pos=(0.5, 16, 0.5), blocks=blocks, items={"stone_pickaxe": 1})
        self.st["dimension"] = "overworld"
        self.error = error
        self.failed_approaches = []
        self.on_failure = None

    def find_blocks(self, *, types, radius, limit):
        if self.blocks.get(self.coal) == "coal_ore" and math.dist(self.st["pos"], self.coal) <= radius:
            return {"blocks": [{"name": "coal_ore", "pos": list(self.coal)}]}
        return {"blocks": []}

    def move_to(self, *args, pos=None, **kwargs):
        if block_cell(pos) == self.approach:
            self.failed_approaches.append(block_cell(self.st["pos"]))
            if self.on_failure is not None:
                self.on_failure()
            raise self.error
        return super().move_to(*args, pos=pos, **kwargs)


class MineShaftTests(unittest.TestCase):
    def test_horizontal_step_enters_each_newly_cut_cell(self):
        ranges = []

        class NearStoppingWorld(GridWorld):
            def move_to(self, *args, rng=1, pos=None, **kwargs):
                ranges.append(rng)
                # API §4.1：宽松移动在距离内可原地返回成功，即使还在上一格。
                dist = math.dist(self.st["pos"], pos)
                if rng >= 1 and dist <= rng:
                    return {"pos": list(self.st["pos"]), "dist": dist}
                return super().move_to(*args, rng=rng, pos=pos, **kwargs)

        blocks = {
            (x, y, z): "stone"
            for x in range(25599, 25604)
            for y in range(15, 19)
            for z in range(25592, 25595)
        }
        del blocks[25602, 16, 25593], blocks[25602, 17, 25593]
        world = NearStoppingWorld(pos=(25602.3, 16, 25593.5), blocks=blocks, items={"stone_pickaxe": 1})
        ex, state = world.session()

        for target in ((25601, 16, 25593), (25600, 16, 25593)):
            steps = drive(horizontal_step(ex, state, target), ex)
            self.assertEqual(block_cell(world.status()["pos"]), target)
            self.assertEqual([s["op"] for s in steps if s["op"] != "equip"], ["dig", "dig", "move_to"])
        self.assertEqual(len(ranges), 2)
        self.assertTrue(all(rng <= 0.3 for rng in ranges), ranges)

    def test_guarded_step_allows_wall_or_vertical_gap(self):
        for mob, wall in (((0.5, 64, -6.7), True), ((0.5, 60, -5.5), False), ((0.5, 68, -5.5), False)):
            with self.subTest(mob=mob, wall=wall):
                world = BranchWorld(mob=mob, wall=wall)
                ex, state = world.session()
                steps = drive(guarded_step(ex, state), ex)
                self.assertEqual(block_cell(world.st["pos"]), (1, 64, 0))
                self.assertEqual([s["op"] for s in steps if s["op"] != "equip"], ["dig", "dig", "move_to"])

    def test_guarded_step_stops_for_hostile_with_direct_access(self):
        world = BranchWorld(mob=(0.5, 64, -6.7))
        ex, state = world.session()
        with self.assertRaisesRegex(Replan, "直通近敌"):
            drive(guarded_step(ex, state), ex)
        self.assertEqual(ex.acts, [])

    def test_guarded_step_retries_empty_status_after_a_cut(self):
        class BriefStatusGapWorld(BranchWorld):
            def dig(self, *args, **kwargs):
                result = super().dig(*args, **kwargs)
                self.empty_status_reads = 1
                return result

        world = BriefStatusGapWorld()
        ex, state = world.session()
        steps = drive(guarded_step(ex, state), ex)
        self.assertEqual(block_cell(world.st["pos"]), (1, 64, 0))
        self.assertEqual([s["op"] for s in steps if s["op"] != "equip"], ["dig", "dig", "move_to"])

    def test_guarded_step_without_status_does_not_mine(self):
        world = BranchWorld()
        ex, state = world.session()
        world.empty_status_reads = 2
        with self.assertRaisesRegex(Replan, "/status 补读"):
            drive(guarded_step(ex, state), ex)
        self.assertEqual(ex.acts, [])

    def test_guarded_step_stops_if_safety_or_footing_changes_before_cut(self):
        for hazard, reason in (
            ("preempt", "安全抢占"), ("urgent", "安全抢占"), ("hurt", "受伤"),
            ("airborne", "干燥落地"), ("support", "脚下支撑"),
        ):
            with self.subTest(hazard=hazard):
                world = BranchWorld(mob=(0.5, 64, -6.7), wall=True)
                ex, state = world.session()

                def before_dig(_):
                    if hazard == "preempt":
                        ex._preempt_epoch += 1
                    elif hazard == "urgent":
                        state.set_safety_intent({"severity": "urgent", "kind": "flee"})
                    elif hazard == "hurt":
                        state.last_hurt_at = time.monotonic()
                        state.last_hurt_info = {"source": "mob"}
                    elif hazard == "airborne":
                        world.st["on_ground"] = False
                    else:
                        del world.blocks[0, 63, 0]
                    yield from ()

                with self.assertRaisesRegex(Replan, reason):
                    drive(guarded_step(ex, state, before_dig), ex)
                self.assertEqual(ex.acts, [])

    def test_unreachable_coal_at_first_scan_does_not_stop_or_retry_during_both_ribs(self):
        for code, pos in (("path_not_found", None), ("path_not_found", [0.2, 16, 0.5]),
                          ("out_of_reach", None)):
            with self.subTest(code=code, pos=pos):
                world = CoalDetourWorld(ApiError(code))
                if pos is not None:
                    world.on_failure = lambda: world.st.update(pos=pos)
                ex, state = world.session()

                steps = drive(branch_mine_level(
                    ex, state, level_y=16, target_ores=("iron_ore",), bonus_ores=("coal_ore",),
                    track_primary_shaft=False,
                ), ex)

                self.assertEqual(steps[0]["error_code"], code)
                self.assertEqual(world.failed_approaches, [(0, 16, 0)])
                digs = {tuple(step["pos"]) for step in steps if step["op"] == "dig"}
                self.assertLessEqual({(0, y, sign * n) for n in range(1, 17)
                                      for sign in (-1, 1) for y in (16, 17)}, digs)
                self.assertEqual(world.blocks[world.coal], "coal_ore")

    def test_coal_approach_failure_never_resumes_cutting_from_a_different_cell(self):
        world = CoalDetourWorld(ApiError("path_not_found"))
        world.on_failure = lambda: world.st.update(pos=[-0.5, 16, 0.5])
        ex, state = world.session()

        with self.assertRaises(Replan):
            drive(branch_mine_level(
                ex, state, level_y=16, target_ores=("iron_ore",), bonus_ores=("coal_ore",),
                track_primary_shaft=False,
            ), ex)

        self.assertEqual(ex.acts, ["move_to"])

    def test_coal_approach_failure_preserves_safety_interruption(self):
        world = CoalDetourWorld(ApiError("path_not_found", extra={"cause": "hurt"}))
        ex, state = world.session()

        with self.assertRaises(Replan) as raised:
            drive(branch_mine_level(
                ex, state, level_y=16, target_ores=("iron_ore",), bonus_ores=("coal_ore",),
                track_primary_shaft=False,
            ), ex)

        self.assertEqual(failure(raised.exception)[1]["cause"], "hurt")
        self.assertEqual(ex.acts, ["move_to"])
