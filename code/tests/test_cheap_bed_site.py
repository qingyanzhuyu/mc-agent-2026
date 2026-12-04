"""Offline tests for bounded, in-place bed-site preparation (C-1234)."""
import unittest
from unittest.mock import patch

from mcagent.client import ApiError
from mcagent.runtime import Replan
from mcagent.skills.spawn_bed import BindSpawnBed
from mcagent.skills.survival_camp import SleepInBed, _bed_head
from mcagent.skills.testing import drive
from mcagent.skills.world_memo import memo_for
from tests.test_bed_spawn import BED, SpawnBedWorld


FOOT, HEAD = (1, 64, 0), (2, 64, 0)
FILL = (2, 63, 0)
EXIT = (-1, 64, 0)
OLD_FOOT, OLD_HEAD = (59, 64, 0), (60, 64, 0)


class PadWorld(SpawnBedWorld):
    def __init__(self, *, night=False, mine=False, relocation=False):
        super().__init__(items={"cobblestone": 1, "stone_pickaxe": 1, **({} if relocation else {BED: 1})},
                         is_day=not night, time_of_day=15000 if night else 1000,
                         click_receipt={"slept": True} if night else None)
        # Deliberately replace FoodWorld's default flat floor. Only the east pair can be
        # prepared; the western passage is the exit and the other holes have no anchor.
        self.blocks = {(0, 63, 0): "stone", (-1, 63, 0): "stone", (-2, 63, 0): "stone",
                       (1, 63, 0): "stone", (2, 62, 0): "stone", (-2, 64, 0): "crafting_table",
                       FOOT: "stone" if mine else "dirt"}
        if mine:
            self.blocks.update({(x, 67, 0): "stone" for x in range(-1, 3)})
            self.blocks.update({(-1, 64, 0): "stone", (-2, 65, 0): "stone", (1, 65, 0): "stone"})
        if relocation:
            self.blocks.update({(x, 63, z): "stone" for x in range(55, 65) for z in range(-2, 3)})
            self.install_bed(OLD_FOOT, OLD_HEAD)

    def dig(self, pos, collect=True, *, tool=None, stop_on=None):
        if tuple(pos) != OLD_FOOT:
            assert not collect, "preparing the pad must not leave the stance to collect drops"
            assert self.st["pos"] == [0.5, 64.0, 0.5]
        return super().dig(pos, collect, tool=tool, stop_on=stop_on)

    def place(self, item, pos=None, *, stop_on=None):
        if item == BED:
            foot = tuple(pos)
            head = _bed_head(self.status(), foot)
            if head is None or any(self.blocks.get((x, y - 1, z)) not in ("stone", "cobblestone")
                                   for x, y, z in (foot, head)):
                raise ApiError("no_support", "both bed halves need support")
        return super().place(item, pos, stop_on=stop_on)

    def mutations(self):
        return [(op, tuple(args["pos"])) for op, args in self.calls if op in {"dig", "place"}]


class CheapBedSiteTests(unittest.TestCase):
    def session(self, world, *, mine=False):
        ex, state = world.session()
        memo = memo_for(state)
        memo.record_station("crafting_table", (-2, 64, 0))
        if mine:
            memo.set_mine_shaft((-2, 66, 0), lowest_pos=(0, 64, 0),
                                route=((-2, 66, 0), (-1, 65, 0), (0, 64, 0)))
        return ex, state, memo

    def test_bind_regrades_pad_and_confirms_both_halves_before_clicking(self):
        world = PadWorld()
        ex, state, memo = self.session(world)
        with patch("mcagent.skills.bed_site.card_hit") as hit:
            drive(BindSpawnBed(), ex, state)
        self.assertEqual([args[0] for args, _ in hit.call_args_list], ["C-1234", "C-1234"])

        self.assertEqual(world.mutations(), [("dig", FOOT), ("place", FILL), ("place", FOOT)])
        self.assertEqual(memo.get_respawn_bed()["pos"], HEAD)
        self.assertEqual(world.blocks[FILL], "cobblestone")
        self.assertEqual(world.blocks[(-2, 64, 0)], "crafting_table")
        self.assertNotIn(EXIT, world.blocks)
        placed = next(i for i, (op, args) in enumerate(world.calls) if op == "place" and args["item"] == BED)
        clicked = next(i for i, (op, _) in enumerate(world.calls) if op == "interact")
        self.assertEqual({args["pos"] for op, args in world.calls[placed:clicked]
                          if op == "get_block" and args["name"] == BED}, {FOOT, HEAD})

    def test_bed_skills_open_dry_mine_side_pad_without_cutting_roof_or_exit(self):
        for skill in (BindSpawnBed, SleepInBed):
            with self.subTest(skill=skill.name):
                world = PadWorld(night=skill is SleepInBed, mine=True)
                ex, state, memo = self.session(world, mine=True)
                route = memo.get_mine_shaft()["route"]

                def retained_terrain():
                    return {cell: name for cell, name in world.blocks.items() if cell[0] <= 0 or cell[1] == 67}

                exit_before = retained_terrain()
                drive(skill(), ex, state)
                self.assertEqual(world.mutations(), [("dig", (1, 65, 0)), ("dig", FOOT),
                                                     ("place", FILL), ("place", FOOT)])
                if skill is SleepInBed:
                    self.assertTrue(state.snapshot()["is_sleeping"])
                else:
                    self.assertEqual(memo.get_respawn_bed()["pos"], HEAD)
                self.assertEqual(memo.get_mine_shaft()["route"], route)
                self.assertEqual(retained_terrain(), exit_before)

    def test_prefers_natural_pad_for_both_skills(self):
        for skill in (BindSpawnBed, SleepInBed):
            with self.subTest(skill=skill.name):
                world = PadWorld(night=skill is SleepInBed)
                natural = (0, 64, 1)
                world.blocks[(0, 63, 1)] = world.blocks[(0, 63, 2)] = "stone"
                ex, state, _ = self.session(world)
                drive(skill(), ex, state)
                self.assertEqual(world.mutations(), [("place", natural)])
                self.assertEqual(state.count("cobblestone"), 1)

    def test_invalid_pad_is_rejected_before_any_dig(self):
        for hazard in ("void", "water", "lava", "gravel", "unknown", "protected",
                       "station", "recorded_exit", "only_exit", "no_stock"):
            with self.subTest(hazard=hazard):
                world = PadWorld()
                ex, state, memo = self.session(world)
                if hazard == "void":
                    world.blocks.pop((2, 62, 0))
                elif hazard == "unknown":
                    world.blocks[(1, 65, 0)] = "occluded"
                elif hazard == "gravel":
                    world.blocks[(1, 65, 0)] = "gravel"
                elif hazard in ("water", "lava"):
                    world.blocks[(1, 64, 1)] = hazard
                elif hazard == "protected":
                    memo.mark_protected(FOOT)
                elif hazard == "station":
                    memo.record_station("furnace", FOOT)
                elif hazard == "recorded_exit":
                    memo.set_mine_shaft(HEAD)
                elif hazard == "only_exit":
                    world.blocks.pop((-1, 63, 0))
                elif hazard == "no_stock":
                    world.items.pop("cobblestone")
                before = dict(world.blocks)
                with self.assertRaises(Replan):
                    drive(BindSpawnBed(), ex, state)
                self.assertEqual(world.mutations(), [])
                self.assertEqual(world.blocks, before)

    def test_guard_checks_remaining_plan_again_after_each_mutation(self):
        world = PadWorld()
        ex, state, _ = self.session(world)
        flow = BindSpawnBed().run(ex, state)
        self.assertEqual(next(flow)["op"], "dig")
        world.blocks[(2, 63, 1)] = "lava"
        with self.assertRaises(Replan):
            drive(flow, ex)
        self.assertEqual(world.mutations(), [("dig", FOOT)])
        self.assertIn(BED, world.items)

    def test_relocation_prepares_verified_pad_before_digging_old_bed(self):
        for confirm_fill in (False, True):
            with self.subTest(confirm_fill=confirm_fill):
                world = PadWorld(relocation=True)
                ex, state, memo = self.session(world)
                memo.set_camp((0, 64, 0))
                memo.set_respawn_bed(OLD_HEAD, OLD_FOOT, BED)
                old = memo.get_respawn_bed()
                place = world.place

                def place_on_pad(item, pos=None, *, stop_on=None):
                    if tuple(pos) == FILL and not confirm_fill:
                        return {"placed": item, "pos": pos}  # Receipt without a confirmed server mutation.
                    return place(item, pos, stop_on=stop_on)

                with patch.object(world, "place", side_effect=place_on_pad):
                    if confirm_fill:
                        drive(BindSpawnBed(), ex, state)
                    else:
                        with self.assertRaises(Replan):
                            drive(BindSpawnBed(), ex, state)
                if confirm_fill:
                    self.assertEqual(world.mutations(), [("dig", FOOT), ("place", FILL),
                                                         ("dig", OLD_FOOT), ("place", FOOT)])
                    self.assertEqual(memo.get_respawn_bed()["pos"], HEAD)
                else:
                    self.assertEqual(world.mutations(), [("dig", FOOT)])
                    self.assertEqual(memo.get_respawn_bed(), old)
                    self.assertEqual(world.blocks[OLD_FOOT], BED)
                    self.assertEqual(world.blocks[OLD_HEAD], BED)
