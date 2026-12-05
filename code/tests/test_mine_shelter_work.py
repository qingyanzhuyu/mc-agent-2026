"""封口矿道夜间作业：末端回退分叉、低饱食下限与隔墙敌怪放行（C-1510 / 原 C-1500+C-1503）。"""
from __future__ import annotations

import unittest
from unittest.mock import patch

from mcagent.skills.base import _COOLDOWN
from mcagent.skills.diamond_site import DIAMOND_ORES
from mcagent.skills.mine_shelter import KIND, mine_enclosed_branch, mine_work_safe
from mcagent.skills.night_shelter import (
    DEEP_MINE_NO_FOOD_MINE_FLOOR, _mine_refuge_hostiles_isolated, _night_mine_hostile_blocker,
)
from mcagent.skills.ore_ledger import record_ore_observations
from mcagent.skills.testing import drive
from test_underground_night import MineWorld, actions

IRON = frozenset({"iron_pickaxe"})


class _ClientShim:
    """Give a ScriptedWorld the keyword surface the production Client exposes."""

    def __init__(self, world):
        self.world = world

    def get_block(self, pos, **kwargs):
        return self.world.get_block(pos)

    def get_blocks_batch(self, cells, **kwargs):
        return {tuple(c): self.world.get_block(c) for c in cells}

    def get_entities(self, radius=32, types=None):
        return self.world.get_entities(radius=radius, types=types)


def sealed_stair(y=20, *, open_forward=False):
    """A verified sealed stair whose current end is walled in by a natural cave.

    Treads: root=(0,y,0) -> t1=(0,y-1,1) -> t2=(0,y-2,2). All four columns below t2
    run into cave air, the right-hand column below t1 into water, and the left-hand
    column below t1 is dry, enclosed stone.
    """
    world = MineWorld(y=y, pick="iron_pickaxe")
    world.blocks.update({(x, h, z): "stone"
                         for x in range(-4, 5) for h in range(y - 6, y + 5) for z in range(-4, 7)})
    for x in range(-2, 3):
        for dy in (0, 1):
            world.blocks.pop((x, y + dy, 0), None)
    t1, t2 = (0, y - 1, 1), (0, y - 2, 2)
    for tread in (t1, t2):
        world.blocks.pop(tread, None)
        world.blocks.pop((tread[0], tread[1] + 1, tread[2]), None)
    if not open_forward:
        world.blocks[0, y - 3, 4] = "cave_air"  # blocks the forward stair from t2
    world.blocks[2, y - 3, 2] = "cave_air"    # blocks the +x stair from t2
    world.blocks[-2, y - 3, 2] = "cave_air"   # blocks the -x stair from t2
    world.blocks[2, y - 2, 1] = "water"       # blocks the +x stair from t1
    world.blocks[-1, y, 0] = "cobblestone"
    world.blocks[-1, y + 1, 0] = "cobblestone"
    world.st["pos"] = [0.5, float(y - 2), 2.5]  # Stand on the current end tread.
    ex, state = world.underground_session()
    root = (0, y, 0)
    air = {(x, y + dy, 0) for x in (-2, 0, 1, 2) for dy in (0, 1)}
    air |= {t1, (0, y, 1), t2, (0, y - 1, 2)}
    info = {
        "kind": KIND, "dim": "overworld", "scope": state.world_scope(), "pos": root,
        "cap": (-1, y + 1, 0), "mine_cells": {root: None, t1: root, t2: t1},
        "work_air": tuple(sorted(air)), "exit_cells": ((-2, y, 0),),
        "exit_pick_uses": 2, "exit_plan": {"seal_cells": ((-1, y, 0), (-1, y + 1, 0))},
        "breach_plugs": (), "heading": (0, 1),
    }
    state.set_sealed_shelter(info)
    world.st.update(food=20, health=20)
    state.refresh_status(world, max_age_s=0)
    return world, ex, state, info, root, t1, t2


def hostiles(world, state, *, name, x, y, dist, z=2.5):
    mob = {"id": 77, "type": "hostile", "name": name, "pos": [x, y, z], "dist": dist}
    world.hostiles = [mob]
    world.st["nearest_hostile"] = {k: v for k, v in mob.items() if k != "pos"}
    state.refresh_status(world, max_age_s=0)
    return mob


class MineShelterWorkTests(unittest.TestCase):
    def setUp(self):
        cooldowns = patch.dict(_COOLDOWN, clear=True)
        cooldowns.start()
        self.addCleanup(cooldowns.stop)

    def test_nearby_ore_outside_work_layer_requires_a_diamond_and_enclosed_faces(self):
        ores = DIAMOND_ORES | {"deepslate_iron_ore"}
        for name, foreign, collected in (
                ("deepslate_diamond_ore", False, True),
                ("deepslate_diamond_ore", True, False),
                ("deepslate_iron_ore", False, False)):
            with self.subTest(name=name, foreign=foreign):
                world, ex, state, info, _, _, tread = sealed_stair(y=-52)
                ore = (1, -52, 2)  # The work layer at this tread is -54..-53.
                work_air = ((0, -52, 2), (1, -53, 2))
                for cell in work_air:
                    del world.blocks[cell]
                world.blocks[ore] = name
                world.blocks[(2, -52, 2)] = "cave_air" if foreign else "tuff"
                info["work_air"] += work_air
                info["remembered_diamond_route"] = (tread,)
                state.set_sealed_shelter(info)

                drive(mine_enclosed_branch(ex, state, info, ores=ores, picks=IRON, level_only=True), ex)

                self.assertEqual(state.count("diamond"), int(collected))
                self.assertEqual(world.blocks.get(ore), None if collected else name)
                self.assertEqual(info["breach_plugs"], ())

    def test_descent_harvests_diamond_in_cut_before_descending_same_column(self):
        iron_ores = frozenset({"iron_ore", "deepslate_iron_ore"})
        ore, landing = (0, 18, 3), (0.5, 16.0, 3.5)
        for foreign, quota in ((False, None), (True, None), (False, 1)):
            with self.subTest(foreign=foreign, quota=quota):
                world, ex, state, info, _, _, tread = sealed_stair(y=19, open_forward=True)
                world.blocks[ore] = "diamond_ore"
                if foreign:
                    world.blocks[(1, 18, 3)] = "cave_air"

                drive(mine_enclosed_branch(
                    ex, state, info, ores=iron_ores, picks=IRON, descent_only=True, diamond_count=quota,
                ), ex)

                sequence = actions(world)
                if foreign:
                    self.assertNotIn(("dig", ore), sequence)
                    self.assertNotIn(("move_to", landing), sequence)
                    self.assertEqual(world.blocks[ore], "diamond_ore")
                elif quota:
                    self.assertEqual(sequence, [("dig", ore)])
                    self.assertEqual(state.count("diamond"), 1)
                else:
                    self.assertEqual(sequence, [
                        ("dig", ore), ("dig", (0, 17, 3)), ("dig", (0, 16, 3)), ("move_to", landing),
                    ])
                    self.assertEqual(state.count("diamond"), 1)
                    self.assertEqual(info["mine_cells"][(0, 16, 3)], tread)

    def test_blocked_stair_end_backs_off_and_opens_a_side_stair(self):
        world, ex, state, info, root, t1, t2 = sealed_stair()
        y = world.y

        drive(mine_enclosed_branch(ex, state, info, ores=DIAMOND_ORES, picks=IRON, descent_only=True), ex)

        # The end is blocked; the skill walks back to t1 and cuts the one dry lateral column
        # (top-down) instead of abandoning the sealed mine, then keeps descending.
        sequence = actions(world)
        self.assertEqual(sequence[0], ("move_to", (0.5, float(y - 1), 1.5)))
        self.assertEqual(sequence[1:5], [
            ("dig", (-1, y, 1)),
            ("dig", (-1, y - 1, 1)),
            ("dig", (-1, y - 2, 1)),
            ("move_to", (-0.5, float(y - 2), 1.5)),
        ])
        saved = state.get_sealed_shelter()
        self.assertEqual(saved["mine_cells"][(-1, y - 2, 1)], t1)
        self.assertIs(saved["mine_cells"][t1], root)
        self.assertLess(state.pos[1], y - 2)
        self.assertFalse(saved.get("shallow_descent_blocked"))
        self.assertFalse(saved.get("mining_exhausted"))
        self.assertEqual(saved["breach_plugs"], ())
        self.assertTrue(state.is_in_sealed_shelter())
        self.assertEqual(world.blocks[2, y - 2, 1], "water")
        self.assertTrue(all(world.blocks[cell] == "cobblestone" for cell in info["exit_plan"]["seal_cells"]))

    def test_blocked_stair_end_keeps_the_batch_stopped_after_a_sealed_breach(self):
        world, ex, state, info, root, t1, t2 = sealed_stair(open_forward=True)
        y = world.y
        dig = world.dig

        def dig_into_fluid(pos, collect=True, *, tool=None, stop_on=None):
            result = dig(pos, collect=collect, tool=tool, stop_on=stop_on)
            if tuple(pos) == (0, y - 3, 3):
                world.blocks[0, y - 4, 3] = "water"
            return result

        world.dig = dig_into_fluid

        drive(mine_enclosed_branch(ex, state, info, ores=DIAMOND_ORES, picks=IRON, descent_only=True), ex)

        saved = state.get_sealed_shelter()
        self.assertEqual(saved["breach_plugs"], ((0, y - 3, 3),))
        # A fresh breach already ends the batch; never retreat and cut a second hole the same night.
        self.assertNotIn(("dig", (-1, y - 2, 1)), actions(world))
        self.assertTrue(state.is_in_sealed_shelter())

    def test_nearby_recorded_redstone_is_dug_before_the_diamond_batch_moves_on(self):
        # C-1532: a sealed-mine batch dispatched for diamonds still spends a redstone face
        # that the radar already recorded beside its tread.
        world, ex, state, info, root, t1, t2 = sealed_stair()
        y = world.y
        ore = (0, y - 1, 3)
        world.blocks[ore] = "deepslate_redstone_ore"
        record_ore_observations(state, [{"name": "deepslate_redstone_ore", "pos": list(ore)}])
        dig = world.dig

        def dig_with_redstone(pos, collect=True, *, tool=None, stop_on=None):
            result = dig(pos, collect=collect, tool=tool, stop_on=stop_on)
            if tuple(pos) == ore and collect:
                world.items["redstone"] = world.items.get("redstone", 0) + 4
                result["gained"] = {"redstone": 4}
            return result

        world.dig = dig_with_redstone

        def pickup_space():
            yield from ()

        drive(mine_enclosed_branch(
            ex, state, info, ores=DIAMOND_ORES, picks=IRON, descent_only=True, before_pickup=pickup_space,
        ), ex)

        self.assertEqual(state.count("redstone"), 4)
        self.assertIn(("dig", ore), actions(world))
        self.assertTrue(state.is_in_sealed_shelter())

    def test_sealed_mine_low_food_floor_applies_only_to_verified_treads(self):
        world, ex, state, info, *_ = sealed_stair(y=61)
        for health, food, expected in (
                (20, 17, True), (12, 8, True), (20, 10, True),
                (13, 20, False), (9, 20, False), (20, 7, False)):
            with self.subTest(health=health, food=food):
                world.st.update(health=health, food=food)
                world.items.pop("bread", None)
                state.invalidate_inventory()
                state.refresh_inventory(world)
                state.refresh_status(world, max_age_s=0)
                self.assertEqual(mine_work_safe(state, state.st, info), expected)
        # An emergency ration must be eaten before any new stair spends the food bar.
        world.st.update(health=20, food=DEEP_MINE_NO_FOOD_MINE_FLOOR)
        world.items["bread"] = 2
        state.invalidate_inventory()
        state.refresh_inventory(world)
        state.refresh_status(world, max_age_s=0)
        self.assertFalse(mine_work_safe(state, state.st, info))
        # Outside the sealed mine the same food and health still block open night work.
        state.set_sealed_shelter(None)
        self.assertFalse(mine_work_safe(state, state.st, info))

    def test_wall_separated_skeleton_no_longer_counts_as_hostile_clearance(self):
        world, ex, state, info, *_ = sealed_stair(y=55)
        here = (0, 53, 2)
        hostiles(world, state, name="skeleton", x=6.5, y=53, dist=6.0)

        self.assertTrue(_mine_refuge_hostiles_isolated(
            _ClientShim(world), state, state.st, here, sealed=state.get_sealed_shelter(), work_clear_dist=12.0,
        ))
        with patch("mcagent.skills.night_shelter.isolated_night_mine_hostiles", return_value=True):
            self.assertEqual(_night_mine_hostile_blocker(state, state.st, world, 12.0), "")
        with patch("mcagent.skills.night_shelter.isolated_night_mine_hostiles", return_value=False):
            self.assertEqual(_night_mine_hostile_blocker(state, state.st, world, 12.0), "hostile_clearance")

    def test_near_creeper_behind_a_wall_still_blocks(self):
        world, ex, state, info, *_ = sealed_stair(y=55)
        here = (0, 53, 2)
        hostiles(world, state, name="creeper", x=5.5, y=53, dist=5.0)
        self.assertTrue(_mine_refuge_hostiles_isolated(
            _ClientShim(world), state, state.st, here, sealed=state.get_sealed_shelter(), work_clear_dist=12.0,
        ))
        # Inside its own fuse range a creeper is not waived by a one-block wall.
        hostiles(world, state, name="creeper", x=3.2, y=53, dist=3.2)
        self.assertFalse(_mine_refuge_hostiles_isolated(
            _ClientShim(world), state, state.st, here, sealed=state.get_sealed_shelter(), work_clear_dist=12.0,
        ))

    def test_sealed_mine_still_requires_isolation_for_a_two_metre_mob(self):
        world, ex, state, info, *_ = sealed_stair(y=55)
        hostiles(world, state, name="zombie", x=2.5, y=53, dist=2.5)
        with patch("mcagent.skills.night_shelter.isolated_night_mine_hostiles", return_value=True):
            # The old three-metre ring is gone: only the observed seal decides.
            self.assertEqual(_night_mine_hostile_blocker(state, state.st, world, 12.0), "")
        with patch("mcagent.skills.night_shelter.isolated_night_mine_hostiles", return_value=False):
            self.assertEqual(_night_mine_hostile_blocker(state, state.st, world, 12.0), "hostile_clearance")


if __name__ == "__main__":
    unittest.main()
