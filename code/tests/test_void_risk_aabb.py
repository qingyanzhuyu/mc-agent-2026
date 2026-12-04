"""Offline regressions for passive fall detection and interrupted iron mining."""
import unittest
from unittest.mock import patch

from mcagent.client import ApiError
from mcagent.runtime import Replan, SafetyMonitor
from mcagent.skills.iron import SmeltIron, _OreExclusions
from mcagent.skills.testing import GridWorld, drive


class VoidRiskTests(unittest.TestCase):
    def make_fall(self, *, y=64, vy=-0.25, blocks=None):
        # The center is in (-1, -1); the opposite corner overlaps (0, 0).
        world = GridWorld(pos=(-0.1, y, -0.1), blocks=blocks)
        world.st.update(on_ground=False, velocity=[0.0, vy, 0.0])
        ex, state = world.session()
        return world, state, SafetyMonitor(world, state, ex)

    def assert_void_stop(self, world, hazard):
        self.assertIsNotNone(hazard)
        self.assertEqual(hazard["kind"], "void_risk")
        self.assertEqual([name for name, _ in world.calls], ["stop"])

    def test_crossing_edge_inside_same_center_cell_does_not_reuse_corner_support(self):
        world, _, monitor = self.make_fall(blocks={(0, 63, 0): "stone"})
        self.assertIsNone(monitor.tick(force_status=True))
        world.st["pos"] = [-0.5, 64.0, -0.1]  # Same center cell; no overlap along X.
        self.assert_void_stop(world, monitor.tick(force_status=True))

    def test_stationary_center_cache_cannot_mask_fall_at_same_position(self):
        world, _, monitor = self.make_fall(vy=0, blocks={(-1, 63, -1): "stone"})
        self.assertIsNone(monitor.tick(force_status=True))
        self.assertIsNone(monitor.tick(force_status=True))
        world.blocks.clear()
        world.st["velocity"] = [0.0, -0.25, 0.0]
        self.assert_void_stop(world, monitor.tick(force_status=True))

    def test_one_to_three_block_drop_onto_adjacent_step_does_not_stop(self):
        for y in (64, 4):
            for drop in (1, 2, 3):
                for vy in (-0.2, -0.5):
                    with self.subTest(y=y, drop=drop, vy=vy):
                        world, _, monitor = self.make_fall(y=y, vy=vy, blocks={(0, y - 1 - drop, 0): "stone"})
                        self.assertIsNone(monitor.tick(force_status=True))
                        self.assertIsNone(monitor.tick(force_status=True))
                        self.assertEqual(world.calls, [])

    def test_water_in_adjacent_column_breaks_the_fall(self):
        world, _, monitor = self.make_fall(blocks={(0, 60, 0): "minecraft:water"})

        def batch(cells, *, use_cache=True):
            return {cell: {"name": "air"} if use_cache else world.get_block(cell) for cell in cells}

        with patch.object(world, "get_blocks_batch", side_effect=batch, create=True):
            self.assertIsNone(monitor.tick(force_status=True))
        self.assertEqual(world.calls, [])

    def test_no_landing_in_sixteen_layers_triggers_on_first_fast_sample(self):
        for y, blocks in ((64, {(0, 47, 0): "stone"}), (4, {})):
            with self.subTest(y=y):
                world, _, monitor = self.make_fall(y=y, blocks=blocks)
                self.assert_void_stop(world, monitor.tick(force_status=True))

    def test_unloaded_footprint_only_triggers_near_void(self):
        for y in (64, 8):
            with self.subTest(y=y):
                world, _, monitor = self.make_fall(y=y)
                get_block = world.get_block

                def probe(pos):
                    if pos[1] == y - 1:
                        raise ApiError("not_loaded")
                    return get_block(pos)

                with patch.object(world, "get_block", side_effect=probe):
                    hazard = monitor.tick(force_status=True)
                if y == 8:
                    self.assert_void_stop(world, hazard)
                else:
                    self.assertIsNone(hazard)
                    self.assertEqual(world.calls, [])

    def test_slow_fall_requires_two_consecutive_status_reads_after_quiet_polls(self):
        world, state, monitor = self.make_fall(vy=-0.2)
        world.st["on_ground"] = True
        self.assertIsNone(monitor.tick(force_status=True))
        self.assertIsNone(monitor.tick(force_status=True))

        world.st["on_ground"] = False
        self.assertIsNone(monitor.tick(force_status=True))
        world.st["velocity"] = [0.0, 0.1, 0.0]
        self.assertIsNone(monitor.tick(force_status=True))
        world.st["velocity"] = [0.0, -0.2, 0.0]
        self.assertIsNone(monitor.tick(force_status=True))
        with patch("mcagent.runtime.time.monotonic", return_value=state.status_at):
            self.assertIsNone(monitor.tick(force_status=False))
            state.patch_action({"pos": [-0.1, 63.0, -0.1]}, action="move_to")
            self.assertIsNone(monitor.tick(force_status=False))
        world.st["pos"] = [-0.1, 63.0, -0.1]
        self.assert_void_stop(world, monitor.tick(force_status=True))


class _InterruptedIronWorld(GridWorld):
    ore = (10, 64, 0)

    def __init__(self):
        super().__init__(
            blocks={self.ore: "iron_ore", (0, 63, 0): "stone", (8, 63, 0): "stone"},
            items={"stone_pickaxe": 1, "coal": 1, "furnace": 1},
        )
        self.st["dimension"] = "overworld"

    def find_blocks(self, types=None, **_):
        if types and "iron_ore" in types and self.blocks.get(self.ore) == "iron_ore":
            return {"blocks": [{"name": "iron_ore", "pos": list(self.ore)}]}
        return {"blocks": []}

    def dig(self, pos, collect=True, *, stop_on=None):
        result = super().dig(pos, collect=collect, stop_on=stop_on)
        if result["dug"] == "iron_ore" and collect:
            self.items["iron_ore"] -= 1
            self.items["raw_iron"] = self.items.get("raw_iron", 0) + 1
        return result


class IronFallPreemptionTests(unittest.TestCase):
    def test_preempted_vein_can_be_mined_from_safe_stance_without_expiry(self):
        for error, reason in (
            (Replan("void_risk"), "void_risk"),
            (ApiError("interrupted", "stopped"), "interrupted"),
            (ApiError("stalled", "动作被安全层抢占"), "抢占"),
        ):
            with self.subTest(reason=reason):
                world = _InterruptedIronWorld()
                ex, state = world.session()
                with patch.object(world, "move_to", side_effect=error), self.assertRaisesRegex(Replan, reason):
                    drive(SmeltIron(count=1), ex, state)
                world.st["pos"] = [8.5, 64.0, 0.5]
                drive(SmeltIron(count=1)._collect(ex, state), ex)
                self.assertEqual(state.count("raw_iron"), 1)

    def test_interrupted_adjacent_vein_sweep_leaves_ore_available(self):
        world = _InterruptedIronWorld()
        world.st["pos"] = [8.5, 64.0, 0.5]
        world.items["raw_iron"] = 2
        ex, state = world.session()
        excluded = _OreExclusions()
        skill = SmeltIron(count=2)
        with patch.object(world, "dig", side_effect=ApiError("interrupted", "stopped")):
            with self.assertRaisesRegex(Replan, "interrupted"):
                drive(skill._sweep_adjacent_vein(ex, state, excluded), ex)
        drive(skill._sweep_adjacent_vein(ex, state, excluded), ex)
        self.assertEqual(state.count("raw_iron"), 3)
