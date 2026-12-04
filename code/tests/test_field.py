import unittest

from mcagent.client import ApiError
from mcagent.skills.field import _ground_support, _grounded, approach_move_limit
from mcagent.skills.scripted_world import ScriptedWorld
from mcagent.skills.testing import GridWorld


class _SnowWorld(GridWorld):
    def __init__(self, layers, base):
        super().__init__(pos=(0.5, 63.125, 0.5), blocks={(0, 63, 0): "snow", (0, 62, 0): base})
        self.properties = {} if layers is None else {"layers": layers}

    def get_block(self, pos):
        block = super().get_block(pos)
        if block["name"] == "snow":
            block["properties"] = self.properties
        return block


class FieldGroundSupportTests(unittest.TestCase):
    def test_full_winter_blocks_are_support_but_powder_snow_is_not(self):
        for name in ("snow_block", "packed_ice", "blue_ice", "powder_snow"):
            with self.subTest(name=name):
                ex, state = GridWorld(blocks={(0, 63, 0): name}).session()
                self.assertIs(_grounded(ex, state.st), name != "powder_snow")

    def test_regular_ice_requires_dry_support_directly_beneath_it(self):
        for base in ("dirt", "water", "lava", "air", "powder_snow"):
            with self.subTest(base=base):
                ex, state = GridWorld(blocks={
                    (0, 63, 0): "ice", (0, 62, 0): base, (0, 61, 0): "stone",
                }).session()
                self.assertIs(_grounded(ex, state.st), base == "dirt")

    def test_snow_requires_known_thin_layers_and_solid_support(self):
        cases = ((1, "dirt", True), ("2", "grass_block", True), (3, "dirt", False),
                 (None, "dirt", False), (1, "water", False), (2, "air", False),
                 (1, "powder_snow", False))
        for layers, base, grounded in cases:
            for names in (None, {(0, 63, 0): "snow", (0, 62, 0): base}):
                with self.subTest(layers=layers, base=base, section_names=names is not None):
                    ex, state = _SnowWorld(layers, base).session()
                    self.assertIs(_grounded(ex, state.st, names=names), grounded)

    def test_unobserved_base_under_ice_is_not_a_confirmed_support_failure(self):
        world = ScriptedWorld()
        world.queue("get_block", ApiError("not_loaded", "base is not loaded"))
        ex, state = world.session()
        self.assertIsNone(_ground_support(ex, state.st, force=True, names={(0, 63, 0): "ice"}))


class ApproachMoveLimitTests(unittest.TestCase):
    def test_adds_reach_and_slack_rounding_up(self):
        limit = approach_move_limit(32, reach=4.5)
        self.assertEqual(limit, 41.0)
        self.assertIsInstance(limit, float)

    def test_honors_cap_and_does_not_shorten_radius_unless_capped(self):
        self.assertEqual(approach_move_limit(63, reach=4.5), 64.0)
        self.assertEqual(approach_move_limit(32, reach=4.5, cap=40.5), 40.5)
        self.assertEqual(approach_move_limit(32.5, slack=-4), 32.5)

    def test_negative_reach_does_not_erase_slack(self):
        self.assertEqual(approach_move_limit(32, reach=-4.5), 36.0)
