import unittest

from mcagent.skills.iron_lava import _fill_expedition, try_fill_mine_lava
from mcagent.skills.sightline import DIG_EYE_REACH, block_cell, eye_to_block_dist
from mcagent.skills.testing import drive
from mcagent.skills.world_memo import memo_for
from test_iron_lava import ExpeditionWorld

SOURCE = (0, -33, 0)
COVER = (0, -32, 0)
STANCE = (1, -32, 0)


class CoveredBankWorld(ExpeditionWorld):
    """A level-0 source one block below a stone roof, seen from a dry ledge."""

    def __init__(self, *, above="air", start=(3, -32, 0)):
        super().__init__(start, SOURCE, bucket=1, iron_pickaxe=1)
        for cell in ((2, -32, 0), STANCE):
            self.open_stance(cell, headroom=3)
        self.blocks[COVER] = "stone"
        self.blocks[(0, -31, 0)] = above


class CoveredSourceRoofTests(unittest.TestCase):
    def test_expedition_cuts_the_cover_then_fills_the_hidden_source(self):
        world = CoveredBankWorld()
        ex, state = world.session()
        memo_for(state).record_seen("lava", "lava", SOURCE)

        drive(_fill_expedition(ex, state), ex)

        self.assertEqual(state.count("lava_bucket"), 1)
        self.assertEqual(world.get_block(COVER)["name"], "air")
        self.assertEqual([tuple(q["pos"]) for op, q in world.calls if op == "dig"], [COVER])
        self.assertEqual([tuple(q["pos"]) for op, q in world.calls if op == "interact"], [SOURCE])
        pool, = memo_for(state).lava_pools(include_unavailable=True)
        self.assertIsNotNone(pool.stance)
        self.assertLessEqual(eye_to_block_dist(state.st, SOURCE), DIG_EYE_REACH)
        self.assertEqual(state.count("bucket"), 0)

    def test_exposed_source_is_filled_without_opening_anything(self):
        world = CoveredBankWorld()
        world.blocks[COVER] = "air"
        ex, state = world.session()
        memo_for(state).record_seen("lava", "lava", SOURCE)

        drive(_fill_expedition(ex, state), ex)

        self.assertEqual(state.count("lava_bucket"), 1)
        self.assertNotIn("dig", ex.acts)

    def test_shallow_fill_path_opens_the_cover_too(self):
        class LedgeWorld(ExpeditionWorld):
            def __init__(self):
                super().__init__(STANCE, SOURCE, bucket=1, iron_pickaxe=1)
                self.blocks[COVER] = "stone"
                self.blocks[(0, -31, 0)] = "air"
                self.blocks[(1, -33, 0)] = "stone"

        world = LedgeWorld()
        ex, state = world.session()
        self.assertLess(eye_to_block_dist(state.st, SOURCE), DIG_EYE_REACH)
        memo_for(state).record_seen("lava", "lava", SOURCE)

        drive(try_fill_mine_lava(ex, state, state.st, sources=(SOURCE,), reach=DIG_EYE_REACH,
                                 bucket_attempt=True), ex)

        self.assertEqual(state.count("lava_bucket"), 1)
        self.assertEqual({tuple(q["pos"]) for op, q in world.calls if op == "dig"}, {COVER})
        self.assertEqual([tuple(q["pos"]) for op, q in world.calls if op == "interact"], [SOURCE])

    def test_water_above_the_cover_is_never_opened(self):
        world = CoveredBankWorld(above="water")
        ex, state = world.session()
        memo_for(state).record_seen("lava", "lava", SOURCE)

        drive(try_fill_mine_lava(ex, state, state.st, sources=(SOURCE,), reach=DIG_EYE_REACH,
                                 bucket_attempt=True), ex)

        self.assertEqual(state.count("lava_bucket"), 0)
        self.assertNotIn("dig", ex.acts)
        self.assertEqual(world.get_block(COVER)["name"], "stone")
        self.assertFalse(memo_for(state).lava_cooling(SOURCE))

    def test_source_at_the_same_level_is_not_treated_as_covered(self):
        class SameLevelWorld(ExpeditionWorld):
            def __init__(self):
                super().__init__((1, -33, 0), SOURCE, bucket=1, iron_pickaxe=1)
                self.blocks[COVER] = "stone"
                self.blocks[(0, -31, 0)] = "air"

        world = SameLevelWorld()
        ex, state = world.session()
        self.assertEqual(block_cell(state.st["pos"]), (1, -33, 0))
        memo_for(state).record_seen("lava", "lava", SOURCE)

        drive(try_fill_mine_lava(ex, state, state.st, sources=(SOURCE,), reach=DIG_EYE_REACH,
                                 bucket_attempt=True), ex)

        self.assertEqual(state.count("lava_bucket"), 1)
        self.assertNotIn("dig", ex.acts)


if __name__ == "__main__":
    unittest.main()
