"""C-109: both table placement paths must avoid placing into leaf litter."""
import unittest

from mcagent.client import ApiError
from mcagent.loop import reset_world_memo
from mcagent.loop.starter_skills import CraftGear
from mcagent.skills.mine_return import ensure_crafting_table_ready
from mcagent.skills.testing import drive
from tests.test_loop_soak import RichGridWorld


_COVER = (1, 64, 0)
_AIR = (-1, 64, 0)


class LeafLitterWorld(RichGridWorld):
    def place(self, item, pos=None, *, stop_on=None):
        cell = tuple(pos) if pos is not None else _COVER
        if item == "crafting_table" and self.blocks.get(cell) == "leaf_litter":
            self.calls.append(("place", {"item": item, "pos": list(cell)}))
            raise ApiError("place_failed", "Server refused to place crafting_table: the block is still leaf_litter")
        return super().place(item, pos=list(cell), stop_on=stop_on)


class CraftingTableCoverTests(unittest.TestCase):
    def setUp(self):
        reset_world_memo()
        self.addCleanup(reset_world_memo)

    def test_both_paths_prefer_supported_air_or_dig_cover_before_placing(self):
        for use_starter in (False, True):
            for has_air_spot in (False, True):
                with self.subTest(use_starter=use_starter, has_air_spot=has_air_spot):
                    reset_world_memo()
                    blocks = {(0, 63, 0): "grass_block", (1, 63, 0): "grass_block", _COVER: "leaf_litter"}
                    if has_air_spot:
                        blocks[(-1, 63, 0)] = "grass_block"
                    world = LeafLitterWorld(blocks=blocks, items={"crafting_table": 1, "stick": 2, "oak_planks": 3})
                    ex, state = world.session()
                    flow = CraftGear(item="wooden_pickaxe") if use_starter else ensure_crafting_table_ready(ex, state)
                    drive(flow, ex, state)

                    target = _AIR if has_air_spot else _COVER
                    placement = [(op, tuple(args["pos"])) for op, args in world.calls if op in ("dig", "place")]
                    expected = [("place", target)] if has_air_spot else [("dig", _COVER), ("place", target)]
                    if use_starter:
                        self.assertEqual(state.count("wooden_pickaxe"), 1)
                        self.assertEqual(state.count("crafting_table"), 1)
                        expected.append(("dig", target))
                        self.assertNotIn(target, world.blocks)
                    else:
                        self.assertEqual(world.blocks.get(target), "crafting_table")
                    self.assertEqual(placement, expected)
                    self.assertEqual(world.blocks.get(_COVER) == "leaf_litter", has_air_spot)

    def test_local_table_is_not_placed_if_target_changes_after_dig(self):
        world = LeafLitterWorld(blocks={(1, 63, 0): "grass_block", _COVER: "leaf_litter"}, items={"crafting_table": 1})
        ex, state = world.session()

        def flow():
            inner = ensure_crafting_table_ready(ex, state)
            for step in inner:
                yield step
                if step["op"] == "dig":
                    world.blocks[_COVER] = "dirt"

        steps = drive(flow(), ex)
        self.assertEqual([step["op"] for step in steps], ["dig"])
        self.assertEqual(world.blocks[_COVER], "dirt")
        self.assertEqual(world.items["crafting_table"], 1)
