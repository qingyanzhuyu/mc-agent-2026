"""C-1560: 雪原开局采石，清雪层的"无掉落"工具告警不该中断整条石阶。

hs2_37343（main/ep-001035、ep-001052）出生在雪原：mine_stone 阶梯第一格是雪层，
服务端 /dig 回执 `no proper tool: block drops nothing`（§4.2 该类方块本来就无掉落），
`MineStone._check_dig_tool` 把它当成镐级不可用直接 Replan，整条石阶作废并进 180s 冷却
（ep-001035 t=591..1007s 共 7 次，INC-008/INC-010），石器/熔炉/铁链被拖后约一小时。
workstations（C-1111）与 mine_return（C-1309）对同一告警早已按"只清覆盖层、不拾取"豁免。
"""
import unittest

from mcagent.loop.starter_skills import reset_world_memo
from mcagent.runtime import Replan
from mcagent.skills import make
from mcagent.skills.testing import drive
from tests.test_loop_soak import MineStoneGridWorld

_NO_DROP_COVER = ("snow", "snow_layer", "snow_block", "powder_snow", "oak_leaves")


class SnowCoverWorld(MineStoneGridWorld):
    """真机行为：用镐清雪层/雪块/树叶拿不到掉落，网关带 no proper tool 告警。"""

    def dig(self, pos, collect=True, *, tool=None, stop_on=None):
        name = self.blocks.get(tuple(pos))
        result = super().dig(pos, collect=collect, tool=tool, stop_on=stop_on)
        if name in _NO_DROP_COVER:
            result["warning"] = "no proper tool: block drops nothing"
        return result


class StoneToolWarningWorld(MineStoneGridWorld):
    """镐级不够时挖真石头同样告警——这类必须继续停手（告警即无掉落）。"""

    def dig(self, pos, collect=True, *, tool=None, stop_on=None):
        result = super().dig(pos, collect=collect, tool=tool, stop_on=stop_on)
        if result.get("dug") == "stone":
            self.items.pop("cobblestone", None)
            result["warning"] = "Tool may not harvest drops from stone"
        return result


class SnowCoverDigWarningTests(unittest.TestCase):
    def setUp(self):
        reset_world_memo()
        self.addCleanup(reset_world_memo)

    def test_snow_covered_stair_clears_cover_then_collects_cobble(self):
        # 雪原真机形状：脚下与相邻格都是雪块，石头在雪块下面（ep-001035 t=591s）。
        world = SnowCoverWorld(
            {(0, 63, 0): "snow_block", (1, 63, 0): "snow_block",
             (1, 62, 0): "stone", (1, 61, 0): "bedrock", (2, 61, 0): "stone"},
            pick_uses={"stone_pickaxe": 64},
        )
        ex, state = world.session()

        drive(make("mine_stone", {"count": 1}), ex, state)

        dug = [tuple(args["pos"]) for op, args in world.calls if op == "dig"]
        self.assertEqual(dug[0], (1, 63, 0))  # 先清掉挡路的雪块，告警不中断
        self.assertNotIn((1, 63, 0), world.blocks)
        self.assertEqual(state.count("cobblestone"), 1)

    def test_snow_warning_exempt_but_stone_warning_still_stops(self):
        world = SnowCoverWorld({(1, 64, 0): "stone", (1, 63, 0): "dirt"},
                               pick_uses={"stone_pickaxe": 8})
        ex, state = world.session()
        skill = make("mine_stone", {"count": 1})
        for name in _NO_DROP_COVER:
            with self.subTest(block=name):
                skill._check_dig_tool(state, {"dug": name, "warning": "no proper tool: block drops nothing"})
        with self.assertRaisesRegex(Replan, "挖掘工具告警"):
            skill._check_dig_tool(state, {"dug": "stone", "warning": "Tool may not harvest drops from stone"})

    def test_stone_tool_warning_aborts_the_run(self):
        world = StoneToolWarningWorld({(1, 65, 0): "stone", (1, 64, 0): "stone"},
                                      pick_uses={"stone_pickaxe": 8})
        ex, state = world.session()

        with self.assertRaisesRegex(Replan, "挖掘工具告警"):
            drive(make("mine_stone", {"count": 1}), ex, state)
        self.assertEqual(state.count("cobblestone"), 0)


if __name__ == "__main__":
    unittest.main()
