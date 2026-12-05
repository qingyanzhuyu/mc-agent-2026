"""比赛服默认 --min-verified live：注册技能掉了 live 标记，官方服上就选不到（12-01 发现砍树/挖石头被拦）。"""
import unittest

from mcagent.planner.skill_choice import meets_verification
from mcagent.skills import REGISTRY

# 确实还没准备好上比赛服的技能写在这里，并注明原因；其余一律必须是 live
NOT_READY_FOR_OFFICIAL: dict[str, str] = {
    "descend_canopy": "C-359 仅离线验证；树冠短降和红树根缺口需真机验收。",
    "drop_junk": "C-329 仅离线验证；需确认真机丢弃后持久腾格且不损失受保护物品。",
    "loot_structure": "C-305 仅离线验证；村庄、废弃传送门与铁傀儡垫柱尚未完成真机验收。",
    "craft_copper_gear": "待真机验证满包腾位、合成及装备槽。",
    "smelt_copper": "待真机验证限量装炉、同炉让铁及近场回收。",
    "overworld_expedition": "C-258 仅离线验证；需确认真机陆路跨水、上岸及回收船。",
    "depart_ocean_spawn": "C-505 仅离线验证；需确认官方网关可游离石台、长距离游泳及登岸。",
    "relocate_barren_area": "C-1149 仅离线验证；待验收真机沿岸、长距离游泳及资源岸落脚。",
    "enter_spawn_shelter": "C-472 仅离线验证；需验收实际回营寻路、关门及临时封口出入。",
    "return_to_overworld": "C-609 仅离线验证；待真机验收返门寻路、切维度就绪及主世界落点。",
    "gather_string": "C-612 仅离线验证；待确认剑砍网掉落及白天孤蛛接近、撤退和拾取。",
    "tame_animal": "C-613 仅离线验证；待确认坐骑试乘、被甩落后的重新接近及遇险下马。",
    "remedy_condition": "C-783 仅离线验证；由确定性失败补救派发，不进入模型选技菜单。",
    "bind_spawn_bed": "C-800 仅离线验证；待确认官方网关的白天绑定、迁床及跨段落点。",
    "night_mine_entry": "C-986 仅离线验证；夜间旧井接近及新井下阶待真机验收。",
    "night_shelter_descent": "C-1338 仅离线验证；原封口内下阶、补封和沿原路回出需真机验收。",
    "build_home_room": "C-1241 仅离线验证；待验收真机挖室、封口、方块摆放和返家寻路。",
    "night_mine_branch": "C-986 仅离线验证；同层支道、补封与原地顺采待真机验收。",
    "night_mine_materials": "C-986 仅离线验证；隔离凹槽桶交互及原地掉落拾取待真机验收。",
    "gather_enchant_book_material": "C-1021 仅离线验证；成年牛干地接近及甘蔗掉落需真机验收。",
    "gather_enchant_lapis": "C-1236 仅离线验证；待确认真机记忆矿点短距干路、采集及原路返回。",
    "gather_sand": "C-1254 仅离线验证；需验收可达露面沙、干路与掉落。",
    "smelt_glass": "C-1254 仅离线验证；需验收普通炉装料、续租与回收。",
    "gather_leather": "C-1254 仅离线验证；需验收已知牛群重观测及干地狩猎。",
    "gather_redstone": "C-1254 仅离线验证；需验收近场干路和红石掉落。",
    "gather_coal": "C-1254 仅离线验证；需验收近场干路和煤炭掉落。",
    "gather_raw_copper": "C-1254 仅离线验证；需验收近场干路和粗铜掉落。",
    "gather_glow_ink": "C-1374 仅离线验证；待确认真机干岸触达、站桩击杀及拾取荧光墨囊。",
    "hunt_blaze": "C-1362 卡位路径重做，仅离线验证；需验收真机挡火、掩体与撤退。",
    "prepare_nether_armor": "C-1362 仅离线验证；待确认下界补金、合靴和穿戴。",
    "nether_opening": "C-1520 仅离线验证；进下界门边大范围扫描与台账排序待真机验收。",
}


class OfficialSkillGateTest(unittest.TestCase):
    def test_registered_skills_are_live(self):
        blocked = sorted(
            n for n, cls in REGISTRY.items()
            if n not in NOT_READY_FOR_OFFICIAL and not meets_verification(cls, "live")
        )
        self.assertEqual(blocked, [], "这些技能在比赛服默认被禁用，重写类时别丢 verified = \"live\"")

    def test_core_skills_live(self):
        for name in ("gather_wood", "mine_stone", "craft_gear", "smelt_iron", "gather_food", "emergency_escape"):
            with self.subTest(skill=name):
                self.assertIn(name, REGISTRY)
                self.assertTrue(meets_verification(REGISTRY[name], "live"))


if __name__ == "__main__":
    unittest.main()
