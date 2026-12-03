"""Local work variants reserved for the campaign's idle dispatcher."""
from __future__ import annotations

from ..cardhit import card_hit
from ..runtime import Replan
from .base import Param, Skill
from .mine_return import is_underground_in_mine
from .mining import try_craft_spare_stone_pick
from .night_shelter import is_night_shelter_window, shelter_at_stance
from .ore_ledger import mine_reachable_ores_and_record
from .recipes import craft_recipe
from .survival_farm import _gather_wheat


class IdleOre(Skill):
    name = "idle_ore"
    goal = "idle:ore"

    def run(self, ex, state):
        if not (yield from mine_reachable_ores_and_record(ex, state, allow_scan=True, scan_radius=5,
                                                        max_mine=3, allow_step=False)):
            raise Replan("当前站位没有可安全采集的露矿")
        card_hit("C-795", "无可派技能时地下顺挖露矿")


class IdleSeeds(Skill):
    name = "idle_seeds"
    goal = "idle:seeds"

    def run(self, ex, state):
        st = state.refresh_status(ex.client, max_age_s=0)
        if (is_night_shelter_window(st) or shelter_at_stance(state, st) is not None
                or is_underground_in_mine(ex, state)):
            raise Replan("不在安全的白天地表，停止采种")
        state.refresh_inventory(ex.client)
        yield from _gather_wheat(ex, state, state.count("wheat_seeds") + 1, radius=6, limit=12)


class IdleGear(Skill):
    name = "idle_gear"
    goal = "idle:gear:{item}"
    params = {"item": Param(str, "备用装备", choices=("stone_pickaxe", "stone_sword", "torch"))}

    def run(self, ex, state):
        item = self.args["item"]
        st = state.refresh_status(ex.client, max_age_s=0)
        if shelter_at_stance(state, st) is not None:
            state.refresh_inventory(ex.client)
            yield from craft_recipe(ex, state, item, goal_qty=state.count(item) + 1, shelter_only=True,
                                    allow_slot_clear=False)
        elif item != "stone_pickaxe" or not (yield from try_craft_spare_stone_pick(ex, state, preemptive=True)):
            raise Replan("无可达工作台或安全工位，未补备用石镐")
