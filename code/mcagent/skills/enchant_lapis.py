"""Collect one known lapis deposit for the enchanting goal, without prospecting."""
from ..cardhit import card_hit
from ..runtime import Replan
from .base import Skill
from .night_shelter import safe_for_night_work, shelter_at_stance
from .ore_ledger import mine_reachable_ores_and_record, query_harvestable_memo_ores
from .registry import register

_LAPIS_CATEGORIES = ("lapis_ore", "deepslate_lapis_ore")
_LAPIS_RADIUS = 20.0  # A sealed mine corridor may detour to a recorded 8–20 m vein.


def enchant_lapis_ores(state, status):
    shelter = shelter_at_stance(state, status)
    if (state.inventory_dirty or state.world_scope()[0] != "overworld" or not status.get("pos")
            or status.get("on_ground") is not True
            or (shelter is not None and shelter.get("kind") != "mine")
            or not safe_for_night_work(state, status, clear_dist=8.0)):
        return ()
    if shelter is not None:
        card_hit("C-1310", "封口矿道内放行 20 格青金石顺采")
    return query_harvestable_memo_ores(state, _LAPIS_CATEGORIES, origin=status, max_dist=_LAPIS_RADIUS)


@register
class GatherEnchantLapis(Skill):
    name = "gather_enchant_lapis"
    description = "沿近场核验干路顺采已观察到的青金石矿"
    goal = "acq:lapis_lazuli"

    @classmethod
    def blocked(cls, state):
        if state.count("lapis_lazuli"):
            return "已持有附魔用青金石"
        return "" if enchant_lapis_ores(state, state.st) else "近场无可安全顺采的已知青金石矿"

    def run(self, ex, state):
        status = state.refresh_status(ex.client, max_age_s=0)
        state.refresh_inventory(ex.client)
        if state.count("lapis_lazuli"):
            return
        candidates = enchant_lapis_ores(state, status)
        if not candidates:
            raise Replan("近场无可安全顺采的已知青金石矿")
        yield from mine_reachable_ores_and_record(
            ex, state, candidates=candidates, allow_step=True, step_radius=_LAPIS_RADIUS,
            max_mine=1, collect_on_dig="lapis_lazuli", dig_reason="enchant_lapis",
        )
        if not state.count("lapis_lazuli"):
            raise Replan("未从已知矿点采到附魔用青金石")
        card_hit("C-1236", "已从近场记忆矿点顺采青金石入包")
