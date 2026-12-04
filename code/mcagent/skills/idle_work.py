"""Local work variants reserved for the campaign's idle dispatcher."""
from __future__ import annotations

from types import SimpleNamespace

from ..cardhit import card_hit
from ..client import ApiError
from ..runtime import Replan
from .base import Param, Skill, rec
from .batch_dig import FAST_DIG_REACH
from .camp_plan import is_protected_cell
from .field import scan_blocks
from .items import bare, best_pickaxe
from .mine_return import is_underground_in_mine
from .mining import _local_craft_planks, _nearby_work_tables, try_craft_spare_stone_pick
from .night_shelter import hostile_clear, is_night_shelter_window, shelter_at_stance
from .observations import observe_block
from .ore_ledger import mine_reachable_ores_and_record
from .recipes import _at_table, _table_position, craft_recipe, craft_table_cooling
from .sightline import block_cell, can_reach_block, eye_to_block_dist
from .survival_farm import _gather_wheat
from .survival_food import GatherFood, food_hunt_stance_ready
from .voxel_cache import track_local_mutation
from .world_memo import ALL_LOG_BLOCKS, memo_for


def idle_spare_pick_worksite_ready(state, st, client, *, can_carve):
    """A reachable table or the supplies and tool to set up one locally."""
    if can_carve and (state.count("crafting_table")
                      or _local_craft_planks(state, make_table=True, make_sticks=False) is not None):
        return True
    if not callable(getattr(client, "find_blocks", None)):
        return False
    terrain = SimpleNamespace(client=client, state=state)
    scope = state.world_scope()
    try:
        return (any(not craft_table_cooling(state, cell) and _at_table(terrain, state, cell)
                    for cell in _nearby_work_tables(terrain, st))
                and state.world_scope() == scope and state.pos == st["pos"])
    except ApiError as exc:
        if exc.code not in ("not_loaded", "not_ready"):
            raise
        return False


def idle_surface_threat_clear(state, st):
    return hostile_clear(st, 16) and not state.get_recent_hurt(max_age_s=15.0)


def _require_idle_surface(ex, state, st):
    if (not st.get("ready") or not st.get("alive") or not st.get("pos")
            or not food_hunt_stance_ready(st) or not idle_surface_threat_clear(state, st)
            or is_night_shelter_window(st) or shelter_at_stance(state, st) is not None
            or is_underground_in_mine(ex, state)):
        raise Replan("不在安全的白天地表，停止填充作业")


class IdleWood(Skill):
    name = "idle_wood"
    goal = "idle:wood"

    def run(self, ex, state):
        st = state.refresh_status(ex.client, max_age_s=0)
        _require_idle_surface(ex, state, st)
        origin, scope = block_cell(st["pos"]), state.world_scope()
        logs = scan_blocks(ex, state, ALL_LOG_BLOCKS, radius=6, limit=8, verify=False)
        st = state.st  # The scan may refresh status.
        _require_idle_surface(ex, state, st)
        memo = memo_for(state)
        cuts = gained = 0
        for row in logs["blocks"]:
            if state.world_scope() != scope or block_cell(st["pos"]) != origin:
                break  # Only the original footing was inspected for this short cut.
            pos, name = tuple(row["pos"]), row["name"]
            if (name not in ALL_LOG_BLOCKS or pos[1] < origin[1] or is_protected_cell(pos)
                    or memo.is_blocked(pos, dimension=scope[0], category="wood")
                    or eye_to_block_dist(st, pos, sneaking=False) > FAST_DIG_REACH
                    or not can_reach_block(ex, st, pos, reach=FAST_DIG_REACH)):
                continue
            block = observe_block(ex, pos, force=True)
            if bare(block.get("name")) != name or block.get("diggable") is False:
                continue
            before = state.count(name)
            if not cuts:
                card_hit("C-795", "无可派技能时地表补木补粮：主线冷却，仅砍眼距内原木")
            with track_local_mutation(ex, state, pos, dimension=scope[0]):
                receipt = ex.dig(list(pos), collect=True, stop_on=("hurt", "death"), retries=0)
            yield rec("dig", receipt, pos=list(pos))
            cuts += 1
            if receipt.get("interrupted_by"):
                raise ApiError("interrupted", "近身补木被中断", receipt)
            if bare(receipt.get("dug")) == name:
                memo.mark_depleted(pos, dimension=scope[0], category="wood")
            state.refresh_inventory(ex.client)
            gained += max(0, state.count(name) - before)
            if cuts == 2 or gained >= 2:
                break
            st = state.refresh_status(ex.client, max_age_s=0)
            _require_idle_surface(ex, state, st)
        if not gained:
            raise Replan("当前站位没有可安全采入背包的近身原木")


class IdleOre(Skill):
    name = "idle_ore"
    goal = "idle:ore"

    @staticmethod
    def _site(state):
        pos = state.st.get("pos")
        return (state.world_scope(), block_cell(pos)) if pos is not None else None

    def can_start(self, state):
        site = self._site(state)
        if site is not None and site == getattr(state, "_idle_ore_miss", None):
            card_hit("C-1049", "同一脚格露矿补采无进展，不再派发 idle_ore")
            return False
        return site is not None

    def run(self, ex, state):
        site = self._site(state)
        if not (yield from mine_reachable_ores_and_record(ex, state, allow_scan=True, scan_radius=5,
                                                        max_mine=3, allow_step=False)):
            if site is not None and self._site(state) == site:
                state._idle_ore_miss = site
            raise Replan("当前站位没有可安全采集的露矿")
        state._idle_ore_miss = None
        card_hit("C-795", "无可派技能时地下顺挖露矿")


class IdleSeeds(Skill):
    name = "idle_seeds"
    goal = "idle:seeds"
    cooldown_s = 60.0

    def run(self, ex, state):
        st = state.refresh_status(ex.client, max_age_s=0)
        _require_idle_surface(ex, state, st)
        state.refresh_inventory(ex.client)
        yield from _gather_wheat(ex, state, state.count("wheat_seeds") + 1, radius=6, limit=12)


class IdleGear(Skill):
    name = "idle_gear"
    goal = "idle:gear:{item}"
    params = {
        "item": Param(str, "备用装备", choices=("stone_pickaxe", "stone_sword", "torch", "furnace")),
        "stationary": Param(bool, "只用当前可达的工作台", default=False),
    }

    @property
    def attempted_scope(self) -> str:
        return f"{self.goal}:stationary" if self.args["stationary"] else self.goal

    def run(self, ex, state):
        item = self.args["item"]
        st = state.refresh_status(ex.client, max_age_s=0)
        if self.args["stationary"]:
            table = yield from _table_position(ex, state, local_only=True)
            yield from craft_recipe(ex, state, item, goal_qty=state.count(item) + 1, table_pos=table,
                                    guard_nonstackable_output=True, allow_slot_clear=False)
            return
        if shelter_at_stance(state, st) is not None:
            state.refresh_inventory(ex.client)
            yield from craft_recipe(ex, state, item, goal_qty=state.count(item) + 1, shelter_only=True,
                                    allow_slot_clear=False)
        elif item != "stone_pickaxe" or not (yield from try_craft_spare_stone_pick(
                ex, state, preemptive=True, can_carve=bool(best_pickaxe(state)),
                on_carve=lambda: card_hit("C-890", "填充补镐在矿道侧壁开出安全工作台凹位"))):
            raise Replan("无可达工作台或安全工位，未补备用石镐")


class IdleCook(GatherFood):
    """Cook-only variant: a distant worksite miss must not cool normal food dispatch."""

    verified = "offline"
    stationary_cook = True

    def __init__(self):
        super().__init__(hunt=False)

    @property
    def attempted_scope(self) -> str:
        return "idle:cook"
