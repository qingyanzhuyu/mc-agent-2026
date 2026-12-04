"""L2: dig an observed work face and defer collection until the batch tail."""
from __future__ import annotations

import math
from typing import TYPE_CHECKING, Callable, Iterator, Sequence

from ..cardhit import card_hit
from ..runtime import Replan
from . import nav
from .base import failure, rec
from .items import NAV_FAIL_CODES, bare, stack_remaining_durability
from .sightline import API_DIG_EYE_REACH, block_center, can_reach_block, eye_pos, ray_clear_to_point

if TYPE_CHECKING:
    from ..runtime import Executor, State

Pos = Sequence[float]
# The local bridge approaches targets beyond 4.2 blocks even with collect=False.
FAST_DIG_REACH = 4.2
DIG_TARGET_ERRORS = frozenset({
    "unreachable", "out_of_reach", "dig_timeout", "path_not_found", "nothing_to_dig", "dig_unconfirmed",
})
_PICKUP_ERRORS = (*NAV_FAIL_CODES, "timeout", "no_such_entity")
_STONE_DROPS = {"stone": "cobblestone", "deepslate": "cobbled_deepslate"}


def _collect_nearby(
    ex: Executor, state: State, dug: list[tuple[Pos, str]], radius: float, dimension: str | None,
    check_stance: Callable[[dict], dict | None] | None,
) -> Iterator[dict]:
    st = state.refresh_status(ex.client, max_age_s=0)
    cur = st.get("pos")
    if not cur or not st.get("ready") or not st.get("alive", True) or st.get("dimension") != dimension:
        return
    if check_stance is not None:
        st = check_stance(st) or st
        cur = st["pos"]
    sites = [(block_center(pos), _STONE_DROPS.get(name, name)) for pos, name in dug]
    eye = eye_pos(st)
    for drop in ex.client.get_entities(radius=radius, types=["item"]).get("entities") or []:
        # §3.5: nearest first; drop metadata is "<name>x<count>".
        eid, pos = drop.get("id"), drop.get("pos")
        item = bare(drop.get("item")).rpartition("x")[0]
        if not (isinstance(eid, int) and pos and item and math.dist(cur, pos) <= radius):
            continue
        if not any(item == name and math.dist(pos, center) <= 1.5 for center, name in sites):
            continue
        if not ray_clear_to_point(ex, eye, pos):
            continue
        try:
            result = ex.move_to(entity_id=eid, rng=0.5, timeout=1.5, retries=0)
        except Replan as err:
            code, _ = failure(err)
            if code not in _PICKUP_ERRORS or "抢占" in str(err):
                raise
            result = None
            step = rec("move_to", entity_id=eid, reason="batch_pickup", error_code=code)
        else:
            step = rec("move_to", result, entity_id=eid, reason="batch_pickup")
        finally:
            state.invalidate_inventory()
        yield step
        if result and result.get("interrupted_by"):
            raise Replan(f"批量拾取中断：{result['interrupted_by']}")
        return


def batch_dig_and_collect(
    ex: Executor, state: State, positions: Sequence[Pos], *, batch_size: int = 4, collect_radius: float = 6.0,
    check_stance: Callable[[dict], dict | None] | None = None,
    expected_pick: str | None = None,
    tool: str | None = None,
) -> Iterator[dict]:
    """Dig ordered work-face cells from one stance per group (API §4.2).

    Only the tail requests pickup. Try one nearby drop if stopped before that
    collection point; never chase residual drops after a completed tail or on
    safety interruption. The caller checks actual inventory gain.
    For a budgeted pick, use live status and the dig receipt when both confirm the tool.
    """
    for start in range(0, len(positions), batch_size):
        end = min(start + batch_size, len(positions))
        reach = FAST_DIG_REACH if end - start > 1 else API_DIG_EYE_REACH
        dug: list[tuple[Pos, str]] = []
        origin = None
        last_tool = ""
        stopped = False
        err = None
        for i in range(start, end):
            pos = positions[i]
            st = state.refresh_status(ex.client, max_age_s=0)
            cur = st.get("pos")
            if not cur or not st.get("ready") or not st.get("alive", True):
                raise Replan("批量挖掘时角色未就绪")
            if check_stance is not None:
                st = check_stance(st) or st
                cur = st["pos"]
            if origin is None:
                origin = (st.get("dimension"), tuple(cur))
            elif st.get("dimension") != origin[0]:
                raise Replan("批量挖掘时维度变化")
            if (math.dist(cur, origin[1]) > 0.5
                    or (expected_pick is None and last_tool and "held" in st
                        and (bare((st["held"] or {}).get("name")) or "hand") != last_tool)
                    or (pos[0] == math.floor(cur[0]) and pos[2] == math.floor(cur[2]) and pos[1] <= cur[1])
                    or not can_reach_block(ex, st, pos, reach=reach)):
                stopped = True
                break
            if i > start and expected_pick is not None:
                held = st.get("held") or {}
                if last_tool in ("", expected_pick) and (
                    last_tool != expected_pick or bare(held.get("name")) != expected_pick
                    or ("durability" not in held and "durability_used" not in held)
                ):
                    # Incomplete evidence: prefer the actual inventory hand to a stale status name.
                    held = state.refresh_inventory(ex.client).get("held", held) or {}
                if (bare(held.get("name")) != expected_pick
                        or last_tool not in ("", expected_pick)
                        or (stack_remaining_durability(held) or 0) <= 0):
                    card_hit("C-493", "采石连挖前复核实持镐，换手或耗尽时结束本批")
                    stopped = True
                    break

            collect = i == end - 1
            try:
                result = yield from nav.dig_with_recovery(
                    ex, state, pos, collect=collect, check_stance=check_stance, tool=tool,
                )
            except Replan as exc:
                code, _ = failure(exc)
                if "抢占" in str(exc) or code not in (*DIG_TARGET_ERRORS, "protected_region"):
                    raise
                if code != "dig_unconfirmed":  # dig_with_recovery 已逐次记录未确认回执。
                    yield rec("dig", pos=pos, error_code=code)
                if code == "protected_region":
                    raise
                err = exc
                break
            if result.get("interrupted_by"):
                raise Replan(f"批量挖掘中断：{result['interrupted_by']}")
            if collect:
                dug.clear()
            else:
                dug.append((pos, bare(result.get("dug"))))
            last_tool = bare(result.get("tool"))
            if result.get("warning"):
                stopped = True
                break

        if dug:
            yield from _collect_nearby(ex, state, dug, collect_radius, origin[0], check_stance)
        if err is not None:
            raise err
        if stopped:
            return
