"""Bounded, enclosed 1x2 tunnel from a verified mine tread toward a recorded ore.

C-1532: `gather_redstone` used to give up whenever the memo point was not already beside
a recorded tread. This module grows the sealed mine's own `mine_cells`/`work_air` one
verified tread at a time, so a later dispatch (or the caller's next sweep) starts where
this batch stopped. Any unconfirmed cave/fluid face rejects that bearing; the stope itself
is never cut, only the rock one tread short of it.
"""
from __future__ import annotations

from ..cardhit import card_hit
from ..runtime import Replan
from .mine_shelter import _boundary_open, _picks, check_mine_seals
from .mine_shaft import horizontal_step
from .mining import MineStepUnsafe, matches_fluid
from .ore_ledger import IRON_OR_BETTER_PICK_ORDER, ore_category
from .sightline import DIG_EYE_REACH, block_cell, eye_to_block_dist

SEALED_TUNNEL_STEPS = 8  # One bounded batch; the next dispatch continues from the new tread.
SEALED_TUNNEL_DY = 1  # Feet-level corridor reaches ores at feet or head height.


def sealed_tunnel_toward(ex, state, shelter, st, candidates, *, steps=SEALED_TUNNEL_STEPS,
                         max_reach=48.0):
    """Cut enclosed treads toward the nearest same-level candidate; return whether one was cut."""
    info = shelter
    if (not info or info.get("kind") != "mine" or not info.get("cap") or not state.is_in_sealed_shelter()
            or not st.get("pos") or st.get("on_ground") is not True):
        return False
    here = block_cell(st["pos"])
    cells = {tuple(cell): tuple(parent) if parent is not None else tuple(cell)
             for cell, parent in (info.get("mine_cells") or {}).items()}

    def already_reachable(cell):
        # A face already beside a recorded tread belongs to the ordinary sweep; if that sweep
        # refused it, the reason is the enclosure, not distance, and a tunnel will not help.
        return any(eye_to_block_dist((tread[0] + 0.5, float(tread[1]), tread[2] + 0.5), cell) <= DIG_EYE_REACH
                   for tread in cells)

    targets = [cell for _name, cell in candidates
               if abs(cell[1] - here[1]) <= SEALED_TUNNEL_DY
               and abs(cell[0] - here[0]) + abs(cell[2] - here[2]) <= max_reach
               and not already_reachable(cell)]
    if not targets or steps <= 0:
        return False
    target = min(targets, key=lambda cell: (abs(cell[0] - here[0]) + abs(cell[2] - here[2]), cell))
    picks = _picks(state, info["exit_pick_uses"] + 1, IRON_OR_BETTER_PICK_ORDER)
    if not picks:
        return False
    scope, epoch, exit_uses = state.world_scope(), ex._preempt_epoch, info["exit_pick_uses"]
    air = [tuple(cell) for cell in (info.get("work_air") or ())]
    protected = (*info.get("exit_plan", {}).get("seal_cells", ()), *info.get("breach_plugs", ()), tuple(info["cap"]))
    opened: set = set()  # Cells this step intends to cut; horizontal_step opens head then feet.
    progressed = 0

    def guard(cell):
        yield from ()
        live = state.refresh_status(ex.client, max_age_s=0)
        if (state.world_scope() != scope or ex._preempt_epoch != epoch
                or not state.is_in_sealed_shelter() or not live.get("pos")
                or block_cell(live["pos"]) != here):
            raise Replan("封闭支道作业期间站位或世界变化")
        if not check_mine_seals(ex, state, info):
            raise Replan("封闭支道开工前矿道封口已变化")
        state.refresh_inventory(ex.client)
        if not _picks(state, exit_uses + 1, IRON_OR_BETTER_PICK_ORDER):
            card_hit("C-1532", "封闭支道保留开矿口镐耐久，停止开挖")
            return False
        block, foreign = _boundary_open(ex, cell, (*info["work_air"], *opened))
        if matches_fluid(block) or foreign:
            card_hit("C-1532", "封闭支道前方是未核验洞穴或流体，不破封")
            return False
        if ore_category(block.get("name")) is not None:
            return False  # Stop one tread short: the ore itself must be dug by the sweep.
        opened.add(tuple(cell))
        return True

    for _ in range(int(steps)):
        # Stop beside the stope: straight-line eye reach alone can leave a solid face between.
        if abs(target[0] - here[0]) + abs(target[2] - here[2]) <= 1:
            break
        dx = (target[0] > here[0]) - (target[0] < here[0])
        dz = (target[2] > here[2]) - (target[2] < here[2])
        if not dx and not dz:
            break
        order = (((dx, 0), (0, dz)) if abs(target[0] - here[0]) >= abs(target[2] - here[2])
                 else ((0, dz), (dx, 0)))
        moved = None
        for ddx, ddz in order:
            if not ddx and not ddz:
                continue
            nxt = (here[0] + ddx, here[1], here[2] + ddz)
            opened.clear()
            try:
                landing = yield from horizontal_step(
                    ex, state, nxt, allowed_picks=picks, avoid_caves=True, collect_ores=False,
                    known_air=tuple((*air, here, (here[0], here[1] + 1, here[2]))),
                    before_dig=guard, protected=protected,
                )
            except MineStepUnsafe:
                if opened:
                    # A face was already authorized/cut; do not try another bearing with a
                    # hole the sealed-mine record has not absorbed yet.
                    card_hit("C-1532", "封闭支道中途开凿未确认，停在已核验矿段不再换向")
                    return progressed > 0
                continue
            if landing is None:
                continue
            moved = block_cell(landing)
            break
        if moved is None:
            break
        if moved not in cells:
            cells[moved] = here
            air.extend((moved, (moved[0], moved[1] + 1, moved[2])))
            info["mine_cells"] = cells
            info["work_air"] = tuple(dict.fromkeys(air))
            state.set_sealed_shelter(info)
        progressed += 1
        here = moved
        st = state.snapshot()
        if not st.get("pos"):
            break
    if progressed:
        card_hit("C-1532", f"沿封口矿道向记忆矿点修 {progressed} 格封闭支道，停在 Y={here[1]}")
    return progressed > 0
