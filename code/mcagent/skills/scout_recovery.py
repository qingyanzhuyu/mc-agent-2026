"""Bounded local exit for scout suspensions (§3.4, §4.1–4.2)."""
from __future__ import annotations

from collections.abc import Callable, Iterator

from ..cardhit import card_hit
from ..runtime import CONTACT_FIRE_BLOCKS, Executor, Replan, State, _inv_fingerprint
from . import nav_control
from .base import failure, rec
from .items import AIR, NAV_FAIL_CODES, PLACEABLE_BLOCKS, bare, best_pickaxe
from .mining import CARDINALS, SOLID_SUPPORT, matches_fluid
from .observations import observe_block, refresh_inventory
from .reach import settle_dry_landing
from .sightline import block_cell, can_reach_block

_FALLING = frozenset({"sand", "red_sand", "gravel"})
_SOFT = _FALLING | {"dirt", "grass_block", "coarse_dirt", "rooted_dirt", "podzol", "clay", "mud", "terracotta"}
_SUPPORT = SOLID_SUPPORT.union(PLACEABLE_BLOCKS, _SOFT, {"snow_block", "moss_block", "pale_moss_block",
                                                       "bedrock", "mangrove_roots"})
_AIR = AIR - {"void_air"}
_STOP_ON = ("hurt", "death")


def _dry_block(block: dict) -> bool:
    name = bare(block.get("name"))
    return bool(name and name != "void_air" and name not in CONTACT_FIRE_BLOCKS and not matches_fluid(block))


def _solid_floor(block: dict) -> bool:
    name = bare(block.get("name"))
    return _dry_block(block) and (name in _SUPPORT or name.endswith(("_terracotta", "_log", "_leaves")))


def _soft_cut(block: dict) -> bool:
    name = bare(block.get("name"))
    hardness = block.get("hardness")
    return (block.get("diggable") is True and type(hardness) in (int, float) and 0 <= hardness <= 1.5
            and (name in _SOFT or name.endswith("_terracotta")))


def _dry_stance(st: dict) -> bool:
    return bool(st.get("pos") and st.get("on_ground") and st.get("ready") is not False
                and st.get("alive") is not False and not any(st.get(flag) for flag in (
                    "in_water", "submerged", "in_lava", "in_vehicle", "on_fire",
                )))


def scout_local_exit(
    ex: Executor, state: State, *, protected: Callable[[tuple[int, int, int]], bool],
    avoid: set[int], attempted: set[int] | None = None,
) -> Iterator[dict]:
    """Advance by at most two verified treads, never digging the current or next floor.

    Ordinary scout only uses this as a last-chance pickless stair. Idle recovery
    may also make a single supported step through a previously untried opening.
    """
    scope = state.world_scope()
    st = state.refresh_status(ex.client, max_age_s=0)
    if not _dry_stance(st) or state.world_scope() != scope:
        return False
    start = block_cell(st["pos"])
    before = _inv_fingerprint(refresh_inventory(ex, state))
    has_pick = best_pickaxe(state) is not None
    if has_pick and attempted is None:
        return False
    cur = start

    for level in range(2):
        x, y, z = cur
        seen: dict[tuple[int, int, int], dict] = {}

        def read(cell):
            if cell not in seen:
                seen[cell] = observe_block(ex, cell, force=True)
            return seen[cell]

        def dry_neighbors(cell):
            bx, by, bz = cell
            return all(_dry_block(read((bx + dx, by, bz + dz))) for dx, dz in CARDINALS)

        def safe_floor(cell):
            below = read(cell)
            if not _solid_floor(below):
                return False
            if bare(below["name"]) not in _FALLING:
                return True
            base = read((cell[0], cell[1] - 1, cell[2]))
            return _solid_floor(base) and bare(base["name"]) not in _FALLING

        if not safe_floor((x, y - 1, z)):
            break
        candidate = None
        # Prefer a clear step to excavation in the explicitly dispatched recovery mode.
        for heading, (dx, dz) in enumerate(CARDINALS):
            if not level and heading in avoid:
                continue
            nx, nz = x + dx, z + dz
            for rise in ((0, 1) if attempted is not None and not level else (1,)):
                feet, head = (nx, y + rise, nz), (nx, y + rise + 1, nz)
                if (protected(feet) or protected(head) or not safe_floor((nx, feet[1] - 1, nz))
                        or rise and bare(read((x, y + 2, z)).get("name")) not in _AIR):
                    continue
                blocks = (read(feet), read(head))
                cuts = [cell for cell, block in zip((feet, head), blocks) if bare(block.get("name")) not in _AIR]
                if not cuts:
                    if not level and attempted is None:
                        continue
                    candidate = (heading, feet, cuts)
                    break
                if has_pick or not rise or not all(
                    bare(block.get("name")) in _AIR or _soft_cut(block) for block in blocks
                ):
                    continue
                roof = read((nx, y + 3, nz))
                if (not _dry_block(roof) or bare(roof["name"]) in _FALLING
                        or not all(dry_neighbors(cell) for cell in cuts)
                        or not can_reach_block(ex, st, cuts[0], reject_waterlogged=True, cache=seen)):
                    continue
                candidate = candidate or (heading, feet, cuts)
            if candidate is not None and not candidate[2]:
                break
        if candidate is None:
            break
        heading, feet, cuts = candidate
        for cell in cuts:
            if (not _soft_cut(read(cell)) or not dry_neighbors(cell)
                    or not can_reach_block(ex, st, cell, reject_waterlogged=True, cache=seen)):
                return cur != start or _inv_fingerprint(state.inventory) != before
            if not level and attempted is not None:
                attempted.add(heading)
            try:
                result = ex.dig(cell, collect=True, stop_on=_STOP_ON, retries=0)
            except Replan as err:
                code, _ = failure(err)
                if code not in {"protected_region", "undiggable", "nothing_to_dig", "out_of_reach"}:
                    raise
                yield rec("dig", pos=cell, error_code=code, reason="scout_soft_stair")
                return cur != start or _inv_fingerprint(state.inventory) != before
            card_hit("C-376", "无镐徒手开阶：保留落脚面，收集可掉落方块")
            yield rec("dig", result, pos=cell, reason="scout_soft_stair")
            if result.get("interrupted_by"):
                raise Replan(f"徒手开阶被中断: {result['interrupted_by']}")
            refresh_inventory(ex, state)
            st = state.refresh_status(ex.client, max_age_s=0)
            if not _dry_stance(st) or state.world_scope() != scope or block_cell(st["pos"]) != cur:
                raise Replan("徒手开阶后站位改变，重新规划")
            seen.clear()
        if cuts and (not safe_floor((feet[0], feet[1] - 1, feet[2])) or any(
            bare(read((feet[0], feet[1] + dy, feet[2])).get("name")) not in _AIR for dy in (0, 1)
        )):
            break
        if not level and attempted is not None:
            attempted.add(heading)
        dest = [feet[0] + 0.5, float(feet[1]), feet[2] + 0.5]
        try:
            result = ex.move_to(pos=dest, rng=0.4, timeout=5.0, retries=0, stop_on=_STOP_ON)
        except Replan as err:
            code, _ = failure(err)
            if code not in NAV_FAIL_CODES and code != "timeout":
                raise
            yield rec("move_to", pos=dest, error_code=code, reason="scout_local_exit")
            st = settle_dry_landing(ex, state)
            if code == "stalled" and _dry_stance(st) and state.world_scope() == scope and block_cell(st["pos"]) == cur:
                yield from nav_control.control_step_to(ex, state, dest, max_steps=1, protected_fn=protected)
        else:
            yield rec("move_to", result, pos=dest, reason="scout_local_exit")
            if result.get("interrupted_by"):
                raise Replan(f"近场脱困被中断: {result['interrupted_by']}")
        st = settle_dry_landing(ex, state)
        if not _dry_stance(st) or state.world_scope() != scope:
            raise Replan("近场脱困后未确认安全落地")
        cur = block_cell(st["pos"])
        if cur != feet or y == feet[1]:
            break
    return cur != start or _inv_fingerprint(state.inventory) != before
