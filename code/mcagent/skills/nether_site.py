"""Conservative geometry from live block and status snapshots for the Nether line."""
from __future__ import annotations

from math import floor, isfinite

from ..cardhit import card_hit
from ..runtime import Replan
from .base import rec
from .items import AIR, PASSABLE_COVER, PLACEABLE_BLOCKS, SOLID_SUPPORT, SkillTerrain, bare, is_clear_space
from .mine_exit_steps import supported_gravity_floor
from .observations import observe_block
from .sightline import eye_to_block_dist

CARDINAL = ((1, 0), (-1, 0), (0, 1), (0, -1))
PORTAL = "nether_portal"
OBSIDIAN = "obsidian"
FLUID = frozenset({"water", "lava", "bubble_column"})
GRAVITY = frozenset({"sand", "red_sand", "gravel", "suspicious_sand", "suspicious_gravel"})
SOLID = (frozenset(PLACEABLE_BLOCKS) | {
    "bedrock", "grass_block", "coarse_dirt", "rooted_dirt", "podzol", "deepslate",
    "stone_bricks", "granite", "blackstone", "basalt", "smooth_basalt", "polished_basalt",
    "nether_bricks", "soul_soil", "crying_obsidian", OBSIDIAN,
})
# Soul sand and partial/collidable shapes are intentionally excluded from landed-position checks.
SCAFFOLDS = frozenset(PLACEABLE_BLOCKS) - GRAVITY
_NATURAL_STANCE_SUPPORT = SOLID_SUPPORT | {"mud", "moss_block", "snow_block", "mycelium"}
_STANCE_COVER = PASSABLE_COVER | {"snow"}


def portal_igniter(state) -> str | None:
    """Prefer the reusable igniter over a consumable fire charge."""
    if state.count("flint_and_steel") > 0:
        return "flint_and_steel"
    return "fire_charge" if state.count("fire_charge") > 0 else None


def _block(ex, pos):
    return observe_block(ex, list(pos))


def _name(ex, pos):
    return SkillTerrain(ex, (pos,)).name(pos)


def _pos(status):
    pos = status.get("pos")
    if (not isinstance(pos, (list, tuple)) or len(pos) != 3
            or any(type(v) not in (int, float) or not isfinite(v) for v in pos)):
        raise Replan("缺少可靠站位坐标，请刷新状态")
    return tuple(pos)


def _cell(pos):
    return tuple(map(floor, pos))


def _dimension(status):
    name = bare(status.get("dimension"))
    return {"the_nether": "nether", "the_end": "end"}.get(name, name)


def _ground(pos):
    x, y, z = pos
    return x, y - 1, z


def _center(pos):
    x, y, z = pos
    return [x + 0.5, y, z + 0.5]


def _neighbors(pos):
    x, y, z = pos
    return [(x + dx, y, z + dz) for dx, dz in CARDINAL]


def _above(pos):
    x, y, z = pos
    return x, y + 1, z


def _step_head(start, dest):
    """Extra headroom over the lower tread, in either direction."""
    if start[1] != dest[1]:
        return _above(_above(start if start[1] < dest[1] else dest))
    return None


def _flag(block, key):
    return str((block.get("properties") or {}).get(key, "")).lower() == "true"


def _stable_block(block, *, stance=False):
    name = bare(block.get("name"))
    if name in GRAVITY or _flag(block, "waterlogged"):
        return False
    if name in SOLID or name.endswith("_ore"):
        return True
    # Footing may use natural solids that we don't use as portal or lava-work support.
    if stance and (name in _NATURAL_STANCE_SUPPORT or name.endswith(("_leaves", "_log"))):
        card_hit("C-857", "站位采用干燥自然方块承重")
        return True
    return False


def _stable(ex, pos):
    return _stable_block(_block(ex, pos))


def _stance_clear(block):
    if bare(block.get("name")) in AIR:
        return True
    if is_clear_space(block) and not _flag(block, "waterlogged"):
        card_hit("C-857", "站位净空接受干燥可通行覆盖物")
        return True
    return False


def _clearance_cells(positions):
    for pos in positions:
        yield pos
        yield _above(pos)


def _standable(ex, pos, *, through_portal=False, terrain=None, fresh=False):
    # Gravity blocks can support footing, but never serve as portal foundations.
    floor_cell = _ground(pos)
    floor_block = observe_block(ex, floor_cell, force=fresh)
    stable = _stable_block(floor_block, stance=True)
    if not stable and bare(floor_block.get("name")) not in GRAVITY:
        return False
    if terrain is None:
        terrain = SkillTerrain(ex, _clearance_cells((pos,)), fresh=fresh)
    for cell in _clearance_cells((pos,)):
        name = terrain.geometry_name(cell)
        if name in AIR or (through_portal and name == PORTAL):
            continue
        if name not in _STANCE_COVER or not _stance_clear(terrain.block(cell)):
            return False
    if not stable:
        if not supported_gravity_floor(
            lambda cells: {cell: observe_block(ex, cell, force=fresh) for cell in cells},
            floor_cell, floor_block,
        ):
            return False
        card_hit("C-1324", "干燥砂砾下方承重已核验，允许作为站位")
    return True


def _hazard(status):
    return (status.get("alive") is False or any(status.get(key) for key in
            ("on_fire", "in_lava", "in_water", "submerged", "in_vehicle")))


def _grounded_status(status):
    return status.get("ready") is True and status.get("on_ground") is True and not _hazard(status)


def _standing(ex, status, *, through_portal=False, terrain=None):
    return (_grounded_status(status)
            and _standable(ex, _cell(_pos(status)), through_portal=through_portal, terrain=terrain))


def _near(source, target, radius=4):
    """Conservative block-center reach from the player's eye. Endpoint threshold awaits P8."""
    return eye_to_block_dist(source, target) <= radius


def _approach(ex, start, dest):
    """Return a witnessed same-level route, choosing either of two axis-aligned paths."""
    if start[1] != dest[1] or abs(start[0] - dest[0]) + abs(start[2] - dest[2]) > 6:
        return None
    routes = []
    for axes in ((0, 2), (2, 0)):
        steps = []
        current = list(start)
        for axis in axes:
            while current[axis] != dest[axis]:
                current[axis] += 1 if current[axis] < dest[axis] else -1
                steps.append(tuple(current))
        routes.append(steps)
    terrain = SkillTerrain(ex, _clearance_cells(step for steps in routes for step in steps))
    for steps in routes:
        if all(_standable(ex, step, terrain=terrain) for step in steps):
            if terrain.used_section:
                card_hit("C-489", "下界同层入口路径净空批查")
            return steps
    return None


def _walk(ex, state, route, dimension, *, through_portal=False, allow_steps=False):
    """Use exact-cell short steps; stop if the server lands anywhere else."""
    for dest in route:
        before = state.refresh_status(ex.client, max_age_s=0)
        x, y, z = previous = _cell(_pos(before))
        head = _step_head(previous, dest) if allow_steps else None
        cells = (*_clearance_cells((previous, dest)), head) if head else _clearance_cells((previous, dest))
        terrain = SkillTerrain(ex, cells, fresh=allow_steps)
        if (_dimension(before) != dimension or not _grounded_status(before)
                or not _standable(ex, previous, through_portal=through_portal, terrain=terrain, fresh=allow_steps)
                or abs(dest[1] - y) > int(allow_steps) or abs(dest[0] - x) + abs(dest[2] - z) != 1
                or (head is not None and not terrain.is_air(head))
                or not _standable(ex, dest, terrain=terrain, fresh=allow_steps)):
            raise Replan("下一格的承重、净空或同维度路线已经变化")
        if terrain.used_section:
            card_hit("C-489", "下界移动前逐步批查净空")
        yield rec("move_to", ex.move_to(pos=_center(dest), rng=0, stop_on=("hurt", "death")),
                  from_cell=list(previous), pos=list(dest))
        after = state.refresh_status(ex.client, max_age_s=0)
        if (_dimension(after) != dimension or _cell(_pos(after)) != dest or not _grounded_status(after)
                or not _standable(ex, dest, fresh=allow_steps)
                or after.get("health", 20) < before.get("health", 20)):
            raise Replan("移动后未确认到达预定安全格，停止下一步")
