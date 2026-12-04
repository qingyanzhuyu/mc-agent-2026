"""玩家眼高、方块中心/碰撞箱眼距与 3D 体素视线遮挡（LOS）公共基础模块。

规范依据（`docs/99-原始记录/api-spec-v1.3.11.md`）：
- `/status` 返回的 `pos` 是玩家脚底坐标 `bot.entity.position`，站立眼高 `+1.62`、潜行眼高 `+1.27`。
- `/find_blocks` 与 `/get_block` 的 `pos` 是整数格角点 `[bx, by, bz]`，几何中心为 `[bx+0.5, by+0.5, bz+0.5]`。
- §4.2 / §8 1.3.10 ①：能否原地挖掘/开窗由**眼睛到方块中心（或暴露面）的距离与视线无遮挡**决定，
  直接拿脚底算整数角点会产生最高约 1.62 格高差误判与 ±0.87 格正负轴方向不对称偏差。

所有 L2 原语与 L3 技能在判断挖掘、工作站交互、瞄准与近场可达时一律复用本模块，不发任何阻塞动作。
"""
from __future__ import annotations

import math
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from itertools import chain, product
from typing import TYPE_CHECKING, Any

from ..runtime import Replan
from .block_table import BLOCK_TABLE
from .items import AIR, bare
from .observations import CachedTerrain, observation_state, observe_block
from .terrain_scan import OCCLUDED, has_terrain_view, section_names, terrain_block, terrain_blocks
from .voxel_cache import has_batch_get_blocks, voxel_cache_for

if TYPE_CHECKING:
    from ..runtime import Executor

#: 原版 1.21 玩家站立眼高（相对 `/status` 脚底 `pos[1]`）
EYE_HEIGHT_STANDING: float = 1.62
#: 原版 1.21 玩家潜行眼高（`status.sneaking == True`）
EYE_HEIGHT_SNEAKING: float = 1.27

#: 稳定原地挖掘眼距上限（较服务端 §4.2 的 5.0 格内缩 0.5 格防双端位置轻微不同步报 dig_unconfirmed）
DIG_EYE_REACH: float = 4.5
#: 规范 §4.2 服务端判定“已在眼睛 5 格内、不先自动寻路”的硬阈值
API_DIG_EYE_REACH: float = 5.0
#: 工作台、熔炉、附魔台、容器、磁石等方块窗口稳定原地打开的眼睛到中心距离上限
STATION_EYE_REACH: float = 3.5
#: 临时工作台与熔炉作业的最大眼距。
TEMP_STATION_REACH: float = 4.0
#: 近场实体右键交互（喂食、剪毛等）眼睛距离上限
ENTITY_EYE_REACH: float = 4.0

_FACE_NORMALS: tuple[tuple[int, int, int], ...] = (
    (-1, 0, 0), (1, 0, 0),
    (0, -1, 0), (0, 1, 0),
    (0, 0, -1), (0, 0, 1),
)
_FACE_INSET: float = 0.42

Cell = tuple[int, int, int]
Point3 = tuple[float, float, float]


def _is_finite_num(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def point3(value: Any, *, label: str = "三维坐标") -> Point3:
    """校验并返回 `(x, y, z)` 浮点元组；拒绝布尔值、缺失值与 NaN/Inf。"""
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)) and len(value) == 3:
        if all(_is_finite_num(axis) for axis in value):
            return (float(value[0]), float(value[1]), float(value[2]))
    raise Replan(f"缺少有效的{label}")


def feet_pos(source: Any) -> Point3:
    """从 `/status` 快照字典或坐标序列提取玩家脚底坐标 `(x, y, z)`。"""
    raw = source.get("pos") if isinstance(source, Mapping) else source
    return point3(raw, label="玩家脚底坐标")


def eye_height(source: Any = None, *, sneaking: bool | None = None) -> float:
    """返回当前姿态对应的眼高（潜行 `1.27`，其余 `1.62`）。"""
    if sneaking is not None:
        if not isinstance(sneaking, bool):
            raise Replan("sneaking 参数必须是布尔值")
        return EYE_HEIGHT_SNEAKING if sneaking else EYE_HEIGHT_STANDING
    if isinstance(source, bool):
        return EYE_HEIGHT_SNEAKING if source else EYE_HEIGHT_STANDING
    if isinstance(source, Mapping) and source.get("sneaking") is True:
        return EYE_HEIGHT_SNEAKING
    return EYE_HEIGHT_STANDING


def eye_pos(source: Any, *, sneaking: bool | None = None) -> Point3:
    """计算玩家眼睛世界坐标 `(x, y + eye_height, z)`。"""
    x, y, z = feet_pos(source)
    return (x, y + eye_height(source, sneaking=sneaking), z)


def block_cell(pos: Any) -> Cell:
    """将三维坐标规整为方块整数格 `(bx, by, bz)`。"""
    x, y, z = point3(pos, label="方块坐标")
    return (math.floor(x), math.floor(y), math.floor(z))


def offset_cell(cell: Cell, dy: int) -> Cell:
    """Translate a cell vertically without changing its horizontal coordinates."""
    x, y, z = cell
    return x, y + dy, z


def cardinal_neighbors(cell: Cell, *, dy: int = 0) -> tuple[Cell, Cell, Cell, Cell]:
    """Return horizontal neighbors at Y + dy in +X, -X, +Z, -Z order."""
    x, y, z = cell
    y += dy
    return (x + 1, y, z), (x - 1, y, z), (x, y, z + 1), (x, y, z - 1)  # card_hit: 无（C-1210 仅收拢等价邻格枚举）


def face_neighbors(cell: Cell) -> tuple[Cell, Cell, Cell, Cell, Cell, Cell]:
    """Return all six face neighbors in -X, +X, -Y, +Y, -Z, +Z order."""
    x, y, z = cell
    return (x - 1, y, z), (x + 1, y, z), (x, y - 1, z), (x, y + 1, z), (x, y, z - 1), (x, y, z + 1)


def block_center(pos: Any) -> Point3:
    """返回方块几何中心 `(bx + 0.5, by + 0.5, bz + 0.5)`，消除角点正负轴不对称偏差。"""
    bx, by, bz = block_cell(pos)
    return (bx + 0.5, by + 0.5, bz + 0.5)


def foot_center(pos: Any) -> Point3:
    """返回包含该坐标的方块底面中心，作为整格站位的脚底目标。"""
    bx, by, bz = block_cell(pos)
    return (bx + 0.5, float(by), bz + 0.5)  # card_hit: 无（C-1146 仅收拢等价坐标转换）


def eye_to_block_dist(source: Any, block_pos: Any, *, sneaking: bool | None = None) -> float:
    """零网络请求：计算玩家眼睛到目标方块几何中心的欧氏距离（对齐规范 §4.2 `eye_dist`）。"""
    return math.dist(eye_pos(source, sneaking=sneaking), block_center(block_pos))


def eye_to_aabb_dist(source: Any, block_pos: Any, *, sneaking: bool | None = None) -> float:
    """零网络请求：计算玩家眼睛到整格方块 `[x, x+1]×[y, y+1]×[z, z+1]` 碰撞箱最近点的距离。"""
    ex, ey, ez = eye_pos(source, sneaking=sneaking)
    bx, by, bz = block_cell(block_pos)
    cx = min(max(ex, float(bx)), float(bx + 1))
    cy = min(max(ey, float(by)), float(by + 1))
    cz = min(max(ez, float(bz)), float(bz + 1))
    return math.dist((ex, ey, ez), (cx, cy, cz))


def eye_to_point_dist(source: Any, target_point: Any, *, sneaking: bool | None = None) -> float:
    """零网络请求：计算玩家眼睛到任意目标点（实体、标靶面心、抛竿点等）的欧氏距离。"""
    return math.dist(eye_pos(source, sneaking=sneaking), point3(target_point))


def voxel_line_cells(start: Any, end: Any) -> list[Cell]:
    """3D Amanatides-Woo 体素步进：枚举线段经过的全部体素格（含首尾端点）。"""
    s = point3(start, label="射线起点")
    e = point3(end, label="射线终点")
    cell = list(block_cell(s))
    target = block_cell(e)
    delta = [b - a for a, b in zip(s, e)]
    step = [(d > 0) - (d < 0) for d in delta]
    stride = [abs(1.0 / d) if d else math.inf for d in delta]
    crossing = [
        (cell[i] + (step[i] > 0) - s[i]) / delta[i] if cell[i] != target[i] else math.inf
        for i in range(3)
    ]
    out: list[Cell] = [tuple(cell)]
    while tuple(cell) != target:
        first = min(crossing)
        for i in range(3):
            if math.isclose(crossing[i], first, abs_tol=1e-10, rel_tol=0.0):
                cell[i] += step[i]
                crossing[i] = crossing[i] + stride[i] if cell[i] != target[i] else math.inf
        out.append(tuple(cell))
    return out


def sight_envelope(source: Any, target: Cell) -> Iterator[Cell]:
    """Cover center/face rays and corner ties; callers check reach before enumerating."""
    start = block_cell(eye_pos(source))
    xs, ys, zs = (range(min(a, b), max(a, b) + 1) for a, b in zip(start, target))
    return (cell for cell in product(xs, ys, zs) if cell != target)


def _has_block(cache: dict[Cell, dict], cell: Cell, reject_waterlogged: bool) -> bool:
    return cell in cache and not (reject_waterlogged and isinstance(cache[cell], dict) and cache[cell].get("partial"))


def _is_cell_passable(
    ex: "Executor",
    cell: Cell,
    passable_names: frozenset[str],
    reject_waterlogged: bool,
    cache: dict[Cell, dict],
    read_block: Callable[[Cell], dict] | None,
    *,
    names: Mapping[Cell, str] | None = None,
    dimension: str | None = None,
) -> bool:
    if _has_block(cache, cell, reject_waterlogged):
        block = cache[cell]
    else:
        if read_block is not None:
            block = read_block(cell)
        else:
            name = names.get(cell) if names is not None else None
            if name == OCCLUDED or (name and name not in passable_names):
                return False
            if name and (not reject_waterlogged or ((info := BLOCK_TABLE.get(name)) is not None and not info.has_states)):
                return True
            if names is None:
                block = observe_block(ex, list(cell), require_snapshot=reject_waterlogged)
            else:
                block = terrain_block(ex.client, cell, names={}, reason="视线逐格复核",
                                      dimension=dimension, require_snapshot=reject_waterlogged)
        # The supplied mapping may later be used for a state or tool check.
        if not isinstance(block, dict) or not block.get("partial"):
            cache[cell] = block
    if not isinstance(block, dict):
        return False
    if reject_waterlogged and (block.get("properties") or {}).get("waterlogged") in (True, "true"):
        return False
    name = bare(block.get("name"))
    return bool(name) and name != OCCLUDED and name in passable_names


def _covered_ray_cells(s: Point3, aim: Point3, end_cell: Cell) -> Iterator[Cell | None]:
    """Walk the legacy ray, including its conservative edge and vertex neighbors."""
    cell = block_cell(s)
    delta = tuple(b - a for a, b in zip(s, aim))
    sign = tuple(1 if d > 0 else -1 for d in delta)
    if any((end_cell[i] - cell[i]) * sign[i] < 0 or (d == 0 and cell[i] != end_cell[i])
           for i, d in enumerate(delta)):
        yield None
        return
    while cell != end_cell:
        yield cell
        crossings = tuple(
            ((cell[i] + (sign[i] > 0)) - s[i]) / d if cell[i] != end_cell[i] else math.inf
            for i, d in enumerate(delta)
        )
        first = min(crossings)
        if not math.isfinite(first):
            yield None
            return
        hit = tuple(math.isclose(t, first, rel_tol=0.0, abs_tol=1e-9) for t in crossings)
        stepped = tuple(v + sign[i] if hit[i] else v for i, v in enumerate(cell))
        if sum(hit) > 1:
            yield from (corner for corner in product(*(tuple({a, b}) for a, b in zip(cell, stepped)))
                        if corner not in (cell, stepped))
        cell = stepped


def _prefetch_ray(ex, cells, cache, reject_waterlogged, *, reason, dimension):
    return section_names(
        ex.client, (c for c in cells if c is not None and not _has_block(cache, c, reject_waterlogged)),
        reason=reason, dimension=dimension,
    )


def _trace_ray(
    ex, s, aim, target, passable, reject_waterlogged, cache, state, dimension, names=None, path=None, *, read_block,
) -> bool:
    if block_cell(s) == target:
        return True
    if read_block is None and state is not None and has_batch_get_blocks(ex.client):
        if names is None:
            missing = [c for c in voxel_line_cells(s, aim)
                       if c != target and not _has_block(cache, c, reject_waterlogged)]
            if len(missing) >= 2:
                fetched = voxel_cache_for(state).get_blocks_batch(
                    ex.client, missing, dimension=dimension or "overworld", require_snapshot=reject_waterlogged,
                )
                cache.update((c, b) for c, b in fetched.items() if b and not b.get("partial"))
        else:
            # A partial failure need not re-read good sections or probe beyond a known wall.
            missing = []
            for c in path:
                if c is None:
                    break
                if _has_block(cache, c, reject_waterlogged):
                    continue
                if (name := names.get(c)) is None:
                    missing.append(c)
                elif name == OCCLUDED or name not in passable:
                    break
            if len(missing) >= 2:
                fetched = terrain_blocks(
                    ex.client, missing, names={}, reason="视线缺失段逐格复核", dimension=dimension,
                    require_snapshot=reject_waterlogged,
                )
                cache.update(fetched)
    if path is None:
        path = _covered_ray_cells(s, aim, target)
    return all(
        c is not None and _is_cell_passable(
            ex, c, passable, reject_waterlogged, cache, read_block, names=names, dimension=dimension,
        )
        for c in path
    )


def ray_clear_to_point(
    ex: "Executor",
    start: Any,
    aim_point: Any,
    *,
    target_cell: Cell | None = None,
    passable: Collection[str] = AIR,
    reject_waterlogged: bool = False,
    cache: dict[Cell, dict] | None = None,
    read_block: Callable[[Cell], dict] | None = None,
) -> bool:
    """检查从 `start` 到 `aim_point`（落于 `target_cell` 内）的直线体素路径是否无遮挡。

    当射线恰好擦过体素棱边或顶点时，保守要求相邻夹角格也全部可穿透，防止隔对角双石缝误判可见。
    When supplied, read_block owns cache misses instead of the default observation and prefetch paths.
    """
    s = point3(start, label="射线起点")
    aim = point3(aim_point, label="瞄准点")
    end_cell = block_cell(aim) if target_cell is None else block_cell(target_cell)
    block_cache = cache if cache is not None else {}
    use_default_reader = read_block is None and not isinstance(ex, CachedTerrain)
    state = observation_state(ex) if use_default_reader else None
    dim = (state.st.get("dimension") or "overworld") if state is not None else None
    names = path = None
    if use_default_reader and has_terrain_view(getattr(ex, "client", None)):
        path = tuple(_covered_ray_cells(s, aim, end_cell))
        names = _prefetch_ray(ex, path, block_cache, reject_waterlogged, reason="点射线覆盖格与夹角", dimension=dim)
    return _trace_ray(
        ex, s, aim, end_cell, frozenset(bare(name) for name in passable),
        reject_waterlogged, block_cache, state, dim, names, path, read_block=read_block,
    )


def can_see_block(
    ex: "Executor",
    source: Any,
    block_pos: Any,
    *,
    sneaking: bool | None = None,
    passable: Collection[str] = AIR,
    reject_waterlogged: bool = False,
    face_fallback: bool = True,
    cache: dict[Cell, dict] | None = None,
    read_block: Callable[[Cell], dict] | None = None,
) -> bool:
    """检查玩家眼睛是否能无遮挡看到目标方块。

    1. 先测「眼睛 → 方块球心」主射线；
    2. 若球心被顶板/台阶边缘轻擦遮挡且 `face_fallback=True`，再测朝向玩家且邻格已暴露为可穿透的方块表面中心；
    3. 单次调用内共享方块证据；地形段只用于本次几何判定，不写入调用方的逐格快照缓存。
    """
    eye = eye_pos(source, sneaking=sneaking)
    target = block_cell(block_pos)
    if block_cell(eye) == target:
        return True
    center = block_center(target)
    block_cache = cache if cache is not None else {}
    passable_set = frozenset(bare(name) for name in passable)

    use_default_reader = read_block is None and not isinstance(ex, CachedTerrain)
    state = observation_state(ex) if use_default_reader else None
    dim = source.get("dimension") if isinstance(source, Mapping) else None
    if not dim and state is not None:
        dim = state.st.get("dimension") or "overworld"
    use_view = use_default_reader and has_terrain_view(getattr(ex, "client", None))
    names = path = None
    if use_view:
        path = tuple(_covered_ray_cells(eye, center, target))
        rays = [(neighbor, aim, tuple(_covered_ray_cells(eye, aim, target)))
                for neighbor, aim in _facing_rays(eye, target, center)] if face_fallback else ()
        face_cells = (cell for neighbor, _, ray in rays for cell in chain((neighbor,), ray))
        names = _prefetch_ray(ex, chain(path, face_cells), block_cache, reject_waterlogged,
                              reason="合并目标中心、候选暴露面及夹角格的视线扫描", dimension=dim)
    if _trace_ray(
        ex, eye, center, target, passable_set, reject_waterlogged, block_cache, state, dim, names, path,
        read_block=read_block,
    ):
        return True
    if not face_fallback:
        return False

    if not use_view:
        rays = ((neighbor, aim, None) for neighbor, aim in _facing_rays(eye, target, center))
    for neighbor, aim, path in rays:
        if _is_cell_passable(
            ex, neighbor, passable_set, reject_waterlogged, block_cache, read_block, names=names, dimension=dim,
        ) and _trace_ray(
            ex, eye, aim, target, passable_set, reject_waterlogged, block_cache, state, dim, names, path,
            read_block=read_block,
        ):
            return True
    return False


def _facing_rays(eye: Point3, target: Cell, center: Point3) -> Iterator[tuple[Cell, Point3]]:
    bx, by, bz = target
    for nx, ny, nz in _FACE_NORMALS:
        if nx == -1 and eye[0] >= bx:
            continue
        if nx == 1 and eye[0] <= bx + 1:
            continue
        if ny == -1 and eye[1] >= by:
            continue
        if ny == 1 and eye[1] <= by + 1:
            continue
        if nz == -1 and eye[2] >= bz:
            continue
        if nz == 1 and eye[2] <= bz + 1:
            continue
        neighbor = (bx + nx, by + ny, bz + nz)
        yield neighbor, (
            center[0] + _FACE_INSET * nx,
            center[1] + _FACE_INSET * ny,
            center[2] + _FACE_INSET * nz,
        )


def can_reach_block(
    ex: "Executor",
    source: Any,
    block_pos: Any,
    *,
    reach: float = DIG_EYE_REACH,
    sneaking: bool | None = None,
    check_los: bool = True,
    passable: Collection[str] = AIR,
    reject_waterlogged: bool = False,
    face_fallback: bool = True,
    cache: dict[Cell, dict] | None = None,
    read_block: Callable[[Cell], dict] | None = None,
) -> bool:
    """两段式原地触达判定：先做零请求眼距粗筛，通过后再按需做 3D 体素视线遮挡复核。"""
    if eye_to_block_dist(source, block_pos, sneaking=sneaking) > reach:
        return False
    if not check_los:
        return True
    return can_see_block(
        ex,
        source,
        block_pos,
        sneaking=sneaking,
        passable=passable,
        reject_waterlogged=reject_waterlogged,
        face_fallback=face_fallback,
        cache=cache,
        read_block=read_block,
    )
