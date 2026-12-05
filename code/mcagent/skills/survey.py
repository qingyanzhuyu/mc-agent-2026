"""分扇区岛体检、群系普查、末影之眼三角定位与结构指纹探索技能。"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any, Callable, Generator, Optional

from ..cardhit import card_hit
from ..client import ApiError
from ..runtime import EnvBlocked, Replan
from .base import Param, Skill, failure, rec
from .buried_landmark import FINGERPRINTS as BURIED_FINGERPRINTS
from .buried_landmark import blocked_access, buried_access_retry_remaining
from .camp_plan import is_protected_cell
from .field import scan_blocks
from .items import AIR, NAV_FAIL_CODES, PASSABLE_COVER, SOLID_SUPPORT, bare, is_clear_space, is_safe_solid_floor
from .landmark_nav import (
    LandmarkRouteBlocked, approach_buried_structure, available_landmark_anchors, walk_or_excavate_landmark,
)
from .mine_shaft import horizontal_step, safe_horizontal_cell
from .mining import MINE_FLUIDS, MineStepUnsafe, MiningToolUnavailable, matches_fluid
from .mining_terrain import MINING_PROBE_MAX_AGE_S, mining_blocks
from . import nether_open
from .observations import observe_block
from .registry import register
from .scout_breakout import forward_waypoint
from .scout_recovery import scout_trapped
from .sightline import block_cell, can_reach_block, eye_to_block_dist, feet_pos
from .stronghold import STRONGHOLD_SCAN_BLOCKS, stronghold_detail_types
from .survival import _on_ground
from .terrain_scan import OCCLUDED, has_terrain_view, section_names, terrain_block, terrain_blocks
from .voxel_cache import has_batch_get_blocks, voxel_cache_for
from .world_memo import (
    SPIRAL_RING_RADII, STRUCTURE_FINGERPRINTS, entity_landmark_tags, is_tree_support, memo_for, structure_tags_for,
)

NETHER_BIOMES: frozenset[str] = frozenset({"nether_wastes", "soul_sand_valley", "crimson_forest", "warped_forest", "basalt_deltas"})
_HAZARD_BLOCKS: frozenset[str] = AIR | {"water", "lava", "flowing_water", "flowing_lava", "bubble_column", "fire", "soul_fire", "powder_snow", "magma_block", "cactus", "campfire", "soul_campfire", "sweet_berry_bush"}
_NETHER_ADJ_HAZARDS: frozenset[str] = frozenset({"lava", "flowing_lava", "fire", "soul_fire", "magma_block"})
_NETHER_OVERHEAD_HAZARDS: frozenset[str] = frozenset({"lava", "flowing_lava", "fire", "soul_fire"})
_NETHER_TUNNEL_HAZARDS = _NETHER_ADJ_HAZARDS | MINE_FLUIDS | {"gravel", "void_air"}
_NETHER_TUNNEL_ROCK = frozenset({
    "netherrack", "basalt", "blackstone", "soul_sand", "soul_soil", "crimson_nylium", "warped_nylium",
    "nether_bricks", "cracked_nether_bricks",
})
_NETHER_TUNNEL_CLEARABLE = AIR | _NETHER_TUNNEL_ROCK
_NETHER_PORTAL_SIGHT = AIR | {"nether_portal"}
_NETHER_TUNNEL_SUPPORT = _NETHER_TUNNEL_ROCK | SOLID_SUPPORT | {"bedrock", "obsidian", "nether_bricks", "red_nether_bricks"}
_NETHER_TUNNEL_SOFT_PICKS = frozenset({"copper_pickaxe", "stone_pickaxe", "iron_pickaxe"})
_NETHER_TUNNEL_PICKS = _NETHER_TUNNEL_SOFT_PICKS | {"diamond_pickaxe"}
_SURVEY_ROUTE_FAILURES = frozenset(NAV_FAIL_CODES) | {"timeout"}
_CARDINALS: tuple[tuple[int, int], ...] = ((1, 0), (-1, 0), (0, 1), (0, -1))
_PASSABLE: frozenset[str] = AIR | PASSABLE_COVER
_SHORT_HEIGHTS = (0, 1, -1)
_WAYPOINT_HEIGHTS = (*_SHORT_HEIGHTS, 2, -2)
_Cell = tuple[int, int, int]
_NameAt = Callable[[_Cell, bool], str]
_REQUIRED_DIM: dict[str, str] = {"nether_fortress": "the_nether", "bastion_remnant": "the_nether", "nether_biomes": "the_nether", "stronghold": "overworld", "trial_chambers": "overworld"}
_ENTITY_LANDMARKS: dict[str, str] = {"villager": "village", "iron_golem": "village", "pillager": "pillager_outpost", "allay": "pillager_outpost", "breeze": "trial_chambers", "blaze": "nether_fortress", "wither_skeleton": "nether_fortress", "piglin_brute": "bastion_remnant", "sheep": "sheep_flock"}

def _norm_dim(dim: Any) -> str:
    """将维度名称规整为 overworld / the_nether / the_end 等标准短名。"""
    s = "" if dim is None else bare(str(dim)).strip().lower()
    return "the_nether" if s in ("nether", "the_nether") else ("the_end" if s in ("end", "the_end") else (s or "overworld"))


def _is_nether_dim(dim: Any) -> bool:
    return _norm_dim(dim) == "the_nether"


def _state_dict(state: Any) -> dict[str, Any]:
    raw = state.snapshot() if hasattr(state, "snapshot") else getattr(state, "st", None)
    return dict(raw) if isinstance(raw, Mapping) else {}

def _require_ready_dim(ex: Any, state: Any, expected_dim: Optional[str] = None) -> tuple[dict[str, Any], str]:
    st = state.refresh_status(ex.client, max_age_s=0)
    if st.get("ready") is False: raise Replan("世界尚未就绪，等待区块加载后继续")
    cur_dim = _norm_dim(st.get("dimension"))
    if expected_dim is not None and cur_dim != _norm_dim(expected_dim): raise Replan(f"当前维度为 {cur_dim}，需要 {_norm_dim(expected_dim)}")
    return st, cur_dim


def resolve_eye_bearings(obs1: tuple[float, float, float], obs2: tuple[float, float, float]) -> Optional[tuple[float, float]]:
    """根据两次末影之眼投掷观测 `(x, z, yaw_deg)` 求解前方交点 `(x, z)`。"""
    for obs in (obs1, obs2):
        if not isinstance(obs, Sequence) or isinstance(obs, (str, bytes)) or len(obs) != 3 or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)) for v in obs):
            return None
    (x1, z1, yaw1), (x2, z2, yaw2) = (float(v) for v in obs1), (float(v) for v in obs2)
    dx1, dz1, dx2, dz2 = -math.sin(math.radians(yaw1)), math.cos(math.radians(yaw1)), -math.sin(math.radians(yaw2)), math.cos(math.radians(yaw2))
    det = dz1 * dx2 - dx1 * dz2
    if abs(det) < 1e-4: return None
    t1, t2 = (dx2 * (z2 - z1) - dz2 * (x2 - x1)) / det, (dx1 * (z2 - z1) - dz1 * (x2 - x1)) / det
    if t1 <= 0.0 or t2 <= 0.0: return None
    ix, iz = x1 + t1 * dx1, z1 + t1 * dz1
    return (ix, iz) if math.isfinite(ix) and math.isfinite(iz) else None


def _bounded_move_to(ex: Any, pos: Sequence[float], *, rng: int = 2, timeout: float = 25.0,
                     avoid_recent_stalls: bool = False) -> dict:
    """带超时与不重试的有限移动；对不支持 timeout/retries 的替身回退基础签名。"""
    dest = list(pos)
    try:
        options = {"avoid_recent_stalls": True} if avoid_recent_stalls else {}
        return ex.move_to(pos=dest, rng=rng, timeout=timeout, retries=0, **options)
    except TypeError:
        return ex.move_to(pos=dest, rng=rng)

def _move_step(ex: Any, pos: Sequence[float], *, avoid_recent_stalls: bool = False,
               route_failure_only: bool = False, **fields: Any) -> Generator[dict, None, bool]:
    dest = list(pos)
    try:
        receipt = _bounded_move_to(ex, dest, rng=2, timeout=25.0, avoid_recent_stalls=avoid_recent_stalls)
    except Replan as exc:
        code, _ = failure(exc)
        if route_failure_only and code not in _SURVEY_ROUTE_FAILURES:
            raise
        if code == "unreachable_recent":
            card_hit("C-404", "扇区移动跳过近期早停路点，继续体检其他扇区")
        yield rec("move_to", {"error": str(exc)}, pos=dest, **fields)
        return False
    yield rec("move_to", receipt, pos=dest, **fields)
    return True

def _normalize_find_hits(raw: Any) -> list[dict[str, Any]]:
    blocks = raw.get("blocks") if isinstance(raw, Mapping) else None
    if isinstance(blocks, Mapping):
        return [{"name": bare(n), "pos": s.get("nearest") if s.get("nearest") is not None else s.get("pos"), "dist": s.get("dist")}
                for n, s in blocks.items() if isinstance(s, Mapping) and (s.get("nearest") is not None or s.get("pos") is not None)]
    if isinstance(blocks, Sequence) and not isinstance(blocks, (str, bytes)):
        return [dict(b, name=bare(b.get("name"))) for b in blocks if isinstance(b, Mapping) and b.get("pos") is not None]
    return []

def _sweep_blocks(
    ex: Any, state: Any, *, types: Optional[Sequence[str] | str] = None,
    radius: int = 48, limit: int = 64, landmark_meta: Optional[dict[str, Any]] = None,
) -> tuple[list[dict[str, Any]], set[str], int]:
    """扫描周边暴露方块并同步写入 WorldResourceMemo 与 VoxelCache。"""
    eff_r, eff_l = max(1, min(int(radius), 64)), max(1, min(int(limit), 64))
    client = getattr(ex, "client", None)
    find_fn = getattr(client, "find_blocks", None)
    if not callable(find_fn):
        return [], set(), 0
    st = _state_dict(state)
    dim, origin = _norm_dim(st.get("dimension")), st.get("pos")
    type_list = [bare(types)] if isinstance(types, str) else ([bare(t) for t in types] if types else None)
    hits: list[dict[str, Any]] = []
    try:
        res = scan_blocks(ex, state, types=types, radius=eff_r, limit=eff_l, verify=False)
        if res.get("ready") is False:
            return [], set(), 0
        dim, origin = _norm_dim(res.get("dimension")), res.get("origin")
        hits = list(res.get("blocks") or [])
    except TypeError:
        for fn in (lambda: find_fn(types=type_list, radius=eff_r, limit=eff_l), lambda: find_fn(types=type_list, radius=eff_r), find_fn):
            try:
                hits = _normalize_find_hits(fn())[:eff_l]
                break
            except TypeError:
                continue
            except ApiError as exc:
                if exc.code in ("not_ready", "not_loaded"):
                    return [], set(), 0
                raise
    payload = {"blocks": hits}
    voxel_cache_for(state).ingest_find_blocks(payload, dimension=dim, client=client)
    memo, new_tags = memo_for(state), set()
    for hit in hits:
        bname, hpos = bare(hit.get("name")).strip().lower(), hit.get("pos")
        if not bname or hpos is None:
            continue
        for tag in structure_tags_for((bname,), dimension=dim):
            if tag == "stronghold":
                continue  # Memo ingestion owns mixed fingerprints and separate portal evidence.
            try:
                if not memo.is_blocked(hpos, dimension=dim) and memo.record_landmark(tag, hpos, dimension=dim, meta={"block": bname, **(landmark_meta or {})}):
                    new_tags.add(tag)
            except (Replan, ValueError):
                continue
    ingested = memo.ingest_find_blocks(payload, dimension=dim, origin=origin, discoveries=new_tags)
    if dim == "overworld" and types is None and (detail := stronghold_detail_types(hits)):
        _, confirmed, extra = _sweep_blocks(ex, state, types=detail, radius=eff_r, limit=eff_l,
                                            landmark_meta=landmark_meta)
        new_tags.update(confirmed)
        ingested += extra
    return hits, new_tags, ingested

def _sweep_entities(ex: Any, state: Any, dim: str) -> set[str]:
    """扫描周边实体并把结构/群系相关实体地标写入 WorldResourceMemo。"""
    get_ents = getattr(getattr(ex, "client", None), "get_entities", None)
    if not callable(get_ents):
        return set()
    try:
        try:
            res = get_ents(radius=48)
        except TypeError:
            res = get_ents()
    except ApiError as exc:
        if exc.code in ("not_ready", "not_loaded"):
            return set()
        raise
    ents = (res.get("entities") or ()) if isinstance(res, Mapping) else (res if isinstance(res, list) else ())
    memo = memo_for(state)
    found = memo.record_breeding_flocks(ents, dimension=dim)
    for ent in ents:
        if not isinstance(ent, Mapping) or ent.get("pos") is None:
            continue
        ename = bare(ent.get("name")).strip().lower()
        tags = entity_landmark_tags(ename) or ((t,) if (t := _ENTITY_LANDMARKS.get(ename)) else ())
        for tag in tags:
            try:
                if memo.record_landmark(tag, ent["pos"], dimension=dim, meta={"entity": ename}):
                    found.add(tag)
            except (Replan, ValueError):
                continue
    return found

def _blocked_check(state: Any, not_ready_msg: str, empty_msg: str, *, allowed_dims: tuple[str, ...] = ()) -> str:
    if not state.ready:
        return not_ready_msg
    cur_dim = _norm_dim((state.st or {}).get("dimension"))
    if allowed_dims and cur_dim not in allowed_dims:
        return f"当前维度 {cur_dim} 不支持结构或群系探索"
    has_items = any(isinstance(r, dict) and int(r.get("count", 0)) >= 1 for r in ((state.inventory or {}).get("items") or ()))
    return empty_msg if (cur_dim == "overworld" and not has_items and not memo_for(state).has_landmark(dimension=cur_dim)) else ""

def _waypoint_reader(ex, cache, dim, names, *, reason, batch_cells=(), allow_fallback=True) -> _NameAt:
    client = ex.client
    terrain = has_terrain_view(client)
    blocks = {}
    if batch_cells:
        if terrain:
            blocks = terrain_blocks(client, (cell for cell in batch_cells if cell not in names),
                                    names={}, dimension=dim, reason=reason)
        else:
            cache.get_blocks_batch(client, batch_cells, dimension=dim)

    def read(cell: _Cell, opaque: bool) -> str:
        if (name := names.get(cell)) and (opaque or name != OCCLUDED):
            return name
        if terrain:
            if cell not in blocks:
                block = terrain_block(client, cell, names={}, dimension=dim, reason=reason)
                if allow_fallback and not block.get("name"):
                    block = terrain_block(client, cell, names={}, dimension=dim, reason=reason)
                blocks[cell] = block
            block = blocks[cell]
        else:
            try:
                block = cache.get_block(client, cell, dimension=dim)
            except ApiError as exc:
                if exc.code not in ("not_loaded", "not_ready"):
                    raise
                block = None
            if allow_fallback and (not isinstance(block, Mapping) or not block.get("name")):
                block = observe_block(ex, list(cell))
        return bare(block.get("name")).strip().lower() if isinstance(block, Mapping) else ""

    return read


def _is_standable_dry(read: _NameAt, wx: int, wy: int, wz: int) -> bool:
    support = read((wx, wy - 1, wz), False)
    if not support or support in _HAZARD_BLOCKS or support in PASSABLE_COVER:
        return False
    return (
        read((wx, wy, wz), True) in _PASSABLE
        and read((wx, wy + 1, wz), True) in _PASSABLE
    )

def _is_nether_safe_waypoint(read: _NameAt, wx: int, wy: int, wz: int, dim: str) -> bool:
    if not _is_standable_dry(read, wx, wy, wz):
        return False
    if not _is_nether_dim(dim):
        return True
    if wy >= nether_open.CEIL_Y:
        return False  # 基岩顶以上不去（下界岛只有 y<120 的可走层）
    if dim != "the_nether":
        card_hit("C-671", "下界维度别名应用落脚点岩浆与悬崖检查")
    overhead = read((wx, wy + 2, wz), False)
    if overhead in ("", OCCLUDED):
        card_hit("C-671", "下界落点因顶板证据缺失而拒绝")
        return False
    if overhead in _NETHER_OVERHEAD_HAZARDS:
        return False
    supported_neighbors = 0
    for dx, dz in _CARDINALS:
        nx, nz = wx + dx, wz + dz
        nb_body = read((nx, wy, nz), False)
        nb_floor = read((nx, wy - 1, nz), False)
        if nb_body in _NETHER_ADJ_HAZARDS or nb_floor in _NETHER_ADJ_HAZARDS:
            return False
        nb_head = read((nx, wy + 1, nz), False)
        if (nb_head in _NETHER_ADJ_HAZARDS or nb_head in ("", OCCLUDED)
                or nb_body in ("", OCCLUDED) or nb_floor in ("", OCCLUDED)):
            card_hit("C-671", "下界落点因侧邻头高危险或缺少邻格证据而拒绝")
            return False
        if (nb_floor and nb_floor not in _HAZARD_BLOCKS and nb_floor not in PASSABLE_COVER) or (
            (nb_low := read((nx, wy - 2, nz), False))
            and nb_low not in _HAZARD_BLOCKS and nb_low not in PASSABLE_COVER
        ):
            supported_neighbors += 1
    return supported_neighbors >= 2

def _stand_cells(wx: int, wy: int, wz: int, dim: str):
    yield from ((wx, wy + k, wz) for k in (-1, 0, 1))
    if _is_nether_dim(dim):
        yield wx, wy + 2, wz
        yield from ((wx + dx, wy + k, wz + dz) for dx, dz in _CARDINALS for k in (1, 0, -1, -2))


def _pick_ray_waypoint(
    ex: Any, state: Any, origin: tuple[float, float, float], dim: str,
    ux: float, uz: float, dists: Sequence[int],
    *, angle_offsets_deg: Sequence[float] = (0.0,),
) -> Optional[list[float]]:
    ox, oy, oz = origin
    base_y, cache, memo = math.floor(oy), voxel_cache_for(state), memo_for(state)
    columns = []
    gate = nether_open.door_cell(memo, (ox, oy, oz)) if _is_nether_dim(dim) else None
    if gate is not None and math.dist((ox, oy, oz), gate) > nether_open.DOOR_RANGE:
        gate = None  # 已经超出离门上界时不拦回程路点，只保留虚空边安全距
    for deg in angle_offsets_deg:
        rad = math.radians(deg)
        c, s = math.cos(rad), math.sin(rad)
        rx, rz = ux * c - uz * s, ux * s + uz * c
        for dist in dists:
            wx, wz = math.floor(ox + dist * rx), math.floor(oz + dist * rz)
            if _is_nether_dim(dim):
                if not nether_open.destination_allowed((wx + 0.5, oy, wz + 0.5), memo, door=gate):
                    continue
            elif memo.is_near_void_edge((wx, wz), dimension=dim):
                continue
            columns.append((wx, wz))
    offsets = _WAYPOINT_HEIGHTS
    reason = "体检射线落点与邻格地形"
    names = section_names(
        ex.client, (cell for x, z in columns for dy in offsets for cell in _stand_cells(x, base_y + dy, z, dim)),
        dimension=dim, reason=reason,
    )
    read = _waypoint_reader(ex, cache, dim, names, reason=reason)

    for wx, wz in columns:
        for dy in offsets:
            if scout_trapped(state, (wx, base_y + dy, wz)):
                card_hit("C-378", "射线探路避开已确认困点")
                continue
            if _is_nether_safe_waypoint(read, wx, base_y + dy, wz, dim):
                return [wx + 0.5, float(base_y + dy), wz + 0.5]
    return None

def _extract_eye_bearing(origin: tuple[float, float, float], receipt: Any) -> Optional[float]:
    """从 /use_item("ender_eye") 回执中提取 MC yaw 约定方位角（0=+Z, 90=-X；规范 §4.5）。"""
    if not isinstance(receipt, Mapping):
        return None
    raw_deg = receipt.get("bearing_deg")
    if isinstance(raw_deg, (int, float)) and not isinstance(raw_deg, bool) and math.isfinite(float(raw_deg)):
        return float(raw_deg)
    vec = receipt.get("eye_vector")
    if isinstance(vec, Sequence) and not isinstance(vec, (str, bytes)) and len(vec) in (2, 3):
        if all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)) for v in vec):
            dx, dz = float(vec[0]), float(vec[-1])
            if math.hypot(dx, dz) >= 1e-4:
                return math.degrees(math.atan2(-dx, dz))
    landed = receipt.get("landed_at")
    if isinstance(landed, Sequence) and not isinstance(landed, (str, bytes)) and len(landed) == 3:
        if all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)) for v in landed):
            dx, dz = float(landed[0]) - origin[0], float(landed[2]) - origin[2]
            if math.hypot(dx, dz) >= 1e-4:
                return math.degrees(math.atan2(-dx, dz))
    return None

def _spiral_anchor(memo: Any, st: Mapping[str, Any], dim: str) -> tuple[float, float, float]:
    if _is_nether_dim(dim):
        # 下界螺旋以下界门为原点（C-1520）：门是唯一已知可回主世界的落脚点。
        doors = memo.active_portals(dimension="the_nether")
        if doors:
            here = feet_pos(st)
            gate = min(doors, key=lambda cell: math.dist(here, cell))
            return (float(gate[0]), float(gate[1]), float(gate[2]))
    spawn = memo.get_spawn(dimension=dim)
    if spawn is None:
        spawn = memo.set_spawn(feet_pos(st), dimension=dim)
    return (float(spawn[0]), float(spawn[1]), float(spawn[2]))


def _pick_overworld_waypoint(
    ex: Any, state: Any, origin: tuple[float, float, float],
    columns: Sequence[tuple[int, int]], dy_list: tuple[int, ...], *, check_void: bool,
    deferred_canopy: Optional[list[list[float]]] = None,
) -> Optional[list[float]]:
    """Prefer non-tree support across both height windows; retain the first safe canopy."""
    ox, oy, oz = map(math.floor, origin)
    memo, cache = memo_for(state), voxel_cache_for(state)
    floors = [(ox, oy - k, oz) for k in (1, 2)]
    shallow = set(range(oy - 4, oy + 3))
    max_descent = 18 if oy >= 80 else 10
    expanded = tuple(
        dy for h in range(2, max_descent + 1) for dy in (h, -h)
        if dy not in dy_list and (h <= 2 or 0 < dy <= 6 or dy < 0 and oy + dy - 1 >= 54)
    )
    ordinary_y = {oy + dy + k for dy in dy_list for k in (-1, 0, 1)}
    expanded_y = {oy + dy + k for dy in expanded for k in (-1, 0, 1)}
    if check_void:
        # For surface searches, sample down to Y=48, not below the survey depth.
        bottom = min(48, oy - 8)
        expanded_y.update(shallow)
        expanded_y.update(y for y in (oy - 8, oy - 16, oy - 24, 62, bottom) if bottom <= y < oy)
    stages = ((dy_list, ordinary_y, sorted(ordinary_y)), (expanded, expanded_y, sorted(expanded_y - ordinary_y)))
    reason = "体检扇区普通落脚、扩展高度与深层"
    client = ex.client
    terrain = has_terrain_view(client)
    # Share one rolling-window wait budget across both height stages.
    token_wait_until = client.terrain_view.now() + 1.1 if terrain else None
    names: dict[_Cell, str] = {}
    blocks: dict[_Cell, dict] = {}

    def name_at(cell: _Cell) -> str:
        return bare(blocks[cell].get("name")) if cell in blocks else names.get(cell, "")

    def value(cell: _Cell):
        if cell in blocks:
            return blocks[cell]
        name = names.get(cell)
        return None if name == "snow" else name

    def safe_floor(cell: _Cell) -> bool:
        if name_at(cell) != OCCLUDED:
            return is_safe_solid_floor(value(cell))
        # Opaque proves geometry, not a safe floor material.
        if cell not in blocks:
            blocks[cell] = terrain_block(client, cell, names=names, opaque=False,
                                         dimension="overworld", reason=reason)
        return name_at(cell) != OCCLUDED and is_safe_solid_floor(blocks[cell])

    def mark_token_wait() -> None:
        card_hit("C-731", "主世界路点预取区块段短等令牌回补")

    canopy = None
    for extended, (offsets, ys, probe_ys) in enumerate(stages):
        probe = [(x, y, z) for x, z in columns for y in probe_ys]
        if not extended:
            probe.extend(floors)
        if terrain:
            names.update(section_names(
                client, probe, dimension="overworld", reason=reason,
                token_wait_until=token_wait_until, on_token_wait=mark_token_wait,
            ))
            terrain = client.supports("get_section") is not False
        if terrain:
            # Missing section evidence is unknown, not a reason to point-read a whole column.
            if any(cell not in names for cell in probe):
                card_hit("C-731", "主世界路点区块段缺格保留未知，不逐格补查")
            blocks.update(terrain_blocks(
                client, (cell for cell in probe if names.get(cell) == "snow"),
                names={}, dimension="overworld", reason=reason,
            ))
        else:
            blocks.update(cache.get_blocks_batch(client, probe))
        if not extended and safe_floor(floors[0]):
            memo.prune_void_edges_near(origin)

        candidates = []
        for x, z in columns:
            # Take positive evidence before applying the blacklist, even in a preloaded checkpoint.
            has_safe_floor = has_occluded = False
            for y in ys:
                cell = (x, y, z)
                if name_at(cell) == OCCLUDED:
                    has_occluded = True
                elif is_safe_solid_floor(value(cell)):
                    has_safe_floor = True
                    break
            if has_safe_floor or has_occluded:
                if not has_safe_floor:
                    # API §3.4.1: occluded proves non-void geometry, not safe support.
                    card_hit("C-667", "仅凭遮挡实体几何剪枝虚空提示，不逐格查材质")
                memo.prune_void_edges_near((x, z))
            for dy in offsets:
                y = oy + dy
                floor = (x, y - 1, z)
                if (is_clear_space(value((x, y, z))) and is_clear_space(value((x, y + 1, z)))
                        and safe_floor(floor)):
                    if scout_trapped(state, (x, y, z)):
                        card_hit("C-378", "扇区体检避开已确认困点")
                        continue
                    tree = is_tree_support(name_at(floor))
                    candidates.append((x, y, z, tree))
                    if not tree:
                        break
        for x, y, z, tree in candidates:
            if memo.is_near_void_edge((x, z)):
                continue
            if tree:
                if canopy is None:
                    canopy = (x, y, z, extended)
                continue
            if canopy is not None:
                card_hit("C-658", "SurveyIsland 优先选择非树冠安全落点")
            if extended:
                card_hit("C-366", "SurveyIsland 扩大高度探测后找到安全站位")
            elif terrain:
                card_hit("C-667", "普通高度找到安全落点，跳过扩展区块段预取")
            return [x + 0.5, float(y), z + 0.5]

    if canopy is not None:
        x, y, z, extended = canopy
        if extended:
            card_hit("C-366", "SurveyIsland 扩大高度探测后找到安全站位")
        dest = [x + 0.5, float(y), z + 0.5]
        if deferred_canopy is None:
            return dest
        deferred_canopy.append(dest)
        return None

    if check_void and any(safe_floor(cell) for cell in floors):
        for x, z in columns:
            if not all(name_at((x, y, z)) in AIR for y in shallow):
                continue
            deeper = [name_at((x, y, z)) for _, _, heights in stages for y in heights if y < oy - 4]
            if any(name and name not in AIR for name in deeper):
                card_hit("C-366", "SurveyIsland 浅层全空但深层非空气，不记虚空")
            elif deeper and all(name in ("air", "void_air") for name in deeper) and memo.record_void_edge((x, z)):
                card_hit("C-366", "SurveyIsland 深层采样全空后标记虚空")
    return None


def _sector_direction(origin, sector_idx, total_sectors, ring_radius, anchor) -> tuple[float, float]:
    theta = 2.0 * math.pi * (sector_idx % total_sectors) / total_sectors
    ux, uz = math.cos(theta), math.sin(theta)
    if ring_radius is not None:
        ax, _, az = anchor if anchor is not None else origin
        vx, vz = ax + ring_radius * ux - origin[0], az + ring_radius * uz - origin[2]
        if (vlen := math.hypot(vx, vz)) >= 4.0:
            return vx / vlen, vz / vlen
    return ux, uz


def _pick_sector_waypoint(
    ex: Any, state: Any, origin: tuple[float, float, float], dim: str,
    sector_idx: int, total_sectors: int, radius: int,
    *, ring_radius: Optional[int] = None, anchor: Optional[tuple[float, float, float]] = None,
    direction: Optional[tuple[float, float]] = None,
    deferred_canopy: Optional[list[list[float]]] = None,
    breakout_heading: int | None = None,
) -> Optional[list[float]]:
    """沿扇区或环形目标射线探测经方块验证的干燥安全落脚路点，并避开虚空/熔岩海与悬崖边缘。"""
    waypoint_dim, dim = dim, _norm_dim(dim)
    if breakout_heading is None:
        if direction is None:
            direction = _sector_direction(origin, sector_idx, total_sectors, ring_radius, anchor)
        rays = (direction,)
    else:
        bearings = (math.radians(breakout_heading + offset) for offset in (0, 30, -30))
        rays = tuple((math.cos(bearing), math.sin(bearing)) for bearing in bearings)
    ox, oy, oz = origin
    base_y, cache, memo = math.floor(oy), voxel_cache_for(state), memo_for(state)
    raw_rtt = getattr(ex.client, "smoothed_rtt_s", 0.0)
    high_rtt = (float(raw_rtt) if isinstance(raw_rtt, (int, float)) and not isinstance(raw_rtt, bool) else 0.0) > 0.25
    full_dists = (min(radius, 48), min(radius, 40), 32, 24, 16, 8, 4)
    dists = (min(radius, 32), 16, 8) if high_rtt else full_dists
    eff = dict.fromkeys(d for d in dists if 1 <= d <= radius) or (max(1, min(radius, 4)),)
    columns = list(dict.fromkeys(
        (math.floor(ox + d * ux), math.floor(oz + d * uz)) for ux, uz in rays for d in eff
    ))
    if breakout_heading is not None:
        columns = [(x, z) for x, z in columns if forward_waypoint(rays[0], origin, (x + 0.5, oy, z + 0.5))]
    dy_list = _SHORT_HEIGHTS if high_rtt else _WAYPOINT_HEIGHTS
    check_void = not high_rtt or base_y >= 58
    if dim == "overworld":
        return _pick_overworld_waypoint(
            ex, state, origin, columns, dy_list, check_void=check_void, deferred_canopy=deferred_canopy,
        )
    origin_floors = [(math.floor(ox), base_y - k, math.floor(oz)) for k in (1, 2)]
    reason = "体检扇区非主世界落点与虚空边界"
    deep_offsets = nether_open.void_below_offsets() if _is_nether_dim(dim) else (4,)
    names = section_names(
        ex.client, (
            *origin_floors,
            *(cell for x, z in columns for dy in dy_list for cell in _stand_cells(x, base_y + dy, z, waypoint_dim)),
            *((x, base_y + dy, z) for x, z in columns for dy in range(-max(deep_offsets), 3)),
        ),
        dimension=dim, reason=reason,
    )
    batch_cells = []
    batched = has_batch_get_blocks(ex.client)
    if batched:
        batch_cells = [(x, base_y + dy + k, z) for x, z in columns for dy in dy_list for k in (-1, 0, 1)]
        batch_cells.extend(origin_floors)
        if check_void:
            batch_cells.extend((x, base_y - dy, z) for x, z in columns for dy in deep_offsets)
    read = _waypoint_reader(ex, cache, dim, names, reason=reason, batch_cells=batch_cells, allow_fallback=not batched)

    has_origin_floor = any((b := read(cell, True)) and b not in AIR for cell in origin_floors)
    gate = nether_open.door_cell(memo, (ox, oy, oz)) if _is_nether_dim(dim) else None
    if gate is not None and math.dist((ox, oy, oz), gate) > nether_open.DOOR_RANGE:
        gate = None  # 已经超出离门上界时不拦回程路点，只保留虚空边安全距
    for wx, wz in columns:
        if _is_nether_dim(dim):
            if not nether_open.destination_allowed((wx + 0.5, oy, wz + 0.5), memo, door=gate):
                continue
        elif memo.is_near_void_edge((wx, wz), dimension=dim):
            continue
        for dy in dy_list:
            if scout_trapped(state, (wx, base_y + dy, wz)):
                card_hit("C-378", "扇区体检避开已确认困点")
                continue
            if _is_nether_safe_waypoint(read, wx, base_y + dy, wz, waypoint_dim):
                return [wx + 0.5, float(base_y + dy), wz + 0.5]
        if has_origin_floor:
            if dim == "the_nether":
                down_col = [read((wx, base_y - k, wz), False) for k in deep_offsets]
                if all(down_col) and all(b in AIR for b in down_col):
                    # 脚下连续空气到深处（含 y<0 的虚空层）才是下界岛边界；岩浆海由落脚点邻格检查排除。
                    memo.record_void_edge((wx, wz), dimension=dim)
            else:
                col = [read((wx, base_y + dy, wz), True) for dy in range(-4, 3)]
                if all(col) and all(b in AIR for b in col):
                    memo.record_void_edge((wx, wz), dimension=dim)
    return None

def _pick_approach_dest(ex: Any, state: Any, target_cell: tuple[int, int, int], dim: str) -> list[float]:
    tx, ty, tz = target_cell
    cache = voxel_cache_for(state)
    cands = [(tx, ty + 1, tz)] + [(tx + dx, ty + dy, tz + dz) for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)) for dy in (0, 1, -1)]
    cells = [(cx, cy + k, cz) for cx, cy, cz in cands for k in (-1, 0, 1)]
    reason = "结构指纹接近落脚位"
    names = section_names(ex.client, cells, dimension=dim, reason=reason)
    read = _waypoint_reader(ex, cache, dim, names, reason=reason,
                            batch_cells=cells if has_batch_get_blocks(ex.client) else ())

    for cx, cy, cz in cands:
        if _is_standable_dry(read, cx, cy, cz):
            return [cx + 0.5, float(cy), cz + 0.5]
    return [tx + 0.5, float(ty + 1), tz + 0.5]

def _sample_site(ex: Any, state: Any, memo: Any, st: Mapping[str, Any], dim: str, sector_idx: int, scan_r: int) -> tuple[str, set[str], int]:
    if st.get("pos"):
        memo.mark_grid_visited(st["pos"], dimension=dim)
    memo.record_biome(st.get("biome", ""), pos=st.get("pos"), dimension=dim, observed_at=state.status_at)
    _, tags, ingested = _sweep_blocks(ex, state, radius=scan_r, limit=64, landmark_meta={"sector": sector_idx})
    return bare(st.get("biome", "")).strip().lower(), set(tags) | _sweep_entities(ex, state, dim), ingested


_ACTIVE_THREAT_INTENTS = frozenset({"flee", "douse", "escape_lava", "lava", "surface", "void_risk"})


def _has_active_threat(state: Any, st: Mapping[str, Any]) -> bool:
    """检查是否存在紧急逃生类安全意图或近身敌怪（防体检长扫方块 2~3s 期间被苦力怕近身引爆；不因无怪残血 heal 误判振荡）。"""
    intent_raw = getattr(state, "safety_intent", None)
    if isinstance(intent_raw, Mapping):
        kind = str(intent_raw.get("kind") or intent_raw.get("intent") or "").strip().lower()
        if kind in _ACTIVE_THREAT_INTENTS:
            return True
    elif isinstance(intent_raw, str) and intent_raw.strip().lower() in _ACTIVE_THREAT_INTENTS:
        return True
    if st.get("in_lava") or st.get("on_fire") or st.get("submerged"):
        return True
    nh = st.get("nearest_hostile")
    if isinstance(nh, Mapping) and nh:
        hname = bare(nh.get("name", "")).strip().lower()
        raw_d = nh.get("dist")
        if isinstance(raw_d, (int, float)) and not isinstance(raw_d, bool) and math.isfinite(float(raw_d)):
            d = float(raw_d)
            if (hname == "creeper" and d < 7.0) or d < 5.5:
                return True
    return False


def _nether_tunnel_step(
    ex, state, origin, direction, max_steps=6, *, on_step: Callable[[dict], None] | None = None,
) -> Generator[dict, None, bool]:
    """开一段有承重的水平短巷，在每个已确认的脚格复扫；不封堵洞口或拾取掉落。"""
    st = state.st
    if not _is_nether_dim(st.get("dimension")) or not _on_ground(st) or _has_active_threat(state, st):
        return False
    scope, epoch = state.world_scope(), ex._preempt_epoch
    state.refresh_inventory(ex.client)
    if not any(state.count(pick) for pick in _NETHER_TUNNEL_PICKS):
        return False
    ux, uz = direction
    dx, dz = ((1 if ux >= 0 else -1), 0) if abs(ux) >= abs(uz) else (0, (1 if uz >= 0 else -1))
    here = block_cell(origin)
    moved = cut_wall = marked = False

    def require_stance(status, expected):
        if (state.world_scope() != scope or ex._preempt_epoch != epoch or not _on_ground(status)
                or _has_active_threat(state, status) or block_cell(feet_pos(status)) != expected):
            raise Replan("下界穿壁时站位变化或出现威胁，停止开凿")

    for _ in range(min(max_steps, 6)):
        require_stance(state.st, here)
        x, y, z = landing = (here[0] + dx, here[1], here[2] + dz)
        cuts = ((x, y + 1, z), landing)
        floors = ((here[0], y - 1, here[2]), (x, y - 1, z))
        envelope = tuple((x + sx, y + dy, z + sz)
                         for sx, sz in ((0, 0), *_CARDINALS) for dy in (-1, 0, 1, 2))

        def inspect():
            blocks = mining_blocks(ex, envelope, max_age_s=MINING_PROBE_MAX_AGE_S)
            for cell in envelope:
                block = blocks.get(cell)
                name = bare((block or {}).get("name"))
                if name in ("", OCCLUDED) or matches_fluid(block, _NETHER_TUNNEL_HAZARDS):
                    return None
            if any(bare(blocks[cell]["name"]) not in _NETHER_TUNNEL_SUPPORT for cell in floors):
                return None
            if any(bare(blocks[cell]["name"]) not in _NETHER_TUNNEL_CLEARABLE
                   or (bare(blocks[cell]["name"]) not in AIR and is_protected_cell(cell))
                   for cell in cuts):
                return None
            return blocks

        blocks = inspect()
        if blocks is None or not safe_horizontal_cell(
            ex, landing, solid=_NETHER_TUNNEL_SUPPORT, require_observed=True, snapshot=blocks,
        ):
            break
        open_cell = all(bare(blocks[cell]["name"]) in AIR for cell in cuts)

        def before_action(status, cut):
            nonlocal marked
            require_stance(status, here)
            checked = inspect()
            if checked is None:
                raise MineStepUnsafe("cut" if cut is not None else "move", "下界短巷安全包络变化")
            if cut is not None:
                # The portal interior does not obstruct the ray; the frame remains solid.
                in_portal = bare(checked[(here[0], y + 1, here[2])]["name"]) == "nether_portal"
                if (bare(checked[cut]["name"]) not in _NETHER_TUNNEL_ROCK
                        or not can_reach_block(ex, status, cut, cache=checked, reject_waterlogged=True,
                                               passable=_NETHER_PORTAL_SIGHT if in_portal else AIR)):
                    raise MineStepUnsafe("cut", "下界短巷切点岩性或视线变化")
                if in_portal:
                    card_hit("C-671", "从传送门内部确认挖掘视线，凿开相邻下界岩壁")
            elif any(bare(checked[cell]["name"]) not in AIR for cell in cuts):
                raise MineStepUnsafe("move", "下界短巷移动前净空变化")
            require_stance(state.st, here)
            if not marked:
                card_hit("C-671", "常规扇区路径受阻后沿安全下界短巷推进")
                marked = True
            if cut is not None and allowed_picks == _NETHER_TUNNEL_SOFT_PICKS and state.count("diamond_pickaxe"):
                card_hit("C-1636", "下界短巷用石、铜或铁镐保留钻镐耐久")

        allowed_picks = (_NETHER_TUNNEL_SOFT_PICKS if any(state.count(p) for p in _NETHER_TUNNEL_SOFT_PICKS)
                         else _NETHER_TUNNEL_PICKS)
        try:
            yield from horizontal_step(ex, state, landing, allowed_picks=allowed_picks,
                                       solid=_NETHER_TUNNEL_SUPPORT, avoid_caves=False,
                                       plug_caves=False, before_action=before_action)
        except (MineStepUnsafe, MiningToolUnavailable):
            break
        except Replan as exc:
            if failure(exc)[0] not in _SURVEY_ROUTE_FAILURES:
                raise
            break
        require_stance(state.st, landing)
        moved = True
        if on_step is not None:
            on_step(state.st)
        if cut_wall and open_cell:
            break
        cut_wall |= not open_cell
        here = landing
    return moved


def survey_sector(
    ex: Any, state: Any, *, sector_idx: int = 0, total_sectors: int = 4, radius: int = 48,
    ring_radius: Optional[int] = None, anchor: Optional[tuple[float, float, float]] = None,
    prefer_radar: bool = False,
) -> Generator[dict, None, dict]:
    """L2 扇区体检原语：高频扫方块/实体、登记网格/群系/地标、避险推进并复扫。"""
    if isinstance(total_sectors, bool) or int(total_sectors) < 1: raise ValueError(f"total_sectors 必须 >= 1；收到 {total_sectors!r}")
    if isinstance(sector_idx, bool) or int(sector_idx) < 0: raise ValueError(f"sector_idx 必须 >= 0；收到 {sector_idx!r}")
    sector_idx, total_sectors, eff_r = int(sector_idx), int(total_sectors), max(1, min(int(radius), 64))
    st, dim = _require_ready_dim(ex, state)
    memo, scan_r = memo_for(state), 64 if eff_r >= 48 else eff_r
    cur_biome, discovered_tags, total_ingested = _sample_site(ex, state, memo, st, dim, sector_idx, scan_r)

    def sample_arrival(status):
        nonlocal cur_biome, total_ingested
        post_biome, tags, ingested = _sample_site(ex, state, memo, status, dim, sector_idx, scan_r)
        cur_biome = post_biome or cur_biome
        discovered_tags.update(tags)
        total_ingested += ingested

    origin = feet_pos(st)
    wp = None
    wp_dim = st.get("dimension") or dim
    tunnel_scope = (state.world_scope(), ex._preempt_epoch) if _is_nether_dim(wp_dim) else None
    direction = None
    deferred_canopy = None
    radar_canopy = False
    breakout = memo.get_scout_breakout(dimension=dim) if dim == "overworld" else None
    heading = breakout.heading if breakout is not None else None
    if heading is not None:
        if not _has_active_threat(state, st):
            wp = _pick_sector_waypoint(
                ex, state, origin, wp_dim, sector_idx, total_sectors, eff_r, breakout_heading=heading,
            )
            if wp is not None:
                card_hit("C-959", "无木突围期间体检选中顺向安全落点")
    elif prefer_radar and not _has_active_threat(state, st):
        hint = memo.query_unvisited_radar_direction(origin, dimension=dim)
        if hint is not None:
            dx = hint.pos[0] + 0.5 - origin[0]
            dz = hint.pos[2] + 0.5 - origin[2]
            hop_radius = max(1, min(eff_r, round(math.hypot(dx, dz))))
            deferred_canopy = [] if dim == "overworld" else None
            wp = _pick_sector_waypoint(
                ex, state, origin, wp_dim, sector_idx, total_sectors, hop_radius,
                direction=hint.direction, deferred_canopy=deferred_canopy,
            )
            radar_canopy = bool(deferred_canopy)
            if wp is not None:
                direction = hint.direction
                card_hit("C-259", "SurveyIsland 选中雷达方向的安全落点")
    if wp is None and heading is None:
        # A blocked forward cone is not permission to undo the breakout.
        wp = _pick_sector_waypoint(
            ex, state, origin, wp_dim, sector_idx, total_sectors, eff_r,
            ring_radius=ring_radius, anchor=anchor, deferred_canopy=deferred_canopy,
        )
        if wp is None and deferred_canopy:
            wp = deferred_canopy[0]
            if radar_canopy:
                card_hit("C-259", "SurveyIsland 选中雷达方向的安全落点")
        elif wp is not None and radar_canopy:
            card_hit("C-658", "SurveyIsland 雷达方向只有树冠，改走扇区的非树冠安全落点")
    moved = (yield from _move_step(
        ex, wp, sector=sector_idx, avoid_recent_stalls=True, route_failure_only=tunnel_scope is not None,
    )) if wp is not None else False
    if moved:
        st2 = state.refresh_status(ex.client, max_age_s=0)
        dim = _norm_dim(st2.get("dimension") or dim)
        if _has_active_threat(state, st2):
            return {"sector": sector_idx, "dimension": dim, "moved": moved, "biome": cur_biome, "landmarks": sorted(discovered_tags), "ingested": total_ingested, "aborted_threat": True}
        sample_arrival(st2)
    elif tunnel_scope is not None:
        st2 = state.refresh_status(ex.client, max_age_s=0)
        if (state.world_scope(), ex._preempt_epoch) == tunnel_scope and _on_ground(st2):
            origin = feet_pos(st2)
            if direction is None:
                direction = _sector_direction(origin, sector_idx, total_sectors, ring_radius, anchor)
            moved = yield from _nether_tunnel_step(ex, state, origin, direction, on_step=sample_arrival)
    memo.mark_sector_done(sector_idx, dimension=dim)
    return {"sector": sector_idx, "dimension": dim, "moved": moved, "biome": cur_biome, "landmarks": sorted(discovered_tags), "ingested": total_ingested}


@register
class SurveyIsland(Skill):
    name, description, goal, verified = "survey_island", "分扇区岛体检并登记结构与群系指纹", "survey:{dimension}", "live"
    require_relocation = False  # Internal dispatch mode; ordinary surveys may complete by scanning.
    params = {
        "dimension": Param(str, "体检维度", default="overworld", choices=("overworld", "the_nether", "the_end")),
        "sectors": Param(int, "扇区数", default=4, min=1, max=8),
        "radius": Param(int, "扫描半径", default=48, min=16, max=64),
    }

    def __init__(self, *, minimum_distance: int = 0, retry_sector: int | None = None, **args: Any) -> None:
        super().__init__(**args)
        self.minimum_distance = minimum_distance  # Internal food-recovery dispatch, not a model argument.
        self.retry_sector = retry_sector  # Local food recovery, independent of the global map cursor.
        self.on_relocation_result: Callable[[int | None], None] | None = None
        self._completed_batch: bool = False

    @classmethod
    def blocked(cls, state) -> str:
        reason = _blocked_check(state, "世界尚未就绪，等待区块加载后体检", "起步空包且尚无地标，先完成基础采集工具后再进行扇区体检")
        if reason:
            return reason
        st = state.st or {}
        if memo_for(state).is_survey_spiral_blocked(st.get("pos"), dimension=_norm_dim(st.get("dimension")), prune=False):
            return "扇区外扩在此处受阻，脱困或冷却到期后再体检"
        return ""

    def can_start(self, state) -> bool:
        if self._completed_batch or self.blocked(state): return False
        dim = _norm_dim(self.args["dimension"])
        if _norm_dim((state.st or {}).get("dimension")) != dim: return False
        memo = memo_for(state)
        if self.retry_sector is not None:
            return True
        if memo.is_island_survey_exhausted(dimension=dim):
            return False
        if any(i not in memo.done_sectors(dimension=dim) for i in range(self.args["sectors"])): return True
        cur = memo.get_spiral_cursor(dimension=dim)
        return cur["ring"] < len(SPIRAL_RING_RADII) - 1 or cur["sector"] < 8

    @staticmethod
    def _relocated(state, start, scope, distance: int) -> bool:
        st = state.st
        if not _on_ground(st) or state.world_scope() != scope:
            return False
        x, _, z = feet_pos(st)
        return math.hypot(x - start[0], z - start[2]) >= distance

    def run(self, ex, state):
        st, dim = _require_ready_dim(ex, state, self.args["dimension"])
        distance = self.minimum_distance or (2 if self.require_relocation else 0)
        if self.minimum_distance and (not _on_ground(st) or _has_active_threat(state, st)):
            raise Replan("寻粮外迁需干地落脚且无近身威胁")
        if distance:
            start, scope = feet_pos(st), state.world_scope()
        sectors, radius, memo = self.args["sectors"], self.args["radius"], memo_for(state)
        if self.minimum_distance:
            anchor = start  # Seek new terrain from here rather than pointing back toward spawn.
        else:
            spawn = memo.get_spawn(dimension=dim)
            anchor = (float(spawn[0]), float(spawn[1]), float(spawn[2])) if spawn is not None else feet_pos(st)
        if self.retry_sector is not None:
            # Food recovery needs a safe landing, independently of global map coverage.
            card_hit("C-1055", "扇区外迁未走满后换向再派")
            for offset in range(sectors):
                idx = (self.retry_sector + offset) % 8
                res = yield from survey_sector(
                    ex, state, sector_idx=idx, total_sectors=8, radius=radius, ring_radius=radius, anchor=anchor,
                )
                if isinstance(res, Mapping) and res.get("aborted_threat"):
                    raise Replan("扇区体检期间出现近身威胁或安全意图，立即让位脱险")
                if self._relocated(state, start, scope, distance):
                    break
            next_sector = (idx + 1) % 8
        elif missing := [i for i in range(sectors) if i not in memo.done_sectors(dimension=dim)]:
            for offset, idx in enumerate(missing):
                res = yield from survey_sector(
                    ex, state, sector_idx=idx, total_sectors=sectors, radius=radius,
                    ring_radius=radius, anchor=anchor, prefer_radar=offset == 0,
                )
                if isinstance(res, Mapping) and res.get("aborted_threat"):
                    raise Replan("扇区体检期间出现近身威胁或安全意图，立即让位脱险")
                if distance and self._relocated(state, start, scope, distance):
                    break
            next_sector = ((idx * 8 // sectors) + 1) % 8
            if memo.get_spiral_cursor(dimension=dim)["ring"] == 0 and all(i in memo.done_sectors(dimension=dim) for i in range(sectors)):
                memo.advance_spiral_cursor(dimension=dim, sectors_per_ring=1)
        else:
            cur = memo.get_spiral_cursor(dimension=dim)
            any_progress = False
            for offset in range(sectors):
                # 首次获得移动或地标进展前只预览，失败整批不会空耗扇区或环数。
                if offset and not any_progress:
                    cur = memo.get_spiral_cursor(dimension=dim, sectors_ahead=offset)
                idx = cur["sector"]
                res = yield from survey_sector(
                    ex, state, sector_idx=idx, total_sectors=8, radius=radius,
                    ring_radius=cur["radius"], anchor=anchor, prefer_radar=offset == 0,
                )
                if isinstance(res, Mapping) and res.get("aborted_threat"):
                    raise Replan("扇区体检期间出现近身威胁或安全意图，立即让位脱险")
                if not any_progress:
                    if not isinstance(res, Mapping) or not (res.get("moved") or res.get("landmarks")):
                        continue
                    memo.clear_survey_spiral_block(dimension=dim)
                cur = memo.advance_spiral_cursor(dimension=dim, steps=1 if any_progress else offset + 1)
                any_progress = True
                if distance and self._relocated(state, start, scope, distance):
                    break
            if not any_progress:
                latest = state.st or st
                try:
                    blocked_at = feet_pos(latest if _norm_dim(latest.get("dimension")) == dim else st)
                except Replan:
                    blocked_at = feet_pos(st)
                if memo.record_survey_spiral_block(blocked_at, dimension=dim):
                    # 整批失败时 cur 可能只指向预览扇区；只跳过已提交的起始游标。
                    memo.advance_spiral_cursor(dimension=dim)
                    card_hit("C-306", "同一螺旋游标连续两次受阻，跳过起始扇区")
                raise EnvBlocked(
                    "扇区外扩全部移动受阻（疑似困在封闭地形），优先脱困后再体检",
                    missing_predicate="reachable_survey_waypoint",
                    searched_volume=f"{dim} 外扩 {sectors} 个扇区（配置半径 {radius} 格）",
                    wake_on="survey_spiral_ready",
                )
            next_sector = (idx + 1) % 8
        if distance:
            state.refresh_status(ex.client, max_age_s=0)
            if not self._relocated(state, start, scope, distance):
                if not self.minimum_distance:
                    card_hit("C-630", "扇区换向未确认干地水平位移，不能记为外迁完成")
                elif self.on_relocation_result is not None and state.world_scope() == scope:
                    self.on_relocation_result(next_sector)
                raise Replan(f"扇区外迁未完成：未确认干地水平位移至少 {distance} 格")
            if self.minimum_distance:
                if self.on_relocation_result is not None:
                    self.on_relocation_result(None)
                card_hit("C-931", "扇区寻粮已确认同维度干地水平位移至少 32 格")
        self._completed_batch = True

    def verify_done(self, state, before_counts=None) -> str:
        if self._completed_batch: return ""
        dim = _norm_dim(self.args["dimension"])
        missing = [i for i in range(self.args["sectors"]) if i not in memo_for(state).done_sectors(dimension=dim)]
        return "" if not missing else f"{dim} 尚有未完成体检的扇区: {missing}"


@register
class DiscoverStructure(Skill):
    name, description, goal, verified = "discover_structure", "按指纹或群系探索并进入目标结构/下界群系", "discover:{structure}", "live"
    params = {"structure": Param(str, "目标结构或群系任务", default="stronghold", choices=("stronghold", "nether_fortress", "bastion_remnant", "trial_chambers", "nether_biomes")), "radius": Param(int, "探索半径", default=48, min=16, max=64)}

    def __init__(self, **args: Any) -> None:
        super().__init__(**args)
        self._done, self._before_biomes = False, set()

    @classmethod
    def blocked(cls, state) -> str:
        return _blocked_check(state, "世界尚未就绪，无法探索结构或群系", "起步空包且尚无结构地标，先准备基础工具后再探索结构", allowed_dims=("overworld", "the_nether"))

    def can_start(self, state) -> bool:
        return not self.blocked(state) and _norm_dim((state.st or {}).get("dimension")) == _REQUIRED_DIM[self.args["structure"]]

    def _collect_targets(self, ex: Any, state: Any, structure: str, dim: str, radius: int) -> list[tuple[int, int, int]]:
        fp_blocks = STRONGHOLD_SCAN_BLOCKS if structure == "stronghold" else STRUCTURE_FINGERPRINTS.get(structure, ())
        hits, _, _ = _sweep_blocks(ex, state, types=fp_blocks or None, radius=radius, limit=64)
        anchors = memo_for(state).landmarks(structure, dimension=dim)
        cells: dict[tuple[int, int, int], None] = dict.fromkeys(anchors)
        fp_set = set(fp_blocks)
        for hit in hits:
            if bare(hit.get("name")).strip().lower() in fp_set and hit.get("pos") is not None:
                try: cells[block_cell(hit["pos"])] = None
                except Replan: continue
        if structure in BURIED_FINGERPRINTS:
            # Use the same coalesced anchors as planning; raw fingerprints can bypass their cooldown.
            if len(cells) > len(anchors):
                card_hit("C-674", f"{structure} 跳过不在台账中的原始指纹坐标")
            return anchors
        return list(cells)

    def _triangulate_stronghold(self, ex: Any, state: Any, dim: str, radius: int) -> Generator[dict, None, list[tuple[int, int, int]]]:
        """持 >=2 颗末影之眼且尚无要塞坐标时：双点投掷测向 -> resolve_eye_bearings -> 沿交点推进扫描。"""
        memo = memo_for(state)
        state.refresh_inventory(ex.client)
        if state.count("ender_eye") < 2 or not callable(getattr(ex, "use_item", None)):
            return []
        st1 = state.refresh_status(ex.client, max_age_s=0)
        o1 = feet_pos(st1)
        rcpt1 = ex.use_item("ender_eye")
        yield rec("use_item", rcpt1, item="ender_eye", throw=1, structure="stronghold")
        if cands := self._collect_targets(ex, state, "stronghold", dim, radius):
            return cands
        yaw1 = _extract_eye_bearing(o1, rcpt1)
        if yaw1 is None:
            return []
        dx1, dz1 = -math.sin(math.radians(yaw1)), math.cos(math.radians(yaw1))
        wp_lat = (
            _pick_ray_waypoint(ex, state, o1, dim, -dz1, dx1, (32, 28, 24, 20, 16), angle_offsets_deg=(0.0, 15.0, -15.0))
            or _pick_ray_waypoint(ex, state, o1, dim, dz1, -dx1, (32, 28, 24, 20, 16), angle_offsets_deg=(0.0, 15.0, -15.0))
        )
        if wp_lat is None or not (yield from _move_step(ex, wp_lat, purpose="ender_eye_baseline", structure="stronghold")):
            return []
        st2 = state.refresh_status(ex.client, max_age_s=0)
        o2 = feet_pos(st2)
        if cands := self._collect_targets(ex, state, "stronghold", dim, radius):
            return cands
        if math.hypot(o2[0] - o1[0], o2[2] - o1[2]) < 8.0:
            return []
        state.refresh_inventory(ex.client)
        if state.count("ender_eye") < 1:
            return []
        rcpt2 = ex.use_item("ender_eye")
        yield rec("use_item", rcpt2, item="ender_eye", throw=2, structure="stronghold")
        yaw2 = _extract_eye_bearing(o2, rcpt2)
        if yaw2 is None:
            return []
        hit = resolve_eye_bearings((o1[0], o1[2], yaw1), (o2[0], o2[2], yaw2))
        if hit is None:
            return []
        ix, iz = hit
        for _ in range(8):
            st_cur = state.refresh_status(ex.client, max_age_s=0)
            cur = feet_pos(st_cur)
            memo.mark_grid_visited(cur, dimension=dim)
            memo.record_biome(st_cur.get("biome", ""), pos=cur, dimension=dim, observed_at=state.status_at)
            if cands := self._collect_targets(ex, state, "stronghold", dim, radius):
                return cands
            rem = math.hypot(ix - cur[0], iz - cur[2])
            if rem <= 4.0:
                break
            ux, uz = (ix - cur[0]) / rem, (iz - cur[2]) / rem
            step_max = min(int(math.ceil(rem)), min(radius, 48))
            dists = list(dict.fromkeys(d for d in (step_max, min(step_max, 40), 32, 24, 16, 8, 4) if 1 <= d <= step_max)) or [max(1, step_max)]
            wp = _pick_ray_waypoint(ex, state, cur, dim, ux, uz, dists, angle_offsets_deg=(0.0, 20.0, -20.0, 40.0, -40.0))
            if wp is None or not (yield from _move_step(ex, wp, purpose="ender_eye_approach", structure="stronghold")):
                break
        return self._collect_targets(ex, state, "stronghold", dim, radius)

    def run(self, ex, state):
        structure, radius = self.args["structure"], self.args["radius"]
        st, cur_dim = _require_ready_dim(ex, state, _REQUIRED_DIM[structure])
        memo = memo_for(state)
        anchor = _spiral_anchor(memo, st, cur_dim)
        if structure == "nether_biomes":
            memo.record_biome(st.get("biome", ""), pos=st.get("pos"), dimension=cur_dim, observed_at=state.status_at)
            self._before_biomes = memo.biomes(dimension=cur_dim) & NETHER_BIOMES
            if self._before_biomes >= NETHER_BIOMES:
                self._done = True; return
            for _ in range(4):
                cur_cursor = memo.get_spiral_cursor(dimension=cur_dim)
                sec, ring_r = cur_cursor["sector"], cur_cursor["radius"]
                theta = 2.0 * math.pi * (sec % 8) / 8
                tx, tz = anchor[0] + ring_r * math.cos(theta), anchor[2] + ring_r * math.sin(theta)
                max_hops = 1 if ring_r <= radius else min(3, math.ceil(ring_r / max(1, radius)))
                for _hop in range(max_hops):
                    res = yield from survey_sector(ex, state, sector_idx=sec, total_sectors=8, radius=radius, ring_radius=ring_r, anchor=anchor)
                    cur_biomes = memo.biomes(dimension=cur_dim) & NETHER_BIOMES
                    if (cur_biomes - self._before_biomes) or cur_biomes >= NETHER_BIOMES:
                        memo.advance_spiral_cursor(dimension=cur_dim, sectors_per_ring=8)
                        self._done = True; return
                    if not res.get("moved"):
                        break
                    pos_now = feet_pos(state.st or st)
                    if math.hypot(tx - pos_now[0], tz - pos_now[2]) <= max(16.0, radius * 0.6):
                        break
                memo.advance_spiral_cursor(dimension=cur_dim, sectors_per_ring=8)
            raise EnvBlocked("扫描周边螺旋扇区未发现新下界群系", missing_predicate="nether_biomes:new", searched_volume=f"4 螺旋扇区半径 {radius} 格", wake_on="chunk_moved")
        candidates = self._collect_targets(ex, state, structure, cur_dim, radius)
        if structure == "stronghold" and not candidates and not memo.has_landmark("stronghold", dimension=cur_dim):
            candidates = yield from self._triangulate_stronghold(ex, state, cur_dim, radius)
        for _ in range(4):
            if candidates: break
            cur_cursor = memo.get_spiral_cursor(dimension=cur_dim)
            yield from survey_sector(ex, state, sector_idx=cur_cursor["sector"], total_sectors=8, radius=radius, ring_radius=cur_cursor["radius"], anchor=anchor)
            memo.advance_spiral_cursor(dimension=cur_dim, sectors_per_ring=8)
            candidates = self._collect_targets(ex, state, structure, cur_dim, radius)
        if not candidates: raise EnvBlocked(f"周边扇区未发现 {structure} 结构指纹", missing_predicate=f"structure:{structure}", searched_volume=f"4 扇区半径 {radius} 格", wake_on="chunk_moved")
        st = state.refresh_status(ex.client, max_age_s=0)
        available = available_landmark_anchors(memo, candidates, dimension=cur_dim)
        tried_blocked_route = False
        retry_after = None
        for target_cell in sorted(available, key=lambda cell: eye_to_block_dist(st, cell)):
            if structure in BURIED_FINGERPRINTS and (
                remaining := buried_access_retry_remaining(state, cur_dim, structure, target_cell)
            ) > 0:
                card_hit("C-1300", f"{structure} 跳过仍在地下入口退避期的锚点 {target_cell}")
                retry_after = remaining if retry_after is None else min(retry_after, remaining)
                continue
            if tried_blocked_route:
                card_hit("C-414", f"结构探索改试 {structure} 备选锚点")
            try:
                entered = yield from approach_buried_structure(ex, state, st, structure, target_cell, excavate=True)
                if entered is None and eye_to_block_dist(st, target_cell) > 3.5:
                    approach = block_cell(_pick_approach_dest(ex, state, target_cell, cur_dim))
                    yield from walk_or_excavate_landmark(ex, state, st, target_cell, label=structure, rng=2,
                                                         approach=approach, dig_kind=structure)
            except LandmarkRouteBlocked:
                st = state.st
                tried_blocked_route = True
                continue
            st2 = state.st
            memo.record_biome(st2.get("biome", ""), pos=st2.get("pos"), dimension=cur_dim, observed_at=state.status_at)
            memo.record_landmark(structure, target_cell, dimension=cur_dim, meta={"visited": True})
            self._done = True
            return
        if retry_after is not None:
            raise blocked_access(structure, "地下结构候选入口仍在冷却", route_failed=False, delay=retry_after)
        raise LandmarkRouteBlocked(structure)

    def verify_done(self, state, before_counts=None) -> str:
        structure, memo = self.args["structure"], memo_for(state)
        if structure == "nether_biomes":
            cur = memo.biomes(dimension="the_nether") & NETHER_BIOMES
            return "" if (cur >= NETHER_BIOMES or (self._done and len(cur) > len(self._before_biomes))) else "尚未在下界发现新的下界群系"
        req_dim = _REQUIRED_DIM[structure]
        if not memo.has_landmark(structure, dimension=req_dim): return f"尚未记录 {structure} 结构地标"
        if self._done: return ""
        if structure in BURIED_FINGERPRINTS:
            return f"尚未确认进入 {structure}"
        try:
            if any(eye_to_block_dist(_state_dict(state), cell) <= 16.0 for cell in memo.landmarks(structure, dimension=req_dim)): return ""
        except Replan:
            pass
        return f"尚未进入 {structure} 结构 16 格范围内"


__all__ = ["NETHER_BIOMES", "resolve_eye_bearings", "survey_sector", "SurveyIsland", "DiscoverStructure"]
