"""Bounded Nether stairs and strip mining using only observed block geometry."""
from __future__ import annotations

from itertools import chain
from math import dist
from time import monotonic, sleep

from ..cardhit import card_hit
from ..runtime import EnvBlocked, Replan
from .base import failure, rec
from .items import AIR, bare, stack_remaining_durability
from .mine_return import record_mine_trail, recorded_mine_waypoints
from .mining_terrain import MINING_PROBE_MAX_AGE_S, mining_names
from .nether_site import PORTAL
from .observations import refresh_inventory
from .ore_ledger import DIAMOND_OR_BETTER_PICK_ORDER, ore_category, record_ore_observations
from .sightline import block_cell, can_reach_block, eye_to_block_dist, foot_center
from .voxel_cache import track_local_mutation
from .world_memo import memo_for

Cell = tuple[int, int, int]
_DEBRIS = "ancient_debris"
_BYPRODUCTS = ("nether_gold_ore", "nether_quartz_ore")
_TARGET_Y = 15
_TUNNEL_STEPS = 40
_SCAN_EVERY = 3
_SCAN_RADIUS = 6
MIN_DEBRIS_HP = 10
_AIR = AIR - {"void_air"}
_FLUID = frozenset({"lava", "flowing_lava", "water", "flowing_water", "bubble_column"})
_HAZARDS = _FLUID | {"", "unknown", "void_air", "fire", "soul_fire", "powder_snow"}
_FALLING = frozenset({"gravel", "sand", "red_sand", "suspicious_gravel", "suspicious_sand"})
_FORTRESS_ROCK = frozenset({"nether_bricks", "cracked_nether_bricks"})
_CUTTABLE = frozenset({"netherrack", "basalt", "smooth_basalt", "blackstone", "soul_soil", "soul_sand",
                       "crimson_nylium", "warped_nylium", "cobblestone", "stone", _DEBRIS, *_BYPRODUCTS}) | _FORTRESS_ROCK
_SUPPORT = _CUTTABLE | {
    "bedrock", "obsidian", "crying_obsidian", "polished_blackstone", "glowstone",
}
_CUT_GEOMETRY = _AIR | _CUTTABLE | {"occluded", "gravel"}
_FLOOR_GEOMETRY = _SUPPORT | {"occluded"}
_FACES = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))
_DIRECTIONS = ((1, 0), (0, 1), (-1, 0), (0, -1))
_STOP_ON = ("hurt", "death")
_LOCAL_CUT_ERRORS = frozenset({"protected_region", "dig_unconfirmed", "out_of_reach"})
_SOFT_ROCK = frozenset({
    "netherrack", "crimson_nylium", "warped_nylium", "soul_soil", "nether_quartz_ore", "cobblestone", "stone",
}) | _FORTRESS_ROCK
_SOFT_PICKS = ("stone_pickaxe", "copper_pickaxe", "iron_pickaxe")


def _tread(pos) -> Cell:
    x, y, z = block_cell(pos)
    # Soul sand's collision surface is one eighth of a block below the nominal tread.
    return (x, y + 1, z) if pos[1] - y == 0.875 else (x, y, z)


def _above(cell: Cell, dy: int) -> Cell:
    x, y, z = cell
    return x, y + dy, z


def _faces(cell: Cell):
    x, y, z = cell
    return ((x + dx, y + dy, z + dz) for dx, dy, dz in _FACES)


def _durable_pick(inventory: dict, order: tuple[str, ...]) -> str | None:
    held = inventory.get("held") or {}
    held_name = bare(held.get("name"))
    for pick in order:
        # A named /dig keeps the currently held instance if its name matches (§4.2).
        stacks = (held,) if pick == held_name else inventory.get("items") or ()
        if any(bare(stack.get("name")) == pick and (stack_remaining_durability(stack) or 0) > 1 for stack in stacks):
            return pick
    return None

def debris_pick(inventory: dict) -> str | None:
    return _durable_pick(inventory, DIAMOND_OR_BETTER_PICK_ORDER)



class _Excavation:
    def __init__(self, ex, state, path: list[Cell], *, count: int = 0, min_hp: int = MIN_DEBRIS_HP):
        self.ex, self.state, self.count, self.min_hp = ex, state, count, min_hp
        self.scope, self.epoch = state.world_scope(), ex._preempt_epoch
        self.path = path

    def _status(self, expected: Cell | None = None) -> dict:
        st = self.state.refresh_status(self.ex.client, max_age_s=0)
        if (self.state.world_scope() != self.scope or self.ex._preempt_epoch != self.epoch
                or not st.get("ready") or st.get("alive") is False or self.state.hp < self.min_hp
                or self.state.in_safe_mode or (self.state.safety_intent or {}).get("severity") == "urgent"
                or any(st.get(key) for key in ("on_fire", "in_lava", "in_water", "submerged", "in_vehicle"))):
            raise Replan("下界采掘环境、生命值或避险状态变化")
        if not st.get("pos") or (expected is not None and
                                (st.get("on_ground") is not True or _tread(st["pos"]) != expected)):
            raise Replan("下界采掘未确认干燥落脚点")
        return st

    def _names(self, cells):
        # The mask supplies opaque geometry only, never a dig target or ore identity (§3.4.1).
        return mining_names(self.ex, cells, state=self.state, opaque=True, max_age_s=MINING_PROBE_MAX_AGE_S)

    def _reveal(self, names, cell: Cell):
        # A cut can expose a previously masked face, even on a legacy cached reader.
        if names.get(cell) == "occluded" and any(names.get(face) in _AIR for face in _faces(cell)):
            names.update(mining_names(self.ex, (cell,), state=self.state, force=True, opaque=True))

    def _pick(self) -> str:
        if pick := debris_pick(self.state.refresh_inventory(self.ex.client)):
            return pick
        raise Replan("钻石镐或下界合金镐耐久不足，停止开凿")

    def _soft_pick(self, name: str) -> str:
        if name in _SOFT_ROCK:
            if pick := _durable_pick(self.state.refresh_inventory(self.ex.client), _SOFT_PICKS):
                return pick
        return self._pick()

    def _dry(self, names, cells) -> bool:
        dry = True
        for cell in cells:
            name = names.get(cell, "")
            if name in _FLUID:
                card_hit("C-607", "前瞻发现流体，拒绝切削或落脚")
                return False
            dry &= name not in _HAZARDS
        return dry

    def _dig(self, cell: Cell, name: str, st: dict, *, collect: bool = False):
        if not can_reach_block(self.ex, st, cell, passable=_AIR, reject_waterlogged=True):
            return False
        pick = self._soft_pick(name)
        category = ore_category(name)
        if category:
            record_ore_observations(self.state, ({"name": name, "pos": cell},))
        try:
            with track_local_mutation(self.ex, self.state, cell, dimension=self.scope[0]):
                receipt = self.ex.dig(cell, tool=pick, collect=collect, retries=0, stop_on=_STOP_ON)
        except Replan as exc:
            code, _ = failure(exc)
            if code not in _LOCAL_CUT_ERRORS:
                raise
            yield rec("dig", pos=cell, error_code=code)
            self._status(self.path[-1])
            return False
        if pick in _SOFT_PICKS:
            card_hit("C-1635", f"用 {pick} 开凿 {name}，保留钻石镐耐久")
        if name == "gravel":
            card_hit("C-1635", "清掉采掘通道中的砂砾，仍拒绝头顶落沙")
        if collect:
            card_hit("C-1635", "就地挖头顶残骸并请求主动拾取")
        yield rec("dig", receipt, pos=cell, collect=collect, reason="nether_debris_cut")
        if (receipt.get("interrupted_by") or receipt.get("dimension_changed") or receipt.get("warning")
                or (receipt.get("tool") and bare(receipt["tool"]) != pick)):
            raise Replan("下界采掘中断或工具不合格")
        if category and bare(receipt.get("dug")) == name:
            memo_for(self.state).mark_depleted(cell, dimension=self.scope[0], category=category)
            self.cut_debris += name == _DEBRIS
        return True

    def _walk(self, dest: Cell, volume: tuple[Cell, ...], *, retrace: bool = False):
        src = self.path[-1]
        height = dest[1] - src[1]
        if abs(dest[0] - src[0]) + abs(dest[2] - src[2]) != 1 or height not in (-1, 0, 1):
            return False
        before = self._status(src)
        floors = (_above(src, -1), _above(dest, -1))
        shell = set(chain(volume, floors, *map(_faces, volume)))
        names = self._names(shell)
        for floor in floors:
            self._reveal(names, floor)
        if (not self._dry(names, shell) or any(names[c] not in _SUPPORT for c in floors)
                or any(names[c] not in _AIR for c in volume)):
            return False
        pos = foot_center(dest)
        if names[floors[1]] == "soul_sand":
            pos = (pos[0], pos[1] - 0.125, pos[2])
        receipt = self.ex.move_to(pos=pos, rng=0, timeout=4, retries=0, stop_on=_STOP_ON)
        step = rec("move_to", receipt, pos=pos, reason="nether_debris_step")
        try:
            if receipt.get("interrupted_by") or receipt.get("dimension_changed"):
                raise Replan("下界采掘移动中断")
            deadline = monotonic() + 0.32
            st = self._status()
            while (not st.get("on_ground") and block_cell(st["pos"])[::2] == dest[::2]
                   and monotonic() < deadline):
                sleep(0.08)
                st = self._status()
            if (st.get("on_ground") is not True or _tread(st["pos"]) != dest
                    or st.get("health", 20) < before.get("health", 20)):
                raise Replan("下界采掘移动未安全落在已验证的目标格")
        except Replan:
            yield step
            raise
        if any(names[c] in {"soul_sand", "glowstone"} for c in floors):
            card_hit("C-1635", "已核验通过灵魂沙或荧石支撑的矿道")
        # A budget stop can close the generator at this yield. Keep the confirmed tread.
        if retrace:
            self.path.pop()
        else:
            self.path.append(dest)
        try:
            yield step
        except GeneratorExit:
            card_hit("C-607", "技能在移动后中止，落脚格已核验")
            raise
        return True

    def _confirm_pickup(self, dest: Cell, before: int):
        deadline = monotonic() + 1.5
        extended = False
        while True:
            if not extended and monotonic() >= deadline - 0.85:
                card_hit("C-1635", "超过旧拾取窗口，继续核验远古残骸入包")
                extended = True
            self._status(dest)
            refresh_inventory(self.ex, self.state)
            if self.state.count(_DEBRIS) > before:
                card_hit("C-607", "安全切入残骸格并核验远古残骸入包")
                return
            if monotonic() >= deadline:
                raise Replan("已挖远古残骸，但安全采掘落点未确认拾取入包")
            sleep(0.12)

    def _advance(self, dest: Cell, *, top: int):
        """Cut top-down, then walk only after confirming the whole column and its floor."""
        src = self.path[-1]
        x, y, z = dest
        volume = tuple((x, yy, z) for yy in range(top, y - 1, -1))
        floor = _above(dest, -1)
        shell = set(chain(volume, (floor,), *map(_faces, volume)))
        before = self.state.count(_DEBRIS)
        cut_before = self.cut_debris
        opened = None
        roof = _above(volume[0], 1)
        covered = False
        for cell in volume:
            st = self._status(src)
            names = self._names(shell)
            if (not self._dry(names, shell) or names[floor] not in _FLOOR_GEOMETRY
                    or any(names[c] not in _CUT_GEOMETRY for c in volume) or names[roof] in _FALLING
                    or (opened is not None and names[opened] not in _AIR)
                    or (covered and names[roof] in _AIR)):
                return False
            self._reveal(names, cell)
            name = names[cell]
            if name in _AIR:
                continue
            if cell in self.reserved or (name not in _CUTTABLE and name != "gravel"):
                return False
            if name in _FORTRESS_ROCK or name == "soul_sand":
                card_hit("C-1636", "残骸短巷允许开凿要塞砖或灵魂沙")
            if not (yield from self._dig(cell, name, st)):
                return False
            opened = cell
            covered = names[roof] not in _AIR
        if not (yield from self._walk(dest, volume)):
            return False
        self.visited.add(dest)
        self.reserved.add(floor)
        if self.cut_debris > cut_before:
            self._confirm_pickup(dest, before)
        return True

    def _retrace_one(self):
        x, y, z = dest = self.path[-2]
        volume = ((x, y, z), (x, y + 1, z))
        if y > self.path[-1][1]:
            volume += (_above(self.path[-1], 2),)  # clearance for the reverse jump
        if not (yield from self._walk(dest, volume, retrace=True)):
            raise Replan("下界采掘回撤路径已变化")

    def _scan(self):
        """Scan exposed ore; a short cut-in can follow either axis toward a sighting."""
        st = self._status(self.path[-1])
        surveys = [self.ex.client.find_blocks(types=list(types), radius=_SCAN_RADIUS, limit=limit)
                   for types, limit in (((_DEBRIS,), 4), (_BYPRODUCTS, 24))]
        if any(scan.get("ready") is False for scan in surveys):
            raise Replan("下界矿区尚未就绪")
        hits, side_ores = (scan.get("blocks") or () for scan in surveys)
        record_ore_observations(self.state, chain(hits, side_ores), origin=st)
        targets = sorted((block_cell(b["pos"]) for b in hits if bare(b.get("name")) == _DEBRIS),
                         key=lambda cell: eye_to_block_dist(st, cell))
        for target in targets:
            ox, oy, oz = target
            entry = len(self.path)
            sx, sy, sz = self.path[-1]
            if not -1 <= oy - sy <= 2:
                continue
            if (sx, sz) == (ox, oz):
                if oy == sy + 2:
                    shell = (target, *_faces(target))
                    names = self._names(shell)
                    before = self.state.count(_DEBRIS)
                    if (names.get(target) == _DEBRIS and self._dry(names, shell)
                            and names[_above(target, 1)] in _SUPPORT
                            and (yield from self._dig(target, _DEBRIS, self._status(self.path[-1]), collect=True))):
                        self._confirm_pickup(self.path[-1], before)
                        if self.state.count(_DEBRIS) >= self.count:
                            return
                continue
            for _ in range(_SCAN_RADIUS):
                x, y, z = self.path[-1]
                if (x, z) == (ox, oz):
                    break
                candidates = []
                if x != ox:
                    candidates.append((x + (1 if ox > x else -1), z))
                if z != oz:
                    candidates.append((x, z + (1 if oz > z else -1)))
                for nx, nz in candidates:
                    final = (nx, nz) == (ox, oz)
                    ny = min(y, oy) if final else y
                    if ny >= 7 and (yield from self._advance((nx, ny, nz), top=max(y + 1, oy if final else y))):
                        if self.state.count(_DEBRIS) >= self.count:
                            return
                        break
                else:
                    break
            while len(self.path) > entry:
                yield from self._retrace_one()

    def _push(self, dy: int, heading: tuple[int, int]):
        x, y, z = self.path[-1]
        for dx, dz in chain((heading,), (d for d in _DIRECTIONS if d != heading)):
            dest = (x + dx, y + dy, z + dz)
            if dest not in self.visited and (yield from self._advance(dest, top=y + 1)):
                if (dx, dz) != heading:
                    card_hit("C-607", "前路不可开凿，换正交方向推进")
                return dx, dz
        return None

    def explore(self, stair_limit: int):
        start = self.path[0]
        self.visited = {start}
        self.reserved = {_above(block_cell(wp), -1) for trail in recorded_mine_waypoints(self.state) for wp in trail}
        self.reserved.add(_above(start, -1))
        self.cut_debris = 0
        heading = _DIRECTIONS[0]
        # Backtracking consumes the same budget as forward motion, so dead ends can't loop.
        for dy, budget in ((-1, stair_limit), (0, _TUNNEL_STEPS)):
            retreats = 0
            for step in range(budget):
                if (dy == -1 and self.path[-1][1] <= _TARGET_Y) or self.state.count(_DEBRIS) >= self.count:
                    break
                if step % _SCAN_EVERY == 0:
                    yield from self._scan()
                    if self.state.count(_DEBRIS) >= self.count:
                        return
                if direction := (yield from self._push(dy, heading)):
                    heading, retreats = direction, 0
                    if dy == 0:
                        card_hit("C-607", "抵达富集层后沿安全巷道水平推进")
                elif dy == -1 and self.path[-1][1] == _TARGET_Y + 1:
                    card_hit("C-607", "末级阶梯不可开凿，改在 Y=16 水平掘进")
                    break
                elif (retreats < 2 and len(self.path) > 1
                      and (dy == -1 or self.path[-2][1] == self.path[-1][1])):
                    yield from self._retrace_one()
                    retreats += 1
                    card_hit("C-607", "前方与侧路受阻，沿确认巷道退格再侧切")
                else:
                    break
            if self.path[-1][1] > _TARGET_Y + 1:
                break
        if self.state.count(_DEBRIS) < self.count:
            yield from self._scan()


def retrace_debris_exit(ex, state, anchors, *, radius: int):
    """Walk an exact, same-life mining trail back towards an observed portal."""
    if not anchors:
        return False
    here = _tread(state.pos)
    current_gap = min(dist(here, anchor) for anchor in anchors)
    best = None
    for waypoints in recorded_mine_waypoints(state):
        root = block_cell(waypoints[0])
        root_gap = min(dist(root, anchor) for anchor in anchors)
        if root_gap >= current_gap or root_gap > radius:
            continue
        path = []
        for wp in waypoints:
            path.append(block_cell(wp))
            if path[-1] == here:
                if len(path) > 1 and (best is None or (root_gap, len(path)) < (best[0], len(best[1]))):
                    best = root_gap, path
                break
    if best is None:
        return False
    mine = _Excavation(ex, state, best[1], min_hp=0)
    yield from mine._retrace_one()
    card_hit("C-607", "返门优先沿已验证的残骸矿道逐格回撤")
    while len(mine.path) > 1:
        yield from mine._retrace_one()
    return True


def excavate_debris(ex, state, st: dict, *, count: int, max_steps: int):
    refresh_inventory(ex, state)
    if state.count(_DEBRIS) >= count:
        return
    start = _tread(st["pos"])
    mine = _Excavation(ex, state, [start], count=count)
    mine._status(start)
    mine._pick()
    floor = _above(start, -1)
    footing = mine._names((start, floor))
    if footing.get(floor) not in _SUPPORT:
        raise Replan("下界采掘起点未确认实心支撑")
    if footing.get(start) == PORTAL:
        x, y, z = start
        for dx, dz in _DIRECTIONS:
            side = (x + dx, y, z + dz)
            if (yield from mine._walk(side, (side, _above(side, 1)))):
                # The return skill owns the final step into the active portal.
                mine.path.pop(0)
                start = side
                card_hit("C-607", "从活动门退到经核验的干地，作为采掘与返门轨迹起点")
                break
        else:
            raise Replan("活动下界门旁未确认干燥采掘起点")
    stair_limit = max(max_steps, start[1] - _TARGET_Y + 8)
    if stair_limit > max_steps:
        card_hit("C-607", "按当前高度扩展下探步数预算")
    try:
        yield from mine.explore(stair_limit)
    finally:
        record_mine_trail(state, [foot_center(cell) for cell in mine.path], scope=mine.scope,
                          extend=True, allow_level=True)
    if state.count(_DEBRIS) < count:
        raise EnvBlocked("安全下探或长巷采掘未取得足量远古残骸", missing_predicate=_DEBRIS,
                         searched_volume=f"最多 {stair_limit} 步下探、{_TUNNEL_STEPS} 步水平探掘",
                         wake_on="chunk_moved")
