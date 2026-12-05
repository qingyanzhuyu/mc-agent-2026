"""地表补粮：白天狩猎、烹煮与就地采食。"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import math
import time
from time import monotonic
from typing import Iterator, Optional
from weakref import WeakKeyDictionary

from ..cardhit import card_hit
from ..client import ApiError
from ..runtime import EnvBlocked, Replan, State
from .animal_husbandry import FLOCK_TAGS, protects_parent
from .base import Param, Skill, failure, rec
from .camp_plan import EDIBLE_FOODS, empty_slot_count, full_without_pickup_stack
from .combat_control import (
    check_interrupted, check_preempted, control_available, control_chase_and_strike,
    dry_combat_stance, entity_dead, hostile_near, world_stamp,
)
from .declutter import DropUnconfirmed, drop_junk_in_place
from .field import LocalMoveMiss, _standable_cell, scan_blocks
from .food_forage import (
    APPLE_LEAVES, EMPTY_FOOD_RETRY_S, EMPTY_FOOD_SITE_RADIUS, FOOD_MOVE_FAILURES, LOCAL_FOOD_RADIUS,
    LOCAL_FOOD_RETRY_S, SHORE_KELP_RADIUS, collect_visible_drops, cool_empty_food_site, cool_food_source,
    empty_food_site_wait, food_source_cooling, forage_move, forage_surface_stride,
    harvest_oak_apples, harvest_shore_kelp,
)
from .furnace import collect_furnace, load_furnace, reclaim_empty_furnace
from .furnace_lease import (
    EXTENDED_FUEL_BURNS, LOG_TO_PLANK_FUEL, FurnaceLease, best_fuel_for, checked_smelting_station,
    collect_leased, ensure_plank_fuel, lease_book_for, smelt_output_for, smelt_seconds_per_item, window_open_timeout,
)
from .items import SkillTerrain, bare
from .mine_return import is_in_known_mine, is_underground_in_mine
from .night_shelter import hostile_clear, is_night_shelter_window, shelter_at_stance, shelter_static_allowed
from .observations import observe_block
from .reach_check import DIRECT_SEGMENT_RETRY_RANGE, move_or_fallback
from .recipes import CraftWindowFault, EmptyCraftReceipt, craft_item_verified, craft_table_cooling
from .registry import register
from .sightline import (
    DIG_EYE_REACH, ENTITY_EYE_REACH, STATION_EYE_REACH, TEMP_STATION_REACH,
    Cell, Point3, block_cell, block_center, can_reach_block, can_see_block, eye_to_block_dist, eye_to_point_dist,
    feet_pos, point3,
)
from .surface_return import is_underground
from .survival import _on_ground, _stand_for
from .survival_farm import (
    SeedWorkInterrupted, breed_food_herd, farm_food_wheat, food_wheat_camp, food_wheat_due,
    food_wheat_return_anchor,
)
from .survival_fish import FishFoodUnavailable, can_fish_for_food, covered_cast_water_seen, fish_for_food
from .survival_camp import (
    _WOOLS, _held_bed, bed_preparation_source, craft_string_wool, needs_wool_for_bed, string_wool_reservation,
)
from .voxel_cache import voxel_cache_for
from .windows import _put, put_window_item, take_container_item, window_amount, window_section, window_view
from .wool_hunt import bed_shears_funded, gather_bed_wool, nearby_wool_top_up, sheep_priority, wool_pickup, wool_total
from .wool_surface import WOOL_RADIUS, wool_opportunity, wool_sheep
from .workstations import TEMP_STATION_PASSABLE, TempStationUnavailable, temp_station
from .world_memo import memo_for

FOOD_RESTORE: dict[str, int] = {
    "cooked_beef": 8, "cooked_porkchop": 8, "cooked_mutton": 6, "cooked_chicken": 6,
    "cooked_salmon": 6, "cooked_cod": 5, "cooked_rabbit": 5, "golden_carrot": 6,
    "bread": 5, "baked_potato": 5, "pumpkin_pie": 8, "apple": 4, "golden_apple": 4,
    "enchanted_golden_apple": 4, "carrot": 3, "beef": 3, "porkchop": 3, "rabbit": 3,
    "mutton": 2, "chicken": 2, "cod": 2, "salmon": 2, "sweet_berries": 2,
    "glow_berries": 2, "melon_slice": 2, "cookie": 2, "potato": 1, "beetroot": 1,
    "dried_kelp": 1, "tropical_fish": 1, "mushroom_stew": 6, "beetroot_soup": 6, "rabbit_stew": 10,
}
_READY_FOOD_RESTORE = tuple((item, points) for item, points in FOOD_RESTORE.items() if item in EDIBLE_FOODS)
COOKED_FOODS: frozenset[str] = frozenset({
    "cooked_beef", "cooked_porkchop", "cooked_mutton", "cooked_chicken", "cooked_salmon",
    "cooked_cod", "cooked_rabbit", "bread", "baked_potato", "golden_carrot", "pumpkin_pie",
    "golden_apple", "enchanted_golden_apple", "mushroom_stew", "beetroot_soup", "rabbit_stew", "apple",
    "dried_kelp",
})
RAW_MEAT_TO_COOKED: dict[str, str] = {
    "beef": "cooked_beef", "porkchop": "cooked_porkchop", "mutton": "cooked_mutton",
    "chicken": "cooked_chicken", "rabbit": "cooked_rabbit", "cod": "cooked_cod", "salmon": "cooked_salmon",
}
_COOKED_TARGET_DROPS = COOKED_FOODS | RAW_MEAT_TO_COOKED.keys() | {"kelp"}
_MEAT_BY_PREY = {"cow": "beef", "pig": "porkchop", "sheep": "mutton", "chicken": "chicken", "rabbit": "rabbit"}
PASSIVE_FOOD_MOBS = tuple(_MEAT_BY_PREY)
_EMERGENCY_DROP_FOODS = ("rotten_flesh",)
_WEAPONS = (
    "netherite_sword", "diamond_sword", "iron_sword", "stone_sword", "wooden_sword",
    "netherite_axe", "diamond_axe", "iron_axe", "stone_axe", "wooden_axe",
)
_HUNT_DROPS = frozenset(RAW_MEAT_TO_COOKED) | frozenset(_WOOLS) | {"leather"}
_FOOD_STATIONS = ("smoker", "furnace")
_COOK_SITE_WAKE_ITEMS = tuple(dict.fromkeys((
    *(item for item in FOOD_RESTORE if item not in RAW_MEAT_TO_COOKED),
    *_FOOD_STATIONS, "cobblestone", "cobbled_deepslate", "blackstone",
    *(fuel for fuel in EXTENDED_FUEL_BURNS if fuel != "lava_bucket"), *LOG_TO_PLANK_FUEL,
)))
_ATTACK_FAILURES = FOOD_MOVE_FAILURES | {"not_found", "no_such_entity", "blocked_by_wall"}
_HARVEST_FAILURES = FOOD_MOVE_FAILURES | {"cannot_interact", "nothing_to_dig", "dig_unconfirmed", "protected_region"}
_FOOD_BUDGET_S = 20.0
_WIDE_FOOD_BUDGET_S = 60.0
_WIDE_FOOD_RINGS = (64, 96, 128)
_WIDE_ANIMAL_RADIUS = 96
_WIDE_FOOD_FALLBACK_RESERVE_S = 12.0
_WIDE_FOOD_LEG_S = 24.0
_WIDE_FOOD_HUNT_HANDOFF = 36.0
_WOOL_BUDGET_S = 28.0
_STRIDE_RESERVE_S = 4.0
_STATIC_FOOD_RADIUS = 24
_STATIC_FOOD_BUDGET_S = 6.0
_HAY_RADIUS = 16
_MAX_HAY_PER_SWEEP = 16
_ROADSIDE_HAY_STOCK = 12
_BERRY_RESTORE = 96
_HAY_RESTORE = 3 * FOOD_RESTORE["bread"]  # Nine wheat, three loaves.
_STATIC_FOOD_KEY = "gather_food:static_food"
_STATIC_FOOD_RETRY_S = 45.0
COOK_POLL_SLEEP_S: float = 1.5
_TEMP_COOK_FINISH_GRACE_S = 5.0
_FOOD_WINDOW_KEY = "gather_food:window"
_FOOD_WINDOW_RETRY_S = 0.3
_FOOD_WINDOW_BACKOFF_S = 15.0
_FOOD_COOK_SITE_KEY = "gather_food:cook_site"
_FOOD_COOK_SITE_BACKOFF_S = 15.0
_RAW_FOOD_RETRY_S = 45.0
_FOOD_STATION_RETRY_S = 180.0
_MAX_MEMO_STATION_DIST: float = 32.0
_MAX_FOOD_LEASE_DIST = 48.0
_MAX_FOOD_LEASE_ELEVATION_DELTA = 18.0
_MAX_UNDERGROUND_FOOD_LEASE_RISE = 4
_FOOD_LEASE_RETRY_S = 120.0
_FOOD_LEASE_HEIGHT_GAIN = 4.0
_FOOD_LEASE_CHUNK_GAIN = 8.0
_FOOD_LEASE_FAR_DIST = 16.0
_CHUNK_WIDTH = 16
_HUNT_ATTACK_TIMEOUT_MS = 2500
_HUNT_MAX_ROUNDS: int = 4
_HUNT_MAX_HOPS = 2
_RABBIT_HUNT_RADIUS = 8.0
_RABBIT_HUNT_BUDGET_S = 2.5
_HUNT_REACQUIRE_DIST = 3.5
_HUNT_MIN_HOP_GAIN = 3.0
_HUNT_MELEE_RANGE = 1.6  # 猎物脚底距离上限；眼距另行校验。
_HUNT_CONTROL_RANGE = 10.0
_HUNT_MAX_HEIGHT_DELTA = 24.0
_EMERGENCY_HUNT_MAX_HEIGHT_DELTA = 32.0
_WIDE_NON_ANIMAL_MAX_HEIGHT_DELTA = 12.0
_HUNT_UNSAFE_RETRY_S = 12.0
_HUNT_PREY_RETRY_S = 60.0
_HUNT_PREY_COOLDOWNS: WeakKeyDictionary[State, tuple[tuple[str, int, int], dict[int, float]]] = WeakKeyDictionary()
FOOD_SOURCE_SCAN_RADIUS = 48
_FOOD_SCAN_ENTITY_LIMIT = 40  # get_entities returns at most 40 rows (API §3.5).
_FOOD_HERD_TAGS = tuple(FLOCK_TAGS[name] for name in ("cow", "sheep", "pig", "chicken"))
_FOOD_ANIMAL_LANDMARKS = (*PASSIVE_FOOD_MOBS, *_FOOD_HERD_TAGS)
_FOOD_LANDMARK_KINDS = (*_FOOD_ANIMAL_LANDMARKS, "village")
_FOOD_LANDMARK_RADIUS = 128.0
_FOOD_LANDMARK_LEG = 48.0
_FOOD_LANDMARK_MOVE_BUDGET_S = 10.0
_FOOD_LANDMARK_MAX_TRIES = 3
_FOOD_LANDMARK_KEY = "gather_food:landmark"
_FOOD_LANDMARK_RETRY_S = 300.0
_FOOD_ANIMAL_APPROACH_RETRY_S = 180.0
# Only one strike needs storing: the next miss removes the anchor and clears its strike.
_FOOD_ANIMAL_APPROACH_MISSES: WeakKeyDictionary[State, set[tuple[str, Cell]]] = WeakKeyDictionary()
_FOOD_EMPTY_ANIMAL_RETRY_S = 600.0
_FOOD_LANDMARK_CONFIRM_DIST = 24.0
_FOOD_LANDMARK_PRUNE_RADIUS = FOOD_SOURCE_SCAN_RADIUS - 8
FOOD_SOURCE_STARTUP_WINDOW_S = 3.0
_FOOD_SOURCE_WAKE_DELAY_S = 5.0
_FOOD_SOURCE_WAKE_DISTANCE = 16.0
_FOOD_SOURCE_NEAR_WAKE_RADIUS = 24.0
_FOOD_SOURCE_FAR_WAKE_DELAY_S = 90.0
_FOOD_SOURCE_LOW_HP_RETRY_S = 120.0
_FOOD_LANDMARK_WAKE_DIST = 64.0
_MISSING_LOCAL_FOOD_RETRY_S = 120.0
_FOOD_SOURCE_STRIDE_BACKOFF_S = 120.0
_FOOD_SOURCE_FAILURES: WeakKeyDictionary[State, tuple[tuple[str, int, int], float]] = WeakKeyDictionary()
_HUNT_NEAR_RADIUS = 28
_HUNT_FAR_MOVE_DISTANCE = 24
_HUNT_STALL_DRIFT = 1.5
_HUNT_STALL_LIMIT = 2
MAX_HUNT_ATTEMPTS = 4  # 未击杀目标；两轮共享预算。
TWO_DAY_FOOD_RESTORE: int = 32
COOK_ONLY_COOLDOWN_KEY = "survival:cook_food"
FOOD_RESERVE_LOW_WATER: int = TWO_DAY_FOOD_RESTORE // 2
HIGH_DENSITY_FOOD_RESTORE = 160
NEAR_HERD_FOOD_RESTORE = 96
_BASE_HUNT_ANIMALS = 3
MAX_HUNT_ANIMALS_PER_RUN = 6
WOOL_GATHER_GOAL = "survival:gather_bed_wool"


def wool_weapon(state, *, allow_shears=True):
    if allow_shears and state.count("shears"):
        return "shears"
    return next((item for item in _WEAPONS if state.count(item)), None)


def _healthy_unarmed(state, st):
    return (float(st.get("food", 20)) >= 18 and float(st.get("health", 20)) >= 18
            and not wool_weapon(state, allow_shears=False))


def _is_food_prey(row: dict) -> bool:
    return (bare(row.get("name")) in PASSIVE_FOOD_MOBS and row.get("alive") is not False
            and row.get("baby") is not True and row.get("is_baby") is not True
            and type(row.get("id")) is int and bool(row.get("pos")))


def _fresh_near_prey(state, feet, *, after):
    cooled = _hunt_prey_cooldowns(state)
    return any(
        _is_food_prey(row) and row["id"] not in cooled
        and math.dist(feet, row["pos"]) <= (_RABBIT_HUNT_RADIUS if bare(row.get("name")) == "rabbit"
                                           else _FOOD_SOURCE_NEAR_WAKE_RADIUS)
        for scan in state.recent_entity_observations(after=after) for row in scan.rows
    )


def empty_food_retry_remaining(state, status):
    after, delay = empty_food_site_wait(state, status)
    return 0.0 if delay and _fresh_near_prey(state, feet_pos(status), after=after) else delay


def _hunt_prey_cooldowns(state: State) -> dict[int, float]:
    scope = state.world_scope()
    entry = _HUNT_PREY_COOLDOWNS.get(state)
    if entry is None or entry[0] != scope:
        entry = _HUNT_PREY_COOLDOWNS[state] = (scope, {})
    deadlines = entry[1]
    now = monotonic()
    for eid in [eid for eid, until in deadlines.items() if until <= now]:
        del deadlines[eid]
    return deadlines


def _cool_hunt_prey(state: State, eid: int, reason: str) -> None:
    _hunt_prey_cooldowns(state)[eid] = monotonic() + _HUNT_PREY_RETRY_S
    if reason in ("blocked", "sidestep_failed", "unsafe_stance"):
        card_hit("C-653", f"放弃当前猎物并冷却：{reason}")
    else:
        card_hit("C-724", f"放弃追丢或未捕获的猎物并冷却：{reason}")


def _food_landmark_cells(state: State, dimension: str) -> frozenset[tuple[str, Cell]]:
    """Animal leads currently in the world memo, tagged by kind so a new one is visible."""
    memo = memo_for(state)
    return frozenset(
        (kind, cell) for kind in _FOOD_ANIMAL_LANDMARKS
        for cell in memo.landmarks(kind, dimension=dimension)
    )


@dataclass(frozen=True, slots=True)
class _CookSiteWait:
    scope: tuple[str, int, int]
    stance: Cell
    inventory_at: float
    counts: tuple[int, ...]
    stations: frozenset[Cell]

    def inventory_improved(self, state: State) -> bool:
        return (
            not state.inventory_dirty and state.inventory_at > self.inventory_at
            and any(state.count(item) > old for item, old in zip(_COOK_SITE_WAKE_ITEMS, self.counts))
        )

    def new_station_near(self, state: State, st: dict, feet: Point3) -> bool:
        return not self.stations.issuperset(_nearby_cook_stations(state, st, feet))


_COOK_SITE_FAILURES: WeakKeyDictionary[State, _CookSiteWait] = WeakKeyDictionary()


class FoodSourceBlocked(EnvBlocked):
    def __init__(self, reason: str, *, seen_prey: set[int], empty_scan: bool, retry_local: bool = False,
                 wide: bool = False, local_sources_missing: bool = False,
                 cook_wait: _CookSiteWait | None = None, quiet_s: float = 0.0) -> None:
        volume = ("48 → 64 → 96 → 128 格食物线索及近场备选食源" if wide else
                  f"半径 {FOOD_SOURCE_SCAN_RADIUS} 格动物、24 格静态食物及近场备选食源")
        super().__init__(reason, missing_predicate="food_source", searched_volume=volume,
                         wake_on="food_source_moved")
        self.retry_local = retry_local
        self.wide = wide
        self.seen_prey = frozenset(seen_prey)
        self.empty_scan = empty_scan
        self.local_sources_missing = local_sources_missing
        self.cook_wait = cook_wait
        self.quiet_s = quiet_s


@dataclass(frozen=True, slots=True)
class _FoodLandmarkLeg:
    dimension: str
    anchor: Cell
    kind: str
    remembered_animal: bool = False
    route_miss: bool = False

    def clear_miss(self, state: State) -> None:
        if self.remembered_animal and (misses := _FOOD_ANIMAL_APPROACH_MISSES.get(state)) is not None:
            misses.discard((self.dimension, self.anchor))


@dataclass(frozen=True)
class FoodSourceWait:
    scope: tuple[str, int, int]
    origin: Point3 | None
    after: float
    inventory_at: float
    food_counts: tuple[int, ...]
    seen_prey: frozenset[int]
    blocked_at: float
    retry_empty: bool
    local_inputs: tuple[bool, ...]
    local_retry_at: float
    wide: bool = False
    cook_wait: _CookSiteWait | None = None
    local_sources_missing: bool = False
    landmark_cells: frozenset[tuple[str, Cell]] = frozenset()
    quiet_until: float = 0.0

    @classmethod
    def observe(cls, error: EnvBlocked, state: State, *, now: float, startup: bool) -> FoodSourceWait:
        seen_prey = error.seen_prey if isinstance(error, FoodSourceBlocked) else frozenset()
        try:
            origin = feet_pos(state.st)
        except Replan:
            origin = None
        scope = state.world_scope()
        return cls(
            scope, origin, time.monotonic(), state.inventory_at,
            tuple(state.count(item) for item in FOOD_RESTORE), seen_prey,
            now, startup and isinstance(error, FoodSourceBlocked) and error.empty_scan,
            _food_fallback_inputs(state),
            now + LOCAL_FOOD_RETRY_S if isinstance(error, FoodSourceBlocked) and error.retry_local else math.inf,
            wide=isinstance(error, FoodSourceBlocked) and error.wide,
            cook_wait=error.cook_wait if isinstance(error, FoodSourceBlocked) else None,
            quiet_until=now + error.quiet_s if isinstance(error, FoodSourceBlocked) and error.quiet_s else 0.0,
            local_sources_missing=isinstance(error, FoodSourceBlocked) and error.local_sources_missing,
            landmark_cells=_food_landmark_cells(state, scope[0]),
        )

    def new_food_landmark(self, state: State, feet: Point3) -> bool:
        """The roadside scan records a fresh animal lead, which is evidence the wait never sees."""
        dimension = self.scope[0]
        if state.world_scope()[0] != dimension:
            return False
        fresh = _food_landmark_cells(state, dimension).difference(self.landmark_cells)
        if not fresh:
            return False
        cache = voxel_cache_for(state)
        return any(
            math.dist(feet, block_center(cell)) <= _FOOD_LANDMARK_WAKE_DIST
            and not cache.is_unreachable(_FOOD_LANDMARK_KEY, cell, dimension=dimension)
            for _, cell in fresh
        )

    def wake_reason(self, state: State, status: dict, *, now: float, read_only: bool) -> str:
        if self.cook_wait is not None:
            if self.cook_wait.inventory_improved(state):
                return "背包新增即食食物或烹煮物资，解除生肉补粮挂起"
            if status.get("ready") is not True or status.get("alive") is not True:
                return ""
            if now - self.blocked_at >= _RAW_FOOD_RETRY_S:
                return "烹煮站位退避已满，复查熟食炉"
            try:
                feet = feet_pos(status)
            except Replan:
                return ""
            if self.cook_wait.new_station_near(state, status, feet):
                return "进入新烹煮站点交互距离，解除生肉补粮挂起"
            if (not read_only and self.origin is not None
                    and math.hypot(feet[0] - self.origin[0], feet[2] - self.origin[2]) >= _FOOD_SOURCE_WAKE_DISTANCE):
                card_hit("C-1010", "寻粮已横移 16 格但仍无新烹煮信号，保持挂起")
            return ""
        if (not state.inventory_dirty and state.inventory_at > self.inventory_at
                and any(state.count(item) > count for item, count in zip(FOOD_RESTORE, self.food_counts))):
            return "背包新增食物，解除补粮挂起"
        if self.quiet_until:
            if status.get("ready") is not True or status.get("alive") is not True or not status.get("pos"):
                return ""
            feet = feet_pos(status)
            if self.origin is not None and math.dist(self.origin, feet) >= EMPTY_FOOD_SITE_RADIUS:
                return "离开无食源站位，解除补粮挂起"
            if _fresh_near_prey(state, feet, after=self.after):
                return "沿途已有新的近场猎物观测，无需原地盲扫"
            if now >= self.quiet_until:
                return "同处无食源已冷却三分钟，复查食源"
            return ""
        elapsed = now - self.blocked_at
        if (elapsed < _FOOD_SOURCE_WAKE_DELAY_S
                or status.get("ready") is not True or status.get("alive") is not True):
            return ""
        try:
            feet = feet_pos(status)
        except Replan:
            return ""
        if self.new_food_landmark(state, feet):
            if not read_only:
                card_hit("C-1549", "补粮挂起期间沿途扫到 64 格内新食源动物地标，解除挂起立即复查")
            return "沿途增量扫描登记了新食源地标，解除补粮挂起"
        if not state.inventory_dirty and state.inventory_at > self.inventory_at and any(
            current and not old for old, current in zip(self.local_inputs, _food_fallback_inputs(state))
        ):
            return "背包新增备选食源所需材料，解除补粮挂起"
        local_retry_due = now >= self.local_retry_at
        if local_retry_due and (not self.local_sources_missing or elapsed >= _MISSING_LOCAL_FOOD_RETRY_S):
            return "近场备选食源退避已满，复查成熟度或可达性"
        drift = 0.0 if self.origin is None else math.hypot(feet[0] - self.origin[0], feet[2] - self.origin[2])
        wake_distance = FOOD_SOURCE_SCAN_RADIUS if self.wide else _FOOD_SOURCE_WAKE_DISTANCE
        moved = drift >= wake_distance
        if self.local_retry_at == math.inf or self.wide:
            if moved:
                if not read_only:
                    card_hit("C-701", f"寻粮横移至少 {wake_distance:g} 格，解除无食源挂起")
                return "已换寻粮站位，解除补粮挂起"
            if elapsed >= _FOOD_SOURCE_LOW_HP_RETRY_S and float(status.get("health", 20)) <= 12:
                if not read_only:
                    card_hit("C-701", "残血无食源挂起满 120 秒，复查近场")
                return "残血补粮挂起已满 120 秒，复查近场"
        if (self.local_retry_at == math.inf or self.wide or self.local_sources_missing) and local_food_seen(
            state, feet, after=self.after,
        ):
            return "观察到新的近场备选食源，解除补粮挂起"
        cooldowns = _hunt_prey_cooldowns(state)
        allow_far_prey = moved or elapsed >= _FOOD_SOURCE_FAR_WAKE_DELAY_S
        suppressed_far_prey = False
        for scan in state.recent_entity_observations(after=self.after):
            for row in scan.rows:
                if not _is_food_prey(row) or row["id"] in self.seen_prey or row["id"] in cooldowns:
                    continue
                distance = math.dist(feet, row["pos"])
                if bare(row.get("name")) == "rabbit":
                    if distance <= _RABBIT_HUNT_RADIUS:
                        return "8 格内发现新兔子，解除补粮挂起"
                elif distance <= FOOD_SOURCE_SCAN_RADIUS:
                    if distance <= _FOOD_SOURCE_NEAR_WAKE_RADIUS or allow_far_prey:
                        return "发现距离合适的新猎物，解除补粮挂起"
                    suppressed_far_prey = True
        if not self.retry_empty and not read_only:
            if self.wide and _FOOD_SOURCE_WAKE_DISTANCE <= drift < FOOD_SOURCE_SCAN_RADIUS:
                card_hit("C-1380", "宽域寻粮横移不足 48 格且无新食源，继续挂起")
            if local_retry_due and self.local_sources_missing:
                card_hit("C-1380", "近场无食源，未满 120 秒且无新证据，不原地重扫")
            if suppressed_far_prey:
                card_hit("C-899", f"未横移 {wake_distance:g} 格且未等满 90 秒，24 格外新猎物不唤醒补粮")
        return "开段实体列表为空，五秒后复核一次" if self.retry_empty else ""


def inventory_food_restore(state) -> int:
    return sum(state.count(item) * pts for item, pts in FOOD_RESTORE.items())


def ready_food_restore(state) -> int:
    """Carried ready-to-eat reserve, including produce but not raw meat or furnace leases."""
    return sum(state.count(item) * points for item, points in _READY_FOOD_RESTORE)


def _direct_food_restore(state) -> int:
    return sum(state.count(item) * pts for item, pts in FOOD_RESTORE.items() if item not in RAW_MEAT_TO_COOKED)


def cooked_food_count(state) -> int:
    return sum(state.count(item) for item in COOKED_FOODS)
def cooked_food_restore(state) -> int:
    """背包中 COOKED_FOODS 所列食物的总饱食回复量。"""
    return sum(state.count(item) * FOOD_RESTORE.get(item, 0) for item in COOKED_FOODS)
def raw_meat_count(state) -> int:
    return sum(state.count(item) for item in RAW_MEAT_TO_COOKED)
def _state_dim(st: dict) -> str:
    return bare(st.get("dimension") or "overworld") or "overworld"


def _food_approach_deferred(lease: FurnaceLease, feet: Point3 | None, now: float) -> bool:
    backoff = lease.food_approach_backoff
    if backoff is None or now >= backoff[0]:
        return False
    if feet is None:
        return True
    _, old_feet = backoff
    x, y, z = old_feet
    fx, fy, fz = feet
    if abs(y - lease.pos[1]) - abs(fy - lease.pos[1]) >= _FOOD_LEASE_HEIGHT_GAIN:
        return False
    # Crossing a chunk boundary with a single step is not a new approach.
    moved_chunk = (
        (fx // _CHUNK_WIDTH != x // _CHUNK_WIDTH or fz // _CHUNK_WIDTH != z // _CHUNK_WIDTH)
        and math.hypot(fx - x, fz - z) >= _CHUNK_WIDTH
    )
    if moved_chunk and math.dist(feet, lease.pos) + _FOOD_LEASE_CHUNK_GAIN >= math.dist(old_feet, lease.pos):
        card_hit("C-449", "跨区块但未实质靠近熟食炉，保留退避")
        return True
    return not moved_chunk


def _food_leases(state, *, ready_only: bool) -> Iterator[FurnaceLease]:
    st = state.snapshot()
    dim = _state_dim(st)
    book = lease_book_for(state)
    leases = book.ready_leases(dimension=dim) if ready_only else book.active_leases(dimension=dim)
    if not leases:
        return
    shelter = shelter_at_stance(state, st) if ready_only else None
    stations = shelter.get("work_stations", {}) if shelter is not None else {}
    try:
        feet = point3(st.get("pos"))
    except Replan:
        feet = None
    now = monotonic()
    cache = voxel_cache_for(state)
    underground = None
    for lease in leases:
        if shelter is not None:
            if (lease.consumer != "gather_food" or lease.station_kind not in _FOOD_STATIONS
                    or lease.pos != tuple(stations.get(lease.station_kind, ()))):
                continue
        else:
            if lease.expected_output not in COOKED_FOODS and lease.consumer != "gather_food":
                continue
            if (feet is None or abs(feet[1] - lease.pos[1]) > _MAX_FOOD_LEASE_ELEVATION_DELTA
                    or eye_to_block_dist(st, lease.pos) > _MAX_FOOD_LEASE_DIST):
                if not ready_only and not _food_approach_deferred(lease, feet, now):
                    card_hit("C-1057", "站位未知或熟食炉超距、超高差，不计入有效底仓")
                continue
            if dim == "overworld" and lease.pos[1] > feet[1] + _MAX_UNDERGROUND_FOOD_LEASE_RISE:
                if underground is None:
                    underground = is_underground(state) or is_in_known_mine(state, feet)
                if underground:
                    card_hit("C-1010", "在地下矿道跳过高于脚下 4 格的熟食炉租约")
                    continue
        if _food_approach_deferred(lease, feet, now):
            if ready_only:
                card_hit("C-300", "冷却中的熟食炉跳过优先派发和回炉尝试")
            continue
        if cache.is_unreachable(_FOOD_WINDOW_KEY, lease.pos, dimension=dim):
            if not ready_only:
                card_hit("C-1057", "熟食炉开窗暂不可达，不计入有效底仓")
            continue
        yield lease


def leased_food_restore(state) -> int:
    """当前维度、取炉范围内且未处于接近或开窗退避的活动熟食租约回复量。"""
    return sum(lease.count * FOOD_RESTORE.get(lease.expected_output, 6)
               for lease in _food_leases(state, ready_only=False))

def effective_food_restore(state) -> int:
    """有效食物底仓（点）：背包即食 + 生肉按烤熟折算 + 当前可计入的熟食租约。"""
    total = 0
    for item, pts in FOOD_RESTORE.items():
        cnt = state.count(item)
        if cnt <= 0:
            continue
        if item in RAW_MEAT_TO_COOKED:
            total += cnt * FOOD_RESTORE.get(RAW_MEAT_TO_COOKED[item], pts)
        else:
            total += cnt * pts
    return total + leased_food_restore(state)


def food_reserve_label(restore: int) -> str:
    return ("告急" if restore < FOOD_RESERVE_LOW_WATER else
            "富余" if restore >= NEAR_HERD_FOOD_RESTORE else "够用")


def _hay_restore(state) -> int:
    # Unprocessed wheat is stock, not edible reserve for the proactive hunger gate.
    return _HAY_RESTORE * state.count("hay_block") + FOOD_RESTORE["bread"] * (state.count("wheat") // 3)


def _daylight_clear(st) -> bool:
    return st.get("is_day") is True and not is_night_shelter_window(st) and hostile_clear(st, 12)


def _hunt_crisis_vitals(st) -> bool:
    return float(st.get("health", 20)) <= 10 or float(st.get("food", 20)) < 16


def _hunt_in_crisis(state, st) -> bool:
    return _hunt_crisis_vitals(st) and not any(state.count(item) for item in EDIBLE_FOODS)


def _hunt_height_limit(in_crisis: bool) -> float:
    return _EMERGENCY_HUNT_MAX_HEIGHT_DELTA if in_crisis else _HUNT_MAX_HEIGHT_DELTA


def _within_hunt_height(height: float, limit: float, *, old_limit: float = 12.0) -> bool:
    if height > limit:
        return False
    if height > old_limit:
        card_hit("C-1606", "狩猎高差放宽至24/32格")
    return True


def remembered_food_herd(state, st) -> bool:
    """Read-only dispatch lead; the hunt must reacquire real animals."""
    if _state_dim(st) != "overworld" or not _daylight_clear(st) or not st.get("pos"):
        return False
    origin, memo, cache = feet_pos(st), memo_for(state), voxel_cache_for(state)
    max_height = _hunt_height_limit(_hunt_in_crisis(state, st))
    return any(
        math.dist(origin, (cell[0] + 0.5, cell[1], cell[2] + 0.5)) <= _FOOD_LANDMARK_RADIUS
        and not cache.is_unreachable(_FOOD_LANDMARK_KEY, cell, dimension="overworld")
        and _within_hunt_height(abs(cell[1] - origin[1]), max_height)
        for kind in (*_FOOD_HERD_TAGS, "cow", "sheep", "pig", "chicken")
        for cell in memo.landmarks(kind, dimension="overworld")
    )


def _camp_wheat_anchor(state, st):
    if not food_source_cooling(state, "wheat", inputs=bool(state.count("wheat_seeds"))):
        return food_wheat_camp(state, st) if state.count("wheat_seeds") or food_wheat_due(state, st) else None


def _roadside_hay_ready(state, st) -> bool:
    return bool(_state_dim(st) == "overworld" and _daylight_clear(st) and food_hunt_stance_ready(st)
                and st.get("alive") and st.get("ready") and not state.in_safe_mode
                and not state.inventory_dirty and empty_slot_count(state) is not None
                and not state.is_in_sealed_shelter())


def _nearby_hay_seen(state, st) -> bool:
    if (not _roadside_hay_ready(state, st) or not st.get("pos")
            or state.count("hay_block") >= _ROADSIDE_HAY_STOCK
            or effective_food_restore(state) + _hay_restore(state) >= HIGH_DENSITY_FOOD_RESTORE):
        return False
    origin = feet_pos(st)
    cache = voxel_cache_for(state)
    stance = block_cell(origin)

    def available(cell):
        return not cache.is_unreachable(_STATIC_FOOD_KEY, cell, dimension="overworld", stance_cell=stance)

    # The structure radar records observed hay by block name, not just a generic village lead.
    if any(entry.block == "hay_block" and math.dist(origin, entry.pos) <= _HAY_RADIUS and available(entry.pos)
           for entry in memo_for(state).query("structure", dimension="overworld")):
        return True
    return any(available(cell) for cell in cache.observed_positions(
        ("hay_block",), dimension="overworld", origin=origin, radius=_HAY_RADIUS, after=0,
    ))


def has_ready_food_lease(state) -> bool:
    """是否有到时的熟食租约；在避难站位只认已登记的室内烹煮站。"""
    return next(_food_leases(state, ready_only=True), None) is not None

def _has_cooking_fuel(state) -> bool:
    return (
        best_fuel_for(state, 1, allow_lava_bucket=False) is not None
        or any(state.count(lg) >= 1 for lg in LOG_TO_PLANK_FUEL)
    )


def _nearby_cook_stations(state: State, st: dict, feet: Point3) -> frozenset[Cell]:
    """Observed station leads in eye reach; the skill still verifies the route and window."""
    dim, cache, memo = _state_dim(st), voxel_cache_for(state), memo_for(state)
    # The voxel lookup uses feet and block corners; the final range check uses eye and center.
    observed = cache.observed_positions(
        _FOOD_STATIONS, dimension=dim, origin=feet, radius=STATION_EYE_REACH + 3, after=-math.inf,
    )
    stations = set(observed)
    for kind in _FOOD_STATIONS:
        stations.update(memo.stations(kind, dimension=dim))
    stations.update(lease.pos for lease in lease_book_for(state).ready_leases(dimension=dim)
                    if lease.expected_output in COOKED_FOODS)
    return frozenset(pos for pos in stations if eye_to_block_dist(st, pos) <= STATION_EYE_REACH)


def _cool_cook_site(state: State, *, backoff_s: float) -> _CookSiteWait:
    st = state.snapshot()
    feet = feet_pos(st)
    wait = _CookSiteWait(
        state.world_scope(), block_cell(feet), state.inventory_at,
        tuple(state.count(item) for item in _COOK_SITE_WAKE_ITEMS), _nearby_cook_stations(state, st, feet),
    )
    voxel_cache_for(state).mark_unreachable(
        _FOOD_COOK_SITE_KEY, wait.stance, dimension=_state_dim(st), ttl_s=backoff_s,
    )
    _COOK_SITE_FAILURES[state] = wait
    return wait


def _cook_site_cooling(state, st) -> bool:
    if not voxel_cache_for(state).is_unreachable(_FOOD_COOK_SITE_KEY, st.get("pos"), dimension=_state_dim(st)):
        return False
    wait = _COOK_SITE_FAILURES.get(state)
    if wait is None or state.world_scope() != wait.scope:
        return True
    try:
        feet = feet_pos(st)
    except Replan:
        return False
    return (block_cell(feet) != wait.stance
            or not (wait.inventory_improved(state) or wait.new_station_near(state, st, feet)))


def _food_fallback_inputs(state):
    return (state.count("wheat_seeds") > 0, _hay_restore(state) > 0,
            state.count("kelp") > 0 and _has_cooking_fuel(state), can_fish_for_food(state))


def local_food_seen(state, origin, *, stable_only=False, after=-math.inf) -> bool:
    """Read-only lead, not proof of maturity, dry shore or a safe route."""
    seeds, bread_input, _, fish = _food_fallback_inputs(state)
    cache = voxel_cache_for(state)
    dim = _state_dim(state.snapshot())

    def seen(names, radius):
        return bool(cache.observed_positions(names, dimension=dim, origin=origin, radius=radius, after=after))

    return (
        (after == -math.inf and bread_input)
        or seen(("wheat", "farmland") if seeds else ("wheat",), LOCAL_FOOD_RADIUS)
        or (_has_cooking_fuel(state) and seen(("kelp", "kelp_plant"), SHORE_KELP_RADIUS))
        or (not stable_only and (
            (fish and seen(("water",), 16)) or seen(("sweet_berry_bush",), _STATIC_FOOD_RADIUS)
            or seen(APPLE_LEAVES, 5)
        ))
    )

def has_cookable_food(state) -> bool:
    """有可取回的熟食，或持有可烹煮的原料和燃料。"""
    return has_ready_food_lease(state) or (
        (raw_meat_count(state) > 0 or state.count("kelp") > 0) and _has_cooking_fuel(state)
    )


def food_hunt_stance_ready(st) -> bool:
    return st.get("on_ground") is True and dry_combat_stance(st)


def _cook_stance_blocker(state, st) -> str:
    if food_hunt_stance_ready(st):
        return ""
    if (st.get("pos") and not any(st.get(key) for key in (
        "submerged", "in_lava", "in_vehicle", "on_fire", "is_sleeping", "held_controls",
    ))):
        dim, cache, memo = _state_dim(st), voxel_cache_for(state), memo_for(state)
        stance = block_cell(st["pos"])

        def cached_block(cell):
            return cache.peek_block(cell, dimension=dim)

        for cell in memo.stations("furnace", dimension=dim):
            if (eye_to_block_dist(st, cell) <= STATION_EYE_REACH
                    and not memo.is_blocked(cell, dimension=dim, category="station")
                    and not cache.is_unreachable("gather_food", cell, dimension=dim, stance_cell=stance)
                    and not cache.is_unreachable(_FOOD_WINDOW_KEY, cell, dimension=dim)
                    and bare(cached_block(cell).get("name")) in _FOOD_STATIONS
                    and can_see_block(None, st, cell, reject_waterlogged=True, read_block=cached_block)):
                return ""
    card_hit("C-1025", "未干燥落地且没有可原地交互的已知干炉，拒绝仅烹煮")
    return "等待干燥落地或确认可用的熟食炉再烹煮"


def can_prepare_food_furnace(state, st) -> bool:
    """Read-only dispatch evidence; existing stations and leases have separate gates."""
    from ..loop.starter_skills import can_afford_gear
    from .home_room import active_home

    if not st.get("pos") or not food_hunt_stance_ready(st):
        return False
    room = active_home(state, st)
    inside_home = room is not None and room.contains(st["pos"])
    if inside_home and room.furnace in memo_for(state).stations("furnace", dimension=_state_dim(st)):
        return True
    if any(state.count(kind) for kind in _FOOD_STATIONS):
        return True
    if not can_afford_gear(state, "furnace", assume_no_table=False):
        return False
    if can_afford_gear(state, "furnace"):
        return True
    if inside_home and room.crafting_table in memo_for(state).stations("crafting_table", dimension=_state_dim(st)):
        return not craft_table_cooling(state, room.crafting_table)
    try:
        return any(eye_to_block_dist(st, cell) <= TEMP_STATION_REACH and not craft_table_cooling(state, cell)
                   for cell in memo_for(state).stations("crafting_table", dimension=_state_dim(st))
                   if room is None or cell != room.crafting_table)
    except Replan:
        return False


def _cooking_input(state) -> str:
    raw_item = max(RAW_MEAT_TO_COOKED, key=state.count)
    return raw_item if state.count(raw_item) else "kelp"


def _refresh_inv(ex, state) -> dict:
    state.invalidate_inventory()
    return state.refresh_inventory(ex.client)


def _try_harvest(op: str, fn, pos):
    try:
        res = fn()
    except Replan as exc:
        if (code := failure(exc)[0]) not in _HARVEST_FAILURES or "抢占" in str(exc):
            raise
        yield rec(op, pos=pos, error_code=code)
        return False
    yield rec(op, res, pos=pos)
    if res.get("interrupted_by"):
        raise Replan("采食被中断")
    return True


def _reach_block(
    ex, state, pos, reach: float, *, deadline: float = math.inf, local_only=False, stationary=False,
    station_cache_key: str | None = None, remembered_cook_station: bool = False,
):
    if monotonic() >= deadline:
        return False
    st = state.refresh_status(ex.client, max_age_s=0)
    if can_reach_block(ex, st, pos, reach=reach):
        return True
    if stationary:
        return False
    stand = _stand_for(ex, st, reach=reach, block_pos=pos) if _on_ground(st) else None
    if local_only and stand is None:
        return False
    timeout = min(5.0, deadline - monotonic())
    if timeout <= 0:
        return False
    move_error = None
    for step in forage_move(ex, list(stand or pos), rng=1 if stand else 2,
                            timeout=timeout, reason="food_reach_block",
                            stop_on=("hurt", "death") if local_only else None):
        move_error = step.get("error_code")
        yield step
    if move_error is None:
        after = state.refresh_status(ex.client, max_age_s=0)
        if _state_dim(after) != _state_dim(st):
            return False
        if can_reach_block(ex, after, pos, reach=reach):
            return True

    if (station_cache_key is not None and remembered_cook_station and move_error in ("timeout", "read_timeout")
            and eye_to_block_dist(st, pos) > TEMP_STATION_REACH):
        # A timed-out approach can end several cells away from its origin.
        voxel_cache_for(state).mark_unreachable(
            station_cache_key, pos, dimension=_state_dim(st), ttl_s=_FOOD_STATION_RETRY_S,
        )
        card_hit("C-1198", "远距记忆熟食炉寻路超时，按维度和炉位退避")
    elif station_cache_key is not None and st.get("pos") and monotonic() < deadline:
        # Cache the failed approach from its starting stance, not where it may have stopped.
        voxel_cache_for(state).mark_unreachable(
            station_cache_key, pos, dimension=_state_dim(st), stance_cell=block_cell(st["pos"]),
            ttl_s=_FOOD_STATION_RETRY_S,
        )
        card_hit("C-1112", "补粮抵达工作站失败，按出发脚格退避 180 秒")
    return False


def _food_fuel_plan(ex, state, qty):
    # 尽量先将原木合成木板再作为燃料，避免直烧原木
    yield from ensure_plank_fuel(ex, state, qty, allow_lava_bucket=False)
    for amount in range(qty, 0, -1):
        if (fuel := best_fuel_for(state, amount, allow_lava_bucket=False)) is not None:
            return amount, fuel
    return None


def _find_station_candidates(
    ex, state, memo_kind: str, allowed: tuple[str, ...], skill_name: str, *,
    remembered: bool, deadline: float = math.inf, stationary: bool = False,
    available: Callable[[tuple[int, int, int]], bool] | None = None,
):
    if monotonic() >= deadline:
        return []
    st = state.refresh_status(ex.client, max_age_s=0)
    dim, memo = _state_dim(st), memo_for(state)
    found = {}

    def reachable(cell):
        return not stationary or can_reach_block(ex, st, cell, reach=TEMP_STATION_REACH, reject_waterlogged=True)

    if remembered:
        cache = voxel_cache_for(state)
        stance = block_cell(st["pos"]) if st.get("pos") else None
        cells = [cell for cell in memo.stations(memo_kind, dimension=dim)
                 if (stance is None or eye_to_block_dist(st, cell) <= _MAX_MEMO_STATION_DIST)
                 and (available is None or available(cell))
                 and not cache.is_unreachable(skill_name, cell, dimension=dim, stance_cell=stance)]
        terrain = SkillTerrain(ex, cells, direct=True)
        for cell in cells:
            if monotonic() >= deadline:
                break
            try:
                kind = terrain.name(cell)
            except ApiError as exc:
                if exc.code in ("not_loaded", "not_ready"):
                    continue
                raise
            if terrain.used_section:
                card_hit("C-489", "补粮从区块段按名称核验已知工作站")
            if kind in allowed and reachable(cell):
                found[tuple(cell)] = kind
            elif kind not in allowed:
                memo.remove_station(memo_kind, cell, dimension=dim)
    else:
        scan = scan_blocks(ex, state, allowed, radius=6 if stationary else 16, limit=4, skill_name=skill_name)
        if scan.get("ready") is False:
            raise Replan("世界区块加载尚未就绪（not_ready），暂无法扫描工作站")
        for blk in scan.get("blocks") or ():
            if (kind := bare(blk.get("name"))) in allowed and blk.get("pos"):
                cell = block_cell(blk["pos"])
                memo.record_station(kind, cell, dimension=dim)
                if (available is None or available(cell)) and reachable(cell):
                    found[cell] = kind
    order = {name: idx for idx, name in enumerate(allowed)}
    return sorted(found, key=lambda cell: (order[found[cell]], eye_to_block_dist(st, cell)))


def _load_temporary_furnace_batch(ex, state, target, kind, raw_item, cooked_item, qty, fuel, consumer, check):
    """Commit the temporary furnace lease before yielding the verified input action."""
    scope = state.world_scope()
    pos = target["pos"]
    book = lease_book_for(state)
    fuel_item, fuel_count = fuel
    check()
    with checked_smelting_station(ex, state, pos, dimension=scope[0], expected_kind=kind):
        receipt = yield from _put(ex, state, target, {"op": "put", "item": fuel_item, "count": fuel_count, "to": "fuel"})
    check_interrupted(receipt)
    check()
    state.refresh_inventory(ex.client)
    before = state.count(raw_item)
    if state.inventory_dirty or before < qty or book.get_lease(pos, dimension=scope[0]) is not None:
        raise Replan("临时炉装料前未确认原料或炉位已被占用")
    with checked_smelting_station(ex, state, pos, dimension=scope[0], expected_kind=kind):
        receipt = ex.window_act(target, [{"op": "put", "item": raw_item, "count": qty, "to": "input"}],
                                stop_on=("hurt", "death"), retries=0)
        state.refresh_inventory(ex.client)
    lease = None
    if (not state.inventory_dirty and before - state.count(raw_item) >= qty
            and state.world_scope() == scope and not receipt.get("dimension_changed")
            and receipt.get("interrupted_by") != "death"):
        lease = book.register_lease(pos, dimension=scope[0], station_kind=kind, input_item=raw_item,
                                    expected_output=cooked_item, count=qty, consumer=consumer, newly_placed=True,
                                    fuel_item=fuel_item, fuel_count=fuel_count)
    yield rec("window_act", receipt, target=target)
    check_interrupted(receipt)
    if lease is None:
        raise Replan("临时炉装料后未确认扣除原料")
    return lease


def _take_output(ex, state, target: dict, win: str, item: str, count: int, view: dict):
    if win == "furnace":
        return (yield from collect_furnace(ex, state, target, item=item, count=count, view=view, inspect_after=True))
    return (yield from take_container_item(ex, state, target, "output", item, count, view=view))


def _reclaim_food_furnace(ex, state, kind, pos, *, scope, epoch, deadline, view=None):
    from .home_room import active_home

    if monotonic() >= deadline or ex._preempt_epoch != epoch:
        return
    if (room := active_home(state)) is not None and block_cell(pos) == room.furnace:
        return
    reclaimed = yield from reclaim_empty_furnace(
        ex, state, kind, pos, scope=scope, view=view,
        require_extinguished=True,
    )
    if reclaimed:
        card_hit("C-805", "取完熟食后挖回已登记的空野炉")


def _food_window_open_error(exc: ApiError | Replan) -> ApiError | None:
    if isinstance(exc, Replan) and (cause := window_open_timeout(exc)) is not None:
        return cause
    # A verified food station can report no_window before its GUI is ready.
    cause = exc if isinstance(exc, ApiError) else exc.__cause__
    if (isinstance(cause, ApiError) and str(exc) == str(cause)
            and cause.code in ("no_window", "window_timeout")
            and not (cause.extra.get("interrupted_by") or cause.extra.get("dimension_changed")
                     or cause.extra.get("cause") in ("hurt", "death", "server_changed"))):
        return cause
    return None


@register
class GatherFood(Skill):
    name = "gather_food"
    _COOK_OR_HUNT = "cook 与 hunt 不能同时为 false"
    description = f"补粮：收干草、浆果、狩猎或烹煮；{_COOK_OR_HUNT}"
    params = {
        "target_restore": Param(int, "常规补粮目标回复量，富集食源可顺手多收", default=TWO_DAY_FOOD_RESTORE, min=4, max=192),
        "target_cooked": Param(int, "目标熟食/即食份数，非零时替代饱食回复量目标", default=0, min=0, max=64),
        "cook": Param(bool, "是否尽量烹煮原料；hunt=false 时须为 true", default=True),
        "hunt": Param(bool, "是否外出狩猎或采食；仅烹煮/取炉时设为 false 并保持 cook=true", default=True),
        "shelter_only": Param(bool, "只允许在封口避难所原地烹煮或取炉", default=False, internal=True),
        "for_wool": Param(bool, "专程狩猎以凑齐三块同色羊毛", default=False),
        "bed_source": Param(str, "已知床料来源", default="sheep", choices=("sheep", "string", "village"), internal=True),
        "hay_only": Param(bool, "只收已观测的近场干草，不外出觅食", default=False, internal=True),
        "convert_only": Param(bool, "只把随身小麦/干草/海带变成即食食物，不外出觅食", default=False, internal=True),
    }
    goal = "survival:gather_food"
    hay_scope = "survival:gather_hay"
    verified = "live"
    cooldown_s = 15.0
    idle_hunt_radius: int | None = None  # Rule-only short hunt; never follow old food landmarks.
    stationary_cook = False  # Recovery fill: no approaching or excavating a station.
    wide_search = False
    local_search = False  # Opportunistic top-up; no landmark pursuit, rings or relocation on a miss.
    surface_stock = False
    allow_low_hp = False  # Internal handoff after two local misses or a hungry pit exit.
    resume_live_search = False

    @classmethod
    def bound_args_error(cls, args: dict) -> str:
        if args.get("bed_source", "sheep") != "sheep" and (
            not args["for_wool"] or args["hay_only"] or args["shelter_only"]
        ):
            return "线制羊毛及村庄床只用于专门备床"
        if not (args["cook"] or args["hunt"] or args.get("hay_only")):
            card_hit("C-1172", "拒绝既不烹煮也不采食的补粮参数，给出替代取值")
            return f"{cls._COOK_OR_HUNT}；仅烹煮或取炉请设 cook=true，外出采食或狩猎请设 hunt=true"
        return ""

    def __init__(self, **args):
        super().__init__(**args)
        self._target = self.args["target_cooked"] or self.args["target_restore"]
        if self.args["hay_only"]:
            self.goal = self.hay_scope
        elif self.args["for_wool"]:
            source = self.args["bed_source"]
            self.goal = WOOL_GATHER_GOAL if source == "sheep" else f"survival:prepare_bed:{source}"
        self._before_wool = 0
        self._before_white_wool = 0
        self._before_restore, self._before_cooked, self._loaded_furnace = 0, 0, False
        self._planted_wheat = False
        self._before_hay_restore = 0
        self._food_craft_space_error = ""
        self._temp_furnace_miss: TempStationUnavailable | None = None
        self.covered_fishing = False
        self.wheat_revisit = False
        self._lease_pickup_failure = ""
        self._lease_unreachable = False
        self._window_deferred = False
        self._emergency_food_collected = False
        self._rabbit_deadline: float | None = None

    @classmethod
    def for_local_search(cls):
        skill = cls(target_restore=8)
        skill.local_search = True
        return skill

    @classmethod
    def for_wide_search(cls, *, allow_low_hp=False, resume=False):
        skill = cls(target_restore=8)
        skill.wide_search = True
        skill.allow_low_hp = allow_low_hp
        skill.resume_live_search = resume
        skill.goal = "survival:gather_food_wide"
        return skill

    @classmethod
    def for_surface_stock(cls):
        skill = cls(target_cooked=10)
        skill.wide_search = True
        skill.surface_stock = True
        return skill

    @classmethod
    def for_covered_fishing(cls):
        skill = cls(target_restore=8)
        skill.covered_fishing = True
        skill.goal = "survival:gather_food_covered_fishing"
        return skill

    @classmethod
    def for_wheat_revisit(cls):
        skill = cls(target_restore=48, cook=False)
        skill.wheat_revisit = True
        skill.goal = "survival:gather_food_wheat_revisit"
        return skill

    @property
    def attempted_scope(self) -> str:
        return self.goal if self.args["hunt"] or self.args["for_wool"] or self.args["hay_only"] else COOK_ONLY_COOLDOWN_KEY

    @classmethod
    def material_plan(cls, args, state):
        return string_wool_reservation(state) if args.get("bed_source") == "string" else ()

    def _food_stock(self, state) -> int:
        if self.args["target_cooked"]:
            return cooked_food_count(state)
        return effective_food_restore(state) if self.args["cook"] else inventory_food_restore(state)

    def _ready_food_stock(self, state) -> int:
        if self.args["target_cooked"] or not self.args["cook"]:
            return self._food_stock(state)
        return ready_food_restore(state)

    def _target_reached(self, state) -> bool:
        if self._ready_food_stock(state) >= self._target:
            if self.args["cook"] and not self.args["target_cooked"] and cooked_food_restore(state) < self._target:
                card_hit("C-701", "即食储备含浆果等食物已达补粮目标，不再追加狩猎")
            return True
        # Raw meat and pending leases predict future stock; they are not proof of work this run.
        return (self.args["cook"] and not self.args["target_cooked"]
                and self._food_stock(state) >= self._target and self._made_progress(state))

    def can_start(self, state) -> bool:
        st = state.snapshot()
        if self.covered_fishing:
            return (is_night_shelter_window(st) and _state_dim(st) == "overworld"
                    and not state.is_in_sealed_shelter() and not is_underground(state)
                    and not state.safety_intent and not state.active_escape_intent
                    and food_hunt_stance_ready(st) and hostile_clear(st, 12)
                    and not food_source_cooling(state, "fish", inputs=state.count("fishing_rod") > 0)
                    and can_fish_for_food(state) and covered_cast_water_seen(state, st))
        if self.wheat_revisit:
            return (not state.is_in_sealed_shelter() and not state.safety_intent and not state.active_escape_intent
                    and not is_underground(state) and _daylight_clear(st) and food_hunt_stance_ready(st)
                    and food_wheat_return_anchor(state, st) is not None)
        source = self.args["bed_source"]
        if source != "sheep":
            return bed_preparation_source(state, st) == source
        if bed_preparation_source(state, st) is not None and self._food_blocker(state, st):
            return False
        if self.surface_stock:
            if (not _roadside_hay_ready(state, st) or is_underground(state) or state.hp < 6
                    or state.active_escape_intent or state.safety_intent):
                return False
            if not has_cookable_food(state) and empty_food_retry_remaining(state, st):
                return False
            if _camp_wheat_anchor(state, st) is not None:
                return True
            return cooked_food_count(state) < self._target and (
                has_ready_food_lease(state) or (has_cookable_food(state) and not _cook_site_cooling(state, st))
                or _nearby_hay_seen(state, st)
                or (any(state.count(item) for item in _WEAPONS) and remembered_food_herd(state, st))
                or (can_fish_for_food(state)
                    and not food_source_cooling(state, "fish", inputs=state.count("fishing_rod") > 0)
                    and any(math.dist(entry.pos, st["pos"]) <= 16 for entry in memo_for(state).query("water")))
            )
        if self.args["hay_only"]:
            return not self.args["shelter_only"] and not self.args["for_wool"] and _nearby_hay_seen(state, st)
        if self.args["for_wool"]:
            return bool(self.args["hunt"] and not self.args["shelter_only"] and not state.inventory_dirty
                        and wool_weapon(state)
                        and not bed_shears_funded(state)
                        and (nearby_wool_top_up(state, st) or (
                            needs_wool_for_bed(state)
                            and wool_opportunity(state, st, allow_landmark=True)
                        )))
        if self.args["target_cooked"] and self._ready_food_stock(state) >= self._target:
            return False
        if self.wide_search and (
            (state.hp < 6 and not self.allow_low_hp) or st.get("is_day") is False
            or float(st.get("food", 20)) >= 18
        ):
            return False
        if (shelter := shelter_at_stance(state, st)) is not None:
            from .shelter_work import shelter_food_ready

            return (
                self.args["cook"] and not self.args["hunt"] and shelter_static_allowed(state, st, shelter)
                and shelter_food_ready(state, st, shelter)
            )
        if self.args["shelter_only"]:
            return False
        if not self.args["hunt"]:
            carried_bake = (self.args["convert_only"]
                            and (state.count("wheat") >= 3 or state.count("hay_block") >= 1))
            if not (has_cookable_food(state) or carried_bake):
                return False
            if _cook_site_cooling(state, st) and not has_ready_food_lease(state):
                card_hit("C-899", "当前站位熟食炉短期冷却，拒绝立刻派发仅烹煮")
                return False
            return not _cook_stance_blocker(state, st)
        if not has_cookable_food(state) and empty_food_retry_remaining(state, st):
            return False
        if not food_hunt_stance_ready(st):
            card_hit("C-357", "拒绝 gather_food(hunt=True)：未确认干燥落地")
            return False
        if hostile_near(st):
            card_hit("C-424", "附近有敌怪，拒绝启动狩猎补粮")
            return False
        if is_night_shelter_window(st):
            card_hit("C-725", "夜间窗口拒绝混合狩猎补粮，仅允许单独烹煮或取炉")
            return False
        if _healthy_unarmed(state, st) and not has_cookable_food(state):
            return False
        if self.wide_search:
            if has_ready_food_lease(state):
                return True  # Pick up a reachable batch before spending time on a search.
            if self._ready_food_stock(state) >= self._target:
                return False
            if self._food_stock(state) >= self._target:
                card_hit("C-969", "忽略本趟不能兑现的底仓，按随身即食缺口派发宽域补粮")
            return True
        if self._food_stock(state) < self._target:
            return True
        if self.args["cook"] and (
            has_ready_food_lease(state)
            or (has_cookable_food(state) and self._ready_food_stock(state) < self._target)
        ):
            return True
        return self._can_top_up_wool(state, st)

    @staticmethod
    def _can_top_up_wool(state, st):
        return bool(not state.inventory_dirty and wool_weapon(state) and not bed_shears_funded(state)
                    and needs_wool_for_bed(state)
                    and wool_opportunity(state, st, dedicated=False))

    @classmethod
    def blocked(cls, state) -> str:
        st = state.snapshot()
        return "" if bed_preparation_source(state, st) is not None else cls._food_blocker(state, st)

    @classmethod
    def _food_blocker(cls, state, st) -> str:
        if st.get("ready") is False:
            return "世界正在加载区块和实体（ready=false），请稍候"
        if st.get("alive") is False:
            return "角色尚未存活，等待重生"
        if bare(st.get("dimension") or "overworld") != "overworld":
            return "仅在主世界执行地表补粮"
        has_cookable = has_cookable_food(state)
        if ((not has_cookable or not food_hunt_stance_ready(st))
                and (shelter := shelter_at_stance(state, st)) is not None):
            from .shelter_work import shelter_food_ready

            if shelter_static_allowed(state, st, shelter) and shelter_food_ready(state, st, shelter):
                return ""
        if has_cookable and (reason := _cook_stance_blocker(state, st)):
            return reason
        if is_night_shelter_window(st):
            # This class-level check is shared by cook-only; can_start gates the bound hunt flag.
            return "" if has_cookable else "夜晚停止地表狩猎补粮"
        if (not has_cookable and _healthy_unarmed(state, st) and not _nearby_hay_seen(state, st)
                and not (state.count("wheat_seeds") or can_fish_for_food(state)
                         or (st.get("pos") and local_food_seen(state, feet_pos(st), stable_only=True)))):
            if not (state.count("shears") and not state.inventory_dirty and needs_wool_for_bed(state)
                    and (nearby_wool_top_up(state, st) or wool_opportunity(state, st, allow_landmark=True))):
                return "空手且满状态时先备武器或待饥饿/受伤再补粮"
            card_hit("C-639", "白天无武器但持剪刀且有羊毛来源，开放备床补毛")
        if not has_cookable and not food_hunt_stance_ready(st):
            card_hit("C-357", "站位未干燥落地且不能仅烹煮或取炉，屏蔽补粮候选")
            return "等待干燥落地再外出补粮"
        if not has_cookable and hostile_near(st):
            card_hit("C-424", "附近有敌怪且不能仅烹煮或取炉，屏蔽补粮候选")
            return "附近 8 格内存在敌对生物，暂缓外出狩猎补粮"
        return ""

    def _made_progress(self, state) -> bool:
        if self._emergency_food_collected or wool_total(state) > self._before_wool:
            return True
        # Ingredients alone do not resolve a known obstacle to making them edible.
        if (not self._food_craft_space_error and (self.args["hunt"] or self.args["hay_only"])
                and _hay_restore(state) > self._before_hay_restore):
            return True
        if self._loaded_furnace or cooked_food_count(state) > self._before_cooked:
            return True
        # Moving into range can raise effective stock without acquiring any food.
        return ((not self.args["cook"] or self.args["hunt"])
                and inventory_food_restore(state) > self._before_restore)

    @staticmethod
    def _raise_temp_furnace_blocked(state, error: TempStationUnavailable):
        st = state.snapshot()
        if st.get("pos") and not _cook_site_cooling(state, st):
            _cool_cook_site(state, backoff_s=_FOOD_COOK_SITE_BACKOFF_S)
        card_hit("C-1198", "临时熟食炉不可用且未补足食物，挂起至站位或背包变化")
        raise EnvBlocked(
            str(error), missing_predicate="station_ready:furnace",
            searched_volume="当前站位的临时熟食炉", wake_on="cell_or_inventory_changed",
        ) from error

    def _raise_cooking_blocked(self, state):
        predicate = "station_ready:furnace"
        if self._lease_unreachable:
            predicate = "leased_furnace_reachable"
            card_hit("C-835", "熟食租约炉不可达，报告路线阻塞而非缺炉")
        if self._window_deferred:
            raise EnvBlocked(
                "熟食炉开窗未就绪，待短暂冷却后重试", missing_predicate=predicate,
                searched_volume="附近熔炉或烟熏炉", wake_on="cooldown", retry_after_s=_FOOD_WINDOW_BACKOFF_S,
            )
        if self._temp_furnace_miss is not None and not self._lease_unreachable:
            self._raise_temp_furnace_blocked(state, self._temp_furnace_miss)
        raise EnvBlocked(
            self._lease_pickup_failure or "未能装炉烹煮食物或取回熟食",
            missing_predicate=predicate,
            searched_volume="半径 16 格熔炉或烟熏炉、已知工作站与就绪租约",
            wake_on="food_lease_ready" if self._lease_unreachable else "chunk_moved",
        )

    def _open_food_window(self, ex, state, target: dict, deadline: float, *, check=None):
        if monotonic() >= deadline:
            return None
        scope, epoch = state.world_scope(), ex._preempt_epoch
        for attempt in range(2):
            if check is not None:
                check()
            try:
                return (yield from window_view(ex, target, retries=0))
            except (ApiError, Replan) as exc:
                cause = _food_window_open_error(exc)
                if cause is None or ex._preempt_epoch != epoch or state.world_scope() != scope:
                    raise
                if attempt:
                    voxel_cache_for(state).mark_unreachable(
                        _FOOD_WINDOW_KEY, target["pos"], dimension=scope[0], ttl_s=_FOOD_WINDOW_BACKOFF_S,
                    )
                    if check is None:
                        self._window_deferred = True
                    card_hit("C-582", "熟食炉复开仍失败，按炉位暂缓")
                yield rec("window_view", target=target, error_code=cause.code)
            if attempt:
                return None
            if monotonic() + _FOOD_WINDOW_RETRY_S >= deadline:
                if check is None:
                    self._window_deferred = True
                return None
            time.sleep(_FOOD_WINDOW_RETRY_S)
            if (ex._preempt_epoch != epoch or state.world_scope() != scope
                    or (state.safety_intent or {}).get("severity") == "urgent"):
                raise Replan("等待复开熟食炉期间被安全层抢占或已离开原世界")
            if monotonic() >= deadline:
                if check is None:
                    self._window_deferred = True
                return None
            card_hit("C-582", "熟食炉开窗未就绪，短等后原位复开")

    def _collect_food_leases(self, ex, state, deadline: float, *, home_sealed=False):
        from .home_room import HomeWorkUnavailable, active_home, allow_home_work_fallback, enter_home

        book = lease_book_for(state)
        st = state.snapshot()
        stationary = (home_sealed or self.stationary_cook or shelter_at_stance(state, st) is not None
                      or (not self.args["hunt"] and not food_hunt_stance_ready(st)))
        for lease in _food_leases(state, ready_only=True):
            if monotonic() >= deadline:
                return
            pos, dim = list(lease.pos), lease.dimension
            st = state.snapshot()
            room = active_home(state, st)
            home_lease = room is not None and lease.pos == room.furnace
            if home_sealed and not home_lease:
                continue
            scope, epoch = state.world_scope(), ex._preempt_epoch
            route_ok = True
            if home_lease and not room.contains(st.get("pos") or state.pos):
                if stationary or shelter_at_stance(state, st) is not None:
                    continue
                try:
                    yield from enter_home(ex, state, room)
                except HomeWorkUnavailable as exc:
                    allow_home_work_fallback(ex, state, room, exc)
                    continue  # Keep the known batch; a failed indoor check is not a route miss.
                except (ApiError, Replan) as exc:
                    code, extra = failure(exc)
                    if (code not in FOOD_MOVE_FAILURES or extra.get("interrupted_by") or extra.get("dimension_changed")
                            or extra.get("cause") in ("hurt", "death", "server_changed")):
                        raise
                    route_ok = False
                check_preempted(ex, state, epoch)
                if state.world_scope() != scope:
                    raise Replan("返回固定居所期间维度已变化")
                if monotonic() >= deadline:
                    return
            if stationary and not (yield from _reach_block(
                ex, state, pos, STATION_EYE_REACH, deadline=deadline, stationary=True,
            )):
                continue
            if route_ok:
                kind = SkillTerrain(ex, (lease.pos,), fresh=True).name(lease.pos)
                if kind and kind != lease.station_kind:
                    book.complete_lease(pos, dimension=dim)
                    self._lease_pickup_failure = f"熟食熔炉 {lease.pos} 已不存在"
                    continue
            reached = route_ok and (stationary or (yield from _reach_block(
                ex, state, pos, STATION_EYE_REACH, deadline=deadline, stationary=home_lease,
            )))
            st = state.snapshot() if reached else state.refresh_status(ex.client, max_age_s=0)
            if _state_dim(st) != dim:
                raise Replan("回炉期间维度已变化")
            if reached:
                if monotonic() >= deadline:
                    return
                target = {"pos": pos}
                try:
                    view = yield from self._open_food_window(ex, state, target, deadline)
                except Replan as exc:
                    if failure(exc)[0] != "out_of_reach":
                        raise
                    yield rec("window_view", target=target, error_code="out_of_reach")
                else:
                    if view is None:
                        continue
                    if lease.approach_failures:
                        lease.approach_failures = 0
                        lease.food_approach_backoff = None
                        card_hit("C-449", "熟食炉成功开窗，清零连续接近失败")
                    if monotonic() >= deadline:
                        return
                    if (not window_section(view, "input") and not window_section(view, "output")
                            and not lease.returns_empty_bucket):
                        book.complete_lease(pos, dimension=dim)
                        self._lease_pickup_failure = f"熟食熔炉 {lease.pos} 已空"
                    elif (yield from collect_leased(ex, state, lease, view=view)) > 0:
                        if home_lease:
                            card_hit("C-1241", "从固定居所熔炉领取熟食租约")
                        _refresh_inv(ex, state)
                        if not stationary and not home_lease:
                            yield from _reclaim_food_furnace(
                                ex, state, lease.station_kind, pos, scope=scope, epoch=epoch, deadline=deadline,
                            )
                    else:
                        self._lease_pickup_failure = f"熟食熔炉 {lease.pos} 尚无可取成品"
                    continue
            try:
                feet = feet_pos(st)
            except Replan:
                feet = None
            if feet is not None:
                self._lease_unreachable = True
                lease.approach_failures += 1
                if lease.approach_failures >= 3 or (
                    lease.approach_failures == 2 and math.dist(feet, lease.pos) > _FOOD_LEASE_FAR_DIST
                ):
                    book.complete_lease(pos, dimension=dim)
                    card_hit("C-449", f"熟食炉连续不可达，放弃租约 {lease.pos}")
                else:
                    lease.food_approach_backoff = (monotonic() + _FOOD_LEASE_RETRY_S, feet)
                    card_hit("C-300", "确认熟食炉不可达，按炉记录可达性退避")
            self._lease_pickup_failure = f"熟食熔炉 {lease.pos} 无法到达交互距离"

    def _cook_food(self, ex, state, deadline: float, *, input_item=None, defer_if_blocked=False, home_sealed=False):
        """Return true when cooking is deferred by a local station cooldown."""
        from ..loop.starter_skills import can_afford_gear
        from .home_room import HomeWorkUnavailable, active_home, allow_home_work_fallback, ensure_home_fixture

        if not self.args["cook"] or monotonic() >= deadline:
            return
        yield from self._collect_food_leases(ex, state, deadline, home_sealed=home_sealed)
        if self.args["target_cooked"] and self._food_stock(state) >= self._target:
            return
        raw_item = input_item or _cooking_input(state)
        raw_qty = state.count(raw_item)
        if not raw_qty or not _has_cooking_fuel(state) or monotonic() >= deadline:
            return
        cooked_item = smelt_output_for(raw_item, RAW_MEAT_TO_COOKED.get(raw_item))
        st = state.snapshot()
        sheltered = shelter_at_stance(state, st) is not None
        stationary = (home_sealed or self.stationary_cook or sheltered
                      or (not self.args["hunt"] and not food_hunt_stance_ready(st)))
        if _cook_site_cooling(state, st):
            return True
        self._temp_furnace_miss = None
        scope, epoch = state.world_scope(), ex._preempt_epoch
        dim, book = scope[0], lease_book_for(state)
        cache = voxel_cache_for(state)
        attempted: set[tuple[int, int, int]] = set()
        room = active_home(state, st)
        inside_home = room is not None and room.contains(st.get("pos"))

        def available(pos, *, existing=False):
            if book.get_lease(pos, dimension=dim) is not None:
                return False
            if cache.is_unreachable(_FOOD_WINDOW_KEY, pos, dimension=dim):
                self._window_deferred |= existing
                return False
            return pos not in attempted

        if room is not None:
            cell = room.furnace
            if not inside_home:
                card_hit("C-1337", "不在室内据点，继续现场选熟食炉")
            elif available(cell, existing=True):
                if not stationary or (
                    not sheltered and food_hunt_stance_ready(st) and block_cell(st["pos"]) == room.stand
                ):
                    try:
                        pos = yield from ensure_home_fixture(
                            ex, state, room, "furnace",
                            existing_only=self.stationary_cook and not state.count("furnace"),
                        )
                    except HomeWorkUnavailable as exc:
                        allow_home_work_fallback(ex, state, room, exc)
                        pos = None
                        inside_home = False
                    check_preempted(ex, state, epoch)
                    if state.world_scope() != scope:
                        raise Replan("准备固定居所熔炉期间维度已变化")
                else:
                    pos = cell if SkillTerrain(ex, (cell,), fresh=True).name(cell) == "furnace" else None
                if (pos is not None and book.get_lease(pos, dimension=dim) is None
                        and (yield from _reach_block(
                            ex, state, pos, STATION_EYE_REACH, deadline=deadline, stationary=True,
                        ))):
                    card_hit("C-1241", "复用固定居所熔炉烹煮食物")
                    if (yield from self._cook_at_food_station(
                        ex, state, pos, deadline, raw_item, raw_qty, cooked_item, stationary=stationary,
                    )):
                        return
            attempted.add(cell)
        if home_sealed:
            return

        for remembered in (True, False):
            for pos in _find_station_candidates(
                ex, state, "furnace", _FOOD_STATIONS, self.name, remembered=remembered, deadline=deadline,
                available=lambda pos: available(pos, existing=True), stationary=stationary,
            ):
                attempted.add(pos)
                if not (yield from _reach_block(
                    ex, state, pos, TEMP_STATION_REACH, deadline=deadline, stationary=stationary,
                    station_cache_key=self.name, remembered_cook_station=remembered,
                )):
                    continue
                if book.get_lease(pos, dimension=dim) is None and (yield from self._cook_at_food_station(
                    ex, state, pos, deadline, raw_item, raw_qty, cooked_item, stationary=stationary,
                )):
                    return

        kind = None
        if not inside_home:
            kind = next((kind for kind in _FOOD_STATIONS if state.count(kind)), None)
            if (kind is None and not self.stationary_cook
                    and can_afford_gear(state, "furnace", assume_no_table=False)):
                kind = "furnace"
        if monotonic() < deadline and kind is not None:
            st = state.refresh_status(ex.client, max_age_s=0)
            origin = block_cell(st["pos"]) if st.get("pos") else None
            health = st.get("health", 20)

            def check_setup():
                now = state.refresh_status(ex.client, max_age_s=0)
                if (state.world_scope() != scope or ex._preempt_epoch != epoch
                        or now.get("alive") is False or now.get("ready") is False
                        or (state.safety_intent or {}).get("severity") == "urgent"
                        or now.get("health", 20) < health):
                    raise Replan("临时熟食炉被安全调度抢占或会话变化") from ApiError("interrupted")
                if not hostile_clear(now, 16 if self.stationary_cook else 3):
                    raise TempStationUnavailable("敌怪逼近，暂停临时熟食炉", nearby_hostile=True)
                if (not now.get("pos") or not food_hunt_stance_ready(now)
                        or shelter_at_stance(state, now) is not None or block_cell(now["pos"]) != origin):
                    raise TempStationUnavailable("当前站位不适合原地使用临时熟食炉")
                return now

            def cook_here(pos):
                def check_furnace():
                    if not can_reach_block(ex, check_setup(), pos, reach=TEMP_STATION_REACH,
                                           passable=TEMP_STATION_PASSABLE, reject_waterlogged=True):
                        raise TempStationUnavailable("已不能原地交互临时熟食炉")

                return (yield from self._cook_temporary_batch(
                    ex, state, pos, kind, deadline, raw_item, raw_qty, cooked_item, check_furnace,
                ))

            try:
                if (yield from temp_station(
                    ex, state, st, kind, work=cook_here, reuse=False, available=available,
                    excavate=not self.stationary_cook, check=check_setup, use_home=False,
                )):
                    return
                self._temp_furnace_miss = TempStationUnavailable("临时熟食炉未装料")
            except TempStationUnavailable as exc:
                if exc.nearby_hostile:
                    raise
                self._temp_furnace_miss = exc

        if (self.args["hunt"] and is_night_shelter_window(state.refresh_status(ex.client, max_age_s=0))
                and not (self._made_progress(state) or self._target_reached(state))):
            if self._window_deferred or self._lease_unreachable:
                card_hit("C-725", "夜间烹煮失败保留开窗冷却或租约唤醒")
            self._raise_cooking_blocked(state)
        if defer_if_blocked and cooked_food_count(state) <= self._before_cooked:
            if not self._window_deferred:
                st = state.snapshot()
                current_dim, memo = _state_dim(st), memo_for(state)
                # Like window failures, timed-out approaches already have a per-furnace retry deadline.
                if not any(
                    cache.is_unreachable(self.name, pos, dimension=current_dim, stance_cell=st.get("pos"))
                    for kind in _FOOD_STATIONS for pos in memo.stations(kind, dimension=current_dim)
                ):
                    _cool_cook_site(state, backoff_s=_FOOD_COOK_SITE_BACKOFF_S)
                    card_hit("C-899", "补粮找不到可用熟食炉，短期冷却当前烹煮站位")
                    card_hit("C-1010", "烹煮未取得熟食，冷却当前烹煮站位")
            return True

    def _cook_quantity(self, state, raw_item, raw_qty):
        qty = min(raw_qty, state.count(raw_item))
        if self.args["target_cooked"]:
            qty = min(qty, self._target - self._food_stock(state))
        return qty

    def _cook_at_food_station(self, ex, state, pos, deadline, raw_item, raw_qty, cooked_item, *, stationary):
        scope, epoch = state.world_scope(), ex._preempt_epoch
        dim, book = scope[0], lease_book_for(state)
        target = {"pos": list(pos)}
        view = yield from self._open_food_window(ex, state, target, deadline)
        if view is None:
            return False
        if monotonic() >= deadline:
            return True
        win = bare(view.get("window"))
        if win not in _FOOD_STATIONS:
            return False
        used = False
        for slot in window_section(view, "output"):
            out_name = bare(slot.get("name"))
            out_count = int(slot.get("count", 0))
            if out_count <= 0 or (out_name != cooked_item and out_name not in COOKED_FOODS):
                continue
            try:
                view = (yield from _take_output(ex, state, target, win, out_name, out_count, view))["view"]
            except Replan as exc:
                if (failure(exc)[0] != "inventory_full" or
                        ex._preempt_epoch != epoch or state.world_scope() != scope):
                    raise
                yield rec("furnace_take_blocked", target=target, item=out_name, error_code="inventory_full")
                break
            if out_name != cooked_item:
                card_hit("C-796", "熟食炉有产物先取出")
                card_hit("C-779", "收走炉内与当前原料不同的熟食")
            _refresh_inv(ex, state)
            used = True
        if used and self._target_reached(state):
            if not stationary:
                yield from _reclaim_food_furnace(ex, state, win, pos, scope=scope, epoch=epoch,
                                                 deadline=deadline, view=view)
            return True
        if window_section(view, "output"):
            return False
        if monotonic() >= deadline:
            return True
        qty = self._cook_quantity(state, raw_item, raw_qty)
        lease = None
        if not window_section(view, "input") and qty > 0:
            has_loaded_fuel = bool(window_section(view, "fuel"))
            fuel_item, fuel_count = "", 0
            if not has_loaded_fuel:
                if (plan := (yield from _food_fuel_plan(ex, state, qty))) is None:
                    return False
                qty, (fuel_item, fuel_count) = plan
            if monotonic() >= deadline:
                return True
            if win == "furnace" and not has_loaded_fuel:
                yield from load_furnace(ex, state, target, raw_item=raw_item, raw_count=qty,
                                        fuel_item=fuel_item, fuel_count=fuel_count, view=view, output_item=cooked_item)
            elif win == "furnace":
                yield from put_window_item(ex, state, target, raw_item, qty, "input", verify=lambda *_: True)
            else:
                res = yield from put_window_item(ex, state, target, raw_item, qty, "input", verify=lambda *_: True)
                if not window_section(res["view"], "fuel"):
                    yield from put_window_item(ex, state, target, fuel_item, fuel_count, "fuel", verify=lambda *_: True)
            self._loaded_furnace = True
            lease = book.register_lease(pos, dimension=dim, station_kind=win, input_item=raw_item,
                                        expected_output=cooked_item, count=qty, consumer=self.name)
        elif not used:
            return False
        sec = smelt_seconds_per_item(win)
        poll_deadline = min(deadline, monotonic() + min(22.0, sec * qty + 2.0))
        max_polls = min(10, max(4, int(sec * min(qty, 2) / max(0.5, COOK_POLL_SLEEP_S)) + 2))
        for poll in range(max_polls):
            if poll_deadline - monotonic() <= (COOK_POLL_SLEEP_S if poll else 0):
                break
            if poll:
                time.sleep(COOK_POLL_SLEEP_S)
            if monotonic() >= deadline:
                break
            view = yield from self._open_food_window(ex, state, target, poll_deadline)
            if view is None:
                return True  # Preserve the loaded batch for a later pickup.
            if monotonic() >= deadline:
                break
            if (out_amt := window_amount(view, "output", cooked_item)) > 0:
                taken = yield from _take_output(ex, state, target, win, cooked_item, out_amt, view)
                view = taken["view"]
                if lease is not None:
                    remaining = max(0, lease.count - taken["count"])
                    book.update_after_pickup(lease, count=remaining, wait_for_bucket=False, batch_done=remaining == 0)
                _refresh_inv(ex, state)
            if not window_section(view, "input") and window_amount(view, "output", cooked_item) <= 0:
                if lease is not None and book.get_lease(pos, dimension=dim) is lease:
                    book.complete_lease(pos, dimension=dim)
                break
        if not stationary:
            yield from _reclaim_food_furnace(ex, state, win, pos, scope=scope, epoch=epoch, deadline=deadline, view=view)
        return True

    def _cook_temporary_batch(self, ex, state, pos, kind, deadline, raw_item, raw_qty, cooked_item, check):
        dim = state.world_scope()[0]
        target = {"pos": list(pos)}
        view = yield from self._open_food_window(ex, state, target, deadline, check=check)
        if view is None:
            return False
        check_interrupted(view)
        if (bare(view.get("window")) not in (kind, "furnace")
                or any((view.get("sections") or {}).get(slot) != [] for slot in ("input", "fuel", "output"))):
            return False
        check()
        qty = self._cook_quantity(state, raw_item, raw_qty)
        if qty <= 0 or (plan := (yield from _food_fuel_plan(ex, state, qty))) is None or monotonic() >= deadline:
            return False
        qty, fuel = plan
        lease = yield from _load_temporary_furnace_batch(
            ex, state, target, kind, raw_item, cooked_item, qty, fuel, self.name, check,
        )
        self._loaded_furnace = True
        book = lease_book_for(state)

        def check_pickup():
            try:
                check()
            except TempStationUnavailable as exc:
                raise Replan("临时熟食炉收取已中断，保留租约") from exc
            if book.get_lease(pos, dimension=dim) is not lease:
                raise Replan("临时熟食炉租约已变化")

        deadline = lease.ready_at + _TEMP_COOK_FINISH_GRACE_S
        while monotonic() < deadline:
            view = yield from self._open_food_window(ex, state, target, deadline, check=check_pickup)
            if view is None:
                break
            check_interrupted(view)
            if window_amount(view, "output", cooked_item) >= qty:
                if (yield from collect_leased(ex, state, lease, view=view, check_safety=check_pickup)) == qty:
                    card_hit("C-981", f"临时熟食炉原地等待并收回 {qty} 份成品")
                    return True
                break
            if not window_section(view, "input"):
                break
            remaining = deadline - monotonic()
            if remaining <= 0:
                break
            time.sleep(min(COOK_POLL_SLEEP_S, remaining))
            yield rec("wait_food_furnace", pos=list(pos))
        raise Replan("临时熟食炉未确认取回整批，保留租约")

    @staticmethod
    def _observe_prey(ex, st, eid: int) -> tuple[Optional[dict], bool, list[dict]]:
        """Re-observe the same animal and check threats near either end of the chase."""
        try:
            entities = ex.client.get_entities(radius=FOOD_SOURCE_SCAN_RADIUS).get("entities") or []
        except ApiError as exc:
            if exc.code == "not_ready":
                raise Replan("世界实体加载尚未就绪（not_ready），暂无法复查猎物") from exc
            raise
        target = next((e for e in entities if e.get("id") == eid), None)
        if target is None or entity_dead(target) or not target.get("pos"):
            return None, False, entities
        return target, hostile_near(st, entities, feet_pos(st), point3(target["pos"])), entities

    def _validate_hunt_stance(self, ex, state, st, previous, epoch, *, settling=False):
        check_preempted(ex, state, epoch)
        if world_stamp(st) != world_stamp(previous) or st.get("alive") is not True or st.get("ready") is not True:
            raise Replan("追击期间世界或生命状态已改变")
        unsafe = (st.get("in_lava") or st.get("on_fire") or st.get("submerged")
                  if settling else not dry_combat_stance(st))
        if unsafe or hostile_near(st):
            reason = "追击期间站位不安全或有敌怪逼近"
            if not self._made_progress(state):
                card_hit("C-424", "追击站位不安全且尚无补粮进展，短暂挂起狩猎")
                raise EnvBlocked(reason, missing_predicate="safe_food_hunt_stance",
                                 searched_volume="追击站位及周围 8 格",
                                 wake_on="cooldown", retry_after_s=_HUNT_UNSAFE_RETRY_S)
            raise Replan(reason)
        if st.get("health", 20) < previous.get("health", 20):
            raise Replan("追击期间受击")

    @staticmethod
    def _settle_hunt_hop(ex, state, st, deadline, validate):
        """首次追击和远跳后共用短落地复核；期间不发移动或挥砍。"""
        settle_until = min(deadline, monotonic() + 0.5)
        while st.get("on_ground") is not True:
            remaining = settle_until - monotonic()
            if remaining <= 0:
                break
            yield rec("wait_landing", reason="food_hunt")
            validate(state.snapshot())
            remaining = settle_until - monotonic()
            if remaining <= 0:
                break
            time.sleep(min(0.05, remaining))
            st = state.refresh_status(ex.client, max_age_s=0)
            validate(st)
        if st.get("on_ground") is not True:
            yield rec("food_hunt_landing", reason="not_grounded", pos=st.get("pos"))
        return st

    @staticmethod
    def _hunt_stalls(stalls, before, after):
        end = feet_pos(after)
        drift = math.hypot(end[0] - before[0], end[2] - before[2])
        return stalls + 1 if drift < _HUNT_STALL_DRIFT else 0

    def _hunt_single_animal(self, ex, state, eid: int, stalls: int, deadline: float, *,
                            herd_origin=None, rabbit=False, bred_parent=False, waive_parent_protection=False):
        """追击只走已观察坐标；返回击杀结果及连续低位移失败次数。"""
        epoch = ex._preempt_epoch
        previous = state.snapshot()

        def validate(st, *, settling=False):
            nonlocal previous
            self._validate_hunt_stance(ex, state, st, previous, epoch, settling=settling)
            previous = st

        inv = state.refresh_inventory(ex.client)
        held = bare((inv.get("held") or {}).get("name"))
        weapon = next((x for x in _WEAPONS if state.count(x) > 0), held)
        if weapon != held:
            if monotonic() >= deadline:
                return False, stalls
            check_preempted(ex, state, epoch)
            yield rec("equip", ex.equip(weapon, "hand"), item=weapon, slot="hand")
        remaining_swings = 6 if weapon.endswith("_sword") else 10
        hops = 0
        ever_hit = False
        # Rabbits get one short coordinate approach, never the multi-step live chase.
        has_control = not (rabbit or bred_parent) and control_available(ex)
        max_hops = 1 if rabbit else _HUNT_MAX_HOPS

        def in_herd_patch(st, target):
            return herd_origin is None or (
                _daylight_clear(st) and math.dist(herd_origin, target["pos"]) <= _HUNT_CONTROL_RANGE
            )

        sidestep_used = False
        obstacle_hop_used = False
        for _ in range(1 if rabbit else _HUNT_MAX_ROUNDS):
            previous_pos = previous_dist = None
            while monotonic() < deadline:
                st = state.refresh_status(ex.client, max_age_s=0)
                validate(st)
                before = feet_pos(st)
                fresh, near_hostile, rows = self._observe_prey(ex, st, eid)
                if fresh is None or near_hostile:
                    return fresh is None and ever_hit, stalls
                if not (bred_parent or waive_parent_protection) and protects_parent(state, fresh, rows):
                    return False, stalls
                if not in_herd_patch(st, fresh):
                    return False, stalls
                if not _on_ground(st):
                    st = yield from self._settle_hunt_hop(ex, state, st, deadline, validate)
                    if not _on_ground(st):
                        return False, self._hunt_stalls(stalls, before, st)
                    if monotonic() >= deadline:
                        return False, stalls
                    fresh, near_hostile, rows = self._observe_prey(ex, st, eid)
                    if fresh is None or near_hostile:
                        return fresh is None and ever_hit, stalls
                    if not (bred_parent or waive_parent_protection) and protects_parent(state, fresh, rows):
                        return False, stalls
                    if not in_herd_patch(st, fresh):
                        return False, stalls
                    before = feet_pos(st)
                    card_hit("C-145", "首次追击前短暂腾空，踩稳并重扫猎物后继续")
                cur_pos = fresh["pos"]
                dist = math.dist(before, cur_pos)
                if rabbit and dist > _RABBIT_HUNT_RADIUS:
                    return False, stalls
                blocked_hop = False
                if has_control and dist <= _HUNT_CONTROL_RANGE:
                    yield rec("food_hunt_control", entity_id=eid, reason="enter", initial_dist=dist,
                              remaining_s=max(0, deadline - monotonic()))
                    validate(state.snapshot())
                    chase = yield from control_chase_and_strike(
                        ex, state, eid, target_name=bare(fresh["name"]), radius=FOOD_SOURCE_SCAN_RADIUS,
                        abort_on_hostile=True, max_chase_dist=_HUNT_CONTROL_RANGE, deadline=deadline,
                        max_swings=remaining_swings,
                        fallback=False, allow_snapshot=False, allow_sidestep=not sidestep_used,
                        strike_feet_dist=_HUNT_MELEE_RANGE,
                        waive_parent_protection=(bred_parent or waive_parent_protection),
                    )
                    if waive_parent_protection and chase.swings > 0:
                        card_hit("C-1606", "残血近身挥刀同步豁免护种")
                    remaining_swings -= chase.swings
                    sidestep_used |= chase.sidestep_used
                    ever_hit |= chase.hits > 0
                    yield rec("food_hunt_control", entity_id=eid, reason=chase.reason, **chase.trace(deadline))
                    st = state.snapshot()
                    if chase.reason == "unsafe_stance":
                        validate(st, settling=True)
                        st = yield from self._settle_hunt_hop(
                            ex, state, st, deadline, lambda fresh: validate(fresh, settling=True),
                        )
                        validate(state.snapshot(), settling=True)
                        _cool_hunt_prey(state, eid, chase.reason)
                        return False, self._hunt_stalls(stalls, before, st)
                    validate(st)
                    if chase.reason == "unsupported_api":
                        has_control = False
                        continue
                    if chase.reason == "hostile_near":
                        raise Replan(f"终止狩猎：{chase.reason}")
                    if chase.reason == "out_of_range" and not ever_hit:
                        _cool_hunt_prey(state, eid, chase.reason)
                        return False, stalls
                    grounded = _on_ground(st)
                    if grounded and chase.reason in ("blocked", "out_of_range"):
                        cur_pos = chase.target["pos"]
                        end_feet = feet_pos(st)
                        dist = math.dist(end_feet, cur_pos)
                        blocked_hop = (chase.reason == "blocked" and chase.move_steps == 0
                                       and dist > _HUNT_MELEE_RANGE and not obstacle_hop_used)
                    if chase.reason != "out_of_range" and not blocked_hop:
                        if chase.reason in ("blocked", "sidestep_failed"):
                            _cool_hunt_prey(state, eid, chase.reason)
                        elif chase.reason in ("budget", "max_swings", "unconfirmed_damage"):
                            _cool_hunt_prey(state, eid, chase.reason)
                            card_hit("C-1233", f"追击耗尽预算或未确认伤害，冷却当前猎物：{chase.reason}")
                        if chase.reason in ("blocked", "sidestep_failed", "not_arrived"):
                            stalls = self._hunt_stalls(stalls, before, st)
                        elif chase.reason == "missed" and chase.hits <= 0:
                            stalls = self._hunt_stalls(stalls, before, st)
                            if stalls:
                                card_hit("C-400", "低位移的 control 挥空计入捕猎停滞")
                        return chase.killed, 0 if chase.killed else stalls
                    if not grounded:
                        continue  # The next observation must settle and re-scan before a static hop.
                    before = end_feet
                    if not blocked_hop and dist <= _HUNT_CONTROL_RANGE:
                        continue
                if dist <= _HUNT_MELEE_RANGE and eye_to_point_dist(st, cur_pos) <= ENTITY_EYE_REACH:
                    break
                if hops >= max_hops:
                    if not rabbit and not ever_hit:
                        _cool_hunt_prey(state, eid, "max_hops")
                    return False, stalls
                same_snapshot = previous_pos is not None and math.dist(previous_pos, cur_pos) <= _HUNT_REACQUIRE_DIST
                if same_snapshot and not blocked_hop:
                    closing_gap = (not rabbit and not ever_hit and previous_dist is not None
                                   and dist <= previous_dist - _HUNT_MIN_HOP_GAIN
                                   and (dist > _HUNT_CONTROL_RANGE or not has_control))
                    if not closing_gap:
                        if not rabbit and not ever_hit:
                            _cool_hunt_prey(state, eid, "insufficient_reacquire")
                        return False, stalls
                timeout = min(10.0 if dist > _HUNT_FAR_MOVE_DISTANCE else 6.0, deadline - monotonic())
                if timeout <= 0:
                    return False, stalls
                hops += 1
                previous_pos, previous_dist = cur_pos, dist
                res, error = None, None
                check_preempted(ex, state, epoch)
                if blocked_hop:
                    obstacle_hop_used = True
                    if same_snapshot:
                        card_hit("C-703", "近接后实时追击零步受阻，准许未跑远的猎物绕障一次")
                    card_hit("C-478", "实时狩猎零步受阻，向猎物最新坐标绕障一次")
                elif same_snapshot:
                    card_hit("C-822", "上一跳拉近至少 3 格，继续接近未跑远的猎物")
                if rabbit:
                    card_hit("C-724", "近场兔子只向最新坐标短追一次")
                try:
                    card_hit("C-400", "坐标追击用 1 格到达半径，避免在挥刀范围外停步")
                    res = ex.move_to(pos=cur_pos, rng=1, timeout=timeout, retries=0, stop_on=("hurt", "death"),
                                     avoid_recent_stalls=True)
                except Replan as exc:
                    error = failure(exc)[0]
                    if error not in FOOD_MOVE_FAILURES or "抢占" in str(exc):
                        raise
                after = state.refresh_status(ex.client, max_age_s=0)
                yield rec("move_to", res, pos=cur_pos, from_pos=before, to_pos=after.get("pos"),
                          error_code=error, reason="food_hunt_chase")
                check_interrupted(res or {})
                validate(after)
                if not _on_ground(after):
                    after = yield from self._settle_hunt_hop(ex, state, after, deadline, validate)
                    if not _on_ground(after):
                        if blocked_hop:
                            _cool_hunt_prey(state, eid, "blocked")
                        return False, self._hunt_stalls(stalls, before, after)
                    if monotonic() < deadline:
                        card_hit("C-145", "远距坐标追击后短暂腾空，落地后重扫猎物")
                if error == "unreachable_recent":
                    card_hit("C-404", "追击站位近期早停，换猎物且不计作本轮位移失败")
                    if blocked_hop:
                        _cool_hunt_prey(state, eid, "blocked")
                    return False, stalls
                stalls = self._hunt_stalls(stalls, before, after) if error else 0
                if error and (stalls >= _HUNT_STALL_LIMIT or math.dist(before, feet_pos(after)) < 0.05):
                    if blocked_hop:
                        _cool_hunt_prey(state, eid, "blocked")
                    return False, stalls
                # 超时也可能推进；只从新站位重扫，仍受原跳数与总预算限制。
            else:
                return False, stalls
            timeout_ms = min(_HUNT_ATTACK_TIMEOUT_MS, int((deadline - monotonic()) * 1000))
            if timeout_ms < 50:
                return False, stalls
            check_preempted(ex, state, epoch)
            state.foraging_passive = True
            atk_res, atk_err = None, None
            try:
                # §4.6：禁用服务端 GoalFollow，避免绕开两跳预算。
                atk_res = ex.attack(eid, timeout_ms=timeout_ms, chase=False)
            except Replan as exc:
                code = failure(exc)[0]
                if code not in _ATTACK_FAILURES or "抢占" in str(exc):
                    raise
                atk_err = code
            finally:
                state.foraging_passive = False
            if atk_err is not None:
                yield rec("attack", entity_id=eid, error_code=atk_err)
                return atk_err == "no_such_entity" and ever_hit, stalls
            yield rec("attack", atk_res, entity_id=eid)
            check_interrupted(atk_res or {})
            hits = int(atk_res.get("hits") or 0) if isinstance(atk_res, dict) else 0
            if isinstance(atk_res, dict) and atk_res.get("killed") is True:
                return True, stalls
            if hits <= 0:
                stalls = self._hunt_stalls(stalls, before, state.snapshot())
                if stalls:
                    card_hit("C-400", "低位移的站桩 attack 零命中计入捕猎停滞")
                return False, stalls
            ever_hit = True
        if monotonic() >= deadline:
            return False, stalls
        fresh, _, _ = self._observe_prey(ex, state.snapshot(), eid)
        return fresh is None, stalls

    def _hunt_animals(self, ex, state, attempted: set[int], hunted: int, deadline: float,
                      *, before_forage, epoch, seen_prey: set[int], berries_deferred=False, fallback_herd=False):
        if len(attempted) - hunted >= MAX_HUNT_ATTEMPTS or monotonic() >= deadline:
            return hunted, False, None, None
        scope, observed_at = state.world_scope(), monotonic()
        try:
            radius = self.idle_hunt_radius or FOOD_SOURCE_SCAN_RADIUS
            entities = ex.client.get_entities(radius=radius).get("entities") or []
        except ApiError as exc:
            if exc.code == "not_ready":
                raise Replan("世界实体加载尚未就绪（not_ready），请稍后再试") from exc
            raise
        hostiles = [e for e in entities if e.get("type") == "hostile" and e.get("alive") is not False and e.get("pos")]
        st = state.refresh_status(ex.client, max_age_s=0)
        self._validate_hunt_stance(ex, state, st, before_forage, epoch)
        origin = feet_pos(st)
        state.record_entity_observation(scope, observed_at, origin, radius, (), entities)
        if entities and memo_for(state).record_breeding_flocks(entities, dimension=scope[0]).intersection(_FOOD_HERD_TAGS):
            card_hit("C-1343", "原 C-1316：把同时实见的牛羊猪鸡群登记为以后可复扫的食源")
        need_wool = (not fallback_herd and self.idle_hunt_radius is None
                     and not state.count("shears") and self._can_top_up_wool(state, st))
        cooldowns = _hunt_prey_cooldowns(state)
        prey = []
        nearby_prey = {}
        herd_prey = {}

        if state.inventory_dirty and _hunt_crisis_vitals(st):
            state.refresh_inventory(ex.client)
        in_crisis = _hunt_in_crisis(state, st)
        max_height = _hunt_height_limit(in_crisis)

        def scan_prey(*, emergency=False):
            for ent in entities:
                if not _is_food_prey(ent):
                    continue
                name = bare(ent.get("name"))
                rabbit = name == "rabbit"
                try:
                    pos = point3(ent["pos"])
                    dist = math.dist(origin, pos)
                    height = abs(pos[1] - origin[1])
                    if self.idle_hunt_radius is not None and (dist > self.idle_hunt_radius or height > 2):
                        continue
                    if rabbit and dist > _RABBIT_HUNT_RADIUS:
                        card_hit("C-724", "跳过 8 格外的兔子")
                        continue
                    seen_prey.add(ent["id"])
                    # A mapped herd normally gets a breeding attempt; in a crisis, try legal prey first.
                    if (not emergency and (not fallback_herd or in_crisis)
                            and protects_parent(state, ent, entities)):
                        continue
                    if ent["id"] in attempted:
                        continue
                    if ent["id"] in cooldowns:
                        card_hit("C-653", "略过仍在 60 秒冷却内的猎物")
                        continue
                    if not any(math.dist(pos, point3(h["pos"])) <= 8.0 for h in hostiles):
                        if not _within_hunt_height(height, max_height, old_limit=18.0 if emergency else 12.0):
                            if not emergency:
                                card_hit("C-447", f"跳过与站位高差超过 {max_height:g} 格的猎物")
                            continue
                        far = dist > _HUNT_NEAR_RADIUS
                        wool_prey = not emergency and need_wool and dist <= WOOL_RADIUS and wool_sheep(ent)
                        color_rank = sheep_priority(state, ent) if wool_prey else (0, 0)
                        prey.append((rabbit, far, not wool_prey, color_rank, dist, ent["id"], _MEAT_BY_PREY[name]))
                        if fallback_herd and not emergency:
                            herd_prey[ent["id"]] = ent
                        if not emergency and not rabbit and dist <= _HUNT_CONTROL_RANGE and height <= 2:
                            nearby_prey[ent["id"]] = pos
                except Replan:
                    continue

        scan_prey()
        emergency_hunt = in_crisis and not prey
        if emergency_hunt:
            scan_prey(emergency=True)
        herd = set()
        if (self.idle_hunt_radius is None and _daylight_clear(st) and len(nearby_prey) > _BASE_HUNT_ANIMALS
                and not any(math.dist(origin, point3(h["pos"])) < 12 for h in hostiles)):
            herd = {eid for eid, pos in nearby_prey.items() if _standable_cell(ex, pos)}
            if len(herd) <= _BASE_HUNT_ANIMALS:
                herd.clear()
        stalls = 0
        skipped_full_bag = False
        failed_breeding = set()
        for rabbit, _, _, _, _, eid, meat in sorted(prey, key=(lambda row: row[4]) if emergency_hunt else None):
            if (monotonic() >= deadline or hunted >= MAX_HUNT_ANIMALS_PER_RUN
                    or len(attempted) - hunted >= MAX_HUNT_ATTEMPTS):
                break
            if self.idle_hunt_radius is not None and attempted:
                break
            if herd and effective_food_restore(state) >= NEAR_HERD_FOOD_RESTORE:
                break
            if eid in attempted:
                continue
            extra = hunted >= _BASE_HUNT_ANIMALS or self._target_reached(state)
            if extra and (eid not in herd or empty_slot_count(state) == 0 or not _daylight_clear(state.snapshot())):
                continue
            if rabbit and berries_deferred and not self._made_progress(state):
                berries_deferred = False
                yield from self._gather_berries(ex, state, min(deadline, monotonic() + _STATIC_FOOD_BUDGET_S),
                                               local_only=False)
                self._validate_hunt_stance(ex, state, state.snapshot(), before_forage, epoch)
            if rabbit and self._made_progress(state):
                card_hit("C-724", "已有其他补粮进展，跳过候补兔子")
                break
            if state.inventory_dirty:
                state.refresh_inventory(ex.client)
            if emergency_hunt and any(state.count(item) for item in EDIBLE_FOODS):
                break  # Foraging or inventory rechecks may already have found ready food.
            if full_without_pickup_stack(state, (meat,)):
                for aggressive in (False, True):
                    if monotonic() >= deadline or (empty_slot_count(state) or 0) > 0:
                        break
                    self._validate_hunt_stance(ex, state, state.refresh_status(ex.client, max_age_s=0),
                                               before_forage, epoch)
                    try:
                        yield from drop_junk_in_place(ex, state, target_slots=1, aggressive=aggressive,
                                                      stop_on=("hurt", "death"))
                    except DropUnconfirmed:
                        state.refresh_inventory(ex.client)
                        self._validate_hunt_stance(ex, state, state.refresh_status(ex.client, max_age_s=0),
                                                   before_forage, epoch)
                        break  # Never drop another stack on unconfirmed evidence.
                if not empty_slot_count(state):
                    skipped_full_bag = True
                    continue  # A different prey may still have a compatible stack.
                card_hit("C-1069", f"满包无法堆叠 {meat}，狩猎前就地清出拾取槽")
            if rabbit:
                now = monotonic()
                if self._rabbit_deadline is None:
                    self._rabbit_deadline = now + _RABBIT_HUNT_BUDGET_S
                rabbit_deadline = min(deadline, self._rabbit_deadline)
                if now >= rabbit_deadline:
                    card_hit("C-724", "本趟兔子共用的短追时限已到")
                    break
            check_preempted(ex, state, epoch)
            bred_parent = False
            if fallback_herd and not emergency_hunt:
                target = herd_prey[eid]
                species = bare(target["name"])
                if species in failed_breeding:
                    continue
                bred = yield from breed_food_herd(ex, state, target, entities, deadline=deadline)
                if bred is False:
                    failed_breeding.add(species)
                    continue
                if bred is None and protects_parent(state, target, entities):
                    continue
                bred_parent = bred is True
            attempted.add(eid)
            before_drops = {item: state.count(item) for item in _HUNT_DROPS}
            if emergency_hunt:
                card_hit("C-1605", "残血无粮豁免留种限制猎杀救命")
                killed, stalls = yield from self._hunt_single_animal(
                    ex, state, eid, stalls, rabbit_deadline if rabbit else deadline,
                    rabbit=rabbit, waive_parent_protection=True,
                )
                if rabbit and not killed:
                    _cool_hunt_prey(state, eid, "rabbit_short_attempt")
            elif bred_parent:
                killed, stalls = yield from self._hunt_single_animal(
                    ex, state, eid, stalls, deadline, rabbit=rabbit, bred_parent=True,
                )
            elif extra:
                card_hit("C-509", "超过普通狩猎限额，继续捕猎近场安全畜群")
                killed, stalls = yield from self._hunt_single_animal(ex, state, eid, stalls, deadline, herd_origin=origin)
            elif rabbit:
                killed, stalls = yield from self._hunt_single_animal(
                    ex, state, eid, stalls, rabbit_deadline, rabbit=True,
                )
                if not killed:
                    _cool_hunt_prey(state, eid, "rabbit_short_attempt")
            elif self.idle_hunt_radius is not None:
                killed, stalls = yield from self._hunt_single_animal(ex, state, eid, stalls, deadline, herd_origin=origin)
            else:
                killed, stalls = yield from self._hunt_single_animal(ex, state, eid, stalls, deadline)
            if stalls >= _HUNT_STALL_LIMIT:
                return hunted, True, False, None
            if not killed:
                if bred_parent or not dry_combat_stance(state.snapshot()):
                    break  # 落地复核未恢复干燥站位，不派发下一只猎物。
                continue
            yield from collect_visible_drops(ex, state, _HUNT_DROPS, deadline=deadline, radius=8, max_targets=3)
            state.refresh_inventory(ex.client)
            gained = {item: delta for item, qty in before_drops.items() if (delta := state.count(item) - qty) > 0}
            if gained:
                card_hit("C-145", "狩猎后已确认肉、羊毛或皮革入包")
                if wool := sum(gained.get(item, 0) for item in _WOOLS):
                    yield wool_pickup(state, wool, eid, "food_hunt")
            yield rec("food_hunt_pickup", entity_id=eid, gained=gained)
            hunted += 1
            if fallback_herd:
                if meat in gained:
                    card_hit("C-1586", f"沿畜群线索到达，实收一只远处猎物的 {meat}")
                break
            if emergency_hunt:
                break  # One emergency kill, then hand control back to food preparation.
        if skipped_full_bag and not hunted:
            card_hit("C-1343", "原 C-1248：有合法猎物但清包后仍无拾取槽，按背包变化挂起")
            raise EnvBlocked(
                "背包已满，无法拾取猎物掉落", missing_predicate="inventory:space",
                searched_volume="本轮可狩猎动物和同类肉堆叠", wake_on="inventory_changed",
            )
        # A full response may hide more animals; even unhuntable animals keep the landmark valid.
        empty_food_scan = origin if len(entities) < _FOOD_SCAN_ENTITY_LIMIT and not any(
            bare(ent.get("name")) in PASSIVE_FOOD_MOBS and ent.get("alive") is not False for ent in entities
        ) else None
        return hunted, False, not entities, empty_food_scan

    def _top_up_wool(self, ex, state, deadline, *, attempted=None, hunted=0):
        if monotonic() >= deadline or hunted >= _BASE_HUNT_ANIMALS:
            return
        st = state.snapshot()
        if self._can_top_up_wool(state, st):
            excluded = (attempted or set()) | _hunt_prey_cooldowns(state).keys()
            yield from gather_bed_wool(
                ex, state, st, deadline, dedicated=False, weapon=wool_weapon(state, allow_shears=False),
                settle_hop=self._settle_hunt_hop, attempted=excluded,
                max_failures=MAX_HUNT_ATTEMPTS - (len(attempted or ()) - hunted),
                max_kills=_BASE_HUNT_ANIMALS - hunted,
            )

    def _craft_hay(self, ex, state, deadline: float):
        from .home_room import HomeWorkUnavailable, active_home, allow_home_work_fallback, ensure_home_fixture

        if (self._food_craft_space_error or not _hay_restore(state) or self._target_reached(state)
                or monotonic() >= deadline):
            return
        if state.count("wheat") < 3 and not (yield from self._try_food_craft(ex, state, "wheat", deadline=deadline)):
            return
        if monotonic() >= deadline:
            return

        def bake_at(pos):
            while monotonic() < deadline and not self._target_reached(state):
                if state.count("wheat") < 3:
                    if not state.count("hay_block"):
                        break
                    if not (yield from self._try_food_craft(ex, state, "wheat", deadline=deadline)) or monotonic() >= deadline:
                        break
                if not (yield from self._try_food_craft(ex, state, "bread", deadline=deadline, table_pos=pos)):
                    break

        attempted = set()
        st = state.snapshot()
        room = active_home(state, st)
        inside_home = room is not None and room.contains(st.get("pos"))
        if room is not None:
            table = room.crafting_table
            attempted.add(table)
            if not inside_home:
                card_hit("C-1337", "不在室内据点，继续现场选台制作面包")
            elif not craft_table_cooling(state, table):
                try:
                    pos = yield from ensure_home_fixture(ex, state, room, "crafting_table")
                except HomeWorkUnavailable as exc:
                    allow_home_work_fallback(ex, state, room, exc)
                    pos = None
                    inside_home = False
                if pos is not None and monotonic() < deadline:
                    card_hit("C-1241", "复用固定居所工作台制作面包")
                    yield from bake_at(pos)
                    return
        for remembered in (True, False):
            for pos in _find_station_candidates(
                ex, state, "crafting_table", ("crafting_table",), self.name, deadline=deadline, remembered=remembered,
                available=lambda cell: cell not in attempted and not craft_table_cooling(state, cell),
            ):
                attempted.add(pos)
                if (yield from _reach_block(
                    ex, state, pos, STATION_EYE_REACH, deadline=deadline, station_cache_key=self.name,
                )):
                    yield from bake_at(pos)
                    return
        if inside_home or monotonic() >= deadline:
            return
        try:
            yield from temp_station(ex, state, state.snapshot(), work=bake_at, reuse=False, use_home=False)
        except TempStationUnavailable as exc:
            if exc.nearby_hostile:
                raise

    def _try_food_craft(self, ex, state, item, *, deadline, table_pos=None):
        before = state.count(item)
        scope, epoch = state.world_scope(), ex._preempt_epoch
        for attempt in range(2):
            try:
                gained = yield from craft_item_verified(ex, state, item, table_pos=table_pos)
            except Replan as exc:
                code, extra = failure(exc)
                if (code not in {"need_crafting_table", "no_window", "missing_ingredients", "inventory_full"}
                        or extra.get("interrupted_by") or extra.get("dimension_changed")
                        or extra.get("cause") in ("hurt", "death") or "抢占" in str(exc)):
                    raise
                yield rec("craft", item=item, count=1, error_code=code)
                if code != "inventory_full":
                    return False
                _refresh_inv(ex, state)
                check_preempted(ex, state, epoch)
                if state.world_scope() != scope:
                    raise Replan("补粮合成期间切换了世界或会话") from exc
                if state.count(item) > before:
                    return True  # A full-bag reply may include a confirmed partial gain (§4.8).
                reported_gain = extra.get("gained")
                if attempt == 0 and not (type(reported_gain) is int and reported_gain > 0):
                    for aggressive in (False, True):
                        if (empty_slot_count(state) or 0) > 0 or monotonic() >= deadline:
                            break
                        try:
                            yield from drop_junk_in_place(ex, state, target_slots=1, aggressive=aggressive,
                                                          protected=("rotten_flesh",), stop_on=("hurt", "death"))
                        except DropUnconfirmed:
                            break  # Do not discard more on the strength of an unconfirmed drop.
                    check_preempted(ex, state, epoch)
                    if state.world_scope() != scope:
                        raise Replan("补粮清包期间切换了世界或会话") from exc
                    if (empty_slot_count(state) or 0) > 0 and monotonic() < deadline:
                        card_hit("C-1136", f"合成 {item} 报满包后确认有空槽，原地重试一次")
                        continue
                food = "面包" if item == "bread" else "小麦"
                self._food_craft_space_error = f"合成{food}时背包已满，等待背包腾出产物空间"
                return False
            if item == "bread" and not gained:
                card_hit("C-458", "面包未确认入包，停止余下合成批次")
            if item == "wheat" and gained:
                card_hit("C-1586", "拆干草块后确认小麦入包，作为面包原料")
            return gained > 0

    def _gather_hay_and_berries(self, ex, state, deadline: float, *, hay_only=False, berries_only=False, local_only=False):
        """Finish a nearby hay pile once started; the stock cap is a gate, not a mid-pile cutoff."""
        from .safety_escape import eject_from_contact_hazard

        # Never harvest from inside a berry bush or beside a cactus/fire.
        if (yield from eject_from_contact_hazard(ex, state, force=True, feet_only=True)):
            card_hit("C-1514", "采集前先离开脚下的浆果丛或伤害方块")
        prior = state.snapshot()
        origin = feet_pos(prior)
        dim, cache = _state_dim(prior), voxel_cache_for(state)
        epoch = ex._preempt_epoch
        hay_gathered = 0
        tried = set()
        portion_target = self.args["target_cooked"]
        types = ("sweet_berry_bush",) if berries_only else ("hay_block",)
        while monotonic() < deadline:
            scan = scan_blocks(ex, state, types, radius=_STATIC_FOOD_RADIUS if berries_only else _HAY_RADIUS,
                               limit=32, skill_name=_STATIC_FOOD_KEY, verify=False)
            if scan["ready"] is False:
                raise Replan("世界区块加载尚未就绪（not_ready），暂无法扫描干草块或浆果丛")
            st = state.snapshot()
            candidates = sorted(scan["blocks"], key=lambda b: (b["name"] != "hay_block", eye_to_block_dist(st, b["pos"])))
            prior_hay = hay_gathered
            for blk in candidates:
                if monotonic() >= deadline:
                    return
                pos, name = blk["pos"], blk["name"]
                cell = tuple(pos)
                if cell in tried:
                    continue
                is_hay = name == "hay_block"
                restore = effective_food_restore(state)
                if is_hay:
                    if (hay_gathered >= _MAX_HAY_PER_SWEEP or math.dist(origin, cell) > _HAY_RADIUS
                            or (not portion_target and not hay_gathered
                                and restore + _hay_restore(state) >= HIGH_DENSITY_FOOD_RESTORE)):
                        continue
                elif restore >= _BERRY_RESTORE:
                    continue
                tried.add(cell)
                if not is_hay and not self._ripe_berry(ex, pos):
                    cache.mark_unreachable(_STATIC_FOOD_KEY, pos, dimension=dim, ttl_s=_STATIC_FOOD_RETRY_S)
                    continue
                reach = DIG_EYE_REACH if is_hay else STATION_EYE_REACH
                check_preempted(ex, state, epoch)
                if (yield from _reach_block(ex, state, pos, reach, deadline=deadline, local_only=is_hay or local_only)):
                    now = state.refresh_status(ex.client, max_age_s=0)
                    self._validate_hunt_stance(ex, state, now, prior, epoch)
                    if (not _on_ground(now) or is_night_shelter_window(now)
                            or (hay_only and not _roadside_hay_ready(state, now))):
                        return
                    x, y, z = block_cell(now["pos"])
                    if is_hay:
                        if cell in ((x, y - 1, z), (x, y, z)):
                            continue  # Keep footing through the sweep.
                        block = observe_block(ex, pos, force=True)
                        if bare(block.get("name")) != name or block.get("diggable") is False:
                            if bare(block.get("name")) != name:
                                memo_for(state).forget_seen("structure", pos, dimension=dim)
                            continue
                    elif not self._ripe_berry(ex, pos):
                        cache.mark_unreachable(_STATIC_FOOD_KEY, pos, dimension=dim, ttl_s=_STATIC_FOOD_RETRY_S)
                        continue
                    if monotonic() >= deadline:
                        return
                    check_preempted(ex, state, epoch)
                    item = "hay_block" if is_hay else "sweet_berries"
                    if state.inventory_dirty:
                        state.refresh_inventory(ex.client)
                    if full_without_pickup_stack(state, (item,)):
                        for aggressive in (False, True):
                            if aggressive:
                                card_hit("C-1153", f"常规清包后仍无 {item} 拾取空间，改用紧急配额")
                            yield from drop_junk_in_place(
                                ex, state, target_slots=1, aggressive=aggressive,
                                protected=_EMERGENCY_DROP_FOODS, stop_on=("hurt", "death"),
                            )
                            check_preempted(ex, state, epoch)
                            if monotonic() >= deadline:
                                return
                            latest = state.refresh_status(ex.client, max_age_s=0)
                            self._validate_hunt_stance(ex, state, latest, prior, epoch)
                            if (not _on_ground(latest) or is_night_shelter_window(latest)
                                    or (hay_only and not _roadside_hay_ready(state, latest))
                                    or block_cell(latest["pos"]) != (x, y, z)
                                    or not can_reach_block(ex, latest, pos, reach=reach)):
                                raise Replan("清包后已不在安全的近场采食站位")
                            if not full_without_pickup_stack(state, (item,)):
                                break
                        else:
                            card_hit("C-1114", f"发现可采集的 {name} 但背包仍满，挂起而不冷却食源")
                            raise EnvBlocked(
                                f"背包已满，无法拾取 {item}", missing_predicate="inventory:space",
                                searched_volume=f"采集点 {cell} 与当前背包", wake_on="inventory_changed",
                            ) from ApiError("inventory_full")
                        card_hit("C-1114", f"采集 {name} 前确认清包已腾出拾取空间")
                    before, ordinary_stock = state.count(item), self._food_stock(state)
                    action = (lambda: ex.dig(pos, collect=True)) if is_hay else (lambda: ex.interact(pos=pos))
                    if (yield from _try_harvest("dig" if is_hay else "interact", action, pos)):
                        if is_hay:
                            hay_gathered += 1
                            memo_for(state).forget_seen("structure", pos, dimension=dim)
                            cache.invalidate(pos, dimension=dim)
                        _refresh_inv(ex, state)
                        if state.count(item) <= before and not hay_only:
                            yield from collect_visible_drops(ex, state, {item}, deadline=deadline, radius=8, max_targets=1)
                        if state.count(item) > before:
                            if is_hay:
                                if not hay_only and not portion_target and ordinary_stock + _hay_restore(state) - _HAY_RESTORE >= self._target:
                                    card_hit("C-509", "达到常规补粮目标后继续收干草")
                            else:
                                card_hit("C-701", "采成熟浆果补齐备选食物")
                                if ordinary_stock >= self._target:
                                    card_hit("C-509", "超过普通补粮目标后继续采成熟浆果")
                            continue
                cache.mark_unreachable(_STATIC_FOOD_KEY, pos, dimension=dim, ttl_s=_STATIC_FOOD_RETRY_S)
            if hay_gathered == prior_hay or hay_gathered >= _MAX_HAY_PER_SWEEP:
                break

    @staticmethod
    def _ripe_berry(ex, pos):
        block = observe_block(ex, pos, force=True)
        if bare(block.get("name")) != "sweet_berry_bush":
            return False
        age = (block.get("properties") or {}).get("age")
        return age in (2, 3, "2", "3") if age is not None else block.get("mature") is True


    def _gather_local_wheat(self, ex, state, deadline, *, camp=None):
        """Work a safe field and turn any harvested wheat into edible bread."""
        seeds = state.count("wheat_seeds") > 0
        if (not self._food_craft_space_error
                and (self.wheat_revisit or not food_source_cooling(state, "wheat", inputs=seeds))
                and monotonic() < deadline):
            bread = state.count("bread")
            epoch, scope = ex._preempt_epoch, state.world_scope()
            wheat_failed = field_seen = False
            try:
                planted, field_seen = yield from farm_food_wheat(ex, state, deadline=deadline, camp=camp)
                self._planted_wheat |= planted
            except Replan as exc:
                code, extra = failure(exc)
                status = state.snapshot()
                message = str(exc)
                if (isinstance(exc, SeedWorkInterrupted) or ex._preempt_epoch != epoch
                        or (state.safety_intent or {}).get("severity") == "urgent" or state.world_scope() != scope
                        or status.get("ready") is False or status.get("alive") is False
                        or code in ("interrupted", "not_connected", "not_ready", "wrong_server", "dead",
                                    "death_loop_cooldown", "safety_preempted", "session_interrupted")
                        or extra.get("dimension_changed") or extra.get("interrupted_by")
                        or extra.get("cause") in ("hurt", "death")
                        or "抢占" in message or message.startswith(("safety_preempted", "session_interrupted"))):
                    raise
                wheat_failed = True
                if (self._planted_wheat
                        or not isinstance(exc, (EnvBlocked, LocalMoveMiss, CraftWindowFault, EmptyCraftReceipt))):
                    card_hit("C-810", "小麦作业的重规划转为食源冷却，继续尝试其他食源")
            else:
                try:
                    yield from self._craft_hay(ex, state, deadline)
                except (EnvBlocked, LocalMoveMiss, CraftWindowFault, EmptyCraftReceipt):
                    pass
            if state.count("bread") > bread:
                card_hit("C-701", "收麦合成面包入包")
                card_hit("C-1586", "小麦食源合成的面包已入包")
                return
            wheat_available = field_seen or seeds or self._planted_wheat
            if ((self.wide_search and wheat_available)
                    or (not self.wide_search and not self.args["convert_only"]
                        and (wheat_failed or not self._planted_wheat))):
                cool_food_source(state, "wheat", inputs=state.count("wheat_seeds") > 0)
                if self.wide_search and wheat_available:
                    card_hit("C-969", "小麦未增加面包，冷却本地麦源并切换")

    def _gather_local_kelp(self, ex, state, deadline):
        if (self.args["cook"] and not self.args["convert_only"]
                and monotonic() < deadline and not food_source_cooling(state, "kelp")
                and not state.count("kelp") and _has_cooking_fuel(state)):
            yield from harvest_shore_kelp(ex, state, deadline=deadline)
            if state.count("kelp"):
                yield from self._cook_food(ex, state, deadline, input_item="kelp")
            if not self._made_progress(state):
                cool_food_source(state, "kelp")

    def _try_food_fishing(self, ex, state, deadline):
        prior, epoch = state.snapshot(), ex._preempt_epoch
        try:
            yield from fish_for_food(ex, state, deadline=deadline)
        except (FishFoodUnavailable, EnvBlocked, LocalMoveMiss, CraftWindowFault, EmptyCraftReceipt):
            after = state.refresh_status(ex.client, max_age_s=0)
            self._validate_hunt_stance(ex, state, after, prior, epoch)
            if not self.covered_fishing and is_night_shelter_window(after):
                raise Replan("补粮钓鱼期间进入夜间避险窗口")
            cool_food_source(state, "fish", inputs=state.count("fishing_rod") > 0)
            return False
        return True

    def _gather_berries(self, ex, state, deadline, *, local_only):
        if (not self.args["target_cooked"] and not food_source_cooling(state, "berries")
                and monotonic() < deadline):
            before = state.count("sweet_berries")
            yield from self._gather_hay_and_berries(ex, state, deadline, berries_only=True, local_only=local_only)
            if state.count("sweet_berries") <= before:
                cool_food_source(state, "berries")

    def _gather_apples(self, ex, state, deadline):
        if not food_source_cooling(state, "apple") and monotonic() < deadline:
            before = state.count("apple")
            yield from harvest_oak_apples(ex, state, deadline=deadline)
            if state.count("apple") <= before:
                cool_food_source(state, "apple")

    def _wide_food_rings(self, ex, state, st, deadline, *, epoch):
        origin = feet_pos(st)
        cooled = _hunt_prey_cooldowns(state)
        inner = FOOD_SOURCE_SCAN_RADIUS
        for radius in _WIDE_FOOD_RINGS:
            if monotonic() >= deadline:
                return
            latest = state.refresh_status(ex.client, max_age_s=0)
            self._validate_hunt_stance(ex, state, latest, st, epoch)
            if latest.get("is_day") is False or is_night_shelter_window(latest):
                raise Replan("宽域补粮期间进入夜间避险窗口")
            current = feet_pos(latest)
            if block_cell(current) != block_cell(origin):
                # The server centers each query on current feet, not the previous ring's origin.
                origin, inner = current, -1
            entities = (ex.client.get_entities(radius=radius, types=list(PASSIVE_FOOD_MOBS)).get("entities") or ()
                        if radius <= _WIDE_ANIMAL_RADIUS else ())
            blocks = ex.client.find_blocks(types=["hay_block", "sweet_berry_bush"], radius=radius, limit=64,
                                           properties=None, mature=None).get("blocks") or ()
            latest = state.refresh_status(ex.client, max_age_s=0)
            self._validate_hunt_stance(ex, state, latest, st, epoch)
            if is_night_shelter_window(latest):
                raise Replan("宽域补粮期间进入夜间避险窗口")
            card_hit("C-969", f"近场无可用食物，完成 {radius} 格环带扫描")
            max_height = _hunt_height_limit(_hunt_in_crisis(state, latest))
            targets = [
                (row["pos"], bare(row["name"])) for row in entities
                if _is_food_prey(row) and bare(row["name"]) != "rabbit" and row["id"] not in cooled
                and inner < math.dist(origin, row["pos"]) <= radius
                and _within_hunt_height(abs(row["pos"][1] - origin[1]), max_height)
            ]
            targets.extend(
                (row["pos"], bare(row["name"])) for row in blocks
                if row.get("pos") and (bare(row["name"]) == "hay_block" or row.get("mature") is not False)
                and (
                    (_HAY_RADIUS if bare(row["name"]) == "hay_block" else _STATIC_FOOD_RADIUS)
                    if inner == FOOD_SOURCE_SCAN_RADIUS else inner
                ) < math.dist(origin, row["pos"]) <= radius
            )
            yield radius, targets
            inner = radius

    def _follow_food_landmark(self, ex, state, st, deadline: float, *, epoch, rings=False, empty_food_scan=None):
        """Try memory or live rings; a memory move never consumes the live search."""
        dim = _state_dim(st)
        if (dim != "overworld" or is_night_shelter_window(st) or not food_hunt_stance_ready(st)
                or deadline - monotonic() <= _STRIDE_RESERVE_S):
            return None
        origin_status = st
        memo, cache = memo_for(state), voxel_cache_for(state)
        wide = self.wide_search

        if rings:
            move_deadline = deadline - _WIDE_FOOD_FALLBACK_RESERVE_S
            groups = self._wide_food_rings(ex, state, st, move_deadline, epoch=epoch)
        else:
            if memo.landmarks("rabbit", dimension=dim):
                card_hit("C-724", "不向台账中的兔子旧坐标赶路")
            groups = ((None, [(cell, kind) for kind in _FOOD_LANDMARK_KINDS if kind != "rabbit"
                              for cell in memo.landmarks(kind, dimension=dim)]),)
            move_deadline = min(
                deadline - (_WIDE_FOOD_FALLBACK_RESERVE_S if wide else _STRIDE_RESERVE_S),
                monotonic() + (2 * _WIDE_FOOD_LEG_S if self.surface_stock else _FOOD_LANDMARK_MOVE_BUDGET_S),
            )
        last_radius = None
        for last_radius, sources in groups:
            origin = feet_pos(st)
            max_height = _hunt_height_limit(_hunt_in_crisis(state, st)) if wide else None
            candidates = {}
            for pos, kind in sources:
                cell = block_cell(pos)
                if cell in candidates or cache.is_unreachable(_FOOD_LANDMARK_KEY, cell, dimension=dim):
                    continue
                if (wide and kind in ("hay_block", "sweet_berry_bush")
                        and cache.is_unreachable(_STATIC_FOOD_KEY, cell, dimension=dim, stance_cell=block_cell(origin))):
                    continue
                x, y, z = cell
                target = (x + 0.5, y, z + 0.5)
                distance = math.dist(origin, target)
                animal = kind in _FOOD_ANIMAL_LANDMARKS
                limit = _WIDE_ANIMAL_RADIUS if animal else _FOOD_LANDMARK_RADIUS
                if distance > limit:
                    continue
                if max_height is not None:
                    if animal:
                        if not _within_hunt_height(abs(pos[1] - origin[1]), max_height):
                            continue
                    elif abs(y - origin[1]) > _WIDE_NON_ANIMAL_MAX_HEIGHT_DELTA:
                        continue
                candidates[cell] = distance, target, kind
            nearest = sorted(candidates, key=lambda cell: (wide and candidates[cell][2] == "village", candidates[cell][0]))
            max_tries = 1 if wide and not rings else _FOOD_LANDMARK_MAX_TRIES
            for anchor in nearest[:max_tries]:
                if monotonic() >= move_deadline or not food_hunt_stance_ready(st):
                    return None
                self._validate_hunt_stance(ex, state, st, origin_status, epoch)
                _, target, kind = candidates[anchor]
                remembered_animal = not rings and kind in _FOOD_ANIMAL_LANDMARKS
                origin = feet_pos(st)
                distance = math.dist(origin, target)
                if remembered_animal and distance > 64 and st.get("is_day") is not True:
                    continue
                if rings and distance <= 3:
                    return _FoodLandmarkLeg(dim, anchor, kind)
                if distance > (3.0 if wide else 2.0):
                    if not wide and distance > _FOOD_LANDMARK_LEG:
                        fraction = _FOOD_LANDMARK_LEG / distance
                        target = tuple(a + (b - a) * fraction for a, b in zip(origin, target))
                    far_herd = wide and remembered_animal and distance > 64
                    for leg in range(2 if rings or far_herd else 1):
                        timeout = move_deadline - monotonic()
                        if far_herd and not _daylight_clear(st):
                            raise Replan("远畜群补给已失去白天十二格安全窗口")
                        if timeout <= 0:
                            break
                        allow_direct = (distance <= DIRECT_SEGMENT_RETRY_RANGE
                                        and abs(target[1] - st["pos"][1]) <= 6)
                        if allow_direct:
                            card_hit("C-902", "干地短段允许分段受阻后尝试一次直达")
                        if distance > 64 and remembered_animal:
                            card_hit("C-1343", f"原 C-1316：白天朝六十四格外已记 {kind} 畜群推进并复扫")
                        if leg:
                            card_hit("C-969", f"复核为干地且仍在近场外，接力推进到 {kind}")
                        elif wide:
                            source = "实测环带" if rings else "食物台账"
                            card_hit("C-969", f"从{source}选择 {kind}，分段推进 {distance:.0f} 格")
                        else:
                            card_hit("C-456", f"近场无食源，朝台账食物地标 {anchor} 推进一段")
                        approach_deadline = move_deadline if wide else None
                        result = yield from move_or_fallback(
                            ex, state, target, purpose="food_landmark", rng=3 if wide else 2,
                            timeout=min(timeout, _WIDE_FOOD_LEG_S) if rings or far_herd else timeout,
                            allow_edits=False, allow_direct_after_segments=allow_direct,
                            move_fields={"reason": "food_landmark"}, deadline=approach_deadline,
                        )
                        after = state.refresh_status(ex.client, max_age_s=0)
                        self._validate_hunt_stance(ex, state, after, origin_status, epoch)
                        if is_night_shelter_window(after) or (far_herd and after.get("is_day") is not True):
                            raise Replan("地标补粮期间进入夜间避险窗口")
                        moved = block_cell(after["pos"]) != block_cell(st["pos"])
                        st = after
                        if not rings:
                            remaining = math.dist(feet_pos(st), target)
                            if (far_herd and leg == 0 and remaining > _WIDE_FOOD_HUNT_HANDOFF
                                    and moved and distance - remaining >= _HUNT_MIN_HOP_GAIN):
                                distance = remaining
                                continue
                            if moved or leg:
                                return _FoodLandmarkLeg(dim, anchor, kind, remembered_animal, not result.get("ok"))
                            break
                        remaining = math.dist(feet_pos(st), target)
                        handoff = (_HAY_RADIUS - 1 if kind == "hay_block" else
                                   _STATIC_FOOD_RADIUS - 1 if kind == "sweet_berry_bush" else
                                   _WIDE_FOOD_HUNT_HANDOFF)
                        if remaining <= handoff:
                            return _FoodLandmarkLeg(dim, anchor, kind)
                        if not moved or distance - remaining < _HUNT_MIN_HOP_GAIN:
                            break
                        distance = remaining
                if remembered_animal:
                    self._cool_food_landmark(
                        state, _FoodLandmarkLeg(dim, anchor, kind, remembered_animal=True), feet_pos(st),
                        empty_food_scan, approach_miss=True, prune_nearby=False,
                    )
                    card_hit("C-902", f"食物地标 {anchor} 未带来换格，立即冷却并换目标或外迁")
                    continue
                cache.mark_unreachable(_FOOD_LANDMARK_KEY, anchor, dimension=dim, ttl_s=_FOOD_LANDMARK_RETRY_S)
                card_hit("C-969", f"食源 {anchor} 未进入复扫范围，冷却至少 300 秒并换目标")
                if not rings:
                    card_hit("C-902", f"食物地标 {anchor} 未带来换格，立即冷却并换目标或外迁")
        if last_radius == _WIDE_FOOD_RINGS[-1]:
            card_hit("C-969", "无可用宽域目标，切换小麦、海带或钓鱼")
        return None

    @staticmethod
    def _cool_food_landmark(state, landmark, landmark_stop, confirmed_empty_origin, *,
                           approach_miss=False, prune_nearby=True):
        dim, anchor, kind = landmark.dimension, landmark.anchor, landmark.kind
        x, y, z = anchor
        anchor_stance = (x + 0.5, y, z + 0.5)
        retry_s = _FOOD_LANDMARK_RETRY_S
        if math.dist(landmark_stop, anchor_stance) <= _FOOD_LANDMARK_CONFIRM_DIST:
            if kind == "village":
                card_hit("C-914", "接近村庄后未获食，保留建筑地标并冷却 300 秒")
            elif (kind in _FOOD_ANIMAL_LANDMARKS and confirmed_empty_origin is not None
                  and math.dist(confirmed_empty_origin, anchor_stance) <= _FOOD_LANDMARK_PRUNE_RADIUS):
                memo = memo_for(state)
                if prune_nearby:
                    stale_cells = {
                        (bx, by, bz)
                        for animal_kind in _FOOD_ANIMAL_LANDMARKS
                        for bx, by, bz in memo.landmarks(animal_kind, dimension=dim)
                        if math.dist(confirmed_empty_origin, (bx + 0.5, by, bz + 0.5)) <= _FOOD_LANDMARK_PRUNE_RADIUS
                    }
                    if stale_cells:
                        memo.forget_landmarks(_FOOD_ANIMAL_LANDMARKS, stale_cells, dimension=dim)
                        if misses := _FOOD_ANIMAL_APPROACH_MISSES.get(state):
                            misses.difference_update((dim, cell) for cell in stale_cells)
                        card_hit("C-1018", f"按空扫站位清除 40 格内 {len(stale_cells)} 个动物地标格")
                    card_hit("C-914", f"复扫确认 {anchor} 附近无动物，清理台账并冷却 600 秒")
                else:
                    memo.remove_landmarks(_FOOD_ANIMAL_LANDMARKS, anchor, dimension=dim, radius=0)
                    landmark.clear_miss(state)
                    card_hit("C-1019", f"动物地标 {anchor} 未换格且近处空扫，清理并冷却 600 秒")
                retry_s = _FOOD_EMPTY_ANIMAL_RETRY_S
        if approach_miss and landmark.remembered_animal and retry_s != _FOOD_EMPTY_ANIMAL_RETRY_S:
            key = dim, anchor
            misses = _FOOD_ANIMAL_APPROACH_MISSES.get(state)
            if misses is not None and key in misses:
                memo_for(state).remove_landmarks(_FOOD_ANIMAL_LANDMARKS, anchor, dimension=dim, radius=0)
                misses.remove(key)
                retry_s = _FOOD_EMPTY_ANIMAL_RETRY_S
                card_hit("C-1019", f"动物地标 {anchor} 连续两次接近未获食，清理并冷却 600 秒")
            else:
                if misses is None:
                    misses = _FOOD_ANIMAL_APPROACH_MISSES[state] = set()
                misses.add(key)
                retry_s = _FOOD_ANIMAL_APPROACH_RETRY_S
                card_hit("C-1019", f"动物地标 {anchor} 首次接近受阻未获食，冷却 180 秒")
        voxel_cache_for(state).mark_unreachable(_FOOD_LANDMARK_KEY, anchor, dimension=dim, ttl_s=retry_s)
        card_hit("C-456", f"食物地标 {anchor} 接近后未获食，退避 {retry_s:g} 秒")
        if retry_s == _FOOD_LANDMARK_RETRY_S and kind != "village":
            card_hit("C-969", f"食源 {anchor} 复扫无收获，冷却 300 秒")

    def run(self, ex, state):
        from .home_room import active_home, sealed_home_at_stance

        dedicated = self.args["for_wool"]
        wide = self.wide_search
        scope = state.world_scope()
        deadline = monotonic() + (_WOOL_BUDGET_S if dedicated else _WIDE_FOOD_BUDGET_S if wide else _FOOD_BUDGET_S)
        st = state.refresh_status(ex.client, max_age_s=0)
        if st.get("ready") is False or st.get("alive") is False:
            raise Replan("角色未就绪，暂停补粮")
        home_sealed = sealed_home_at_stance(ex, state, active_home(state, st), st)
        if wide and ((state.hp < 6 and not self.allow_low_hp) or not food_hunt_stance_ready(st)
                     or st.get("is_day") is False or is_night_shelter_window(st)):
            raise Replan("已不在安全的白天站位，停止宽域补粮")
        _refresh_inv(ex, state)
        self._before_hay_restore = _hay_restore(state)
        self._food_craft_space_error = ""
        if self.args["hay_only"]:
            if (self.args["shelter_only"] or home_sealed or dedicated or not _nearby_hay_seen(state, st)
                    or shelter_at_stance(state, st) is not None or is_underground_in_mine(ex, state)):
                raise Replan("没有已确认的安全近场干草采集机会")
            yield from self._gather_hay_and_berries(
                ex, state, min(deadline, monotonic() + _STATIC_FOOD_BUDGET_S), hay_only=True,
            )
            if _hay_restore(state) <= self._before_hay_restore:
                raise EnvBlocked("近场干草未能收获，继续主线", missing_predicate="nearby_hay",
                                 searched_volume="16 格内暴露干草", wake_on="cooldown",
                                 retry_after_s=_STATIC_FOOD_RETRY_S)
            card_hit("C-509", "底仓规则之外仅顺手收入已知近场干草")
            return
        self._before_wool = wool_total(state)
        if dedicated:
            source = self.args["bed_source"]
            if source != "sheep":
                if state.world_scope() != scope or bed_preparation_source(state, st) != source:
                    raise Replan("床料来源已变化，按当前世界重新规划")
                if source == "string":
                    self._before_white_wool = state.count("white_wool")
                    card_hit("C-1343", "原 C-1298：复核预留线材，合成白色备床羊毛")
                    yield from craft_string_wool(ex, state, st)
                else:
                    from .village_run import collect_village_bed

                    card_hit("C-1343", "原 C-1298：沿实见村庄床地标获取床")
                    yield from collect_village_bed(ex, state, st)
                return
            weapon = wool_weapon(state, allow_shears=False)
            if not self.args["hunt"] or self.args["shelter_only"] or home_sealed or not (weapon or state.count("shears")):
                raise Replan("专程备羊毛需要启用狩猎、携带武器或剪刀且不在避难所内")
            if needs_wool_for_bed(state) or nearby_wool_top_up(state, st):
                yield from gather_bed_wool(ex, state, st, deadline, dedicated=True, weapon=weapon,
                                           settle_hop=self._settle_hunt_hop)
            return
        if not self.args["cook"] or self.args["hunt"]:
            self._before_restore = inventory_food_restore(state)
        before_direct_food = _direct_food_restore(state) if self.args["cook"] and self.args["hunt"] else 0
        self._before_cooked, self._loaded_furnace = cooked_food_count(state), False
        self._planted_wheat = False
        self._emergency_food_collected = False
        self._temp_furnace_miss = None
        self._lease_pickup_failure = ""
        self._lease_unreachable = False
        self._window_deferred = False
        if self.args["convert_only"]:
            # 只兑现随身小麦/干草/海带，不播种、不外迁、不冷却本地食源。
            yield from self._cook_food(ex, state, deadline, defer_if_blocked=True, home_sealed=home_sealed)
            if self._made_progress(state):
                return
            yield from self._craft_hay(ex, state, deadline)
            if self._made_progress(state):
                return
            card_hit("C-1515", "随身小麦/海带未能变成即食食物，挂起至背包变化")
            raise EnvBlocked(
                "随身小麦、干草或海带未能制成可食用食物", missing_predicate="carried_food_conversion",
                searched_volume="背包小麦、干草、海带与近场工作台或熔炉",
                wake_on="cell_or_inventory_changed",
            )
        portion_target = self.args["target_cooked"]
        if self.wheat_revisit:
            camp = food_wheat_return_anchor(state, st)
            if home_sealed or camp is None or not self.can_start(state):
                raise Replan("营地麦田复查的安全条件已变化")
            if not food_wheat_due(state, st):
                epoch = ex._preempt_epoch
                deadline = monotonic() + _WIDE_FOOD_BUDGET_S
                x, y, z = camp
                yield from move_or_fallback(
                    ex, state, (x + 0.5, y, z + 0.5), purpose="food_wheat_return", rng=2,
                    timeout=_WIDE_FOOD_LEG_S, allow_edits=False, deadline=deadline - _STRIDE_RESERVE_S,
                    move_fields={"reason": "food_wheat_return"},
                )
                current = state.refresh_status(ex.client, max_age_s=0)
                self._validate_hunt_stance(ex, state, current, st, epoch)
                if not _daylight_clear(current):
                    raise Replan("返营地麦田期间失去白天安全窗口")
                if food_wheat_due(state, current):
                    card_hit("C-1586", "按到期麦田记录从营地外返回可作业范围")
            yield from self._gather_local_wheat(ex, state, deadline, camp=camp)
            if not self._made_progress(state):
                raise EnvBlocked("营地麦田本次复查未获得食物", missing_predicate="camp_wheat_harvest",
                                 searched_volume="记忆中的营地麦田", wake_on="cooldown",
                                 retry_after_s=LOCAL_FOOD_RETRY_S)
            return
        if self.surface_stock:
            if (not _roadside_hay_ready(state, st) or is_underground(state) or state.safety_intent
                    or state.active_escape_intent):
                raise Replan("地表补给站位已不安全")
            if food_wheat_due(state, st):
                yield from self._gather_local_wheat(ex, state, min(deadline, monotonic() + 12),
                                                   camp=food_wheat_camp(state, st))
            if self._ready_food_stock(state) < self._target:
                card_hit("C-1343", "原 C-1316：白天地表狩猎和烹煮，目标至少随身十份熟食")
        if portion_target and self._food_stock(state) >= self._target:
            return
        if self.idle_hunt_radius is not None:
            if (home_sealed or is_night_shelter_window(st) or shelter_at_stance(state, st) is not None
                    or is_underground_in_mine(ex, state)):
                raise Replan("不在安全的白天地表，停止近场狩猎")
            yield from self._hunt_animals(ex, state, set(), 0, min(deadline, monotonic() + 30.0),
                                          before_forage=st, epoch=ex._preempt_epoch, seen_prey=set())
            if not self._made_progress(state):
                raise Replan("近场狩猎未取得食物")
            return
        if self.args["shelter_only"] or shelter_at_stance(state, st) is not None:
            if not self.args["cook"] or self.args["hunt"]:
                raise Replan("封口避难所内只允许原地烹煮或取回熟食，不外出补粮")
            from .shelter_work import smelt_in_shelter

            raw_item = _cooking_input(state)
            self._loaded_furnace = yield from smelt_in_shelter(
                ex, state, input_item=raw_item, output_item=smelt_output_for(raw_item, RAW_MEAT_TO_COOKED.get(raw_item)),
                kinds=_FOOD_STATIONS, consumer=self.name,
            )
        else:
            yield from self._cook_food(ex, state, deadline, defer_if_blocked=True, home_sealed=home_sealed)
        hunt = self.args["hunt"]
        if hunt and home_sealed:
            card_hit("C-1337", "据点入口封闭，保留室内炉务进展，不外出补粮")
            if not (self._made_progress(state) or self._target_reached(state)):
                self._raise_cooking_blocked(state)
            return
        if hunt:
            st = state.refresh_status(ex.client, max_age_s=0)
        night = hunt and is_night_shelter_window(st)
        if self.covered_fishing:
            if not self._made_progress(state) and self.can_start(state):
                if (yield from self._try_food_fishing(ex, state, monotonic() + 45.0)):
                    return
            if not self._made_progress(state):
                raise EnvBlocked("夜间有顶岸边未获食", missing_predicate="covered_food_fishing",
                                 searched_volume="近场有顶干岸与开阔水面", wake_on="cooldown",
                                 retry_after_s=LOCAL_FOOD_RETRY_S)
            return
        if not hunt or night:
            if not self._made_progress(state) and not (night and self._target_reached(state)):
                if hunt:
                    card_hit("C-725", "夜间跳过狩猎且烹煮无进展，改为环境挂起")
                self._raise_cooking_blocked(state)
            return
        if not self._made_progress(state) and (quiet_s := empty_food_retry_remaining(state, st)):
            card_hit("C-1586", "同处无食源三分钟冷却中，跳过方块与实体重扫")
            raise FoodSourceBlocked("同处无食源冷却中", seen_prey=set(), empty_scan=False, wide=wide, quiet_s=quiet_s)
        if self._target_reached(state):
            if not portion_target:
                yield from self._top_up_wool(ex, state, deadline)
        else:
            if self.args["cook"] and not portion_target and self._food_stock(state) >= self._target:
                card_hit("C-728", "有效底仓虽达标但熟食不足且无本趟进度，继续白天补粮")
            drops = FOOD_RESTORE
            if portion_target:
                drops = _COOKED_TARGET_DROPS if self.args["cook"] else COOKED_FOODS
            attempted: set[int] = set()
            seen_prey: set[int] = set()
            empty_scan = None
            food_landmark = None
            landmark_stop = confirmed_empty_origin = None
            underground0 = False
            tried_fishing = False
            hunted, stuck = 0, False
            raw_only_blocked = False
            cook_deferred = False
            wide_memory_tried = self.resume_live_search
            wide_rings_tried = False

            def raw_stock_blocked():
                if (wide or not self.args["cook"] or self._loaded_furnace
                        or cooked_food_count(state) > self._before_cooked
                        or _direct_food_restore(state) > before_direct_food
                        or (ready := self._ready_food_stock(state)) >= self._target):
                    return False
                if portion_target:
                    return ready + raw_meat_count(state) >= self._target
                return ready + sum(
                    state.count(raw) * FOOD_RESTORE[cooked] for raw, cooked in RAW_MEAT_TO_COOKED.items()
                ) >= self._target

            origin = feet_pos(st)
            tried_wheat = False
            for attempt in range(2 if self.local_search else 3):
                if monotonic() >= deadline:
                    break
                hunt_deadline = deadline - _STRIDE_RESERVE_S if attempt == 0 else deadline
                epoch = ex._preempt_epoch
                before_forage = state.refresh_status(ex.client, max_age_s=0)
                if wide and (before_forage.get("is_day") is False or is_night_shelter_window(before_forage)):
                    raise Replan("宽域补粮期间进入夜间避险窗口")
                static_deadline = min(hunt_deadline, monotonic() + _STATIC_FOOD_BUDGET_S)
                emergency_drops = (
                    _EMERGENCY_DROP_FOODS if not portion_target and before_forage.get("is_day") is True
                    and state.hp <= 10 and float(before_forage.get("food", 20)) < 18
                    and not self._before_restore and not state.count("rotten_flesh")
                    and not any(state.count(item) for item in EDIBLE_FOODS)
                    and not is_underground_in_mine(ex, state) else ()
                )
                if (yield from collect_visible_drops(
                    ex, state, drops, deadline=static_deadline, radius=_STATIC_FOOD_RADIUS, max_targets=1,
                    local_fallback_targets=emergency_drops,
                )):
                    self._emergency_food_collected = True
                    card_hit("C-1022", "残血无粮，确认近场腐肉入包，交回调度进食")
                    if food_landmark is not None:
                        food_landmark.clear_miss(state)
                    return
                if not self._target_reached(state):
                    yield from self._gather_hay_and_berries(ex, state, static_deadline)
                    yield from self._craft_hay(ex, state, hunt_deadline)
                if self._target_reached(state):
                    if not portion_target:
                        yield from self._top_up_wool(ex, state, hunt_deadline, attempted=attempted, hunted=hunted)
                    if food_landmark is not None:
                        food_landmark.clear_miss(state)
                    return
                state.refresh_status(ex.client, max_age_s=0)
                underground = is_underground_in_mine(ex, state)
                if not underground and not self._made_progress(state):
                    # Keep existing wild-crop foraging before kelp when no rod or camp project competes.
                    if (not wide and not tried_wheat and not can_fish_for_food(state)
                            and food_wheat_camp(state, state.snapshot()) is None):
                        tried_wheat = True
                        yield from self._gather_local_wheat(ex, state, hunt_deadline)
                        if self._made_progress(state):
                            if food_landmark is not None:
                                food_landmark.clear_miss(state)
                            return
                    yield from self._gather_local_kelp(ex, state, hunt_deadline)
                    if self._made_progress(state):
                        if food_landmark is not None:
                            food_landmark.clear_miss(state)
                        return
                    prior = state.refresh_status(ex.client, max_age_s=0)
                    self._validate_hunt_stance(ex, state, prior, before_forage, epoch)
                    if is_night_shelter_window(prior):
                        raise Replan("近场补粮期间进入夜间避险窗口")
                    before_forage = prior
                fish_ready = (
                    not underground and not tried_fishing and (not portion_target or self.args["cook"])
                    and can_fish_for_food(state)
                    and not food_source_cooling(state, "fish", inputs=state.count("fishing_rod") > 0)
                )
                if (wide or not fish_ready) and not self._made_progress(state):
                    yield from self._gather_berries(ex, state, min(hunt_deadline, monotonic() + _STATIC_FOOD_BUDGET_S),
                                                   local_only=underground)
                    if self._target_reached(state) or (underground and self._made_progress(state)):
                        if food_landmark is not None:
                            food_landmark.clear_miss(state)
                        return
                if attempt == 0:
                    underground0 = underground
                if underground:
                    card_hit("C-447", "确认身处矿道，跳过地表狩猎")
                else:
                    hunted, stuck, scan_empty, empty_food_scan = yield from self._hunt_animals(
                        ex, state, attempted, hunted, hunt_deadline,
                        before_forage=before_forage, epoch=epoch, seen_prey=seen_prey, berries_deferred=fish_ready and not wide,
                        fallback_herd=food_landmark is not None and food_landmark.kind in _FOOD_ANIMAL_LANDMARKS,
                    )
                    if scan_empty is not None:
                        empty_scan = scan_empty and empty_scan is not False
                    if food_landmark is not None:
                        confirmed_empty_origin = empty_food_scan
                    if not portion_target and not stuck and food_landmark is None and self._target_reached(state):
                        yield from self._top_up_wool(ex, state, hunt_deadline, attempted=attempted, hunted=hunted)
                if not (underground or self._made_progress(state) or (stuck and not wide)) and monotonic() < hunt_deadline:
                    if fish_ready:
                        tried_fishing = True
                        began = monotonic()
                        caught = yield from self._try_food_fishing(ex, state, began + 45.0)
                        # The cast has its own bounded wait; retain the budget for land-based sources.
                        elapsed = monotonic() - began
                        deadline += elapsed
                        hunt_deadline += elapsed
                        if caught:
                            if not portion_target:
                                if food_landmark is not None:
                                    food_landmark.clear_miss(state)
                                return
                            yield from self._cook_food(ex, state, deadline)
                    if not self._made_progress(state):
                        fruit_deadline = min(hunt_deadline, monotonic() + _STATIC_FOOD_BUDGET_S)
                        if fish_ready:
                            yield from self._gather_berries(ex, state, fruit_deadline, local_only=False)
                        if not self._made_progress(state):
                            yield from self._gather_apples(ex, state, fruit_deadline)
                    if (not tried_wheat or food_wheat_due(state, state.snapshot())) and not self._made_progress(state):
                        tried_wheat = True
                        yield from self._gather_local_wheat(
                            ex, state, hunt_deadline, camp=food_wheat_camp(state, state.snapshot()),
                        )
                if self._made_progress(state) or self._target_reached(state):
                    if food_landmark is not None:
                        food_landmark.clear_miss(state)
                    if (self.args["cook"] and not self._loaded_furnace and raw_meat_count(state)
                            and (cooked_food_count(state) <= self._before_cooked
                                 or self.surface_stock and not self._target_reached(state)) and _has_cooking_fuel(state)):
                        cook_deferred = yield from self._cook_food(ex, state, deadline, defer_if_blocked=True)
                    if (not wide and cook_deferred and cooked_food_count(state) <= self._before_cooked
                            and _direct_food_restore(state) <= before_direct_food):
                        if self._temp_furnace_miss is not None:
                            self._raise_temp_furnace_blocked(state, self._temp_furnace_miss)
                        card_hit("C-899", "只有生肉且无可用炉位，不报补粮完成")
                        raw_only_blocked = True
                        break
                    return
                if self._food_craft_space_error:
                    break  # Local alternatives made no progress; moving alone cannot free output space.
                if underground:
                    if raw_stock_blocked():
                        break  # New cooking supplies may unblock this before leaving the mine.
                    if attempt > 0 and not underground0 and food_landmark is not None:
                        card_hit("C-649", "追食物地标进入遮蔽站位，冷却地标并改按区域挂起")
                        break  # Use the normal landmark backoff and FoodSourceBlocked below.
                    raise EnvBlocked("矿道内无可就地获取的食物，暂不追击地表猎物",
                                     missing_predicate="food_source", searched_volume="当前矿道站位及近场食物",
                                     wake_on="pit_exit_or_inventory_changed")
                if attempt == 2:
                    break
                if self.local_search:
                    card_hit("C-1380", "顺路补粮首轮近场空手，跳过地标和外迁")
                    break
                st = state.snapshot()
                if not dry_combat_stance(st):
                    break
                if not stuck:
                    if float(st.get("food", 20)) >= 18 and float(st.get("health", 20)) >= 18:
                        card_hit("C-115", "饱食和健康均至少 18，仅就地补粮，不远走")
                        break
                    if not wide_memory_tried and scan_empty is not None and (wide or not seen_prey):
                        wide_memory_tried = True
                        food_landmark = yield from self._follow_food_landmark(
                            ex, state, st, deadline, epoch=epoch, empty_food_scan=empty_food_scan,
                        )
                        if food_landmark is not None:
                            landmark_stop = state.pos
                            if self._planted_wheat:
                                card_hit("C-915", "播种未获食后沿食源地标外迁复扫")
                            continue  # The second pass reuses the local entity, static food and kelp scans.
                    if (not wide_rings_tried and not self.surface_stock and scan_empty is not None
                            and (wide or not seen_prey)):
                        wide_rings_tried = True
                        if food_landmark is not None and food_landmark.route_miss:
                            break  # Do not immediately re-approach an unconfirmed landmark route.
                        if not wide:
                            deadline = max(deadline, monotonic() + _WIDE_FOOD_LEG_S)
                        ring_target = yield from self._follow_food_landmark(
                            ex, state, state.snapshot(), deadline, epoch=epoch, rings=True,
                        )
                        if ring_target is not None:
                            if food_landmark is not None and food_landmark.anchor != ring_target.anchor:
                                self._cool_food_landmark(state, food_landmark, landmark_stop, confirmed_empty_origin)
                            food_landmark, landmark_stop = ring_target, state.pos
                            confirmed_empty_origin = None
                            continue
                    if wide or attempt > 0:
                        break
                    last_failure = _FOOD_SOURCE_FAILURES.get(state)
                    if (last_failure is not None and last_failure[0] == state.world_scope()
                            and monotonic() - last_failure[1] < _FOOD_SOURCE_STRIDE_BACKOFF_S):
                        card_hit("C-115", "近 120 秒已报食物源缺失，仅就地搜索")
                        break
                # 卡住时只尝试短距脱困，不属于长距离外迁。
                if self._planted_wheat:
                    card_hit("C-915", "播种未获食后尝试沿安全地表外迁")
                if not (yield from forage_surface_stride(ex, state, deadline=deadline, recovery=stuck)):
                    break
            if self._food_craft_space_error:
                card_hit("C-1136", "满包未能制成食物，也没有备选补粮进展，等待背包变化")
                raise EnvBlocked(
                    self._food_craft_space_error, missing_predicate="inventory:space",
                    searched_volume="当前背包与可安全清理的杂物", wake_on="inventory_changed",
                )
            if (not wide and self._temp_furnace_miss is not None and empty_scan is None
                    and not seen_prey and monotonic() >= deadline):
                self._raise_temp_furnace_blocked(state, self._temp_furnace_miss)
            raw_only_blocked = raw_only_blocked or raw_stock_blocked()
            cook_wait = None
            if raw_only_blocked:
                cook_wait = _cool_cook_site(
                    # Preserve the existing 15-second cook-only retry when the raw stock is below target.
                    state, backoff_s=_RAW_FOOD_RETRY_S if raw_stock_blocked() else _FOOD_COOK_SITE_BACKOFF_S,
                )
                card_hit("C-1010", "生肉未能烹煮，挂起至库存改善、抵达新炉或冷却到期")
            if food_landmark is not None:
                self._cool_food_landmark(
                    state, food_landmark, landmark_stop, None if raw_only_blocked else confirmed_empty_origin,
                    approach_miss=not raw_only_blocked and (food_landmark.route_miss or underground),
                )
            timed_out = monotonic() >= deadline
            local_sources_missing = not (raw_only_blocked or stuck or timed_out or food_landmark or seen_prey)
            reason = ("生肉未能烹煮且即食食物未增加，暂缓原地补粮" if raw_only_blocked else
                      "连续两次追击失败且水平位移不足 1.5 格，未能继续补粮" if stuck else
                      "补粮已到本轮时间上限" if timed_out else
                      f"食物地标 {food_landmark.anchor} 方向复扫仍未获食" if food_landmark is not None else
                      "附近未找到可获取的动物、干草、掉落食物或可用的小麦、海带、钓点、浆果与苹果")
            if self._planted_wheat and not raw_only_blocked:
                card_hit("C-873", "仅播种小麦未获食，挂起补粮而非报完成")
                reason = f"本轮已播种小麦但未增加食物；{reason}"
            _FOOD_SOURCE_FAILURES[state] = state.world_scope(), monotonic()
            quiet_s = 0.0
            if not (raw_only_blocked or stuck or seen_prey) and (local_sources_missing or empty_scan is not None):
                cool_empty_food_site(state, origin)
                cool_empty_food_site(state, feet_pos(state.snapshot()))
                quiet_s = EMPTY_FOOD_RETRY_S
                card_hit("C-1586", "备选食源也未取得食物，三分钟内不在同处重扫")
            if wide:
                card_hit("C-969", "宽域补粮失败，挂起至复查期限或新食源线索")
            raise FoodSourceBlocked(
                reason, seen_prey=seen_prey, empty_scan=not wide and empty_scan is True,
                retry_local=wide or local_food_seen(state, feet_pos(state.snapshot())),
                wide=wide, local_sources_missing=local_sources_missing,
                cook_wait=cook_wait, quiet_s=quiet_s,
            )

    def verify_done(self, state, before_counts=None) -> str:
        if self.args["hay_only"]:
            return "" if _hay_restore(state) > self._before_hay_restore else "未确认干草入包"
        if self.args["for_wool"]:
            if self.args["bed_source"] == "village":
                return "" if _held_bed(state) else "未确认村庄床入包"
            if self.args["bed_source"] == "string":
                return "" if state.count("white_wool") > self._before_white_wool else "未确认线制羊毛入包"
            return "" if (not needs_wool_for_bed(state)
                          or wool_total(state) > self._before_wool) else "未拾到羊毛"
        if (self.args["target_cooked"] or self.args["hunt"] or not self.args["cook"]) and self._target_reached(state):
            return ""
        if self._made_progress(state):
            return ""
        return self._food_craft_space_error or "补粮结束后食物回复量与熟食均未增加且未装炉"
