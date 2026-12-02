"""T1 单配方原语。配方来自 Mojang Java 1.21.11 原版服务端 JAR。

发布页 https://www.minecraft.net/en-us/article/minecraft-java-edition-1-21-11
JAR SHA-1 64bb6d763bed0a9f1d632ec347938594144943ed。内嵌
`META-INF/versions/1.21.11/server-1.21.11.jar` 的 `data/minecraft/recipe`
与 `data/minecraft/tags/item` 分别固定产量、原料与可替换材料。
数据保留工作台直制配方，染色床和切石机走各自的专用路线。
"""
from __future__ import annotations

from collections.abc import Generator, Sequence
from dataclasses import dataclass
import time
from typing import Literal
from weakref import WeakKeyDictionary

from ..cardhit import card_hit
from ..client import ApiError
from ..runtime import EnvBlocked, Executor, Replan, State
from .base import failure, rec
from .items import bare, block_name
from .sightline import STATION_EYE_REACH, block_cell, can_reach_block, eye_to_block_dist
from .world_memo import memo_for


@dataclass(frozen=True)
class Recipe:
    ingredients: tuple[tuple[str, int], ...]
    output: int = 1
    requires_table: bool = True


_LOG_WOODS = (
    "oak", "spruce", "birch", "jungle", "acacia", "dark_oak", "pale_oak", "mangrove", "cherry",
)
_STEM_WOODS = ("crimson", "warped")
_WOODS = (*_LOG_WOODS, *_STEM_WOODS, "bamboo")
_BED_COLORS = (
    "white", "orange", "magenta", "light_blue", "yellow", "lime", "pink", "gray",
    "light_gray", "cyan", "purple", "blue", "brown", "green", "red", "black",
)
_INGREDIENT_TAGS = {
    "#planks": tuple(f"{wood}_planks" for wood in _WOODS),
    "#stone_crafting_materials": ("cobblestone", "blackstone", "cobbled_deepslate"),
    **{
        f"#{wood}_logs": (f"{wood}_log", f"{wood}_wood", f"stripped_{wood}_log", f"stripped_{wood}_wood")
        for wood in _LOG_WOODS
    },
    **{
        f"#{wood}_stems": (f"{wood}_stem", f"{wood}_hyphae", f"stripped_{wood}_stem", f"stripped_{wood}_hyphae")
        for wood in _STEM_WOODS
    },
    "#bamboo_blocks": ("bamboo_block", "stripped_bamboo_block"),
}

# 每个键对应同名原版 recipe JSON。单项标签 iron_tool_materials 和
# diamond_tool_materials 已展开，wooden_tool_materials 引用的标签为 planks。
RECIPES: dict[str, Recipe] = {
    "stick": Recipe((("#planks", 2),), output=4, requires_table=False),
    **{f"{wood}_planks": Recipe(((f"#{wood}_logs", 1),), output=4, requires_table=False) for wood in _LOG_WOODS},
    **{f"{wood}_planks": Recipe(((f"#{wood}_stems", 1),), output=4, requires_table=False) for wood in _STEM_WOODS},
    "bamboo_planks": Recipe((("#bamboo_blocks", 1),), output=2, requires_table=False),
    "crafting_table": Recipe((("#planks", 4),), requires_table=False),
    "pumpkin_seeds": Recipe((("pumpkin", 1),), output=4, requires_table=False),
    "furnace": Recipe((("#stone_crafting_materials", 8),)),
    "wooden_pickaxe": Recipe((("#planks", 3), ("stick", 2))),
    "stone_pickaxe": Recipe((("#stone_crafting_materials", 3), ("stick", 2))),
    "stone_axe": Recipe((("#stone_crafting_materials", 3), ("stick", 2))),
    "stone_sword": Recipe((("#stone_crafting_materials", 2), ("stick", 1))),
    "iron_pickaxe": Recipe((("iron_ingot", 3), ("stick", 2))),
    "iron_helmet": Recipe((("iron_ingot", 5),)),
    "iron_chestplate": Recipe((("iron_ingot", 8),)),
    "iron_leggings": Recipe((("iron_ingot", 7),)),
    "iron_boots": Recipe((("iron_ingot", 4),)),
    "bucket": Recipe((("iron_ingot", 3),)),
    "shield": Recipe((("#planks", 6), ("iron_ingot", 1))),
    "iron_sword": Recipe((("iron_ingot", 2), ("stick", 1))),
    "flint_and_steel": Recipe((("iron_ingot", 1), ("flint", 1)), requires_table=False),
    "shears": Recipe((("iron_ingot", 2),), requires_table=False),
    "compass": Recipe((("iron_ingot", 4), ("redstone", 1))),
    "diamond_boots": Recipe((("diamond", 4),)),
    "diamond_pickaxe": Recipe((("diamond", 3), ("stick", 2))),
    "wooden_hoe": Recipe((("#planks", 2), ("stick", 2))),
    **{f"{color}_bed": Recipe(((f"{color}_wool", 3), ("#planks", 3))) for color in _BED_COLORS},
    "fishing_rod": Recipe((("stick", 3), ("string", 2))),
    "bow": Recipe((("stick", 3), ("string", 3))),
    "arrow": Recipe((("flint", 1), ("stick", 1), ("feather", 1)), output=4),
    "brush": Recipe((("feather", 1), ("copper_ingot", 1), ("stick", 1))),
    "crossbow": Recipe((("stick", 3), ("iron_ingot", 1), ("string", 2), ("tripwire_hook", 1))),
    "tripwire_hook": Recipe((("iron_ingot", 1), ("stick", 1), ("#planks", 1)), output=2),
    "book": Recipe((("paper", 3), ("leather", 1)), requires_table=False),
    "paper": Recipe((("sugar_cane", 3),), output=3),
    "enchanting_table": Recipe((("book", 1), ("diamond", 2), ("obsidian", 4))),
    "stone_bricks": Recipe((("stone", 4),), output=4, requires_table=False),
    "stone_brick_slab": Recipe((("stone_bricks", 3),), output=6),
    "chiseled_stone_bricks": Recipe((("stone_brick_slab", 2),), requires_table=False),
    "lodestone": Recipe((("chiseled_stone_bricks", 8), ("iron_ingot", 1))),
    "hay_block": Recipe((("wheat", 9),)),
    "target": Recipe((("redstone", 4), ("hay_block", 1))),
}

# stick_from_bamboo_item.json；后端可在两个分支都有材料时自行选配方。
_BAMBOO_STICK = Recipe((("bamboo", 2),), requires_table=False)
_TABLE_RADIUS = 16
_TABLE_LIMIT = 5
_TABLE_REACH = STATION_EYE_REACH
_MAX_BATCHES = 64
CRAFT_EMPTY_RETRIES = 2
_CRAFT_EMPTY_BACKOFF_S = 0.30
_CRAFT_WINDOW_BACKOFF_S = 30.0
_CRAFT_WINDOW_DEADLINES: WeakKeyDictionary[State, dict[str, tuple[tuple[str, int, int], float]]] = WeakKeyDictionary()
KNOWN_TABLES: list[tuple[float, float, float]] = []


def _ingredient_items(ingredient: str) -> tuple[str, ...]:
    return _INGREDIENT_TAGS.get(ingredient, (ingredient,))


def _recipe_variants(item: str, recipe: Recipe) -> tuple[Recipe, ...]:
    return (recipe, _BAMBOO_STICK) if item == "stick" else (recipe,)


def _craft_capacity(recipe: Recipe, counts: dict[str, int]) -> int:
    return min(
        sum(counts.get(name, 0) for name in _ingredient_items(ingredient)) // needed
        for ingredient, needed in recipe.ingredients
    )


def has_craft_materials(item: str, stock: dict[str, int]) -> bool:
    recipe = RECIPES.get(item)
    return recipe is not None and any(_craft_capacity(variant, stock) for variant in _recipe_variants(item, recipe))


def craft_bag_counts(state: State, inventory: dict) -> dict[str, int]:
    names = dict.fromkeys(
        stack["name"] for stack in inventory.get("items") or () if isinstance(stack, dict) and stack.get("name")
    )
    offhand = inventory.get("offhand")
    if isinstance(offhand, dict) and offhand.get("name"):
        names[offhand["name"]] = None
    return {name: state.count(name) for name in names}


def _record_craft_consumption(consumed: dict[str, int], bag_before: dict[str, int], state: State) -> None:
    for name, previous in bag_before.items():
        if (used := previous - state.count(name)) > 0:
            consumed[name] = consumed.get(name, 0) + used


def is_empty_craft_receipt(receipt: dict) -> bool:
    """Executor 已解包 ok=True；缺失 gained 或其它回执不能证明空合成。"""
    return type(receipt.get("gained")) is int and receipt["gained"] == 0


def _craft_window(item: str) -> str:
    # §4.8 /craft 不接收工作台坐标或窗口 ID，按配方使用的窗口类型共享退避。
    recipe = RECIPES.get(item)
    return "2×2" if recipe is not None and not recipe.requires_table else "3×3"


def craft_window_backoff_reason(state: State, item: str) -> str:
    deadlines = _CRAFT_WINDOW_DEADLINES.get(state)
    if not deadlines:
        return ""
    window = _craft_window(item)
    last = deadlines.get(window)
    if last is not None:
        scope, deadline = last
        remaining = deadline - time.monotonic()
        if remaining > 0 and scope == state.world_scope():
            return f"合成 {item} 暂缓：{window} 槽位确认故障退避（剩余 {remaining:.1f}s）"
    return ""


def check_craft_window_backoff(state: State, item: str) -> None:
    if reason := craft_window_backoff_reason(state, item):
        raise Replan(reason)


class CraftWindowFault(Replan):
    """合成窗故障已核对背包并锁存退避，提交结果仍未确认。"""


def _is_craft_window_timeout(exc: Replan) -> bool:
    # Executor 的安全抢占也可能以 window_timeout 为 cause；只认原样透传的网关错误。
    error = exc.__cause__
    return isinstance(error, ApiError) and str(exc) == str(error) and (
        error.code == "window_timeout" or (
            error.code == "bad_args"
            and any(token in error.message.lower() for token in ("updateslot", "did not fire within timeout"))
        )
    )


def craft_table_cooling(state: State, pos: Sequence[float]) -> bool:
    return memo_for(state).is_blocked(
        pos, dimension=state.world_scope()[0], category="station", error_code="window_timeout",
    )


def craft_once(
    ex: Executor, state: State, item: str, before: int, bag_before: dict[str, int], *,
    table_pos: Sequence[int] | None = None,
) -> dict:
    """槽位回执超时后只读背包；仅凭库存未变不能证明网关没有提交动作。"""
    scope = state.world_scope()
    window = _craft_window(item)
    if window == "2×2":
        table_pos = None
    if table_pos is not None and craft_table_cooling(state, table_pos):
        card_hit("C-307", "拒绝对仍在冷却的指定工作台发合成请求")
        raise crafting_table_unavailable()
    try:
        return ex.craft(item, 1)
    except Replan as exc:
        if not _is_craft_window_timeout(exc):
            raise
        deadlines = _CRAFT_WINDOW_DEADLINES.setdefault(state, {})
        deadlines[window] = (scope, time.monotonic() + _CRAFT_WINDOW_BACKOFF_S)
        spent = False
        for poll in range(7):
            if poll:
                time.sleep(0.05)
            state.invalidate_inventory()
            state.refresh_inventory(ex.client)
            if state.world_scope() != scope:
                raise
            if (gained := state.count(item) - before) > 0:
                del deadlines[window]
                return {"crafted": item, "gained": gained, "recovered": True}
            spent = spent or any(state.count(name) < qty for name, qty in bag_before.items())
        if spent:
            detail = "背包材料减少但成品未确认"
        else:
            detail = "未观测到扣料或产出，但无法确认动作未提交"
            if table_pos is not None:
                cell = block_cell(table_pos)
                memo_for(state).mark_unreachable(
                    cell, dimension=scope[0], category="station", error_code="window_timeout", block="crafting_table",
                )
                if cell in KNOWN_TABLES:
                    KNOWN_TABLES.remove(cell)
                # Keep the unconfirmed attempt as a failure; a later dispatch can choose another table.
                del deadlines[window]
                card_hit("C-307", "工作台合成超时且无库存变化，仅冷却该台坐标")
        raise CraftWindowFault(f"{exc}；{detail}") from exc


def _is_table_block(ex: Executor, pos: list[int]) -> bool:
    try:
        return block_name(ex, pos) == "crafting_table"
    except ApiError as exc:
        if exc.code != "not_loaded":
            raise
        return False


def _at_table(ex: Executor, state: State, pos: list[int]) -> bool:
    if eye_to_block_dist(state.st, pos) > _TABLE_REACH:
        return False
    if not _is_table_block(ex, pos):
        return False
    return can_reach_block(ex, state.st, pos, reach=_TABLE_REACH)


def _is_partial_craft_debit(item: str, bag_before: dict[str, int], lost: dict[str, int]) -> bool:
    recipe = RECIPES[item]
    if recipe.requires_table:
        return False
    lost_total = sum(lost.values())
    for variant in _recipe_variants(item, recipe):
        if not _craft_capacity(variant, bag_before):
            continue
        matched = required = 0
        for ingredient, qty in variant.ingredients:
            used = sum(lost.get(name, 0) for name in _ingredient_items(ingredient))
            if used > qty:
                break
            matched += used
            required += qty
        else:
            if matched == lost_total < required:
                return True
    return False


def recheck_empty_craft(
    ex: Executor, state: State, item: str, before: int, bag_before: dict[str, int], *,
    scope: tuple[str, int, int], table: list[int] | None,
) -> tuple[dict, int, Literal["unchanged", "partial_debit"] | None]:
    """退避后仅在无产出且仍可原地合成时补发；2×2 可容忍不足一批的扣料。"""
    time.sleep(_CRAFT_EMPTY_BACKOFF_S)
    status = state.refresh_status(ex.client, max_age_s=0)
    state.invalidate_inventory()
    inventory = state.refresh_inventory(ex.client)
    after = state.count(item)
    if (after != before or status.get("alive") is False or status.get("ready") is False
            or state.world_scope() != scope):
        return inventory, after, None
    remaining = craft_bag_counts(state, inventory)
    if not has_craft_materials(item, remaining):
        return inventory, after, None
    lost = {name: delta for name, qty in bag_before.items() if (delta := qty - remaining.get(name, 0)) > 0}
    if lost and not _is_partial_craft_debit(item, bag_before, lost):
        return inventory, after, None
    if table is not None:
        # 退避期间工作台可能被移除或遮挡；不用上一次到台时的方块缓存。
        invalidate = getattr(ex.client, "invalidate_block_cache", None)
        if callable(invalidate):
            invalidate()
        if not _at_table(ex, state, table):
            return inventory, after, None
    return inventory, after, "partial_debit" if lost else "unchanged"


def crafting_table_unavailable() -> EnvBlocked:
    return EnvBlocked(
        "没有找到已核实可达的工作台，请先在安全位置放工作台或换区块找台",
        missing_predicate="station_ready:crafting_table",
        searched_volume=f"半径 {_TABLE_RADIUS} 格内最多 {_TABLE_LIMIT} 个暴露工作台",
        wake_on="chunk_moved",
    )


def _table_position(ex: Executor, state: State, *, local_only: bool = False) -> Generator[dict, None, list[int]]:
    observed = ex.client.find_blocks(types=["crafting_table"], radius=_TABLE_RADIUS, limit=_TABLE_LIMIT)
    candidates = [
        block["pos"] for block in (observed.get("blocks") or [])[:_TABLE_LIMIT]
        if isinstance(block.get("pos"), list) and len(block["pos"]) == 3
    ]
    for pos in sorted(candidates, key=lambda pos: eye_to_block_dist(state.st, pos)):
        if craft_table_cooling(state, pos):
            card_hit("C-307", "配方选台跳过仍在冷却的工作台")
            continue
        if _at_table(ex, state, pos):
            return pos
        if local_only:
            continue
        if eye_to_block_dist(state.st, pos) <= _TABLE_REACH and not _is_table_block(ex, pos):
            continue
        dimension = state.snapshot().get("dimension")
        try:
            result = ex.move_to(pos=pos, rng=2)
        except Replan as exc:
            code, _ = failure(exc)
            if code not in {"path_not_found", "unreachable", "timeout", "move_timeout", "stalled"}:
                raise
            yield rec("move_to", pos=pos, error_code=code)
        else:
            yield rec("move_to", result, pos=pos)
        current = state.refresh_status(ex.client, max_age_s=0)
        if current.get("dimension") != dimension or current.get("alive") is False:
            raise Replan("接近工作台时角色死亡或切换维度，需重新核实")
        if _at_table(ex, state, pos):
            return pos

    raise crafting_table_unavailable()


def craft_recipe(
    ex: Executor, state: State, item: str, *, goal_qty: int = 1, shelter_only: bool = False,
    table_pos: Sequence[int] | None = None,
    empty_retries: int = CRAFT_EMPTY_RETRIES,
) -> Generator[dict, None, dict]:
    """逐次合成至目标数量；指定工作台只核验不寻路，避难所内仅原地作业。"""
    from .night_shelter import shelter_at_stance

    item = bare(item)
    recipe = RECIPES.get(item)
    if recipe is None:
        raise Replan(f"不支持的 T1 合成物品 {item}，请选择已登记的成品 ID")
    if type(goal_qty) is not int or goal_qty < 1:
        raise Replan(f"合成 {item} 的目标数量必须为正整数")

    state.invalidate_inventory()
    inventory = state.refresh_inventory(ex.client)
    before = current = state.count(item)
    gained = 0
    consumed: dict[str, int] = {}
    variants = _recipe_variants(item, recipe)
    input_items = tuple(dict.fromkeys(
        name for variant in variants for ingredient, _ in variant.ingredients for name in _ingredient_items(ingredient)
    ))
    table = None
    table_dimension = None
    batches = 0
    while current < goal_qty:
        if batches >= _MAX_BATCHES:
            raise Replan(f"合成 {item} 已用完 {_MAX_BATCHES} 批的本轮预算，请按已实收数量重新规划")
        stock = {name: state.count(name) for name in input_items}
        capacity = {variant: _craft_capacity(variant, stock) for variant in variants}
        # 木板木棍与竹子木棍的原料不重叠，合并后才是完整的生产额度。
        if current + sum(variant.output * batches for variant, batches in capacity.items()) < goal_qty:
            requirements = " 或 ".join(
                "、".join(f"{ingredient} ×{needed}" for ingredient, needed in variant.ingredients)
                for variant in variants
            )
            raise Replan(f"合成 {item} 缺材料：还需 {goal_qty - current} 件成品，每批需要 {requirements}")

        check_craft_window_backoff(state, item)

        if recipe.requires_table or shelter_only or state.get_sealed_shelter() is not None:
            current_status = state.refresh_status(ex.client, max_age_s=0)
            if current_status.get("ready") is False or current_status.get("alive") is False:
                raise Replan(f"角色未就绪，暂停合成 {item}")
            shelter_only = shelter_only or shelter_at_stance(state, current_status) is not None
            if recipe.requires_table and table is None and table_pos is not None and not shelter_only:
                table = list(table_pos)
                table_dimension = current_status.get("dimension")
            if recipe.requires_table and table is None:
                if shelter_only:
                    from .shelter_work import shelter_crafting_table

                    table = yield from shelter_crafting_table(ex, state)
                else:
                    table = yield from _table_position(ex, state)
                table_dimension = state.snapshot().get("dimension")
                state.invalidate_inventory()
                inventory = state.refresh_inventory(ex.client)
                current = state.count(item)
                continue
            if shelter_only:
                from .shelter_work import require_shelter_worksite

                current_status, _ = require_shelter_worksite(ex, state)
            if recipe.requires_table and (current_status.get("dimension") != table_dimension
                                          or not _at_table(ex, state, table)):
                raise Replan(f"合成 {item} 的工作台已不在当前可达范围，需重新核实")

        # 服务端按产物 ID 选配方。即使走未建模的替代路线，也记录背包实际净减少的材料。
        bag_before = craft_bag_counts(state, inventory)
        partial_retry = False
        expected = min(variant.output for variant, available in capacity.items() if available > 0)
        for retry in range(empty_retries + 1):
            # §4.8 没写 count 的精确单位。统一每次请求 1，再读背包核对一份产出。
            scope = state.world_scope()
            if partial_retry:
                card_hit("C-317", f"craft_recipe: {item} 空合成部分扣料后原地补发")
            try:
                receipt = craft_once(ex, state, item, current, bag_before, table_pos=table)
            except Replan as exc:
                code, extra = failure(exc)
                if code == "inventory_full":
                    inventory = state.refresh_inventory(ex.client)
                    after = state.count(item)
                    if after > current and after >= goal_qty:
                        yield rec(
                            "craft", {"crafted": item, "gained": gained + after - current, "inventory_full": True},
                            item=item, count=1, retry=retry,
                        )
                        break
                    yield rec("craft", item=item, count=1, retry=retry, error_code=code)
                    raise Replan(
                        f"合成 {item} 时背包已满（inventory_full，现持 {after}/{goal_qty}），材料仍在包内，请先腾出一格空位"
                    ) from exc
                yield rec("craft", item=item, count=1, retry=retry, error_code=code)
                if code == "no_window":
                    state.refresh_status(ex.client, max_age_s=0)
                    state.refresh_inventory(ex.client)
                    raise Replan(
                        f"合成 {item} 时工作台窗口未打开（no_window，eye_dist={extra.get('eye_dist')}），请重新贴近无遮挡工作台"
                    ) from exc
                raise
            yield rec("craft", receipt, item=item, count=1, retry=retry)
            inventory = state.refresh_inventory(ex.client)
            after = state.count(item)
            if after - current < expected:
                for _ in range(5):
                    time.sleep(0.05)
                    state.invalidate_inventory()
                    inventory = state.refresh_inventory(ex.client)
                    after = state.count(item)
                    if after - current >= expected:
                        break
            if after - current >= expected:
                break
            if not partial_retry and retry < empty_retries and after == current and is_empty_craft_receipt(receipt):
                inventory, after, retry_kind = recheck_empty_craft(
                    ex, state, item, current, bag_before, scope=scope, table=table,
                )
                if after - current >= expected:
                    break
                if retry_kind is not None:
                    if shelter_only:
                        require_shelter_worksite(ex, state)
                    partial_retry = retry_kind == "partial_debit"
                    if partial_retry:
                        _record_craft_consumption(consumed, bag_before, state)
                    # 退避期间的库存变化可能影响服务端选用的配方与产量。
                    bag_before = craft_bag_counts(state, inventory)
                    expected = min(variant.output for variant in variants if _craft_capacity(variant, bag_before))
                    continue
            raise Replan(f"合成 {item} 后背包仅增加 {after - current} 件，预期至少 {expected} 件")
        batches += 1
        gained += after - current
        _record_craft_consumption(consumed, bag_before, state)
        current = after

    return {"item": item, "before": before, "after": current, "gained": gained, "consumed": consumed}
