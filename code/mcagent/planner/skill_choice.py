"""技能选择：给模型一张当前可启动技能的菜单，把它的回答校验成一个技能实例。

    {"skill": "mine_ore", "args": {"target": "iron_ore", "count": 3}, "why": "..."}

菜单和校验都只读 `skills.REGISTRY` 里各技能自己的声明，所以**新增一个技能文件就自动
出现在菜单里、自动被校验**，这里没有第二份名单要维护（与 `decision.py` 反射 `Client`
是同一个思路）。

模型在这条路径上不接触坐标和实体 id：技能参数注册时就被限制为标量（J17）。
本文件只出决策，不调 Executor。
"""
from __future__ import annotations

import math
import time
from dataclasses import replace
from itertools import product
from string import Formatter
from typing import TYPE_CHECKING, Any, Optional

from ..cardhit import card_hit
from ..skills import REGISTRY, Skill, bind_args
from ..skills.base import REQUIRED, VERIFIED_LEVELS, Param, _COOLDOWN

if TYPE_CHECKING:
    from ..runtime import State
    from .llm import LLMClient

# 仅限模型兜底中的计分技能；不按台账推导，避免误拦可重复补给。
_SKILL_DONE_ADVANCEMENTS: dict[str, tuple[str, ...]] = {
    "allay_deliver_item": ("minecraft:husbandry/allay_deliver_item_to_player",),
    "arbalistic_trench_shot": ("minecraft:adventure/arbalistic",),
    "assist_axolotl_hunt": ("minecraft:husbandry/kill_axolotl_target",),
    "boat_with_goat": ("minecraft:husbandry/ride_a_boat_with_a_goat",),
    "catch_tadpole": ("minecraft:husbandry/tadpole_in_a_bucket", "minecraft:husbandry/froglights"),
    "crafter_chain": ("minecraft:adventure/crafters_crafting_crafters",),
    "cure_zombie_villager": ("minecraft:story/cure_zombie_villager",),
    "enter_end_gateway": ("minecraft:end/enter_end_gateway",),
    "find_end_city": ("minecraft:end/find_end_city", "minecraft:end/elytra"),
    "hit_bullseye": ("minecraft:adventure/bullseye",),
    "kill_near_sculk_catalyst": ("minecraft:adventure/kill_mob_near_sculk_catalyst",),
    "levitate_fifty": ("minecraft:end/levitate",),
    "make_sign_glow": ("minecraft:husbandry/make_a_sign_glow",),
    "manage_wolf_armor": ("minecraft:husbandry/remove_wolf_armor", "minecraft:husbandry/repair_wolf_armor"),
    "read_chiseled_bookshelf": ("minecraft:adventure/read_power_of_chiseled_bookshelf",),
    "scrape_lit_copper_bulb": ("minecraft:adventure/lighten_up",),
    "silk_touch_bee_nest": ("minecraft:husbandry/silk_touch_nest",),
    "smith_netherite_hoe": ("minecraft:husbandry/obtain_netherite_hoe",),
    "sniper_duel": ("minecraft:adventure/sniper_duel",),
    "spyglass_observe": ("minecraft:adventure/spyglass_at_parrot", "minecraft:adventure/spyglass_at_ghast"),
    "summon_iron_golem": ("minecraft:adventure/summon_iron_golem",),
    "tame_animal": ("minecraft:husbandry/tame_an_animal",),
    "trade_world_height": ("minecraft:adventure/trade_at_world_height",),
    "transplant_creaking_heart": ("minecraft:adventure/heart_transplanter",),
    "trim_armor": ("minecraft:adventure/trim_with_any_armor_pattern",),
    "unlock_trial_vault": ("minecraft:adventure/under_lock_and_key",),
    "wind_charge_bounce": ("minecraft:adventure/who_needs_rockets",),
}


# 经 local-target 真模型（Qwen3.6-Flash）20 步压测抽测调优（见 docs/06）
SKILL_SYSTEM_PROMPT = """你是 Minecraft 生存 Agent 的目标选择器。每次只输出一个单行 JSON 对象，不要输出任何其他文字、不要用 Markdown 代码块。

格式必须严格是：
{"skill": "...", "args": {}, "why": "..."}

要求（错一个就会被拒绝）：
- skill：只能从「可启动技能」清单里选，不能自创；清单里没列出的技能现在启动不了
- args：对象，键和取值范围必须符合清单里该技能的签名；写「必须」的参数只能取那个值
- 上次输出被拒绝时会附上错误原文，按它改正后重新输出完整 JSON；再被拒一次就交给规则，不会再问
- why：一句话简短原因（20 字以内）
- 你不需要也不能提供坐标或实体编号，找目标是技能自己的事
- 生存优先：血量低、饥饿、天黑、附近有敌对生物时先选处理危险的技能
- 食物节制原则：有效食物底仓（含生肉熟化与在烤租约）低于 14 点才考虑专程补粮，平时推进主线。常规补粮目标是 32 点，但安全近场的干草、成熟浆果和畜群可以多收
- hunt_mob 只用于菜单所列敌怪及战斗掉落，不用于猪羊牛（pig/sheep/cow）或肉类掉落。需要采食时，仅当 gather_food 可选且有安全食物来源才选它（args: {"hunt": true}）；无来源或不可选时换其他技能
- 避开刚失败的目标：参考「最近失败」，不要原样重复刚失败的同一技能与参数；若某目标因缺原料、无裸露方块或路径不通失败，优先换前置采集/探索技能或换参数
- 科技推进顺序：空手先采木 -> 合成木镐 -> 已有木镐后选 mine_stone 挖圆石（勿重复合成已拥有的同级工具）-> 圆石够后再升级石镐/石剑/熔炉；选合成类技能前先核对背包原料是否够配方"""


def meets_verification(cls: type[Skill], min_verified: str) -> bool:
    """规则队列、模型和聚焦共用技能验证门槛。"""
    return VERIFIED_LEVELS.index(cls.verified) >= VERIFIED_LEVELS.index(min_verified)


def _usable(registry: dict, min_verified: str) -> dict[str, type[Skill]]:
    return {n: c for n, c in sorted(registry.items()) if meets_verification(c, min_verified)}


def _adv_done_reason(cls: type[Skill], state: "State") -> str:
    required = _SKILL_DONE_ADVANCEMENTS.get(cls.name)
    if required:
        completed = state.completed_advancements
        if all(adv in completed for adv in required):
            return "对应成就已达成"
    return ""


def _menu_entry(cls: type[Skill], state: "State", now: float) -> tuple[str, dict[str, Param]]:
    if reason := _adv_done_reason(cls, state):
        card_hit("C-928", "从可启动技能菜单剔除已达成的一次性成就")
        return reason, cls.params
    reason, params = cls.menu_entry(state)
    goal = cls.goal
    if reason or not goal or not _COOLDOWN:
        return reason, params
    if "{" not in goal:
        rem = _COOLDOWN.get(cls.failure_scope(goal, state), 0.0) - now
        return (f"目标 {goal} 刚失败冷却中（剩 {rem:.0f}s）" if rem > 0 else ""), params

    # An open-ended template field leaves unknown goals; don't hide its other choices.
    fields = dict.fromkeys(field for _, field, _, _ in Formatter().parse(goal) if field is not None)
    if not fields or any(name not in params or not params[name].choices for name in fields):
        return "", params

    ready: dict[str, set] = {name: set() for name in fields}
    next_ready = None
    for values in product(*(params[name].choices for name in fields)):
        args = dict(zip(fields, values))
        until = _COOLDOWN.get(cls.failure_scope(goal.format(**args), state), 0.0)
        if until > now:
            next_ready = until if next_ready is None else min(next_ready, until)
        else:
            for name, value in args.items():
                ready[name].add(value)
    if next_ready is None:
        return "", params
    if not any(ready.values()):
        card_hit("C-377", "模板技能的全部可选目标均在冷却，暂不可启动")
        return f"所有可选目标冷却中（最早剩 {math.ceil(next_ready - now)}s）", params

    # A choice stays visible if any combination containing it is ready.
    filtered = params
    for name, values in ready.items():
        param = params[name]
        choices = tuple(choice for choice in param.choices if choice in values)
        if choices != param.choices:
            if filtered is params:
                filtered = params.copy()
                card_hit("C-377", "从技能菜单剔除冷却中的模板选项及其默认值")
            filtered[name] = replace(param, choices=choices,
                                     default=param.default if param.default in choices else REQUIRED)
    return "", filtered


#: 枚举组合超过这个数就不再逐个试 can_start，宁可多列一个也不误删技能。
_MAX_MENU_VARIANTS = 64


def _finite_choices(param: Param) -> Optional[tuple]:
    """菜单可枚举的有限取值：显式 choices 或 bool；连续数值参数不枚举。"""
    if param.internal:
        return None
    if param.choices:
        return tuple(param.choices)
    if param.type is bool:
        return (True, False)
    return None


def _starts(cls: type[Skill], state: "State", args: dict) -> bool:
    """用一组参数实例化并按 `can_start` 实测；实例化失败等同于不可启动。"""
    try:
        bound, errs = bind_args(cls, args)
        if errs:
            return False
        return bool(cls(**bound).can_start(state))
    except Exception:  # 菜单渲染不能因为某个技能的前置检查异常而整体失败
        return False


def _narrow_startable(cls: type[Skill], state: "State",
                      params: dict[str, Param]) -> tuple[str, dict[str, Param]]:
    """只看 `can_start` 为真的参数组合，把菜单签名缩到实际能启动的取值。

    枚举所有非内部 choices/bool 参数（上限 `_MAX_MENU_VARIANTS` 组）；总数超限时
    保持原菜单，避免为了筛参数漏掉一个本来能用的技能。
    """
    names = [name for name, param in params.items() if _finite_choices(param) is not None]
    domains = {name: _finite_choices(params[name]) for name in names}
    # 必填但不可枚举的参数（比如必填 int）无法在菜单里试出合法值，保持原签名交给模型。
    if any(param.required and name not in domains
           for name, param in cls.params.items() if not param.internal):
        return "", params
    total = 1
    for name in names:
        total *= len(domains[name])
    if total > _MAX_MENU_VARIANTS:
        return "", params

    legal: dict[str, set] = {name: set() for name in names}
    found = 0
    for combo in product(*(domains[name] for name in names)):
        values = dict(zip(names, combo))
        if not _starts(cls, state, values):
            continue
        found += 1
        for name, value in values.items():
            legal[name].add(value)
    if not found:
        return "当前没有可启动的参数取值", params

    narrowed = params
    for name in names:
        choices = tuple(value for value in domains[name] if value in legal[name])
        if len(choices) == len(domains[name]):
            continue
        if narrowed is params:
            narrowed = params.copy()
        param = params[name]
        if param.required:
            default = REQUIRED
        elif len(choices) == 1:
            default = choices[0]
        else:
            default = param.default if param.default in choices else REQUIRED
        narrowed[name] = replace(param, choices=choices, default=default)
    return "", narrowed


def _startable_entry(cls: type[Skill], state: "State", now: float) -> tuple[str, dict[str, Param]]:
    """菜单候选：先过原有 blocked/冷却门槛，再按 `can_start` 缩小参数取值。"""
    reason, params = _menu_entry(cls, state, now)
    if reason:
        return reason, params
    return _narrow_startable(cls, state, params)


def _signature(params: dict[str, Param]) -> str:
    """把参数声明渲染成一行：菜单和拒绝回喂共用同一种写法。"""
    parts = []
    for name, param in params.items():
        if param.internal:
            continue
        if param.type is bool and param.choices:
            parts.append(f"{name}: 必须 {'true' if param.choices[0] else 'false'}")
        else:
            parts.append(param.describe(name))
    return ", ".join(parts)


def has_ready_skill(state: "State", registry: Optional[dict] = None, min_verified: str = "live") -> bool:
    """当前是否存在至少一个菜单可选技能（避免空菜单白烧 LLM token）。"""
    now = time.time()
    for cls in _usable(REGISTRY if registry is None else registry, min_verified).values():
        if not _startable_entry(cls, state, now)[0]:
            return True
    return False


def cooling_menu_goals(state: "State", registry: dict[str, type[Skill]], min_verified: str) -> frozenset[str]:
    """可用菜单中仅因整类冷却而暂不可选的目标键。"""
    now = time.time()
    return frozenset(
        key for cls in registry.values()
        if meets_verification(cls, min_verified) and not cls.blocked(state)
        and _COOLDOWN.get(key := cls.failure_scope(cls.goal, state), 0.0) > now
        and not _adv_done_reason(cls, state)
    )


def menu(state: "State", registry: Optional[dict] = None, min_verified: str = "live", *,
         include_held: bool = False) -> str:
    """渲染给模型的技能菜单：只列当前真能启动的技能和合法参数取值。

    `include_held=True` 时把不可启动的原因也附在后面，仅用于人工排查；模型菜单默认不带
    ——54% 的模型调用就是照「暂不可启动」清单盲选后被拒的。
    """
    ready, held = [], []
    now = time.time()
    for name, cls in _usable(REGISTRY if registry is None else registry, min_verified).items():
        reason, params = _menu_entry(cls, state, now)
        if not reason:
            reason, params = _narrow_startable(cls, state, params)
            if reason:
                card_hit("C-1524", f"菜单剔除参数不可启动的 {name}")
        if reason:
            held.append(f"- {name}：{reason}")
            if name == "emergency_escape":
                card_hit("C-1524", f"紧急逃跑不进模型菜单：{reason}")
            continue
        signature = []
        for param_name, param in params.items():
            if param.internal:
                if (name, param_name) == ("smelt_iron", "collect_only"):
                    card_hit("C-820", f"战术菜单隐藏 {name}.{param_name} 内部参数")
                elif (name, param_name) == ("night_shelter", "emergency_bury"):
                    card_hit("C-1177", "战术菜单隐藏 night_shelter.emergency_bury 内部参数")
                elif (name, param_name) in {
                    ("smelt_copper", "local_pickup_only"),
                    ("gather_food", "shelter_only"),
                    ("gather_food", "hay_only"),
                    ("night_shelter", "mine_refuge_only"),
                    ("hunt_mob", "solo_only"),
                }:
                    card_hit("C-839", f"战术菜单隐藏 {name}.{param_name} 内部参数")
            elif param.type is bool and param.choices:
                signature.append(f"{param_name}: 必须 {'true' if param.choices[0] else 'false'}")
            else:
                signature.append(param.describe(param_name))
        ready.append(f"- {name}({', '.join(signature)}) — {cls.description}")
        if name == "gather_food":
            card_hit("C-1172", "战术菜单展示补粮的 cook/hunt 组合约束")
    lines = ["可启动技能（只能从这里选）：", *(ready or ["- （无）"])]
    if held and include_held:
        lines += ["暂不可启动（原因）：", *held]
    return "\n".join(lines)


def resolve_choice(obj: Any, state: Optional["State"], registry: Optional[dict],
                   min_verified: str) -> tuple[Optional[Skill], list[str], Optional[str]]:
    """解析候选；若拒绝发生在冷却检查，另返回实际冷却键（可能由参数决定）。"""
    if not isinstance(obj, dict):
        return None, ["输出必须是 JSON object"], None
    errs: list[str] = []
    if "why" in obj and not isinstance(obj["why"], str):
        errs.append("why 必须是字符串")
    usable = _usable(REGISTRY if registry is None else registry, min_verified)
    name = obj.get("skill")
    cls = usable.get(name) if isinstance(name, str) else None
    if cls is None:
        hint = list(usable)
        if state is not None:
            ready = [key for key, candidate in usable.items()
                     if not _startable_entry(candidate, state, time.time())[0]]
            hint = ready or hint
        return None, errs + [f"skill 必须是以下之一: {', '.join(hint) or '（无）'}；收到 {name!r}"], None
    bound, arg_errs = bind_args(cls, obj.get("args"), for_model=True)
    errs.extend(arg_errs)
    if errs:
        if arg_errs and state is not None:
            legal = _signature(_menu_entry(cls, state, time.time())[1])
            if legal:
                errs.append(f"{name} 当前可用的参数写法：{legal}")
        return None, errs, None
    if state is not None:
        if reason := _adv_done_reason(cls, state):
            card_hit("C-928", "拒绝模型选择已达成的一次性成就技能")
            return None, [f"{name} 现在不可启动：{reason}"], None
        reason = cls.blocked(state)
        if reason:
            return None, [f"{name} 现在不可启动：{reason}"], None
    skill = cls(**bound)
    cooldown_key = skill.cooldown_key(state)
    if _COOLDOWN.get(cooldown_key, 0.0) > time.time():
        return None, [f"{skill.goal} 刚失败过，还在冷却，换一个目标"], cooldown_key
    if state is not None and not skill.can_start(state):
        reason, legal_params = _startable_entry(cls, state, time.time())
        if reason:
            hint = "当前没有可启动的参数组合"
        else:
            hint = f"当前可启动的取值：{_signature(legal_params)}"
        return None, [f"{name} 在参数 {bound} 下不可启动；{hint}，换参数或换技能"], None
    return skill, [], None


def validate_choice(obj: Any, state: Optional["State"] = None, registry: Optional[dict] = None,
                    min_verified: str = "live") -> tuple[bool, list[str]]:
    """校验模型的技能选择。返回 (是否合法, 错误列表)；错误信息可直接回喂给模型。"""
    skill, errs, _ = resolve_choice(obj, state, registry, min_verified)
    return skill is not None, errs


def from_choice(obj: Any, state: Optional["State"] = None, registry: Optional[dict] = None,
                min_verified: str = "live") -> Skill:
    """校验通过后返回绑定好参数的技能实例；不通过抛 ValueError。"""
    skill, errs, _ = resolve_choice(obj, state, registry, min_verified)
    if skill is None:
        raise ValueError("技能选择不合法: " + " | ".join(errs))
    return skill


def choose(llm: "LLMClient", state_summary: str, state: "State", *, recent_failures: str = "",
           registry: Optional[dict] = None, min_verified: str = "live", attempts: int = 2,
           thinking: bool = False, total_timeout: Optional[float] = None,
           usage_out: Optional[dict[str, int]] = None,
           rejected_cooldowns: Optional[list[Optional[str]]] = None,
           menu_text: Optional[str] = None,
           ) -> tuple[Optional[Skill], list[str], int]:
    """让模型从菜单里选一个技能。返回 (技能实例或 None, 最后一次的错误列表, 实际调用次数)。

    `state_summary` 与 `recent_failures` 由主循环准备；未传入 `menu_text` 时菜单在这里现算。
    返回 None 时由调用方走规则兜底，不重试、不等待。
    被校验拒绝时至少带错误原文重问一次；调用方只给一次机会时（如后台兜底）由这里补问，
    两次都被拒才返回 None（调用方走规则）。
    若传入 `usage_out`，会把本次决策（含多次重问）消耗的 token 累加写入其中。
    `rejected_cooldowns` 只记录经技能校验器拒绝的回复，每次拒绝写入实际冷却键或 None。
    """
    if menu_text is None:
        menu_text = menu(state, registry, min_verified)
    user = f"当前状态：\n{state_summary}\n\n{menu_text}\n"
    if recent_failures:
        user += f"\n最近失败：\n{recent_failures}\n"

    rejected_once = False

    def check(obj: Any) -> tuple[bool, list[str]]:
        nonlocal rejected_once
        skill, errors, key = resolve_choice(obj, state, registry, min_verified)
        if skill is None:
            if rejected_cooldowns is not None:
                rejected_cooldowns.append(key)
            rejected_once = True
        return skill is not None, errors

    budget = max(1, int(attempts))
    started = time.monotonic()
    obj, errors, used = llm.ask_json(
        SKILL_SYSTEM_PROMPT, user, check,
        attempts=budget, thinking=thinking, total_timeout=total_timeout,
        usage_out=usage_out)
    # 传输失败/熔断/预算耗尽不补问；校验拒绝或回复里没有合法 JSON 才值得带上原因再问一次。
    retryable = rejected_once or (bool(errors) and not errors[0].startswith("调用失败"))
    if obj is None and retryable and budget < 2:
        # 后台兜底只给一次机会：校验拒绝/JSON 不可解析也带原因补问一次，别让一次写错白烧这次决策。
        remaining = None
        if total_timeout is not None:
            remaining = max(0.05, float(total_timeout) - (time.monotonic() - started))
        first_usage = dict(usage_out) if usage_out is not None else None
        retry_user = user + ("\n上次输出被校验拒绝，错误如下，请修正后重新输出完整 JSON：\n- "
                             + "\n- ".join(errors[:8]) + "\n")
        obj, errors, again = llm.ask_json(
            SKILL_SYSTEM_PROMPT, retry_user, check, attempts=1, thinking=thinking,
            total_timeout=remaining, usage_out=usage_out)
        used += again
        if usage_out is not None and first_usage is not None:
            for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
                usage_out[key] = usage_out.get(key, 0) + first_usage.get(key, 0)
        card_hit("C-1524", "模型输出被拒或不可解析，带原因重选一次")
    if obj is None:
        return None, errors, used
    return from_choice(obj, state, registry, min_verified), [], used
