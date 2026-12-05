"""Dispatch the circuit breaker's pending remedies without bypassing survival."""
from __future__ import annotations

from time import monotonic

from ..cardhit import card_hit
from ..client import ApiError, FATAL
from ..runtime import safety_proximity_hostile
from ..skills.breakout import BreakoutPitCraft, BreakoutTerrain, BreakoutTravel, safety_intent_blocks_breakout
from ..skills.combat_eval import RANGED_MOBS
from ..skills.combat_materials import carried_sword
from ..skills.items import SOLID_SUPPORT, bare, total_placeable
from ..skills.night_shelter import is_night_shelter_window, shelter_at_stance, shelter_hazard
from ..skills.safety_escape import EmergencyEscape
from ..skills.sightline import block_cell
from ..skills.surface_return import is_underground
from .breakout_control import chunk_of
from .context import is_daytime

_FILL = (
    ('smelt_iron', {'count': 1}), ('mine_stone', {'count': 3}),
    ('gather_wood', {'count': 2}), ('craft_gear', {'item': 'stick'}),
)


def choose_breakout(rules, state, *, wet_escape: bool = False):
    from .policy import PlanDecision

    control = rules.breakout
    if control is None:
        return None
    cfg = control.config
    st = state.st
    day = is_daytime(state) is True and not is_night_shelter_window(st)
    level = control.pending_level(rules._clock(), allow_landmark=day)
    if level is None or (wet_escape and level != 4):
        return None
    if state.in_safe_mode or st.get('in_lava') or st.get('submerged') or not state.ready:
        return None
    if safety_intent_blocks_breakout(state.safety_intent):
        card_hit('C-1404', '非 soft 安全意图阻止派发待处理的破局')
        return None
    wet = st.get('in_water') is True
    if level == 4 and (st.get('on_ground') is True or wet):
        skill = BreakoutTerrain()
    elif wet or st.get('on_ground') is not True:
        return None
    elif shelter_at_stance(state, st) is not None:
        return None  # Normal sealed work and the existing dawn exit own this stance.
    elif level == 2:
        skill = next((s for name, args in _FILL if (day or name == 'craft_gear')
                      and (name != 'smelt_iron' or state.count('raw_iron') > 0)
                      and (s := rules._try_make(name, args, state)) is not None), None)
        if skill is None:
            skill = (BreakoutTravel(minimum=cfg.relief_distance, maximum=cfg.relocate_max,
                                    edge_margin=cfg.edge_margin, route_budget_s=cfg.route_budget_s)
                     if day else BreakoutTerrain(shelter_only=True))
    elif not day:
        skill = BreakoutTerrain(shelter_only=True)
    elif is_underground(state):
        return rules._choose_surface_return(state, f'破局 L{level} 需要先返回地表')
    else:
        skill = BreakoutTravel(minimum=cfg.relocate_min, maximum=cfg.relocate_max,
                               edge_margin=cfg.edge_margin, landmark=level == 6, route_budget_s=cfg.route_budget_s)
    if control.skill_held(skill.name, chunk_of(state), rules._clock()):
        return None
    skill.breakout_level = level
    control.dispatched(level)
    card_hit('C-1342', f'破局 L{level} 派发 {skill.name}')
    return PlanDecision(skill, 'rule', f'破局 L{level}: {skill.name}',
                        safety_escape=wet_escape, objective_deferred=True)


def choose_breakout_pit_work(rules, state, info):
    from .policy import PlanDecision

    if not info.get('breakout_night_work') or BreakoutPitCraft.next_item(state) is None:
        return None
    skill = BreakoutPitCraft()
    if (skill.is_cooling(state) or rules.environment_block(skill.goal) is not None
            or (rules.breakout is not None and rules.breakout.skill_held(skill.name, chunk_of(state), rules._clock()))):
        return None
    return PlanDecision(skill, 'rule', '破局 L3 保留出口材料，封口内先做随身合成', objective_deferred=True)


def isolated_breakout_hostile(rules, state, st) -> bool:
    """Only ignore an observed mob if there is a complete verified barrier, not merely bad aim."""
    control = rules.breakout
    if control is None or not control.flee_pending(rules._clock()) or not st.get('on_ground'):
        return False
    target = st.get('nearest_hostile') or {}
    if (type(target.get('id')) is not int or not isinstance(dist := target.get('dist'), (int, float))
            or dist < 2 or state.get_recent_hurt(max_age_s=control.config.flee_window_s)):
        return False
    if (shelter := shelter_at_stance(state, st)) is not None and not shelter_hazard(state, st):
        return True
    read = rules._read_block
    state.breakout_barrier = None
    if not callable(read) or not st.get('pos'):
        return False
    x, y, z = block_cell(st['pos'])
    shell = [(x, y + dy, z) for dy in (-1, 2)]
    shell.extend((x + dx, y + dy, z + dz) for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)) for dy in (0, 1))
    stance = (st['pos'], state.world_scope(), state.connection_epoch, state._support_revision,
              state.last_hurt_at, state.hp)
    try:
        closed = all(bare((read(cell) or {}).get('name')) in SOLID_SUPPORT for cell in shell)
    except ApiError as error:
        if error.kind == FATAL:
            raise
        return False
    if closed:
        state.breakout_barrier = (target, *stance, monotonic() + control.config.isolation_s)
        card_hit('C-1342', 'L5 核验怪物与脚格无可达通路，解除无效逃跑')
        return not safety_proximity_hostile(state, state.st)
    return False


def choose_breakout_defense(rules, state):
    from .policy import PlanDecision

    control = rules.breakout
    if control is None or not control.flee_pending(rules._clock()):
        return None
    st = state.st
    target = safety_proximity_hostile(state, st)
    dist = target.get('dist')
    if not isinstance(dist, (int, float)) or type(target.get('id')) is not int or not st.get('on_ground'):
        return None
    cfg = control.config
    sword = carried_sword(state)
    target_name = bare(target.get('name')).strip().lower()
    ranged_standoff = dist > cfg.melee_distance and target_name in RANGED_MOBS
    materials = total_placeable(state)
    # The standing box needs four usable blocks; below that the seal would fail on dispatch.
    needs_cover = state.hp < cfg.retreat_hp or not sword or (ranged_standoff and materials >= 4)
    cover = needs_cover and materials >= 4
    if needs_cover and not cover:
        control.clear_flee(rules._clock())
        card_hit('C-1353', 'L5 无可用封口材料，解除锁定交还普通避险')
        return None
    if not cover and dist > cfg.melee_distance:
        if ranged_standoff:
            # A shooter backs off faster than the sword can close; normal escape owns this fight.
            control.clear_flee(rules._clock())
            card_hit('C-1391', 'L5 远程敌怪超出近战距且材料不足四块，交还普通避险')
            return None
        card_hit('C-1391', 'L5 近战等待补两秒唤醒，不裸等')
        return PlanDecision(None, 'idle', '破局 L5 停止追逃，等可就地反击的距离', safety_escape=True,
                            idle_wake_on='cooldown', cooldown_remaining_s=2.0)
    if not (escape := rules._build_emergency_escape('flee', state, ignore_cooldown=True)):
        return None
    if not isinstance(escape, EmergencyEscape):
        return None
    escape.stalled_flee = True
    escape.counter_target = (bare(target.get('name')), target['id'])
    escape.breakout_defense = (None if cover else sword, cfg.retreat_hp, cfg.melee_distance)
    escape.finish_breakout_defense = lambda: control.clear_flee(rules._clock())
    card_hit('C-1342', '破局 L5：撤退改原地封口' if cover else '破局 L5：撤退改原地持剑反击')
    return PlanDecision(escape, 'rule', '破局 L5 原地封口' if cover else '破局 L5 原地反击', safety_escape=True)
