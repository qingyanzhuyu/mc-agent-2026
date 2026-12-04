"""Order mining supplies by unresolved scoring goals, without expanding surface tasks."""
from ..skills.mine_shelter import KIND as MINE_SHELTER
from ..skills.night_mine_branch import NightMineBranch
from ..skills.t2_overworld import SummonIronGolem
from ..skills.t4_quick_exploits import _crafter_plan
from ..skills.world_memo import memo_for
from .goals import is_goal_achieved, is_goal_stopped_out

_MATERIAL = 'night_mine_materials'
_BRANCH = NightMineBranch.name
_BUCKETS = ('bucket', 'water_bucket', 'lava_bucket', 'milk_bucket', 'powder_snow_bucket',
            'cod_bucket', 'salmon_bucket', 'pufferfish_bucket', 'tropical_fish_bucket',
            'axolotl_bucket', 'tadpole_bucket')


def _pending(rules, state, gid):
    goal = rules.ledger_map.get(gid)
    return (goal is not None and goal in rules._night_work_goals and gid not in rules._abandoned_goals
            and not is_goal_stopped_out(goal, rules.ep_goal_fails, rules.ep_goal_elapsed)
            and not is_goal_achieved(goal, state, rules.completed_advancements))


def mine_supply_candidates(rules, state, shelter):
    """Only station-bound tasks here; none may navigate to a surface resource."""
    sealed = shelter is not None and shelter.get('kind') == MINE_SHELTER
    lava = _pending(rules, state, 'lava_bucket')
    obsidian = _pending(rules, state, 'form_obsidian')
    if sealed:
        if lava and state.count('bucket'):
            yield 'lava_bucket', _MATERIAL, {'item': 'lava_bucket'}
        if obsidian:
            yield 'form_obsidian', _MATERIAL, {'item': 'obsidian', 'count': 1}
        if (_pending(rules, state, 'enter_the_nether')
                and not (state.count('flint') or state.count('flint_and_steel'))):
            yield 'enter_the_nether', _MATERIAL, {'item': 'flint'}
    enchant = _pending(rules, state, 'enchant_item')
    if enchant:
        if not state.count('lapis_lazuli'):
            yield 'enchant_item', _BRANCH, {'item': 'lapis_lazuli'}
        if sealed and state.count('obsidian') < 4 and not state.count('enchanting_table'):
            yield 'enchant_item', _MATERIAL, {'item': 'obsidian', 'count': 4}
    if (_pending(rules, state, 'crafters_crafting_crafters')
            and any(item == 'redstone' for item, _ in _crafter_plan(state).missing)):
        yield 'crafters_crafting_crafters', _BRANCH, {'item': 'redstone'}

    raw = state.count('raw_iron') + 9 * state.count('raw_iron_block')
    ingots = state.count('iron_ingot')
    if _pending(rules, state, 'use_lodestone'):
        needed = 4 * (not state.count('compass')) + (not state.count('lodestone'))
        if ingots + raw < needed:
            yield 'use_lodestone', _BRANCH, {'item': 'raw_iron'}
    if _pending(rules, state, 'summon_iron_golem'):
        pumpkin = (state.count('carved_pumpkin') or state.count('pumpkin')
                   or next(iter(SummonIronGolem._pumpkin_targets(state, memo_for(state))), None))
        if pumpkin and SummonIronGolem._surplus_ingots(state) + raw < 0:
            yield 'summon_iron_golem', _BRANCH, {'item': 'raw_iron'}
    if ((lava or obsidian or enchant) and sum(state.count(item) for item in _BUCKETS) == 1
            and ingots + raw < 3):
        yield 'lava_bucket' if lava else 'form_obsidian' if obsidian else 'enchant_item', _BRANCH, {'item': 'raw_iron'}
    yield None, _BRANCH, {'item': 'prospect'}
