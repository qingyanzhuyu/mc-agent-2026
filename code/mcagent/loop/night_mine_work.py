"""Order mining supplies by unresolved scoring goals, without expanding surface tasks."""
from ..skills.enchant import known_enchanting_table
from ..skills.mine_shelter import KIND as MINE_SHELTER
from ..skills.night_mine_branch import NightMineBranch
from ..skills.pick_budget import BUCKET_KIT_SIZE, bucket_kit_count, iron_pick_replacement_urgent
from ..skills.side_materials import GatherRedstone
from ..skills.t4_quick_exploits import _crafter_plan
from ..skills.world_memo import memo_for
from .goals import _BUCKET_INGOTS, is_goal_achieved, is_goal_stopped_out
from .objective_opportunities import enchant_preparation_ready
from .side_goal_prep import lodestone_redstone_available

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


def mine_supply_candidates(rules, state, shelter, *, score_chain_only=False, covered_descent=False):
    """Keep work local; after optional armor, only prepare pending scoring chains."""
    sealed = shelter is not None and shelter.get('kind') == MINE_SHELTER
    if score_chain_only and not sealed:
        return
    lava = _pending(rules, state, 'lava_bucket')
    obsidian = _pending(rules, state, 'form_obsidian')
    take_lava = sealed and lava and state.count('bucket') > 0
    save_bucket = score_chain_only and take_lava and state.count('bucket') == 1 and not state.count('water_bucket')
    if sealed:
        if take_lava and not save_bucket:
            yield 'lava_bucket', _MATERIAL, {'item': 'lava_bucket'}
        if obsidian:
            yield 'form_obsidian', _MATERIAL, {'item': 'obsidian', 'count': 1}
        if (not score_chain_only and _pending(rules, state, 'enter_the_nether')
                and not (state.count('flint') or state.count('flint_and_steel'))):
            yield 'enter_the_nether', _MATERIAL, {'item': 'flint'}
    enchant = _pending(rules, state, 'enchant_item')
    enchant_needs_obsidian = (enchant and state.count('obsidian') < 4 and not state.count('enchanting_table')
                             and enchant_preparation_ready(state, state.st) and not known_enchanting_table(state))
    if enchant:
        if not state.count('lapis_lazuli'):
            yield 'enchant_item', _BRANCH, {'item': 'lapis_lazuli'}
        if sealed and enchant_needs_obsidian:
            yield 'enchant_item', _MATERIAL, {'item': 'obsidian', 'count': 4}
    if not score_chain_only and _pending(rules, state, 'crafters_crafting_crafters'):
        missing = next((qty for item, qty in _crafter_plan(state).missing if item == 'redstone'), 0)
        if missing:
            if sealed:
                yield 'crafters_crafting_crafters', GatherRedstone.name, {'count': state.count('redstone') + missing}
            yield 'crafters_crafting_crafters', _BRANCH, {'item': 'redstone'}

    raw = state.count('raw_iron') + 9 * state.count('raw_iron_block')
    ingots = state.count('iron_ingot')
    if score_chain_only:
        bucket_goal = 'lava_bucket' if lava else 'form_obsidian' if obsidian else 'enchant_item' if enchant_needs_obsidian else None
        if bucket_goal and not iron_pick_replacement_urgent(state):
            missing = BUCKET_KIT_SIZE - bucket_kit_count(state)
            if missing > 0 and ingots + raw < missing * _BUCKET_INGOTS:
                yield bucket_goal, _BRANCH, {'item': 'raw_iron'}
        if save_bucket:  # Keep the last empty bucket usable for water while other work can advance.
            yield 'lava_bucket', _MATERIAL, {'item': 'lava_bucket'}
        if covered_descent:  # Extend a verified sealed branch only if no score prep can start.
            yield None, _BRANCH, {'item': 'prospect', 'deepen': True}
        return

    if _pending(rules, state, 'use_lodestone'):
        if sealed and lodestone_redstone_available(state, state.st, memo_for(state)):
            yield 'use_lodestone', GatherRedstone.name, {'count': 1}
        needed = 4 * (not state.count('compass')) + (not state.count('lodestone'))
        if ingots + raw < needed:
            yield 'use_lodestone', _BRANCH, {'item': 'raw_iron'}
    if ((lava or obsidian or enchant_needs_obsidian) and sum(state.count(item) for item in _BUCKETS) == 1
            and ingots + raw < 3):
        yield 'lava_bucket' if lava else 'form_obsidian' if obsidian else 'enchant_item', _BRANCH, {'item': 'raw_iron'}
    yield None, _BRANCH, {'item': 'prospect', 'deepen': sealed and covered_descent}
