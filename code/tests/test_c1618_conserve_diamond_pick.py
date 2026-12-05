import unittest

from mcagent.skills import mine_exit_steps as steps
from mcagent.skills.night_shelter import NightShelter
from mcagent.skills.scripted_world import ScriptedWorld
from mcagent.skills.surface_return import _Guard
from mcagent.skills.testing import drive
from tests.test_underground_surface_return_gate import CutPillarWorld


class ShelterWorld(ScriptedWorld):
    held = 'diamond_pickaxe'

    def inventory(self, timeout=10):
        inv = super().inventory(timeout)
        inv['held'] = next(row for row in inv['items'] if row['name'] == self.held)
        return inv

    def equip(self, item, slot='hand', *, stop_on=None):
        result = super().equip(item, slot=slot, stop_on=stop_on)
        self.held = item
        return result


class MixedPickPillar(CutPillarWorld):
    def __init__(self, *, stone_uses, diamond_uses, copper_uses=0):
        super().__init__(pick_left=stone_uses)
        self.items['diamond_pickaxe'] = 1
        if copper_uses:
            self.items['copper_pickaxe'] = 1
        self.uses = {'diamond_pickaxe': diamond_uses, 'copper_pickaxe': copper_uses}
        self.tools = []

    def inventory(self, timeout=10):
        inv = super().inventory(timeout)
        for row in inv['items']:
            if row['name'] in self.uses:
                row['durability'] = [self.uses[row['name']], 1561 if row['name'] == 'diamond_pickaxe' else 190]
        return inv

    def dig(self, pos, collect=True, *, tool=None, stop_on=None):
        if self.st.get('jumping'):
            raise AssertionError('must dig from a grounded stance')
        # The gateway's auto mode prefers the faster diamond pick.
        tool = tool or 'diamond_pickaxe'
        self.tools.append(tool)
        if tool == 'stone_pickaxe':
            return {**super().dig(pos, collect=collect, stop_on=stop_on), 'tool': tool}
        self.uses[tool] -= 1
        return {'dug': self.blocks.pop(tuple(pos)), 'tool': tool}


class ConserveDiamondPick(unittest.TestCase):
    def cut_pillar_takeoff(self, world):
        ex, state = world.session()
        origin = steps.block_cell(world.bottom)
        guard = _Guard(ex, state)
        blocks = steps._pillar_space(ex, origin, cut_column=True, sky_open=guard.sky_open)
        drive(steps._cut_pillar_takeoff(guard, origin, blocks, 63, bootstrap=True), ex, state)

    def test_pillar_uses_stone_then_copper_when_stone_breaks(self):
        world = MixedPickPillar(stone_uses=1, copper_uses=8, diamond_uses=8)
        self.cut_pillar_takeoff(world)
        self.assertEqual(world.tools, ['stone_pickaxe', 'copper_pickaxe'])
        self.assertEqual(world.uses['diamond_pickaxe'], 8)

    def test_pillar_does_not_spend_exit_reserve(self):
        world = MixedPickPillar(stone_uses=1, diamond_uses=steps.PICK_RESERVE - 1)
        self.cut_pillar_takeoff(world)
        self.assertEqual(world.tools, [])
        self.assertEqual(world.blocks[0, 42, 0], 'stone')

    def test_shelter_hard_cut_pins_cheapest_usable_pick(self):
        cell = (1, 64, 0)
        cases = (
            ('cobblestone', ('stone_pickaxe', 'copper_pickaxe', 'iron_pickaxe'), 'stone_pickaxe'),
            ('iron_ore', ('wooden_pickaxe', 'copper_pickaxe', 'iron_pickaxe'), 'copper_pickaxe'),
            ('deepslate', ('iron_pickaxe',), 'iron_pickaxe'),
            ('granite', (), 'diamond_pickaxe'),
            ('obsidian', ('stone_pickaxe', 'iron_pickaxe'), 'diamond_pickaxe'),
        )
        for block, lower, expected in cases:
            with self.subTest(block=block):
                world = ShelterWorld(pos=(0.5, 64, 0.5), blocks={cell: block},
                                     items=dict.fromkeys(('diamond_pickaxe', *lower), 1))

                def dig(world, *, pos, collect, stop_on, tool=None):
                    self.assertEqual(tool or 'diamond_pickaxe', expected)
                    return {'dug': world.blocks.pop(tuple(pos)), 'tool': tool or 'diamond_pickaxe'}

                world.queue('dig', dig)
                ex, state = world.session()
                shelter = NightShelter()
                drive(shelter._dig_at(ex, state, cell, target_name=block, collect=False, dim='overworld'), ex, state)
                self.assertNotIn(cell, world.blocks)
