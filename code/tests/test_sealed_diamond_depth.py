"""C-1584: reach the diamond layer without sacrificing a reversible dry staircase."""
import unittest

from mcagent.loop.policy import RulePlanner
from mcagent.runtime import EnvBlocked
from mcagent.skills.diamond import MineDiamond
from mcagent.skills.mine_shelter import seal_mine
from mcagent.skills.sightline import block_cell
from mcagent.skills.testing import drive
from mcagent.skills.world_memo import memo_for
from test_underground_night import MineWorld, actions


class SealedDiamondDepthTests(unittest.TestCase):
    def sealed_rock(self, y, *, deep_width=26):
        world = MineWorld(y=y, pick='iron_pickaxe')
        for x in range(-deep_width, deep_width + 1):
            for z in range(-56, 56):
                for h in range(-56, y + 5):
                    world.blocks.setdefault((x, h, z), 'deepslate')
        for x in range(-2, 3):
            for h in (y, y + 1):
                world.blocks.pop((x, h, 0), None)
        ex, state = world.underground_session()
        drive(seal_mine(ex, state, state.st), ex)
        world.calls.clear()
        return world, ex, state

    def test_uncommitted_y_minus_27_stair_turns_away_from_fluid_and_reaches_diamond_depth(self):
        for depth, obstacle in ((2, 'deepslate'), (2, 'lava'), (2, 'water'), (2, None), (3, 'lava'), (3, None)):
            with self.subTest(depth=depth, obstacle=obstacle):
                world, ex, state = self.sealed_rock(-27)
                info = state.get_sealed_shelter()
                dx, dz = info['heading']
                blocked_support = (dx, -27 - depth, dz)
                if obstacle is None:
                    world.blocks.pop(blocked_support)
                else:
                    world.blocks[blocked_support] = obstacle
                drive(MineDiamond(count=3), ex, state, max_steps=700)

                path = [block_cell(p) for op, p in actions(world) if op == 'move_to']
                self.assertEqual([p[1] for p in path[:27]], list(range(-28, -55, -1)))
                if obstacle == 'deepslate':
                    self.assertEqual(path[0], (dx, -28, dz))
                else:
                    self.assertNotEqual(path[0], (dx, -28, dz))
                saved = state.get_sealed_shelter()
                self.assertEqual(saved['mine_cells'][path[0]], info['pos'])
                self.assertEqual(saved['mine_cells'][path[26]], path[25])
                self.assertEqual(world.blocks.get(blocked_support), obstacle)
                self.assertGreaterEqual(sum(p[1] in (-54, -53) for p, *_ in world.dug_with), 120)

    def test_deep_fishbone_cuts_24_treads_and_leaves_three_between_ribs(self):
        world, ex, state = self.sealed_rock(-54)
        info = state.get_sealed_shelter()
        x, y, z = info['pos']
        drive(MineDiamond(count=3), ex, state, max_steps=700)

        dug = {cell for cell, *_ in world.dug_with}
        for z_offset in (-3, -6):
            for side in (-1, 1):
                self.assertTrue(all((x + side * d, y, z + z_offset) in dug for d in range(1, 25)))
        self.assertNotIn((x + 4, y, z - 4), dug)
        self.assertGreaterEqual(len(dug), 120)

    def test_pickaxe_quota_stops_after_third_diamond_instead_of_cutting_next_face(self):
        world, ex, state = self.sealed_rock(-54)
        world.items['diamond'] = 2
        state.set_inventory(world.inventory())
        for z in (-1, 1):
            world.blocks[0, -54, z] = 'deepslate_diamond_ore'
        drive(MineDiamond(count=3), ex, state)

        self.assertEqual(state.count('diamond'), 3)
        self.assertEqual(len(world.dug_with), 1)
        self.assertTrue(state.is_in_sealed_shelter())

    def test_partial_shallow_ore_does_not_end_descent(self):
        world, ex, state = self.sealed_rock(-27)
        world.blocks[0, -26, 1] = 'deepslate_diamond_ore'
        drive(MineDiamond(count=3), ex, state, max_steps=700)

        self.assertEqual(state.count('diamond'), 1)
        self.assertEqual(block_cell(state.pos)[1], -54)

    def test_partial_rib_ore_resumes_same_fishbone_until_pickaxe_quota(self):
        world, ex, state = self.sealed_rock(-54)
        # First ore becomes exposed on the first rib; the other two only once the spine advances.
        ores = ((-3, -54, -4), (-3, -54, -7), (-3, -53, -7))
        world.blocks.update(dict.fromkeys(ores, 'deepslate_diamond_ore'))
        drive(MineDiamond(count=3), ex, state, max_steps=700)

        self.assertEqual(state.count('diamond'), 3)
        dug_ores = [cell for cell, name, *_ in world.dug_with if name == 'deepslate_diamond_ore']
        self.assertEqual(dug_ores[0], ores[0])
        self.assertCountEqual(dug_ores, ores)
        self.assertTrue(state.is_in_sealed_shelter())

    def test_sealed_old_account_mines_three_for_rebuild_then_reopens_at_dawn(self):
        world, ex, state = self.sealed_rock(-54)
        world.items.update(diamond=2, obsidian=3, stick=2)
        world.blocks[0, -54, -1] = 'deepslate_diamond_ore'
        state.set_inventory(world.inventory())
        memo_for(state).record_diamond_pick()
        planner = RulePlanner()
        planner.completed_advancements.update({'minecraft:story/mine_diamond', 'minecraft:story/shiny_gear'})
        state.completed_advancements.update(planner.completed_advancements)

        skill = planner.choose(state).skill
        self.assertEqual((skill.name, skill.args), ('mine_diamond', {'count': 3}))
        drive(skill, ex, state)
        self.assertEqual(state.count('diamond'), 3)
        self.assertNotIsInstance(planner.choose(state).skill, MineDiamond)

        world.st.update(is_day=True, time_of_day=0)
        state.refresh_status(world, max_age_s=0)
        drive(planner.choose(state).skill, ex, state)
        self.assertFalse(state.is_in_sealed_shelter())
        state.refresh_inventory(world)
        craft = planner.choose(state).skill
        self.assertEqual((craft.name, craft.args['item']), ('craft_diamond_gear', 'diamond_pickaxe'))

    def test_resuming_old_shaft_stops_at_rebuild_quota_even_with_a_larger_saved_order(self):
        world, ex, state = self.sealed_rock(-54)
        world.items.update(diamond=2, obsidian=3, stick=2)
        world.blocks[0, -54, -1] = 'deepslate_diamond_ore'
        world.blocks[0, -54, 1] = 'deepslate_diamond_ore'
        state.set_inventory(world.inventory())
        info = state.get_sealed_shelter()
        info['remembered_diamond_count'] = 4
        state.set_sealed_shelter(info)
        memo_for(state).record_diamond_pick()
        planner = RulePlanner()
        planner.completed_advancements.update({'minecraft:story/mine_diamond', 'minecraft:story/shiny_gear'})
        state.completed_advancements.update(planner.completed_advancements)

        drive(planner.choose(state).skill, ex, state)

        self.assertEqual(state.count('diamond'), 3)
        self.assertEqual(len(world.dug_with), 1)
        self.assertNotIsInstance(planner.choose(state).skill, MineDiamond)

    def test_relocation_requires_four_wet_directions_not_missing_or_undiggable_rock(self):
        for support in ('lava', 'bedrock'):
            with self.subTest(support=support):
                world, ex, state = self.sealed_rock(-27)
                for x, z in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    world.blocks[x, -29, z] = support
                    if support == 'bedrock':
                        world.blocks[x, -28, z] = support
                with self.assertRaises(EnvBlocked):
                    drive(MineDiamond(count=3), ex, state)
                self.assertFalse(actions(world))
                self.assertEqual(bool(state.get_sealed_shelter().get('shallow_descent_blocked')), support == 'lava')
