import unittest

from mcagent.runtime import State
from mcagent.skills.items import STONE_OR_BETTER_PICKS
from mcagent.skills.lava_tunnel import LavaTunnel
from mcagent.skills.mining import select_conservation_pick
from mcagent.skills.sightline import block_cell
from mcagent.skills.testing import drive
from test_lava_tunnel import Cave

IRON = "iron_pickaxe"
DIAMOND = "diamond_pickaxe"
STONE = "stone_pickaxe"
COPPER = "copper_pickaxe"


def inventory(**picks):
    return {"items": [{"name": name, "count": 1, "slot": slot, "durability": [left, left]}
                      for slot, (name, left) in enumerate(picks.items())]}


class ConserveIronOverDiamondTests(unittest.TestCase):
    def test_conservation_pick_prefers_stone_copper_then_iron_over_surplus_diamond(self):
        for cheap, expected in (({STONE: 12, COPPER: 30}, STONE), ({COPPER: 30}, COPPER), ({}, IRON)):
            for fast_reserve in (None, 95):
                with self.subTest(cheap=cheap, fast_reserve=fast_reserve):
                    state = State()
                    state.set_inventory(inventory(**{DIAMOND: 752, IRON: 87, **cheap}))
                    self.assertEqual(select_conservation_pick(
                        state, "stone", STONE_OR_BETTER_PICKS, fast_pick_reserve=fast_reserve,
                    ), expected)

    def test_conservation_pick_requires_allowed_iron_and_enough_durability(self):
        state = State()
        state.set_inventory(inventory(**{IRON: 1, DIAMOND: 752}))
        self.assertIsNone(select_conservation_pick(state, "stone", STONE_OR_BETTER_PICKS))
        self.assertIsNone(select_conservation_pick(state, "stone", {DIAMOND}, minimum=1))
        self.assertEqual(select_conservation_pick(state, "stone", STONE_OR_BETTER_PICKS, minimum=1), IRON)
        self.assertIsNone(select_conservation_pick(state, "diamond_ore", STONE_OR_BETTER_PICKS, minimum=1))

    def test_guarded_shelter_iron_needs_its_own_exit_wear_or_an_untouched_backup(self):
        here = (0, -30, 0)
        _, state = Cave({(0, -31, 0): "stone"}).session()
        state.set_sealed_shelter({"kind": "dig2", "dim": "overworld", "pos": here, "cap": (0, -29, 0)})
        for iron, diamond, expected in ((18, 2, None), (19, 2, IRON), (2, 17, IRON)):
            with self.subTest(iron=iron, diamond=diamond):
                state.set_inventory(inventory(**{IRON: iron, DIAMOND: diamond}))
                self.assertEqual(select_conservation_pick(
                    state, "stone", STONE_OR_BETTER_PICKS, guarded=True,
                ), expected)

    def test_lava_tunnel_names_iron_until_it_breaks_then_leaves_diamond_to_gateway(self):
        here, step, source = (0, -30, 0), (1, -30, 0), (8, -30, 0)
        cut = (1, -29, 0)
        for picks, expected in (({IRON: 1, DIAMOND: 1}, IRON), ({DIAMOND: 1}, None)):
            with self.subTest(picks=picks):
                world = Cave({(0, -31, 0): "stone", (1, -31, 0): "stone", cut: "stone", step: "stone"},
                             source, **picks)
                world.held = DIAMOND

                def dig(world, *, pos, **_):
                    if tuple(pos) == cut:
                        world.items.pop(IRON, None)
                    return {"dug": world.blocks.pop(tuple(pos))}

                world.queue("dig", dig)
                world.queue("dig", dig)
                ex, state = world.session()
                drive(LavaTunnel(ex, state, state.st)._step(here, step, source), ex)
                digs = [(tuple(req["pos"]), req.get("tool")) for op, req in world.calls if op == "dig"]
                self.assertEqual(digs, [(cut, expected), (step, None)])
                self.assertEqual(block_cell(state.pos), step)
