"""Offline Nether excavation: masked ore, supported landings and confirmed pickup."""
from itertools import product
import math
import unittest
from unittest.mock import patch

from mcagent.runtime import EnvBlocked, Replan
from mcagent.skills.mine_return import recorded_mine_waypoints
from mcagent.skills.nether_core import MineAncientDebris
from mcagent.skills.nether_return import ReturnToOverworld
from mcagent.skills.sightline import block_cell
from mcagent.skills.testing import GridWorld, drive
from mcagent.skills.world_memo import memo_for

_FACES = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))


class DebrisWorld(GridWorld):
    def __init__(self, y, *, dimension="the_nether", ore=None, edits=None, hp=20, durability=500):
        blocks = dict.fromkeys(product(range(-5, 44), range(11, y + 5), range(-8, 12)), "netherrack")
        for dy in (0, 1, 2):
            blocks.pop((0, y + dy, 0))
        if ore is not None:
            blocks[ore] = "ancient_debris"
        blocks.update(edits or {})
        super().__init__((0.5, y, 0.5), blocks, {"diamond_pickaxe": 1})
        self.st.update(dimension=dimension, health=hp)
        self.durability = durability
        self.ore_drops = set()
        self.ore_sightings = []
        self.cuts = []

    def inventory(self, timeout=10):
        inv = super().inventory(timeout)
        for item in inv["items"]:
            if item["name"] == "diamond_pickaxe":
                item["durability"] = [self.durability, 1561]
        return inv

    def _exposed(self, x, y, z):
        return any(self.blocks.get((x + dx, y + dy, z + dz), "air") in {"air", "nether_portal"}
                   for dx, dy, dz in _FACES)

    def get_block(self, pos):
        name = self.blocks.get(tuple(pos), "air")
        return {"name": name if name in {"air", "lava", "nether_portal"} or self._exposed(*pos) else "occluded"}

    def find_blocks(self, types=None, radius=16, limit=20, properties=None, mature=None):
        hits = []
        for (x, y, z), name in self.blocks.items():
            if name not in types:
                continue
            dist = math.dist(self.st["pos"], (x + 0.5, y + 0.5, z + 0.5))
            if dist <= radius and self._exposed(x, y, z):
                hits.append({"name": name, "pos": [x, y, z], "dist": dist})
                if name == "ancient_debris":
                    self.ore_sightings.append((x, y, z))
        return {"blocks": sorted(hits, key=lambda entry: entry["dist"])[:limit]}

    def dig(self, pos, collect=True, *, tool=None, stop_on=None):
        x, y, z = pos
        name = self.blocks.get(tuple(pos), "air")
        if (name in {"bedrock", "lava"} or any(self.blocks.get((x + dx, y + dy, z + dz)) == "lava"
                                               for dx, dy, dz in _FACES)):
            raise AssertionError(f"unsafe cut {pos}")
        if tool == "diamond_pickaxe":
            if self.durability <= 1:
                raise AssertionError(f"dig with {tool=} {self.durability=}")
            self.durability -= 1
        elif not self.items.get(tool) or name == "ancient_debris":
            raise AssertionError(f"dig {name} with {tool=}")
        if collect and (name != "ancient_debris" or (x, y - 2, z) != block_cell(self.st["pos"])):
            raise AssertionError("only overhead debris may use active collection")
        self.cuts.append((name, tool, collect))
        if name == "ancient_debris" and not collect:
            self.ore_drops.add((x, z))
        return super().dig(pos, collect=collect, stop_on=stop_on)

    def move_to(self, x=None, z=None, y=None, entity_id=None, rng=1, pos=None, timeout=None, *, stop_on=None):
        cx, cy, cz = block_cell(self.st["pos"])
        cy = round(self.st["pos"][1])
        bx, by, bz = block_cell(pos)
        by = round(pos[1])
        if (rng != 0 or abs(bx - cx) + abs(bz - cz) != 1 or abs(by - cy) > 1
                or self.blocks.get((bx, by - 1, bz), "air") in ("air", "lava")
                or any(self.blocks.get((bx, yy, bz), "air") != "air" for yy in range(by, max(cy, by) + 2))):
            raise AssertionError(f"unsupported move {self.st['pos']} -> {pos}")
        if (bx, bz) in self.ore_drops:
            self.ore_drops.remove((bx, bz))
            self.items["ancient_debris"] = self.items.get("ancient_debris", 0) + 1
        return super().move_to(x=x, z=z, y=y, entity_id=entity_id, rng=rng, pos=pos,
                               timeout=timeout, stop_on=stop_on)

    def landings(self):
        return [(math.floor(x), round(y), math.floor(z)) for op, call in self.calls if op == "move_to"
                for x, y, z in (call["pos"],)]


class DebrisPortalWorld(DebrisWorld):
    door = (-1, 40, 0)
    landing = (80, 70, -30)

    def __init__(self):
        super().__init__(40, ore=(31, 15, 1), edits={
            self.door: "nether_portal", (-1, 41, 0): "nether_portal", (-1, 39, 0): "obsidian",
        })
        self.st["pos"] = [-0.5, 40.0, 0.5]

    def move_to(self, x=None, z=None, y=None, entity_id=None, rng=1, pos=None, timeout=None, *, stop_on=None):
        if block_cell(pos) != self.door:
            return super().move_to(pos=pos, rng=rng, timeout=timeout, stop_on=stop_on)
        if block_cell(self.st["pos"]) != (0, 40, 0):
            raise AssertionError("portal entry bypassed the verified staircase")
        GridWorld.move_to(self, pos=pos, rng=rng, timeout=timeout, stop_on=stop_on)
        lx, ly, lz = self.landing
        self.st.update(dimension="overworld", pos=[lx + 0.5, ly, lz + 0.5])
        self.blocks = {self.landing: "nether_portal", (lx, ly + 1, lz): "nether_portal",
                       (lx, ly - 1, lz): "obsidian"}
        return {"pos": self.st["pos"], "dimension_changed": {"from": "the_nether", "to": "overworld"}}


class NetherDebrisTests(unittest.TestCase):
    def test_uses_stone_for_soft_rock_and_crosses_gravel_over_safe_support(self):
        world = DebrisWorld(15, ore=(2, 15, 0), edits={
            (1, 16, 0): "gravel", (1, 14, 0): "soul_sand", (2, 14, 0): "glowstone",
        })
        world.items.update(stone_pickaxe=1, iron_pickaxe=1)
        ex, state = world.session()
        drive(MineAncientDebris(), ex, state)
        self.assertIn((1, 15, 0), world.landings())
        self.assertIn((2, 15, 0), world.landings())
        self.assertIn(("gravel", "diamond_pickaxe", False), world.cuts)
        self.assertIn(("netherrack", "stone_pickaxe", False), world.cuts)
        self.assertNotIn(("netherrack", "diamond_pickaxe", False), world.cuts)
        self.assertIn(("ancient_debris", "diamond_pickaxe", False), world.cuts)
        self.assertEqual(state.count("ancient_debris"), 1)

    def test_collects_overhead_debris_without_leaving_the_current_tread(self):
        world = DebrisWorld(15, ore=(0, 17, 0), edits={(1, 18, 0): "air"})
        ex, state = world.session()
        clock = 0.0
        inventory = world.inventory

        def tick(seconds):
            nonlocal clock
            clock += seconds

        def delayed_inventory(*args, **kwargs):
            snapshot = inventory(*args, **kwargs)
            if clock < 0.85:
                snapshot["items"] = [item for item in snapshot["items"] if item["name"] != "ancient_debris"]
            return snapshot

        with (patch.object(world, "inventory", side_effect=delayed_inventory),
              patch("mcagent.skills.nether_debris.monotonic", side_effect=lambda: clock),
              patch("mcagent.skills.nether_debris.sleep", side_effect=tick)):
            drive(MineAncientDebris(), ex, state)
        self.assertEqual(world.cuts, [("ancient_debris", "diamond_pickaxe", True)])
        self.assertEqual(world.landings(), [])
        self.assertEqual(state.count("ancient_debris"), 1)

    def test_reaches_y15_beyond_default_and_mines_a_newly_exposed_side_ore(self):
        ore = (31, 15, 1)
        gold, quartz = (26, 15, -1), (27, 16, 1)
        world = DebrisWorld(40, ore=ore, edits={gold: "nether_gold_ore", quartz: "nether_quartz_ore"})
        self.assertFalse(world.find_blocks(["ancient_debris"], radius=64)["blocks"])
        ex, state = world.session()
        skill = MineAncientDebris()
        with patch.dict("os.environ", {"MCAGENT_CARD_HITS": ""}), patch("mcagent.skills.nether_debris.card_hit") as hits:
            drive(skill, ex, state)
        landings = world.landings()
        self.assertEqual([y for _, y, _ in landings[:25]], list(range(39, 14, -1)))
        self.assertIn(ore, world.ore_sightings)
        self.assertEqual(state.count("ancient_debris"), 1)
        self.assertTrue(any(call.args[0] == "C-607" for call in hits.call_args_list))
        trail, = recorded_mine_waypoints(state)
        self.assertEqual(list(map(block_cell, trail)), [(0, 40, 0), *landings])
        self.assertIn(gold, {entry.pos for entry in memo_for(state).query("gold_ore", dimension="the_nether")})
        self.assertIn(quartz, {entry.pos for entry in memo_for(state).query("quartz_ore", dimension="the_nether")})

    def test_turns_before_opening_a_lava_pocket_above_the_next_cut(self):
        world = DebrisWorld(15, dimension="nether", ore=(1, 15, 5), edits={(2, 17, 0): "lava"})
        ex, state = world.session()
        self.assertEqual(MineAncientDebris.blocked(state), "")
        drive(MineAncientDebris(), ex, state)
        self.assertIn((1, 15, 1), world.landings())
        self.assertNotIn((2, 15, 0), world.landings())
        self.assertEqual(state.count("ancient_debris"), 1)
        trail, = recorded_mine_waypoints(state)
        self.assertEqual(list(map(block_cell, trail)), [(0, 15, 0), *world.landings()])

    def test_retraces_two_cells_and_sidecuts_when_forward_and_sides_are_blocked(self):
        bedrock = {(x, 15, z): "bedrock" for x, z in ((4, 0), (3, 1), (3, -1), (2, 1), (2, -1))}
        world = DebrisWorld(15, ore=(1, 15, 5), edits=bedrock)
        ex, state = world.session()
        drive(MineAncientDebris(), ex, state)
        self.assertEqual(world.landings()[:6], [(1, 15, 0), (2, 15, 0), (3, 15, 0),
                                                 (2, 15, 0), (1, 15, 0), (1, 15, 1)])
        self.assertEqual(state.count("ancient_debris"), 1)

    def test_empty_rock_gets_a_bounded_long_tunnel_not_an_immediate_failure(self):
        world = DebrisWorld(15)
        ex, state = world.session()
        with self.assertRaises(EnvBlocked) as err:
            drive(MineAncientDebris(), ex, state)
        self.assertEqual(err.exception.missing_predicate, "ancient_debris")
        self.assertEqual(world.landings(), [(x, 15, 0) for x in range(1, 41)])

    def test_horizontal_tunnel_at_y16_when_the_final_descent_cannot_be_cut(self):
        floor = dict.fromkeys(product(range(-5, 44), (15,), range(-8, 12)), "bedrock")
        world = DebrisWorld(16, ore=(5, 16, 0), edits=floor)
        ex, state = world.session()
        drive(MineAncientDebris(), ex, state)
        self.assertEqual(world.landings()[:5], [(x, 16, 0) for x in range(1, 6)])
        self.assertEqual(state.count("ancient_debris"), 1)

    def test_uses_recorded_staircase_instead_of_guessing_a_shortcut_to_portal(self):
        world = DebrisPortalWorld()
        ex, state = world.session()
        memo_for(state).record_active_portal(world.door, dimension="the_nether")
        drive(MineAncientDebris(), ex, state)
        outward = world.landings()
        self.assertEqual(outward[0], (0, 40, 0))
        world.calls.clear()

        drive(ReturnToOverworld(), ex, state)

        self.assertEqual(world.landings(), [*reversed(outward[:-1]), world.door])
        self.assertEqual(memo_for(state).active_portals(dimension="overworld"), (world.landing,))

    def test_rechecks_recorded_portal_route_before_stepping_into_lava(self):
        world = DebrisPortalWorld()
        ex, state = world.session()
        memo_for(state).record_active_portal(world.door, dimension="the_nether")
        drive(MineAncientDebris(), ex, state)
        world.blocks[world.landings()[-2]] = "lava"
        world.calls.clear()

        with self.assertRaisesRegex(Replan, "回撤路径已变化"):
            drive(ReturnToOverworld(), ex, state)
        self.assertFalse(world.landings())

    def test_abort_at_move_yield_keeps_the_last_confirmed_tread(self):
        world = DebrisWorld(40)
        ex, state = world.session()
        skill = MineAncientDebris()
        while not world.landings():
            self.assertFalse(skill.step(ex, state))
        skill.abort()

        trail, = recorded_mine_waypoints(state)
        self.assertEqual(list(map(block_cell, trail)), [(0, 40, 0), (1, 39, 0)])

    def test_low_health_or_worn_pick_stops_before_any_cut(self):
        for args in ({"hp": 9}, {"durability": 1}):
            with self.subTest(args=args):
                world = DebrisWorld(15, **args)
                ex, state = world.session()
                with self.assertRaises(Replan):
                    drive(MineAncientDebris(), ex, state)
                self.assertFalse(world.calls)

    def test_stops_cutting_when_pick_reaches_its_last_use(self):
        world = DebrisWorld(15, durability=3)
        ex, state = world.session()
        with self.assertRaises(Replan):
            drive(MineAncientDebris(), ex, state)
        self.assertEqual(world.landings(), [(1, 15, 0)])
        self.assertEqual(world.durability, 1)
