"""Regression tests for night-shelter excavation and relocation."""
import unittest
from itertools import product
from types import SimpleNamespace
from unittest.mock import patch

from mcagent.client import ApiError, Client, Config
from mcagent.loop import CampaignPlanner, MainLoop
from mcagent.loop.policy import PlanDecision, RulePlanner
from mcagent.runtime import EnvBlocked, Executor, Replan, State
from mcagent.skills.base import failure
from mcagent.skills.mine_shelter import MineSealUnavailable, can_seal_mine, mine_shelter_retreat, seal_mine
from mcagent.skills.night_shelter import (
    NightShelter, NightShelterSiteBlocked, _plan_dig2_anchor_fill1, _plan_dig3_fill1, _probe_shelter,
)
from mcagent.skills.testing import GridWorld, drive
from mcagent.skills.world_memo import memo_for
from tests import test_night_shelter_and_speed as shelter_fixtures
from tests.test_night_respawn_bury import CAP, D1, D2, FLOOR, SIDES, RespawnWorld, edits, shaft
from tests.test_terrain_view import _Gateway


_ORIGIN = (16, 66, 24)
_PITS = ((_plan_dig2_anchor_fill1, 2), (_plan_dig3_fill1, 3))
_SIDES = ((1, 0), (-1, 0), (0, 1), (0, -1))


def _flat_ground(material):
    x, y, z = _ORIGIN
    return {(x + dx, y + dy, z + dz): material
            for dx, dy, dz in product(range(-3, 4), range(-4, 0), range(-3, 4))}


class NightShelterPitTests(unittest.TestCase):
    def _plan(self, planner, blocks, **kwargs):
        x, y, z = _ORIGIN
        snap = {(x + dx, y + dy, z + dz): {"name": "air"}
                for dx, dy, dz in product(range(-3, 4), range(3), range(-3, 4))}
        snap.update((cell, {"name": name}) for cell, name in blocks.items())
        return planner(snap, *_ORIGIN, has_pick=False, inv_caps=2, **kwargs)

    def test_vertical_pits_require_closed_walls_at_head_and_feet(self):
        x, y, z = _ORIGIN
        for planner, depth in _PITS:
            ground = _flat_ground("dirt")
            ground[x, y - depth - 1, z] = "stone"
            self.assertEqual(self._plan(planner, ground)["stand_y"], y - depth)

            for (dx, dz), dy in product(_SIDES, (-depth, 1 - depth)):
                # A single opening need not be on the planned stair exit side.
                gap = (x + dx, y + dy, z + dz)
                with self.subTest(depth=depth, gap=gap):
                    self.assertIsNone(self._plan(planner, {**ground, gap: "air"}))

            for material in ("stone_slab", "oak_fence", "oak_leaves", "dirt_path", "farmland", "soul_sand", "unknown"):
                with self.subTest(depth=depth, material=material):
                    wall = (x - 1, y + 1 - depth, z)
                    self.assertIsNone(self._plan(planner, {**ground, wall: material}))

            for material in ("mud", "muddy_mangrove_roots"):
                with self.subTest(depth=depth, material=material):
                    wall = (x - 1, y + 1 - depth, z)
                    self.assertEqual(self._plan(planner, {**ground, wall: material})["stand_y"], y - depth)

    def test_pits_skip_cooled_dig_cells_and_choose_another_exit(self):
        x, y, z = _ORIGIN
        ground = _flat_ground("dirt")
        for planner, depth in _PITS:
            with self.subTest(depth=depth):
                self.assertIsNone(self._plan(planner, ground, cooling={(x, y - 1, z)}))

                dx, dz = first_exit = self._plan(planner, ground)["exit_dir"]
                failed_stair = (x + dx, y - depth + 1, z + dz)
                alternate = self._plan(planner, ground, cooling={failed_stair})
                self.assertNotEqual(alternate["exit_dir"], first_exit)

    def test_probe_rejects_cross_section_opening_without_point_reads(self):
        x, y, z = _ORIGIN
        gap = (x - 1, y - 2, z)
        for material, expected in (("stone", "dig3_fill1"), ("air", None)):
            with self.subTest(wall=material):
                gateway = _Gateway()
                gateway.position = [x + 0.5, y, z + 0.5]
                gateway.blocks = _flat_ground("stone")
                gateway.blocks[gap] = material
                client = Client(Config("http://example.invalid", "", "", max_rps=100000, block_cache_ttl_s=15),
                                log=lambda _: None)
                self.addCleanup(client.session.close)
                client._call = gateway
                state = State()
                state.set_status(client.status())
                ex = Executor(client, state, log=lambda _: None)

                plan, _, _ = _probe_shelter(ex, state, _ORIGIN, dim="overworld", has_pick=True,
                                            inv_caps=2, allow_vertical=True, spawn=None, failed_entries=())

                self.assertEqual(plan and plan["mode"], expected)
                self.assertFalse(gateway.reads, "section-covered walls must not trigger /get_block")


class NightShelterLocalCoverTests(unittest.TestCase):
    def _world(self, *, tod=18000, ground="dirt"):
        x, y, z = _ORIGIN
        world = shelter_fixtures._ShelterGridWorld(
            blocks=_flat_ground(ground), pos=(x + 0.5, y, z + 0.5),
            items={"dirt": 4}, tod_seq=[tod],
        )
        return world, *world.session()

    def test_daytime_blocks_only_non_relog_local_cover(self):
        world, _, state = self._world(tod=6000)
        self.assertFalse(NightShelter.for_local_cover(before_relog=False).can_start(state))
        self.assertTrue(NightShelter.for_local_cover(before_relog=True).can_start(state))

        world.set_dawn(12600)
        state.refresh_status(world, max_age_s=0)
        self.assertTrue(NightShelter.for_local_cover(before_relog=False).can_start(state))

    def test_protected_local_cover_waits_for_new_cell_inventory_or_deadline(self):
        for wake in ("cell", "inventory", "deadline"):
            with self.subTest(wake=wake):
                world, ex, state = self._world()
                memo_for(state).set_spawn(_ORIGIN)
                now = [100.0]
                rules = RulePlanner(clock=lambda: now[0])
                skill = rules._choose_local_cover(state)
                self.assertIsNotNone(skill)
                with self.assertRaises(EnvBlocked) as blocked:
                    drive(skill, ex, state)
                error = blocked.exception
                self.assertEqual((error.wake_on, error.retry_after_s), ("cell_or_inventory_changed", 60))
                self.assertEqual(ex.acts, [])
                rules.record_environment_block(skill, error, state)
                now[0] += 59
                rules.refresh_environment_blocks(state)
                self.assertIsNone(rules._choose_local_cover(state))

                if wake == "cell":
                    world.st["pos"][0] += 1
                    state.refresh_status(world, max_age_s=0)
                elif wake == "inventory":
                    state.set_inventory({"items": [{"name": "dirt", "count": 5}]})
                else:
                    now[0] += 1
                rules.refresh_environment_blocks(state)
                self.assertIsNone(rules.environment_block(skill.goal))

    def test_unsealable_ground_blocks_local_cover_before_digging(self):
        _, ex, state = self._world(ground="stone")
        with self.assertRaises(EnvBlocked) as blocked:
            drive(NightShelter.for_local_cover(), ex, state)
        error = blocked.exception
        self.assertEqual((error.wake_on, error.retry_after_s), ("cell_or_inventory_changed", 60))
        self.assertEqual(ex.acts, [])


class NightShelterBoxMaterialTests(unittest.TestCase):
    def test_pickless_box_saves_one_soft_block_for_dawn_exit(self):
        x, y, z = _ORIGIN
        roof, east_wall = (x, y + 2, z), (x + 1, y, z)
        for soft in ("oak_planks", "dirt"):
            with self.subTest(soft=soft):
                blocks = _flat_ground("stone")
                blocks[roof] = blocks[east_wall] = "stone"
                world = shelter_fixtures._ShelterGridWorld(
                    blocks=blocks, pos=(x + 0.5, y, z + 0.5),
                    items={soft: 1, "cobblestone": 9}, tod_seq=[18000],
                )
                ex, state = world.session()
                drive(NightShelter(max_wait_s=0), ex, state)
                info = state.get_sealed_shelter()
                self.assertEqual(info["kind"], "surface_box")
                (soft_cell,) = [cell for cell, name in info["exit_plan"]["placed"].items() if name == soft]
                self.assertEqual(soft_cell[::2], info["exit_plan"]["exit"][::2])

                world.set_dawn(23600)
                steps = drive(NightShelter(poll_interval_s=0), ex, state)
                digs = [(step["result"]["dug"], step["collect"]) for step in steps if step["op"] == "dig"]
                self.assertCountEqual(digs, [(soft, False), ("cobblestone", False)])


class NightShelterIceBoxTests(unittest.TestCase):
    origin = (16, 63, 24)

    def _world(self, ice="ice", *, side_floor=None, obstruction=None, stock=20, waterlogged=False):
        x, y, z = self.origin
        floor = (x, y - 1, z)
        side_floor = ice if side_floor is None else side_floor
        blocks = {(x + dx, y - d, z + dz): "water"
                  for (dx, dz), d in product(((0, 0), *_SIDES), range(1, 5))}
        blocks.update({(x + dx, y - 1, z + dz): side_floor for dx, dz in _SIDES})
        blocks[floor] = ice
        if obstruction is not None:
            blocks[obstruction] = ice

        class IceWorld(shelter_fixtures._ShelterGridWorld):
            def get_block(self, pos, *, use_cache=True):
                block = super().get_block(pos, use_cache=use_cache)
                if tuple(pos) == floor and waterlogged:
                    block["properties"] = {"waterlogged": "true"}
                return block

        world = IceWorld(blocks=blocks, pos=(x + 0.5, y, z + 0.5),
                         items={"cobblestone": stock, "iron_pickaxe": 1}, tod_seq=[18000])
        return world, *world.session()

    def _probe(self, ex, state):
        rejected = {}
        plan, _, _ = _probe_shelter(
            ex, state, self.origin, dim="overworld", has_pick=True, inv_caps=state.count("cobblestone"),
            allow_vertical=True, spawn=None, failed_entries=(), prefer_pit=True, reject=rejected.__setitem__,
        )
        return plan, rejected

    def test_dry_ice_over_water_plans_box_not_pit_or_stair(self):
        for ice in ("ice", "packed_ice", "blue_ice"):
            with self.subTest(ice=ice):
                _, ex, state = self._world(ice)
                plan, rejected = self._probe(ex, state)
                self.assertEqual(plan and plan["mode"], "surface_box", rejected)
                self.assertNotIn("box", rejected)
                self.assertEqual(rejected["pit"], "unsafe_neighbor")
                self.assertEqual(rejected["stair"], "unsafe_neighbor")

    def test_ice_box_builds_and_exits_without_breaking_ice(self):
        x, y, z = self.origin
        shell = {(x, y + 2, z), *((x + dx, y + dy, z + dz) for dx, dz in _SIDES for dy in (0, 1))}
        for side_floor in ("ice", "water"):
            with self.subTest(side_floor=side_floor):
                world, ex, state = self._world(side_floor=side_floor)
                initial_ice = {cell for cell, name in world.blocks.items() if name == "ice"}
                drive(NightShelter(max_wait_s=0), ex, state)
                info = state.get_sealed_shelter()
                self.assertEqual(info["kind"], "surface_box")
                self.assertTrue(all(world.blocks.get(cell) == "cobblestone" for cell in shell))
                self.assertNotIn("dig", ex.acts)
                self.assertNotIn("move_to", ex.acts)

                exit_x, exit_y, exit_z = info["exit_cells"][-1]
                self.assertEqual(world.blocks[exit_x, exit_y - 1, exit_z],
                                 "ice" if side_floor == "ice" else "cobblestone")
                world.set_dawn(23600)
                drive(NightShelter(poll_interval_s=0), ex, state)
                self.assertEqual(tuple(state.pos), (exit_x + 0.5, exit_y, exit_z + 0.5))
                self.assertTrue(all(world.blocks.get(cell) == "ice" for cell in initial_ice))
                self.assertIsNone(state.get_sealed_shelter())

    def test_isolated_ice_with_too_few_pads_does_not_start_a_jump_column(self):
        _, ex, state = self._world(side_floor="water", stock=12)
        with self.assertRaises(NightShelterSiteBlocked):
            drive(NightShelter(max_wait_s=0), ex, state)
        self.assertNotIn("place", ex.acts)

    def test_ice_is_not_a_wall_or_roof_and_requires_dry_floor_and_stock(self):
        x, y, z = self.origin
        for kwargs in ({"obstruction": (x + 1, y, z)}, {"obstruction": (x, y + 2, z)},
                       {"waterlogged": True}, {"stock": 9}):
            with self.subTest(**kwargs):
                _, ex, state = self._world(**kwargs)
                plan, _ = self._probe(ex, state)
                self.assertIsNone(plan)


class NightShelterSpawnSoilTests(unittest.TestCase):
    def _world(self, *, spawn_offset=0, items=None, floor="dirt", step=False):
        x, y, z = _ORIGIN
        blocks = {(x + dx, y + dy, z + dz): "dirt"
                  for dx, dy, dz in product(range(-7, 8), range(-5, 0), range(-7, 8))}
        for dx, dz in product(range(-7, 8), repeat=2):
            surface = y - int(step and dx < -2)
            blocks[x + dx, surface - 1, z + dz] = "grass_block"
            if surface < y:
                blocks.pop((x + dx, y - 1, z + dz))
        blocks[x, y - 4, z] = floor
        if step:
            # Same obstruction as G-2326: the west arm steps down after two
            # cells; the other three arms have no level route out of the ring.
            for dx, dz in ((1, 0), (0, 1), (0, -1)):
                for n in (2, 3):
                    blocks[x + n * dx, y, z + n * dz] = "grass_block"
        world = shelter_fixtures._ShelterGridWorld(
            blocks=blocks, pos=(x + 0.5, float(y), z + 0.5),
            items={"stone_pickaxe": 1, "cobblestone": 960} if items is None else items,
            tod_seq=[18000],
        )
        ex, state = world.session()
        memo_for(state).set_spawn((x + spawn_offset, y, z))
        return world, ex, state

    def test_memo_spawn_ring_is_not_a_server_protection_zone(self):
        for tool in ("stone_pickaxe", "stone_shovel"):
            with self.subTest(tool=tool):
                _, ex, state = self._world(
                    spawn_offset=1, items={tool: 1, "cobblestone": 960 if tool.endswith("pickaxe") else 0,
                                          "dirt": 2},
                )
                steps = drive(NightShelter(max_wait_s=0), ex, state)
                x, y, z = _ORIGIN
                self.assertFalse(any(s["op"] == "move_to" for s in steps))
                self.assertEqual([s["pos"] for s in steps if s["op"] == "dig"],
                                 [[x, y - 1, z], [x, y - 2, z]])
                self.assertEqual([s["pos"] for s in steps if s["op"] == "place"][-1], [x, y, z])
                self.assertEqual(state.get_sealed_shelter()["cap"], [x, y, z])

    def test_natural_cap_support_needs_only_one_placed_block(self):
        world, ex, state = self._world(spawn_offset=1)
        x, y, z = _ORIGIN
        world.blocks[x - 1, y, z] = "grass_block"
        steps = drive(NightShelter(max_wait_s=0), ex, state)
        self.assertEqual([s["pos"] for s in steps if s["op"] == "place"], [[x, y, z]])
        self.assertEqual(state.get_sealed_shelter()["pos"], [x, y - 2, z])

    def test_protected_spawn_relocates_to_a_prechecked_dry_site(self):
        world, ex, state = self._world()
        x, y, z = _ORIGIN
        with patch("mcagent.skills.night_shelter.is_protected_cell",
                   side_effect=lambda c: max(abs(c[0] - x), abs(c[2] - z)) <= 2):
            steps = drive(NightShelter(max_wait_s=0), ex, state)
        dig_cells = [s["pos"] for s in steps if s["op"] == "dig"]
        self.assertTrue(dig_cells)
        self.assertEqual(next(s for s in steps if s["op"] == "move_to")["pos"][1], y)
        self.assertTrue(all(max(abs(px - x), abs(pz - z)) == 3 for px, _, pz in dig_cells))
        self.assertEqual(world.blocks[x, y - 1, z], "grass_block")
        self.assertIsNotNone(state.get_sealed_shelter())

    def test_spawn_soil_short_relocation_accepts_step_down_from_g2326(self):
        world, ex, state = self._world(step=True)
        x, y, z = _ORIGIN
        # Keep the only safe near route west, across the one-block drop.
        for dx, dz in ((1, 0), (0, 1), (0, -1)):
            for n in (2, 3):
                world.blocks[x + n * dx, y + 1, z + n * dz] = "spruce_leaves"
        steps = drive(NightShelter(max_wait_s=0), ex, state)
        self.assertEqual(next(s for s in steps if s["op"] == "move_to")["pos"], [x - 2.5, y - 1, z + 0.5])
        self.assertEqual(world.blocks[x, y - 1, z], "grass_block")
        self.assertIsNotNone(state.get_sealed_shelter())

    def test_water_below_soil_is_not_a_two_deep_fallback(self):
        for spawn_offset in (1, 4):
            with self.subTest(spawn_offset=spawn_offset):
                _, ex, state = self._world(spawn_offset=spawn_offset, floor="water")
                steps = drive(NightShelter(max_wait_s=0), ex, state)
                x, y, z = _ORIGIN
                self.assertFalse(any(s["op"] == "dig" and tuple(s["pos"]) == (x, y - 1, z) for s in steps))

    def test_toolless_soil_keeps_spawn_relocation(self):
        _, ex, state = self._world(spawn_offset=1, items={"dirt": 2})
        steps = drive(NightShelter(max_wait_s=0), ex, state)
        x, _, z = _ORIGIN
        self.assertFalse(any(s["op"] == "dig" and tuple(s["pos"][::2]) == (x, z) for s in steps))

    def test_rejected_modes_are_audited_before_site_failure(self):
        world, ex, state = self._world(items={})
        x, y, z = _ORIGIN
        world.blocks = {(x, y - d, z): "dirt" for d in range(1, 5)}
        run = NightShelter(max_wait_s=0).run(ex, state)
        rejected = set()
        with self.assertRaises(NightShelterSiteBlocked):
            for step in run:
                if step["op"] == "shelter_reject":
                    self.assertTrue(step["result"]["why"])
                    rejected.add(step["result"]["mode"])
        self.assertEqual(rejected, {"pit", "alcove", "stair", "box"})


class NightShelterDigCooldownTests(unittest.TestCase):
    def test_unconfirmed_alcove_cut_switches_direction_on_new_dispatch(self):
        terrain = shelter_fixtures._flat_terrain()
        for x, y, z in product((-3, -2, -1, 1, 2, 3), (64, 65, 66), (-1, 0, 1)):
            terrain[x, y, z] = "dirt"
        world = shelter_fixtures._ShelterGridWorld(blocks=terrain, items={"dirt": 2}, tod_seq=[18000])
        ex, state = world.session()
        self.enterContext(patch("mcagent.loop.starter_skills.PROTECTED_ZONES", []))
        original_dig = world.dig
        stuck = (1, 64, 0)
        attempts = []

        def dig(pos, collect=True, *, stop_on=None):
            cell = tuple(pos)
            attempts.append(cell)
            if cell == stuck:
                raise ApiError("dig_unconfirmed")
            return original_dig(pos, collect, stop_on=stop_on)

        with patch.object(world, "dig", side_effect=dig), patch("mcagent.skills.nav.sleep"):
            with self.assertRaises(Replan) as raised:
                drive(NightShelter(max_wait_s=0), ex, state)
            self.assertEqual(failure(raised.exception)[0], "dig_unconfirmed")
            self.assertEqual(attempts, [stuck, stuck])

            drive(NightShelter(max_wait_s=0), ex, state)

        self.assertEqual(attempts[2], (-1, 64, 0))
        self.assertEqual(attempts.count(stuck), 2)
        self.assertEqual(state.get_sealed_shelter()["pos"], [-2, 64, 0])


class NightShelterMineRefugeTests(unittest.TestCase):
    def _mine(self, stock, *, side_fluid=False):
        x, y, z = _ORIGIN
        route = [(x + i, y - i, z) for i in range(6)]
        blocks = {(bx, by, bz): "stone" for bx, by, bz in
                  product(range(x - 1, x + 7), range(y - 7, y + 4), range(z - 1, z + 2))}
        for i, (bx, by, bz) in enumerate(route):
            for dy in range(3 if i >= 4 else y + 4 - by):
                del blocks[bx, by + dy, bz]
        landing, rear = route[4], route[3]
        if side_fluid:
            blocks[landing[0], landing[1], z + 1] = "water"
        world = shelter_fixtures._ShelterGridWorld(
            blocks=blocks, pos=(x + 0.5, y, z + 0.5), items={"stone_pickaxe": 1, **stock}, tod_seq=[18000],
        )
        world.st.update(health=11.0, food=12)
        ex, state = world.session()
        memo_for(state).set_mine_shaft(route[0], lowest_pos=route[-1], route=route)
        return world, ex, state, landing, (rear, (rear[0], rear[1] + 1, rear[2]))

    def test_two_bury_landing_misses_switch_to_verified_mine_route(self):
        mine, _, _, landing, _ = self._mine({"cobblestone": 8})
        x, y, z = _ORIGIN
        root = (-4, 64, 0)
        mine_blocks = {(bx - x, by - y + 64, bz - z): name for (bx, by, bz), name in mine.blocks.items()}
        route = [(i, 64 - i, 0) for i in range(6)]
        target = (landing[0] - x, landing[1] - y + 64, landing[2] - z)

        class SlippedWorld(RespawnWorld):
            def dig(self, pos, collect=True, *, stop_on=None):
                result = super().dig(pos, collect, stop_on=stop_on)
                if tuple(pos) == (root[0], D2[1], 0):
                    self.blocks.pop((root[0], FLOOR[1], 0))
                    self.st["pos"][1] -= 1
                return result

        pit_blocks = {(bx + root[0], by, bz): name for (bx, by, bz), name in shaft(support=True).items()}
        world = SlippedWorld(blocks={**mine_blocks, **pit_blocks}, items={"dirt": 8, "stone_pickaxe": 1})
        world.st["pos"] = [root[0] + 0.5, root[1], 0.5]
        ex, state = world.session()
        memo_for(state).set_mine_shaft(route[0], lowest_pos=route[-1], route=route)

        for _ in range(2):
            with self.assertRaisesRegex(Replan, "封口前未确认落在预定避难格"):
                drive(NightShelter.for_local_cover(), ex, state)
            self.assertIsNone(state.get_sealed_shelter())
            world.blocks.update(pit_blocks)
            world.st["pos"][1] = root[1]
            state.refresh_status(world, max_age_s=0)

        skill = NightShelter.for_local_cover()
        steps = drive(skill, ex, state)

        self.assertEqual([tuple(step["pos"]) for step in steps if step.get("phase") == "night_mine_refuge"][-1],
                         (target[0] + 0.5, float(target[1]), target[2] + 0.5))
        self.assertEqual([cell for op, cell in edits(world) if op == "dig" and cell[0] == root[0]],
                         [(root[0], level, 0) for level in (D1[1], D2[1])] * 2)
        self.assertEqual(tuple(state.pos), (target[0] + 0.5, float(target[1]), target[2] + 0.5))
        self.assertEqual(skill.verify_done(state), "")

    def test_seal_rejection_retreats_to_a_covered_tread(self):
        world, ex, state, landing, (root, _) = self._mine({"cobblestone": 8})
        x, y, z = root
        # High roof: underground, but too tall for a local seal.
        world.blocks[x, y + 4, z] = "stone"
        world.st["pos"] = [x + 0.5, y, z + 0.5]
        state.refresh_status(world, max_age_s=0)
        self.assertTrue(can_seal_mine(state, state.st))

        steps = drive(NightShelter(max_wait_s=0), ex, state)

        self.assertEqual(steps[0]["phase"], "night_mine_refuge")
        self.assertTrue(state.is_in_sealed_shelter())
        self.assertEqual(state.get_sealed_shelter()["pos"], landing)

    def test_seal_rejection_underground_without_dry_route_waits_for_a_change(self):
        world, ex, state, root, _ = self._mine({"cobblestone": 1})
        x, y, z = root
        world.st["pos"] = [x + 0.5, y, z + 0.5]
        world.blocks[x + 1, y - 1, z] = "water"
        state.refresh_status(world, max_age_s=0)
        self.assertTrue(can_seal_mine(state, state.st))

        with self.assertRaises(EnvBlocked) as blocked:
            drive(NightShelter(max_wait_s=0), ex, state)

        self.assertEqual(blocked.exception.missing_predicate, "safe_mine_seal")
        self.assertEqual(blocked.exception.wake_on, "cell_or_inventory_changed")
        self.assertEqual(blocked.exception.searched_volume, "当前矿道断面")
        self.assertEqual(ex.acts, [])

    def test_seal_rejection_on_open_tread_falls_through_to_a_surface_pit(self):
        x, y, z = _ORIGIN
        world = shelter_fixtures._ShelterGridWorld(
            blocks=_flat_ground("dirt"), pos=(x + 0.5, y, z + 0.5),
            items={"stone_pickaxe": 1, "cobblestone": 8}, tod_seq=[18000],
        )
        ex, state = world.session()
        route = [(x - 1, y + 1, z), _ORIGIN, (x + 1, y - 1, z)]
        memo_for(state).set_mine_shaft(route[0], lowest_pos=route[-1], route=route)
        self.assertTrue(can_seal_mine(state, state.st))

        drive(NightShelter(max_wait_s=0), ex, state)

        self.assertTrue(state.is_in_sealed_shelter())
        self.assertEqual(state.get_sealed_shelter()["kind"], "dig3_fill1")

    def test_rejected_diamond_interior_marks_tread_unavailable_for_reseal(self):
        world, ex, state, root, _ = self._mine({"cobblestone": 8})
        x, y, z = root
        world.st["pos"] = [x + 0.5, y, z + 0.5]
        state.refresh_status(world, max_age_s=0)

        with self.assertRaisesRegex(MineSealUnavailable, "旧井下阶"):
            drive(seal_mine(ex, state, state.st, diamond_shaft=(1, (root,), lambda *_: None)), ex)

        self.assertTrue(mine_shelter_retreat(state, state.st))
        self.assertFalse(can_seal_mine(state, state.st))
        self.assertEqual(ex.acts, [])

    def test_mine_refuge_preflight_miss_cools_shaft_across_stances(self):
        world, ex, state, _, _ = self._mine({"cobblestone": 8})
        x, y, z = _ORIGIN
        world.blocks[x + 1, y - 1, z] = "water"
        now = 100.0
        with patch("mcagent.skills.night_refuge.monotonic", lambda: now):
            first = NightShelter(mine_refuge_only=True, max_wait_s=0)
            self.assertTrue(first.can_start(state))
            with self.assertRaises(EnvBlocked) as blocked:
                drive(first, ex, state)
            self.assertEqual(blocked.exception.wake_on, "cooldown")
            self.assertEqual(blocked.exception.retry_after_s, 60)
            self.assertEqual(ex.acts, [])

            world.st["pos"][2] += 2
            state.refresh_status(world, max_age_s=0)
            retry = NightShelter(mine_refuge_only=True, max_wait_s=0)
            now += 119
            self.assertFalse(retry.can_start(state))
            now += 1
            self.assertTrue(retry.can_start(state))

    def test_retreat_prefers_full_seal_and_dawn_reopens_recorded_exit(self):
        world, ex, state, landing, rear = self._mine({"cobblestone": 8})
        front = ((landing[0] + 1, landing[1], landing[2]),
                 (landing[0] + 1, landing[1] + 1, landing[2]))
        steps = drive(NightShelter(mine_refuge_only=True, max_wait_s=0), ex, state)

        self.assertEqual([step["op"] for step in steps],
                         ["move_to"] * 4 + ["place"] * 4)
        info = state.get_sealed_shelter()
        self.assertTrue(state.is_in_sealed_shelter())
        self.assertEqual(info["pos"], landing)
        self.assertEqual(info["exit_plan"]["seal_cells"], rear + front)
        self.assertEqual(memo_for(state).mine_shelter_exit(state.world_scope(), landing), rear)
        self.assertTrue(all(world.blocks[cell] == "cobblestone" for cell in rear + front))

        world.set_dawn(23600)
        drive(NightShelter(), ex, state)
        self.assertIsNone(state.get_sealed_shelter())
        self.assertFalse(set(rear + front) & world.blocks.keys())

    def test_retreat_seals_only_uphill_tread_when_full_enclosure_is_unavailable(self):
        for stock, side_fluid, materials in (
            ({"cobblestone": 256}, True, ("cobblestone", "cobblestone")),
            ({"cobblestone": 2}, False, ("cobblestone", "cobblestone")),
            ({"cobblestone": 1, "dirt": 1}, False, ("cobblestone", "dirt")),
        ):
            with self.subTest(stock=stock, side_fluid=side_fluid):
                world, ex, state, landing, rear = self._mine(stock, side_fluid=side_fluid)
                steps = drive(NightShelter(mine_refuge_only=True, max_wait_s=0), ex, state)

                self.assertEqual([step["op"] for step in steps], ["move_to"] * 4 + ["place"] * 2)
                self.assertEqual(tuple(world.blocks[cell] for cell in rear), materials)
                self.assertEqual(state.get_sealed_shelter()["exit_plan"]["seal_cells"], rear)
                self.assertEqual(memo_for(state).mine_shelter_exit(state.world_scope(), landing), rear)
                self.assertFalse(state.is_in_sealed_shelter(), "the open front must not grant safety exemptions")

                clock = SimpleNamespace(monotonic=lambda: 0, sleep=lambda _: world.set_dawn(23600))
                with patch("mcagent.skills.night_shelter.time", clock):
                    steps = drive(NightShelter(), ex, state)
                self.assertEqual((steps[0]["op"], steps[0]["result"]["mode"]),
                                 ("shelter_wait", "sealed_mine_refuge"))
                self.assertEqual([tuple(step["pos"]) for step in steps if step["op"] == "dig"], list(reversed(rear)))
                self.assertIsNone(state.get_sealed_shelter())
                self.assertFalse(set(rear) & world.blocks.keys())

    def test_partial_mine_refuge_waits_behind_cover_from_same_level_zombie(self):
        world, ex, state, landing, rear = self._mine({"cobblestone": 2})
        world.st.update(health=20, food=20)
        drive(NightShelter(mine_refuge_only=True, max_wait_s=0), ex, state)
        x, y, z = landing
        world.st["nearest_hostile"] = {"id": 1, "name": "zombie", "dist": 6.7}
        world.hostiles = [{**world.st["nearest_hostile"], "pos": [x + 0.5, y, z + 7.2]}]
        # At foot and eye level, the zombie is separated by the mine's side wall.
        world.blocks.update({(x, y + dy, z + 1): "stone" for dy in (0, 1)})

        rules = RulePlanner()
        wait = rules.choose_urgent_survival_or_safe_mode(state).skill
        clock = SimpleNamespace(monotonic=lambda: 0, sleep=lambda _: world.set_dawn(23600))
        with patch("mcagent.skills.night_shelter.time", clock):
            steps = drive(wait, ex, state)

        self.assertEqual(steps[0]["result"]["mode"], "sealed_mine_refuge")
        self.assertEqual([tuple(step["pos"]) for step in steps if step["op"] == "dig"], list(reversed(rear)))
        self.assertIsNone(state.get_sealed_shelter())

    def test_unproven_refuge_cover_does_not_redispatch_wait_or_block_safety(self):
        world, ex, state, landing, rear = self._mine({"cobblestone": 2})
        world.st.update(health=20, food=20)
        drive(NightShelter(mine_refuge_only=True, max_wait_s=0), ex, state)
        x, y, z = landing
        # Only head-height cover in this direction. Don't count one blocked ray as isolation.
        del world.blocks[x, y, z + 1]
        world.st["nearest_hostile"] = {"id": 1, "name": "zombie", "dist": 6.7}
        world.hostiles = [{**world.st["nearest_hostile"], "pos": [x + 0.5, y, z + 7.2]}]
        world.st["armor_points"] = 2
        world.st["offhand"] = {"name": "shield"}
        state.refresh_status(world, max_age_s=0)
        now = [100.0]
        rules = RulePlanner(clock=lambda: now[0])

        wait = rules.choose_urgent_survival_or_safe_mode(state).skill
        with self.assertRaises(EnvBlocked) as blocked:
            drive(wait, ex, state)
        rules.record_environment_block(wait, blocked.exception, state)
        hold = rules.choose_urgent_survival_or_safe_mode(state)
        self.assertIsNone(hold.skill)
        self.assertTrue(hold.safety_escape)
        self.assertTrue(all(world.blocks[cell] == "cobblestone" for cell in rear))

        world.st["nearest_hostile"] = {"id": 1, "name": "zombie", "dist": 2}
        state.refresh_status(world, max_age_s=0)
        escape = rules.choose_urgent_survival_or_safe_mode(state)
        self.assertEqual(escape.skill.name, "emergency_escape")
        self.assertTrue(escape.safety_escape)

        world.set_dawn(18000)
        state.refresh_status(world, max_age_s=0)
        now[0] += blocked.exception.retry_after_s
        rules.refresh_environment_blocks(state)
        self.assertEqual(rules.choose_urgent_survival_or_safe_mode(state).skill.name, "night_shelter")

    def test_preempted_rear_seal_can_reopen_the_single_built_plug(self):
        world, ex, state, landing, rear = self._mine({"dirt": 2})
        skill = NightShelter(mine_refuge_only=True, max_wait_s=0)
        for _ in range(5):
            self.assertFalse(skill.step(ex, state))
        skill.abort()

        self.assertEqual(world.blocks[rear[0]], "dirt")
        self.assertNotIn(rear[1], world.blocks)
        self.assertEqual(memo_for(state).mine_shelter_exit(state.world_scope(), landing), rear)
        steps = drive(NightShelter(), ex, state)
        self.assertEqual([tuple(step["pos"]) for step in steps if step["op"] == "dig"], [rear[0]])
        self.assertIsNone(state.get_sealed_shelter())

    def test_safe_mode_still_allows_retreat_without_building(self):
        _, ex, state, landing, _ = self._mine({"cobblestone": 8})
        state.safe_mode_until = float("inf")

        steps = drive(NightShelter(mine_refuge_only=True, max_wait_s=0), ex, state)
        self.assertEqual([step["op"] for step in steps], ["move_to"] * 4)
        self.assertEqual(steps[-1]["pos"], [landing[0] + 0.5, landing[1], landing[2] + 0.5])
        self.assertIsNone(state.get_sealed_shelter())


class NightShelterMealTests(unittest.TestCase):
    def _shelter(self, mine, **status):
        blocks = ({(0, 58, 0): "stone", (0, 61, 0): "stone"} if mine
                  else shelter_fixtures._flat_terrain())
        world = shelter_fixtures._ShelterGridWorld(
            blocks=blocks, pos=(0.5, 59 if mine else 64, 0.5),
            items={"cooked_mutton": 1}, tod_seq=[18000],
        )
        ex, state = world.session()
        if not mine:
            drive(NightShelter(max_wait_s=0), ex, state)
        world.st.update(food=17, yaw=0.5, **status)
        now = 100.0

        def sleep(seconds):
            nonlocal now
            now += seconds

        self.enterContext(patch("mcagent.skills.night_shelter.time",
                                SimpleNamespace(monotonic=lambda: now, sleep=sleep)))

        def wait(seconds):
            skill = NightShelter(max_wait_s=seconds, poll_interval_s=5)
            flow = skill._wait_mine_refuge(ex, state) if mine else skill
            return drive(flow, ex, state)

        return world, ex, wait, lambda: now

    def test_optional_meal_timeout_keeps_waiting_and_cools_across_dispatches(self):
        for mine in (False, True):
            with self.subTest(mine=mine):
                world, ex, wait, now = self._shelter(mine)
                actions = []

                def look(*, yaw, pitch):
                    actions.append(("look", now()))
                    self.assertEqual(yaw, 0.5)
                    self.assertGreater(pitch, 0.7)  # Mineflayer: positive pitch points up.
                    world.st["pitch"] = pitch
                    return {"yaw": yaw, "pitch": pitch}

                def eat(item, *, stop_on):
                    self.assertEqual(item, "cooked_mutton")
                    self.assertEqual(stop_on, ("hurt", "death") if mine else ("death",))
                    actions.append(("eat", now()))
                    if now() == 100:
                        raise Replan("could not finish using cooked_mutton") from ApiError("timeout")
                    world.st["food"] = 20
                    ex.state.set_status(world.status())
                    return {"used": item, "food": 20}

                with patch.object(ex, "look", side_effect=look), patch.object(ex, "use_item", side_effect=eat):
                    self.assertTrue(any(step["op"] == "shelter_wait" for step in wait(10)))
                    self.assertEqual(actions, [("look", 100), ("eat", 100)])
                    self.assertTrue(any(step["op"] == "shelter_wait" for step in wait(40)))
                    self.assertEqual(actions, [("look", 100), ("eat", 100), ("eat", 145)])

    def test_meal_safety_interrupts_propagate(self):
        for mine, interruption in product((False, True), ("hurt", "death", "抢占", "dimension_changing")):
            with self.subTest(mine=mine, interruption=interruption):
                world, ex, wait, _ = self._shelter(mine, pitch=1.2)

                def interrupt(*args, **kwargs):
                    if interruption == "dimension_changing":
                        ex.state.set_status({**world.status(), "dimension_changing": True})
                    cause = {"cause": interruption} if interruption in ("hurt", "death") else {}
                    raise Replan(interruption) from ApiError("timeout", extra=cause)

                with patch.object(ex, "use_item", side_effect=interrupt) as eat:
                    with self.assertRaisesRegex(Replan, interruption):
                        wait(5)
                    eat.assert_called_once()

    def test_critical_meal_first_timeout_propagates_then_repeat_waits(self):
        _, ex, wait, _ = self._shelter(False, health=8, pitch=1.2)

        def timeout(*args, **kwargs):
            raise Replan("could not finish using cooked_mutton") from ApiError("timeout")

        with patch.object(ex, "use_item", side_effect=timeout) as eat:
            with self.assertRaisesRegex(Replan, "could not finish"):
                wait(10)
            self.assertTrue(any(step["op"] == "shelter_wait" for step in wait(10)))
            self.assertEqual(eat.call_count, 2)


class NightShelterDescentTests(unittest.TestCase):
    def test_canopy_uses_leaf_steps_when_direct_landing_exceeds_hp_drop_limit(self):
        x, _, z = _ORIGIN
        for hp, drop, direct in ((1.0, 3, True), (1.0, 4, False), (4.0, 4, False), (4.1, 4, True)):
            with self.subTest(hp=hp, drop=drop):
                ground_y = 67 - drop
                blocks = {(bx, by + ground_y - _ORIGIN[1], bz): name
                          for (bx, by, bz), name in _flat_ground("dirt").items()}
                leaves = [(x, y, z) for y in range(66, ground_y - 1, -1)]
                blocks.update(dict.fromkeys(leaves, "birch_leaves"))
                world = shelter_fixtures._ShelterGridWorld(
                    blocks=blocks, pos=(x + 0.5, 67, z + 0.5), items={"dirt": 4}, tod_seq=[18000],
                )
                world.st["health"] = hp
                ex, state = world.session()
                with patch.object(world, "find_blocks", return_value={"blocks": [{"pos": (x + 2, ground_y - 1, z)}]}):
                    steps = shelter_fixtures.NightShelterSkillTests._drive_to_night_work(
                        NightShelter(max_wait_s=5), ex, state,
                    )

                if direct:
                    self.assertEqual((steps[0]["op"], steps[0]["pos"]), ("move_to", [x + 2.5, ground_y, z + 0.5]))
                    self.assertTrue(all(world.blocks.get(cell) == "birch_leaves" for cell in leaves))
                else:
                    self.assertEqual([(step["op"], tuple(step["pos"])) for step in steps[:drop]],
                                     [("dig", leaf) for leaf in leaves])
                    self.assertNotIn("move_to", ex.acts)
                self.assertEqual(state.get_sealed_shelter()["cap"], [x + 2 if direct else x, ground_y - 1, z])
                self.assertEqual(state.hp, hp)

    def test_leaf_descent_does_not_enter_protected_spawn_column(self):
        x, _, z = _ORIGIN
        blocks = {(x, 66, z): "birch_leaves", (x - 1, 66, z): "birch_leaves",
                  (x - 1, 65, z): "birch_leaves", (x - 1, 64, z): "dirt"}
        world = shelter_fixtures._ShelterGridWorld(blocks=blocks, pos=(x + 0.5, 67, z + 0.5), tod_seq=[18000])
        world.st["health"] = 1.0
        ex, state = world.session()
        memo_for(state).set_spawn((x - 3, 67, z))

        with self.assertRaises(NightShelterSiteBlocked):
            drive(NightShelter(), ex, state)
        self.assertEqual(ex.acts, [])
        self.assertEqual(state.pos, [x + 0.5, 67.0, z + 0.5])

    def test_wider_solid_ground_fallback_cannot_bypass_drop_limit(self):
        x, _, z = _ORIGIN
        origin = (x, 67, z)
        for hp, drop, direct in ((1.0, 4, False), (20.0, 4, True), (20.0, 5, False)):
            with self.subTest(hp=hp, drop=drop):
                target = (x + 8, 67 - drop, z)
                blocks = {(bx + 8, by + target[1] - _ORIGIN[1], bz): name
                          for (bx, by, bz), name in _flat_ground("dirt").items()}
                blocks[x, 66, z] = "ice"
                world = shelter_fixtures._ShelterGridWorld(
                    blocks=blocks, pos=(x + 0.5, 67, z + 0.5), items={"dirt": 4}, tod_seq=[18000],
                )
                world.st["health"] = hp
                ex, state = world.session()
                steps = drive(NightShelter()._relocate_to_solid_ground(
                    ex, state, state.snapshot(), origin, dim="overworld", spawn=None,
                    observe_landings=lambda: {target}, canopy_miss=True,
                ), ex)
                if direct:
                    self.assertEqual([(step["op"], step["pos"]) for step in steps],
                                     [("move_to", [target[0] + 0.5, target[1], z + 0.5])])
                else:
                    self.assertEqual(ex.acts, [])


class NightShelterCapTests(unittest.TestCase):
    def test_snowy_box_finishes_low_walls_or_hands_off_unworkable_site(self):
        x, y, z = base = _ORIGIN
        low_walls = {(x - 1, y, z), (x, y, z - 1)}
        floor = (x, y - 1, z)
        blocks = {
            **_flat_ground("stone"),
            floor: "snow_block",
            base: "snow",
            (x, y + 2, z): "dirt",  # A previous attempt already placed the roof.
            (x + 1, y, z): "snow_block",
            (x + 1, y + 1, z): "dirt",
            (x - 1, y + 1, z): "snow_block",
            (x, y + 1, z - 1): "snow_block",
        }
        for diggable in (True, False):
            with self.subTest(diggable=diggable):
                world = shelter_fixtures._SnowShelterWorld(
                    blocks=blocks.copy(), pos=(x + 0.5, y, z + 0.4), items={"dirt": 16},
                    tod_seq=[18000], layers=1, snow_diggable=diggable,
                )
                world.st.update(health=12, food=17)
                ex, state = world.session()
                planner = RulePlanner()
                shelter = planner._night_surface_guard(state, state.snapshot(), "夜间低血无粮").skill
                self.assertIsInstance(shelter, NightShelter)
                if diggable:
                    drive(NightShelter(max_wait_s=0), ex, state)
                    info = state.get_sealed_shelter()
                    self.assertEqual(info["kind"], "surface_box")
                    self.assertTrue(low_walls <= info["exit_plan"]["placed"].keys())
                    digs = [tuple(args["pos"]) for op, args in world.calls if op == "dig"]
                    self.assertEqual(digs, [base])
                    self.assertEqual(world.blocks[floor], "snow_block")
                    self.assertNotIn("move_to", ex.acts)
                else:
                    with self.assertRaises(NightShelterSiteBlocked) as blocked:
                        drive(shelter, ex, state)
                    self.assertEqual(blocked.exception.floor, "snow_block")
                    self.assertEqual(world.calls, [])
                    self.assertIsNone(state.get_sealed_shelter())
                    planner.record_environment_block(shelter, blocked.exception, state)
                    planner.refresh_environment_blocks(state)
                    alternate = planner._night_surface_guard(state, state.snapshot(), "夜间低血无粮")
                    self.assertEqual((alternate.skill.name, alternate.skill.args["radius"]), ("scout_island", 12))

    def test_failed_empty_cap_hands_off_to_safety_for_close_hostile(self):
        stand = (1, 64, 0)
        cap = (0, 65, 0)

        class FailingCapWorld(GridWorld):
            def get_block(self, pos, *, use_cache=True):
                return super().get_block(pos)

            def place(self, item, pos=None, *, stop_on=None):
                if self.calls:
                    return super().place(item, pos, stop_on=stop_on)
                if landed:
                    super().place(item, pos, stop_on=stop_on)
                else:
                    self.calls.append(("place", {"item": item, "pos": list(pos)}))
                # The zombie only appears after the first placement attempt, without a hurt event.
                self.st["nearest_hostile"] = {"id": 4, "name": "zombie", "dist": dist}
                raise ApiError("place_failed", "server did not confirm placement")

        for dist, landed, spare, flee in (
            (0.7, False, False, True),  # Would otherwise adjust stance and retry.
            (2.5, False, True, True),  # Would otherwise switch to a backup block.
            (2.6, False, True, False),
            (0.7, True, True, False),  # The seal landed despite the error.
        ):
            with self.subTest(dist=dist, landed=landed, spare=spare):
                world = FailingCapWorld(
                    pos=(1.5, 64, 0.5), blocks={(1, 63, 0): "stone"},
                    items={"dirt": 2, "coarse_dirt": int(spare)},
                )
                ex, state = world.session()
                flow = NightShelter()._place_cell(ex, state, "dirt", cap, stand_cell=stand, dim="overworld")
                if flee:
                    with self.assertRaisesRegex(Replan, "交回反击/脱险"):
                        drive(flow, ex)
                    self.assertEqual([op for op, _ in world.calls], ["place"])
                    self.assertEqual((state.safety_intent or {}).get("kind"), "flee")
                    self.assertNotIn(cap, world.blocks)
                else:
                    drive(flow, ex)
                    self.assertIsNone(state.safety_intent)
                    self.assertEqual(world.blocks[cap], "dirt" if landed else "coarse_dirt")


class NightShelterBuryRecoveryTests(unittest.TestCase):
    def test_one_deeper_dry_landing_seals_and_reserves_all_exit_steps(self):
        class DeeperWorld(RespawnWorld):
            def dig(self, pos, collect=True, *, stop_on=None):
                result = super().dig(pos, collect, stop_on=stop_on)
                if tuple(pos) == D2:
                    del self.blocks[FLOOR]
                    self.st["pos"][1] -= 1
                return result

        for wall, stock in (("stone", 4), ("water", 4), ("stone", 0)):
            with self.subTest(wall=wall, stock=stock):
                blocks = {**shaft(support=True), (0, 60, 0): "stone"}
                blocks.update({(x, FLOOR[1], z): "stone" for x, z in SIDES})
                blocks[1, FLOOR[1], 0] = wall
                world = DeeperWorld(blocks=blocks, items={"dirt": stock})
                ex, state = world.session()
                skill = NightShelter.for_local_cover()

                if wall == "water" or stock == 0:
                    with self.assertRaisesRegex(Replan, "封口前未确认落在预定避难格"):
                        drive(skill, ex, state)
                    self.assertNotIn(("place", CAP), edits(world))
                    self.assertIsNone(state.get_sealed_shelter())
                    continue
                drive(skill, ex, state)
                self.assertEqual(tuple(state.get_sealed_shelter()["pos"]), FLOOR)
                self.assertEqual(edits(world), [("dig", D1), ("dig", D2), ("place", CAP)])

                world.set_dawn(24000)
                drive(NightShelter(), ex, state)
                self.assertEqual(edits(world)[-4:],
                                 [("dig", CAP), ("place", FLOOR), ("place", D2), ("place", D1)])
                self.assertEqual(tuple(state.pos), (0.5, 64.0, 0.5))

    def test_pillar_landing_waits_out_second_jump_after_releasing_control(self):
        class SlowLandingWorld(RespawnWorld):
            airborne_reads = 0

            def posture(self, sneak=None, shield=None, *, jump=None):
                result = super().posture(sneak, shield, jump=jump)
                if jump is False and edits(self)[-1:] == [("place", D2)]:
                    self.airborne_reads = 7
                return result

            def status(self, timeout=10):
                st = super().status(timeout)
                if self.airborne_reads:
                    self.airborne_reads -= 1
                    st.update(on_ground=False, pos=[0.5, 63.5, 0.5])
                return st

        world = SlowLandingWorld(blocks=shaft(support=True), items={"dirt": 4})
        ex, state = world.session()
        drive(NightShelter.for_local_cover(), ex, state)
        world.set_dawn(24000)
        with patch("mcagent.skills.night_shelter.time.sleep"):
            drive(NightShelter(), ex, state)

        self.assertEqual(edits(world)[-3:], [("dig", CAP), ("place", D2), ("place", D1)])
        self.assertEqual(tuple(state.pos), (0.5, 64, 0.5))

    def test_daytime_local_cover_does_not_start_a_pit_it_would_immediately_open(self):
        world = RespawnWorld(blocks=shaft(support=True), items={"dirt": 4})
        world.set_dawn(6000)
        ex, state = world.session()
        self.assertFalse(NightShelter.for_local_cover().can_start(state))
        self.assertEqual(edits(world), [])

    def test_local_cover_finishes_the_pit_when_dawn_arrives_after_the_first_cut(self):
        class DawnWorld(RespawnWorld):
            def dig(self, pos, collect=True, *, stop_on=None):
                result = super().dig(pos, collect, stop_on=stop_on)
                if tuple(pos) == D1:
                    self.set_dawn(24000)
                return result

        world = DawnWorld(blocks=shaft(support=True), items={"dirt": 4})
        ex, state = world.session()

        drive(NightShelter.for_local_cover(), ex, state)

        self.assertEqual(edits(world), [("dig", D1), ("dig", D2), ("place", CAP)])
        self.assertEqual(tuple(state.get_sealed_shelter()["pos"]), D2)

    def test_bury_preflight_failures_reach_the_breaker_even_from_safety_dispatch(self):
        world = RespawnWorld(blocks={D1: "dirt"}, items={"dirt": 4})
        ex, state = world.session()
        loop = MainLoop(world, state, ex, CampaignPlanner(), log=lambda *_: None)

        for i in range(loop.config.breakout.cycle_rounds):
            # Repeated failures of one cap now rotate; use distinct first-failure sites
            # within the same chunk to exercise the breaker contract.
            world.st["pos"] = [i + 0.5, 64, 0.5]
            world.blocks[(i, 63, 0)] = "dirt"
            skill = NightShelter.for_local_cover()
            with self.assertRaisesRegex(Replan, "速埋开挖前") as failed:
                drive(skill, ex, state)
            decision = PlanDecision(skill, "rule", "原地避险", safety_escape=True)
            code, _ = failure(failed.exception)
            loop._breakout_failure(skill, decision, f"objective_{i}", code,
                                   str(failed.exception), state.pos, error=failed.exception)

        self.assertEqual(loop._breakout.pending_level(), 2)
