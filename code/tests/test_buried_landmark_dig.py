import math
import unittest
from unittest.mock import patch

from mcagent.client import ApiError
from mcagent.skills import landmark_nav
from mcagent.skills.buried_landmark import BuriedTravel
from mcagent.skills.landmark_nav import LandmarkRouteBlocked, goto_known_landmark_or_biome, walk_to_landmark_anchor
from mcagent.skills.sightline import block_cell
from mcagent.skills.survey import DiscoverStructure
from mcagent.skills.testing import drive
from mcagent.skills.world_memo import memo_for
from test_stage2_t3_biomes import BiomeWorld


class BuriedLandmarkDigTests(unittest.TestCase):
    def _world(self, *, surface_y=64, room_y=-40, hp=20, kind="deep_dark", world_cls=BiomeWorld):
        target = (6, room_y, 0)
        footing, fingerprint = (("stone_bricks", "end_portal_frame") if kind == "stronghold"
                                else ("sculk", "sculk_catalyst"))
        blocks = {(x, y, z): "stone" for x in range(-2, 14) for z in range(-5, 6)
                  for y in range(room_y - 2, surface_y)}
        for x in range(3, 10):
            for z in range(-3, 4):
                blocks[x, room_y - 1, z] = footing
                for y in (room_y, room_y + 1):
                    blocks[x, y, z] = "cave_air"
        blocks[target] = fingerprint
        # BiomeWorld supplies a default Y=63 floor; do not leave that roof above a low surface.
        if surface_y < 64:
            blocks.update({(x, 63, z): "air" for x in range(-10, 11) for z in range(-10, 11)})
        world = world_cls(pos=(0.5, surface_y, 0.5), blocks=blocks, hp=hp,
                          items={"iron_pickaxe": 1, "iron_sword": 1})
        ex, state = world.session()
        memo = memo_for(state)
        memo.record_landmark(kind, target)
        return world, ex, state, memo, target

    def test_deep_surface_descent_persists_walkable_entry(self):
        world, ex, state, memo, target = self._world()
        drive(goto_known_landmark_or_biome(ex, state, "deep_dark"), ex, max_steps=700)
        first_move = next(args for op, args in world.calls if op == "move_to")
        self.assertEqual(block_cell(first_move["pos"]), (6, 64, 0))
        self.assertIn("dig", ex.acts)
        ((anchor, route, complete),) = memo.landmark_accesses("deep_dark")
        self.assertTrue(complete)
        self.assertEqual(anchor, target)
        self.assertLessEqual(route[-1][1], target[1] + 2)
        self.assertEqual(block_cell(state.pos), route[-1])

        world.st["pos"] = [0.5, 64, 0.5]
        world.calls.clear()
        ex.acts.clear()
        world.items.clear()  # A complete recorded stair is walkable without a pick.
        drive(goto_known_landmark_or_biome(ex, state, "deep_dark"), ex)
        self.assertEqual([block_cell(args["pos"]) for op, args in world.calls if op == "move_to"], list(route))
        self.assertNotIn("dig", ex.acts)

    def test_shallow_blocked_direct_route_falls_back_to_digging(self):
        class WalledCave(BiomeWorld):
            def move_to(self, *args, pos=None, rng=1, **kwargs):
                if pos is not None and pos[1] < 64 and rng > 0 and not any(op == "dig" for op, _ in self.calls):
                    raise ApiError("path_not_found", "no natural entrance")
                return super().move_to(*args, pos=pos, rng=rng, **kwargs)

        for kind in ("deep_dark", "stronghold"):
            with self.subTest(kind=kind):
                _, ex, state, memo, _ = self._world(room_y=55, kind=kind, world_cls=WalledCave)
                memo.set_spawn((-32, 64, 0))  # The remembered landmark is outside spawn protection.
                flow = (DiscoverStructure(structure=kind) if kind == "stronghold"
                        else goto_known_landmark_or_biome(ex, state, kind))
                drive(flow, ex, state)
                self.assertIn("dig", ex.acts)
                self.assertTrue(memo.landmark_accesses(kind)[0][2])

    def test_buried_move_timeout_mid_step_retries_an_offset_waypoint_after_landing(self):
        target = (50, 64, 0)
        world = BiomeWorld(blocks={(x, 63, z): "stone" for x in range(51) for z in (-1, 0, 1)})
        ex, state = world.session()
        travel = BuriedTravel(ex, state, "trial_chambers", state.st, target=target)
        elapsed = 0.0

        def time_out_first_move(w, _):
            w.on_move = None
            w.st.update(pos=[0.5, 64.4, 0.5], on_ground=False)
            raise ApiError("timeout", "move timed out mid-step")

        def land(delay):
            nonlocal elapsed
            elapsed += delay
            world.st.update(pos=[0.5, 64, 0.5], on_ground=True)

        world.on_move = time_out_first_move
        route = walk_to_landmark_anchor(ex, state, state.st, target, label=travel.kind, buried=travel)
        with (patch.object(landmark_nav, "monotonic", lambda: elapsed),
              patch.object(landmark_nav, "sleep", land)):
            drive(route, ex)

        first, retry, arrival = [block_cell(args["pos"]) for op, args in world.calls if op == "move_to"]
        self.assertNotEqual(first, retry)
        self.assertEqual(arrival, target)
        self.assertEqual(block_cell(state.pos), target)

    def test_buried_route_without_waypoint_cools_route_after_landing(self):
        target = (6, 64, 0)
        world = BiomeWorld()
        ex, state = world.session()
        travel = BuriedTravel(ex, state, "trial_chambers", state.st, target=target)

        def no_dry_stands(_):
            world.st.update(pos=[0.5, 64.4, 0.5], on_ground=False)
            return []

        def land(_):
            world.st.update(pos=[0.5, 64, 0.5], on_ground=True)

        route = walk_to_landmark_anchor(
            ex, state, state.st, target, label=travel.kind, buried=travel, final_stands=no_dry_stands,
        )
        with patch.object(landmark_nav, "sleep", land), self.assertRaises(LandmarkRouteBlocked):
            drive(route, ex)
        self.assertTrue(memo_for(state).is_blocked(target, dimension="overworld", category="landmark"))

    def test_eleven_hp_and_distant_skeleton_allow_excavation(self):
        world, ex, state, memo, _ = self._world(surface_y=-27, hp=11)
        world.st["nearest_hostile"] = {"id": 9, "name": "skeleton", "dist": 7}
        drive(goto_known_landmark_or_biome(ex, state, "deep_dark"), ex)
        self.assertIn("dig", ex.acts)
        self.assertTrue(memo.landmark_accesses("deep_dark")[0][2])

    def test_close_zombie_is_handled_before_excavation_continues(self):
        class ZombieWorld(BiomeWorld):
            spawn_on_cut = False

            def dig(self, pos, collect=True, *, tool=None, stop_on=None):
                receipt = super().dig(pos, collect, tool=tool, stop_on=stop_on)
                if self.spawn_on_cut:
                    self.spawn_on_cut = False
                    x, y, z = self.st["pos"]
                    self.entities = [{"id": 9, "name": "zombie", "type": "hostile", "pos": [x + 3, y, z]}]
                    self.st["nearest_hostile"] = {"id": 9, "name": "zombie", "dist": 3}
                return receipt

            def attack(self, entity_id, timeout_ms=20000, *, max_hits=None, interval_ms=None, stop_on=None,
                       chase=None, weapon=None):
                if chase is not False:
                    raise AssertionError("地下自卫不得追怪")
                result = super().attack(entity_id, timeout_ms, max_hits=max_hits, interval_ms=interval_ms,
                                        stop_on=stop_on)
                self.st.pop("nearest_hostile")
                return result

        for encounter in ("entry", "during_cut"):
            with self.subTest(encounter=encounter):
                world, ex, state, memo, _ = self._world(surface_y=-27, world_cls=ZombieWorld)
                world.spawn_on_cut = encounter == "during_cut"
                if encounter == "entry":
                    zombie = {"id": 9, "name": "zombie", "type": "hostile", "pos": [3.5, -27, 0.5]}
                    world.entities = [zombie]
                    world.st["nearest_hostile"] = {"id": 9, "name": "zombie",
                                                   "dist": math.dist(world.st["pos"], zombie["pos"])}
                drive(goto_known_landmark_or_biome(ex, state, "deep_dark"), ex)
                attack = ex.acts.index("attack")
                self.assertEqual(ex.acts[:attack].count("dig"), int(encounter == "during_cut"))
                self.assertIn("dig", ex.acts[attack + 1:])
                self.assertTrue(memo.landmark_accesses("deep_dark")[0][2])

    def test_missing_stair_support_is_repaired_before_stepping_down(self):
        world, ex, state, memo, _ = self._world(surface_y=-27)
        world.items["cobblestone"] = 8
        state.invalidate_inventory()
        # Only the +X column can be made safe. Its missing tread is reachable
        # from the entry, with a solid anchor below it.
        world.blocks[7, -29, 0] = "cave_air"
        world.blocks[7, -28, 0] = "cave_air"
        for x, z in ((5, 0), (6, -1), (6, 1)):
            world.blocks[x, -28, z] = "bedrock"
            world.blocks[x, -27, z] = "bedrock"
        drive(goto_known_landmark_or_biome(ex, state, "deep_dark"), ex)
        place = next(i for i, (op, args) in enumerate(world.calls)
                     if op == "place" and block_cell(args["pos"]) == (7, -29, 0))
        step = next(i for i, (op, args) in enumerate(world.calls)
                    if op == "move_to" and block_cell(args["pos"]) == (7, -28, 0))
        self.assertLess(place, step)
        self.assertTrue(memo.landmark_accesses("deep_dark")[0][2])

    def test_low_health_eats_at_the_entry_then_resumes(self):
        class HealingWorld(BiomeWorld):
            def use_item(self, item, *args, **kwargs):
                receipt = super().use_item(item, *args, **kwargs)
                self.st.update(food=20, health=10)
                return receipt

        world, ex, state, memo, _ = self._world(surface_y=-27, hp=9, world_cls=HealingWorld)
        world.st["food"] = 16
        world.items["cooked_beef"] = 1
        state.invalidate_inventory()
        drive(goto_known_landmark_or_biome(ex, state, "deep_dark"), ex)
        self.assertLess(ex.acts.index("use_item"), ex.acts.index("dig"))
        self.assertTrue(memo.landmark_accesses("deep_dark")[0][2])
