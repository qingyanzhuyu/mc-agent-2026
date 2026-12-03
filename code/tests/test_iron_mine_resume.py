"""Re-enter a recorded dry mine after smelt_iron has been redispatched at the surface."""
import unittest
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from mcagent.client import ApiError
from mcagent.runtime import EnvBlocked, Replan
from mcagent.skills.iron import SmeltIron, _session_excluded_for
from mcagent.skills.mine_return import MINE_TRAILS, record_mine_trail, resume_iron_mine_trail, return_to_surface_from_mine
from mcagent.skills.mine_shaft import shaft_entry_cooling
from mcagent.skills.nav import _HOP_BLACKLIST, _hop_cluster
from mcagent.skills.sightline import block_cell
from mcagent.skills.testing import drive
from mcagent.skills.voxel_cache import voxel_cache_for
from mcagent.skills.world_memo import memo_for

from test_iron import ProspectingWorld

ENTRY = (0.5, 96.0, 0.5)
TRAIL = [(x + 0.5, float(96 - x), 0.5) for x in range(23)]
TAIL = TRAIL[-1]
ORE = (30, 68, 0)  # 10 blocks from the tail; too deep for a surface ore walk.
SURFACE = (0.5, 96.0, 5.5)
FIRST_CUT = (23, 75, 0)


class ResumeWorld(ProspectingWorld):
    def __init__(self):
        blocks = {(x, 95 - x, 0): "stone" for x in range(29)}
        blocks.update({(x, 99 - x, 0): "stone" for x in range(1, 23)})
        blocks.update({(x, 95, 5): "grass_block" for x in (0, 1)})
        blocks.update({(1, y, 5): "stone" for y in (94, 96, 97)})
        blocks.update({(23, y, 0): "stone" for y in range(72, 76)})
        blocks[ORE] = "iron_ore"
        super().__init__(blocks=blocks, items={"stone_pickaxe": 2, "coal": 1, "furnace": 1})
        self.st.update(pos=list(TAIL), dimension="overworld")
        self.refuse = None
        self.change_dimension_at = None

    def move_to(self, *args, **kwargs):
        dest = tuple(kwargs["pos"])
        if dest == self.refuse:
            raise ApiError("stalled", "recorded hop unavailable")
        receipt = super().move_to(*args, **kwargs)
        if dest == self.change_dimension_at:
            self.st["dimension"] = "the_nether"
        return receipt

    def return_and_restock(self):
        ex, state = self.session()
        scope = state.world_scope()
        record_mine_trail(state, TRAIL[:17], scope=scope, dry_descent=True, surface_entry=True)
        # A previous underground redispatch starts from an intermediate stair, not a new entrance.
        record_mine_trail(state, TRAIL[15:], scope=scope, dry_descent=True)
        memo_for(state).record_seen("iron_ore", "iron_ore", ORE)
        self.st["pos"] = list(TAIL)
        drive(return_to_surface_from_mine(ex, state, max_climb_steps=0), ex)
        assert block_cell(state.pos) == block_cell(ENTRY)
        self.st["pos"] = list(SURFACE)
        self.calls.clear()
        return ex, state


class WalledOreWorld(ProspectingWorld):
    def __init__(self, *, start_x=-10, y=50, uses=120):
        self.ore = (0, y - 1, 0)
        self.tail = (start_x + 0.5, float(y), 0.5)
        # Exposed from the far side only; the near side is full-height rock.
        blocks = {(x, h, z): "stone" for x in range(start_x - 1, 2)
                  for h in range(y - 8, y + 10) for z in range(-1, 2)}
        del blocks[(1, y - 1, 0)]
        del blocks[(start_x, y, 0)]
        del blocks[(start_x, y + 1, 0)]
        blocks[self.ore] = "iron_ore"
        super().__init__(blocks=blocks)
        self.st.update(pos=list(self.tail), dimension="overworld")
        self.route = []
        self.refused_walks = 0
        self.uses = uses

    def inventory(self, timeout=10):
        inv = super().inventory(timeout)
        for item in inv["items"]:
            if item["name"] == "stone_pickaxe":
                item["durability"] = [self.uses, 131]
        return inv

    def dig(self, *args, **kwargs):
        result = super().dig(*args, **kwargs)
        self.uses -= 1
        return result

    def move_to(self, *args, **kwargs):
        x, y, z = dest = block_cell(kwargs["pos"])
        a, _, b = block_cell(self.st["pos"])
        if dest not in self.route and (abs(x - a) + abs(z - b) != 1
                                       or any((x, y + dy, z) in self.blocks for dy in (0, 1))
                                       or self.blocks.get((x, y - 1, z)) != "stone"):
            self.refused_walks += 1
            raise ApiError("path_not_found", "rock wall blocks walking")
        return super().move_to(*args, **kwargs)


def through_first_cut(ex, state):
    skill = SmeltIron(count=1)
    flow = skill.run(ex, state)
    try:
        def until_dig():
            for step in flow:
                yield step
                if step["op"] == "dig":
                    break
        return drive(until_dig(), ex)
    finally:
        flow.close()


class IronMineResumeTests(unittest.TestCase):
    def test_walled_exposed_ore_is_mined_after_the_walk_fails(self):
        # At 9 blocks the normal route issues a move; at 10 there is no
        # observed intermediate waypoint, so it cannot confirm arrival.
        for start_x in (-9, -10):
            with self.subTest(start_x=start_x):
                world = WalledOreWorld(start_x=start_x)
                ex, state = world.session()

                steps = drive(SmeltIron(count=1)._collect(ex, state), ex)

                cuts = [tuple(step["pos"]) for step in steps if step["op"] == "dig"]
                self.assertEqual(world.refused_walks, int(start_x == -9))
                self.assertIn((start_x + 1, 51, 0), cuts)
                self.assertEqual(cuts[-1], world.ore)
                self.assertFalse(any(step["op"] == "ore_route_skip" for step in steps))
                self.assertEqual(state.count("raw_iron"), 1)

    def test_walled_ore_from_resumed_high_mine_reuses_the_old_tail(self):
        world = WalledOreWorld(y=74)
        route = [(-9.5, 74.0 - z, z + 0.5) for z in range(-8, 1)]
        world.route = list(map(block_cell, route))
        for x, y, z in world.route:
            world.blocks[(x, y - 1, z)] = "stone"
            for dy in (0, 1, 2):
                world.blocks.pop((x, y + dy, z), None)
        world.st["pos"] = list(route[0])
        ex, state = world.session()
        record_mine_trail(state, route, scope=state.world_scope(), dry_descent=True, surface_entry=True)
        memo_for(state).record_seen("iron_ore", "iron_ore", world.ore)
        excluded = _session_excluded_for(world, state)
        excluded.points.add(world.ore)
        excluded.walk_failed.add(world.ore)

        steps = drive(SmeltIron(count=1)._collect(ex, state), ex)

        resume = next(i for i, step in enumerate(steps) if step["op"] == "iron_mine_resume")
        self.assertEqual(tuple(steps[resume]["pos"]), world.tail)
        self.assertFalse(any(step["op"] == "dig" for step in steps[:resume]))
        self.assertEqual(state.count("raw_iron"), 1)
        self.assertNotIn(world.ore, world.blocks)

    def test_dispatched_long_trip_cuts_to_the_ore_before_blind_descent(self):
        world = WalledOreWorld()
        ex, state = world.session()
        skill = SmeltIron(count=12)  # Rule planner dispatches the long-trip skill.
        skill._begin_trip(ex, state, state.st)
        with closing(skill._collect_long(ex, state, _session_excluded_for(world, state))) as flow:
            def through_ore():
                for step in flow:
                    yield step
                    if step["op"] == "dig" and tuple(step["pos"]) == world.ore:
                        break

            steps = drive(through_ore(), ex)

        cuts = [tuple(step["pos"]) for step in steps if step["op"] == "dig"]
        self.assertEqual(cuts[-1], world.ore)
        self.assertIn((-9, 50, 0), cuts)
        self.assertEqual(world.items["raw_iron"], 1)
        self.assertEqual(world.blocks[(-9, 48, 0)], "stone")

    def test_walled_ore_never_cuts_at_the_surface_or_into_an_unsafe_route(self):
        for hazard in ("water", "unsupported", "depleted", "surface", "exit_reserve"):
            with self.subTest(hazard=hazard):
                world = WalledOreWorld(y=58 if hazard == "surface" else 50,
                                       uses=17 if hazard == "exit_reserve" else 120)
                ex, state = world.session()
                if hazard == "water":
                    world.blocks[(-9, 50, 1)] = "water"
                elif hazard == "unsupported":
                    for y in (48, 49):
                        world.blocks.pop((-9, y, 0))
                elif hazard == "depleted":
                    memo_for(state).mark_depleted(world.ore, category="iron_ore")

                with closing(SmeltIron(count=1)._collect(ex, state)) as flow:
                    def until_skip():
                        for step in flow:
                            yield step
                            if step["op"] == "ore_route_skip":
                                break

                    steps = drive(until_skip(), ex)

                self.assertEqual(steps[-1]["error_code"], "arrival_unconfirmed")
                self.assertFalse(any(op == "dig" for op, _ in world.calls))
                self.assertEqual(tuple(state.pos), world.tail)

    def restart_with_shaft(self, world, *, entry=ENTRY, route=(), start=SURFACE):
        _, old_state = world.session()
        memo_for(old_state).set_mine_shaft(entry, lowest_pos=TAIL, route=list(map(block_cell, route)))
        with TemporaryDirectory() as tmp:
            checkpoint = Path(tmp) / "world.json"
            memo_for(old_state).save_checkpoint(checkpoint)
            world.st["pos"] = list(start)
            ex, state = world.session()
            self.assertTrue(memo_for(state).load_checkpoint(checkpoint))
        self.assertNotIn(state, MINE_TRAILS)
        world.calls.clear()
        return ex, state

    def test_restart_resumes_turned_checkpoint_or_legacy_straight_stair(self):
        for saved in (False, True):
            with self.subTest(saved=saved):
                world = ResumeWorld()
                entry = (0.5, 96.0, -0.5) if saved else ENTRY
                world.blocks[(0, 95, -1)] = "stone"
                route = [entry, *TRAIL] if saved else []
                ex, state = self.restart_with_shaft(world, entry=entry, route=route)
                excluded = _session_excluded_for(world, state)
                excluded.points.add(ORE)
                excluded.walk_failed.add(ORE)

                steps = through_first_cut(ex, state)

                moves = [tuple(step["pos"]) for step in steps if step["op"] == "move_to"]
                self.assertEqual(moves[0], entry)
                if saved:
                    self.assertIn(ENTRY, moves[1:-1])
                self.assertEqual(moves[-1], TAIL)
                self.assertEqual(tuple(steps[-1]["pos"]), FIRST_CUT)

    def test_stale_checkpoint_backs_off_and_prospects_from_a_different_column(self):
        for start in (SURFACE, ENTRY):
            with self.subTest(start=start):
                world = ResumeWorld()
                world.blocks[block_cell(TRAIL[2])] = "water"
                ex, state = self.restart_with_shaft(world, route=TRAIL, start=start)

                steps = through_first_cut(ex, state)

                self.assertEqual(tuple(steps[-1]["pos"]), (1, 97, 5))
                moves = [tuple(step["pos"]) for step in steps if step["op"] == "move_to"]
                self.assertEqual(moves, [SURFACE] if start == ENTRY else [])
                self.assertTrue(shaft_entry_cooling(state, ENTRY, dimension="overworld"))
                self.assertEqual(memo_for(state).get_mine_shaft()["route"], [list(block_cell(p)) for p in TRAIL])

    def test_restart_on_middle_tread_does_not_descend_past_an_unverified_exit(self):
        world = ResumeWorld()
        world.blocks[block_cell(TRAIL[2])] = "water"
        ex, state = self.restart_with_shaft(world, route=TRAIL, start=TRAIL[4])

        for _ in range(2):
            with self.assertRaises(EnvBlocked) as blocked:
                through_first_cut(ex, state)
            self.assertEqual(blocked.exception.wake_on, "chunk_moved")
        self.assertTrue(shaft_entry_cooling(state, ENTRY, dimension="overworld"))
        self.assertFalse(any(op in ("move_to", "dig") for op, _ in world.calls))

    def test_checkpoint_descent_stall_preserves_only_reached_return_prefix(self):
        world = ResumeWorld()
        ex, state = self.restart_with_shaft(world, route=TRAIL)
        world.refuse = TRAIL[8]

        with self.assertRaises(Replan):
            through_first_cut(ex, state)

        self.assertEqual(tuple(state.pos), TRAIL[4])
        self.assertTrue(shaft_entry_cooling(state, ENTRY, dimension="overworld"))
        steps = drive(return_to_surface_from_mine(ex, state, max_climb_steps=0), ex)
        self.assertTrue(steps)
        self.assertTrue(all(tuple(step["pos"]) in TRAIL[:5] for step in steps))
        self.assertEqual(tuple(state.pos), ENTRY)

    def test_extending_underground_uses_retained_surface_prefix_only_with_dry_bridge(self):
        for wet in (False, True):
            with self.subTest(wet=wet):
                world = ResumeWorld()
                world.blocks[block_cell(TRAIL[13])] = "water" if wet else "air"
                ex, state = world.session()
                scope = state.world_scope()
                record_mine_trail(state, TRAIL[:13], scope=scope, dry_descent=True, surface_entry=True)
                for z in range(1, 8):
                    record_mine_trail(state, [(0, 50, z), (1, 48, z)], scope=scope)
                joined = record_mine_trail(
                    state, TRAIL[13:16], scope=scope, dry_descent=True, bridge_executor=ex,
                )
                self.assertEqual(joined, None if wet else TRAIL[:16])

    def test_after_surface_return_reenters_and_cuts_at_tail_toward_known_ore(self):
        world = ResumeWorld()
        ex, state = world.return_and_restock()
        # A separate primary mine is available, but must not supersede the reached trail.
        world.blocks[(0, 95, 9)] = "grass_block"
        memo_for(state).set_mine_shaft((0, 96, 9))
        # Failure of a direct ore approach is not evidence that the block is exhausted.
        excluded = _session_excluded_for(world, state)
        excluded.points.add(ORE)
        excluded.walk_failed.add(ORE)
        steps = drive(SmeltIron(count=1)._collect(ex, state), ex)
        first_dig = next(i for i, s in enumerate(steps) if s["op"] == "dig")
        moves = [tuple(s["pos"]) for s in steps[:first_dig] if s["op"] == "move_to"]
        self.assertEqual(moves[0], ENTRY)
        self.assertEqual(moves[-1], TAIL)
        self.assertGreater(len(moves), 2)
        self.assertTrue(all(p in TRAIL for p in moves))
        self.assertEqual(tuple(steps[first_dig]["pos"]), FIRST_CUT)
        self.assertEqual(state.count("raw_iron"), 1)

    def test_missing_ore_and_unsafe_stairs_do_not_send_bot_down_old_route(self):
        for change in ("depleted", "gone", "water", "unsupported", "unreachable_entry", "dimension"):
            with self.subTest(change=change):
                world = ResumeWorld()
                ex, state = world.return_and_restock()
                if change == "depleted":
                    memo_for(state).mark_depleted(ORE, dimension="overworld", category="iron_ore")
                elif change == "gone":
                    del world.blocks[ORE]
                elif change == "water":
                    world.blocks[block_cell(TRAIL[4])] = "water"
                elif change == "unsupported":
                    x, y, z = block_cell(TRAIL[4])
                    del world.blocks[(x, y - 1, z)]
                elif change == "unreachable_entry":
                    world.refuse = ENTRY
                else:
                    world.st["dimension"] = "the_nether"
                steps = through_first_cut(ex, state)
                self.assertFalse(any(s["op"] == "move_to" and tuple(s["pos"]) in TRAIL[1:] for s in steps))
                self.assertEqual(steps[-1]["op"], "dig")
                self.assertNotEqual(tuple(steps[-1]["pos"]), FIRST_CUT)

    def test_navigation_blacklist_skips_entrance_without_moving(self):
        world = ResumeWorld()
        ex, state = world.return_and_restock()
        status = state.refresh_status(world, max_age_s=0)
        # Segmented movement is still cooling this entry even though the trail is eligible again.
        voxel_cache_for(state).mark_unreachable(
            _HOP_BLACKLIST, _hop_cluster(block_cell(ENTRY)), dimension="overworld", ttl_s=120.0,
        )

        def resume():
            result = yield from resume_iron_mine_trail(ex, state, status, excluded=(), flooded_chunks=())
            self.assertIsNone(result)

        steps = drive(resume(), ex)
        self.assertEqual(steps, [])
        self.assertFalse(any(op == "move_to" for op, _ in world.calls))

    def test_failed_approach_without_displacement_uses_normal_shaft_entry(self):
        alternate = (0, 96, 9)
        alternate_cut = (1, 97, 9)
        for anchor in ("primary", "camp"):
            with self.subTest(anchor=anchor):
                world = ResumeWorld()
                ex, state = world.return_and_restock()
                world.blocks.update({
                    (0, 95, 9): "grass_block",
                    (1, 94, 9): "stone",
                    (1, 96, 9): "stone",
                    alternate_cut: "stone",
                })
                if anchor == "primary":
                    memo_for(state).set_mine_shaft(alternate)
                else:
                    memo_for(state).set_camp(alternate, mine_entry=alternate)
                world.refuse = ENTRY

                steps = through_first_cut(ex, state)

                self.assertIn(alternate, [block_cell(s["pos"]) for s in steps if s["op"] == "move_to"])
                self.assertEqual(tuple(steps[-1]["pos"]), alternate_cut)

    def test_stalled_first_descent_does_not_open_a_new_shaft_at_reached_entry(self):
        world = ResumeWorld()
        ex, state = world.return_and_restock()
        world.refuse = TRAIL[4]

        with self.assertRaises(Replan):
            through_first_cut(ex, state)

        self.assertEqual(tuple(state.pos), ENTRY)
        self.assertFalse(any(op == "dig" for op, _ in world.calls))

    def test_scope_change_during_reentry_stops_before_digging_or_descent(self):
        world = ResumeWorld()
        ex, state = world.return_and_restock()
        world.change_dimension_at = ENTRY
        with self.assertRaises(Replan):
            through_first_cut(ex, state)
        self.assertFalse(any(op == "dig" for op, _ in world.calls))
        self.assertEqual([tuple(fields["pos"]) for op, fields in world.calls if op == "move_to"], [ENTRY])

    def test_blocked_descent_leaves_only_reached_prefix_as_return_route(self):
        world = ResumeWorld()
        ex, state = world.return_and_restock()
        world.refuse = TRAIL[8]
        with self.assertRaises(Replan):
            through_first_cut(ex, state)
        self.assertEqual(tuple(state.pos), TRAIL[4])
        self.assertFalse(any(op == "dig" for op, _ in world.calls))
        steps = drive(return_to_surface_from_mine(ex, state, max_climb_steps=0), ex)
        self.assertTrue(steps)
        self.assertTrue(all(tuple(s["pos"]) in TRAIL[:5] for s in steps))
        self.assertEqual(tuple(state.pos), ENTRY)
