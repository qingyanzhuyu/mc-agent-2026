"""Re-enter a recorded dry mine after smelt_iron has been redispatched at the surface."""
import unittest
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from mcagent.client import ApiError
from mcagent.runtime import EnvBlocked, Replan
from mcagent.skills.iron import (
    SmeltIron, _exhausted_shafts_for, _flooded_chunks_for, _iron_route_cooling, _session_excluded_for,
)
from mcagent.skills.iron_trip import MIN_EXIT_USES
from mcagent.skills.mine_return import (
    MINE_TRAILS, record_mine_trail, recorded_mine_waypoints, resume_iron_mine_trail, return_to_surface_from_mine,
)
from mcagent.skills.mine_shaft import navigate_to_shaft, shaft_entry_cooling
from mcagent.skills.nav import _HOP_BLACKLIST, _hop_cluster
from mcagent.skills.ore_ledger import can_walk_dry_ore_route, walk_dry_ore_route
from mcagent.skills.sightline import DIG_EYE_REACH, block_cell
from mcagent.skills.testing import drive
from mcagent.skills.voxel_cache import voxel_cache_for
from mcagent.skills.world_memo import memo_for

from tests.test_iron import ProspectingWorld  # card_hit: 无（仅修复单测导入）

ENTRY = (0.5, 96.0, 0.5)
TRAIL = [(x + 0.5, float(96 - x), 0.5) for x in range(23)]
TAIL = TRAIL[-1]
ORE = (30, 68, 0)  # 10 blocks from the tail; too deep for a surface ore walk.
SURFACE = (0.5, 96.0, 5.5)
FIRST_CUT = (23, 75, 0)


class IronPickupCapacityWorld(ProspectingWorld):
    """Account for occupied slots and reject raw iron pickup when there is no room."""

    def __init__(self, blocks, *, copper_stacks, junk=None, fills_on_dig=None, raw_iron=0):
        # Use ingots as ballast so only the supplied junk can free slots.
        items = {"stone_pickaxe": 1, "coal": 1, "furnace": 1,
                 "copper_ingot": 64 * copper_stacks, "raw_iron": raw_iron, **(junk or {})}
        super().__init__(blocks=blocks, items=items)
        self.st["dimension"] = "overworld"
        self.fills_on_dig = fills_on_dig
        self.uncollected = None

    def inventory(self, timeout=10):
        stacks = []
        for item, count in self.items.items():
            for start in range(0, count, 64):
                stacks.append({"name": item, "count": min(64, count - start), "slot": len(stacks)})
        return {"items": stacks, "empty_slots": 36 - len(stacks)}

    def drop(self, item, count, *, stop_on=None):
        self.calls.append(("drop", {"item": item, "count": count}))
        self.items[item] -= count
        return {"inventory": dict(self.items)}

    def dig(self, pos, collect=True, *, tool=None, stop_on=None):
        if self.blocks.get(tuple(pos)) == "iron_ore":
            if self.fills_on_dig:
                self.items[self.fills_on_dig] = 1
                self.fills_on_dig = None
            self.no_drop = not self._room_for_iron()
            if self.no_drop:
                self.uncollected = (pos[0] + 0.5, float(pos[1] - 1), pos[2] + 0.5)
        return super().dig(pos, collect=collect, tool=tool, stop_on=stop_on)

    def _room_for_iron(self):
        return self.inventory()["empty_slots"] > 0 or self.items["raw_iron"] % 64 > 0

    def get_entities(self, *, radius, types):
        if self.uncollected is None:
            return {"entities": []}
        return {"entities": [
            {"id": 1, "type": "item", "item": "raw_iron", "pos": list(self.uncollected)}
        ]}

    def move_to(self, *args, **kwargs):
        receipt = super().move_to(*args, **kwargs)
        if tuple(receipt["pos"]) == self.uncollected and self._room_for_iron():
            self.items["raw_iron"] += 1
            self.uncollected = None
        return receipt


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


def _with_spare_pick(world):
    """0e0ba97 把同层短隧范围从 8 格扩到 30 格后，10 格外这块矿改走带一级下探的短隧，下探要第二把可确认的镐。"""
    inventory = world.inventory

    def with_spare(timeout=10):
        snapshot = inventory(timeout)
        slot = 1 + max((row.get("slot", -1) for row in snapshot["items"]), default=-1)
        snapshot["items"].append({"name": "stone_pickaxe", "count": 1, "slot": slot, "durability": [131, 131]})
        return snapshot

    world.inventory = with_spare
    return world


class WalledOreWorld(ProspectingWorld):
    def __init__(self, *, start_x=-10, y=50, uses=120, ore_dy=-1):
        self.ore = (0, y + ore_dy, 0)
        self.tail = (start_x + 0.5, float(y), 0.5)
        # Exposed from the far side only; the near side is full-height rock.
        blocks = {(x, h, z): "stone" for x in range(start_x - 1, 2)
                  for h in range(y - 8, y + 10) for z in range(-1, 2)}
        del blocks[(1, y + ore_dy, 0)]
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

    def test_walled_ore_switches_axis_without_cutting_the_blocked_column(self):
        for barrier, cell in (("bedrock", (-8, 51, 0)), ("lava", (-8, 50, -1))):
            with self.subTest(barrier=barrier):
                world = WalledOreWorld(start_x=-9, ore_dy=0)
                del world.blocks[world.ore]
                world.ore = (0, 50, 2)
                world.blocks.update({(x, y, side): name for (x, y, z), name in world.blocks.items()
                                     if z == 1 for side in (2, 3)})
                world.blocks[world.ore] = "iron_ore"
                del world.blocks[(1, 50, 2)]
                world.blocks[cell] = barrier
                ex, state = world.session()

                steps = drive(SmeltIron(count=1)._collect(ex, state), ex)

                cuts = [tuple(step["pos"]) for step in steps if step["op"] == "dig"]
                self.assertEqual(cuts[0], (-9, 51, 1))
                self.assertEqual(cuts[-1], world.ore)
                self.assertEqual(world.blocks[cell], barrier)
                self.assertEqual(world.blocks[(-8, 50, 0)], "stone")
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
        world = _with_spare_pick(WalledOreWorld())
        ex, state = world.session()
        skill = SmeltIron(count=12)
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

    def test_elevated_ore_clears_cover_after_crossing_a_dry_air_pocket(self):
        for count in (1, 12):
            with self.subTest(count=count):
                world = WalledOreWorld(ore_dy=3)
                for cell in ((-7, 51, 1), (-3, 52, 0), (-2, 52, 0), (-1, 53, 0)):
                    del world.blocks[cell]
                ex, state = world.session()
                skill = SmeltIron(count=count)
                if count > 1:
                    skill._begin_trip(ex, state, state.st)
                    flow = skill._collect_long(ex, state, _session_excluded_for(world, state))
                else:
                    flow = skill._collect(ex, state)
                with closing(flow):
                    def through_ore():
                        for step in flow:
                            yield step
                            if step["op"] == "dig" and tuple(step["pos"]) == world.ore:
                                break

                    steps = drive(through_ore(), ex)

                self.assertEqual(tuple(steps[-1]["pos"]), world.ore)
                self.assertEqual(world.items["raw_iron"], 1)
                self.assertTrue(any(step.get("reason") == "clear_los" and step["op"] == "dig"
                                    for step in steps[:-1]))
                self.assertEqual(world.blocks[(-7, 49, 0)], "stone")

    def test_partial_drift_keeps_ore_eligible_and_saves_the_dry_return_path(self):
        world = WalledOreWorld(ore_dy=3)
        # The next floor is missing and the cover cannot safely be opened from here.
        del world.blocks[(-4, 49, 0)]
        world.blocks[(-3, 52, 0)] = "water"
        ex, state = world.session()
        skill = SmeltIron(count=12)
        skill._begin_trip(ex, state, state.st)
        excluded = _session_excluded_for(world, state)
        excluded.points.add(world.ore)
        excluded.walk_failed.add(world.ore)

        drive(skill._trip_near_iron(ex, state, state.st, excluded, world.ore,
                                    epoch=ex._preempt_epoch, scope=state.world_scope()), ex)

        self.assertEqual(block_cell(state.pos), (-5, 50, 0))
        self.assertTrue(any(block_cell(trail[-1]) == (-5, 50, 0)
                            for trail in recorded_mine_waypoints(state)))
        self.assertNotIn(world.ore, excluded.points)
        self.assertEqual(world.blocks[world.ore], "iron_ore")

    def test_elevated_cover_cut_respects_fluid_and_exit_reserve(self):
        for hazard in ("water", "exit_reserve"):
            with self.subTest(hazard=hazard):
                uses = MIN_EXIT_USES + 1 if hazard == "exit_reserve" else 120
                world = WalledOreWorld(start_x=-4, ore_dy=3, uses=uses)
                del world.blocks[(-3, 49, 0)]  # Isolate the stationary cover cut from horizontal steps.
                if hazard == "water":
                    world.blocks[(-3, 52, 0)] = "water"
                ex, state = world.session()

                drive(SmeltIron(count=1)._cut_to_near_iron(
                    ex, state, world.ore, start=state.pos, epoch=ex._preempt_epoch, scope=state.world_scope(),
                ), ex)

                self.assertEqual(world.blocks[(-3, 51, 0)], "stone")
                self.assertEqual(world.uses, uses)
                self.assertEqual(tuple(state.pos), world.tail)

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

    def test_full_bag_without_merge_space_leaves_walled_ore_intact(self):
        for count in (1, 12):
            for fills_mid_cut in (False, True):
                with self.subTest(count=count, fills_mid_cut=fills_mid_cut):
                    world = WalledOreWorld()
                    world.items.update({f"iron_{i}_test_stack": 1 for i in range(33 - fills_mid_cut)})
                    ex, state = world.session()
                    skill = SmeltIron(count=count)
                    excluded = _session_excluded_for(world, state)
                    if count > 1:
                        skill._begin_trip(ex, state, state.st)
                        flow = skill._collect_long(ex, state, excluded)
                    else:
                        flow = skill._collect(ex, state)

                    dig = world.dig

                    def dig_with_pickup(*args, **kwargs):
                        result = dig(*args, **kwargs)
                        if fills_mid_cut:
                            world.items["last_test_stack"] = 1
                        return result

                    with patch.object(world, "dig", side_effect=dig_with_pickup):
                        # 长趟：0e0ba97 把同层短隧范围扩到 30 格后，这块矿要带一级下探才能接近，没有备镐时长趟先撤回
                        # 补给；关键约束不变——满包不挖这块矿、也不把它记成排除点
                        with self.assertRaisesRegex(Replan, "背包已满" if count == 1 else "背包已满|缺少可确认的备镐"):
                            drive(flow, ex)

                    self.assertEqual(world.blocks[world.ore], "iron_ore")
                    self.assertNotIn(world.ore, excluded.points)
                    if count == 1:
                        self.assertEqual(any(op == "dig" for op, _ in world.calls), fills_mid_cut)

    def test_full_bag_clears_junk_before_dig_unless_ore_can_merge(self):
        ore, neighbor = (2, 65, 0), (2, 65, 1)
        for stock, copper, junk, should_drop in (
            (0, 27, {"diorite": 20, "cobblestone": 320}, True),
            (64, 32, {}, False),
            (127, 31, {}, False),
        ):
            with self.subTest(raw_iron=stock):
                blocks = dict.fromkeys((ore, neighbor), "iron_ore")
                world = IronPickupCapacityWorld(blocks, copper_stacks=copper, junk=junk, raw_iron=stock)
                ex, state = world.session()
                self.assertEqual(state.inventory["empty_slots"], 0)

                flow = SmeltIron(count=1)._mine(
                    ex, state, list(ore), ("iron_ore",), "raw_iron",
                    candidates=[ore, neighbor], max_blocks=2 if stock else 1, allow_surplus=False,
                )
                if stock == 64:
                    with self.assertRaisesRegex(Replan, "背包已满"):
                        drive(flow, ex)
                    self.assertEqual(world.blocks.get(ore), "iron_ore")
                    self.assertFalse(any(op == "dig" for op, _ in world.calls))
                    continue

                steps = drive(flow, ex)
                actions = [s["op"] for s in steps if s["op"] in ("drop", "dig")]
                if should_drop:
                    self.assertIn("drop", actions)
                    self.assertEqual(actions[-1], "dig")
                    self.assertGreaterEqual(state.count("cobblestone"), 128)
                else:
                    self.assertEqual(actions, ["dig"])
                self.assertEqual(state.count("raw_iron"), stock + 1)
                self.assertEqual(world.blocks.get(neighbor), "iron_ore")

    def test_full_bag_drop_loss_does_not_exclude_remaining_vein(self):
        first, second, remaining = (2, 65, 0), (2, 65, 1), (3, 65, 1)
        for junk, fills_on_dig in (({}, "lapis_lazuli"), ({"diorite": 1}, "diorite")):
            with self.subTest(fills_on_dig=fills_on_dig):
                world = IronPickupCapacityWorld(dict.fromkeys((first, second, remaining), "iron_ore"),
                                                copper_stacks=32, junk=junk, fills_on_dig=fills_on_dig)
                world.exposed_after[remaining] = second
                ex, state = world.session()
                excluded = _session_excluded_for(world, state)

                with self.assertRaisesRegex(Replan, "背包已满"):
                    drive(SmeltIron(count=2)._collect(ex, state), ex)

                self.assertEqual(state.inventory["empty_slots"], 0)
                self.assertEqual(state.count("raw_iron"), 0)
                self.assertTrue(any(op == "dig" for op, _ in world.calls))
                self.assertEqual(sum(op == "drop" for op, _ in world.calls), bool(junk))
                self.assertTrue(excluded.points.isdisjoint((first, second, remaining)))
                self.assertEqual(world.blocks.get(remaining), "iron_ore")

    def test_bag_filling_during_dig_clears_junk_and_picks_up_dropped_iron(self):
        ore = (2, 65, 0)
        world = IronPickupCapacityWorld({ore: "iron_ore"}, copper_stacks=32, fills_on_dig="diorite")
        ex, state = world.session()

        steps = drive(SmeltIron(count=1)._collect(ex, state), ex)

        self.assertEqual([s["op"] for s in steps if s["op"] in ("dig", "drop", "move_to")],
                         ["dig", "drop", "move_to"])
        self.assertEqual(state.count("raw_iron"), 1)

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

    def test_surface_reentry_miss_reopens_near_the_actual_landing(self):
        for failure in ("checkpoint_flood", "live_trail_flood", "checkpoint_stall"):
            with self.subTest(failure=failure):
                world = ResumeWorld()
                ex, state = (world.return_and_restock() if failure == "live_trail_flood" else
                             self.restart_with_shaft(world, route=TRAIL))
                stalled = failure == "checkpoint_stall"
                move = world.move_to

                def move_with_flood(*args, pos, **kwargs):
                    receipt = move(*args, pos=pos, **kwargs)
                    if not stalled and block_cell(pos) == block_cell(ENTRY):
                        world.blocks[block_cell(TRAIL[2])] = "water"
                    return receipt

                if stalled:
                    world.refuse = TRAIL[4]
                with patch.object(world, "move_to", side_effect=move_with_flood):
                    steps = through_first_cut(ex, state)

                moves = [tuple(step["pos"]) for step in steps if step["op"] == "move_to"]
                self.assertEqual(moves, [ENTRY, TRAIL[4], SURFACE] if stalled else [ENTRY, SURFACE])
                self.assertEqual(tuple(steps[-1]["pos"]), (1, 97, 5))
                self.assertTrue(shaft_entry_cooling(state, ENTRY, dimension="overworld"))

    def test_prospect_branches_from_verified_tread_when_old_mine_is_broken(self):
        side = (4, 91, 1)
        ore = (4, 91, 2)
        for recorded_route in ("live", "checkpoint"):
            with self.subTest(route=recorded_route):
                world = ResumeWorld()
                world.blocks.update({(4, y, 1): "stone" for y in range(90, 95)})
                world.blocks[ore] = "iron_ore"
                world.exposed_after[ore] = side
                if recorded_route == "live":
                    ex, state = world.return_and_restock()
                else:
                    ex, state = self.restart_with_shaft(world, route=TRAIL)
                # Escape removed a tread and plugged the one beyond it.
                del world.blocks[(5, 90, 0)]
                seal = (6, 91, 0)
                world.blocks[seal] = "cobblestone"

                steps = drive(SmeltIron(count=1)._collect(ex, state), ex)

                moves = [tuple(step["pos"]) for step in steps if step["op"] == "move_to"]
                self.assertEqual(moves, [ENTRY, TRAIL[4], (4.5, 91.0, 1.5)])
                self.assertEqual(state.count("raw_iron"), 1)
                self.assertEqual(world.blocks[seal], "cobblestone")

    def test_visible_blocked_ore_trail_skips_the_walk_and_stays_cooled_after_30s(self):
        world = ResumeWorld()
        ex, state = world.return_and_restock()
        memo = memo_for(state)
        blocked = block_cell(TRAIL[2])
        world.blocks[blocked] = "water"

        def resume():
            status = state.refresh_status(world, max_age_s=0)
            return resume_iron_mine_trail(ex, state, status, excluded=(), flooded_chunks=(), exhausted_shafts=())

        with (patch.object(memo, "_clock", return_value=100.0) as memo_clock,
              patch("mcagent.skills.mine_return.monotonic", return_value=100.0) as trail_clock):
            self.assertEqual(drive(resume(), ex), [])
            self.assertTrue(shaft_entry_cooling(state, ENTRY, dimension="overworld"))
            del world.blocks[blocked]
            memo_clock.return_value = trail_clock.return_value = 250.0
            self.assertEqual(drive(resume(), ex), [])
            self.assertEqual(tuple(state.pos), SURFACE)
            self.assertFalse(any(op == "move_to" for op, _ in world.calls))
            memo_clock.return_value = trail_clock.return_value = 400.0
            self.assertEqual(drive(resume(), ex)[-1]["op"], "iron_mine_resume")
            self.assertEqual(tuple(state.pos), TAIL)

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

    def test_prospect_does_not_follow_old_air_stairs_into_blocked_chunk(self):
        stairs = [(x + 0.5, float(85 - x), 0.5) for x in range(19)]
        for chunks in (_exhausted_shafts_for, _flooded_chunks_for):
            for recorded in (False, True):
                with self.subTest(blocked=chunks.__name__, recorded=recorded):
                    blocks = {(x, 84 - x, 0): "stone" for x in range(len(stairs))}
                    world = ProspectingWorld(blocks=blocks, items={"stone_pickaxe": 2})
                    world.st["pos"] = list(stairs[0])
                    ex, state = world.session()
                    if recorded:
                        record_mine_trail(state, stairs, scope=state.world_scope(),
                                          dry_descent=True, surface_entry=True)
                    chunks(world, "overworld").add((1, 0))

                    with self.assertRaises(EnvBlocked):
                        drive(SmeltIron(count=1)._prospect(
                            ex, state, _session_excluded_for(world, state), in_reach_only=True,
                        ), ex)

                    moves = [tuple(args["pos"]) for op, args in world.calls if op == "move_to"]
                    if recorded:
                        self.assertEqual(moves, [])
                    else:
                        self.assertIn(stairs[15], moves)
                        self.assertTrue(all(block_cell(pos)[0] < 16 for pos in moves))

    def test_exhausted_tail_with_wet_start_face_is_rejected_before_descent(self):
        world = ResumeWorld()
        ore = (24, 74, 0)
        world.blocks[ore] = "iron_ore"
        for y in (74, 75):
            del world.blocks[(23, y, 0)]
        # The stair's clearance is dry, but the level-walk check also probes side faces.
        world.blocks[(22, 75, 1)] = "water"
        ex, state = world.session()
        walk_args = dict(reach=DIG_EYE_REACH, max_radius=0.0)

        def walk():
            self.assertFalse((yield from walk_dry_ore_route(ex, state, ore, **walk_args)))

        self.assertEqual(drive(walk(), ex), [])
        self.assertFalse(can_walk_dry_ore_route(ex, TAIL, ore, **walk_args))

        world.st["pos"] = list(SURFACE)
        status = state.refresh_status(world, max_age_s=0)
        record_mine_trail(state, TRAIL, scope=state.world_scope(), dry_descent=True, surface_entry=True)
        memo_for(state).record_seen("iron_ore", "iron_ore", ore)

        steps = drive(resume_iron_mine_trail(
            ex, state, status, excluded=(), flooded_chunks=(), exhausted_shafts={(1, 0)},
        ), ex)

        self.assertEqual(steps, [])
        self.assertEqual(tuple(state.pos), SURFACE)

    def test_exhausted_tail_walk_miss_cools_entry_without_depleting_ore(self):
        world = ResumeWorld()
        world.st["pos"] = list(SURFACE)
        ore, side = (24, 74, 0), (22, 75, 1)
        world.blocks[ore] = "iron_ore"
        for y in (74, 75):
            del world.blocks[(23, y, 0)]
        ex, state = world.session()
        exhausted = _exhausted_shafts_for(world, "overworld")
        exhausted.add((1, 0))
        record_mine_trail(state, TRAIL, scope=state.world_scope(), dry_descent=True, surface_entry=True)
        memo = memo_for(state)
        memo.record_seen("iron_ore", "iron_ore", ore)
        move_to = world.move_to

        def flood_side_on_arrival(*args, **kwargs):
            receipt = move_to(*args, **kwargs)
            if tuple(kwargs["pos"]) == TAIL:
                world.blocks[side] = "water"
            return receipt

        with patch.object(world, "move_to", side_effect=flood_side_on_arrival):
            with self.assertRaises(EnvBlocked):
                drive(SmeltIron(count=1)._prospect(
                    ex, state, _session_excluded_for(world, state), in_reach_only=True, checked_wide_shallow=True,
                ), ex)
        self.assertEqual(tuple(state.pos), TAIL)
        self.assertTrue(shaft_entry_cooling(state, ENTRY, dimension="overworld"))
        self.assertIn(ore, [entry.pos for entry in memo.query("iron_ore")])

        del world.blocks[side]
        world.st["pos"] = list(SURFACE)
        status = state.refresh_status(world, max_age_s=0)
        self.assertEqual(drive(resume_iron_mine_trail(
            ex, state, status, excluded=(), flooded_chunks=(), exhausted_shafts=exhausted,
        ), ex), [])
        self.assertEqual(tuple(state.pos), SURFACE)

    def test_exhausted_tail_behind_wall_yields_to_another_recorded_shaft(self):
        world = ResumeWorld()
        world.st["pos"] = list(SURFACE)
        blocked_ore = (25, 74, 0)
        alternative_ore = (26, 74, 17)
        alternative = [(x, y, 17.5) for x, y, _ in TRAIL]
        del world.blocks[ORE]
        world.blocks.update({(x, 95 - x, 17): "stone" for x in range(len(TRAIL))})
        world.blocks.update({(0, 95, z): "grass_block" for z in range(5, 17)})
        world.blocks.update({blocked_ore: "iron_ore", alternative_ore: "iron_ore"})
        ex, state = world.session()
        for route in (TRAIL, alternative):
            record_mine_trail(state, route, scope=state.world_scope(), dry_descent=True, surface_entry=True)
        for ore in (blocked_ore, alternative_ore):
            memo_for(state).record_seen("iron_ore", "iron_ore", ore)
        _exhausted_shafts_for(world, "overworld").add((1, 0))

        steps = drive(SmeltIron(count=1)._collect(ex, state), ex)

        self.assertFalse(any(tuple(step["pos"]) in TRAIL for step in steps if step["op"] == "move_to"))
        self.assertIn(alternative[-1], [tuple(step["pos"]) for step in steps if step["op"] == "move_to"])
        self.assertEqual([tuple(step["pos"]) for step in steps if step["op"] == "dig"], [alternative_ore])
        self.assertEqual(state.count("raw_iron"), 1)

    def test_exhausted_tail_can_still_harvest_ore_along_a_dry_walk(self):
        world = ResumeWorld()
        world.st["pos"] = list(SURFACE)
        del world.blocks[ORE]
        ore = (29, 74, 0)
        world.blocks.update({(x, 73, 0): "stone" for x in range(23, 30)})
        for y in (74, 75):
            del world.blocks[(23, y, 0)]
        world.blocks[ore] = "iron_ore"
        ex, state = world.session()
        record_mine_trail(state, TRAIL, scope=state.world_scope(), dry_descent=True, surface_entry=True)
        memo_for(state).record_seen("iron_ore", "iron_ore", ore)
        _exhausted_shafts_for(world, "overworld").add((1, 0))

        steps = drive(SmeltIron(count=1)._collect(ex, state), ex)

        moves = [tuple(step["pos"]) for step in steps if step["op"] == "move_to"]
        self.assertIn(TAIL, moves)
        self.assertGreater(moves[-1][0], TAIL[0])
        self.assertEqual([tuple(step["pos"]) for step in steps if step["op"] == "dig"], [ore])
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
            result = yield from resume_iron_mine_trail(
                ex, state, status, excluded=(), flooded_chunks=(), exhausted_shafts=(),
            )
            self.assertIsNone(result)

        steps = drive(resume(), ex)
        self.assertEqual(steps, [])
        self.assertFalse(any(op == "move_to" for op, _ in world.calls))

    def test_iron_route_accepts_the_checked_entrance_without_exact_centering(self):
        off_center = (0.7, ENTRY[1], 0.3)
        for already_there in (False, True):
            with self.subTest(already_there=already_there):
                world = ResumeWorld()
                ex, state = world.return_and_restock()
                if already_there:
                    world.st["pos"] = list(off_center)
                status = state.refresh_status(world, max_age_s=0)
                move_to = world.move_to

                def move(*args, pos, **kwargs):
                    if tuple(pos) == ENTRY:
                        world.st["pos"] = list(off_center)
                        return {"pos": list(off_center), "dist": 0.28}
                    return move_to(*args, pos=pos, **kwargs)

                with patch.object(world, "move_to", side_effect=move):
                    steps = drive(resume_iron_mine_trail(
                        ex, state, status, excluded=(), flooded_chunks=(), exhausted_shafts=(),
                    ), ex)

                moves = [tuple(s["pos"]) for s in steps if s["op"] == "move_to"]
                self.assertEqual(ENTRY in moves, not already_there)
                self.assertEqual(moves[-1], TAIL)
                self.assertEqual(tuple(state.pos), TAIL)

    def test_prospect_continues_from_walked_branch_instead_of_climbing_to_main_entrance(self):
        main = [(x, 40 - x, 0) for x in range(15)]
        branch = main[:6] + [(5, 35 - z, z) for z in range(1, 8)]
        tail, landing, ore = branch[-1], (6, 27, 7), (6, 28, 8)
        blocks = {(x, y - 1, z): "stone" for x, y, z in main + branch + [landing]}
        blocks.update({(5, 30, 7): "stone", landing: "stone", ore: "iron_ore"})
        world = ProspectingWorld(blocks=blocks, exposed_after={ore: landing}, items={"stone_pickaxe": 2})
        world.st.update(pos=[tail[0] + 0.5, float(tail[1]), tail[2] + 0.5], dimension="overworld")
        ex, state = world.session()
        memo_for(state).set_mine_shaft(main[0], lowest_pos=main[-1], heading=(1, 0), route=main)
        record_mine_trail(state, branch, scope=state.world_scope(), dry_descent=True, surface_entry=True)
        move = world.move_to

        def reject_uphill(*args, pos, **kwargs):
            if block_cell(pos)[1] > tail[1]:
                raise ApiError("path_not_found", "cannot climb back to the primary entrance")
            return move(*args, pos=pos, **kwargs)

        with patch.object(world, "move_to", side_effect=reject_uphill):
            steps = drive(SmeltIron(count=1)._collect(ex, state), ex)

        self.assertEqual([block_cell(step["pos"]) for step in steps if step["op"] == "move_to"], [landing])
        self.assertEqual(state.count("raw_iron"), 1)
        self.assertFalse(shaft_entry_cooling(state, main[0], dimension="overworld"))

    def test_failed_old_shaft_approach_reopens_at_actual_dry_landing(self):
        entry, landing, ore = (5, 64, 0), (3, 63, 0), (3, 63, 2)
        world = ProspectingWorld(blocks={(3, 62, 0): "stone", ore: "iron_ore"},
                                 items={"stone_pickaxe": 2}, exposed_after={ore: landing})
        ex, state = world.session()
        memo = memo_for(state)
        old_shaft = memo.set_mine_shaft(entry, lowest_pos=(6, 63, 0))
        move = world.move_to

        def stop_short(*args, pos, **kwargs):
            if block_cell(pos) == entry:
                world.st["pos"] = [2.5, 64.0, 0.5]
                raise ApiError("path_not_found", "old entrance inaccessible after partial movement")
            return move(*args, pos=pos, **kwargs)

        with patch.object(world, "move_to", side_effect=stop_short):
            steps = drive(SmeltIron(count=1)._prospect(
                ex, state, _session_excluded_for(world, state), in_reach_only=False,
            ), ex)

        self.assertEqual([block_cell(s["pos"]) for s in steps if s["op"] == "move_to"], [entry, landing])
        self.assertEqual(block_cell(state.pos), landing)
        self.assertEqual([tuple(s["pos"]) for s in steps if s["op"] == "dig"], [landing, ore])
        self.assertEqual(state.count("raw_iron"), 1)
        self.assertTrue(shaft_entry_cooling(state, entry, dimension="overworld"))
        self.assertFalse(_iron_route_cooling(state, entry, "overworld"))
        self.assertNotIn((0, 0), _exhausted_shafts_for(world, "overworld"))
        self.assertEqual(memo.get_mine_shaft(), old_shaft)

    def test_failed_old_shaft_approach_does_not_reopen_without_dry_surface_or_budget(self):
        entry = (5, 64, 0)
        for hazard in ("water", "roof", "expired"):
            with self.subTest(hazard=hazard):
                world = ProspectingWorld(blocks={(1, 62, 0): "stone"}, items={"stone_pickaxe": 2})
                ex, state = world.session()
                memo_for(state).set_mine_shaft(entry, lowest_pos=(6, 63, 0))

                def block_entrance(*args, **kwargs):
                    if hazard == "water":
                        world.st["in_water"] = True
                    elif hazard == "roof":
                        world.blocks[(0, 66, 0)] = "stone"
                    raise ApiError("path_not_found", "old entrance inaccessible")

                with (patch.object(world, "move_to", side_effect=block_entrance),
                      patch("mcagent.skills.iron.TRIP_MINING_SECONDS", 0 if hazard == "expired" else 400),
                      self.assertRaises(EnvBlocked) as blocked):
                    drive(SmeltIron(count=1)._prospect(
                        ex, state, _session_excluded_for(world, state), in_reach_only=False,
                    ), ex)

                self.assertEqual(blocked.exception.wake_on, "chunk_moved")
                self.assertTrue(shaft_entry_cooling(state, entry, dimension="overworld"))
                self.assertFalse(any(op == "dig" for op, _ in world.calls))

    def test_distant_surface_approach_aligns_before_following_saved_stairs(self):
        entry, landing = (0, 64, 0), (1, 63, 0)
        for distance, roof in ((4, False), (3, False), (4, True)):
            with self.subTest(distance=distance, roof=roof):
                world = ProspectingWorld(blocks={(-distance, 63, 0): "stone", (1, 62, 0): "stone"})
                del world.blocks[landing]
                world.st["pos"] = [-distance + 0.5, 64.0, 0.5]
                if roof:
                    world.blocks[(-distance, 66, 0)] = "stone"
                ex, state = world.session()
                memo_for(state).set_mine_shaft(entry, lowest_pos=landing, route=[entry, landing])
                move = world.move_to
                requests = []

                def approach(*args, pos, rng, **kwargs):
                    requests.append((block_cell(pos), rng))
                    if block_cell(pos) == entry and rng == 1:
                        pos = [-0.5, 64.0, 0.5]
                    return move(*args, pos=pos, rng=rng, **kwargs)

                with patch.object(world, "move_to", side_effect=approach):
                    drive(navigate_to_shaft(ex, state, target_y=63), ex)

                close_in = [(entry, 1)] if distance > 3 and not roof else []
                self.assertEqual(requests, [*close_in, (entry, 0), (landing, 0)])
                self.assertEqual(block_cell(state.pos), landing)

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

    def test_hostile_at_old_entrance_cools_route_and_skips_it_after_escape(self):
        for checkpoint in (False, True):
            with self.subTest(checkpoint=checkpoint):
                world = ResumeWorld()
                ex, state = self.restart_with_shaft(world, route=TRAIL)
                entry, bottom = block_cell(ENTRY), block_cell(TAIL)
                if not checkpoint:
                    record_mine_trail(state, TRAIL, scope=state.world_scope(),
                                      dry_descent=True, surface_entry=True)
                status = world.status

                def status_with_hostile():
                    observed = status()
                    if block_cell(observed["pos"]) == entry:
                        observed["nearest_hostile"] = {"id": 1, "name": "skeleton", "dist": 6.8}
                    return observed

                def resume():
                    return resume_iron_mine_trail(
                        ex, state, state.refresh_status(world, max_age_s=0),
                        excluded=(), flooded_chunks=(), exhausted_shafts=(), shaft=(entry, bottom),
                    )

                with (patch.object(world, "status", side_effect=status_with_hostile),
                      patch("mcagent.skills.mine_return.monotonic", return_value=100.0)):
                    with self.assertRaisesRegex(Replan, "沿旧铁矿阶梯下井未确认安全落脚"):
                        drive(resume(), ex)
                    self.assertEqual([tuple(p["pos"]) for op, p in world.calls if op == "move_to"], [ENTRY])
                    self.assertFalse(any(op == "dig" for op, _ in world.calls))
                    if not checkpoint:
                        self.assertEqual(MINE_TRAILS[state].trails[-1].resume_after, 130.0)
                    self.assertTrue(shaft_entry_cooling(state, entry, dimension="overworld"))

                    # Safety has moved the bot away; the next dispatch sees safe footing again.
                    world.st["pos"] = list(SURFACE)
                    world.calls.clear()
                    self.assertEqual(drive(resume(), ex), [])
                    self.assertFalse(any(op == "move_to" for op, _ in world.calls))
                    steps = through_first_cut(ex, state)
                    self.assertEqual(tuple(steps[-1]["pos"]), (1, 97, 5))
                    self.assertFalse(any(op == "move_to" and tuple(p["pos"]) in TRAIL for op, p in world.calls))

    def test_descent_preemption_cools_only_void_risk_and_allows_retry_after_expiry(self):
        for checkpoint in (False, True):
            for kind in ("void_risk", "flee"):
                with self.subTest(checkpoint=checkpoint, kind=kind):
                    world = ResumeWorld()
                    if checkpoint:
                        ex, state = self.restart_with_shaft(world, route=TRAIL)
                        shaft = (block_cell(ENTRY), block_cell(TAIL))
                    else:
                        ex, state = world.return_and_restock()
                        shaft = None

                    def resume():
                        status = state.refresh_status(world, max_age_s=0)
                        return resume_iron_mine_trail(
                            ex, state, status, excluded=(), flooded_chunks=(), exhausted_shafts=(), shaft=shaft,
                        )

                    move_to = ex.move_to
                    preemption = Replan(f"动作被安全层抢占: {kind}: 安全中断")

                    def preempt_first_descent(*args, **kwargs):
                        if tuple(kwargs["pos"]) == TRAIL[4]:
                            raise preemption
                        return move_to(*args, **kwargs)

                    with patch("mcagent.skills.mine_return.monotonic", return_value=100.0) as clock:
                        with patch.object(ex, "move_to", side_effect=preempt_first_descent):
                            with self.assertRaises(Replan) as raised:
                                drive(resume(), ex)
                        self.assertIs(raised.exception, preemption)

                        if not checkpoint:
                            trail = MINE_TRAILS[state].trails[-1]
                            self.assertEqual(trail.resume_after, 160.0 if kind == "void_risk" else 0.0)
                        if kind == "void_risk":
                            before = len(ex.acts)
                            for now in (100.0, 150.0):
                                clock.return_value = now
                                self.assertEqual(drive(resume(), ex), [])
                            self.assertEqual(len(ex.acts), before)
                            clock.return_value = 160.0
                        self.assertEqual(drive(resume(), ex)[-1]["op"], "iron_mine_resume")
                        self.assertEqual(tuple(state.pos), TAIL)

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
