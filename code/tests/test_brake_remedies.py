"""C-783 offline regressions: remedy decisions, observed effects, and action backoff."""
from math import floor
import unittest
from unittest.mock import patch

from mcagent.client import ApiError
from mcagent.loop.brake_ledger import record_failure, remedy_for
from mcagent.loop.policy import RulePlanner
from mcagent.runtime import EnvBlocked, Replan
from mcagent.skills.action_cell_backoff import attempt_cell_action, cell_action_blocked
from mcagent.skills.base import failure, rec
from mcagent.skills.brake_remedies import (
    _clear_leaf_cover, _leaf, _observe, _Stance, dig_in_shelter_fallback, leaf_descent,
    place_own_station, reclaim_own_station, secure_footing,
)
from mcagent.skills.diamond_site import _standing
from mcagent.skills.furnace_lease import lease_book_for
from mcagent.skills.mine_exit_steps import StepSearch
from mcagent.skills.registry import make
from mcagent.skills.shelter_site import ShelterTerrainBlocked, _NO_SITE
from mcagent.skills.spawn_shelter import BuildSpawnShelter
from mcagent.skills.survival_food import GatherFood
from mcagent.skills.testing import GridWorld, drive
from mcagent.skills.world_memo import memo_for
from tests.test_loop_soak import RichGridWorld
from tests.test_night_shelter_and_speed import _ShelterGridWorld, _flat_terrain
from tests.test_sprint1_survival_food import FoodWorld


def _drive_result(flow, ex):
    result = []

    def capture():
        result.append((yield from flow))

    drive(capture(), ex)
    return result[0]


class _StationWorld(RichGridWorld):
    """Use existing recipes/drops; add the §4.9 furnace view and §3.3 lit property."""

    passive_dig_drops = frozenset({"crafting_table"})

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.st["dimension"] = "overworld"
        self.output = []
        self.burning = False

    def inventory(self, timeout=10):
        result = super().inventory(timeout=timeout)
        return {**result, "empty_slots": 36 - len(result["items"]), "held": self.st.get("held", {})}

    def equip(self, item, slot="hand", *, stop_on=None):
        receipt = super().equip(item, slot, stop_on=stop_on)
        if slot == "hand":
            self.st["held"] = {"name": item}
        return receipt

    def get_block(self, pos, *, use_cache=True):
        block = super().get_block(pos)
        if block["name"] == "furnace":
            block["properties"] = {"lit": self.burning}
        return block

    def window_view(self, target, *, stop_on=None):
        pos = tuple(target["pos"])
        self.calls.append(("window_view", {"pos": pos}))
        if self.blocks.get(pos) != "furnace":
            raise ApiError("no_window", "no furnace at target")
        return {"window": "furnace", "target": "furnace",
                "sections": {"input": [], "fuel": [], "output": self.output.copy()},
                "info": {"burning": self.burning}}

    def dig(self, pos, collect=True, *, tool=None, stop_on=None):
        if self.blocks.get(tuple(pos)) == "furnace":
            tool = tool or self.st.get("held", {}).get("name", "")
            collect = collect and tool.endswith("_pickaxe")
        return super().dig(pos, collect=collect, stop_on=stop_on)


class _CanopyWorld(GridWorld):
    """Expose real post-dig status: fall straight down only after removing the standing leaf."""

    def __init__(self, *, properties=None, **kwargs):
        super().__init__(**kwargs)
        self.st["dimension"] = "overworld"
        self.landings = []
        self.properties = properties or {}

    def get_block(self, pos):
        block = super().get_block(pos)
        if (properties := self.properties.get(tuple(pos))) is not None:
            block["properties"] = properties
        return block

    def dig(self, pos, collect=True, *, tool=None, stop_on=None):
        pos = tuple(pos)
        x, y, z = map(floor, self.st["pos"])
        receipt = super().dig(pos, collect=collect, stop_on=stop_on)
        self.calls[-1][1]["tool"] = tool
        self.properties.pop(pos, None)
        if pos == (x, y - 1, z) and receipt["dug"].endswith("_leaves"):
            bottom = max(by for bx, by, bz in self.blocks if (bx, bz) == (x, z) and by < y - 1)
            self.st["pos"][1] = float(bottom + 1)
            self.landings.append(bottom + 1)
        return receipt


class StationRemedyTests(unittest.TestCase):
    def test_table_from_stock_or_planks_is_used_and_collected(self):
        for has_table in (True, False):
            with self.subTest(has_table=has_table):
                items = {"stick": 2, "oak_planks": 3 if has_table else 7}
                if has_table:
                    items["crafting_table"] = 1
                world = _StationWorld(blocks=_flat_terrain(radius=2), items=items)
                ex, state = world.session()
                memo = memo_for(state)

                pos = _drive_result(place_own_station(ex, state, "crafting_table"), ex)
                self.assertIsNotNone(pos)
                self.assertEqual(world.blocks.get(tuple(pos)), "crafting_table")
                self.assertIn(pos, memo.stations("crafting_table"))
                prep = [op for op, _ in world.calls if op in ("craft", "place")]
                self.assertEqual(prep, ["place"] if has_table else ["craft", "place"])

                def use_table():
                    yield rec("craft", ex.craft("wooden_pickaxe"))

                drive(use_table(), ex)
                self.assertEqual(world.items["wooden_pickaxe"], 1)
                self.assertTrue(_drive_result(reclaim_own_station(ex, state, "crafting_table", pos), ex))
                self.assertNotIn(tuple(pos), world.blocks)
                self.assertEqual(world.items["crafting_table"], 1)
                self.assertNotIn(pos, memo.stations("crafting_table"))

    def test_regular_station_memo_does_not_grant_ownership(self):
        cell = (1, 64, 0)
        for scope in ("field", "camp"):
            with self.subTest(scope=scope):
                world = _StationWorld(blocks={**_flat_terrain(radius=2), cell: "crafting_table"})
                ex, state = world.session()
                memo_for(state).record_station("crafting_table", cell, scope=scope)
                self.assertFalse(_drive_result(reclaim_own_station(ex, state, "crafting_table", cell), ex))
                self.assertEqual(world.blocks[cell], "crafting_table")
                self.assertNotIn("dig", ex.acts)

    def test_furnace_reclaim_needs_empty_unlit_window_and_pick(self):
        for reason in ("output", "burning", "no_pick"):
            with self.subTest(reason=reason):
                items = {"furnace": 1}
                if reason != "no_pick":
                    items["stone_pickaxe"] = 1
                world = _StationWorld(blocks=_flat_terrain(radius=2), items=items)
                ex, state = world.session()
                pos = _drive_result(place_own_station(ex, state, "furnace"), ex)
                self.assertIsNotNone(pos)
                world.output = [{"name": "copper_ingot", "count": 1}] if reason == "output" else []
                world.burning = reason == "burning"
                world.invalidate_block_cache(pos)

                self.assertFalse(_drive_result(reclaim_own_station(ex, state, "furnace", pos), ex))
                self.assertEqual(world.blocks[tuple(pos)], "furnace")
                self.assertIn(pos, memo_for(state).stations("furnace"))
                self.assertNotIn("dig", ex.acts)
                if reason == "output":
                    self.assertIn(("window_view", {"pos": tuple(pos)}), world.calls)

                # Clear the refusing condition without changing the station or its owner.
                world.output.clear()
                world.burning = False
                world.invalidate_block_cache(pos)
                world.items["stone_pickaxe"] = 1
                state.invalidate_inventory()
                self.assertTrue(_drive_result(reclaim_own_station(ex, state, "furnace", pos), ex))
                self.assertEqual(world.items["furnace"], 1)
                self.assertNotIn(tuple(pos), world.blocks)


class FootingAndCanopyRemedyTests(unittest.TestCase):
    def test_leaves_cannot_be_overwritten_walk_to_confirmed_dry_stance(self):
        leaf, safe = (0, 63, 0), (1, 64, 0)
        world = _CanopyWorld(blocks={leaf: "spruce_leaves", (1, 63, 0): "stone"},
                             items={"cobblestone": 1})
        ex, state = world.session()
        self.assertFalse(_standing(ex, (0, 64, 0)))
        self.assertTrue(_drive_result(secure_footing(ex, state), ex))
        self.assertEqual(tuple(map(floor, world.st["pos"])), safe)
        self.assertTrue(_standing(ex, safe))
        self.assertEqual(world.blocks[leaf], "spruce_leaves")
        self.assertIn("move_to", ex.acts)
        self.assertNotIn("place", ex.acts)

    def test_supported_air_can_be_padded_but_not_while_in_water(self):
        foot = (0, 63, 0)
        for in_water in (False, True):
            with self.subTest(in_water=in_water):
                # The collision box still overlaps the neighboring stone at x=1.
                world = _CanopyWorld(pos=(0.8, 64.0, 0.5), items={"cobblestone": 1},
                                     blocks={(0, 62, 0): "stone", (1, 63, 0): "stone"})
                world.st["in_water"] = in_water
                ex, state = world.session()
                self.assertEqual(_drive_result(secure_footing(ex, state), ex), not in_water)
                if in_water:
                    self.assertNotIn("place", ex.acts)
                    self.assertNotIn(foot, world.blocks)
                else:
                    self.assertEqual(world.blocks[foot], "cobblestone")
                    self.assertTrue(_standing(ex, (0, 64, 0)))

    def test_five_layers_descend_one_confirmed_leaf_at_a_time(self):
        blocks = {(0, y, 0): "spruce_leaves" for y in range(64, 69)}
        blocks[(0, 63, 0)] = "stone"
        world = _CanopyWorld(pos=(0.5, 69.0, 0.5), blocks=blocks)
        ex, state = world.session()
        self.assertTrue(_drive_result(leaf_descent(ex, state), ex))
        digs = [(tuple(args["pos"]), args["tool"]) for op, args in world.calls if op == "dig"]
        self.assertEqual(digs, [((0, y, 0), "hand") for y in range(68, 63, -1)])
        self.assertEqual(world.landings, [68, 67, 66, 65, 64])
        self.assertTrue(_standing(ex, (0, 64, 0)))

    def test_deep_air_needs_a_legal_pad_before_cutting_the_leaf(self):
        leaf, pad = (0, 68, 0), (0, 67, 0)
        for can_pad in (False, True):
            with self.subTest(can_pad=can_pad):
                blocks = {leaf: "spruce_leaves", (0, 68, 1): "spruce_leaves",
                          (0, 62, 0): "stone", (0, 67, -1): "stone"}
                if can_pad:
                    # The cardinal tread still occludes the pad. The diagonal perch
                    # can see its east face through the open (1, *, 0) column.
                    blocks[(1, 68, 1)] = "spruce_leaves"
                world = _CanopyWorld(pos=(0.5, 69.0, 0.5), blocks=blocks, items={"cobblestone": 1})
                ex, state = world.session()
                self.assertEqual(_drive_result(leaf_descent(ex, state), ex), can_pad)
                edits = [(op, tuple(args["pos"])) for op, args in world.calls if op in ("place", "dig")]
                if can_pad:
                    self.assertEqual(edits, [("place", pad), ("dig", leaf)])
                    self.assertEqual(world.landings, [68])
                    self.assertTrue(_standing(ex, (0, 68, 0)))
                else:
                    self.assertEqual(edits, [])
                    self.assertEqual(world.blocks[leaf], "spruce_leaves")

    def test_blocked_canopy_cuts_standing_leaf_with_four_air_cells_below(self):
        leaf, floor_cell = (0, 70, 0), (0, 65, 0)
        snow = (0, 72, 1)
        blocks = {leaf: "spruce_leaves", floor_cell: "stone", (-1, 71, 0): "cobblestone",
                  (-1, 72, 0): "furnace", (0, 71, 1): "crafting_table", snow: "snow"}
        world = _CanopyWorld(pos=(0.5, 71.0, 0.5), blocks=blocks, items={"cobblestone": 1},
                             properties={snow: {"layers": 1}})
        world.st["health"] = 17.9
        ex, state = world.session()
        state.drain(world)
        dig = world.dig

        def dig_and_report_fall(*args, **kwargs):
            receipt = dig(*args, **kwargs)
            if world.landings:
                world.st["health"] = 15.9
                event = {"seq": 1, "type": "hurt", "source": "fall", "damage": 2, "health": 15.9}
                with patch.object(world, "events", return_value={"events": [event], "last_seq": 1}):
                    state.drain(world)
            return receipt

        with patch.object(world, "dig", side_effect=dig_and_report_fall):
            drive(make("remedy_condition", {"condition": "leaves"}), ex, state)
        self.assertEqual([(op, tuple(args["pos"])) for op, args in world.calls], [("dig", leaf)])
        self.assertEqual(world.landings, [66])
        self.assertTrue(_standing(ex, (0, 66, 0)))

    def test_last_resort_waits_for_fall_when_dig_receipt_arrives_first(self):
        pos = (0.5, 71.0, 0.5)
        world = _CanopyWorld(pos=pos, blocks={(0, 70, 0): "spruce_leaves", (0, 65, 0): "stone"})
        ex, state = world.session()
        status = world.status
        stale_grounded_frame = True

        def status_before_first_fall_tick(*args, **kwargs):
            nonlocal stale_grounded_frame
            st = status(*args, **kwargs)
            if world.landings and stale_grounded_frame:
                stale_grounded_frame = False
                st["pos"] = list(pos)
            return st

        with patch.object(world, "status", side_effect=status_before_first_fall_tick):
            drive(make("remedy_condition", {"condition": "leaves"}), ex, state)
        self.assertEqual(tuple(state.pos), (0.5, 66.0, 0.5))
        self.assertEqual(ex.acts, ["dig"])

    def test_last_resort_drop_rejects_low_health_deeper_floor_and_wet_column(self):
        leaf = (0, 70, 0)
        for health, floor_y, extra, properties in (
            (9.9, 65, {}, {}),
            (20, 64, {}, {}),
            (20, 65, {(0, 67, 0): "water"}, {}),
            (20, 65, {}, {(0, 65, 0): {"waterlogged": True}}),
        ):
            with self.subTest(health=health, floor_y=floor_y, extra=extra, properties=properties):
                world = _CanopyWorld(pos=(0.5, 71.0, 0.5), properties=properties,
                                     blocks={leaf: "spruce_leaves", (0, floor_y, 0): "stone", **extra})
                world.st["health"] = health
                ex, state = world.session()
                self.assertFalse(_drive_result(leaf_descent(ex, state), ex))
                self.assertEqual(world.blocks[leaf], "spruce_leaves")
                self.assertEqual(ex.acts, [])

    def test_leaf_descent_uses_adjacent_solid_step_only_with_jump_clearance(self):
        here, leaf, perch = (0, 71, 0), (0, 70, 0), (1, 72, 0)
        for obstruction in (None, perch, (1, 73, 0), (0, 73, 0)):
            with self.subTest(obstruction=obstruction):
                blocks = {leaf: "spruce_leaves", (0, 64, 0): "stone", (1, 71, 0): "cobblestone"}
                if obstruction is not None:
                    blocks[obstruction] = "furnace"
                world = _CanopyWorld(pos=(0.5, 71.0, 0.5), blocks=blocks)
                ex, state = world.session()
                clear = obstruction is None
                self.assertEqual(_drive_result(leaf_descent(ex, state), ex), clear)
                self.assertEqual(tuple(map(floor, world.st["pos"])), perch if clear else here)
                self.assertEqual(ex.acts, ["move_to"] if clear else [])
                self.assertEqual(world.blocks[leaf], "spruce_leaves")

    def test_snowy_canopy_clears_feet_and_uses_snowy_perches_to_place_pad(self):
        here, leaf, pad = (0, 69, 0), (0, 68, 0), (0, 67, 0)
        perch = (1, 69, 1)
        snow = (here, (0, 69, 1), perch)
        blocks = {leaf: "spruce_leaves", (0, 68, 1): "spruce_leaves", (1, 68, 1): "spruce_leaves",
                  (0, 62, 0): "stone", (0, 67, -1): "stone", **dict.fromkeys(snow, "snow")}
        world = _CanopyWorld(pos=(0.5, 69.0, 0.5), blocks=blocks, items={"cobblestone": 1},
                             properties={p: {"layers": 1} for p in snow})
        ex, state = world.session()
        drive(make("remedy_condition", {"condition": "leaves"}), ex, state)
        edits = [(op, tuple(args["pos"])) for op, args in world.calls if op in ("place", "dig")]
        self.assertEqual(edits, [("dig", here), ("dig", perch), ("place", pad), ("dig", leaf)])
        self.assertEqual(world.blocks[(0, 69, 1)], "snow")  # The transit tread did not obstruct the pad.
        self.assertEqual(world.landings, [68])
        self.assertEqual(world.blocks[pad], "cobblestone")
        self.assertTrue(_standing(ex, (0, 68, 0)))

    def test_unconfirmed_snow_clear_returns_none_and_backs_off_the_cell(self):
        here = (0, 69, 0)
        world = _CanopyWorld(pos=(0.5, 69.0, 0.5),
                             blocks={here: "snow", (0, 68, 0): "spruce_leaves"},
                             properties={here: {"layers": 1}})
        ex, state = world.session()
        stance = _Stance(ex, state)
        with (patch.object(world, "dig", side_effect=ApiError("dig_unconfirmed")) as dig,
              patch("mcagent.skills.action_cell_backoff.monotonic", return_value=10.0)):
            for blocked in (False, False, True):
                self.assertIsNone(_drive_result(_clear_leaf_cover(
                    ex, state, stance, stance.fresh(), here, _observe(ex), is_canopy=_leaf), ex))
                self.assertEqual(cell_action_blocked(state, "dig", here), blocked)
            self.assertIsNone(_drive_result(_clear_leaf_cover(
                ex, state, stance, stance.fresh(), here, _observe(ex), is_canopy=_leaf), ex))
            self.assertEqual(dig.call_count, 3)
        self.assertEqual(world.blocks[here], "snow")

    def test_descend_canopy_takes_dry_step_when_snow_clear_is_unconfirmed(self):
        here, leaf, exit_cell = (0, 69, 0), (0, 68, 0), (1, 70, 0)
        world = _CanopyWorld(pos=(0.5, 69.0, 0.5),
                             blocks={here: "snow", leaf: "spruce_leaves", (-1, 69, 0): "spruce_leaves",
                                     (1, 69, 0): "stone"},
                             properties={here: {"layers": 1}})
        ex, state = world.session()
        with patch.object(world, "dig", side_effect=ApiError("dig_unconfirmed")):
            steps = drive(make("descend_canopy", {}), ex, state)
        self.assertEqual([(step["op"], step.get("error_code")) for step in steps],
                         [("dig", "dig_unconfirmed"), ("move_to", None)])
        self.assertEqual(tuple(map(floor, world.st["pos"])), exit_cell)
        self.assertEqual(world.blocks[leaf], "spruce_leaves")

    def test_without_pad_support_walk_to_neighbor_with_short_drop_to_ground(self):
        here, neighbor = (0, 69, 0), (0, 69, 1)
        blocks = {here: "short_grass", (0, 68, 0): "spruce_leaves", (0, 62, 0): "stone",
                  neighbor: "snow", (0, 68, 1): "spruce_leaves", (0, 65, 1): "spruce_leaves",
                  (0, 63, 1): "stone"}
        world = _CanopyWorld(pos=(0.5, 69.0, 0.5), blocks=blocks, properties={neighbor: {"layers": 1}})
        ex, state = world.session()
        self.assertTrue(_drive_result(leaf_descent(ex, state), ex))
        self.assertEqual(world.landings, [66, 64])
        self.assertEqual(tuple(map(floor, world.st["pos"])), (0, 64, 1))
        self.assertEqual(world.blocks[(0, 68, 0)], "spruce_leaves")
        self.assertNotIn(neighbor, world.blocks)
        self.assertNotIn("place", ex.acts)

    def test_rejects_deep_unknown_or_wet_cover_and_blocked_headroom(self):
        for props, ceiling in (({"layers": 5}, False), ({}, False),
                               ({"layers": 1, "waterlogged": True}, False), ({"layers": 1}, True)):
            for at_origin in (True, False):
                with self.subTest(properties=props, ceiling=ceiling, at_origin=at_origin):
                    z = 0 if at_origin else 1
                    covered = (0, 69, z)
                    blocks = {(0, 68, 0): "spruce_leaves", (0, 62, 0): "stone",
                              (0, 68, z): "spruce_leaves", (0, 66, z): "stone", covered: "snow"}
                    if ceiling:
                        blocks[(0, 70, z)] = "stone"
                    world = _CanopyWorld(pos=(0.5, 69.0, 0.5), blocks=blocks, properties={covered: props})
                    ex, state = world.session()
                    self.assertFalse(_drive_result(leaf_descent(ex, state), ex))
                    self.assertEqual(ex.acts, [])


class DispatchRemedyTests(unittest.TestCase):
    def test_classifies_observed_remedy_reasons_but_not_unrelated_failure(self):
        cases = (
            ("return_to_surface", "返表落点不稳：未确认干燥承重脚格", None, "footing"),
            ("descend_canopy", "没有可确认的树冠脱困短阶或安全落点", None, "leaves"),
            ("smelt_copper", "缺少可验证工位", {"missing_predicate": "station_ready:crafting_table"}, "crafting_table"),
            ("smelt_copper", "附近没有可达空炉", None, "furnace"),
            ("smelt_iron", "背包缺熔炉，附近及台账没有可用的熔炉",
             {"missing_predicate": "station_ready:furnace"}, "furnace"),
        )
        for skill, reason, error, condition in cases:
            with self.subTest(condition=condition):
                self.assertEqual(remedy_for(skill, reason, error), ("remedy_condition", {"condition": condition}))
        self.assertIsNone(remedy_for("build_spawn_shelter", "背包已满", ApiError("inventory_full")))

    def test_unreachable_food_lease_reports_reachability_not_missing_furnace(self):
        high = (34, 76, 0)
        world = FoodWorld(blocks={high: "furnace"})
        ex, state = world.session()
        lease_book_for(state).register_lease(high, input_item="beef", count=2, ready_at=0,
                                             consumer="gather_food")
        with patch.object(world, "move_to", side_effect=ApiError("stalled", "stalled_early")):
            with self.assertRaisesRegex(EnvBlocked, "无法到达交互距离") as blocked:
                drive(GatherFood(cook=True, hunt=False), ex, state)
        self.assertEqual(blocked.exception.missing_predicate, "leased_furnace_reachable")
        self.assertEqual(blocked.exception.wake_on, "food_lease_ready")

    def test_food_furnace_distance_error_skips_empty_furnace_remedy(self):
        reason = "熟食熔炉 (1,2,3) 无法到达交互距离"
        self.assertIsNone(remedy_for("gather_food", reason, {"missing_predicate": "station_ready:furnace"}))

    def test_second_lease_approach_failure_does_not_queue_a_remedy(self):
        cases = (
            ("熔炉 [1, 2, 3] 未到达交互距离", "station_ready:furnace"),
            ("租约炉 [1, 2, 3] 接近格仍在退避", "station_ready:furnace"),
            ("接近租约炉的落点不稳", "leased_furnace_reachable"),
        )
        for reason, predicate in cases:
            with self.subTest(reason=reason, predicate=predicate):
                _, state = GridWorld().session()
                error = EnvBlocked(reason, missing_predicate=predicate, searched_volume="租约炉接近路线",
                                   wake_on="cooldown", retry_after_s=30)
                for now in (10.0, 40.0):
                    self.assertIsNone(record_failure(
                        state, "smelt_iron", "env_blocked", "env_blocked", reason, error, now=now,
                        args={"collect_only": True},
                    ))

    def test_second_failure_dispatches_the_internal_remedy_with_live_gate(self):
        world = _StationWorld(blocks=_flat_terrain(radius=2), items={"crafting_table": 1})
        ex, state = world.session()
        planner = RulePlanner(ledger=(), min_verified="live", clock=lambda: 10.0)
        reason = "附近缺少可用工作台"
        error = EnvBlocked(reason, missing_predicate="station_ready:crafting_table",
                           searched_volume="近场", wake_on="cell_or_inventory_changed")
        for _ in range(2):
            record_failure(state, "smelt_copper", "env_blocked", "env_blocked", reason, error, now=10.0)
        drive(planner.choose(state).skill, ex, state)
        self.assertEqual(world.items.get("crafting_table", 0), 0)
        self.assertEqual(len(memo_for(state).stations("crafting_table")), 1)

    def test_build_with_no_flat_site_seals_pit_and_hands_off_before_dawn(self):
        blocks = _flat_terrain()
        blocks.update({(x, y, z): "dirt" for x in (1, 2, 3) for y in (64, 65, 66) for z in (-1, 0, 1)})
        pause_reason = "本夜已安全挖洞避险，暂缓建造出生点避难所"
        for miss in (
            ShelterTerrainBlocked((0, 64, 0)),
            EnvBlocked(_NO_SITE, missing_predicate="shelter_flat_site", searched_volume="出生点外缘",
                       wake_on="chunk_moved"),
        ):
            with (self.subTest(miss=type(miss).__name__),
                  patch("mcagent.skills.spawn_shelter.monotonic", return_value=1000.0) as clock):
                world = _ShelterGridWorld(
                    blocks=blocks, tod_seq=[18000],
                    items={"cobblestone": 64, "stone_pickaxe": 1, "raw_iron": 3, "furnace": 1, "coal": 1},
                )
                world.st["server"] = "original"
                ex, state = world.session()
                memo_for(state).set_spawn((20, 64, 20))
                with (patch("mcagent.skills.spawn_shelter.select_shelter_site", side_effect=miss),
                      patch("mcagent.loop.starter_skills.PROTECTED_ZONES", []),
                      patch("mcagent.skills.night_shelter.NightShelter._wait_inside",
                            side_effect=AssertionError("封口后不应等待天亮"))):
                    with self.assertRaisesRegex(Replan, "多个避难所地基不可达或无法试放") as failed:
                        drive(BuildSpawnShelter(), ex, state)
                self.assertNotIsInstance(failed.exception, EnvBlocked)
                self.assertEqual([args["pos"] for op, args in world.calls if op == "dig"],
                                 [[0, 63, 0], [0, 62, 0], [0, 61, 0]])
                self.assertTrue(state.is_in_sealed_shelter())
                self.assertEqual(tuple(state.get_sealed_shelter()["cap"]), (0, 63, 0))
                self.assertNotEqual(world.blocks[(0, 63, 0)], "air")
                self.assertIsNone(memo_for(state).get_camp(dimension="overworld"))
                self.assertEqual(BuildSpawnShelter.blocked(state), pause_reason)
                decision = RulePlanner(ledger=(), min_verified="live").choose(state)
                self.assertEqual(getattr(decision.skill, "name", None), "smelt_shelter_iron", decision.reason)
                # The local 60s pause has expired and the bot left its search area.
                clock.return_value += 121.0
                world.st["pos"] = [32.5, 64, 0.5]
                state.set_status(world.status())
                self.assertFalse(BuildSpawnShelter().can_start(state))
                with patch("mcagent.skills.spawn_shelter.select_shelter_site",
                           side_effect=AssertionError("same-night rescan")):
                    with self.assertRaisesRegex(Replan, pause_reason):
                        drive(BuildSpawnShelter(), ex, state)
                state.set_status({**world.status(), "server": "other"})
                self.assertTrue(BuildSpawnShelter().can_start(state))
                world.set_dawn(23600)
                state.set_status(world.status())
                self.assertTrue(BuildSpawnShelter().can_start(state))

    def test_pit_fallback_does_not_dig_in_daylight(self):
        world = _ShelterGridWorld(blocks=_flat_terrain(), items={"dirt": 4}, tod_seq=[6000])
        ex, state = world.session()
        self.assertFalse(_drive_result(dig_in_shelter_fallback(ex, state), ex))
        self.assertEqual(ex.acts, [])


class CellActionBackoffTests(unittest.TestCase):
    def test_three_assertions_block_only_that_action_and_pad_until_expiry(self):
        east, west = (1, 64, 0), (-1, 64, 0)
        origin = (0, 64, 0)
        world = GridWorld(blocks={(0, 63, 0): "stone", (1, 63, 0): "stone", (-1, 63, 0): "stone"})
        ex, state = world.session()
        search = StepSearch(ex, known=set(), walked=set(), failed={}, reserved=set(), pad_count=1, state=state)
        calls = []
        error = ApiError("ERR_ASSERTION", "invalid operation")

        def fail():
            calls.append(east)
            raise error

        with patch("mcagent.skills.action_cell_backoff.monotonic", return_value=10.0) as clock:
            self.assertEqual({step.pad for step in search.new_stairs(origin, {})}, {east, west})
            for _ in range(3):
                self.assertFalse(cell_action_blocked(state, "place", east))
                with self.assertRaises(ApiError) as raised:
                    attempt_cell_action(state, "place", list(east), fail)
                self.assertIs(raised.exception, error)
            self.assertTrue(cell_action_blocked(state, "place", east))
            with self.assertRaises(Replan) as raised:
                attempt_cell_action(state, "place", east, fail)
            self.assertEqual(failure(raised.exception)[0], "unreachable_recent")
            self.assertEqual(calls, [east] * 3)
            self.assertEqual({step.pad for step in search.new_stairs(origin, {})}, {west})
            self.assertFalse(cell_action_blocked(state, "dig", east))
            clock.return_value = 309.99
            self.assertTrue(cell_action_blocked(state, "place", east))
            clock.return_value = 310.0
            self.assertFalse(cell_action_blocked(state, "place", east))
            self.assertEqual({step.pad for step in search.new_stairs(origin, {})}, {east, west})
            self.assertEqual(attempt_cell_action(state, "place", east, lambda: {"placed": "dirt"}), {"placed": "dirt"})

    def test_success_and_changed_error_reset_streak_and_replan_is_preserved(self):
        _, state = GridWorld().session()
        cell = (1, 64, 0)
        first = ApiError("path_not_found", "no route")
        changed = Replan("target is occupied")
        changed.__cause__ = ApiError("target_solid")

        def fail(error):
            def call():
                raise error

            with self.assertRaises(type(error)) as raised:
                attempt_cell_action(state, "move_to", cell, call)
            self.assertIs(raised.exception, error)

        with patch("mcagent.skills.action_cell_backoff.monotonic", return_value=10.0):
            fail(first)
            fail(first)
            fail(changed)
            fail(changed)
            self.assertFalse(cell_action_blocked(state, "move_to", cell))
            attempt_cell_action(state, "move_to", cell, lambda: {"pos": list(cell)})
            fail(changed)
            fail(changed)
            self.assertFalse(cell_action_blocked(state, "move_to", cell))
            fail(changed)
            self.assertTrue(cell_action_blocked(state, "move_to", cell))
