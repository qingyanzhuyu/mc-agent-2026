"""Exercise nighttime iron routes through terrain, placement and furnace windows."""
import unittest
from itertools import product
from unittest.mock import patch

from mcagent.client import ApiError
from mcagent.runtime import EnvBlocked, Replan
from mcagent.skills.base import _COOLDOWN
from mcagent.skills.furnace_lease import lease_book_for
from mcagent.skills.iron import SmeltIron
from mcagent.skills.mine_return import record_mine_trail
from mcagent.skills.shelter_work import SmeltShelterIron
from mcagent.skills.testing import drive
from mcagent.skills.workstations import TempStationUnavailable
from mcagent.skills.world_memo import memo_for
from tests.test_iron import IronWorld, view


_MINE_FEET = (0.5, 28, 0.5)


class NightIronExecutionTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(_COOLDOWN, clear=True))

    def session(self, *, items, blocks=None, covered=False, views=None):
        blocks = dict(blocks or {})
        if covered:
            blocks.update({(0, 27, 0): "stone", (0, 30, 0): "stone"})
        world = IronWorld(items=items, blocks=blocks, views=views)
        world.st.update(dimension="overworld", is_day=False, time_of_day=15000)
        if covered:
            world.st.update(pos=list(_MINE_FEET), health=12)
        ex, state = world.session()
        if covered:
            record_mine_trail(state, [(0.5, 30, 2.5), (0.5, 29, 1.5), _MINE_FEET],
                              scope=state.world_scope())
        skill = SmeltIron(count=1 if covered else 12)
        skill.night_furnace = True
        skill.covered_mining = covered
        return world, ex, state, skill

    def test_stale_or_occluded_local_furnace_never_routes_to_remote_furnace(self):
        local, remote = (2, 64, 0), (8, 64, 0)
        for name in ("air", "furnace"):
            with self.subTest(local=name):
                world, ex, state, skill = self.session(
                    items={"raw_iron": 1, "coal": 1, "stone_pickaxe": 1},
                    blocks={local: name, remote: "furnace", (1, 64, 0): "stone", (1, 65, 0): "stone"},
                )
                memo = memo_for(state)
                memo.record_station("furnace", local)
                memo.record_station("furnace", remote)
                with self.assertRaises(EnvBlocked) as miss:
                    drive(skill, ex, state)
                self.assertEqual(miss.exception.missing_predicate, "station_ready:furnace")
                self.assertEqual(miss.exception.wake_on, "cell_or_inventory_changed")
                self.assertIn(remote, memo.stations("furnace"))
                self.assertEqual(local in memo.stations("furnace"), name == "furnace")
                self.assertEqual(state.count("raw_iron"), 1)
                self.assertEqual(ex.acts, [])
                self.assertFalse(any(op == "find_blocks" for op, _ in world.calls))

    def test_held_furnace_is_used_and_reclaimed_in_place(self):
        world, ex, state, skill = self.session(
            items={"furnace": 1, "raw_iron": 3, "coal": 1, "iron_pickaxe": 1},
            views=[view(), view(output=3), view()],
        )
        steps = drive(skill, ex, state)
        cell = tuple(next(s["pos"] for s in steps if s["op"] == "place"))
        self.assertEqual(world.get_block(cell)["name"], "air")
        self.assertEqual(state.count("furnace"), 1)
        self.assertEqual(state.count("iron_ingot"), 3)
        self.assertEqual(state.count("raw_iron"), 0)
        self.assertNotIn(cell, memo_for(state).stations("furnace"))
        self.assertNotIn("move_to", ex.acts)
        self.assertEqual(ex.acts[0], "place")
        self.assertEqual(
            [(req["target"]["pos"], op) for name, req in world.calls if name == "window_act"
             for op in req["ops"] if op.get("to") == "input"],
            [(list(cell), {"op": "put", "item": "raw_iron", "count": 3, "to": "input"})],
        )

    def test_night_safety_change_after_cleanup_view_prevents_dig(self):
        world, ex, state, skill = self.session(
            items={"furnace": 1, "raw_iron": 1, "coal": 1, "iron_pickaxe": 1},
            views=[view(), view(output=1), view()],
        )
        flow = skill.run(ex, state)
        for step in flow:
            if step["op"] == "window_view" and state.count("iron_ingot") == 1:
                break
        else:
            self.fail("temporary furnace did not reach cleanup")
        state.set_safety_intent({"severity": "urgent"})
        with self.assertRaises(Replan):
            drive(flow, ex)
        self.assertNotIn("dig", ex.acts)
        self.assertEqual(world.get_block(step["target"]["pos"])["name"], "furnace")

    def test_displacement_after_placement_does_not_open_or_load_furnace(self):
        world, ex, state, skill = self.session(items={"furnace": 1, "raw_iron": 1, "coal": 1})
        place = world.place

        def place_then_displace(item, pos=None, *, stop_on=None):
            result = place(item, pos, stop_on=stop_on)
            world.st["pos"] = [6.5, 64.0, 0.5]
            return result

        world.place = place_then_displace
        with self.assertRaises(Replan):
            drive(skill, ex, state)
        self.assertEqual(ex.acts, ["place"])
        self.assertEqual(state.count("raw_iron"), 1)

    def test_covered_mines_and_loads_real_raw_iron_without_following_due_lease(self):
        ore, local, remote = (1, 29, 0), (0, 28, -1), (8, 28, 0)
        blocks = {ore: "iron_ore", local: "furnace", remote: "furnace", (0, 27, -1): "stone"}
        blocks.update(dict.fromkeys(((1, 28, 0), (1, 30, 0), (2, 29, 0), (1, 29, 1), (1, 29, -1)), "stone"))
        world, ex, state, skill = self.session(
            items={"stone_pickaxe": 1, "coal": 1}, blocks=blocks, covered=True,
            views=[view(), view(output=1), view()],
        )
        memo_for(state).record_station("furnace", local)
        book = lease_book_for(state)
        lease = book.register_lease(remote, input_item="raw_iron", count=1, consumer="smelt_iron", ready_at=0)
        drive(skill, ex, state)
        self.assertEqual([req["pos"] for op, req in world.calls if op == "dig"], [list(ore)])
        self.assertEqual({tuple(req["target"]["pos"]) for op, req in world.calls if op == "window_act"}, {local})
        self.assertIs(book.get_lease(remote), lease)
        self.assertEqual(state.count("iron_ingot"), 1)
        self.assertEqual(tuple(state.pos), _MINE_FEET)
        self.assertNotIn("move_to", ex.acts)

    def test_covered_held_furnace_uses_a_single_enclosed_recess_and_reclaims(self):
        cell = (1, 29, 0)
        blocks = dict.fromkeys(product(range(-4, 5), range(25, 34), range(-4, 5)), "bedrock")
        blocks.update({cell: "stone", (0, 28, 0): "air", (0, 29, 0): "air"})
        world, ex, state, skill = self.session(
            items={"raw_iron": 1, "coal": 1, "furnace": 1, "stone_pickaxe": 1}, covered=True,
            blocks=blocks, views=[view(), view(output=1), view()],
        )
        drive(skill, ex, state)
        self.assertEqual([(req["pos"], req["collect"]) for op, req in world.calls if op == "dig"],
                         [(list(cell), False), (list(cell), True)])
        self.assertEqual(world.get_block(cell)["name"], "air")
        self.assertEqual(state.count("furnace"), 1)
        self.assertEqual(state.count("iron_ingot"), 1)
        self.assertNotIn("move_to", ex.acts)

    def test_covered_furnace_does_not_open_wall_onto_unverified_air(self):
        walls = dict.fromkeys(((x, y, z) for x, z in ((1, 0), (-1, 0), (0, 1), (0, -1))
                               for y in (27, 28, 29)), "stone")
        world, ex, state, skill = self.session(
            items={"raw_iron": 1, "coal": 1, "furnace": 1, "stone_pickaxe": 1}, covered=True,
            blocks=walls,
        )
        with self.assertRaises(TempStationUnavailable):
            drive(skill, ex, state)
        self.assertEqual(ex.acts, [])
        self.assertEqual({p: world.blocks[p] for p in walls}, walls)

    def test_covered_fuel_shortage_does_not_dig_coal_or_detour_to_wood(self):
        world, ex, state, skill = self.session(
            items={"raw_iron": 1, "furnace": 1, "stone_pickaxe": 1}, covered=True,
            blocks={(1, 28, 0): "oak_log", (-1, 29, 0): "coal_ore"},
        )
        with self.assertRaisesRegex(Replan, "燃料不足"):
            drive(skill, ex, state)
        self.assertEqual(state.count("raw_iron"), 1)
        self.assertEqual(ex.acts, [])
        self.assertFalse(any(op == "find_blocks" for op, _ in world.calls))

    def test_standalone_collect_only_still_collects_due_night_lease(self):
        cell = (1, 64, 0)
        world, ex, state, _ = self.session(items={}, blocks={cell: "furnace"}, views=[view(output=1)])
        book = lease_book_for(state)
        book.register_lease(cell, input_item="raw_iron", count=1, consumer="smelt_iron", ready_at=0)
        drive(SmeltIron(collect_only=True), ex, state)
        self.assertEqual(state.count("iron_ingot"), 1)
        self.assertIsNone(book.get_lease(cell))
        self.assertEqual([op for op, _ in world.calls if op == "window_act"], ["window_act"])

    def test_sealed_cave_iron_uses_foot_level_air_or_single_cut_after_canonical_miss(self):
        canonical, fallback, cap, exit_cell = (1, 65, 0), (-1, 64, 0), (0, 66, 0), (0, 64, 1)
        for material in ("air", "stone"):
            with self.subTest(material=material):
                walls = dict.fromkeys((cap, exit_cell, (0, 65, 1), (0, 64, -1), (0, 65, -1),
                                       (1, 64, 0), (1, 66, 0), (2, 65, 0), (1, 65, -1), (1, 65, 1),
                                       (-1, 65, 0), (-1, 64, -1), (-1, 64, 1)), "stone")
                blocks = {**walls, canonical: "air", fallback: material,
                          (-2, 64, 0): "stone" if material == "stone" else "air"}
                world, ex, state, _ = self.session(
                    items={"raw_iron": 1, "coal": 1, "furnace": 1, "stone_pickaxe": 1},
                    blocks=blocks, views=[view(), view(output=1), view()],
                )
                world.st.update(health=10, food=15)
                state.set_status(world.status())
                state.set_sealed_shelter({
                    "pos": (0, 64, 0), "kind": "dig3_fill1", "dim": "overworld", "cap": cap,
                    "exit_plan": {"seal_cells": (cap,)}, "exit_cells": (exit_cell,),
                    "exit_pick_uses": 2, "station_recess": canonical,
                })
                place, open_window = world.place, world.window_view

                def reject_canonical(item, pos, *, stop_on=None):
                    if tuple(pos) == canonical:
                        raise ApiError("place_failed", "canonical face rejected")
                    return place(item, pos=pos, stop_on=stop_on)

                def check_furnace(target, *, stop_on=None):
                    self.assertEqual(target["pos"], list(fallback))
                    self.assertEqual(world.get_block(fallback)["name"], "furnace")
                    return open_window(target, stop_on=stop_on)

                with (patch.object(world, "get_entities", create=True, return_value={"entities": []}),
                      patch.object(world, "place", side_effect=reject_canonical) as places,
                      patch.object(world, "window_view", side_effect=check_furnace)):
                    drive(SmeltShelterIron(), ex, state)

                self.assertEqual([call.args[1] for call in places.call_args_list],
                                 [list(canonical), list(fallback)])
                self.assertEqual([(req["pos"], req["collect"], req["tool"])
                                  for op, req in world.calls if op == "dig"],
                                 [(list(fallback), False, "stone_pickaxe")] * (material == "stone")
                                 + [(list(fallback), True, "stone_pickaxe")])
                self.assertEqual(state.count("iron_ingot"), 1)
                self.assertEqual(state.count("furnace"), 1)
                self.assertEqual({cell: world.blocks[cell] for cell in walls}, walls)
                self.assertEqual(state.get_sealed_shelter()["exit_cells"], (exit_cell,))
                self.assertNotIn("move_to", ex.acts)
