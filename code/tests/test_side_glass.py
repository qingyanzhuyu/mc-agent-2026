"""One-action drive regressions for the sand-to-glass side-goal supply line."""
from copy import deepcopy
from math import dist
import unittest

from mcagent.runtime import EnvBlocked, Replan
from mcagent.skills.furnace_lease import lease_book_for
from mcagent.skills.registry import get
from mcagent.skills.side_glass import GatherSand, SmeltGlass, glass_inputs_ready, glass_lease_state, sand_stock
from mcagent.skills.testing import GridWorld, drive
from mcagent.skills.world_memo import memo_for


_FURNACE = (1, 64, 0)


class _SupplyWorld(GridWorld):
    def __init__(self, *, blocks=None, items=None, pos=(0.5, 64, 0.5)):
        super().__init__(pos=pos, blocks={(0, 63, 0): "stone", **(blocks or {})}, items=items)
        self.st["dimension"] = "overworld"
        self.slots = {}
        self.properties = {}
        self.lose_drops = False
        self.unconfirmed_output = False

    def get_block(self, pos):
        return {**super().get_block(pos), "properties": self.properties.get(tuple(pos), {})}

    def find_blocks(self, types=None, radius=16, limit=20, *, properties=None, mature=None):
        source = self.st["pos"]
        hits = [(dist(source, pos), pos, name) for pos, name in self.blocks.items()
                if name in (types or ()) and dist(source, pos) <= radius]
        return {"blocks": [{"name": name, "pos": list(pos), "dist": distance}
                           for distance, pos, name in sorted(hits)[:limit]]}

    def dig(self, pos, collect=True, *, tool=None, stop_on=None):
        assert stop_on == ("hurt", "death")
        return super().dig(pos, collect=collect and not self.lose_drops, tool=tool, stop_on=stop_on)

    def sections(self, cell):
        return self.slots.setdefault(cell, {slot: [] for slot in ("input", "fuel", "output")})

    def _view(self, cell):
        assert self.blocks[cell] == "furnace"
        return {"window": "furnace", "sections": deepcopy(self.sections(cell)), "info": {}}

    def window_view(self, target, *, stop_on=None):
        assert stop_on == ("hurt", "death")
        cell = tuple(target["pos"])
        self.calls.append(("window_view", {"pos": cell}))
        return self._view(cell)

    def window_act(self, target, ops, *, stop_on=None):
        assert stop_on == ("hurt", "death")
        cell = tuple(target["pos"])
        self.calls.append(("window_act", {"pos": cell, "ops": ops}))
        op, = ops
        sections = self.sections(cell)
        item, count = op["item"], op["count"]
        if op["op"] == "put":
            dest = op["to"]
            assert not sections[dest] and self.items[item] >= count
            self.items[item] -= count
            sections[dest] = [{"name": item, "count": count}]
        else:
            assert op["op"] == "take" and op["from"] == "output"
            assert sections["output"] == [{"name": item, "count": count}]
            if not self.unconfirmed_output:
                self.items[item] = self.items.get(item, 0) + count
                sections["output"] = []
        return self._view(cell)

    def mature(self, lease):
        sections = self.sections(lease.pos)
        assert sections["input"] == [{"name": lease.input_item, "count": lease.count}]
        sections["input"] = sections["fuel"] = []
        sections["output"] = [{"name": "glass", "count": lease.count}]
        lease.ready_at = lease.started_at

    def dig_targets(self):
        return [tuple(fields["pos"]) for action, fields in self.calls if action == "dig"]

    def furnace_ops(self):
        return [(fields["pos"], fields["ops"][0]) for action, fields in self.calls if action == "window_act"]


class GatherSandTests(unittest.TestCase):
    def test_registered_and_only_complements_existing_sand(self):
        self.assertIs(get("gather_sand"), GatherSand)
        self.assertEqual(GatherSand().args, {"count": 3})
        near, far = (1, 63, 0), (0, 64, 3)
        world = _SupplyWorld(blocks={near: "sand", (1, 62, 0): "sand", (1, 61, 0): "sandstone",
                                     far: "red_sand", (0, 63, 3): "stone"}, items={"red_sand": 2})
        ex, state = world.session()
        drive(GatherSand(), ex, state)
        self.assertEqual(world.dig_targets(), [near])
        self.assertEqual(sand_stock(state), 3)
        self.assertEqual(drive(GatherSand(), ex, state), [])

    def test_rejects_footing_protected_flooded_and_falling_faces(self):
        stable = (-1, 64, 0)
        own, fringe = (0, 63, 0), (1, 63, 0)
        flooded, wet, roof, protected = (0, 64, 2), (2, 64, 1), (-2, 64, -1), (2, 64, -1)
        world = _SupplyWorld(pos=(0.95, 64, 0.5), blocks={
            stable: "red_sand", (-1, 63, 0): "stone",
            own: "sand", fringe: "sand", (0, 62, 0): "stone", (1, 62, 0): "stone",
            flooded: "sand", (0, 63, 2): "stone", (0, 65, 2): "water",
            wet: "sand", (2, 63, 1): "stone", (2, 65, 1): "oak_stairs",
            roof: "sand", (-2, 63, -1): "stone", (-2, 65, -1): "gravel",
            protected: "sand", (2, 63, -1): "stone",
            (0, 64, -2): "sand", (0, 63, -2): "water",
            (-2, 64, 0): "sand", (-2, 63, 0): "stone", (-3, 64, 0): "lava",
        })
        world.properties[(2, 65, 1)] = {"waterlogged": True}
        ex, state = world.session()
        memo_for(state).mark_protected(protected, dimension="overworld")
        drive(GatherSand(), ex, state)
        self.assertEqual(world.dig_targets(), [stable])
        self.assertEqual(sand_stock(state), 1)

    def test_digs_beach_sand_from_dry_ground_with_water_beside_it(self):
        target = (1, 63, 0)
        world = _SupplyWorld(blocks={target: "sand", (1, 62, 0): "stone", (2, 63, 0): "water"})
        ex, state = world.session()

        drive(GatherSand(count=1), ex, state)

        self.assertEqual(ex.acts, ["dig"])
        self.assertEqual(world.dig_targets(), [target])
        self.assertEqual(sand_stock(state), 1)

    def test_sand_seen_at_twelve_blocks_can_be_reached_from_a_dry_stand(self):
        target = (12, 64, 0)
        world = _SupplyWorld(blocks={**{(x, 63, 0): "stone" for x in range(13)}, target: "red_sand"})
        ex, state = world.session()

        drive(GatherSand(count=1), ex, state)

        self.assertEqual(world.dig_targets(), [target])
        self.assertEqual(state.count("red_sand"), 1)

    def test_empty_local_scan_approaches_nearest_shore_and_rescans_from_dry_land(self):
        anchor, target = (19, 64, 0), (20, 64, 0)
        world = _SupplyWorld(blocks={
            **{(x, 63, 0): "stone" for x in range(21)}, anchor: "water", target: "sand",
            (23, 63, 0): "stone",
        })
        ex, state = world.session()
        memo = memo_for(state)
        memo.record_landmark("ocean", (23, 64, 0))
        memo.record_landmark("river", anchor)

        drive(GatherSand(count=1), ex, state)

        self.assertEqual([fields["pos"] for name, fields in world.calls if name == "move_to"],
                         [[18.5, 64, 0.5]])
        self.assertEqual(world.dig_targets(), [target])
        self.assertEqual(sand_stock(state), 1)

    def test_dig_receipt_without_a_pickup_does_not_count_as_stock(self):
        world = _SupplyWorld(blocks={(1, 64, 0): "sand", (1, 63, 0): "stone"})
        world.lose_drops = True
        ex, state = world.session()
        with self.assertRaises(EnvBlocked):
            drive(GatherSand(), ex, state)
        self.assertEqual(world.dig_targets(), [(1, 64, 0)])
        self.assertEqual(sand_stock(state), 0)

    def test_a_wet_start_cannot_authorize_digging(self):
        world = _SupplyWorld(blocks={(1, 64, 0): "sand", (1, 63, 0): "stone"})
        world.st["in_water"] = True
        ex, state = world.session()
        with self.assertRaises(Replan):
            drive(GatherSand(), ex, state)
        self.assertEqual(ex.acts, [])

    def test_distant_sand_requires_a_verified_dry_lane(self):
        target = (5, 64, 0)
        floor = {(x, 63, 0): "stone" for x in range(1, 6)}
        for wet in (False, True):
            with self.subTest(wet=wet):
                blocks = {**floor, target: "sand"}
                if wet:
                    blocks[(2, 64, 0)] = "water"
                world = _SupplyWorld(blocks=blocks)
                ex, state = world.session()
                if wet:
                    with self.assertRaises(EnvBlocked):
                        drive(GatherSand(count=1), ex, state)
                    self.assertEqual(ex.acts, [])
                else:
                    drive(GatherSand(count=1), ex, state)
                    self.assertEqual(ex.acts, ["move_to"] * 4 + ["dig"])
                    self.assertEqual(world.dig_targets(), [target])


class SmeltGlassTests(unittest.TestCase):
    def test_only_loads_deficit_and_collects_its_own_lease(self):
        self.assertIs(get("smelt_glass"), SmeltGlass)
        lease_pos, busy, smoker = (0, 64, -1), (0, 64, 1), (-1, 64, 0)
        world = _SupplyWorld(blocks={_FURNACE: "furnace", lease_pos: "furnace", busy: "furnace",
                                     smoker: "smoker"}, items={"red_sand": 5, "glass": 1, "coal": 1})
        world.sections(busy)["output"] = [{"name": "iron_ingot", "count": 1}]
        ex, state = world.session()
        book = lease_book_for(state)
        other = book.register_lease(lease_pos, dimension="overworld", station_kind="furnace",
                                    input_item="raw_iron", count=1, consumer="smelt_iron")
        self.assertTrue(glass_inputs_ready(state))
        skill = SmeltGlass()
        drive(skill, ex, state)
        lease = glass_lease_state(state)
        self.assertEqual((lease.pos, lease.input_item, lease.count), (_FURNACE, "red_sand", 2))
        self.assertEqual(skill.verify_done(state, {"glass": 1}), "")
        self.assertFalse(SmeltGlass().can_start(state))
        world.mature(lease)
        self.assertTrue(SmeltGlass().can_start(state))
        drive(SmeltGlass(), ex, state)
        self.assertEqual(state.count("glass"), 3)
        self.assertEqual(state.count("red_sand"), 3)
        self.assertIsNone(glass_lease_state(state))
        self.assertIs(book.get_lease(lease_pos), other)
        self.assertEqual(world.sections(busy)["output"], [{"name": "iron_ingot", "count": 1}])
        self.assertEqual(world.furnace_ops(), [
            (_FURNACE, {"op": "put", "to": "fuel", "item": "coal", "count": 1}),
            (_FURNACE, {"op": "put", "to": "input", "item": "red_sand", "count": 2}),
            (_FURNACE, {"op": "take", "from": "output", "item": "glass", "count": 2}),
        ])

    def test_honey_batch_does_not_burn_the_last_coal_or_campfire_wood(self):
        world = _SupplyWorld(blocks={_FURNACE: "furnace"},
                             items={"sand": 3, "coal": 1, "oak_log": 3, "stick": 3})
        ex, state = world.session()
        skill = SmeltGlass(reserve_campfire=True)
        self.assertFalse(skill.can_start(state))
        world.items["oak_log"] += 2
        state.set_inventory(world.inventory())
        drive(skill, ex, state)
        self.assertEqual((state.count("coal"), state.count("oak_log"), state.count("stick")), (1, 3, 3))

    def test_mixed_sands_use_separate_bounded_input_stacks(self):
        world = _SupplyWorld(blocks={_FURNACE: "furnace"}, items={"sand": 2, "red_sand": 1, "coal": 2})
        ex, state = world.session()
        for raw, amount in (("sand", 2), ("red_sand", 1)):
            drive(SmeltGlass(), ex, state)
            lease = glass_lease_state(state)
            self.assertEqual((lease.input_item, lease.count), (raw, amount))
            world.mature(lease)
            drive(SmeltGlass(), ex, state)
        self.assertEqual((sand_stock(state), state.count("glass")), (0, 3))
        self.assertEqual(drive(SmeltGlass(), ex, state), [])

    def test_load_records_lease_before_the_raw_deposit_yield(self):
        world = _SupplyWorld(blocks={_FURNACE: "furnace"}, items={"sand": 3, "coal": 1})
        ex, state = world.session()
        skill = SmeltGlass()

        def abort_on_deposit():
            while not skill.step(ex, state):
                yield skill.last
                if world.sections(_FURNACE)["input"]:
                    skill.abort()
                    return

        drive(abort_on_deposit(), ex, state)
        lease = glass_lease_state(state)
        self.assertEqual(lease.count, 3)
        self.assertEqual(state.count("sand"), 0)

    def test_unconfirmed_output_is_not_success_and_does_not_release_lease(self):
        world = _SupplyWorld(blocks={_FURNACE: "furnace"}, items={"sand": 3, "coal": 1})
        ex, state = world.session()
        drive(SmeltGlass(), ex, state)
        lease = glass_lease_state(state)
        world.mature(lease)
        world.unconfirmed_output = True
        with self.assertRaisesRegex(Replan, "未确认入包"):
            drive(SmeltGlass(), ex, state)
        self.assertEqual(state.count("glass"), 0)
        self.assertIs(glass_lease_state(state), lease)

    def test_carried_furnace_can_be_placed_without_excavating(self):
        world = _SupplyWorld(blocks={(1, 63, 0): "stone"}, items={"sand": 3, "coal": 1, "furnace": 1})
        ex, state = world.session()
        drive(SmeltGlass(), ex, state)
        lease = glass_lease_state(state)
        self.assertEqual(world.blocks[lease.pos], "furnace")
        self.assertEqual(world.dig_targets(), [])
        self.assertEqual(state.count("furnace"), 0)
        world.mature(lease)
        drive(SmeltGlass(), ex, state)
        self.assertEqual(state.count("glass"), 3)


if __name__ == "__main__":
    unittest.main()
