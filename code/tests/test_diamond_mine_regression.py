import unittest
from unittest.mock import patch

from mcagent.client import ApiError
from mcagent.skills.diamond import _terrain_picks
from mcagent.skills.iron import SmeltIron, _OreExclusions
from mcagent.skills.iron_trip import MIN_EXIT_USES
from mcagent.skills.mine_shaft import horizontal_step
from mcagent.skills.mining import MiningToolUnavailable, mine_step
from mcagent.skills.testing import GridWorld, drive
from mcagent.skills.world_memo import memo_for

IRON = "iron_pickaxe"
STONE = "stone_pickaxe"
COPPER = "copper_pickaxe"
DIAMOND = "diamond_pickaxe"
LIMITS = {IRON: 250, STONE: 131, COPPER: 190, DIAMOND: 1561}


class MiningWorld(GridWorld):
    """Named /dig retains a matching hand, or switches to another slot by name."""

    def __init__(self, blocks, *, tools, held=0, ignores_tool=False, pos=(0.5, 64, 0.5), items=None):
        super().__init__(pos=pos, blocks={(0, int(pos[1]) - 1, 0): "stone", **blocks}, items=items)
        self.st["dimension"] = "overworld"
        self.tools = list(tools)
        self.held = held
        self.ignores_tool = ignores_tool
        self.digs = []

    def inventory(self, timeout=10):
        entries = [{"name": name, "count": 1, "slot": slot, "durability_used": LIMITS[name] - left}
                   for slot, (name, left) in enumerate(self.tools) if left > 0]
        materials = [{**row, "slot": row["slot"] + len(self.tools)} for row in super().inventory()["items"]]
        return {"items": entries + materials,
                "held": next((row.copy() for row in entries if row["slot"] == self.held), None)}

    def _slot(self, item):
        if self.held is not None:
            name, left = self.tools[self.held]
            if name == item and left > 0:
                return self.held
        return max((i for i, (name, left) in enumerate(self.tools) if name == item and left > 0),
                   key=lambda i: self.tools[i][1])

    def equip(self, item, slot="hand", *, stop_on=None):
        self.held = self._slot(item)
        self.calls.append(("equip", {"item": item, "slot": slot}))
        return {"held": self.inventory()["held"]}

    def find_blocks(self, types=None, radius=16, limit=20):
        return {"blocks": [{"name": name, "pos": list(pos)} for pos, name in self.blocks.items()
                           if name in types][:limit]}

    def craft(self, item, count=1, *, stop_on=None):
        assert item == STONE and count == 1 and "crafting_table" in self.blocks.values()
        for material, n in (("cobblestone", 3), ("stick", 2)):
            assert self.items[material] >= n
            self.items[material] -= n
        self.tools.append((STONE, LIMITS[STONE]))
        self.calls.append(("craft", {"item": item}))
        return {"crafted": item}

    def dig(self, pos, collect=True, *, tool=None, stop_on=None):
        if self.blocks.get(tuple(pos)) == "crafting_table" and tool is None:
            return super().dig(pos, collect, stop_on=stop_on)
        used = IRON if tool is None or self.ignores_tool else tool
        slot = self._slot(used)
        name, left = self.tools[slot]
        self.tools[slot] = name, left - 1
        self.held = slot if left > 1 else None
        self.digs.append((tuple(pos), tool, slot, collect, stop_on))
        return {**super().dig(pos, collect, stop_on=stop_on), "tool": used}


def allow_cut(_):
    yield from ()
    return True


def cut(world, *, staircase, guarded=False, **kwargs):
    ex, state = world.session()
    guard = {"before_dig": allow_cut} if guarded else {}
    y = int(state.pos[1])
    if staircase:
        flow = mine_step(ex, state, (1, y - 1, 0), plug_caves=False, **guard, **kwargs)
    else:
        flow = horizontal_step(ex, state, (1, y, 0), avoid_caves=False, plug_caves=False, **guard, **kwargs)
    drive(flow, ex)


class ConservationDigTests(unittest.TestCase):
    def test_executor_passes_named_tool_and_preserves_dig_options(self):
        pos = (1, 64, 0)
        world = MiningWorld({pos: "stone"}, tools=[(IRON, 15), (STONE, 100)])
        ex, _ = world.session()
        result = ex.dig(pos, collect=False, tool=STONE, stop_on=("hurt",), retries=0)
        self.assertEqual(world.digs, [(pos, STONE, 1, False, ("hurt",))])
        self.assertEqual(result["tool"], STONE)

    def test_stair_and_branch_reserve_iron_for_high_tier_ores(self):
        for staircase in (True, False):
            for guarded in (True, False):
                for name in ("stone", "deepslate", "iron_ore", "diamond_ore", "gold_ore", "redstone_ore"):
                    with self.subTest(staircase=staircase, guarded=guarded, block=name):
                        y = 63 if staircase else 64
                        pos = (1, y, 0)
                        world = MiningWorld({pos: name, (1, y - 1, 0): "deepslate"},
                                            tools=[(IRON, 15), (STONE, 100)])
                        cheap = name in ("stone", "deepslate", "iron_ore")
                        expected = STONE if cheap else IRON if guarded else None
                        cut(world, staircase=staircase, guarded=guarded)
                        self.assertEqual([(p, tool, slot) for p, tool, slot, *_ in world.digs],
                                         [(pos, expected, int(cheap))])
                        self.assertEqual(world.tools[0], (IRON, 15 if cheap else 14))

    def test_guarded_branch_names_only_allowed_pick_even_at_exit_reserve(self):
        pos = (1, 64, 0)
        for held in (0, 1):
            with self.subTest(held=held):
                world = MiningWorld({pos: "stone", (1, 63, 0): "stone"},
                                    tools=[(IRON, 1), (STONE, MIN_EXIT_USES)], held=held)
                cut(world, staircase=False, guarded=True, allowed_picks=frozenset({STONE}))
                self.assertEqual(world.digs, [(pos, STONE, 1, False, ("hurt", "death"))])
                self.assertEqual(world.tools[0], (IRON, 1))
                self.assertEqual(world.st["pos"], [1.5, 64.0, 0.5])

    def test_matching_worn_hand_breaks_then_preserves_guarded_exit_spare(self):
        for guarded in (True, False):
            with self.subTest(guarded=guarded):
                world = MiningWorld({(1, y, 0): "deepslate" for y in range(62, 66)},
                                    tools=[(IRON, 196), (STONE, 1), (STONE, 17)], held=1)
                cut(world, staircase=True, guarded=guarded)
                self.assertEqual([(tool, slot) for _, tool, slot, *_ in world.digs],
                                 [(STONE, 1), (IRON, 0), (IRON, 0)] if guarded else
                                 [(STONE, 1), (STONE, 2), (STONE, 2)])

    def test_stone_then_copper_priority_with_fallback_without_eligible_low_pick(self):
        pos = (1, 64, 0)
        # C-1627：没有可用的石/铜镐时显式点名铁镐（原先交给网关自选，传 None）
        for stock, expected in (([], IRON), ([(COPPER, 2)], COPPER), ([(STONE, 100), (COPPER, 2)], STONE)):
            with self.subTest(stock=stock):
                world = MiningWorld({pos: "stone", (1, 63, 0): "stone"}, tools=[(IRON, 15), *stock])
                cut(world, staircase=False)
                self.assertEqual([tool for _, tool, *_ in world.digs], [expected])

    def test_wrong_tool_receipt_stops_before_moving(self):
        for staircase in (True, False):
            with self.subTest(staircase=staircase):
                y = 63 if staircase else 64
                world = MiningWorld({(1, y, 0): "stone", (1, y - 1, 0): "stone"},
                                    tools=[(IRON, 15), (STONE, 100)], ignores_tool=True)
                with self.assertRaises(MiningToolUnavailable):
                    cut(world, staircase=staircase)
                self.assertEqual(world.st["pos"], [0.5, 64.0, 0.5])

    def test_stair_confirmation_retry_keeps_the_named_pick(self):
        class DelayedWorld(MiningWorld):
            def dig(self, pos, collect=True, *, tool=None, stop_on=None):
                if not self.digs:
                    self.digs.append((tuple(pos), tool, None, collect, stop_on))
                    raise ApiError("dig_unconfirmed", "block remained")
                return super().dig(pos, collect, tool=tool, stop_on=stop_on)

        world = DelayedWorld({(1, 63, 0): "stone", (1, 62, 0): "stone"}, tools=[(IRON, 15), (STONE, 100)])
        with patch("mcagent.skills.mining.time.sleep"):
            cut(world, staircase=True, guarded=True)
        self.assertEqual([request[1] for request in world.digs], [STONE, STONE])
        self.assertEqual(world.tools, [(IRON, 15), (STONE, 99)])

    def test_diamond_budget_and_stairs_keep_three_remaining_uses_without_materials(self):
        blocks = {(1, y, 0): "deepslate" for y in range(62, 66)}
        world = MiningWorld(blocks, tools=[(IRON, 36), (STONE, 3)], held=1)
        ex, state = world.session()
        flow = _terrain_picks(ex, state, ("deepslate",) * 3, path=((0, 64, 0),))
        with self.assertRaises(StopIteration) as plan:
            next(flow)
        drive(mine_step(ex, state, (1, 63, 0), plug_caves=False, allowed_picks=plan.exception.value), ex)
        self.assertEqual([tool for _, tool, *_ in world.digs], [STONE] * 3)
        self.assertEqual(world.tools, [(IRON, 36), (STONE, 0)])

    def test_diamond_descent_spends_surplus_wear_without_restocking_stone(self):
        # C-1627 起普通岩层不再先用富余的钻石镐（原 C-1044 快镐）：有铁镐时用铁镐顶替，没有铁镐时先用完
        # 能用的石镐再交给钻镐；都不补石镐
        cases = (
            ([(DIAMOND, 1000), (IRON, 120)], 100, None, [IRON] * 3),
            ([(DIAMOND, 1000)], 1, None, [STONE, DIAMOND, DIAMOND]),
            ([(DIAMOND, 300)], 1, 100, [STONE, DIAMOND, DIAMOND]),
            ([(DIAMOND, 30), (IRON, 200), (IRON, 150)], 1, 100, [IRON] * 3),
        )
        for stock, cheap_wear, reserve, expected in cases:
            with self.subTest(stock=stock, cheap_wear=cheap_wear, reserve=reserve):
                y = -8
                blocks = {(1, y + dy, 0): "deepslate" for dy in (-2, -1, 0, 1)}
                blocks[0, y, -1] = "crafting_table"
                world = MiningWorld(blocks, tools=[*stock, (STONE, cheap_wear)], held=len(stock),
                                    pos=(0.5, y, 0.5), items={"cobblestone": 295, "stick": 3})
                ex, state = world.session()

                def descend():
                    picks = yield from _terrain_picks(
                        ex, state, ("deepslate",) * 3, path=((0, y, 0),), exit_reserve=reserve,
                    )
                    yield from mine_step(ex, state, (1, y - 1, 0), plug_caves=False, allowed_picks=picks,
                                         before_dig=allow_cut if reserve is not None else None)

                drive(descend(), ex)
                self.assertNotIn("craft", ex.acts)
                self.assertEqual([tool for _, tool, *_ in world.digs], expected)

    def test_diamond_descent_keeps_stone_when_fast_pick_wear_is_committed_or_too_low(self):
        cases = (
            ([(DIAMOND, 299), (DIAMOND, 299)], None, None),
            ([(IRON, 200), (IRON, 149)], None, None),
            ([(DIAMOND, 300)], 101, None),
            ([(IRON, 200), (IRON, 150)], 101, None),
            ([(DIAMOND, 300)], None, 299),
        )
        for stock, reserve, ore_uses in cases:
            with self.subTest(stock=stock, reserve=reserve, ore_uses=ore_uses):
                y = -8
                blocks = {(1, y + dy, 0): "deepslate" for dy in (-2, -1, 0, 1)}
                world = MiningWorld(blocks, tools=[*stock, (STONE, 100)], pos=(0.5, y, 0.5))
                ex, state = world.session()
                if ore_uses is not None:
                    memo_for(state).record_seen("diamond_ore_known", "diamond_ore", (2, y, 0),
                                                tag=f"pick_uses:{ore_uses}")

                def descend():
                    picks = yield from _terrain_picks(
                        ex, state, ("deepslate",) * 3, path=((0, y, 0),), exit_reserve=reserve,
                    )
                    yield from mine_step(ex, state, (1, y - 1, 0), plug_caves=False, allowed_picks=picks,
                                         before_dig=allow_cut if reserve is not None else None)

                drive(descend(), ex)
                self.assertEqual([tool for _, tool, *_ in world.digs], [STONE] * 3)
                self.assertEqual(world.tools[:-1], stock)

    def test_restock_cheap_pick_at_underground_stance_before_iron_wear(self):
        for stage in ("budget", "stair", "branch"):
            for remaining in (0, 1):
                with self.subTest(stage=stage, remaining=remaining):
                    y = -8
                    blocks = {(1, y + dy, 0): "deepslate" for dy in (-2, -1, 0, 1)}
                    blocks.update({(0, y + 2, 0): "deepslate", (0, y, -1): "crafting_table"})
                    world = MiningWorld(blocks, tools=[(IRON, 36), (STONE, remaining)], held=int(remaining > 0),
                                        pos=(0.5, y, 0.5), items={"cobblestone": 295, "stick": 3})
                    if stage == "budget":
                        ex, state = world.session()

                        def descend():
                            picks = yield from _terrain_picks(
                                ex, state, ("deepslate",) * 3, path=((0, y, 0),), cuts=((1, y, 0),),
                            )
                            yield from mine_step(ex, state, (1, y - 1, 0), plug_caves=False, allowed_picks=picks)

                        drive(descend(), ex)
                    else:
                        cut(world, staircase=stage == "stair", spare_pick_reserved={(0, 0)})
                    ops = [op for op, _ in world.calls]
                    self.assertLess(ops.index("craft"), ops.index("dig"))
                    self.assertEqual(ops.count("craft"), 1)
                    self.assertEqual(world.tools[0], (IRON, 36))
                    self.assertEqual([tool for _, tool, *_ in world.digs], [STONE] * (2 if stage == "branch" else 3))
                    self.assertEqual(world.tools[2][1], 131 - len(world.digs) + remaining)

    def test_full_bag_blocks_optional_pick_craft_but_not_diamond_descent(self):
        class FullMiningWorld(MiningWorld):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                occupied = {row["slot"] for row in super().inventory()["items"]}
                self.filler = [
                    {"name": "moss_block", "count": 64, "slot": slot}
                    for slot in range(36) if slot not in occupied
                ]

            def inventory(self, timeout=10):
                inv = super().inventory()
                inv["items"].extend(self.filler)
                return {**inv, "empty_slots": 36 - len(inv["items"])}

            def drop(self, item, count=1, *, stop_on=None):
                self.calls.append(("drop", {"item": item, "count": count}))
                self.items[item] -= count
                return {"inventory": dict(self.items)}

        y = -58
        origin, landing = (0, y, 0), (1, y - 1, 0)
        blocks = {(1, y + dy, 0): "deepslate" for dy in (-2, -1, 0, 1)}
        blocks[0, y + 2, 0] = "deepslate"
        for cheap_wear, exit_reserve in ((0, None), (7, None), (0, 33)):
            with self.subTest(cheap_wear=cheap_wear, exit_reserve=exit_reserve):
                # Dropping surplus from a partial stack does not free a slot.
                gravel = 42 if cheap_wear else 32
                world = FullMiningWorld(blocks, tools=[(IRON, 36), (STONE, cheap_wear)],
                                        held=int(cheap_wear > 0), pos=(0.5, y, 0.5),
                                        items={"oak_planks": 7, "cobblestone": 52, "cobbled_deepslate": 22,
                                               "gravel": gravel})
                ex, state = world.session()

                def descend():
                    picks = yield from _terrain_picks(
                        ex, state, ("deepslate",) * 3, path=(origin,), cuts=(landing,),
                        exit_reserve=exit_reserve,
                    )
                    yield from mine_step(ex, state, landing, plug_caves=False, allowed_picks=picks)

                if exit_reserve is None:
                    drive(descend(), ex)
                    self.assertEqual(state.pos, [1.5, y - 1, 0.5])
                    self.assertEqual(world.tools, [(IRON, 36 if cheap_wear else 33),
                                                   (STONE, 4 if cheap_wear else 0)])
                else:
                    # Restock is attempted, but 36 uses cannot cover 3 cuts and leave >33.
                    with self.assertRaisesRegex(MiningToolUnavailable, "出口"):
                        drive(descend(), ex)
                    self.assertEqual(tuple(state.pos), (0.5, y, 0.5))
                    self.assertFalse(world.digs)
                self.assertNotIn("craft", ex.acts)
                drops = [request for op, request in world.calls if op == "drop"]
                self.assertEqual(drops, [{"item": "gravel", "count": 10}] if cheap_wear else [])
                self.assertEqual(world.inventory()["empty_slots"], 0)
                self.assertEqual(world.items["oak_planks"], 7)

    def test_carried_table_recess_can_use_last_stone_wear_then_craft_with_one_recipe(self):
        y = -8
        origin, landing = (0, y, 0), (1, y - 1, 0)
        blocks = {(x, by, z): "deepslate" for x in range(-2, 4) for by in range(y - 2, y + 4)
                  for z in range(-2, 3) if (x, by, z) not in (origin, (0, y + 1, 0))}
        world = MiningWorld(blocks, tools=[(IRON, 36), (STONE, 1)], held=1, pos=(0.5, y, 0.5),
                            items={"cobblestone": 295, "stick": 3, "crafting_table": 1})
        ex, state = world.session()

        def descend():
            picks = yield from _terrain_picks(
                ex, state, ("deepslate",) * 3, path=(origin, (-1, y + 1, 0)), cuts=(landing,),
            )
            yield from mine_step(ex, state, landing, plug_caves=False, allowed_picks=picks)

        steps = drive(descend(), ex)
        self.assertEqual(world.tools, [(IRON, 36), (STONE, 0), (STONE, 128)])
        self.assertEqual(world.items["stick"], 1)
        self.assertEqual([tool for _, tool, *_ in world.digs], [STONE] * 4)
        table, = (tuple(step["pos"]) for step in steps if step["op"] == "place")
        self.assertEqual([tuple(step["pos"]) for step in steps
                          if step.get("reason") == "temp_station_reclaim"], [table])
        self.assertEqual(state.count("crafting_table"), 1)
        self.assertNotIn(table, world.blocks)
        self.assertEqual(world.blocks[0, y - 1, 0], "deepslate")
        self.assertEqual(world.blocks[-1, y, 0], "deepslate")

    def test_guarded_iron_fishbone_restocks_even_when_iron_alone_meets_wear_budget(self):
        y, cut_cell, ore = -8, (0, -8, 1), (0, -8, 2)
        blocks = {(x, by, z): "deepslate" for x in range(-2, 3) for by in range(y - 1, y + 3)
                  for z in range(-2, 4) if (x, by, z) not in ((0, y, 0), (0, y + 1, 0))}
        blocks[ore] = "iron_ore"
        blocks[-1, y, 0] = "crafting_table"

        class CoveredOreWorld(MiningWorld):
            def find_blocks(self, types=None, radius=16, limit=20):
                result = super().find_blocks(types, radius, limit)
                if cut_cell in self.blocks:
                    result["blocks"] = [b for b in result["blocks"] if tuple(b["pos"]) != ore]
                return result

        world = CoveredOreWorld(blocks, tools=[(IRON, 36), (STONE, 3)], held=1, pos=(0.5, y, 0.5),
                                items={"cobblestone": 295, "stick": 3, "furnace": 1, "coal": 1})
        ex, state = world.session()
        drive(SmeltIron(count=12)._prospect(ex, state, _OreExclusions(), in_reach_only=True), ex)
        self.assertNotIn(cut_cell, world.blocks)
        self.assertEqual(state.pos, [0.5, float(y), 1.5])
        self.assertEqual(world.tools[0], (IRON, 36))
        self.assertEqual([tool for _, tool, *_ in world.digs], [STONE, STONE])
        self.assertLess(ex.acts.index("craft"), ex.acts.index("dig"))

    def test_night_budget_keeps_exit_reserve_and_does_not_restock(self):
        world = MiningWorld({(1, 64, 0): "grass_block", (1, 63, 0): "dirt", (1, 62, 0): "stone"},
                            tools=[(IRON, 15), (STONE, 1), (STONE, 100)], held=1)
        ex, state = world.session()
        flow = _terrain_picks(ex, state, ("air", "grass_block", "dirt"), path=(), exit_reserve=14)
        with self.assertRaises(StopIteration) as plan:
            next(flow)
        cut(world, staircase=True, guarded=True, allowed_picks=plan.exception.value)
        self.assertEqual(world.digs, [((1, 64, 0), STONE, 1, False, ("hurt", "death")),
                                      ((1, 63, 0), STONE, 2, False, ("hurt", "death"))])
        self.assertEqual(world.tools[0], (IRON, 15))
        with self.assertRaisesRegex(MiningToolUnavailable, "出口"):
            next(_terrain_picks(ex, state, ("grass_block", "gold_ore"), path=(), exit_reserve=14))
