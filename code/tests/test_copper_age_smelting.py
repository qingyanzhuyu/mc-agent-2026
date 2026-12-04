"""Copper batch priority, finite fuel/stock budget and full-bag recovery."""
from dataclasses import replace
from copy import deepcopy
import math
import unittest
from unittest.mock import patch

from mcagent.client import ApiError
from mcagent.loop.goals import GOAL_MAP
from mcagent.loop.policy import CampaignPlanner, RulePlanner
from mcagent.planner.objective import Objective
from mcagent.runtime import EnvBlocked, Replan
from mcagent.skills.base import failure
from mcagent.skills.copper_furnace import COPPER_BATCH, _fuel_plan
from mcagent.skills.copper_smelt import CopperLoadSiteBlocked, SmeltCopper, _work, copper_work_candidates
from mcagent.skills.furnace_lease import lease_book_for
from mcagent.skills.iron import LONG_TRIP_COUNT, SmeltIron
from mcagent.skills.iron_gear import CraftCopperGear, copper_gear_candidates
from mcagent.skills.recipes import crafting_table_unavailable
from mcagent.skills.testing import GridWorld, drive
from mcagent.skills.world_memo import memo_for

FURNACE = (0, 64, 2)


class CopperFurnaceWorld(GridWorld):
    passive_dig_drops = frozenset({"crafting_table"})

    def __init__(self, items, *, blocks=None, pos=(0.5, 64, 0.5)):
        if blocks is None:
            blocks = {(0, 63, 0): "stone", (0, 63, 1): "stone", FURNACE: "furnace"}
        super().__init__(blocks=blocks, items=items, pos=pos)
        self.st.update(dimension="overworld", is_day=True, time_of_day=1000, armor_points=0)
        self.sections = {section: [] for section in ("input", "output", "fuel")}
        self.info = {}
        self.ops = []

    def session(self):
        ex, state = super().session()
        if self.blocks.get(FURNACE) == "furnace":
            memo_for(state).record_station("furnace", FURNACE)
        return ex, state

    def inventory(self, timeout=10):
        stacks = [{"name": name, "count": min(64, count - offset)}
                  for name, count in self.items.items() for offset in range(0, count, 64)]
        for stack in stacks:
            if stack["name"] == "stone_pickaxe":
                stack["durability"] = [131, 131]
        return {"items": [{**stack, "slot": slot} for slot, stack in enumerate(stacks)],
                "empty_slots": 36 - len(stacks), "armor": dict.fromkeys(("chest", "head", "legs", "feet"))}

    def find_blocks(self, types=None, radius=16, limit=20):
        return {"blocks": [{"pos": list(pos), "name": name} for pos, name in self.blocks.items()
                           if name in (types or ()) and math.dist(pos, self.st["pos"]) <= radius][:limit]}

    def window_view(self, target, *, stop_on=None):
        assert self.blocks[tuple(target["pos"])] == "furnace"
        return {"window": "furnace", "sections": deepcopy(self.sections), "info": dict(self.info)}

    def craft(self, item, count=1, *, stop_on=None):
        assert count == 1
        if item == "furnace":
            assert "crafting_table" in self.blocks.values()
        ingredient, cost, gained = {
            "furnace": ("cobblestone", 8, 1),
            "crafting_table": ("oak_planks", 4, 1),
            "oak_planks": ("oak_log", 1, 4),
        }[item]
        assert self.items.get(ingredient, 0) >= cost
        self.calls.append(("craft", {"item": item}))
        self.items[ingredient] -= cost
        self.items[item] = self.items.get(item, 0) + gained
        return {"crafted": item, "gained": gained, "used_table": item == "furnace"}

    def drop(self, item, count=1, *, stop_on=None):
        self.ops.append(("drop", item, count))
        self.items[item] -= count
        return self.inventory()

    def window_act(self, target, ops, *, stop_on=None):
        done = []
        for op in ops:
            if op["op"] == "put":
                item, section, count = op["item"], op["to"], op["count"]
                assert not self.sections[section] and 0 < count <= 64 and self.items[item] >= count
                self.items[item] -= count
                self.sections[section] = [{"name": item, "count": count}]
                done.append({**op, "put": item})
            else:
                section = op["from"]
                stack, = self.sections[section]
                item = stack["name"]
                count = min(op.get("count", stack["count"]), stack["count"])
                if not self.items.get(item) and self.inventory()["empty_slots"] == 0:
                    raise ApiError("inventory_full", "背包满")
                stack["count"] -= count
                if not stack["count"]:
                    self.sections[section].clear()
                self.items[item] = self.items.get(item, 0) + count
                done.append({**op, "took": {item: count}})
            self.ops.append((op["op"], item, tuple(target["pos"])))
        raw = self.sections["input"]
        if raw and raw[0]["name"] == "raw_iron":
            if self.sections["fuel"] and not self.info.get("burning"):
                self.sections["fuel"].clear()
                self.info.update(burning=True, fuel_left=0.75)
            if self.info.get("burning"):
                self.sections["output"] = [{"name": "iron_ingot", "count": raw[0]["count"]}]
                raw.clear()
        return {"done": done, "window": self.window_view(target)}


class TimedCopperWorld(CopperFurnaceWorld):
    furnace = (0, 19, 2)

    def __init__(self, *, smelt_after=20, portable=False, **stock):
        blocks = {(0, 18, 0): "stone", (0, 18, 1): "stone"}
        if portable:
            stock.update(furnace=2, stone_pickaxe=1)
        else:
            blocks[self.furnace] = "furnace"
        super().__init__({"iron_pickaxe": 1, "raw_copper": 8, "leaf_litter": 16, **stock},
                         blocks=blocks, pos=(0.5, 19, 0.5))
        self.now = 100.0
        self.smelt_after = smelt_after
        self.input_at = None

    def clock(self):
        return self.now

    def sleep(self, seconds):
        assert 0 < seconds <= 2
        self.now += seconds

    def session(self):
        ex, state = super().session()
        if self.furnace in self.blocks:
            memo_for(state).record_station("furnace", self.furnace)
        lease_book_for(state)._clock = self.clock
        return ex, state

    def window_act(self, target, ops, *, stop_on=None):
        result = super().window_act(target, ops, stop_on=stop_on)
        if any(op.get("item") == "raw_copper" and op["op"] == "put" for op in ops):
            self.input_at = self.now
        return result

    def window_view(self, target, *, stop_on=None):
        if self.input_at is not None and self.now >= self.input_at + self.smelt_after:
            count = self.sections["input"][0]["count"]
            self.sections.update(input=[], fuel=[], output=[{"name": "copper_ingot", "count": count}])
            self.info["burning"] = False
            self.input_at = None
        return super().window_view(target, stop_on=stop_on)

    def copper_clock(self):
        return patch.multiple("mcagent.skills.copper_smelt", monotonic=self.clock, sleep=self.sleep)


def ready_copper(world, state, count=3):
    world.sections["output"] = [{"name": "copper_ingot", "count": count}]
    return lease_book_for(state).register_lease(FURNACE, input_item="raw_copper", count=count,
                                                consumer=COPPER_BATCH, ready_at=0)


class CopperAgeSmeltingTests(unittest.TestCase):
    def test_fuel_plan_limits_one_slot_and_leaves_wood_reserve(self):
        for item, stock, expected in (("leaf_litter", 120, (32, "leaf_litter", 64)),
                                      ("birch_log", 7, (4, "birch_log", 3)),
                                      ("oak_planks", 7, (4, "oak_planks", 3)),
                                      ("charcoal", 1, (8, "charcoal", 1))):
            with self.subTest(item=item):
                _, state = CopperFurnaceWorld({item: stock}).session()
                self.assertEqual(_fuel_plan(state, 64, {}), expected)

    def test_existing_furnace_limits_batch_by_demand_fuel_and_eight_item_cap(self):
        for ingots, fuel_stock, expected in ((18, 120, 2), (15, 7, 3), (0, 120, 8)):
            with self.subTest(ingots=ingots, fuel_stock=fuel_stock):
                world = CopperFurnaceWorld({"raw_copper": 64, "copper_ingot": ingots, "leaf_litter": fuel_stock})
                ex, state = world.session()
                drive(SmeltCopper(), ex, state)
                self.assertEqual(world.sections["fuel"], [{"name": "leaf_litter", "count": 2 * expected}])
                self.assertEqual(world.sections["input"], [{"name": "raw_copper", "count": expected}])
                self.assertEqual(lease_book_for(state).get_lease(FURNACE).count, expected)

    def test_mine_furnace_rechecks_nearest_hostile_between_fuel_and_ore(self):
        furnace = (0, -40, 2)
        upper = {"id": 42, "name": "zombie", "dist": 7.0, "pos": [0.5, -33, 0.5]}
        same = {"id": 43, "name": "zombie", "dist": 7.0, "pos": [7.5, -40, 0.5]}
        for approached in (False, True):
            with self.subTest(approached=approached):
                class MineFurnace(CopperFurnaceWorld):
                    mob = upper

                    def get_entities(self, radius=32, types=None):
                        return {"entities": [self.mob]}

                    def window_act(self, target, ops, *, stop_on=None):
                        result = super().window_act(target, ops, stop_on=stop_on)
                        if approached and ops[0].get("to") == "fuel":
                            self.mob = same
                            self.st["nearest_hostile"] = {k: same[k] for k in ("id", "name", "dist")}
                        return result

                world = MineFurnace({"raw_copper": 3, "charcoal": 1}, pos=(0.5, -40, 0.5),
                                    blocks={(0, -41, 0): "stone", furnace: "furnace"})
                world.st["nearest_hostile"] = {k: upper[k] for k in ("id", "name", "dist")}
                ex, state = world.session()
                memo = memo_for(state)
                memo.set_mine_shaft((0, 65, 0), lowest_y=-40, lowest_pos=(0, -40, 0))
                memo.record_station("furnace", furnace)
                if approached:
                    with self.assertRaisesRegex(Replan, "不再空闲、安全可达"):
                        drive(SmeltCopper(), ex, state)
                    self.assertEqual(world.ops, [("put", "charcoal", furnace)])
                    self.assertEqual(state.count("raw_copper"), 3)
                else:
                    drive(SmeltCopper(), ex, state)
                    self.assertEqual(world.sections["input"], [{"name": "raw_copper", "count": 3}])
                    self.assertEqual(lease_book_for(state).get_lease(furnace).count, 3)

    def test_directed_copper_loads_waits_and_collects_in_one_drive(self):
        for stock, portable, seconds in ((0, True, 20), (1, False, 8), (0, False, 23)):
            with self.subTest(stock=stock, portable=portable, smelt_seconds=seconds):
                world = TimedCopperWorld(smelt_after=seconds, portable=portable, copper_ingot=stock)
                ex, state = world.session()
                directed = SmeltCopper(target_ingots=2)
                self.assertFalse(SmeltCopper().can_start(state))
                self.assertFalse(SmeltCopper(local_pickup_only=True, target_ingots=2).can_start(state))
                self.assertEqual(SmeltCopper.blocked(state), "")
                self.assertTrue(directed.can_start(state))
                missing = 2 - stock
                self.assertEqual(directed.material_plan(directed.args, state),
                                 (("raw_copper", missing, "consume"), ("leaf_litter", 2 * missing, "consume")))

                with world.copper_clock():
                    steps = drive(directed, ex, state)

                self.assertIn("wait_copper", [step["op"] for step in steps])
                self.assertGreaterEqual(world.now, 100 + seconds)
                self.assertLessEqual(world.now, 102 + seconds)
                pos = world.ops[0][2]
                self.assertEqual(world.ops, [("put", "leaf_litter", pos), ("put", "raw_copper", pos),
                                             ("take", "copper_ingot", pos)])
                self.assertEqual(state.count("raw_copper"), 8 - missing)
                self.assertEqual(state.count("copper_ingot"), 2)
                self.assertEqual(directed.verify_done(state, {"copper_ingot": stock}), "")
                self.assertFalse(directed.can_start(state))
                self.assertEqual(lease_book_for(state).active_leases(), [])
                # C-805 also reclaims the reused field furnace once the lease is cleared.
                self.assertEqual([step["pos"] for step in steps if step["op"] == "dig"], [list(pos)])
                self.assertEqual(state.count("furnace"), 2 if portable else 1)

    def test_interrupted_directed_copper_resumes_the_same_immature_lease(self):
        for interruption in ("abort_after_load", "preempt_while_waiting", "unsafe_while_waiting"):
            with self.subTest(interruption=interruption):
                world = TimedCopperWorld(amethyst_shard=1)
                ex, state = world.session()
                skill = SmeltCopper(target_ingots=2)
                book = lease_book_for(state)
                with world.copper_clock():
                    for _ in range(5):
                        self.assertFalse(skill.step(ex, state))
                        if book.get_lease(world.furnace) is not None:
                            break
                    lease = book.get_lease(world.furnace)
                    self.assertIsNotNone(lease)
                    self.assertEqual(skill.last["op"], "window_act")
                    self.assertTrue(skill.verify_done(state, {}))
                    if interruption == "abort_after_load":
                        skill.abort()
                    else:
                        for _ in range(4):
                            self.assertFalse(skill.step(ex, state))
                            if skill.last["op"] == "wait_copper":
                                break
                        self.assertEqual(skill.last["op"], "wait_copper")
                        if interruption == "preempt_while_waiting":
                            ex._preempt_epoch += 1
                        else:
                            world.st["in_water"] = True
                        act_count = len(ex.acts)
                        with self.assertRaises(Replan):
                            skill.step(ex, state)
                        self.assertEqual(len(ex.acts), act_count)
                        if interruption == "unsafe_while_waiting":
                            self.assertFalse(SmeltCopper(target_ingots=2).can_start(state))
                            world.st["in_water"] = False
                            state.set_status(world.status())

                    self.assertIs(book.get_lease(world.furnace), lease)
                    self.assertGreater(lease.ready_at, world.now)
                    self.assertEqual(state.count("copper_ingot"), 0)
                    self.assertEqual([op for op, *_ in world.ops], ["put", "put"])
                    self.assertFalse(SmeltCopper().can_start(state))
                    self.assertFalse(SmeltCopper(local_pickup_only=True, target_ingots=2).can_start(state))
                    resumed = SmeltCopper(target_ingots=2)
                    self.assertTrue(resumed.can_start(state))
                    self.assertEqual(resumed.material_plan(resumed.args, state), ())
                    if interruption == "preempt_while_waiting":
                        resume_plan, why = RulePlanner(target_goal="prep_spyglass").expand_objective_skill(state)
                        self.assertIsNotNone(resume_plan, why)
                        self.assertEqual(resume_plan.name, COPPER_BATCH)
                        self.assertEqual(resume_plan.args, resumed.args)
                        resumed = resume_plan
                    drive(resumed, ex, state)

                self.assertEqual([op for op, *_ in world.ops], ["put", "put", "take"])
                self.assertEqual(state.count("copper_ingot"), 2)
                self.assertIsNone(book.get_lease(world.furnace))

    def test_directed_copper_wait_is_bounded_and_does_not_acknowledge_an_empty_pickup(self):
        world = TimedCopperWorld(smelt_after=math.inf)
        ex, state = world.session()
        skill = SmeltCopper(target_ingots=2)
        with world.copper_clock(), self.assertRaises(Replan):
            drive(skill, ex, state)

        self.assertEqual(world.now, 125)
        self.assertEqual([op for op, *_ in world.ops], ["put", "put"])
        self.assertTrue(skill.verify_done(state, {}))
        self.assertIsNotNone(lease_book_for(state).get_lease(world.furnace))

    def test_directed_pickup_does_not_succeed_with_only_one_of_two_ingots(self):
        world = CopperFurnaceWorld({"iron_pickaxe": 1})
        ex, state = world.session()
        ready_copper(world, state, 1)
        skill = SmeltCopper(target_ingots=2)
        with self.assertRaises(Replan):
            drive(skill, ex, state)
        self.assertEqual(state.count("copper_ingot"), 1)
        self.assertTrue(skill.verify_done(state, {}))

    def test_directed_work_prefers_due_leases_and_filters_out_ineligible_immature_leases(self):
        world = TimedCopperWorld(raw_copper=0)
        _, state = world.session()
        book = lease_book_for(state)

        def register(pos, delay, *, dimension="overworld"):
            return book.register_lease(pos, input_item="raw_copper", count=2, consumer=COPPER_BATCH,
                                       ready_at=world.now + delay, dimension=dimension)

        with world.copper_clock():
            local = register(world.furnace, 25)
            remote = register((24, 19, 0), 0)
            self.assertEqual(_work(state, state.snapshot(), target_ingots=2), (remote, 0))
            book.complete_lease(remote.pos)
            self.assertEqual(_work(state, state.snapshot(), target_ingots=2), (local, 0))
            local.ready_at = world.now + 26
            register((49, 19, 0), 15)
            register((0, 19, 1), 10, dimension="the_nether")
            self.assertFalse(SmeltCopper(target_ingots=2).can_start(state))
            remote = register(remote.pos, 20)
            self.assertEqual(_work(state, state.snapshot(), target_ingots=2), (remote, 0))
            world.st.update(is_day=False, time_of_day=13000)
            state.set_status(world.status())
            self.assertFalse(SmeltCopper(target_ingots=2).can_start(state))
            local.ready_at = world.now + 25
            self.assertEqual(_work(state, state.snapshot(), target_ingots=2), (local, 0))
            world.items["raw_iron"] = 1
            state.invalidate_inventory()
            state.refresh_inventory(world)
            self.assertFalse(SmeltCopper(target_ingots=2).can_start(state))

    def test_directed_local_candidate_is_ready_nearby_and_respects_focus(self):
        spyglass_goals = ("prep_spyglass", "spyglass_at_ghast", "spyglass_at_parrot")
        for goals in ((), *((goal,) for goal in spyglass_goals), ("smelt_iron",), ("mine_diamond",),
                      ("prep_spyglass", "mine_diamond")):
            with self.subTest(goals=goals):
                world = CopperFurnaceWorld({"iron_pickaxe": 1})
                ex, state = world.session()
                ready = ready_copper(world, state, 2)
                ready.ready_at = math.inf
                self.assertEqual(list(copper_work_candidates(state, state.snapshot(), target_goals=goals)), [])
                ready.ready_at = 0
                expected = [(COPPER_BATCH, {"local_pickup_only": True, "target_ingots": 2})]
                with patch("mcagent.skills.copper_smelt.card_hit") as hit:
                    candidates = list(copper_work_candidates(state, state.snapshot(), target_goals=goals))
                    self.assertFalse(any(call.args[0] == "C-670" for call in hit.call_args_list))
                    self.assertEqual(candidates, expected if not goals or (
                        len(goals) == 1 and goals[0] in spyglass_goals) else [])
                    if candidates:
                        drive(SmeltCopper(**candidates[0][1]), ex, state)
                        self.assertTrue(any(call.args[0] == "C-670" for call in hit.call_args_list))
                        self.assertEqual(world.ops, [("take", "copper_ingot", FURNACE)])
                        self.assertEqual(list(copper_work_candidates(state, state.snapshot(),
                                                                     target_goals=goals)), [])

    def test_directed_candidate_with_full_bag_requires_an_existing_copper_stack(self):
        for ingots in (0, 1):
            with self.subTest(ingots=ingots):
                world = CopperFurnaceWorld({"iron_pickaxe": 1, "copper_ingot": ingots,
                                            "paper": (35 - ingots) * 64})
                ex, state = world.session()
                self.assertEqual(world.inventory()["empty_slots"], 0)
                ready_copper(world, state, 1)
                for goals in ((), ("prep_spyglass",)):
                    candidates = list(copper_work_candidates(state, state.snapshot(), target_goals=goals))
                    self.assertEqual(candidates, [(COPPER_BATCH, {"local_pickup_only": True, "target_ingots": 2})]
                                     if ingots else [])
                if ingots:
                    drive(SmeltCopper(**candidates[0][1]), ex, state)
                    self.assertEqual(world.ops, [("take", "copper_ingot", FURNACE)])
                    self.assertEqual(state.count("copper_ingot"), 2)

    def test_directed_local_pickup_does_not_record_a_hit_if_bag_fills_before_run(self):
        world = CopperFurnaceWorld({"iron_pickaxe": 1, "paper": 34 * 64})
        ex, state = world.session()
        ready_copper(world, state, 2)
        (candidate,) = copper_work_candidates(state, state.snapshot())
        self.assertEqual(candidate, (COPPER_BATCH, {"local_pickup_only": True, "target_ingots": 2}))
        world.items["paper"] += 64
        with patch("mcagent.skills.copper_smelt.card_hit") as hit, self.assertRaises(Replan):
            drive(SmeltCopper(**candidate[1]), ex, state)
        self.assertFalse(any(call.args[0] == "C-670" for call in hit.call_args_list))
        self.assertEqual(world.ops, [])

    def test_unfocused_pre_iron_full_bag_uses_normal_pickup_and_clears_disposable_stack(self):
        world = CopperFurnaceWorld({"cobblestone": 320, "paper": 30 * 64})
        ex, state = world.session()
        self.assertEqual(world.inventory()["empty_slots"], 1)
        ready_copper(world, state, 2)
        self.assertEqual(list(copper_work_candidates(state, state.snapshot())), [(COPPER_BATCH, {})])
        world.items["paper"] += 64
        state.invalidate_inventory()
        state.refresh_inventory(world)
        self.assertEqual(world.inventory()["empty_slots"], 0)
        candidates = list(copper_work_candidates(state, state.snapshot()))
        self.assertEqual(candidates, [(COPPER_BATCH, {})])
        with patch("mcagent.skills.copper_smelt.card_hit") as hit:
            drive(SmeltCopper(**candidates[0][1]), ex, state)
        self.assertFalse(any(call.args[0] == "C-670" for call in hit.call_args_list))
        self.assertEqual(world.ops, [("drop", "cobblestone", 64), ("take", "copper_ingot", FURNACE)])
        self.assertEqual(state.count("copper_ingot"), 2)

    def test_held_spyglass_blocks_directed_copper_pickup_and_loading(self):
        world = CopperFurnaceWorld({"iron_pickaxe": 1, "spyglass": 1, "raw_copper": 8, "coal": 1})
        _, state = world.session()
        self.assertEqual(_work(state, state.snapshot(), target_ingots=2), (None, 0))
        ready_copper(world, state, 2)
        self.assertEqual(_work(state, state.snapshot(), target_ingots=2), (None, 0))
        self.assertEqual(_work(state, state.snapshot(), local_pickup_only=True, target_ingots=2), (None, 0))

    def test_preserves_last_portable_furnace_without_local_table_or_spare_materials(self):
        site = {(0, 63, 0): "stone", (0, 63, 1): "stone"}
        for spare, table in ((7, True), (16, False)):
            with self.subTest(spare=spare, table=table):
                world = CopperFurnaceWorld({"furnace": 1, "raw_copper": 8, "coal": 1,
                                            "cobblestone": spare},
                                           blocks={**site, **({(2, 64, 0): "crafting_table"} if table else {})})
                ex, state = world.session()
                with self.assertRaises(EnvBlocked):
                    drive(SmeltCopper(), ex, state)
                self.assertEqual(world.ops, [])
                self.assertEqual(world.calls, [])
                self.assertEqual(state.count("furnace"), 1)

    def test_crafts_extra_furnace_before_placing_and_keeps_one_for_iron(self):
        for carried in (0, 1):
            with self.subTest(carried=carried):
                world, ex, state = self.furnace_placement_site(
                    furnaces=carried, cobblestone=16, blocks={(2, 64, 0): "crafting_table"},
                )
                place = world.place

                def place_with_spare(item, pos, **kwargs):
                    self.assertEqual(world.items["furnace"], 2)
                    return place(item, pos, **kwargs)

                with patch.object(world, "place", side_effect=place_with_spare):
                    drive(SmeltCopper(), ex, state)
                self.assertEqual([op for op, _ in world.calls], ["craft"] * (2 - carried) + ["place"])
                self.assertEqual(state.count("furnace"), 1)
                self.assertEqual(state.count("cobblestone"), 8 * carried)
                self.assertEqual(lease_book_for(state).get_lease((1, 64, 0)).count, 8)

    def test_crafts_spare_furnace_and_reclaims_temporary_table_before_loading(self):
        pos = (1, 64, 0)
        for supply, count in (("crafting_table", 1), ("oak_planks", 4), ("oak_log", 1)):
            with self.subTest(supply=supply):
                world = CopperFurnaceWorld(
                    {"furnace": 1, "cobblestone": 8, "raw_copper": 8, "coal": 1, supply: count},
                    blocks={(0, 63, 0): "stone", (1, 63, 0): "stone"},
                )
                ex, state = world.session()
                drive(SmeltCopper(), ex, state)
                setup = {
                    "crafting_table": [],
                    "oak_planks": [("craft", "crafting_table")],
                    "oak_log": [("craft", "oak_planks"), ("craft", "crafting_table")],
                }[supply]
                self.assertEqual([(op, args.get("item")) for op, args in world.calls],
                                 setup + [("place", "crafting_table"), ("craft", "furnace"),
                                          ("dig", None), ("place", "furnace")])
                self.assertEqual(world.blocks[pos], "furnace")  # Only usable slot was occupied by the table.
                self.assertNotIn(pos, memo_for(state).stations("crafting_table"))
                self.assertEqual(state.count("crafting_table"), 1)
                self.assertEqual(state.count("furnace"), 1)
                self.assertEqual(state.count("cobblestone"), 0)
                self.assertEqual(world.sections["input"], [{"name": "raw_copper", "count": 8}])
                self.assertEqual(world.sections["fuel"], [{"name": "coal", "count": 1}])
                self.assertEqual(lease_book_for(state).get_lease(pos).count, 8)

    def test_reclaims_temporary_table_when_furnace_craft_fails(self):
        world, ex, state = self.furnace_placement_site(furnaces=1)
        world.items["crafting_table"] = 1
        with patch.object(world, "craft", side_effect=ApiError("need_crafting_table", "工作台窗口失败")):
            with self.assertRaises(CopperLoadSiteBlocked):
                drive(SmeltCopper(), ex, state)
        self.assertEqual(state.count("crafting_table"), 1)
        self.assertNotIn("crafting_table", world.blocks.values())
        self.assertEqual(state.count("furnace"), 1)
        self.assertEqual(world.ops, [])

    def test_aborting_after_placing_temporary_table_does_not_issue_cleanup_actions(self):
        world, ex, state = self.furnace_placement_site(furnaces=1)
        world.items["crafting_table"] = 1
        skill = SmeltCopper()
        self.assertFalse(skill.step(ex, state))
        self.assertEqual(skill.last["op"], "place")
        skill.abort()
        self.assertIn("crafting_table", world.blocks.values())
        self.assertEqual([op for op, _ in world.calls], ["place"])
        self.assertEqual(world.ops, [])

    def test_temporary_table_reclaim_stops_if_stance_becomes_unsafe_after_equip(self):
        world, ex, state = self.furnace_placement_site(furnaces=1)
        world.items.update(crafting_table=1, stone_axe=1)
        flow = SmeltCopper().run(ex, state)
        for step in flow:
            if step["op"] == "equip":
                world.st["in_water"] = True
                break
        else:
            self.fail("未走到回收工作台前的装备动作")
        with self.assertRaises(Replan):
            drive(flow, ex)
        self.assertIn("crafting_table", world.blocks.values())
        self.assertNotIn("dig", [op for op, _ in world.calls])
        self.assertEqual(state.count("furnace"), 2)
        self.assertEqual(world.ops, [])

    def test_reuses_unleased_furnace_within_eight_blocks_instead_of_crafting(self):
        for existing in (FURNACE, (6, 64, 0)):
            with self.subTest(existing=existing):
                world, ex, state = self.furnace_placement_site(furnaces=1, cobblestone=16, blocks={
                    existing: "furnace", (2, 64, 1): "crafting_table", (5, 63, 0): "stone",
                })
                drive(SmeltCopper(), ex, state)
                self.assertEqual([op for op, _ in world.calls], [] if existing == FURNACE else ["move_to"])
                self.assertEqual(state.count("furnace"), 1)
                self.assertEqual(state.count("cobblestone"), 16)
                self.assertEqual(lease_book_for(state).get_lease(existing).count, 8)

    def test_unavailable_nearby_furnace_does_not_hide_another_idle_one(self):
        for cannot_open in (False, True):
            with self.subTest(cannot_open=cannot_open):
                busy, idle = (5, 64, 0), (6, 64, 2)
                world, ex, state = self.furnace_placement_site(furnaces=1, cobblestone=16, blocks={
                    busy: "furnace", idle: "furnace", (2, 64, 1): "crafting_table",
                    (4, 63, 0): "stone", (5, 63, 2): "stone",
                })
                view = world.window_view

                def window_view(target, **kwargs):
                    if tuple(target["pos"]) == busy and cannot_open:
                        raise ApiError("no_window", "目标炉窗口打不开")
                    observed = view(target, **kwargs)
                    if tuple(target["pos"]) == busy:
                        observed["sections"]["input"] = [{"name": "beef", "count": 1}]
                    return observed

                with patch.object(world, "window_view", side_effect=window_view):
                    drive(SmeltCopper(), ex, state)
                self.assertCountEqual(world.ops, [("put", "raw_copper", idle), ("put", "coal", idle)])
                self.assertEqual(state.count("cobblestone"), 16)
                self.assertEqual(state.count("furnace"), 1)

    def test_active_copper_lease_prevents_placing_another_furnace(self):
        for pos in ((0, 64, 12), (17, 64, 0)):
            with self.subTest(pos=pos):
                world = CopperFurnaceWorld({"raw_copper": 8, "coal": 1, "furnace": 2}, blocks={
                    (0, 63, 0): "stone", (1, 63, 0): "stone", pos: "furnace",
                })
                ex, state = world.session()
                book = lease_book_for(state)
                lease = book.register_lease(pos, input_item="raw_copper", count=8, consumer=COPPER_BATCH,
                                            ready_at=math.inf)
                with self.assertRaises(Replan):
                    drive(SmeltCopper(), ex, state)
                self.assertEqual(world.calls, [])
                self.assertEqual(world.ops, [])
                self.assertEqual(book.active_leases(), [lease])
                self.assertEqual(state.count("furnace"), 2)

    def test_pickup_reclaims_empty_cold_new_or_registered_field_copper_furnace(self):
        for carried, burning, fuel, placed, camp, expected in (
            (0, False, False, True, False, True),
            (1, False, False, True, False, True),
            (2, False, False, True, False, False),
            (1, True, False, True, False, False),
            (1, False, True, True, False, False),
            (1, False, False, False, False, True),
            (1, True, False, False, False, False),
            (1, False, False, True, True, False),
            (1, False, False, False, True, False),
        ):
            with self.subTest(carried=carried, burning=burning, fuel=fuel, placed=placed, camp=camp):
                pos = (1, 64, 0) if placed else FURNACE
                world, ex, state = self.furnace_placement_site(blocks={} if placed else {pos: "furnace"})
                world.items["stone_pickaxe"] = 1
                drive(SmeltCopper(), ex, state)
                book = lease_book_for(state)
                self.assertIs(book.get_lease(pos).newly_placed, placed)
                book.get_lease(pos).ready_at = 0
                if camp:
                    memo_for(state).record_station("furnace", pos, scope="camp")
                neighbor = (pos[0] + 1, pos[1], pos[2])
                memo_for(state).record_station("blast_furnace", neighbor, scope="field")
                world.items["furnace"] = carried
                world.sections.update(input=[], output=[{"name": "copper_ingot", "count": 8}],
                                      fuel=[{"name": "coal", "count": 1}] if fuel else [])
                world.info["burning"] = burning
                steps = drive(SmeltCopper(), ex, state)

                self.assertEqual(any(step["op"] == "dig" for step in steps), expected)
                self.assertNotIn("equip", [step["op"] for step in steps])
                self.assertEqual(world.blocks.get(pos), None if expected else "furnace")
                self.assertEqual(state.count("furnace"), carried + expected)
                self.assertEqual(state.count("copper_ingot"), 8)
                self.assertIsNone(book.get_lease(pos))
                self.assertEqual(pos in memo_for(state).stations("furnace"), not expected)
                self.assertIn(neighbor, memo_for(state).stations("blast_furnace"))

    def test_pickup_does_not_dig_if_another_lease_appears_after_empty_window(self):
        world, ex, state = self.furnace_placement_site(furnaces=1, blocks={FURNACE: "furnace"})
        world.items["stone_pickaxe"] = 1
        drive(SmeltCopper(), ex, state)
        pos = FURNACE
        book = lease_book_for(state)
        book.get_lease(pos).ready_at = 0
        world.sections.update(input=[], fuel=[], output=[{"name": "copper_ingot", "count": 8}])
        world.info["burning"] = False
        flow = SmeltCopper().run(ex, state)
        next(flow)  # Original copper window.
        next(flow)  # Take the copper.
        self.assertEqual(next(flow)["op"], "window_view")  # Fresh empty window before the dig.
        replacement = book.register_lease(pos, input_item="beef", count=1)
        drive(flow, ex)
        self.assertEqual(world.blocks[pos], "furnace")
        self.assertEqual(state.count("copper_ingot"), 8)
        self.assertIs(book.get_lease(pos), replacement)

    def test_pickup_leaves_cold_field_furnace_supporting_the_player(self):
        world = CopperFurnaceWorld({"stone_pickaxe": 1}, pos=(0.5, 65, 2.5))
        ex, state = world.session()
        world.info["burning"] = False
        ready_copper(world, state)

        drive(SmeltCopper(), ex, state)

        self.assertEqual(state.count("copper_ingot"), 3)
        self.assertNotIn("dig", ex.acts)
        self.assertEqual(world.blocks[FURNACE], "furnace")
        self.assertIn(FURNACE, memo_for(state).stations("furnace"))

    def furnace_placement_site(self, furnaces=2, *, cobblestone=8, blocks=None):
        site = {(0, 63, 0): "stone", (1, 63, 0): "stone", (0, 63, 1): "stone"}
        world = CopperFurnaceWorld({"raw_copper": 8, "coal": 1, "furnace": furnaces, "cobblestone": cobblestone},
                                   blocks={**site, **(blocks or {})})
        return world, *world.session()

    def test_place_failed_uses_next_cell_and_loads_carried_furnace(self):
        world, ex, state = self.furnace_placement_site()
        world.blocks[-1, 63, 0] = "stone"
        book = lease_book_for(state)
        leased = book.register_lease((0, 64, 1), input_item="beef", count=1)
        place = world.place

        def refuse_east(item, pos, **kwargs):
            if pos == [1, 64, 0]:
                raise ApiError("place_failed", "block update timed out")
            return place(item, pos, **kwargs)

        with patch.object(world, "place", side_effect=refuse_east) as attempts:
            drive(SmeltCopper(), ex, state)

        self.assertEqual([call.args[1] for call in attempts.call_args_list], [[1, 64, 0], [-1, 64, 0]])
        self.assertCountEqual(world.ops, [("put", "raw_copper", (-1, 64, 0)), ("put", "coal", (-1, 64, 0))])
        self.assertEqual(book.get_lease((-1, 64, 0)).count, 8)
        self.assertIs(book.get_lease(leased.pos), leased)
        self.assertEqual(world.items["cobblestone"], 8)

    def test_all_placement_failures_propagate_last_error_and_keep_furnace(self):
        world, ex, state = self.furnace_placement_site()

        errors = [ApiError("place_failed", "first cell"), ApiError("place_failed", "second cell")]
        with patch.object(world, "place", side_effect=errors) as attempts:
            with self.assertRaisesRegex(Replan, "second cell") as raised:
                drive(SmeltCopper(), ex, state)

        self.assertEqual(failure(raised.exception)[0], "place_failed")
        self.assertEqual([call.args[1] for call in attempts.call_args_list], [[1, 64, 0], [0, 64, 1]])
        self.assertEqual(world.items["furnace"], 2)
        self.assertEqual(world.ops, [])

    def test_place_failed_with_furnace_already_placed_loads_it_without_spending_a_second(self):
        world, ex, state = self.furnace_placement_site(furnaces=2)
        place = world.place

        def place_without_receipt(item, pos, **kwargs):
            place(item, pos, **kwargs)
            raise ApiError("place_failed", "block update timed out")

        with patch.object(world, "place", side_effect=place_without_receipt) as attempts:
            drive(SmeltCopper(), ex, state)

        attempts.assert_called_once()
        self.assertEqual(world.items["furnace"], 1)
        self.assertEqual(lease_book_for(state).get_lease((1, 64, 0)).count, 8)

    def test_placement_safety_or_disconnect_does_not_use_another_cell(self):
        for error in (
            ApiError("not_connected", "connection lost"),
            ApiError("interrupted", "hurt", {"cause": "hurt", "inner_code": "place_failed"}),
            ApiError("place_failed", "hurt during placement", {"cause": "hurt"}),
        ):
            with self.subTest(error=error):
                world, ex, state = self.furnace_placement_site()
                with patch.object(world, "place", side_effect=error) as attempts:
                    with self.assertRaises(Replan) as raised:
                        drive(SmeltCopper(), ex, state)
                self.assertEqual(failure(raised.exception)[0], error.code)
                attempts.assert_called_once()

    def test_only_nearby_non_deferred_iron_lease_blocks_loading(self):
        for distance, deferred, allowed in ((48, None, False), (49, None, True),
                                             (16, "window", True), (16, "pickup", True)):
            with self.subTest(distance=distance, deferred=deferred):
                world = CopperFurnaceWorld({"raw_copper": 8, "coal": 1}, pos=(0, 64, 0))
                ex, state = world.session()
                book = lease_book_for(state)
                iron = book.register_lease((distance, 64, 0), input_item="raw_iron", count=6, ready_at=0)
                if deferred == "window":
                    book.record_iron_window_timeout(iron)
                elif deferred == "pickup":
                    book.record_iron_pickup_failure(iron, origin=(0, 64, 0))
                self.assertEqual(SmeltCopper().can_start(state), allowed)
                if allowed:
                    drive(SmeltCopper(), ex, state)
                    self.assertEqual(book.get_lease(FURNACE).expected_output, "copper_ingot")
                    self.assertIs(book.get_lease(iron.pos), iron)

    def test_remote_pickup_requires_clear_iron_and_day_health_and_need(self):
        for status, stock in (({"is_day": False, "time_of_day": 13000}, {}), ({"health": 8}, {}),
                              ({}, {"raw_iron": 1}), ({}, {"copper_ingot": 20})):
            with self.subTest(status=status, stock=stock):
                world = CopperFurnaceWorld(stock, pos=(12.5, 71, 8.5))
                world.st.update(status)
                ex, state = world.session()
                copper = ready_copper(world, state)
                self.assertFalse(SmeltCopper().can_start(state))
                with self.assertRaises(Replan):
                    drive(SmeltCopper(), ex, state)
                self.assertEqual(world.calls, [])
                self.assertIs(lease_book_for(state).get_lease(FURNACE), copper)

    def test_rechecks_remote_pickup_iron_priority_before_moving(self):
        world = CopperFurnaceWorld({}, pos=(12.5, 71, 8.5))
        ex, state = world.session()
        ready_copper(world, state)
        self.assertTrue(SmeltCopper().can_start(state))

        def find_stand(*args, **kwargs):
            world.items["raw_iron"] = 1
            return (0, 64, 1)

        with patch("mcagent.skills.copper_smelt._find_adjacent_stand", side_effect=find_stand):
            with self.assertRaises(Replan):
                drive(SmeltCopper(), ex, state)
        self.assertEqual(world.calls, [])
        self.assertEqual(world.ops, [])

    def test_stationary_pickup_releases_lease_even_with_pending_iron(self):
        world = CopperFurnaceWorld({"raw_iron": 6})
        world.st.update(health=8, time_of_day=13000, is_day=False)
        ex, state = world.session()
        book = lease_book_for(state)
        book.register_lease((9, 64, 2), input_item="raw_iron", count=6)
        ready_copper(world, state)
        self.assertTrue(SmeltCopper().can_start(state))
        drive(SmeltCopper(), ex, state)
        self.assertEqual(world.ops, [("take", "copper_ingot", FURNACE)])
        self.assertEqual(state.count("copper_ingot"), 3)
        self.assertIsNone(book.get_lease(FURNACE))
        self.assertFalse(any(name == "move_to" for name, _ in world.calls))

    def test_shelter_wall_defers_due_copper_until_exit(self):
        for local_only in (False, True):
            with self.subTest(local_pickup_only=local_only):
                blocks = {
                    (0, 63, -1): "stone", (0, 66, -1): "stone",
                    (0, 64, 1): "stone", (0, 65, 1): "stone",
                    (1, 63, 2): "stone", FURNACE: "furnace",
                }
                world = CopperFurnaceWorld({}, blocks=blocks, pos=(0.5, 64, -0.5))
                world.st.update(is_day=False, time_of_day=13000)
                ex, state = world.session()
                shelter = {"dim": "overworld", "pos": [0, 64, -1], "cap": [0, 66, -1], "entered_at": 5000}
                state.set_sealed_shelter(shelter)
                lease = ready_copper(world, state)
                smelt = SmeltCopper(local_pickup_only=local_only)
                now = 5000
                with patch("mcagent.skills.copper_smelt.monotonic", side_effect=lambda: now):
                    with self.assertRaisesRegex(Replan, "避难所内铜炉不可原地交互"):
                        drive(smelt, ex, state)
                    for now in (5060, 5300, 5500):
                        self.assertEqual(_work(state, state.snapshot(), local_pickup_only=local_only), (None, 0))
                    self.assertEqual(ex.acts, [])
                    self.assertIs(lease_book_for(state).get_lease(FURNACE), lease)
                    world.st["pos"] = [1.5, 64, 2.5]
                    state.set_status(world.status())
                    self.assertTrue(smelt.can_start(state))
                    drive(SmeltCopper(local_pickup_only=local_only), ex, state)
                self.assertEqual(world.ops, [("take", "copper_ingot", FURNACE)])

    def test_shelter_pickup_retry_wakes_at_deadline_or_when_furnace_becomes_a_workstation(self):
        for wake in ("deadline", "workstation", "new_shelter"):
            with self.subTest(wake=wake):
                world = CopperFurnaceWorld({}, blocks={
                    (0, 63, 0): "stone", (0, 66, 0): "stone",
                    (0, 64, 1): "stone", (0, 65, 1): "stone", FURNACE: "furnace",
                })
                world.st.update(is_day=False, time_of_day=13000)
                ex, state = world.session()
                shelter = {"dim": "overworld", "pos": [0, 64, 0], "cap": [0, 66, 0], "entered_at": 5000}
                state.set_sealed_shelter(shelter)
                ready_copper(world, state)
                now = 5000
                with patch("mcagent.skills.copper_smelt.monotonic", side_effect=lambda: now):
                    with self.assertRaisesRegex(Replan, "避难所内铜炉不可原地交互"):
                        drive(SmeltCopper(), ex, state)
                    now += 59
                    self.assertFalse(SmeltCopper().can_start(state))
                    if wake == "deadline":
                        now = 5599
                        self.assertFalse(SmeltCopper().can_start(state))
                        now = 5600
                    elif wake == "workstation":
                        state.set_sealed_shelter({**shelter, "work_stations": {"furnace": list(FURNACE)}})
                    else:
                        state.set_sealed_shelter({**shelter, "entered_at": now})
                    for y in (64, 65):
                        del world.blocks[0, y, 1]
                    world.invalidate_block_cache()
                    drive(SmeltCopper(), ex, state)
                self.assertEqual(world.ops, [("take", "copper_ingot", FURNACE)])

    def test_copper_gear_table_failure_defers_other_recipes_until_stance_stock_or_time_changes(self):
        gear_choices = [("craft_copper_gear", {"item": item}) for item in ("copper_pickaxe", "copper_boots")]
        for wake in ("move", "stock", "deadline"):
            with self.subTest(wake=wake):
                world = CopperFurnaceWorld({"copper_ingot": 4, "stick": 2}, blocks={(0, 63, 0): "stone"})
                ex, state = world.session()

                def candidates():
                    return list(copper_gear_candidates(state, state.snapshot()))

                self.assertEqual(candidates(), gear_choices)
                now = 5000
                with patch("mcagent.skills.iron_gear.time.monotonic", side_effect=lambda: now):
                    with self.assertRaisesRegex(Replan, "工作台"):
                        if wake == "stock":
                            with patch("mcagent.skills.iron_gear.ensure_crafting_table_ready",
                                       side_effect=crafting_table_unavailable()):
                                drive(CraftCopperGear(item="copper_pickaxe"), ex, state)
                        else:
                            drive(CraftCopperGear(item="copper_pickaxe"), ex, state)
                    now += 119
                    self.assertEqual(candidates(), [])
                    self.assertFalse(CraftCopperGear(item="copper_boots").can_start(state))
                    if wake == "move":
                        world.st["pos"][0] += 2
                        state.set_status(world.status())
                        self.assertEqual(candidates(), [])
                        world.st["pos"][0] += 2
                        state.set_status(world.status())
                    elif wake == "stock":
                        world.items["crafting_table"] = 1
                        state.set_inventory(world.inventory())
                    else:
                        now += 1
                    self.assertEqual(candidates(), gear_choices)

    def test_focused_iron_can_only_collect_due_copper_without_moving(self):
        for pos, obstruction in (((0.5, 64, 0.5), False), ((0.5, 64, 0.5), True),
                                 ((12.5, 64, 0.5), False)):
            with self.subTest(pos=pos, obstruction=obstruction):
                world = CopperFurnaceWorld({"raw_copper": 8, "coal": 1}, pos=pos)
                if obstruction:
                    world.blocks.update({(0, y, 1): "stone" for y in (64, 65)})
                ex, state = world.session()
                planner = RulePlanner(target_goal="smelt_iron")
                self.assertIsNone(planner.choose_proactive_survival(state))
                lease = ready_copper(world, state)
                lease.ready_at = math.inf
                self.assertIsNone(planner.choose_proactive_survival(state))
                lease.ready_at = 0
                choice = planner.choose_proactive_survival(state)
                if obstruction:
                    self.assertEqual(choice.skill.name, COPPER_BATCH)
                    with self.assertRaises(Replan):
                        drive(choice.skill, ex, state)
                    self.assertEqual(ex.acts, [])
                elif pos[0] > 10:
                    self.assertIsNone(choice)
                else:
                    self.assertEqual(choice.skill.name, COPPER_BATCH)
                    drive(choice.skill, ex, state)
                    self.assertEqual(world.ops, [("take", "copper_ingot", FURNACE)])
                self.assertFalse(any(name == "move_to" for name, _ in world.calls))

    def test_active_campaign_objective_does_not_start_copper_before_iron(self):
        world = CopperFurnaceWorld({"raw_copper": 8, "coal": 1, "stone_pickaxe": 1})
        _, state = world.session()
        planner = CampaignPlanner(strategy="rule", ledger=(replace(GOAL_MAP["smelt_iron"], prereq_goals=()),))
        planner.set_objective(Objective("smelt_iron", 300, "继续炼铁", "rule", 0))
        choice = planner.select(state, [])
        self.assertEqual(choice.objective.goal_id, "smelt_iron")
        self.assertEqual(choice.skill.name, "smelt_iron")

    def test_core_targets_and_iron_equipment_skip_general_copper_work(self):
        for target, piece in (("mine_diamond", None), ("shiny_gear", None), (None, "iron_pickaxe"),
                              (None, "iron_boots")):
            with self.subTest(target=target, piece=piece):
                world = CopperFurnaceWorld({"raw_copper": 8, "coal": 1})
                if piece:
                    world.items[piece] = 1
                _, state = world.session()
                planner = RulePlanner(target_goal=target)
                self.assertIsNone(planner._choose_copper_work(state, state.snapshot()))
                ready_copper(world, state)
                choice = planner._choose_copper_work(state, state.snapshot())
                if target:
                    self.assertIsNone(choice)
                else:
                    self.assertEqual(choice.skill.args, {"local_pickup_only": True, "target_ingots": 2})

    def test_focused_iron_pickup_does_not_handoff_to_a_new_copper_batch(self):
        world = CopperFurnaceWorld({"raw_copper": 8, "coal": 1})
        ex, state = world.session()
        world.info.update(burning=True, fuel_left=0.75)
        world.sections["output"] = [{"name": "iron_ingot", "count": 1}]
        book = lease_book_for(state)
        book.register_lease(FURNACE, input_item="raw_iron", count=1, ready_at=0, burn_fuel="coal")
        planner = CampaignPlanner(strategy="legacy", target_goal="smelt_iron")
        choice = planner.select(state, [])
        self.assertEqual(choice.skill.name, "smelt_iron")
        drive(choice.skill, ex, state)
        self.assertEqual(world.ops, [("take", "iron_ingot", FURNACE)])
        self.assertIsNone(book.get_lease(FURNACE))
        self.assertEqual(state.count("raw_copper"), 8)

    def test_pickup_waits_for_dry_landing_but_not_for_water(self):
        for hazard in ({}, {"in_water": True}, {"submerged": True}):
            with self.subTest(hazard=hazard):
                world = CopperFurnaceWorld({}, pos=(12.5, 64, 0.5))
                ex, state = world.session()
                lease = ready_copper(world, state)
                status_reads = 0
                read_status = world.status

                def status():
                    nonlocal status_reads
                    st = read_status()
                    if world.calls and world.calls[-1][0] == "move_to":
                        status_reads += 1
                        if status_reads <= 2:
                            st["pos"][1] += 0.9
                            st.update(on_ground=False, **hazard)
                    return st

                with patch.object(world, "status", side_effect=status), \
                        patch("mcagent.skills.field.time.sleep") as sleep:
                    if hazard:
                        with self.assertRaisesRegex(Replan, "铜炉回收站位不安全"):
                            drive(SmeltCopper(), ex, state)
                        sleep.assert_not_called()
                    else:
                        drive(SmeltCopper(), ex, state)

                if hazard:
                    self.assertEqual(ex.acts, ["move_to"])
                    self.assertIs(lease_book_for(state).get_lease(FURNACE), lease)
                else:
                    self.assertEqual(state.count("copper_ingot"), 3)
                    self.assertIsNone(lease_book_for(state).get_lease(FURNACE))

    def test_load_waits_for_dry_landing_before_deposit(self):
        world = CopperFurnaceWorld({"raw_copper": 8, "coal": 1})
        ex, state = world.session()
        flow = SmeltCopper().run(ex, state)
        self.assertEqual(next(flow)["op"], "window_view")
        world.st.update(pos=[0.5, 64.9, 0.5], on_ground=False)

        def land(_delay):
            world.st.update(pos=[0.5, 64, 0.5], on_ground=True)

        with patch("mcagent.skills.field.time.sleep", side_effect=land):
            drive(flow, ex)
        self.assertEqual(world.sections["input"], [{"name": "raw_copper", "count": 8}])
        self.assertEqual(lease_book_for(state).get_lease(FURNACE).count, 8)

    def test_pickup_skips_vine_occluded_stand_and_waits_for_exact_landing(self):
        blocks = {
            FURNACE: "furnace", (8, 63, 2): "stone",
            (1, 63, 2): "stone", (1, 64, 2): "vine", (1, 65, 2): "vine",
            (-1, 63, 2): "stone",
        }
        world = CopperFurnaceWorld({}, blocks=blocks, pos=(8.5, 64, 2.5))
        ex, state = world.session()
        ready_copper(world, state)

        def move(*_xz, pos, rng, **kwargs):
            # Range 1 can report success next to the requested cell, before landing.
            dest = list(pos) if rng == 0 else [pos[0] + 1, pos[1] + 0.4, pos[2]]
            world.st.update(pos=dest, on_ground=False)
            return {"pos": dest}

        def land(_delay):
            world.st["on_ground"] = True

        with patch.object(world, "move_to", side_effect=move) as request, \
                patch("mcagent.skills.field.time.sleep", side_effect=land):
            drive(SmeltCopper(), ex, state)
        self.assertEqual(request.call_args.kwargs["pos"], [-0.5, 64, 2.5])
        self.assertEqual(request.call_args.kwargs["rng"], 0)
        self.assertEqual(world.ops, [("take", "copper_ingot", FURNACE)])

    def test_pickup_never_moves_to_furnace_without_a_visible_stand(self):
        blocks = {
            FURNACE: "furnace", (8, 63, 2): "stone",
            (1, 63, 2): "stone", (1, 64, 2): "vine", (1, 65, 2): "vine",
        }
        world = CopperFurnaceWorld({}, blocks=blocks, pos=(8.5, 64, 2.5))
        ex, state = world.session()
        lease = ready_copper(world, state)

        with self.assertRaises(Replan):
            drive(SmeltCopper(), ex, state)
        self.assertEqual(ex.acts, [])
        self.assertIs(lease_book_for(state).get_lease(FURNACE), lease)
        self.assertFalse(SmeltCopper().can_start(state))

    def test_first_path_not_found_blocks_remote_pickup_even_after_240_seconds(self):
        world = CopperFurnaceWorld({}, pos=(40.5, 64, 0.5))
        ex, state = world.session()
        ready_copper(world, state)
        planner = RulePlanner()
        now = 5000

        with patch("mcagent.skills.copper_smelt.monotonic", side_effect=lambda: now), \
                patch.object(world, "move_to", side_effect=ApiError("path_not_found", "no path")) as move:
            choice = planner._choose_copper_work(state, state.snapshot())
            self.assertEqual(choice.skill.name, COPPER_BATCH)
            with self.assertRaises(Replan) as blocked:
                drive(choice.skill, ex, state)
            self.assertEqual(failure(blocked.exception)[0], "path_not_found")

            world.st["pos"][0] += 4
            state.set_status(world.status())
            for elapsed in (0, 100, 240, 299):
                with self.subTest(elapsed=elapsed):
                    now = 5000 + elapsed
                    self.assertIsNone(planner._choose_copper_work(state, state.snapshot()))
            move.assert_called_once()

        with patch("mcagent.skills.copper_smelt.monotonic", return_value=5300):
            drive(SmeltCopper(), ex, state)
        self.assertEqual(world.ops, [("take", "copper_ingot", FURNACE)])

    def test_failed_pickup_routes_escalate_furnace_wide_across_expiry(self):
        for code in ("stalled", "path_not_found", None):
            with self.subTest(code=code):
                world = CopperFurnaceWorld({}, pos=(12.5, 64, 0.5))
                ex, state = world.session()
                lease = ready_copper(world, state)
                planner = RulePlanner()
                now = 5000

                def miss(*args, **kwargs):
                    world.st["pos"][0] += 2
                    if code is None:
                        return {"pos": list(world.st["pos"])}
                    raise ApiError(code, "stalled_early" if code == "stalled" else "no path")

                with patch("mcagent.skills.copper_smelt.monotonic", side_effect=lambda: now), \
                        patch.object(world, "move_to", side_effect=miss) as move:
                    for attempt, delay in enumerate((300, 600, 1200), start=1):
                        choice = planner._choose_copper_work(state, state.snapshot())
                        self.assertEqual(choice.skill.name, COPPER_BATCH)
                        with self.assertRaisesRegex(Replan, "铜炉移动结束但未进入交互距离" if code is None else "."):
                            drive(choice.skill, ex, state)
                        world.st["pos"][0] += 1  # A different origin must not bypass this furnace's backoff.
                        state.set_status(world.status())
                        now += delay - 1
                        self.assertIsNone(planner._choose_copper_work(state, state.snapshot()))
                        self.assertEqual(move.call_count, attempt)
                        self.assertIs(lease_book_for(state).get_lease(FURNACE), lease)
                        now += 1
                    self.assertTrue(SmeltCopper().can_start(state))

    def test_two_failed_pickup_rechecks_defer_the_same_furnace_for_600_seconds(self):
        origin = (12.5, 64, 0.5)
        for unsafe in (True, False):
            with self.subTest(unsafe=unsafe):
                world = CopperFurnaceWorld({}, pos=origin)
                ex, state = world.session()
                ready_copper(world, state)
                now = 5000
                with patch("mcagent.skills.copper_smelt.monotonic", side_effect=lambda: now):
                    for attempt in range(2):
                        world.st.update(pos=list(origin), in_water=False)
                        state.set_status(world.status())
                        self.assertTrue(SmeltCopper().can_start(state))
                        flow = SmeltCopper().run(ex, state)
                        self.assertEqual(next(flow)["op"], "move_to")
                        if unsafe:
                            world.st["in_water"] = True
                        else:
                            self.assertEqual(next(flow)["op"], "window_view")
                            world.st["pos"] = [6.5, 64, 0.5]  # Displaced beyond reach after opening.
                        with self.assertRaises(Replan):
                            drive(flow, ex)
                        self.assertEqual(world.ops, [])

                        if attempt == 0:
                            now += 299
                            state.set_status({**world.status(), "pos": [13.5, 64, 0.5], "in_water": False})
                            self.assertFalse(SmeltCopper().can_start(state))
                            now += 1

                    world.st.update(pos=[13.5, 64, 0.5], in_water=False)
                    state.set_status(world.status())
                    now += 599
                    self.assertFalse(SmeltCopper().can_start(state))
                    now += 1
                    self.assertTrue(SmeltCopper().can_start(state))
                    drive(SmeltCopper(), ex, state)
                    self.assertEqual(state.count("copper_ingot"), 3)

    def test_first_table_miss_blocks_loading_until_table_stock_or_deadline(self):
        for wake in ("table", "planks", "log", "deadline"):
            with self.subTest(wake=wake):
                world, ex, state = self.furnace_placement_site(furnaces=1, cobblestone=16)
                world.items["oak_planks"] = 3
                state.set_inventory(world.inventory())
                now = 5000

                with patch("mcagent.skills.copper_smelt.monotonic", side_effect=lambda: now):
                    with self.assertRaisesRegex(CopperLoadSiteBlocked, "没有找到已核实可达的工作台"):
                        drive(SmeltCopper(), ex, state)
                    self.assertEqual(_work(state, state.snapshot()), (None, 0))
                    world.items["birch_planks"] = 1
                    state.set_inventory(world.inventory())
                    self.assertEqual(_work(state, state.snapshot()), (None, 0))
                    world.st["pos"][0] += 6
                    state.set_status(world.status())
                    self.assertEqual(_work(state, state.snapshot()), (None, 0))

                    if wake == "table":
                        world.items["crafting_table"] = 1
                        state.set_inventory(world.inventory())
                    elif wake == "planks":
                        world.items["oak_planks"] += 1
                        state.set_inventory(world.inventory())
                    elif wake == "log":
                        world.items["oak_log"] = 1
                        state.set_inventory(world.inventory())
                    else:
                        now += 29
                        self.assertEqual(_work(state, state.snapshot()), (None, 0))
                        now += 1
                    self.assertEqual(_work(state, state.snapshot()), (None, 8))

    def test_table_miss_covers_16_horizontal_cells_only_without_supplies(self):
        for planks, height, expected in ((0, 16, ((12, 0), (16, 0), (17, 8))),
                                         (4, 0, ((11, 0), (12, 8)))):
            with self.subTest(planks=planks):
                world, ex, state = self.furnace_placement_site(furnaces=1, cobblestone=16)
                world.items["oak_planks"] = planks
                state.set_inventory(world.inventory())
                with patch("mcagent.skills.copper_smelt.monotonic", return_value=5000), \
                        patch.object(world, "place", side_effect=ApiError("place_failed", "工作台放置失败")):
                    with self.assertRaisesRegex(CopperLoadSiteBlocked, "没有找到已核实可达的工作台"):
                        drive(SmeltCopper(), ex, state)

                    x, y, z = world.st["pos"]
                    for distance, raw in expected:
                        world.st["pos"] = [x + distance, y + height, z]
                        state.set_status(world.status())
                        self.assertEqual(_work(state, state.snapshot()), (None, raw), distance)

    def test_two_failed_table_setups_with_planks_defer_the_load_stance_for_180_seconds(self):
        for table in (False, True):
            with self.subTest(failed_route=table):
                site = {(0, 63, 0): "stone", (0, 63, 1): "stone"}
                world = CopperFurnaceWorld(
                    {"raw_copper": 8, "coal": 1, "cobblestone": 16, "oak_planks": 4}, blocks=site,
                )
                if table:
                    world.blocks[(8, 64, 0)] = "crafting_table"
                ex, state = world.session()
                planner = RulePlanner()
                now = 5000
                with patch("mcagent.skills.copper_smelt.monotonic", side_effect=lambda: now), \
                        patch.object(world, "move_to", side_effect=ApiError("stalled", "stalled_early")), \
                        patch.object(world, "place", side_effect=ApiError("place_failed", "工作台放置失败")):
                    for attempt in range(2):
                        choice = planner._choose_copper_work(state, state.snapshot())
                        self.assertEqual(choice.skill.name, COPPER_BATCH)
                        with self.assertRaises(EnvBlocked) as blocked:
                            drive(choice.skill, ex, state)
                        planner.record_environment_block(choice.skill, blocked.exception, state)
                        if attempt == 0:
                            now += 30
                    now += 179
                    self.assertIsNone(planner._choose_copper_work(state, state.snapshot()))
                    self.assertEqual(world.ops, [])
                    now += 1
                    self.assertTrue(SmeltCopper().can_start(state))

    def test_two_table_misses_at_different_sites_require_time_and_relocation_or_supplies(self):
        for supply, count in ((None, 0), ("crafting_table", 1), ("oak_planks", 4)):
            with self.subTest(supply=supply):
                world, ex, state = self.furnace_placement_site(
                    furnaces=1, cobblestone=16, blocks={(x, 63, 0): "stone" for x in range(17, 19)},
                )
                planner = RulePlanner()
                now = 5000

                def move(x):
                    world.st["pos"][0] = x + 0.5
                    state.set_status(world.status())

                def choose():
                    return planner._choose_copper_work(state, state.snapshot())

                with patch("mcagent.skills.copper_smelt.monotonic", side_effect=lambda: now):
                    for x in (0, 17):  # The second miss is outside the first search radius.
                        move(x)
                        choice = choose()
                        self.assertIsNotNone(choice)
                        self.assertEqual(choice.skill.name, COPPER_BATCH)
                        with self.assertRaisesRegex(CopperLoadSiteBlocked, "没有找到已核实可达的工作台") as blocked:
                            drive(choice.skill, ex, state)
                        planner.record_environment_block(choice.skill, blocked.exception, state)

                    now += 179
                    move(34)
                    self.assertIsNone(choose())  # Moving away alone does not wake the repeated miss.
                    move(33)
                    if supply is None:
                        now += 1
                        self.assertIsNone(choose())  # Exactly 16 cells away, even after the deadline.
                        move(34)
                        self.assertTrue(SmeltCopper().can_start(state))
                    else:
                        self.assertIsNone(choose())
                        world.items[supply] = count
                        state.set_inventory(world.inventory())
                        self.assertTrue(SmeltCopper().can_start(state))
                        del world.items[supply]
                        state.set_inventory(world.inventory())

                    move(17)
                    self.assertTrue(SmeltCopper().can_start(state))  # A released backoff stays released.

    def test_full_bag_pickup_uses_one_confirmed_slot_without_spending_iron_supplies(self):
        lane_pack = {"cobblestone": 864, "dirt": 157, "diorite": 19, "granite": 22,
                     "raw_copper": 82, "furnace": 1, "coal": 4, "raw_iron": 6, "birch_log": 9}
        world = CopperFurnaceWorld({**lane_pack, "paper": 11 * 64})
        ex, state = world.session()
        self.assertEqual(world.inventory()["empty_slots"], 0)
        ready_copper(world, state)
        drive(SmeltCopper(), ex, state)
        drop, take = world.ops
        self.assertEqual(drop[0], "drop")
        self.assertIn(drop[1], {"cobblestone", "dirt", "diorite", "granite"})
        self.assertEqual(take, ("take", "copper_ingot", FURNACE))
        self.assertEqual(state.count("copper_ingot"), 3)
        self.assertEqual(world.inventory()["empty_slots"], 0)
        for item in ("raw_copper", "furnace", "coal", "raw_iron", "birch_log"):
            self.assertEqual(state.count(item), lane_pack[item])
        self.assertIsNone(lease_book_for(state).get_lease(FURNACE))

    def test_full_bag_without_safe_discard_leaves_output_and_lease(self):
        world = CopperFurnaceWorld({"paper": 36 * 64})
        ex, state = world.session()
        lease = ready_copper(world, state)
        with self.assertRaises(Replan):
            drive(SmeltCopper(), ex, state)
        self.assertEqual(world.ops, [])
        self.assertIs(lease_book_for(state).get_lease(FURNACE), lease)
        self.assertFalse(SmeltCopper().can_start(state))

    def test_rechecks_demand_after_fuel_put(self):
        world = CopperFurnaceWorld({"raw_copper": 64, "copper_ingot": 15, "coal": 1})
        ex, state = world.session()
        flow = SmeltCopper().run(ex, state)
        self.assertEqual(next(flow)["op"], "window_view")
        self.assertEqual(next(flow)["op"], "window_act")
        world.items["copper_ingot"] = 20
        with self.assertRaises(Replan):
            drive(flow, ex)
        self.assertEqual(world.ops, [("put", "coal", FURNACE)])
        self.assertIsNone(lease_book_for(state).get_lease(FURNACE))

    def test_planner_wakes_protected_load_site_on_replacement_stock(self):
        world = CopperFurnaceWorld({"furnace": 1, "raw_copper": 6, "coal": 1},
                                   blocks={(0, 63, 0): "stone", (0, 63, 1): "stone"})
        ex, state = world.session()
        # Exercise copper's worksite wake without a pending downstream mining goal.
        planner = CampaignPlanner(strategy="legacy", ledger=(GOAL_MAP["iron_tools"],))
        planner.rules.completed_advancements.add("minecraft:story/iron_tools")
        choice = planner.select(state, [])
        self.assertEqual(choice.skill.name, COPPER_BATCH)
        with self.assertRaises(EnvBlocked) as blocked:
            drive(choice.skill, ex, state)
        planner.record_environment_block(choice.skill, blocked.exception, state)
        world.items["stick"] = 8
        state.set_inventory(world.inventory())
        self.assertNotEqual(planner.select(state, []).skill.name, COPPER_BATCH)
        world.items["cobblestone"] = 8
        state.set_inventory(world.inventory())
        self.assertEqual(planner.select(state, []).skill.name, COPPER_BATCH)

    def test_take_final_iron_then_load_copper_on_remaining_heat(self):
        for ingots, copper_loaded in ((0, True), (20, False)):
            with self.subTest(ingots=ingots):
                world = CopperFurnaceWorld({"raw_iron": 1, "raw_copper": 4, "coal": 1, "copper_ingot": ingots})
                ex, state = world.session()
                self.assertFalse(SmeltCopper().can_start(state))
                drive(SmeltIron(count=1), ex, state)
                expected = [("put", "raw_iron", FURNACE), ("put", "coal", FURNACE), ("take", "iron_ingot", FURNACE)]
                lease = lease_book_for(state).get_lease(FURNACE)
                if copper_loaded:
                    expected.append(("put", "raw_copper", FURNACE))
                    self.assertEqual((lease.consumer, lease.count), (COPPER_BATCH, 4))
                else:
                    self.assertIsNone(lease)
                    self.assertEqual(state.count("raw_copper"), 4)
                self.assertEqual(world.ops, expected)
                self.assertEqual((state.count("iron_ingot"), state.count("copper_ingot")), (1, ingots))

    def test_iron_handoff_does_not_start_second_nearby_copper_lease(self):
        world = CopperFurnaceWorld({"raw_iron": 1, "raw_copper": 4, "coal": 1})
        ex, state = world.session()
        book = lease_book_for(state)
        copper = book.register_lease((6, 64, 0), input_item="raw_copper", count=3, consumer=COPPER_BATCH,
                                     ready_at=math.inf)
        drive(SmeltIron(count=1), ex, state)
        self.assertEqual(world.ops, [("put", "raw_iron", FURNACE), ("put", "coal", FURNACE),
                                     ("take", "iron_ingot", FURNACE)])
        self.assertEqual(book.active_leases(), [copper])
        self.assertEqual(state.count("iron_ingot"), 1)

    def test_long_iron_trip_hands_same_furnace_to_copper_after_final_pickup(self):
        world = CopperFurnaceWorld({
            "raw_iron": LONG_TRIP_COUNT, "raw_copper": 4, "coal": 2, "stone_pickaxe": 1,
        })
        ex, state = world.session()
        with patch.object(SmeltIron, "prospecting_cooling", return_value=False):
            steps = drive(SmeltIron(count=LONG_TRIP_COUNT), ex, state)
        self.assertTrue(any(step["op"] == "smelt_lease_started" for step in steps))
        self.assertEqual(world.ops, [("put", "raw_iron", FURNACE), ("put", "coal", FURNACE),
                                     ("take", "iron_ingot", FURNACE), ("put", "raw_copper", FURNACE)])
        self.assertEqual(state.count("iron_ingot"), LONG_TRIP_COUNT)
        lease = lease_book_for(state).get_lease(FURNACE)
        self.assertIsNotNone(lease)
        self.assertEqual((lease.consumer, lease.count), (COPPER_BATCH, 4))
        self.assertFalse(any(name == "move_to" for name, _ in world.calls))

    def test_new_iron_preempts_unfinished_copper_batch_without_more_fuel(self):
        world = CopperFurnaceWorld({"raw_copper": 4, "coal": 1, "furnace": 1})
        ex, state = world.session()
        drive(SmeltCopper(), ex, state)
        world.sections["fuel"].clear()
        world.info.update(burning=True, fuel_left=0.75)
        world.sections["input"][0]["count"] = 3
        world.sections["output"] = [{"name": "copper_ingot", "count": 1}]
        world.items["raw_iron"] = 1
        state.set_inventory(world.inventory())
        drive(SmeltIron(count=1), ex, state)
        self.assertEqual(world.ops[-4:], [("take", "raw_copper", FURNACE), ("take", "copper_ingot", FURNACE),
                                         ("put", "raw_iron", FURNACE), ("take", "iron_ingot", FURNACE)])
        self.assertIsNone(lease_book_for(state).get_lease(FURNACE))
        self.assertEqual(state.count("iron_ingot"), 1)
