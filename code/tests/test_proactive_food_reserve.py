"""Regression tests for proactive food reserve upgrade (48m scan, surface foraging stride, pre-mine food gate)."""
from __future__ import annotations

import math
import unittest
from unittest.mock import patch

from mcagent.client import ApiError
from mcagent.loop.engine import LoopConfig, MainLoop
from mcagent.loop.goals import GOAL_MAP
from mcagent.loop.policy import CampaignPlanner, PlanDecision, RulePlanner
from mcagent.planner.skill_choice import validate_choice
from mcagent.runtime import EnvBlocked, RuntimeConfig, State
from mcagent.skills import make
from mcagent.skills.base import _COOLDOWN
from mcagent.skills.field import scan_entities
from mcagent.skills.furnace_lease import lease_book_for
from mcagent.skills.survival_food import (
    TWO_DAY_FOOD_RESTORE,
    can_prepare_food_furnace,
    cooked_food_restore,
    effective_food_restore,
    inventory_food_restore,
)
from mcagent.skills.testing import GridWorld, drive
from mcagent.skills.world_memo import memo_for, reset_all_world_memos


class _ForageFoodWorld(GridWorld):
    def __init__(self, *, pos=(0.5, 64.0, 0.5), items=None, blocks=None, entities=None, is_day=True):
        super().__init__(pos=list(pos), blocks=blocks or {}, items=items or {})
        self.st.update(dimension="overworld", ready=True, alive=True, on_ground=True, health=20.0, food=20.0, is_day=is_day)
        self.entities = [dict(e) for e in (entities or [])]
        self.entity_radii: list[int] = []
        self.moves: list[list[float]] = []

    def session(self):
        ex, state = super().session()
        state.completed_advancements.add("minecraft:husbandry/breed_an_animal")
        return ex, state

    def get_entities(self, radius=32, types=None):
        self.entity_radii.append(int(radius))
        px, py, pz = self.st["pos"]
        hits = []
        for e in self.entities:
            if e.get("alive") is False:
                continue
            d = math.dist((px, py, pz), e["pos"])
            if d <= float(radius):
                hits.append(dict(e))
        return {"ready": True, "entities": hits}

    def find_blocks(self, types=None, radius=32, limit=32, **kwargs):
        wanted = set(types or [])
        px, py, pz = self.st["pos"]
        hits = []
        for (bx, by, bz), name in self.blocks.items():
            if wanted and name not in wanted:
                continue
            d = math.dist((px, py, pz), (bx + 0.5, by + 0.5, bz + 0.5))
            if d <= float(radius):
                hits.append({"name": name, "pos": [bx, by, bz], "distance": round(d, 2)})
        hits.sort(key=lambda h: h["distance"])
        return {"ready": True, "blocks": hits[: int(limit)]}

    def move_to(self, x=None, z=None, y=None, entity_id=None, rng=1, pos=None, timeout=None, *, stop_on=None):
        dest = list(pos) if pos is not None else [x, y, z]
        self.moves.append(dest)
        self.st["pos"] = [float(dest[0]), float(dest[1]), float(dest[2])]
        return {"pos": list(self.st["pos"])}

    def attack(self, entity_id, timeout_ms=None, max_hits=6, **kwargs):
        for e in self.entities:
            if e["id"] == entity_id:
                e["alive"] = False
                self.items["beef"] = self.items.get("beef", 0) + 3
                return {"hits": 2, "killed": True}
        return {"hits": 0}


class TestProactiveFoodReserve(unittest.TestCase):
    def setUp(self):
        reset_all_world_memos()

    def tearDown(self):
        reset_all_world_memos()

    def test_gather_food_scans_48_blocks_and_hunts_distant_animal(self):
        w = _ForageFoodWorld(
            items={"stone_sword": 1},
            entities=[{"id": 101, "type": "animal", "name": "cow", "pos": [40.5, 64.0, 0.5], "health": 10, "alive": True}],
        )
        ex, st = w.session()
        skill = make("gather_food", {"target_restore": 8, "cook": False})
        drive(skill, ex, st)
        self.assertTrue(any(r >= 48 for r in w.entity_radii), f"expected radius>=48 scan, got {w.entity_radii}")
        self.assertGreaterEqual(inventory_food_restore(st), 8)

    def test_gather_food_forages_outward_to_new_clearing_when_local_empty(self):
        # Cow is 58m away (outside 48m from origin, inside 48m from clearing at x=24)
        w = _ForageFoodWorld(
            items={"stone_sword": 1},
            blocks={(24, 63, 0): "grass_block", (24, 64, 0): "air", (24, 65, 0): "air"},
            entities=[{"id": 202, "type": "animal", "name": "cow", "pos": [58.5, 64.0, 0.5], "health": 10, "alive": True}],
        )
        w.st["food"] = 17
        ex, st = w.session()
        skill = make("gather_food", {"target_restore": 8, "cook": False})
        drive(skill, ex, st)
        self.assertGreaterEqual(inventory_food_restore(st), 8)
        self.assertTrue(any(m[0] >= 20.0 for m in w.moves), f"expected outward forage stride, got {w.moves}")

    def test_preventive_gather_scans_locally_without_walking_to_new_clearing(self):
        world = _ForageFoodWorld(items={"stone_sword": 1}, blocks={(24, 63, 0): "grass_block"})
        world.st.update(food=18, health=18)
        ex, state = world.session()

        with self.assertRaises(EnvBlocked) as blocked:
            drive(make("gather_food", {"cook": False}), ex, state)

        self.assertEqual(blocked.exception.missing_predicate, "food_source")
        self.assertIn(48, world.entity_radii)
        self.assertFalse(world.moves)

    def test_recent_food_source_failure_skips_stride_even_when_hurt_after_relocation(self):
        world = _ForageFoodWorld(
            items={"stone_sword": 1},
            blocks={(72, 63, 0): "grass_block"},
            entities=[{"id": 203, "type": "animal", "name": "cow", "pos": [106.5, 64.0, 0.5], "alive": True}],
        )
        ex, state = world.session()
        args = {"target_restore": 8, "cook": False}
        now = 100.0
        with (
            patch("mcagent.skills.survival_food.monotonic", lambda: now),
            patch("mcagent.skills.food_forage.monotonic", lambda: now),
        ):
            with self.assertRaises(EnvBlocked):
                drive(make("gather_food", args), ex, state)

            world.st.update(pos=[48.5, 64.0, 0.5], health=17)
            world.entity_radii.clear()
            now = 219.0
            with self.assertRaises(EnvBlocked) as blocked:
                drive(make("gather_food", args), ex, state)
            self.assertEqual(blocked.exception.missing_predicate, "food_source")
            self.assertIn(48, world.entity_radii)
            self.assertFalse(world.moves)

            now = 339.0
            drive(make("gather_food", args), ex, state)
            self.assertGreaterEqual(inventory_food_restore(state), 8)

    def test_food_source_block_wakes_at_48_blocks_not_at_chunk_boundaries(self):
        world = _ForageFoodWorld(pos=(15.5, 64.0, 15.5), items={"stone_sword": 1})
        ex, state = world.session()
        planner = CampaignPlanner(mode="focus", focus_skill="gather_food")
        planner.rules.completed_advancements.add("minecraft:story/smelt_iron")
        skill = planner.select(state, []).skill
        with self.assertRaises(EnvBlocked) as blocked:
            drive(skill, ex, state)
        planner.record_environment_block(skill, blocked.exception, state)

        for x, z in ((16.5, 15.5), (32.5, 15.5), (48.5, 48.5), (63.499, 15.5)):
            with self.subTest(x=x, z=z):
                state.set_status({**state.snapshot(), "pos": [x, 64.0, z]})
                self.assertIsNone(planner.select(state, []).skill)
                self.assertIsNone(planner.rules.choose_proactive_survival(state))

        state.set_status({**state.snapshot(), "pos": [63.5, 64.0, 15.5]})
        self.assertEqual(planner.select(state, []).skill.name, "gather_food")
        self.assertEqual(planner.rules.choose_proactive_survival(state).skill.name, "gather_food")

    def test_food_source_wakes_when_new_roadside_prey_comes_near(self):
        now = 0.0
        world = _ForageFoodWorld(items={"stone_sword": 1})
        world.st.update(food=7, health=13)
        ex, state = world.session()
        planner = CampaignPlanner(mode="focus", focus_skill="gather_food", clock=lambda: now)
        with patch("time.monotonic", lambda: now):
            skill = planner.select(state, []).skill
            with self.assertRaises(EnvBlocked) as blocked:
                drive(skill, ex, state)
            self.assertEqual(blocked.exception.wake_on, "food_source_moved")
            planner.record_environment_block(skill, blocked.exception, state)
            self.assertIsNone(planner.select(state, []).skill)

            # The one startup retry still sees nothing. The next wake must come from evidence.
            now = 5.0
            retry = planner.select(state, []).skill
            self.assertIsNotNone(retry)
            with self.assertRaises(EnvBlocked) as still_empty:
                drive(retry, ex, state)
            planner.record_environment_block(retry, still_empty.exception, state)

            now = 9.999
            # C-1549：沿途扫描新登记的食源动物地标在 64 格内即算证据；这里把远点放到 64 格外，
            # 仍验证「远猎物本身不足以在 24 格外唤醒」。
            world.entities = [{"id": 19, "type": "animal", "name": "sheep", "pos": [80.5, 64.0, 0.5]}]
            loop = MainLoop(world, state, ex, planner, config=LoopConfig(), log=lambda _: None)
            loop._maybe_roadside_scan(force=True)
            self.assertIsNone(planner.select(state, []).skill)

            now = 10.0
            self.assertIsNone(planner.select(state, []).skill)
            now = 10.1
            world.entities[0]["pos"][0] = 24.5
            loop._maybe_roadside_scan(force=True)
            retry = planner.select(state, []).skill
            self.assertIsNotNone(retry)
            drive(retry, ex, state)
            self.assertGreater(inventory_food_restore(state), 0)

    def test_startup_empty_scan_only_retries_once_without_evidence(self):
        now = 0.0
        world = _ForageFoodWorld(items={"stone_sword": 1})
        world.st.update(food=7, health=13)
        ex, state = world.session()
        # Time waiting for ready is not part of the startup window.
        planner = CampaignPlanner(mode="focus", focus_skill="gather_food", clock=lambda: now)
        now = 60.0
        for failure_at in (61.0, 66.0):
            skill = planner.select(state, []).skill
            self.assertIsNotNone(skill)
            now = failure_at
            with self.assertRaises(EnvBlocked) as blocked:
                drive(skill, ex, state)
            planner.record_environment_block(skill, blocked.exception, state)
            self.assertIsNone(planner.select(state, []).skill)
            now += 4.999
            self.assertIsNone(planner.select(state, []).skill)
            now = failure_at + 5.0
        self.assertIsNone(planner.select(state, []).skill)

    def test_nonempty_food_miss_needs_new_in_range_adult_prey_or_new_food(self):
        now = 0.0
        world = _ForageFoodWorld(items={"stone_sword": 1})
        ex, state = world.session()
        planner = CampaignPlanner(mode="focus", focus_skill="gather_food", clock=lambda: now)
        known = {"id": 19, "type": "animal", "name": "sheep", "pos": [32.5, 64.0, 0.5]}
        world.entities = [known, {"id": 20, "type": "hostile", "name": "zombie", "pos": [33.5, 64.0, 0.5]}]
        with patch("time.monotonic", lambda: now):
            skill = planner.select(state, []).skill
            now = 1.0
            with self.assertRaises(EnvBlocked) as blocked:
                drive(skill, ex, state)
            planner.record_environment_block(skill, blocked.exception, state)

            now = 6.0
            world.entities = [known, dict(known, id=21, baby=True), dict(known, id=22, pos=[49.5, 64.0, 0.5])]
            scan_entities(ex, state, radius=64)
            self.assertIsNone(planner.select(state, []).skill)
            world.items["coal"] = 1
            state.set_inventory(world.inventory())
            self.assertIsNone(planner.select(state, []).skill)
            world.items["bread"] = 1
            state.set_inventory(world.inventory())
            self.assertIsNotNone(planner.select(state, []).skill)

    def test_food_source_hold_logs_only_on_actual_chunk_changes(self):
        now = 0.0
        world = _ForageFoodWorld(pos=(15.5, 64.0, 0.5), items={"stone_sword": 1})
        ex, state = world.session()
        planner = CampaignPlanner(mode="focus", focus_skill="gather_food", clock=lambda: now)
        skill = planner.select(state, []).skill
        now = 10.0
        with self.assertRaises(EnvBlocked) as blocked:
            drive(skill, ex, state)
        planner.record_environment_block(skill, blocked.exception, state)

        with patch("mcagent.loop.policy.card_hit") as hit:
            # Cross three times outside the original chunk, always within the 16-block wake distance.
            for x, z in ((16.5, .5), (16.5, .5), (19.5, .5), (16.5, -.5), (16.5, -.5), (16.5, .5), (16.5, .5)):
                now += 5.0
                state.set_status({**state.snapshot(), "pos": [x, 64.0, z]})
                self.assertIsNone(planner.select(state, []).skill)
            self.assertEqual(sum(c.args[0] == "C-115" for c in hit.call_args_list), 3)

    def test_food_source_block_allows_cooking_without_losing_hunt_block(self):
        world = _ForageFoodWorld(items={"stone_sword": 1}, blocks={(0, 63, 0): "stone"})
        ex, state = world.session()
        planner = RulePlanner(min_verified="offline")
        planner.completed_advancements.add("minecraft:story/smelt_iron")
        hunt = planner.choose_proactive_survival(state).skill
        with self.assertRaises(EnvBlocked) as no_food:
            drive(hunt, ex, state)
        planner.record_environment_block(hunt, no_food.exception, state)

        world.items.update(kelp=1, coal=1, furnace=1)
        state.set_inventory(world.inventory())
        cook = planner.choose_proactive_survival(state).skill
        self.assertFalse(cook.args["hunt"])
        with (patch.object(world, "place", side_effect=ApiError("no_support")),
              self.assertRaises(EnvBlocked) as caught):
            drive(cook, ex, state)
        self.assertEqual(caught.exception.wake_on, "cell_or_inventory_changed")
        planner.record_environment_block(cook, caught.exception, state)
        self.assertIsNone(planner.choose_proactive_survival(state))  # 同站位的烹煮失败也需要冷却。

        state.set_status({**state.snapshot(), "pos": [24.5, 64.0, 0.5]})
        planner.refresh_environment_blocks(state)
        self.assertFalse(planner.choose_proactive_survival(state).skill.args["hunt"])
        self.assertEqual(planner.environment_block(hunt.goal).missing_predicate, "food_source")

    def test_policy_proactive_food_floor_14_and_single_raw_meat_cooking(self):
        rp = RulePlanner(min_verified="offline")
        rp.completed_advancements.add("minecraft:story/smelt_iron")
        # 1) restore=12 (cooked_mutton x2 = 12 < 14) with stone_sword -> triggers daytime gather_food
        st_12 = State(RuntimeConfig())
        st_12.set_status({"pos": [0.5, 64.0, 0.5], "dimension": "overworld", "ready": True, "alive": True, "on_ground": True, "health": 20.0, "food": 20.0, "is_day": True, "nearest_hostile": None})
        st_12.set_inventory({"items": [{"name": "stone_sword", "count": 1, "slot": 0}, {"name": "cooked_mutton", "count": 2, "slot": 1}], "empty_slots": 34})
        dec = rp.choose_proactive_survival(st_12)
        self.assertIsNotNone(dec)
        self.assertEqual(dec.skill.name, "gather_food")

        # 2) Single raw beef (count=1) + coal + furnace at night -> triggers cooking
        st_raw1 = State(RuntimeConfig())
        st_raw1.set_status({"pos": [0.5, 64.0, 0.5], "dimension": "overworld", "ready": True, "alive": True, "on_ground": True, "health": 20.0, "food": 20.0, "is_day": False, "nearest_hostile": None})
        st_raw1.set_inventory({"items": [{"name": "beef", "count": 1, "slot": 0}, {"name": "coal", "count": 2, "slot": 1}], "empty_slots": 34})
        memo_for(st_raw1).record_station("furnace", [1, 64, 0], dimension="overworld")
        dec_cook = rp.choose_proactive_survival(st_raw1)
        self.assertIsNotNone(dec_cook)
        self.assertEqual(dec_cook.skill.name, "gather_food")

    def test_cooking_dispatch_can_use_furnace_recipe_at_known_local_table(self):
        rp = RulePlanner(min_verified="offline")
        world = _ForageFoodWorld(items={"beef": 4, "coal": 1, "cobblestone": 8})
        ex, state = world.session()
        self.assertFalse(can_prepare_food_furnace(state, state.st))

        memo = memo_for(state)
        memo.record_station("crafting_table", (8, 64, 0), dimension="overworld")
        self.assertFalse(can_prepare_food_furnace(state, state.st))
        memo.record_station("crafting_table", (3, 64, 0), dimension="overworld")
        self.assertTrue(can_prepare_food_furnace(state, state.st))
        self.assertFalse(can_prepare_food_furnace(state, {**state.st, "on_ground": False}))
        cook = rp.choose_proactive_survival(state).skill
        self.assertEqual(cook.name, "gather_food")
        self.assertFalse(cook.args["hunt"])
        self.assertEqual(ex.acts, [])

    def test_two_day_effective_food_stops_overhunting_and_respects_furnace_lease(self):
        # 5 cows nearby; each drops 3 raw beef (cooked value = 24). Two cows = 48 >= 32 -> stops after 2 cows, never 4!
        cows = [
            {"id": 300 + i, "type": "animal", "name": "cow", "pos": [2.5 + i * 1.5, 64.0, 0.5], "health": 10, "alive": True}
            for i in range(5)
        ]
        w = _ForageFoodWorld(items={"stone_sword": 1}, entities=cows)
        ex, st = w.session()
        skill = make("gather_food", {"target_restore": TWO_DAY_FOOD_RESTORE, "cook": True, "hunt": True})
        drive(skill, ex, st)
        killed = sum(1 for e in w.entities if e.get("alive") is False)
        self.assertEqual(killed, 2)
        self.assertGreaterEqual(effective_food_restore(st), TWO_DAY_FOOD_RESTORE)

        # Active furnace lease counts toward effective_food_restore and stops proactive hunting & pre-mine gate
        st_lease = State(RuntimeConfig())
        st_lease.set_status({"pos": [0.5, 68.0, 0.5], "dimension": "overworld", "ready": True, "alive": True, "health": 20.0, "food": 20.0, "is_day": True, "nearest_hostile": None})
        st_lease.set_inventory({"items": [{"name": "stone_sword", "count": 1, "slot": 0}, {"name": "stone_pickaxe", "count": 1, "slot": 1}], "empty_slots": 34})
        lease_book_for(st_lease).register_lease(
            (2, 68, 0), dimension="overworld", station_kind="furnace",
            input_item="beef", expected_output="cooked_beef", count=4, consumer="gather_food",
        )
        self.assertEqual(effective_food_restore(st_lease), 32)
        rp = RulePlanner(min_verified="offline")
        self.assertIsNone(rp.choose_proactive_survival(st_lease))
        cp = CampaignPlanner(mode="campaign", strategy="rule", min_verified="offline")
        smelt_choice = PlanDecision(make("smelt_iron", {"count": 4}), "rule", "test smelt_iron")
        self.assertEqual(cp._apply_pre_mine_food_gate(st_lease, smelt_choice).skill.name, "smelt_iron")

    def test_cook_only_dispatch_and_full_two_day_blocks_redispatch(self):
        # 1) Policy dispatches hunt=False when cooking camp raw meat
        rp = RulePlanner(min_verified="offline")
        st_raw = State(RuntimeConfig())
        st_raw.set_status({"pos": [0.5, 64.0, 0.5], "dimension": "overworld", "ready": True, "alive": True, "on_ground": True, "health": 20.0, "food": 20.0, "is_day": True, "nearest_hostile": None})
        st_raw.set_inventory({"items": [{"name": "beef", "count": 2, "slot": 0}, {"name": "coal", "count": 2, "slot": 1}, {"name": "stone_sword", "count": 1, "slot": 2}], "empty_slots": 33})
        memo_for(st_raw).record_station("furnace", [2, 64, 0], dimension="overworld")
        dec_cook = rp.choose_proactive_survival(st_raw)
        self.assertIsNotNone(dec_cook)
        self.assertEqual(dec_cook.skill.name, "gather_food")
        self.assertFalse(dec_cook.skill.args["hunt"])

        # 2) Ten carried servings satisfy the new stock target; spare raw meat must not interrupt the main quest.
        st_full = State(RuntimeConfig())
        st_full.set_status({"pos": [0.5, 64.0, 0.5], "dimension": "overworld", "ready": True, "alive": True, "on_ground": True, "health": 20.0, "food": 20.0, "is_day": True, "nearest_hostile": None})
        st_full.set_inventory({"items": [{"name": "cooked_beef", "count": 10, "slot": 0}, {"name": "chicken", "count": 1, "slot": 1}, {"name": "coal", "count": 2, "slot": 2}, {"name": "stone_sword", "count": 1, "slot": 3}], "empty_slots": 32})
        memo_for(st_full).record_station("furnace", [2, 64, 0], dimension="overworld")
        self.assertEqual(cooked_food_restore(st_full), 80)
        self.assertIsNone(rp.choose_proactive_survival(st_full))

        # 3) GatherFood.can_start rejects default 32-pt gather_food when already >=32 cooked, while allowing Nether 64-pt prep
        st_fed = State(RuntimeConfig())
        st_fed.set_status({"pos": [0.5, 64.0, 0.5], "dimension": "overworld", "ready": True, "alive": True, "on_ground": True, "health": 20.0, "food": 20.0, "is_day": True, "nearest_hostile": None})
        st_fed.set_inventory({"items": [{"name": "cooked_beef", "count": 4, "slot": 0}, {"name": "stone_sword", "count": 1, "slot": 1}], "empty_slots": 34})
        self.assertFalse(make("gather_food").can_start(st_fed))
        ok_choice, errs = validate_choice({"skill": "gather_food", "args": {}, "why": "再找吃的"}, st_fed)
        self.assertFalse(ok_choice)
        self.assertTrue(errs)
        self.assertTrue(make("gather_food", {"target_restore": 64, "cook": True}).can_start(st_fed))

    @patch.dict(_COOLDOWN, clear=True)
    def test_cook_only_waits_in_a_healthy_mine_but_not_for_an_existing_lease(self):
        planner = RulePlanner(ledger=tuple(GOAL_MAP[goal] for goal in ("upgrade_tools", "prep_furnace", "smelt_iron")))
        _, state = GridWorld(
            pos=(18.5, 46.0, 0.5),
            items={"stone_pickaxe": 1, "porkchop": 2, "coal": 4, "furnace": 1},
        ).session()
        memo_for(state).set_mine_shaft((0, 64, 0), lowest_pos=(18, 46, 0))
        underground = {**state.snapshot(), "food": 18, "health": 20, "is_day": True}
        state.set_status(underground)
        self.assertEqual(planner.choose(state).skill.name, "smelt_iron")

        # Check the proactive proposal: urgent eating and the surface gate still run at dispatch.
        for food, health in ((10, 20), (14, 20), (18, 15)):
            with self.subTest(food=food, health=health):
                state.set_status({**underground, "food": food, "health": health})
                skill = planner.choose_proactive_survival(state).skill
                self.assertEqual((skill.name, skill.args["cook"], skill.args["hunt"]), ("gather_food", True, False))

        state.set_status({**underground, "pos": [0.5, 64.0, 0.5]})
        skill = planner.choose(state).skill
        self.assertEqual((skill.name, skill.args["cook"], skill.args["hunt"]), ("gather_food", True, False))

        state.set_status(underground)
        book = lease_book_for(state)
        lease = book.register_lease(
            (19, 46, 0), dimension="overworld", station_kind="furnace",
            input_item="porkchop", expected_output="cooked_porkchop", count=2, consumer="gather_food",
        )
        lease.ready_at = 0
        self.assertEqual(planner.choose(state).skill.name, "return_to_surface")

    def test_cook_only_no_progress_blocks_redispatch_until_leaving_failure_area_without_hunting(self):
        planner = RulePlanner(min_verified="offline")
        world = _ForageFoodWorld(
            items={"stone_sword": 1, "cooked_beef": 2, "beef": 4, "coal": 1},
            blocks={(0, 63, 0): "stone"},
            entities=[{"id": 401, "type": "animal", "name": "cow", "pos": [2.5, 64.0, 0.5], "health": 10, "alive": True}],
        )
        ex, state = world.session()
        # This memo enables dispatch but is beyond the skill's own furnace search.
        memo_for(state).record_station("furnace", (48, 64, 0), dimension="overworld")
        decision = planner.choose_proactive_survival(state)
        self.assertEqual(decision.skill.name, "gather_food")
        self.assertFalse(decision.skill.args["hunt"])
        self.assertGreaterEqual(effective_food_restore(state), TWO_DAY_FOOD_RESTORE)
        self.assertLess(cooked_food_restore(state), TWO_DAY_FOOD_RESTORE)

        with self.assertRaises(EnvBlocked) as blocked:
            drive(decision.skill, ex, state)
        self.assertNotEqual(decision.skill.verify_done(state), "")

        self.assertNotIn("attack", ex.acts)
        self.assertTrue(world.entities[0]["alive"])
        self.assertEqual(blocked.exception.missing_predicate, "station_ready:furnace")
        self.assertEqual(blocked.exception.wake_on, "chunk_moved")
        planner.record_environment_block(decision.skill, blocked.exception, state)
        state.set_status({**state.snapshot(), "pos": [15.5, 64.0, 0.5]})
        planner.refresh_environment_blocks(state)
        self.assertIsNone(planner.choose_proactive_survival(state))

        state.set_status({**state.snapshot(), "pos": [16.5, 64.0, 0.5]})
        planner.refresh_environment_blocks(state)
        self.assertIsNone(planner.choose_proactive_survival(state))

        state.set_status({**state.snapshot(), "pos": [24.5, 64.0, 0.5]})
        planner.refresh_environment_blocks(state)
        resumed = planner.choose_proactive_survival(state)
        self.assertEqual(resumed.skill.name, "gather_food")
        self.assertFalse(resumed.skill.args["hunt"])

    def test_cook_only_failure_cooldown_survives_tactical_reset_without_blocking_hunting(self):
        planner = RulePlanner(min_verified="offline")
        world = _ForageFoodWorld(items={"beef": 4, "coal": 1, "furnace": 1, "stone_sword": 1})
        _, state = world.session()
        with patch.dict(_COOLDOWN, {}, clear=True), patch("mcagent.skills.base.time.time", return_value=100.0) as clock:
            attempt = planner.choose_proactive_survival(state).skill
            self.assertFalse(attempt.args["hunt"])
            attempt.mark_failed()
            planner.clear_tactical_cooldowns(state, include_relocate=True)
            clock.return_value = 100.1
            self.assertIsNone(planner.choose_proactive_survival(state))

            del world.items["beef"]
            world.st["food"] = 11
            state.set_inventory(world.inventory())
            state.set_status(world.status())
            hunt = planner.choose_proactive_survival(state).skill
            self.assertEqual(hunt.name, "gather_food")
            self.assertTrue(hunt.args["hunt"])

            world.items["beef"] = 4
            world.st["food"] = 20
            state.set_inventory(world.inventory())
            state.set_status(world.status())
            clock.return_value = 100.0 + attempt.cooldown_s
            self.assertFalse(planner.choose_proactive_survival(state).skill.args["hunt"])


if __name__ == "__main__":
    unittest.main()
