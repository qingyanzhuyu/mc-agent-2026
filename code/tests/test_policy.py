from dataclasses import replace
from time import monotonic
import unittest
from unittest.mock import patch

from mcagent.loop import CampaignPlanner, brake_ledger
from mcagent.loop.goals import GOAL_MAP
from mcagent.loop.policy import MINE_RETURN_WAKE, PlanDecision, RulePlanner
from mcagent.runtime import EnvBlocked, Replan, State
from mcagent.skills import surface_return
from mcagent.skills.base import _COOLDOWN
from mcagent.skills.camp_access import withdraw_targets
from mcagent.skills.diamond import MineDiamond
from mcagent.skills.furnace_lease import lease_book_for
from mcagent.skills.iron import SmeltIron
from mcagent.skills.mine_shelter import mine_night_site, mine_shelter_retreat
from mcagent.skills.night_mine_branch import NightMineBranch
from mcagent.skills.night_shelter import NightShelter
from mcagent.skills.testing import drive
from mcagent.skills.voxel_cache import voxel_cache_for
from mcagent.skills.world_memo import memo_for
from tests.test_cooldown_state_machine import _FakeClock
from tests.test_loop_soak import RichGridWorld
from tests.test_t1_recipes import CraftWorld
from tests.test_underground_night import MineWorld
from tests.test_sprint1_camp_base import CampGridWorld


class ShootArrowOpportunityTests(unittest.TestCase):
    def test_nearby_sheep_requires_carried_weapon_usable_ammo_and_safe_daylight(self):
        from mcagent.loop.objective_opportunities import immediate_opportunity_ready
        from tests.test_diamond_push import state_with

        for items, fields, distance, expected in (
            ({"bow": 1, "arrow": 1}, {}, 10, True),
            ({"crossbow": 1, "flint": 1, "feather": 1, "stick": 1}, {}, 10, True),
            ({"bow": 1, "flint": 1, "feather": 1, "oak_planks": 2}, {}, 10, True),
            ({"arrow": 1, "string": 3, "stick": 3}, {}, 10, False),
            ({"bow": 1, "flint": 1, "stick": 1}, {}, 10, False),
            ({"crossbow": 1, "firework_rocket": 1}, {}, 10, False),
            ({"bow": 1, "arrow": 1}, {"is_day": False}, 10, False),
            ({"bow": 1, "arrow": 1}, {"in_water": True}, 10, False),
            ({"bow": 1, "arrow": 1}, {}, 15, False),
        ):
            with self.subTest(items=items, fields=fields, distance=distance):
                state = state_with(**items)
                state.set_status({**state.st, **fields})
                memo = memo_for(state)
                memo.record_objective_entities(state.world_scope(), [
                    {"id": 5, "name": "sheep", "type": "animal", "pos": [0.5 + distance, 64, 0.5]},
                ])
                self.assertEqual(immediate_opportunity_ready("shoot_arrow", state, state.st, memo), expected)

    def test_looted_crossbow_dispatches_entity_shot_after_the_iron_pick(self):
        from mcagent.loop.diamond_push import quick_opportunity_goal
        from tests.test_combat import SHOOT_ARROW, OL_BETSY, CombatWorld, mob

        sheep = mob("sheep", category="animal", pos=(10.5, 64, 0.5))
        ledger = tuple(GOAL_MAP[gid] for gid in ("prep_wood", "smelt_iron", "iron_tools", "shoot_arrow"))
        with patch.dict(_COOLDOWN, clear=True):
            # Before the first iron pick the carried crossbow must not become a quick opportunity.
            early = CombatWorld({"crossbow": 1, "arrow": 1, "iron_ingot": 3, "stick": 2,
                                 "crafting_table": 1, "cooked_beef": 6}, entities=[sheep])
            early.st["is_day"] = True
            _, early_state = early.session()
            memo_for(early_state).record_objective_entities(early_state.world_scope(), [sheep])
            planner = CampaignPlanner(ledger=ledger, strategy="rule")
            self.assertFalse(quick_opportunity_goal("shoot_arrow", early_state))
            early_choice = planner.select(early_state, [])
            self.assertIsNotNone(early_choice.skill)
            self.assertNotEqual(early_choice.skill.name, "shoot_mob")

            # An iron pick lifts the gate; the ready campaign objective is the entity shot.
            world = CombatWorld({"crossbow": 1, "arrow": 1, "iron_pickaxe": 1, "cooked_beef": 6},
                                entities=[sheep])
            world.st["is_day"] = True
            ex, state = world.session()
            memo_for(state).record_objective_entities(state.world_scope(), [sheep])
            planner = CampaignPlanner(ledger=ledger, strategy="rule")
            self.assertTrue(quick_opportunity_goal("shoot_arrow", state))
            decision = planner.select(state, [])
            self.assertEqual(decision.skill and decision.skill.name, "shoot_mob", decision.reason)
            world.shot(progress=(SHOOT_ARROW, OL_BETSY))
            with patch("mcagent.skills.combat_scene.time.sleep"):
                drive(decision.skill, ex, state)
        self.assertEqual(ex.acts, ["shoot"])
        shot = next(args for op, args in world.calls if op == "shoot")
        self.assertEqual((shot["weapon"], shot["entity_id"]), ("crossbow", sheep["id"]))
        self.assertEqual(state.count("arrow"), 0)
        self.assertEqual(world.seen, {SHOOT_ARROW, OL_BETSY})


class FieldStashPolicyTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(_COOLDOWN, clear=True))

    def _site(self, *, wood=5, slots=0, is_day=True, local=False):
        chest = (24 if local else 179, 64, 0)
        world = CampGridWorld(
            items={"oak_log": wood, "dirt": 1, "andesite": 64, "diamond_pickaxe": 1,
                   "water_bucket": 1, "flint_and_steel": 1, "iron_ingot": 4, "bread": 16, "shield": 1},
            blocks={chest: "chest", (0, 63, 0): "grass_block"},
        )
        world.st.update(is_day=is_day, time_of_day=5000 if is_day else 16000, on_ground=True)
        _, state = world.session()
        state.set_inventory({**state.inventory, "empty_slots": slots})
        memo = memo_for(state)
        memo.set_camp(chest, chest=chest)
        memo.record_station("chest", chest)
        return state

    def test_full_bag_prefers_nearby_storage_then_new_field_chest_then_drop(self):
        for local, wood, name, mode in (
            (True, 5, "manage_camp_chest", "deposit"),
            (False, 5, "manage_camp_chest", "field_stash"),
            (False, 0, "drop_junk", None),
        ):
            with self.subTest(local=local, wood=wood):
                state = self._site(wood=wood, local=local)
                choice = RulePlanner(ledger=()).choose(state)
                self.assertIsNotNone(choice.skill, choice.reason)
                self.assertEqual(choice.skill.name, name, choice.reason)
                self.assertEqual(choice.skill.args.get("mode"), mode)

    def test_failed_output_with_reported_spare_slots_stashes_before_queued_drop(self):
        state = self._site(slots=3)
        clock = _FakeClock()
        brake_ledger.record_failure(state, "craft_gear", "replan", "inventory_full",
                                    "cannot fit output", None, now=clock())
        choice = RulePlanner(ledger=(), clock=clock).choose(state)
        self.assertEqual(choice.skill.args.get("mode"), "field_stash", choice.reason)

    def test_exposed_night_does_not_dispatch_a_field_chest(self):
        state = self._site(is_day=False)
        choice = RulePlanner(ledger=()).choose(state)
        self.assertFalse(choice.skill and choice.skill.args.get("mode") == "field_stash")

    def test_focused_objective_also_frees_slots_before_work(self):
        state = self._site()
        choice = RulePlanner(target_goal="form_obsidian").choose_for_objective(state)
        self.assertIsNotNone(choice.skill, choice.reason)
        self.assertEqual((choice.skill.name, choice.skill.args["mode"]), ("manage_camp_chest", "field_stash"))

    def test_goal_missing_lapis_requests_it_from_a_field_chest(self):
        state = self._site(slots=8)
        memo = memo_for(state)
        cell = (1, 64, 0)
        memo.record_field_chest(cell)
        memo.update_field_chest(cell, {"lapis_lazuli": 6})
        goal = replace(GOAL_MAP["enchant_item"], prereq_goals=(), gather_fallbacks=(),
                       prereq_items=("lapis_lazuli>=1",), stage="graduated")
        choice, why = RulePlanner(ledger=(goal,), target_goal=goal.id).expand_objective_skill(state)
        self.assertIsNotNone(choice, why)
        self.assertEqual(choice.name, "manage_camp_chest")
        self.assertEqual(choice.args, {"mode": "withdraw", "item": "lapis_lazuli", "count": 1})

    def test_focused_enchant_fetches_lapis_from_valid_camp_stock_32_blocks_away(self):
        state = self._site(slots=8)
        memo = memo_for(state)
        removed, vault, field, too_far = (2, 64, 0), (32, 64, 0), (40, 64, 0), (65, 64, 0)
        for cell in (removed, field, too_far):
            memo.record_field_chest(cell)
            memo.update_field_chest(cell, {"lapis_lazuli": 6})
        memo.remove_station("chest", removed, exact=True)
        memo.set_camp(vault, chests={"vault": vault})
        memo.update_camp_stored({"lapis_lazuli": 6}, role="vault")

        decision = RulePlanner(target_goal="enchant_item").choose_for_objective(state)

        self.assertIsNotNone(decision.skill, decision.reason)
        self.assertEqual(decision.skill.name, "manage_camp_chest")
        self.assertEqual(decision.skill.args, {"mode": "withdraw", "item": "lapis_lazuli", "count": 1})
        self.assertEqual(decision.goal_work_for, "enchant_item")
        self.assertEqual(withdraw_targets(state, item="lapis_lazuli"), [("vault", vault), ("field", field)])
        self.assertEqual(state.count("lapis_lazuli"), 0)

    def test_focused_supply_prefers_stored_repair_wood_and_furnace_fuel(self):
        for target, carried, stocked, wanted in (
            ("iron_tools", {"iron_ingot": 3}, {"spruce_planks": 4}, {"item": "spruce_planks", "count": 2}),
            ("smelt_iron", {"stone_pickaxe": 1, "furnace": 1, "raw_iron": 3},
             {"charcoal": 4}, {"item": "charcoal", "count": 1}),
        ):
            with self.subTest(target=target):
                state = self._site(slots=8)
                state.set_inventory({
                    "items": [{"name": name, "count": qty, "slot": slot}
                              for slot, (name, qty) in enumerate({"bread": 16, **carried}.items())],
                    "empty_slots": 8,
                })
                memo = memo_for(state)
                vault = (32, 64, 0)
                memo.set_camp(vault, chests={"vault": vault})
                memo.update_camp_stored(stocked, role="vault")
                choice, reason = RulePlanner(target_goal=target).expand_objective_skill(state)
                self.assertIsNotNone(choice, reason)
                self.assertEqual((choice.name, choice.args), ("manage_camp_chest", {"mode": "withdraw", **wanted}))
                self.assertEqual(state.count(wanted["item"]), 0)


class DeferredMinePolicyTests(unittest.TestCase):
    def setUp(self):
        self.clock = _FakeClock()
        self.enterContext(patch.dict(_COOLDOWN, clear=True))

    def ban_return(self, state):
        for _ in range(3):
            response = brake_ledger.record_failure(
                state, "return_to_surface", "replan", "stalled", "无安全短阶", None, now=self.clock(),
            )
        self.assertEqual(response.action, "area_ban")
        return response.until

    def test_night_mine_deferrals_admit_local_work(self):
        for blocked_seal, released_hold in ((True, False), (False, False), (True, True)):
            with self.subTest(blocked_seal=blocked_seal, released_hold=released_hold):
                _, state = MineWorld(cobble=0, pick="iron_pickaxe").underground_session()
                surface_return.remember_underground(state)
                if blocked_seal:
                    memo_for(state).mark_unreachable(state.pos, category="mine_shelter", error_code="unsafe_enclosure")
                self.assertEqual(mine_shelter_retreat(state, state.st), blocked_seal)
                self.assertIsNotNone(mine_night_site(state, state.st, shaft_only=True))
                if released_hold:
                    surface_return._mine(state).hold = surface_return._Hold(
                        (0, 12, 0), "无原路可上行", no_route_with_pick=True, retry_count=1,
                        parked_at=monotonic(),
                    )
                else:
                    self.ban_return(state)
                    surface_return._mine(state).pending = True
                planner = CampaignPlanner(ledger=(), clock=self.clock)

                decision = planner.select(state, [])

                self.assertIsNotNone(decision.skill, decision.reason)
                self.assertEqual(decision.skill.name, "mine_stone")
                self.assertFalse(surface_return.return_pending(state))

    def test_area_banned_night_return_falls_through_to_local_smelting(self):
        for failed_seal in (True, False):
            with self.subTest(failed_seal=failed_seal):
                world = MineWorld(cobble=int(failed_seal))
                world.items.update(raw_iron=3, coal=1, furnace=1)
                ex, state = world.underground_session()
                planner = CampaignPlanner(clock=self.clock)
                self.assertTrue(surface_return.is_underground(state))
                self.assertIsNotNone(mine_night_site(state, state.st, shaft_only=True))
                if failed_seal:
                    shelter = planner.select(state, []).skill
                    self.assertEqual(shelter.name, "night_shelter")
                    with self.assertRaisesRegex(Replan, "保留原矿道"):
                        drive(shelter, ex, state)
                self.assertEqual(mine_shelter_retreat(state, state.st), failed_seal)
                self.assertIsInstance(planner.select(state, []).skill, surface_return.ReturnToSurface)

                self.ban_return(state)
                choice = planner.select(state, [])

                self.assertIsInstance(choice.skill, SmeltIron, choice.reason)

    def _wait_in_stalled_mine(self, *, exhausted):
        world = MineWorld(y=60)
        ex, state = world.underground_session()
        drive(NightShelter(max_wait_s=0), ex, state)
        if exhausted:
            state.set_sealed_shelter({**state.get_sealed_shelter(), "mining_exhausted": True})
        else:
            del world.items["stone_pickaxe"]
            state.set_inventory(world.inventory())
        planner = RulePlanner(ledger=())
        self.assertEqual(planner.choose(state).skill.name, "night_shelter")
        wait = NightShelter(max_wait_s=2)
        planner.configure_dispatch(wait, state)
        clock = _FakeClock(monotonic())
        with patch("mcagent.skills.night_shelter.time.monotonic", clock), \
                patch("mcagent.skills.night_shelter.time.sleep", clock.sleep):
            drive(wait, ex, state)
        self.assertEqual(clock.total_slept, 2)
        return planner, world, state

    def test_stalled_sealed_mine_rechecks_work_instead_of_parking_until_dawn(self):
        for exhausted in (True, False):
            with self.subTest(exhausted=exhausted):
                planner, world, state = self._wait_in_stalled_mine(exhausted=exhausted)
                for tod in range(14200, 23401, 1000):
                    state.set_status({**world.st, "time_of_day": tod})
                    choice = planner.choose(state)
                    self.assertIsInstance(choice.skill, NightShelter, choice.reason)
                    self.assertIsNone(choice.idle_wake_on)
                self.assertTrue(state.is_in_sealed_shelter())

                state.set_status({**world.st, "time_of_day": 23500})
                choice = planner.choose(state)
                self.assertIsInstance(choice.skill, NightShelter)
                self.assertIsNone(choice.idle_wake_on)

    def test_stalled_sealed_mine_can_collect_iron_before_dawn(self):
        planner, world, state = self._wait_in_stalled_mine(exhausted=True)
        station = (0, world.y, -1)
        world.blocks[station] = "furnace"
        lease_book_for(state).register_lease(
            station, input_item="raw_iron", count=1, consumer=SmeltIron.name, ready_at=0,
        )

        choice = planner.choose(state)
        self.assertIsNotNone(choice.skill, choice.reason)
        self.assertEqual(choice.skill.name, "smelt_shelter_iron")

    def test_surface_only_focus_rechecks_until_return_area_ban_expires(self):
        world = MineWorld(pick="iron_pickaxe")
        world.st.update(is_day=True, time_of_day=4000)
        _, state = world.underground_session()
        until = self.ban_return(state)
        planner = CampaignPlanner(mode="focus", focus_skill="gather_wood", clock=self.clock)

        wait = planner.select(state, [])

        self.assertIsNone(wait.skill)
        self.assertTrue(wait.env_stalled)
        self.assertFalse(wait.cooldown_blocked)
        self.assertEqual(wait.idle_wake_on, "cooldown")
        self.assertEqual(wait.cooldown_remaining_s, 15.0)
        self.clock.advance(until - self.clock() - 3.0)
        wait = planner.select(state, [])
        self.assertIsNone(wait.skill)
        self.assertEqual(wait.cooldown_remaining_s, 3.0)
        self.clock.advance(3.0)
        self.assertEqual(planner.select(state, []).skill.name, "return_to_surface")

    def test_blocked_diamond_goal_rechecks_banned_return_or_mines_nearby_ore(self):
        goal = GOAL_MAP["mine_diamond"]
        for exposed_ore in (False, True):
            with self.subTest(exposed_ore=exposed_ore):
                world = MineWorld(y=32, pick="iron_pickaxe")
                world.st.update(is_day=True, time_of_day=4000)
                ex, state = world.underground_session()
                registry = {cls.name: cls for cls in (MineDiamond, NightMineBranch, surface_return.ReturnToSurface)}
                rules = RulePlanner(registry=registry, ledger=(goal,), target_goal=goal.id, clock=self.clock)
                rules.record_environment_block(
                    MineDiamond(),
                    EnvBlocked("矿井入口不可达", missing_predicate="reachable_diamond",
                               searched_volume="当前井口所在区块", wake_on="chunk_moved"),
                    state,
                )
                self.assertIn(goal.id, rules.blocked_targets(state, goal.id))
                until = self.ban_return(state)
                if exposed_ore:
                    world.blocks[0, world.y + 1, -1] = "iron_ore"
                    voxel_cache_for(state).ingest_find_blocks(world.find_blocks(types=["iron_ore"], radius=5))

                choice = rules.choose(state)

                if exposed_ore:
                    self.assertIsInstance(choice.skill, NightMineBranch, choice.reason)
                    drive(choice.skill, ex, state)
                    self.assertEqual(state.count("raw_iron"), 1)
                else:
                    self.assertIsNone(choice.skill)
                    self.assertTrue(choice.env_stalled)
                    self.assertFalse(choice.cooldown_blocked)
                    self.assertEqual(choice.idle_wake_on, "cooldown")
                    self.assertEqual(choice.cooldown_remaining_s, 15.0)
                self.assertEqual(brake_ledger.area_ban_remaining(surface_return.ReturnToSurface.name, state,
                                                                now=self.clock()), until - self.clock())

    def test_near_hostile_return_retreat_delays_redispatch(self):
        _, state = MineWorld(pick="iron_pickaxe").underground_session()
        surface_return.remember_underground(state)
        planner = RulePlanner(ledger=())

        with patch("mcagent.loop.policy.safety_retry_remaining", return_value=12.0) as retreat:
            choice = planner._choose_surface_return(state, "继续已开始的返表任务")

        retreat.assert_called_once_with(state)
        self.assertIsNone(choice.skill, choice.reason)
        self.assertEqual(choice.idle_wake_on, MINE_RETURN_WAKE)
        self.assertTrue(choice.cooldown_blocked)
        self.assertEqual(choice.cooldown_remaining_s, 12.0)

    def test_idle_ore_does_not_retry_empty_stance_but_can_work_from_next_stance(self):
        world = RichGridWorld(pos=(0.5, 12, 0.5), blocks={
            (0, 11, 0): "stone", (5, 11, 0): "stone", (6, 13, 0): "coal_ore",
        }, items={"iron_pickaxe": 1})
        ex, state = world.session()
        surface_return.remember_underground(state)
        planner = CampaignPlanner(ledger=(), clock=self.clock)
        idle = PlanDecision(None, "idle", "等待返表", cooldown_remaining_s=20, idle_wake_on=MINE_RETURN_WAKE)
        first = planner._choose_idle_filler(state, idle)
        self.assertEqual(first.skill.name, "idle_ore")
        with self.assertRaises(Replan):
            drive(first.skill, ex, state)

        for _ in range(3):
            self.assertIsNone(planner._choose_idle_filler(state, idle))

        world.st["pos"] = [5.5, 12, 0.5]
        state.refresh_status(world, max_age_s=0)
        second = planner._choose_idle_filler(state, idle)
        self.assertEqual(second.skill.name, "idle_ore")
        drive(second.skill, ex, state)
        self.assertEqual(state.count("coal_ore"), 1)


class IronBucketPriorityTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(_COOLDOWN, clear=True))

    def test_funded_iron_spending_order(self):
        for pick, wear, backup, stock, expected in (
            ("diamond_pickaxe", 150, None, {}, "bucket"),
            ("iron_pickaxe", 63, None, {}, "bucket"),
            ("iron_pickaxe", 200, None, {"bucket": 1}, "bucket"),
            ("diamond_pickaxe", 150, None, {"water_bucket": 1, "lava_bucket": 1}, "shield"),
            ("iron_pickaxe", 62, None, {}, "iron_pickaxe"),
            ("iron_pickaxe", 62, "stone_pickaxe", {}, "bucket"),
            ("iron_pickaxe", 62, "stone_pickaxe", {"bucket": 2}, "shield"),
            ("iron_pickaxe", 62, "stone_pickaxe", {"bucket": 2, "shield": 1}, "iron_pickaxe"),
            (None, 0, "stone_pickaxe", {}, "iron_pickaxe"),
        ):
            with self.subTest(pick=pick, wear=wear, backup=backup, stock=stock):
                state = State()
                state.set_status({"pos": [0.5, 64, 0.5], "ready": True, "alive": True,
                                  "on_ground": True, "is_day": True, "health": 20, "food": 20})
                items = {"iron_ingot": 3, "stick": 2, "oak_planks": 6, "cooked_beef": 4,
                         "crafting_table": 1, **stock}
                if backup:
                    items[backup] = 1
                rows = [{"name": name, "count": qty} for name, qty in items.items()]
                if pick:
                    rows.append({"name": pick, "count": 1,
                                 "durability": [wear, 250 if pick == "iron_pickaxe" else 1561]})
                state.set_inventory({"items": rows})
                planner = CampaignPlanner(strategy="rule")
                planner.rules.completed_advancements.add("minecraft:story/smelt_iron")
                decision = planner.select(state, [])
                self.assertIsNotNone(decision.skill, decision.reason)
                self.assertEqual(decision.skill.args.get("item"), expected, decision.reason)

    def test_crafting_a_second_empty_bucket_increases_the_existing_stack(self):
        world = CraftWorld(items={"diamond_pickaxe": 1, "iron_ingot": 6, "cooked_beef": 4},
                           tables=((1, 64, 0),),
                           crafts=[({"crafted": "bucket", "gained": 1}, {"iron_ingot": -3, "bucket": 1})] * 2)
        world.blocks[(0, 63, 0)] = "stone"
        world.st.update(is_day=True, dimension="overworld")
        ex, state = world.session()
        memo_for(state).record_station("crafting_table", (1, 64, 0))
        planner = CampaignPlanner(strategy="rule")
        for expected_count in (1, 2):
            decision = planner.select(state, [])
            self.assertIsNotNone(decision.skill, decision.reason)
            self.assertEqual((decision.skill.name, decision.skill.args.get("item")),
                             ("craft_iron_gear", "bucket"), decision.reason)
            drive(decision.skill, ex, state)
            self.assertEqual(state.count("bucket"), expected_count)
        self.assertEqual([args for op, args in world.calls if op == "craft"],
                         [{"item": "bucket", "count": 1}] * 2)
        self.assertEqual(state.count("iron_ingot"), 0)


class ObsidianSupplyPolicyTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(_COOLDOWN, clear=True))

    def select(self, *, evidence=None, **items):
        state = State()
        state.set_status({"pos": [0.5, 64, 0.5], "ready": True, "on_ground": True, "is_day": True,
                          "alive": True, "health": 20, "food": 20, "dimension": "overworld"})
        state.set_inventory({"items": [
            {"name": "diamond_pickaxe", "count": 1, "durability": [100, 1561]},
            *({"name": name, "count": count} for name, count in items.items()),
        ]})
        if evidence == "ruined_portal":
            memo_for(state).record_landmark(evidence, (6, 64, 0))
        elif evidence:
            memo_for(state).record_seen("obsidian", evidence, (6, 64, 0))
        planner = RulePlanner(ledger=(GOAL_MAP["form_obsidian"],), min_verified="live")
        skill, reason = planner.for_objective("form_obsidian").expand_objective_skill(state)
        self.assertIsNotNone(skill, reason)
        return skill

    def test_lava_goal_crafts_a_second_bucket_without_spending_the_water_bucket(self):
        state = State()
        state.set_status({"pos": [0.5, 64, 0.5], "ready": True, "on_ground": True, "is_day": True,
                          "alive": True, "health": 20, "food": 20, "dimension": "overworld"})
        memo_for(state).record_seen("lava_source", "lava", (3, 64, 0))
        planner = RulePlanner(ledger=(GOAL_MAP["lava_bucket"],), target_goal="lava_bucket")
        for empties, expected in ((0, "craft_iron_gear"), (1, "fill_lava_bucket")):
            with self.subTest(empties=empties):
                state.set_inventory({"items": [
                    {"name": name, "count": qty} for name, qty in {
                        "iron_pickaxe": 1, "water_bucket": 1, "bucket": empties, "iron_ingot": 3,
                    }.items() if qty
                ]})
                skill, reason = planner.expand_objective_skill(state)
                self.assertIsNotNone(skill, reason)
                self.assertEqual(skill.name, expected)
                if not empties:
                    self.assertEqual(skill.args["item"], "bucket")

    def test_focused_lava_with_empty_bucket_waits_for_first_source_without_stopping_out(self):
        state = State()
        state.set_status({"pos": [0.5, 64, 0.5], "ready": True, "on_ground": True, "is_day": True,
                          "alive": True, "health": 20, "food": 20, "dimension": "overworld"})
        state.set_inventory({"items": [{"name": "bucket", "count": 1}]})
        goal = GOAL_MAP["lava_bucket"]
        planner = RulePlanner(ledger=(goal,), target_goal=goal.id)

        paused = planner.blocked_targets(state, goal.id)[goal.id]
        self.assertEqual(paused.wake_on, "chunk_moved")
        self.assertFalse(planner.targets_exhausted(state))

        memo_for(state).record_seen("lava_source", "lava", (3, 64, 0))
        self.assertNotIn(goal.id, planner.blocked_targets(state, goal.id))
        skill, reason = planner.expand_objective_skill(state)
        self.assertEqual(getattr(skill, "name", None), goal.skill, reason)

        planner.ep_goal_fails[goal.id] = goal.max_fails_per_ep
        self.assertTrue(planner.targets_exhausted(state))

    def test_focused_lava_with_two_buckets_does_not_detour_into_iron_preparation(self):
        state = State()
        state.set_status({"pos": [0.5, 64, 0.5], "ready": True, "on_ground": True, "is_day": True,
                          "time_of_day": 6000, "alive": True, "health": 20, "food": 20, "dimension": "overworld"})
        state.set_inventory({"items": [{"name": "bucket", "count": 2},
                                       {"name": "cobblestone", "count": 16},
                                       {"name": "crafting_table", "count": 1}]})
        planner = CampaignPlanner(target_goal="lava_bucket", mode="campaign", strategy="rule")

        self.assertIsNone(planner.rule_objective(state))
        self.assertFalse(planner.rules.targets_exhausted(state))
        self.assertIsNone(planner.rules.expand_objective_skill(state)[0])

        memo_for(state).record_seen("lava_source", "lava", (3, 64, 0))
        with patch("mcagent.loop.policy.card_hit") as hits:
            objective = planner.rule_objective(state)
            self.assertEqual(objective.goal_id, "lava_bucket")
            skill, reason = planner.rules.expand_objective_skill(state)
            self.assertEqual(getattr(skill, "name", None), "fill_lava_bucket", reason)
        self.assertIn("C-1260", [call.args[0] for call in hits.call_args_list])

    def test_focused_lava_with_distant_lead_defers_exploration_until_day(self):
        state = State()
        status = {"pos": [0.5, 129, 0.5], "ready": True, "on_ground": True,
                  "is_day": False, "time_of_day": 14900, "alive": True,
                  "health": 20, "food": 20, "armor_points": 6, "dimension": "overworld"}
        state.set_status(status)
        state.set_inventory({"items": [{"name": "bucket", "count": 2},
                                       {"name": "iron_pickaxe", "count": 1},
                                       {"name": "iron_sword", "count": 1},
                                       {"name": "cobblestone", "count": 16}]})
        memo_for(state).observe_lava((12, 52, 0), {"name": "lava", "properties": {"level": 0}})
        planner = RulePlanner(ledger=(GOAL_MAP["lava_bucket"],), target_goal="lava_bucket")

        for choose in (planner.choose, planner.choose_for_objective):
            with self.subTest(choose=choose.__name__):
                night = choose(state)
                self.assertIsNone(night.skill, night.reason)
                self.assertEqual(night.idle_wake_on, "day", night.reason)
                self.assertTrue(night.objective_deferred)
                self.assertFalse(night.stop_episode)

        state.set_status({**status, "is_day": True, "time_of_day": 1000})
        day = planner.choose_for_objective(state)
        self.assertEqual(getattr(day.skill, "name", None), "fill_lava_bucket", day.reason)

    def test_focused_lava_does_not_spend_iron_on_a_second_bucket(self):
        state = State()
        state.set_status({"pos": [0.5, 64, 0.5], "ready": True, "on_ground": True, "is_day": True,
                          "time_of_day": 6000, "alive": True, "health": 20, "food": 20, "dimension": "overworld"})
        state.set_inventory({"items": [{"name": "bucket", "count": 1}, {"name": "iron_ingot", "count": 4},
                                       {"name": "iron_pickaxe", "count": 1}, {"name": "stone_pickaxe", "count": 1},
                                       {"name": "crafting_table", "count": 1}, {"name": "cobblestone", "count": 16}]})
        memo_for(state).record_seen("lava_source", "lava", (3, 64, 0))
        planner = CampaignPlanner(target_goal="lava_bucket", mode="campaign", strategy="rule")

        self.assertEqual(planner.rule_objective(state).goal_id, "lava_bucket")
        skill, reason = planner.rules.expand_objective_skill(state)
        self.assertEqual(getattr(skill, "name", None), "fill_lava_bucket", reason)

    def test_campaign_prioritizes_one_bucket_and_a_ready_lava_source_over_more_diamonds(self):
        from mcagent.loop.goals import rank_actionable_goals
        from tests.test_diamond_push import IRON_TOOLS, SMELTED, state_with

        ledger = tuple(GOAL_MAP[gid] for gid in ("smelt_iron", "iron_tools", "mine_diamond", "shiny_gear", "lava_bucket"))
        completed = {SMELTED, IRON_TOOLS, "minecraft:story/mine_diamond"}
        for bucket, source_x, cooled, expected in (
            (1, 3, False, "lava_bucket"),
            (1, 3, True, "shiny_gear"),
            (1, 65, False, "shiny_gear"),
            (0, 3, False, "shiny_gear"),
        ):
            with self.subTest(bucket=bucket, source_x=source_x, cooled=cooled):
                state = state_with(("iron_pickaxe", 220), bucket=bucket, oak_log=10, cobblestone=32, obsidian=10)
                pos = (source_x, 64, 0)
                memo = memo_for(state)
                memo.ingest_find_blocks({"blocks": [{"name": "lava", "pos": pos, "properties": {"level": 0}}]})
                if cooled:
                    memo.cool_lava_source(pos, cooldown_s=300)
                planner = CampaignPlanner(ledger=ledger, strategy="rule")
                planner.rules.completed_advancements.update(completed)
                self.assertEqual(planner.rule_objective(state).goal_id, expected)
                ranked = rank_actionable_goals(state, ledger, completed_advs=completed)
                self.assertEqual(ranked[0].step_goal.id, expected)
                if expected == "lava_bucket":
                    decision = planner.select(state, [])
                    self.assertEqual(decision.objective.goal_id, "lava_bucket")
                    self.assertEqual(decision.skill.name if decision.skill else None, "fill_lava_bucket", decision.reason)
                    planner.rules.completed_advancements.add("minecraft:story/lava_bucket")
                    self.assertEqual(planner.rule_objective(state).goal_id, "shiny_gear")

    def test_campaign_dispatches_one_bucket_for_surface_leads_forty_blocks_away(self):
        from mcagent.loop.objective_opportunities import immediate_opportunity_ready
        from tests.test_diamond_push import IRON_TOOLS, SMELTED, state_with

        ledger = tuple(GOAL_MAP[gid] for gid in ("smelt_iron", "iron_tools", "mine_diamond", "lava_bucket"))
        for evidence in ("landmark", "pool"):
            with self.subTest(evidence=evidence):
                state = state_with(("iron_pickaxe", 220), bucket=1, oak_log=10, cobblestone=32, obsidian=10)
                memo = memo_for(state)
                pos = (40, 64, 0)
                if evidence == "landmark":
                    memo.record_landmark("surface_lava", pos)
                else:
                    memo.observe_lava(pos, "lava", sky=True)
                self.assertTrue(immediate_opportunity_ready("lava_bucket", state, state.st, memo))
                planner = CampaignPlanner(ledger=ledger, strategy="rule")
                planner.rules.completed_advancements.update({SMELTED, IRON_TOOLS})
                decision = planner.select(state, [])
                self.assertEqual(decision.objective and decision.objective.goal_id, "lava_bucket", decision.reason)
                self.assertEqual(decision.skill and decision.skill.name, "fill_lava_bucket", decision.reason)

                memo.cool_lava_source(pos, cooldown_s=300)
                self.assertFalse(immediate_opportunity_ready("lava_bucket", state, state.st, memo))
                self.assertEqual(planner.rule_objective(state).goal_id, "mine_diamond")

    def test_covered_source_only_gets_priority_within_32_blocks_and_a_usable_pick(self):
        from mcagent.loop.objective_opportunities import immediate_opportunity_ready
        from tests.test_diamond_push import state_with

        for distance, uses, expected in ((32, 100, True), (33, 100, False), (12, 0, False)):
            with self.subTest(distance=distance, uses=uses):
                state = state_with(("iron_pickaxe", uses), bucket=1)
                state.set_status({**state.st, "pos": [0.5, 64.5, 0.5]})
                memo = memo_for(state)
                memo.observe_lava((distance, 64, 0), {"name": "lava", "properties": {"level": 0}}, sky=False)
                self.assertEqual(immediate_opportunity_ready("lava_bucket", state, state.st, memo), expected)

    def test_lava_bucket_followups_outrank_diamond_stage_only_with_ready_inputs(self):
        from mcagent.loop.goals import rank_actionable_goals
        from tests.test_diamond_push import IRON_TOOLS, SMELTED, state_with

        for goal, extra, lava_done, cooled, buried, gear_done, expected in (
            ("enter_the_nether", {"lava_bucket": 1, "flint_and_steel": 1}, False, False, False, True, "enter_the_nether"),
            ("enter_the_nether", {"flint": 1, "iron_ingot": 1}, True, False, False, True, "enter_the_nether"),
            ("enter_the_nether", {"flint_and_steel": 1}, True, True, False, False, "shiny_gear"),
            ("enter_the_nether", {"lava_bucket": 1, "flint_and_steel": 1}, True, False, True, False, "shiny_gear"),
            ("form_obsidian", {"diamond_pickaxe": 1}, True, False, False, True, "form_obsidian"),
            ("form_obsidian", {"diamond_pickaxe": 1}, False, False, False, False, "shiny_gear"),
        ):
            with self.subTest(goal=goal, extra=extra, lava_done=lava_done, cooled=cooled, buried=buried):
                ledger = tuple(GOAL_MAP[gid] for gid in (
                    "smelt_iron", "iron_tools", "mine_diamond", "shiny_gear", "prep_diamond_pickaxe", "form_obsidian",
                ) + (("enter_the_nether",) if goal == "enter_the_nether" else ()))
                items = dict(extra)
                diamond_pick = items.pop("diamond_pickaxe", 0)
                picks = [("iron_pickaxe", 220)]
                if diamond_pick or gear_done:
                    picks.append(("diamond_pickaxe", 500))
                state = state_with(*picks, diamond=1, water_bucket=1, shield=1, iron_helmet=1, oak_log=10,
                                   cobblestone=16 if buried else 64, **items)
                if buried:
                    surface_return.remember_underground(state)
                memo = memo_for(state)
                pos = (40, 64, 0)
                memo.record_landmark("surface_lava", pos)
                if cooled:
                    memo.cool_lava_source(pos, cooldown_s=300)
                completed = {SMELTED, IRON_TOOLS}
                if gear_done:
                    completed.add("minecraft:story/shiny_gear")
                    if goal == "enter_the_nether":
                        completed.add("minecraft:story/form_obsidian")
                if lava_done:
                    completed.add("minecraft:story/lava_bucket")
                planner = CampaignPlanner(ledger=ledger, strategy="rule")
                planner.rules.completed_advancements.update(completed)
                self.assertEqual(planner.rule_objective(state).goal_id, expected)
                self.assertEqual(
                    rank_actionable_goals(state, ledger, completed_advs=completed)[0].step_goal.id, expected,
                )

    def test_lava_with_completed_iron_does_not_report_a_skipped_prerequisite(self):
        state = State()
        state.set_status({"pos": [0.5, 64, 0.5], "ready": True, "on_ground": True, "is_day": True,
                          "time_of_day": 6000, "alive": True, "health": 20, "food": 20, "dimension": "overworld"})
        state.set_inventory({"items": [{"name": "bucket", "count": 2}, {"name": "iron_pickaxe", "count": 1}]})
        memo_for(state).record_seen("lava_source", "lava", (3, 64, 0))

        for target in (None, "lava_bucket"):
            with self.subTest(target=target):
                planner = CampaignPlanner(target_goal=target, mode="campaign", strategy="rule")
                planner.rules.completed_advancements.update({"minecraft:story/smelt_iron", "minecraft:story/iron_tools"})
                with patch("mcagent.loop.goals.card_hit") as hits, patch("mcagent.loop.policy.card_hit", hits):
                    planner.rule_objective(state)
                    skill, reason = planner.rules.for_objective("lava_bucket").expand_objective_skill(state)
                    self.assertEqual(getattr(skill, "name", None), "fill_lava_bucket", reason)
                self.assertNotIn("C-1260", [call.args[0] for call in hits.call_args_list])

    def test_form_obsidian_checks_existing_ore_before_funding_cast_buckets(self):
        dry_check = self.select(iron_ingot=3)
        self.assertEqual((dry_check.name, dry_check.args["fill_bucket"]), ("mine_obsidian", False))
        fill = self.select(bucket=1)
        self.assertEqual((fill.name, fill.args.get("fill_bucket")), ("mine_obsidian", True))
        second = self.select(water_bucket=1, iron_ingot=3)
        self.assertEqual((second.name, second.args.get("item")), ("craft_iron_gear", "bucket"))
        mine = self.select(water_bucket=1, lava_bucket=1, iron_ingot=3)
        self.assertEqual((mine.name, mine.args.get("fill_bucket")), ("mine_obsidian", False))

    def test_form_obsidian_can_mine_existing_sources_without_a_water_bucket(self):
        for evidence in ("obsidian", "ruined_portal"):
            with self.subTest(evidence=evidence):
                mine = self.select(bucket=1, evidence=evidence)
                self.assertEqual(mine.name, "mine_obsidian")
                self.assertFalse(mine.args["fill_bucket"])


class PostDiamondPreparationTests(unittest.TestCase):
    def setUp(self):
        self.clock = _FakeClock()
        self.enterContext(patch.dict(_COOLDOWN, clear=True))

    def setup_plan(self, *pending, **items):
        from tests.test_diamond_push import IRON_TOOLS, SMELTED, state_with

        state = state_with(("diamond_pickaxe", 299), crafting_table=1,
                           armor={"feet": "diamond_boots", "chest": "diamond_chestplate"}, **items)
        state.set_status({**state.st, "xp_level": 3})
        ledger = tuple(GOAL_MAP[gid] for gid in ("full_diamond_armor", *pending))
        rules = RulePlanner(ledger=ledger, clock=self.clock)
        rules.completed_advancements.update({
            SMELTED, IRON_TOOLS, "minecraft:story/mine_diamond", "minecraft:story/shiny_gear",
        })
        from mcagent.runtime import EnvBlocked
        for gid in pending:
            rules._hub_suspensions[gid] = EnvBlocked(
                "测试：根目标暂挂", missing_predicate=gid, searched_volume="local", wake_on="chunk_moved",
            )
        return state, rules

    def test_suspended_scoring_goals_still_get_bucket_then_water(self):
        for items, expected in (
            ({"iron_ingot": 3}, ("craft_iron_gear", "item", "bucket")),
            ({"bucket": 2}, ("mine_obsidian", "fill_bucket", True)),
        ):
            with self.subTest(items=items):
                state, rules = self.setup_plan("lava_bucket", "form_obsidian", diamond=5, **items)
                work = rules._choose_goal_or_fallback(state, None)
                name, param, value = expected
                self.assertEqual(work.skill.name, name, work.reason)
                self.assertEqual(work.skill.args[param], value)

    def test_lava_survey_cooldown_prevents_duplicate_survey_and_only_allows_surplus_armor(self):
        state, rules = self.setup_plan("lava_bucket", "form_obsidian", diamond=12, bucket=1, water_bucket=1)
        lava = rules._choose_goal_or_fallback(state, None)
        self.assertEqual(lava.skill.name, "survey_island", lava.reason)
        self.assertEqual((lava.skill.args["sectors"], lava.skill.args["radius"]), (4, 64))
        armor = rules._choose_goal_or_fallback(state, None)
        self.assertEqual(armor.goal_work_for, "full_diamond_armor")
        self.assertEqual(armor.skill.args["item"], "diamond_leggings")

        state.set_inventory({"items": [
            {"name": "diamond_pickaxe", "count": 1, "durability": [299, 1561]},
            {"name": "diamond", "count": 5}, {"name": "bucket", "count": 1},
            {"name": "water_bucket", "count": 1}, {"name": "crafting_table", "count": 1},
        ], "armor": state.inventory["armor"]})
        fallback = rules._choose_goal_or_fallback(state, None)
        self.assertIn(fallback.skill.name, ("scout_island", "survey_island", "overworld_expedition"))
        if fallback.skill.name == "survey_island":
            self.assertLess(fallback.skill.args["radius"], lava.skill.args["radius"])
        self.clock.advance(240)
        restarted = rules._choose_goal_or_fallback(state, None)
        self.assertEqual(restarted.reason, lava.reason)


    def test_large_survey_needs_field_readiness_but_daytime_can_scout_locally(self):
        state, rules = self.setup_plan("form_obsidian", diamond=5)
        for unsafe in ({"health": 13}, {"is_day": False, "time_of_day": 16000},
                       {"nearest_hostile": {"name": "zombie", "dist": 10}}):
            with self.subTest(unsafe=unsafe):
                safe = state.st.copy()
                state.set_status({**safe, **unsafe})
                work = rules._choose_goal_or_fallback(state, None)
                if unsafe.get("is_day") is False:
                    self.assertIsNone(work.skill)
                    self.assertEqual(work.idle_wake_on, "day")
                else:
                    self.assertIn(work.skill.name, ("scout_island", "survey_island"))
                    self.assertLess(work.skill.args["radius"], 64)
                state.set_status(safe)
        general = rules._choose_goal_or_fallback(state, None)
        self.assertEqual(general.skill.name, "survey_island", general.reason)
        self.assertEqual((general.skill.args["sectors"], general.skill.args["radius"]), (4, 64))
        fallback = rules._choose_goal_or_fallback(state, None)
        self.assertIsNotNone(fallback.skill, fallback.reason)
        if fallback.skill.name == "survey_island":
            self.assertLess(fallback.skill.args["radius"], 64)

    def test_known_source_dispatches_obsidian_and_carried_farm_inputs_dispatch_enchant(self):
        from tests.test_diamond_push import see_lava

        state, rules = self.setup_plan("form_obsidian", "enchant_item", "enter_the_nether",
                                       diamond=5, lapis_lazuli=1, water_bucket=1, lava_bucket=1)
        see_lava(state)
        work = rules._choose_goal_or_fallback(state, None)
        self.assertEqual((work.skill.name, work.skill.args["fill_bucket"], work.skill.args["count"]),
                         ("mine_obsidian", False, 4))

        state, rules = self.setup_plan("enchant_item", "enter_the_nether", diamond=2, obsidian=4, leather=1,
                                       sugar_cane=3, lapis_lazuli=1, water_bucket=1, lava_bucket=1)
        see_lava(state)
        work = rules._choose_goal_or_fallback(state, None)
        self.assertEqual(work.skill.name, "enchant_item", work.reason)

    def test_known_lava_bucket_and_ready_portal_are_dispatched_from_suspended_chains(self):
        from tests.test_diamond_push import see_lava

        state, rules = self.setup_plan("lava_bucket", diamond=5, bucket=1, water_bucket=1)
        see_lava(state)
        lava = rules._choose_goal_or_fallback(state, None)
        self.assertEqual(lava.skill.name, "fill_lava_bucket", lava.reason)

        state, rules = self.setup_plan("enter_the_nether", diamond=5, obsidian=10, flint_and_steel=1,
                                       shield=1, cooked=8, cobblestone=32)
        portal = rules._choose_goal_or_fallback(state, None)
        self.assertEqual(portal.skill.name, "build_and_enter_portal", portal.reason)
        self.assertTrue(portal.skill.args["first_touch"])
        self.assertFalse(portal.skill.args["strict_preflight"])

    def test_roadside_observation_makes_known_book_materials_actionable(self):
        from mcagent.loop import LoopConfig, MainLoop
        from mcagent.skills.testing import GridWorld

        class BookShore(GridWorld):
            def find_blocks(self, *, types, **kwargs):
                return {"blocks": [{"name": "sugar_cane", "pos": [3, 64, 0]}]} if "sugar_cane" in types else {"blocks": []}

            def get_entities(self, *, types, **kwargs):
                cow = {"id": 3, "type": "animal", "name": "cow", "pos": [4, 64, 0]}
                return {"entities": [cow] if "cow" in types else []}

        world = BookShore(pos=(0.5, 64, 0.5), items={
            "diamond_pickaxe": 1, "diamond": 2, "obsidian": 4, "lapis_lazuli": 1,
        })
        world.st.update(is_day=True, dimension="overworld", xp_level=1)
        ex, state = world.session()
        planner = CampaignPlanner(ledger=(GOAL_MAP["enchant_item"],))
        planner.rules.completed_advancements.add("minecraft:story/shiny_gear")
        loop = MainLoop(world, state, ex, planner, config=LoopConfig(enable_monitor=False), log=lambda *_: None)
        loop._maybe_roadside_scan(force=True)
        from mcagent.skills.enchant import enchant_book_material_evidence

        self.assertCountEqual(enchant_book_material_evidence(state), ("leather", "sugar_cane"))
        state.set_status({**state.st, "health": 20, "on_ground": True})
        decision = planner.rules._choose_goal_or_fallback(state, None)
        self.assertEqual(decision.skill.name, "gather_enchant_book_material", decision.reason)
