import unittest
from math import dist
from unittest.mock import patch

from mcagent.loop import GOAL_MAP, RulePlanner
from mcagent.planner.skill_choice import from_choice, validate_choice
from mcagent.runtime import EnvBlocked
from mcagent.skills.string_gather import GatherString, _lone_spider, string_source_observed
from mcagent.skills.testing import GridWorld, drive
from mcagent.skills.world_memo import harvest_passive_landmarks, memo_for
from mcagent.client import ApiError


def mob(name="spider", *, ident=7, pos=(2.5, 64, 0.5), category="other"):
    return {"id": ident, "name": name, "type": category, "pos": list(pos), "health": 16}


class StringWorld(GridWorld):
    def __init__(self, *, webs=(), mobs=(), sword="stone_sword", stock=0):
        blocks = {(x, 63, z): "stone" for x in range(-4, 34) for z in range(-4, 5)}
        blocks.update(dict.fromkeys(webs, "cobweb"))
        super().__init__(blocks=blocks, items={sword: 1, "string": stock, "shears": 1})
        self.st.update(dimension="overworld", is_day=True)
        self.mobs = list(mobs)
        self.held = None
        self.web_drop = 1
        self.health_after_hit = 20
        self.incoming = None
        self.web_scan_count = 0
        self.hits = 0

    def inventory(self):
        inv = super().inventory()
        if self.held:
            inv["held"] = {"name": self.held, "count": 1}
        return inv

    def find_blocks(self, *, types, radius, limit, **_):
        self.web_scan_count += 1
        return {"blocks": [
            {"name": name, "pos": list(pos)} for pos, name in self.blocks.items()
            if name in types and dist(self.st["pos"], tuple(p + 0.5 for p in pos)) <= radius
        ][:limit]}

    def get_entities(self, *, radius, types):
        return {"entities": [e for e in self.mobs if (e["type"] in types or e["name"] in types)
                             and dist(e["pos"], self.st["pos"]) <= radius]}

    def equip(self, item, slot="hand", *, stop_on=None):
        result = super().equip(item, slot, stop_on=stop_on)
        self.held = item
        return result

    def dig(self, pos, collect=True, *, tool=None, stop_on=None):
        self.calls.append(("dig", {"pos": tuple(pos), "tool": tool, "collect": collect, "held": self.held}))
        dug = self.blocks.pop(tuple(pos))
        self.invalidate_block_cache(pos)
        if collect and tool == "hand" and self.held.endswith("_sword"):
            self.items["string"] += self.web_drop
        return {"dug": dug, "gained": {"string": 1}}

    def attack(self, entity_id, timeout_ms, *, max_hits, interval_ms, chase, weapon, stop_on):
        self.calls.append(("attack", {"id": entity_id, "max_hits": max_hits, "chase": chase, "weapon": weapon}))
        self.hits += 1
        self.st["health"] = self.health_after_hit
        if self.hits == 1:
            if self.incoming:
                self.mobs.append(self.incoming)
            return {"hits": 1, "killed": False}
        target = next(e for e in self.mobs if e["id"] == entity_id)
        self.mobs[:] = [{"id": 22, "name": "item", "type": "item", "item": "stringx2", "pos": target["pos"]}]
        return {"hits": 1, "killed": True}

    def move_to(self, x=None, z=None, y=None, entity_id=None, rng=1, pos=None, timeout=None, **_):
        if entity_id == 22:
            self.items["string"] += 2
            pos = self.mobs.pop()["pos"]
        return super().move_to(x, z, y, rng=rng, pos=pos, timeout=timeout)


class GatherStringTests(unittest.TestCase):
    def test_no_observed_source_blocks_tactical_choice_on_surface_and_in_shaft(self):
        choice = {"skill": "gather_string", "args": {"count": 2}}
        for y, is_day in ((64, True), (64, False), (59, True)):
            with self.subTest(y=y, is_day=is_day):
                world = StringWorld(stock=1)
                world.st.update(pos=[0.5, y, 0.5], is_day=is_day)
                _, state = world.session()
                if y == 59:
                    memo_for(state).set_mine_shaft((0, 72, 0), lowest_pos=(0, y, 0))
                self.assertIn("线源", GatherString.blocked(state))
                self.assertFalse(validate_choice(choice, state, min_verified="offline")[0])

    def test_tactical_count_above_held_stock_still_requires_a_source(self):
        spider = mob()
        _, state = StringWorld(mobs=[spider], stock=2).session()

        def valid(count):
            return validate_choice({"skill": "gather_string", "args": {"count": count}},
                                   state, min_verified="offline")[0]

        self.assertTrue(valid(2))
        self.assertFalse(valid(3))
        memo_for(state).record_objective_entities(state.world_scope(), [spider])
        self.assertTrue(valid(3))

    def test_web_first_uses_held_sword_and_counts_only_missing_string(self):
        world = StringWorld(webs=((2, 64, 0), (3, 64, 0)), mobs=[mob()], stock=1)
        ex, state = world.session()
        harvest_passive_landmarks(state, blocks=[{"name": "cobweb", "pos": [2, 64, 0]}])
        skill = from_choice({"skill": "gather_string"}, state, min_verified="offline")
        with patch("mcagent.skills.string_gather.card_hit") as hit:
            drive(skill, ex, state)
        self.assertEqual(state.count("string"), 2)
        self.assertEqual(world.calls, [
            ("equip", {"slot": "hand", "item": "stone_sword"}),
            ("dig", {"pos": (2, 64, 0), "tool": "hand", "collect": True, "held": "stone_sword"}),
        ])
        hit.assert_any_call("C-612", "复核近场蜘蛛网，保留主手剑砍网收线")

    def test_web_receipt_without_inventory_gain_is_not_success(self):
        world = StringWorld(webs=((2, 64, 0),), sword="wooden_sword")
        world.web_drop = 0
        ex, state = world.session()
        with self.assertRaisesRegex(EnvBlocked, "背包"):
            drive(GatherString(count=1), ex, state)
        self.assertEqual(state.count("string"), 0)

    def test_moves_to_observed_stance_then_rescans_a_recorded_mineshaft_at_night(self):
        world = StringWorld(webs=((27, 64, 0), (28, 64, 0)), sword="wooden_sword")
        world.st["is_day"] = False
        ex, state = world.session()
        memo = memo_for(state)
        memo.record_landmark("mineshaft", (27, 64, 0))
        self.assertTrue(string_source_observed(state, memo, is_day=False))
        drive(GatherString(), ex, state)
        self.assertEqual(ex.acts, ["move_to", "equip", "dig", "dig"])
        self.assertEqual(state.count("string"), 2)

    def test_unconfirmed_footing_with_web_uses_short_cooldown(self):
        world = StringWorld(webs=((2, 64, 0),))
        world.blocks[(0, 63, 0)] = "ice"
        ex, state = world.session()
        with self.assertRaises(EnvBlocked) as err:
            drive(GatherString(), ex, state)
        self.assertEqual((err.exception.wake_on, err.exception.retry_after_s), ("cooldown", 45))
        self.assertEqual(ex.acts, [])

    def test_no_source_cooldown_blocks_other_string_goals_until_it_expires(self):
        world = StringWorld()
        world.st["is_day"] = False
        world.items.update(stone_pickaxe=1, stick=3, arrow=1)
        ex, state = world.session()
        # A remembered nearby rail opens the goal gate but does not guarantee webs.
        memo_for(state).record_landmark("mineshaft", (2, 64, 0))
        now = 100.0
        planner = RulePlanner(ledger=(GOAL_MAP["fishy_business"], GOAL_MAP["shoot_arrow"]), clock=lambda: now)
        planner.target_goal = "fishy_business"
        skill, reason = planner.expand_objective_skill(state)
        self.assertIsNotNone(skill, reason)
        with self.assertRaises(EnvBlocked) as err:
            drive(skill, ex, state)
        self.assertEqual(world.web_scan_count, 1)
        self.assertEqual(ex.acts, [])
        self.assertEqual((err.exception.wake_on, err.exception.retry_after_s), ("cooldown", 180))
        planner.record_environment_block(skill, err.exception, state)
        planner.target_goal = "shoot_arrow"
        now += 179
        planner.refresh_environment_blocks(state)
        self.assertIsNone(planner.expand_objective_skill(state)[0])
        now += 1
        planner.refresh_environment_blocks(state)
        next_skill, reason = planner.expand_objective_skill(state)
        self.assertIsNotNone(next_skill, reason)
        self.assertEqual((next_skill.name, next_skill.args["count"]), ("gather_string", 3))

    def test_daytime_neutral_spider_is_reobserved_and_drops_are_collected(self):
        spider = mob()
        world = StringWorld(mobs=[spider])
        ex, state = world.session()
        memo_for(state).record_objective_entities(state.world_scope(), [spider])
        skill = from_choice({"skill": "gather_string", "args": {"count": 1}}, state, min_verified="offline")
        with patch("mcagent.skills.string_gather.wait_attack_cooldown"):
            drive(skill, ex, state)
        self.assertEqual(state.count("string"), 2)
        self.assertEqual(ex.acts, ["equip", "attack", "attack", "move_to"])
        self.assertEqual([a for action, a in world.calls if action == "attack"],
                         [{"id": 7, "max_hits": 1, "chase": False, "weapon": "stone_sword"}] * 2)

    def test_spider_approach_uses_one_bounded_move_and_will_not_cross_a_gap(self):
        for gap in (False, True):
            with self.subTest(gap=gap):
                world = StringWorld(mobs=[mob(pos=(11.5, 64, 0.5))])
                if gap:
                    del world.blocks[(3, 63, 0)]
                ex, state = world.session()
                with patch("mcagent.skills.string_gather.wait_attack_cooldown"):
                    if gap:
                        with self.assertRaises(EnvBlocked) as err:
                            drive(GatherString(), ex, state)
                        self.assertEqual(err.exception.retry_after_s, 45)
                        self.assertEqual(ex.acts, [])
                    else:
                        drive(GatherString(), ex, state)
                        self.assertEqual(ex.acts, ["equip", "move_to", "attack", "attack", "move_to"])
                        self.assertEqual(state.count("string"), 2)

    def test_spider_13_blocks_below_is_neither_a_planner_hint_nor_an_engagement(self):
        spider = mob(pos=(2.5, 51, 0.5), category="hostile")
        world = StringWorld(mobs=[spider])
        world.st["nearest_hostile"] = {"id": spider["id"], "name": "spider", "dist": 13.2}
        ex, state = world.session()
        memo = memo_for(state)
        memo.record_objective_entities(state.world_scope(), [spider])
        self.assertFalse(string_source_observed(state, memo, is_day=True))
        with self.assertRaises(EnvBlocked) as err:
            drive(GatherString(), ex, state)
        self.assertEqual(err.exception.retry_after_s, 180)
        self.assertEqual(ex.acts, [])

    def test_spider_with_small_height_offset_but_no_approach_does_not_equip_or_retreat(self):
        world = StringWorld(mobs=[mob(pos=(5.5, 62, 0.5))])
        ex, state = world.session()
        with self.assertRaises(EnvBlocked) as err:
            drive(GatherString(), ex, state)
        self.assertEqual(err.exception.retry_after_s, 45)
        self.assertEqual(ex.acts, [])

    def test_threat_low_health_and_unstable_ground_prevent_engagement(self):
        for health, second, floor, is_day, sword in (
            (11, None, "stone", True, "stone_sword"),
            (20, mob("creeper", ident=8), "stone", True, "stone_sword"),
            (20, None, "water", True, "stone_sword"), (20, None, "stone", False, "stone_sword"),
            (20, None, "stone", True, "golden_sword"),
        ):
            with self.subTest(health=health, second=second, floor=floor, day=is_day, sword=sword):
                world = StringWorld(mobs=[mob()] + ([second] if second else []), sword=sword)
                world.st.update(health=health, is_day=is_day)
                world.blocks[(0, 63, 0)] = floor
                ex, state = world.session()
                with self.assertRaises(EnvBlocked):
                    drive(GatherString(), ex, state)
                self.assertEqual(ex.acts, [])

    def test_new_threat_or_low_health_after_hit_stops_before_second_swing(self):
        for health, incoming in ((7, None), (20, mob("creeper", ident=8))):
            with self.subTest(health=health, incoming=incoming):
                world = StringWorld(mobs=[mob()])
                world.health_after_hit = health
                world.incoming = incoming
                ex, state = world.session()
                with patch("mcagent.skills.string_gather.wait_attack_cooldown"), self.assertRaises(EnvBlocked):
                    drive(GatherString(), ex, state)
                self.assertEqual(ex.acts, ["equip", "attack", "move_to"])
                self.assertLess(state.pos[0], 0.5)

    def test_overworld_day_selects_spider_with_distant_zombie_but_not_near_creeper(self):
        spider = mob(pos=(9.5, 64, 0.5))
        zombie = mob("zombie", ident=8, pos=(12.5, 64, 0.5), category="hostile")
        world = StringWorld(mobs=[spider, zombie])
        ex, state = world.session()
        st = state.snapshot()
        self.assertEqual(_lone_spider(ex, st), spider)
        self.assertIsNone(_lone_spider(ex, {**st, "is_day": False}))
        world.mobs.append(mob("creeper", ident=9, pos=(-5.5, 64, 0.5), category="hostile"))
        self.assertIsNone(_lone_spider(ex, st))

    def test_hp_13_approaches_one_step_and_can_finish_at_hp_8(self):
        class SlopeWorld(StringWorld):
            def move_to(self, *args, rng=1, **kwargs):
                if not kwargs.get("entity_id"):
                    self.approach_range = rng
                return super().move_to(*args, rng=rng, **kwargs)

        world = SlopeWorld(mobs=[mob(pos=(8.5, 65, 0.5))])
        world.blocks.update({(x, 64, z): "stone" for x in range(5, 12) for z in range(-4, 5)})
        world.st["health"] = 13
        world.health_after_hit = 8
        ex, state = world.session()
        with patch("mcagent.skills.string_gather.wait_attack_cooldown"):
            drive(GatherString(), ex, state)
        self.assertEqual(world.approach_range, 2)
        self.assertEqual(ex.acts, ["equip", "move_to", "attack", "attack", "move_to"])
        self.assertEqual(state.count("string"), 2)

    def test_three_block_height_difference_is_not_selected(self):
        world = StringWorld(mobs=[mob(pos=(8.5, 67, 0.5))])
        ex, state = world.session()
        with self.assertRaises(EnvBlocked):
            drive(GatherString(), ex, state)
        self.assertEqual(ex.acts, [])

    def test_path_not_found_cools_first_for_60_then_90_seconds(self):
        class UnreachableWorld(StringWorld):
            def move_to(self, *args, **kwargs):
                raise ApiError("path_not_found", "test terrain")

        spider = mob(pos=(8.5, 64, 0.5))
        world = UnreachableWorld(mobs=[spider])
        ex, state = world.session()
        with patch("mcagent.skills.day_hunt.monotonic") as clock:
            for now, first_available, alternate_at in ((100, 160, 159), (160, 250, 249)):
                with self.subTest(now=now):
                    clock.return_value = now
                    with self.assertRaises(EnvBlocked):
                        drive(GatherString(), ex, state)
                    clock.return_value = alternate_at
                    self.assertIsNone(_lone_spider(ex, state.snapshot(), state=state))
                    alternative = mob(ident=8, pos=(9.5, 64, 0.5))
                    world.mobs.append(alternative)
                    self.assertEqual(_lone_spider(ex, state.snapshot(), state=state), alternative)
                    world.mobs.remove(alternative)
                    clock.return_value = first_available
                    self.assertEqual(_lone_spider(ex, state.snapshot(), state=state), spider)
