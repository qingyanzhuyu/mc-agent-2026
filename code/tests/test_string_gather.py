import unittest
from math import dist
from unittest.mock import patch

from mcagent.loop import CampaignPlanner, GOAL_MAP, LoopConfig, MainLoop, RulePlanner
from mcagent.planner.skill_choice import from_choice, validate_choice
from mcagent.runtime import EnvBlocked
from mcagent.skills.mine_shaft import horizontal_step
from mcagent.skills.string_gather import (
    GatherString, _NO_SOURCE_RETRY_S, _lone_spider, _next_string_product, cut_incidental_webs,
    string_source_observed,
)
from mcagent.skills.testing import GridWorld, drive
from mcagent.skills.voxel_cache import voxel_cache_for
from mcagent.skills.tunnel_seal import TunnelSeal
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
        if entity_id in (22, 23):
            item, amount = ("string", 2) if entity_id == 22 else ("spider_eye", 1)
            self.items[item] = self.items.get(item, 0) + amount
            index = next(i for i, row in enumerate(self.mobs) if row["id"] == entity_id)
            pos = self.mobs.pop(index)["pos"]
        return super().move_to(x, z, y, rng=rng, pos=pos, timeout=timeout)


class MineStringWorld(StringWorld):
    def __init__(self, *, spider_x=10.5, extra=None, stock=0, webs=(), sword="iron_sword"):
        spider = mob(pos=(spider_x, -20, 0.5), category="hostile")
        super().__init__(webs=webs, mobs=[spider] + ([extra] if extra else []),
                         sword=sword, stock=stock)
        self.st.update(pos=[0.5, -20, 0.5], is_day=False, health=14)
        self.items.update(cobblestone=4)
        self.blocks.update({(x, -21, z): "stone" for x in range(-4, 14) for z in range(-2, 3)})
        for x in (-2, -1, 0):
            self.blocks[x, -18, 0] = "stone"
            for h in (-20, -19):
                for z in (-1, 1):
                    self.blocks[x, h, z] = "stone"

    def status(self, timeout=10):
        st = super().status(timeout)
        if hostiles := [e for e in self.mobs if e["type"] == "hostile"]:
            enemy = min(hostiles, key=lambda e: dist(st["pos"], e["pos"]))
            st["nearest_hostile"] = {**enemy, "dist": dist(st["pos"], enemy["pos"])}
        return st

    def look(self, yaw=None, pitch=None, *, pos=None, entity_id=None):
        self.calls.append(("look", {"pos": tuple(pos)}))
        return {}

    def move_to(self, *args, **kwargs):
        pos = kwargs.get("pos")
        if pos and tuple(pos) == (-0.5, -20, 0.5) and not self.hits and self.mobs:
            # Script the observations after the spider approaches the mouth, not its physics.
            self.mobs[0]["pos"] = [1.7, -20, 0.5]
        return super().move_to(*args, **kwargs)

    def attack(self, *args, **kwargs):
        result = super().attack(*args, **kwargs)
        if result["killed"]:
            self.mobs.append({"id": 23, "name": "item", "type": "item", "item": "spider_eyex1",
                              "pos": self.mobs[0]["pos"]})
        return result



class UndergroundStringTests(unittest.TestCase):
    def test_night_mouth_retreated_and_faced_before_stationary_attack(self):
        world = MineStringWorld()
        ex, state = world.session()
        memo = memo_for(state)
        memo.record_objective_entities(state.world_scope(), world.mobs)
        self.assertTrue(string_source_observed(state, memo, is_day=False))
        planner = RulePlanner(ledger=(GOAL_MAP["fishy_business"],))
        planner.target_goal = "fishy_business"
        skill, reason = planner.expand_objective_skill(state)
        self.assertIsInstance(skill, GatherString, reason)
        with patch("mcagent.skills.mine_spider.wait_attack_cooldown"):
            drive(skill, ex, state)
        self.assertEqual(state.count("string"), 2)
        self.assertEqual(world.calls[0][0], "move_to")
        self.assertEqual(tuple(world.calls[0][1]["pos"]), (-0.5, -20, 0.5))
        look = next(args for action, args in world.calls if action == "look")
        self.assertGreater(look["pos"][0], 0.5)
        self.assertTrue(all(not args["chase"] for action, args in world.calls if action == "attack"))

    def test_creeper_keeps_normal_safety_dispatch(self):
        for name in ("creeper", "skeleton"):
            with self.subTest(name=name):
                world = MineStringWorld(spider_x=2.5, extra=mob(name, ident=8, pos=(4.5, -20, 0.5),
                                                              category="hostile"))
                ex, state = world.session()
                planner = RulePlanner(station_client=world)
                self.assertEqual(planner._choose_safety_escape(state).skill.name, "emergency_escape")
                with self.assertRaises(EnvBlocked):
                    drive(GatherString(count=1), ex, state)
                self.assertEqual(ex.acts, [])

    def test_lone_spider_is_defended_instead_of_fleeing(self):
        world = MineStringWorld(spider_x=2.5, stock=3)
        ex, state = world.session()
        planner = RulePlanner(station_client=world)
        decision = planner._choose_safety_escape(state)
        self.assertEqual(decision.skill.name, "gather_string")
        with patch("mcagent.skills.mine_spider.wait_attack_cooldown"):
            records = drive(decision.skill, ex, state)
        self.assertIn("spider_kill", [step["op"] for step in records])
        self.assertEqual(state.count("string"), 5)
        self.assertEqual(ex.acts[0], "attack")

    def test_delayed_kill_receipt_still_collects_nearby_drops(self):
        class DelayedKillWorld(MineStringWorld):
            def attack(self, *args, **kwargs):
                result = super().attack(*args, **kwargs)
                return {**result, "killed": False}

        world = DelayedKillWorld(spider_x=2.5)
        ex, state = world.session()
        with patch("mcagent.skills.mine_spider.wait_attack_cooldown"):
            records = drive(GatherString(defend=True), ex, state)
        self.assertEqual((state.count("string"), state.count("spider_eye")), (2, 1))
        kill = next(step for step in records if step["op"] == "spider_kill")
        self.assertEqual(kill["result"]["evidence"], "target_gone_near_drops")

    def test_mouth_wait_does_not_follow_a_spider_that_stays_out_of_reach(self):
        class StationarySpiderWorld(MineStringWorld):
            move_to = StringWorld.move_to

        world = StationarySpiderWorld(spider_x=16.5)
        ex, state = world.session()
        now = 100.0

        def advance(seconds):
            nonlocal now
            now += seconds

        with (patch("mcagent.skills.mine_spider.monotonic", side_effect=lambda: now),
              patch("mcagent.skills.mine_spider.sleep", side_effect=advance),
              self.assertRaisesRegex(EnvBlocked, "30 秒")):
            drive(GatherString(count=1), ex, state)
        self.assertEqual(ex.acts, ["move_to"])
        self.assertEqual(now, 130)

    def test_horizontal_mining_kills_and_picks_up_before_resuming(self):
        world = MineStringWorld(spider_x=2.5, sword="stone_sword")
        world.items["stone_pickaxe"] = 1
        world.held = "stone_pickaxe"
        ex, state = world.session()
        with patch("mcagent.skills.mine_spider.wait_attack_cooldown"):
            records = drive(horizontal_step(ex, state, (-1, -20, 0), avoid_caves=False, plug_caves=False), ex)
        self.assertEqual((state.count("string"), state.count("spider_eye")), (2, 1))
        self.assertEqual(ex.acts[:2], ["attack", "attack"])
        self.assertIn("spider_kill", [step["op"] for step in records])
        self.assertEqual((world.held, tuple(state.pos)), ("stone_pickaxe", (-0.5, -20, 0.5)))

    def test_roadside_web_observation_opens_night_gather_goal(self):
        world = MineStringWorld(webs=((2, -19, 0),))
        world.mobs.clear()
        ex, state = world.session()
        memo = memo_for(state)
        self.assertFalse(string_source_observed(state, memo, is_day=False))
        loop = MainLoop(world, state, ex, CampaignPlanner(),
                        config=LoopConfig(enable_monitor=False, enable_roadside_scan=True), log=lambda _: None)
        loop._maybe_roadside_scan(force=True)
        self.assertTrue(string_source_observed(state, memo, is_day=False))

    def test_three_string_disables_active_hunt_even_when_asked_for_more(self):
        world = MineStringWorld(stock=3)
        ex, state = world.session()
        with self.assertRaises(EnvBlocked):
            drive(GatherString(count=4), ex, state)
        self.assertEqual(ex.acts, [])

    def test_low_health_retires_behind_firing_position_and_seals(self):
        world = MineStringWorld()
        world.health_after_hit = 9
        ex, state = world.session()
        with patch("mcagent.skills.mine_spider.wait_attack_cooldown"), self.assertRaises(EnvBlocked):
            drive(GatherString(count=1), ex, state)
        self.assertEqual(world.hits, 1)
        self.assertEqual(tuple(state.pos), (-1.5, -20, 0.5))
        self.assertEqual([world.blocks[-1, y, 0] for y in (-20, -19)], ["cobblestone"] * 2)

    def test_night_web_yields_string_with_iron_sword(self):
        world = MineStringWorld(webs=((2, -19, 0),))
        world.mobs.clear()
        ex, state = world.session()
        drive(GatherString(count=1), ex, state)
        self.assertEqual(state.count("string"), 1)
        self.assertEqual(ex.acts, ["equip", "dig"])

    def test_stock_seven_does_not_scan_or_hunt(self):
        world = MineStringWorld(spider_x=2.5, stock=7)
        ex, state = world.session()
        drive(GatherString(count=6), ex, state)
        self.assertEqual((world.web_scan_count, world.hits, ex.acts), (0, 0, []))
        self.assertEqual(RulePlanner(station_client=world)._choose_safety_escape(state).skill.name,
                         "emergency_escape")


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

    def test_high_web_is_cooled_before_falling_back_to_daytime_spider(self):
        web = (2, 72, 0)
        world = StringWorld(webs=[web], mobs=[mob()])
        ex, state = world.session()
        with patch("mcagent.skills.string_gather.wait_attack_cooldown"):
            drive(GatherString(), ex, state)
        self.assertEqual(state.count("string"), 2)
        self.assertEqual(ex.acts, ["equip", "attack", "attack", "move_to"])
        self.assertTrue(voxel_cache_for(state).is_unreachable(
            "gather_string", web, dimension="overworld", stance_cell=(0, 64, 0)
        ))

    def test_unreachable_web_path_is_not_retried_from_same_stance(self):
        class UnreachableWorld(StringWorld):
            def move_to(self, *args, **kwargs):
                raise ApiError("path_not_found", "test terrain")

        world = UnreachableWorld(webs=[(8, 64, 0)])
        ex, state = world.session()
        for expected_actions in (["move_to"], []):
            with self.subTest(expected_actions=expected_actions):
                ex.acts.clear()
                with self.assertRaises(EnvBlocked) as err:
                    drive(GatherString(), ex, state)
                self.assertEqual((err.exception.wake_on, err.exception.retry_after_s),
                                 ("cooldown", _NO_SOURCE_RETRY_S))
                self.assertEqual(ex.acts, expected_actions)

    def test_unreachable_web_and_failed_spider_approach_use_no_source_cooldown(self):
        world = StringWorld(webs=[(2, 72, 0)], mobs=[mob(pos=(5.5, 62, 0.5))])
        ex, state = world.session()
        with self.assertRaisesRegex(EnvBlocked, "本次蜘蛛实收 0 根") as err:
            drive(GatherString(), ex, state)
        self.assertEqual(err.exception.retry_after_s, _NO_SOURCE_RETRY_S)
        self.assertEqual(ex.acts, [])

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


def _mineshaft_tunnel_blocks():
    blocks = {(x, y, z): "stone" for x in range(-3, 9) for y in range(-28, -14) for z in range(-4, 5)}
    for x in (-1, 0):
        for y in (-20, -19):
            blocks[x, y, 0] = "air"
    for x in range(4, 7):
        for y in (-24, -23, -22):
            for z in range(-2, 3):
                blocks[x, y, z] = "air"
    for z in (-1, 0, 1):
        for x in (4, 5):
            blocks[x, -24, z] = "cobweb"
    return blocks


class MineshaftTunnelWorld(StringWorld):
    """A remembered mineshaft four levels below a sealed mine corridor."""

    def __init__(self):
        super().__init__(webs=(), sword="iron_sword")
        self.blocks = _mineshaft_tunnel_blocks()
        self.items.update(stone_pickaxe=1, cobblestone=8)
        self.st.update(pos=[0.5, -20, 0.5], is_day=False, health=20)
        self.mobs = []

    def get_block(self, pos):
        return {"name": self.blocks.get(tuple(pos), "air")}


class PortHuntWorld(StringWorld):
    """A 1x2 cobblestone plug in front of a single spider; no pre-cut mouth geometry."""

    def __init__(self):
        super().__init__(webs=(), sword="iron_sword")
        self.blocks = {
            (x, y, z): "stone" for x in range(-5, 9) for y in range(-27, -14) for z in range(-4, 5)
        }
        for x in (-2, -1, 0):
            for y in (-20, -19):
                self.blocks[x, y, 0] = "air"
        for y in (-20, -19):
            self.blocks[1, y, 0] = "cobblestone"
        for x in (2, 3, 4):
            for y in (-20, -19):
                self.blocks[x, y, 0] = "air"
        self.items.update(stone_pickaxe=1, cobblestone=8)
        self.st.update(pos=[0.5, -20, 0.5], is_day=False, health=20)
        self.mobs = [mob(pos=(2.5, -20, 0.5), category="hostile")]
        self.hits = 0

    def get_block(self, pos):
        return {"name": self.blocks.get(tuple(pos), "air")}

    def status(self, timeout=10):
        st = super().status(timeout)
        if hostiles := [e for e in self.mobs if e["type"] == "hostile"]:
            enemy = min(hostiles, key=lambda e: dist(st["pos"], e["pos"]))
            st["nearest_hostile"] = {**enemy, "dist": dist(st["pos"], enemy["pos"])}
        return st

    def look(self, yaw=None, pitch=None, *, pos=None, entity_id=None):
        self.calls.append(("look", {"pos": tuple(pos)}))
        return {}

    def attack(self, entity_id, timeout_ms, *, max_hits, interval_ms, chase, weapon, stop_on):
        self.calls.append(("attack", {"id": entity_id, "chase": chase, "weapon": weapon}))
        self.hits += 1
        if self.hits == 1:
            return {"hits": 1, "killed": False}
        target = next(e for e in self.mobs if e["id"] == entity_id)
        self.mobs[:] = [{"id": 22, "name": "item", "type": "item", "item": "stringx2", "pos": target["pos"]}]
        return {"hits": 1, "killed": True}

    def move_to(self, x=None, z=None, y=None, entity_id=None, rng=1, pos=None, timeout=None, **_):
        if entity_id == 22:
            self.items["string"] = self.items.get("string", 0) + 2
            self.mobs[:] = []
            return {"pos": list(self.st["pos"])}
        if pos is not None and tuple(pos) == (-0.5, -20, 0.5) and not self.hits and self.mobs:
            self.mobs[0]["pos"] = [1.5, -20, 0.5]
        return super().move_to(x, z, y, rng=rng, pos=pos, timeout=timeout)


class MineshaftTunnelTests(unittest.TestCase):
    def test_remembered_mineshaft_is_reached_by_a_dug_stair_then_webs_are_cut(self):
        world = MineshaftTunnelWorld()
        ex, state = world.session()
        memo = memo_for(state)
        memo.set_mine_shaft((0, 60, 0), lowest_y=-20, lowest_pos=(0, -20, 0))
        memo.record_landmark("mineshaft", (4, -24, 0))
        self.assertTrue(string_source_observed(state, memo, is_day=False))
        drive(GatherString(count=3), ex, state)
        stone_cuts = [args["pos"] for action, args in world.calls if action == "dig"]
        self.assertIn((1, -20, 0), stone_cuts)
        self.assertIn((2, -21, 0), stone_cuts)
        self.assertGreaterEqual(state.count("string"), 3)
        self.assertGreaterEqual(world.web_scan_count, 2)

    def test_incidental_web_cut_uses_existing_observation_and_restores_pick(self):
        world = StringWorld(webs=((2, 64, 1),))
        world.items["stone_pickaxe"] = 1
        world.held = "stone_pickaxe"
        ex, state = world.session()
        voxel_cache_for(state).get_block(world, (2, 64, 1), force=True)
        drive(cut_incidental_webs(ex, state), ex, state)
        self.assertEqual(state.count("string"), 1)
        self.assertEqual(world.web_scan_count, 0)
        self.assertEqual(ex.acts, ["equip", "dig", "equip"])
        self.assertEqual(world.held, "stone_pickaxe")

    def test_incidental_web_is_skipped_without_a_fresh_observation(self):
        world = StringWorld(webs=((2, 64, 1),))
        world.items["stone_pickaxe"] = 1
        ex, state = world.session()
        drive(cut_incidental_webs(ex, state), ex, state)
        self.assertEqual((state.count("string"), ex.acts), (0, []))

    def test_product_order_is_bow_then_rod_then_crossbow(self):
        world = StringWorld(stock=7)
        world.items.update(stick=9, iron_ingot=2, cobblestone=1, oak_planks=4)
        _, state = world.session()
        self.assertEqual(_next_string_product(state, "auto"), "bow")
        world.items["bow"] = 1
        state.set_inventory(world.inventory())
        self.assertEqual(_next_string_product(state, "auto"), "fishing_rod")
        world.items["fishing_rod"] = 1
        state.set_inventory(world.inventory())
        self.assertEqual(_next_string_product(state, "auto"), "tripwire_hook")
        world.items["tripwire_hook"] = 1
        state.set_inventory(world.inventory())
        self.assertEqual(_next_string_product(state, "auto"), "crossbow")

    def test_three_string_crafts_bow_before_finishing(self):
        world = StringWorld(stock=3)
        world.items.update(stick=3)
        ex, state = world.session()
        crafted = []

        def fake_craft(ex, state, item, **kwargs):
            crafted.append(item)
            ex.client.items[item] = ex.client.items.get(item, 0) + 1
            yield {"op": "craft", "item": item}

        with patch("mcagent.skills.string_gather.craft_recipe", side_effect=fake_craft):
            drive(GatherString(count=3, product="bow"), ex, state)
        self.assertEqual(crafted, ["bow"])
        self.assertEqual(state.count("bow"), 1)
        self.assertEqual(ex.acts, [])


class PortHuntTests(unittest.TestCase):
    def test_sealed_tunnel_port_is_opened_fought_through_and_sealed_again(self):
        world = PortHuntWorld()
        ex, state = world.session()
        state.tunnel_seal = TunnelSeal(
            (1, -20, 0), (0, -20, 0), 7, (state.world_scope(), state.connection_epoch),
            state.last_hurt_at, state.last_hurt_seq, 20,
        )
        with patch("mcagent.skills.mine_spider.wait_attack_cooldown"):
            drive(GatherString(count=2), ex, state)
        self.assertIn("dig", ex.acts)
        self.assertIn("attack", ex.acts)
        self.assertEqual(state.count("string"), 2)
        self.assertEqual((world.blocks.get((1, -20, 0)), world.blocks.get((1, -19, 0))),
                         ("cobblestone", "cobblestone"))

    def test_port_is_not_opened_at_hp_13(self):
        world = PortHuntWorld()
        world.st["health"] = 13
        ex, state = world.session()
        state.tunnel_seal = TunnelSeal(
            (1, -20, 0), (0, -20, 0), 7, (state.world_scope(), state.connection_epoch),
            state.last_hurt_at, state.last_hurt_seq, 13,
        )
        with self.assertRaises(EnvBlocked):
            drive(GatherString(count=2), ex, state)
        self.assertNotIn("dig", ex.acts)
        self.assertEqual(world.blocks.get((1, -20, 0)), "cobblestone")
