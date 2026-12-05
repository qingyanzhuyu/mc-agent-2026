import math
import unittest
from unittest.mock import patch

from mcagent.client import ApiError
from mcagent.loop.policy import RulePlanner, _requires_physical_escape
from mcagent.runtime import EnvBlocked, Replan, Safety
from mcagent.skills.sightline import eye_to_point_dist
from mcagent.skills.t2_overworld import CatchAquaticMob
from mcagent.skills.testing import drive
from mcagent.skills.world_memo import memo_for

from test_stage2_overworld import OverworldTestWorld


class Pool(OverworldTestWorld):
    def __init__(self, *, day=True, enemy=False, hp=20, mob="cod", empty_bucket=False, roof=False):
        blocks = {(x, 63, z): "stone" for x in range(-3, 1) for z in range(-2, 3)}
        blocks.update({(x, y, z): "water" for x in range(1, 12)
                       for y in range(61, 64) for z in range(-2, 3)})
        if roof:
            blocks.update({(x, 64, z): "stone" for x in range(1, 12) for z in range(-2, 3)})
        name = "bucket" if empty_bucket else "water_bucket"
        super().__init__(blocks=blocks, items={name: 1}, entities=[
            {"id": 11, "name": mob, "type": "animal", "pos": [6.5, 61.5, 0.5]},
        ])
        self.st.update(is_day=day, time_of_day=6000 if day else 16000, health=hp, oxygen=20,
                       in_water=False, submerged=False)
        if enemy:
            self.st["nearest_hostile"] = {"id": 12, "name": "drowned", "dist": 14.0}
        self.now = 100.0
        self.elapsed_per_control = None
        self.aimed = None
        self.caught_wet = False
        self.surface_y = 62.6
        self.caught_submerged = False

    def move_to(self, *args, **kwargs):
        super().move_to(*args, **kwargs)
        if math.floor(self.st["pos"][0]) > 0:
            raise ApiError("path_not_found", "干地寻路无法走到鱼的位置")
        return {"pos": list(self.st["pos"])}

    def look(self, yaw=None, pitch=None, *, pos=None, entity_id=None):
        self.aimed = entity_id
        return {}

    def control(self, **keys):
        self.calls.append(("control", dict(keys)))
        ms = keys.get("ms", 0)
        self.now += self.elapsed_per_control if ms and self.elapsed_per_control is not None else ms / 1000
        x, y, z = self.st["pos"]
        if keys.get("forward"):
            yaw = keys["yaw"]
            length = 3 * ms / 1000
            x -= math.sin(yaw) * length
            z -= math.cos(yaw) * length
        if x >= 1:
            if keys.get("sneak"):
                y -= 0.65
            elif keys.get("jump") or not self.st["in_water"]:
                # Standing eye height in this fixture lets the test exercise a dip.
                y = min(self.surface_y, y + 0.65) if self.st["in_water"] else self.surface_y
            submerged = y < 62.3
            self.st.update(in_water=True, submerged=submerged, on_ground=False, oxygen=16 if submerged else 20)
        else:
            y = 64.0
            self.st.update(in_water=False, submerged=False, on_ground=True, oxygen=20)
        self.st["pos"] = [x, y, z]
        return {"pos": list(self.st["pos"])}

    def interact(self, pos, entity_id, item, *, stop_on=None):
        if entity_id is not None and item == "water_bucket":
            ent = next(e for e in self.entities if e["id"] == entity_id)
            if eye_to_point_dist(self.st, ent["pos"]) > 4 or not (not self.st["in_water"] or self.aimed == entity_id):
                raise ApiError("out_of_reach", "目标未在眼距内瞄准")
            self.caught_wet = self.st["in_water"]
            self.caught_submerged = self.st["submerged"]
        return super().interact(pos, entity_id, item, stop_on=stop_on)


class CatchFishSwimTests(unittest.TestCase):
    def run_skill(self, world, *, target="fish"):
        ex, state = world.session()
        with patch("mcagent.skills.aquatic_swim.monotonic", side_effect=lambda: world.now):
            drive(CatchAquaticMob(target=target), ex, state)
        return state

    def test_swims_to_fish_and_axolotl_with_water_or_empty_bucket_and_returns_dry(self):
        for target, mob, empty in (("fish", "cod", False), ("fish", "cod", True), ("axolotl", "axolotl", False)):
            with self.subTest(target=target, empty_bucket=empty):
                world = Pool(mob=mob, empty_bucket=empty)
                if target == "axolotl":
                    world.st["biome"] = "lush_caves"
                    world.blocks.update({(x, 69, z): "stone" for x in range(12) for z in range(-2, 3)})
                state = self.run_skill(world, target=target)
                self.assertEqual(state.count(mob + "_bucket"), 1)
                self.assertTrue(world.caught_wet)
                self.assertTrue(state.st["on_ground"])
                self.assertFalse(state.st["in_water"])

    def test_short_dip_then_rises_before_returning_to_shore(self):
        world = Pool()
        world.surface_y = 63.5
        state = self.run_skill(world)
        self.assertEqual(state.count("cod_bucket"), 1)
        self.assertTrue(world.caught_submerged)
        capture = next(i for i, (name, args) in enumerate(world.calls)
                       if name == "interact" and args["entity_id"] == 11)
        ascent = next(args for name, args in world.calls[capture + 1:] if name == "control")
        self.assertTrue(ascent.get("jump"))
        self.assertFalse(ascent.get("forward"))
        self.assertFalse(state.st["in_water"])

    def test_waiting_at_breathable_waterline_can_take_over_with_verified_bank(self):
        world = Pool()
        world.st.update(pos=[1.55, 62.6, 0.5], in_water=True, on_ground=False)
        state = self.run_skill(world)
        self.assertEqual(state.count("cod_bucket"), 1)
        self.assertFalse(state.st["in_water"])

    def test_night_open_water_and_critically_low_hp_never_launch(self):
        """C-1561：只挡真危险——夜里没有顶的岸位、生命不足 6、贴身敌怪。"""
        for options in ({"day": False}, {"hp": 5}):
            with self.subTest(options=options):
                world = Pool(**options)
                with self.assertRaises(Replan):
                    self.run_skill(world)
                self.assertTrue(world.st["on_ground"])
                self.assertFalse(any(action == "control" for action, _ in world.calls))
        world = Pool()
        world.st["nearest_hostile"] = {"id": 12, "name": "drowned", "dist": 2.0}
        with self.assertRaises(Replan):
            self.run_skill(world)
        self.assertFalse(any(action == "control" for action, _ in world.calls))

    def test_night_and_drowned_allow_in_reach_shore_catch(self):
        for options in ({"day": False}, {"enemy": True}):
            with self.subTest(options=options):
                world = Pool(**options)
                world.entities[0]["pos"] = [1.5, 63.5, 0.5]
                state = self.run_skill(world)
                self.assertEqual(state.count("cod_bucket"), 1)
                self.assertFalse(any(action == "control" for action, _ in world.calls))

    def test_search_deadline_returns_to_dry_ground_without_interacting(self):
        world = Pool()
        world.elapsed_per_control = 31
        with self.assertRaises(Replan):
            self.run_skill(world)
        self.assertGreaterEqual(world.now, 160)
        self.assertTrue(world.st["on_ground"])
        self.assertFalse(world.st["in_water"])
        self.assertFalse(any(action == "interact" for action, _ in world.calls))

    def test_lost_capture_receipt_yields_before_retreat_and_reaches_dry_ground(self):
        world = Pool()
        with patch.object(world, "interact", side_effect=ApiError("network", "回执丢失")) as interact:
            with self.assertRaisesRegex(Replan, "回执丢失"):
                self.run_skill(world)
        interact.assert_called_once()
        self.assertTrue(world.st["on_ground"])
        self.assertFalse(world.st["in_water"])

    def test_only_active_safe_swim_suppresses_surface_escape_and_abort_hands_it_back(self):
        world = Pool()
        ex, state = world.session()
        checks = []
        skill = CatchAquaticMob(target="fish")

        def inspect_steps():
            while not skill.step(ex, state):
                if not world.st["in_water"]:
                    yield skill.last
                    continue
                st = state.refresh_status(world, max_age_s=0)
                st = {**st, "submerged": True, "oxygen": 16}
                self.assertTrue(_requires_physical_escape(st))  # Same sample without a swim owner.
                self.assertFalse(_requires_physical_escape(st, state=state))
                self.assertTrue(_requires_physical_escape({**st, "oxygen": 4}, state=state))
                self.assertTrue(_requires_physical_escape({**st, "is_day": False}, state=state))
                self.assertTrue(_requires_physical_escape({**st, "nearest_hostile": {"name": "drowned", "dist": 15}}, state=state))
                state.set_status({**world.status(), "nearest_hostile": {"name": "drowned", "dist": 17}})
                self.assertIsNone(RulePlanner()._choose_safety_escape(state))
                state.set_status({**st, "oxygen": 4})
                self.assertIn("surface", {h["kind"] for h in Safety(state.config).hazards(state)})
                wet = world.status()
                del wet["oxygen"]
                state.set_status(wet)
                checks.append(True)
                skill.abort()
                self.assertTrue(_requires_physical_escape(state.st, state=state))
                decision = RulePlanner()._choose_safety_escape(state)
                self.assertEqual(decision.skill.args["intent"], "surface")
                self.assertIn("未确认干岸", decision.reason)
                yield skill.last
                return

        with patch("mcagent.skills.aquatic_swim.monotonic", side_effect=lambda: world.now):
            drive(inspect_steps(), ex, state)
        self.assertTrue(checks)


class WideBankPool(Pool):
    """C-1412：两格宽干石岸贴着三格深水塘，方便把不安全站位落在岸上。"""

    def __init__(self, entities):
        super().__init__()
        self.blocks = {(x, y, z): "stone" for x in range(-3, 3) for y in range(58, 64) for z in range(-3, 4)}
        self.blocks.update({(x, y, z): "water" for x in range(3, 12) for y in range(60, 64) for z in range(-3, 4)})
        self.entities = [dict(ent) for ent in entities]


class CatchFishStanceRecoveryTests(unittest.TestCase):
    """C-1412：靠近水中鱼后的不安全站位与目标游走不再连发 0s Replan。"""

    @staticmethod
    def drain(gen, ex):
        for _ in range(200):
            before = len(ex.acts)
            try:
                next(gen)
            except StopIteration as stop:
                return stop.value
            if len(ex.acts) - before > 1:
                raise AssertionError("一步内发了多个阻塞动作")
        raise AssertionError("生成器未结束")

    @staticmethod
    def approach_landing(world, pos, *, in_water=False, submerged=False):
        def fake_approach(*_args, **_kwargs):
            world.st.update(pos=[float(v) for v in pos], in_water=in_water, submerged=submerged,
                            on_ground=not (in_water or submerged))
            if False:
                yield
        return fake_approach

    def test_drifted_fish_switches_to_another_live_fish_in_reach(self):
        world = WideBankPool([{"id": 11, "name": "cod", "type": "animal", "pos": [6.5, 61.5, 0.5]}])
        ex, state = world.session()
        skill = CatchAquaticMob(target="fish")
        original = dict(world.entities[0])

        def swim_past(*_args, **_kwargs):
            world.st.update(pos=[2.5, 64.0, 0.5], in_water=False, submerged=False, on_ground=True)
            world.entities[:] = [
                {"id": 11, "name": "cod", "type": "animal", "pos": [14.5, 61.5, 0.5]},  # 游出 8 格复核半径
                {"id": 13, "name": "cod", "type": "animal", "pos": [4.5, 62.5, 0.5]},   # 站位上 4.5 格眼距内
            ]
            if False:
                yield

        with patch("mcagent.skills.t2_overworld._approach", swim_past):
            ent = self.drain(skill._approach_fish(ex, state, original, 32), ex)
        self.assertIsNotNone(ent)
        self.assertEqual(ent["id"], 13)

    def test_unsafe_bank_stance_after_approach_swims_with_verified_site(self):
        world = WideBankPool([{"id": 11, "name": "cod", "type": "animal", "pos": [6.5, 61.5, 0.5]}])
        ex, state = world.session()
        memo_for(state).set_mine_shaft((2, 66, 0), lowest_pos=(2, 63, 0),
                                       route=[(2, 66, 0), (2, 65, 0), (2, 64, 0), (2, 63, 0)])
        skill = CatchAquaticMob(target="fish")
        with patch("mcagent.skills.t2_overworld._approach", self.approach_landing(world, (2.5, 64.0, 0.5))), \
                patch("mcagent.skills.aquatic_swim.monotonic", side_effect=lambda: world.now):
            ent = self.drain(skill._approach_fish(ex, state, dict(world.entities[0]), 32), ex)
        self.assertIsNone(ent)  # 兜底捕捞已完成，调用方不应再交互原目标
        self.assertEqual(state.count("cod_bucket"), 1)
        self.assertTrue(world.st["on_ground"])
        self.assertFalse(world.st["in_water"])

    def test_unsafe_stance_without_swim_site_raises_cooldown_env_block(self):
        world = WideBankPool([{"id": 11, "name": "cod", "type": "animal", "pos": [6.5, 61.5, 0.5]}])
        ex, state = world.session()
        skill = CatchAquaticMob(target="fish")
        with patch("mcagent.skills.t2_overworld._approach",
                   self.approach_landing(world, (4.5, 62.0, 0.5), in_water=True, submerged=True)):
            with self.assertRaises(EnvBlocked) as raised:
                self.drain(skill._approach_fish(ex, state, dict(world.entities[0]), 32), ex)
        self.assertEqual(raised.exception.wake_on, "cooldown")
        self.assertEqual(raised.exception.retry_after_s, 30.0)
        self.assertTrue(memo_for(state).is_region_blocked("fishing_water:overworld", (0, 0)))
        self.assertEqual(state.count("cod_bucket"), 0)
