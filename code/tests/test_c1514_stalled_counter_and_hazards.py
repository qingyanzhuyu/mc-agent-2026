"""C-1514: two-stall counterattack / empty-hand pit cover, roof cut and hazard eject."""
import math
import unittest
from unittest.mock import patch

from mcagent.client import ApiError
from mcagent.loop.flee_retry import flee_retry_scope, record_flee_result, stalled_counter_target
from mcagent.loop.policy import CampaignPlanner
from mcagent.loop.starter_skills import EatFood
from mcagent.runtime import Replan
from mcagent.skills.base import _COOLDOWN
from mcagent.skills.escape import surface_roof_last_resort
from mcagent.skills.safety_escape import EmergencyEscape, eject_from_contact_hazard
from mcagent.skills.testing import GridWorld, drive

STALLED = "脱离未完成：敌对生物仍处于近战威胁距离，水平位移不足 0.35m"


class StallWorld(GridWorld):
    def __init__(self, mob="zombie", *, items=None, health=10, extra_blocks=None):
        blocks = {**{(x, 63, z): "stone" for x in range(-8, 5) for z in range(-3, 4)},
                  **(extra_blocks or {})}
        super().__init__(blocks=blocks, items=items)
        self.st.update(health=health, is_day=False)
        self.mob = {"id": 7, "type": "hostile", "name": mob, "pos": [2.5, 64.0, 0.5]}

    def get_entities(self, radius=10, **_):
        if self.mob is None or math.dist(self.st["pos"], self.mob["pos"]) > radius:
            return {"entities": []}
        return {"entities": [self.mob]}

    def status(self, **kw):
        st = super().status(**kw)
        if self.mob:
            st["nearest_hostile"] = {**self.mob, "dist": math.dist(st["pos"], self.mob["pos"])}
        return st

    def wait_ready(self, timeout=120):
        return self.status()

    def attack(self, entity_id, timeout_ms, **kw):
        self.calls.append(("attack", {"entity_id": entity_id, **kw}))
        self.mob = None
        return {"hits": 1, "killed": True}


class PitWorld(StallWorld):
    def __init__(self, *args, **kw):
        extra = {(x, 62, z): "stone" for x in range(-3, 4) for z in range(-3, 4)}
        super().__init__(*args, extra_blocks=extra, **kw)

    def dig(self, pos, collect=True, *, tool=None, stop_on=None):
        result = super().dig(pos, collect=collect, tool=tool, stop_on=stop_on)
        x, y, z = self.st["pos"]
        if tuple(pos) == (math.floor(x), math.floor(y) - 1, math.floor(z)):
            self.st["pos"] = [x, y - 1, z]
        return result


class WaterWorld(GridWorld):
    def __init__(self, *, blocks, items=None, oxygen=8):
        super().__init__(pos=(0.5, 60.0, 0.5), blocks=blocks, items=items)
        self.st.update(in_water=True, submerged=True, on_ground=False, oxygen=oxygen, health=12, is_day=False)

    def status(self, **kw):
        return {**super().status(**kw)}

    def wait_ready(self, timeout=120):
        return self.status()

    def get_block(self, pos, **_):
        return super().get_block(pos)

    def control(self, **keys):
        self.calls.append(("control", dict(keys)))
        x, y, z = self.st["pos"]
        if keys.get("forward"):
            dx = -math.sin(keys.get("yaw", 0.0))
            dz = -math.cos(keys.get("yaw", 0.0))
            self.st["pos"] = [x + 0.4 * dx, y, z + 0.4 * dz]
        return {"pos": list(self.st["pos"])}


class RefuseDigWorld(WaterWorld):
    def dig(self, pos, collect=True, *, tool=None, stop_on=None):
        self.calls.append(("dig", {"pos": list(pos)}))
        raise ApiError("undiggable", "solid ceiling refuses the cut")


class HazardWorld(GridWorld):
    def __init__(self, *, blocks, items=None):
        super().__init__(blocks=blocks, items=items)
        self.st.update(health=19, is_day=True, on_ground=True)

    def status(self, **kw):
        return {**super().status(**kw)}

    def wait_ready(self, timeout=120):
        return self.status()

    def events(self, since=0, limit=100):
        return {"events": [{"type": "hurt", "seq": 1, "source": "cactus", "damage": 1, "health": 19}],
                "last_seq": 1}

    def use_item(self, item, **kw):
        self.calls.append(("use_item", {"item": item}))
        self.items[item] -= 1
        return {"item": item, "food_before": 10, "food": 20, "health": self.st["health"]}


class StalledCounterTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(_COOLDOWN, clear=True))

    def stalled(self, world, state, moved=0.1):
        start = tuple(state.pos)
        world.st["pos"][0] -= moved
        state.set_status(world.status())
        return record_flee_result(state, flee_retry_scope(state), start, STALLED, fast=True, client=world)

    def test_two_stationary_flees_arm_the_same_melee_mob(self):
        world = StallWorld(health=10)
        ex, state = world.session()
        world.mob["pos"] = [state.pos[0] + 1.5, state.pos[1] + 1, state.pos[2]]
        state.set_status(world.status())
        self.stalled(world, state)
        self.assertIsNone(stalled_counter_target(state, world))
        self.stalled(world, state)
        self.assertEqual(stalled_counter_target(state, world), ("zombie", 7))

    def test_one_flee_at_six_hp_arms_the_counter(self):
        world = StallWorld(health=6)
        ex, state = world.session()
        world.mob["pos"] = [state.pos[0] + 1.5, state.pos[1] + 1, state.pos[2]]
        state.set_status(world.status())
        self.stalled(world, state)
        self.assertEqual(stalled_counter_target(state, world), ("zombie", 7))

    def test_four_hp_with_a_stone_sword_attacks_the_single_zombie(self):
        world = StallWorld(health=9, items={"stone_sword": 1})
        ex, state = world.session()
        planner = CampaignPlanner(
            mode="focus", focus_skill="emergency_escape", focus_args={"intent": "flee"},
            registry={"emergency_escape": EmergencyEscape},
        )
        world.mob["pos"] = [state.pos[0] + 1.5, state.pos[1] + 1, state.pos[2]]
        state.set_status(world.status())
        self.stalled(world, state)
        world.st["health"] = 4
        state.set_status(world.status())
        self.assertTrue(self.stalled(world, state))
        skill = planner.select(state, []).skill
        self.assertEqual(skill.counter_target, ("zombie", 7))
        drive(skill, ex, state)
        self.assertIn("attack", ex.acts)
        self.assertNotIn("place", ex.acts)

    def test_creeper_at_three_metres_keeps_retreating(self):
        world = StallWorld(mob="creeper", health=10)
        ex, state = world.session()
        world.mob["pos"] = [state.pos[0] + 3.0, state.pos[1] + 1, state.pos[2]]
        state.set_status(world.status())
        self.stalled(world, state)
        self.stalled(world, state)
        self.assertIsNone(stalled_counter_target(state, world))

    def test_empty_hands_dig_two_cells_and_cap_the_shaft(self):
        world = PitWorld(health=10)
        ex, state = world.session()
        planner = CampaignPlanner(
            mode="focus", focus_skill="emergency_escape", focus_args={"intent": "flee"},
            registry={"emergency_escape": EmergencyEscape},
        )
        world.mob["pos"] = [state.pos[0] + 1.5, state.pos[1] + 1, state.pos[2]]
        state.set_status(world.status())
        self.stalled(world, state)
        self.stalled(world, state)
        skill = planner.select(state, []).skill
        self.assertEqual(skill.counter_target, ("zombie", 7))
        drive(skill, ex, state)
        self.assertEqual(ex.acts, ["dig", "dig", "place"])
        self.assertEqual(state.pos[1], 62.0)
        self.assertEqual(world.blocks[(0, 64, 0)], "stone")


class SurfaceRoofLastResortTests(unittest.TestCase):
    @staticmethod
    def water_cell(x, y, z):
        return (x, y, z)

    def make_blocks(self, *, roof, open_column=None, roof_y=62):
        blocks = {}
        for x in range(-6, 7):
            for z in range(-6, 7):
                for y in (60, 61):
                    blocks[(x, y, z)] = "water"
                blocks[(x, roof_y, z)] = roof
        for y in range(60, 64):
            if open_column is not None:
                blocks[(open_column, y, 0)] = "air"
        return blocks

    def test_surface_solid_roof_cuts_the_head_ceiling_with_a_hand(self):
        world = WaterWorld(blocks=self.make_blocks(roof="stone"), oxygen=8)
        ex, state = world.session()
        drive(surface_roof_last_resort(ex, state), ex, state)
        self.assertEqual(ex.acts, ["dig"])
        self.assertNotIn((0, 62, 0), world.blocks)

    def test_surface_roof_still_refused_swims_toward_the_open_column(self):
        world = RefuseDigWorld(blocks=self.make_blocks(roof="stone", open_column=3), oxygen=8)
        ex, state = world.session()
        drive(surface_roof_last_resort(ex, state), ex, state)
        self.assertEqual(ex.acts[0], "dig")
        self.assertIn("control", ex.acts)
        self.assertGreater(state.pos[0], 0.5)
        forward = [args for op, args in world.calls if op == "control" and args.get("forward")]
        self.assertTrue(forward)

    def test_emergency_escape_retries_a_solid_roof_as_a_cut_instead_of_the_same_replan(self):
        world = WaterWorld(blocks=self.make_blocks(roof="stone"), oxygen=8)
        ex, state = world.session()

        def blocked(ex, state, intent, **kw):
            raise Replan("上浮未完成：实心顶板下无已验证脱险路径")
            yield  # pragma: no cover

        with patch("mcagent.skills.safety_escape._resolve_escape_hazard_step", return_value=blocked):
            with self.assertRaisesRegex(Replan, "实心顶板下无已验证脱险路径"):
                drive(EmergencyEscape(intent="surface"), ex, state)
        self.assertEqual(ex.acts, ["dig"])
        self.assertNotIn((0, 62, 0), world.blocks)

    def test_oxygen_at_five_places_a_block_then_digs_the_air_pocket(self):
        blocks = {(x, y, z): "water" for x in range(-6, 7) for z in range(-6, 7) for y in (60, 61, 62)}
        world = WaterWorld(blocks=blocks, items={"dirt": 2}, oxygen=4)
        ex, state = world.session()
        drive(surface_roof_last_resort(ex, state), ex, state)
        self.assertEqual(ex.acts[:2], ["place", "dig"])
        self.assertEqual(world.calls[0][1]["item"], "dirt")


class HazardEjectTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(_COOLDOWN, clear=True))

    def cactus_world(self, *, mob=False):
        blocks = {(x, 63, z): "stone" for x in range(0, 5) for z in range(-2, 3)}
        blocks[(0, 64, 0)] = "cactus"
        world = HazardWorld(blocks=blocks, items={"cooked_beef": 2})
        if mob:
            world.st["nearest_hostile"] = {"id": 7, "type": "hostile", "name": "zombie", "dist": 4.0}
        return world

    def test_cactus_hurt_ejects_two_blocks_before_eating(self):
        world = self.cactus_world()
        ex, state = world.session()
        state.drain(world)
        state.drain(world)
        self.assertIsNotNone(state.get_recent_hurt(6.0))
        drive(EatFood(), ex, state)
        self.assertEqual(ex.acts[0], "move_to")
        self.assertIn("use_item", ex.acts)
        self.assertLess(ex.acts.index("move_to"), ex.acts.index("use_item"))
        self.assertGreater(math.hypot(state.pos[0] - 0.5, state.pos[2] - 0.5), 1.9)

    def test_hostile_within_eight_blocks_keeps_the_normal_safety_path(self):
        world = self.cactus_world(mob=True)
        ex, state = world.session()
        state.drain(world)
        state.drain(world)
        drive(eject_from_contact_hazard(ex, state), ex, state)
        self.assertEqual(ex.acts, [])

    def test_bush_under_the_feet_moves_out_before_berry_harvest(self):
        blocks = {(x, 63, z): "stone" for x in range(0, 5) for z in range(-2, 3)}
        blocks[(0, 64, 0)] = "sweet_berry_bush"
        world = HazardWorld(blocks=blocks)
        ex, state = world.session()
        drive(eject_from_contact_hazard(ex, state, force=True, feet_only=True), ex, state)
        self.assertEqual(ex.acts, ["move_to"])
        self.assertNotEqual((math.floor(state.pos[0]), 64, math.floor(state.pos[2])), (0, 64, 0))


if __name__ == "__main__":
    unittest.main()
