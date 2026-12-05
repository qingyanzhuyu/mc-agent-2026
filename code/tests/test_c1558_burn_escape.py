"""C-1558：着火后原地等重要把人烧死；掉血快于每秒 1 点必须离开伤害源。

现场（hs0 ep-001057）：on_fire=True、in_lava=False，位置一动不动，血量每秒掉约 3 点，
7 秒从 17 烧到 0。这里只验证离线控制流：掉血快时发出短控离开，掉血慢时仍然原地等火灭。
"""
import math
import time
import unittest
from unittest.mock import patch

from mcagent.runtime import CONTACT_FIRE_BLOCKS, Replan, fire_contact_cells
from mcagent.skills import escape
from mcagent.skills.base import _COOLDOWN
from mcagent.skills.safety_escape import EmergencyEscape
from mcagent.skills.testing import GridWorld, drive


class BurnWorld(GridWorld):
    """地表着火（in_lava=False、脚下没有火方块），伤害只体现在血量上。"""

    def __init__(self, *, per_status=0.0, per_second=0.0, burn_out_at=None,
                 hazards=None, items=None, extinguish_on_move=False):
        blocks = {(x, 63, z): "stone" for x in range(-4, 5) for z in range(-4, 5)}
        blocks.update(hazards or {})
        super().__init__(blocks=blocks, items=items or {})
        self.st.update(on_fire=True, in_lava=False, in_water=False, submerged=False)
        self.clock = 100.0
        self.last_sample = 100.0
        self.per_status = float(per_status)
        self.per_second = float(per_second)
        self.burn_out_at = burn_out_at
        self.extinguish_on_move = extinguish_on_move

    def status(self, **kw):
        if self.burn_out_at is not None and self.clock >= self.burn_out_at:
            self.st["on_fire"] = False
        hp = float(self.st.get("health", 20))
        if self.st.get("on_fire"):
            hp -= self.per_status
            hp -= self.per_second * max(0.0, self.clock - self.last_sample)
        self.st["health"] = max(1.0, hp)
        self.last_sample = self.clock
        return super().status(**kw)

    def sleep(self, seconds):
        self.clock += seconds

    def control(self, **keys):
        self.calls.append(("control", keys))
        if keys.get("forward"):
            x, y, z = self.st["pos"]
            yaw = keys["yaw"]
            self.st.update(pos=[x - math.sin(yaw) * 1.4, y, z - math.cos(yaw) * 1.4])
            if self.extinguish_on_move:
                self.st["on_fire"] = False
        return {"moved": 1.4}


class BurnEscapeTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(_COOLDOWN, clear=True))

    def douse(self, world, ex, state, *, expect_replan=False):
        with patch("mcagent.skills.escape.time.monotonic", side_effect=lambda: world.clock), \
                patch("mcagent.skills.escape.time.sleep", side_effect=world.sleep):
            skill = EmergencyEscape(intent="douse")
            try:
                steps = drive(skill, ex, state)
            except Replan as err:
                if not expect_replan:
                    raise
                return None, err
            self.assertEqual(skill.verify_done(state), "")
        return steps, None

    def test_fast_burn_moves_out_of_the_damage_source(self):
        # 每次 /status 掉 3 点（现场约每秒 3 点），单纯着火每秒只掉 1 点。
        world = BurnWorld(per_status=3.0, extinguish_on_move=True)
        ex, state = world.session()
        self.assertFalse(state.has_contact_fire())
        steps, _ = self.douse(world, ex, state)
        reasons = [step.get("reason") for step in steps if step["op"] == "control"]
        self.assertIn("burn_flee", reasons)
        waits_before_move = 0
        for step in steps:
            if step["op"] == "control" and step.get("reason") == "burn_flee":
                break
            if step["op"] == "wait_for_fire":
                waits_before_move += 1
        self.assertLessEqual(waits_before_move, 2)
        self.assertFalse(state.st["on_fire"])

    def test_plain_one_hp_per_second_keeps_waiting_in_place(self):
        world = BurnWorld(per_second=1.0, burn_out_at=107.0)
        ex, state = world.session()
        steps, _ = self.douse(world, ex, state)
        self.assertFalse(any(step.get("reason") == "burn_flee"
                             for step in steps if step["op"] == "control"))
        self.assertGreaterEqual(sum(step["op"] == "wait_for_fire" for step in steps), 10)
        self.assertFalse(state.st["on_fire"])

    def test_critical_health_leaves_before_waiting(self):
        world = BurnWorld(extinguish_on_move=True)
        world.st["health"] = 6.0
        ex, state = world.session()
        steps, _ = self.douse(world, ex, state)
        self.assertIn("burn_flee", [step.get("reason") for step in steps if step["op"] == "control"])
        self.assertEqual(sum(step["op"] == "wait_for_fire" for step in steps), 0)

    def test_no_verified_exit_pillars_up_instead_of_standing_in_the_flame(self):
        # 自己脚下就是火：四个方向的 3x3 都含它，没有可走的干地，只能垫高一层。
        world = BurnWorld(per_status=3.0, hazards={(0, 64, 0): "fire"}, items={"cobblestone": 2})
        ex, state = world.session()
        _, err = self.douse(world, ex, state, expect_replan=True)
        self.assertIsNotNone(err)
        self.assertIn("仍处于着火", str(err))
        self.assertTrue(any(op == "place" for op, _ in world.calls))

    def test_contact_fire_covers_floor_layer_and_campfire(self):
        self.assertIn("campfire", CONTACT_FIRE_BLOCKS)
        self.assertIn("soul_campfire", CONTACT_FIRE_BLOCKS)
        world = GridWorld(blocks={(0, 63, 0): "campfire"})
        ex, state = world.session()
        self.assertIn((0, 63, 0), set(fire_contact_cells(state.st["pos"])))
        contact, burning = escape._observe_contact_fire(
            ex, state, state.st, state.world_scope(), time.monotonic())
        self.assertIs(contact, True)
        self.assertIn((0, 63, 0), burning)
        self.assertTrue(state.has_contact_fire())


if __name__ == "__main__":
    unittest.main()
