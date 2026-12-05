import math
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from mcagent.loop.policy import CampaignPlanner, RulePlanner
from mcagent.runtime import Replan
from mcagent.skills.camp_base import ManageCampChest
from mcagent.skills.corpse_kit import prepare_starter_kit, starter_kit_possible
from mcagent.skills.corpse_recovery import must_recover_loot, plan_corpse_recovery, valuable_walk_budget
from mcagent.skills.mine_return import record_mine_trail
from mcagent.skills.mine_shelter import can_seal_mine
from mcagent.skills.testing import GridWorld, drive
from mcagent.skills.voxel_cache import voxel_cache_for
from mcagent.skills.world_memo import WorldResourceMemo, memo_for


class CorpseWorld(GridWorld):
    def __init__(self, *, floor=(), drops=(), night=False, items=None):
        super().__init__(blocks={(x, y - 1, z): "stone" for x, y, z in floor}, items=items)
        self.st.update(dimension="overworld", is_day=not night)
        self.drops = list(drops)
        self.armor = {}
        self.hostile_on_arrival = None
        self.hostile_on_arrival_name = "zombie"
        self.hostile_count_on_arrival = 1
        self.hostiles = []

    def get_entities(self, radius=32, types=None):
        if types and "hostile" in types:
            return {"entities": [
                {**entity, "type": "hostile", "name": entity.get("name", "zombie")}
                for entity in self.hostiles if math.dist(entity["pos"], self.st["pos"]) <= radius
            ]}
        return {"entities": [
            {"id": entity_id, "type": "item", "name": "item", "pos": pos, "item": f"{item}x1"}
            for entity_id, item, pos in self.drops if math.dist(pos, self.st["pos"]) <= radius
        ] if not types or "item" in types else []}

    def move_to(self, x=None, z=None, y=None, entity_id=None, rng=1, pos=None, timeout=None, *, stop_on=None):
        if entity_id is not None:
            _, _, pos = next(drop for drop in self.drops if drop[0] == entity_id)
        receipt = super().move_to(pos=pos, rng=rng, timeout=timeout, stop_on=stop_on)
        for drop in self.drops[:]:
            if math.dist(drop[2], pos) <= 0.6:
                self.items[drop[1]] = self.items.get(drop[1], 0) + 1
                self.drops.remove(drop)
        if self.hostile_on_arrival == tuple(pos):
            self.st["nearest_hostile"] = {"id": 30, "name": self.hostile_on_arrival_name, "dist": 4.0,
                                          "pos": [pos[0] + 4, pos[1], pos[2]]}
            self.hostiles = [{"id": 30 + i, "name": self.hostile_on_arrival_name,
                              "pos": [pos[0] + 4 + i, pos[1], pos[2]]}
                             for i in range(self.hostile_count_on_arrival)]
        return receipt

    def inventory(self, timeout=10):
        return {**super().inventory(timeout), "armor": self.armor.copy()}

    def equip(self, item, slot="hand", *, stop_on=None):
        result = super().equip(item, slot, stop_on=stop_on)
        if slot in ("head", "torso", "legs", "feet"):
            self.items[item] -= 1
            self.armor[slot] = {"name": item, "count": 1}
        return result


class StarterCorpseWorld(CorpseWorld):
    DEATH = (12, 60, 0)
    # The bounded starter-kit path applies to ordinary valuable loot, not the must-recover set.
    LOST = {"iron_pickaxe": 1, "iron_chestplate": 1}

    def __init__(self, *, nearby_wood=True, items=None):
        super().__init__(
            floor=[(x, 64, z) for x in range(-8, 14) for z in range(-2, 3)],
            drops=[(i, name, (12.5, 60, 0.5)) for i, name in enumerate(self.LOST, 1)],
            items=items,
        )
        for x in range(6, 14):
            for y in range(59, 64):
                for z in range(-1, 2):
                    self.blocks[x, y, z] = "stone"
        del self.blocks[self.DEATH], self.blocks[12, 61, 0]
        self.wood = {(-7, y, 0) for y in range(64, 67)} if nearby_wood else set()
        self.stone = {(x, 64, -2) for x in range(-4, 1)}
        self.blocks.update(dict.fromkeys(self.wood, "oak_log"))
        self.blocks.update(dict.fromkeys(self.stone, "stone"))
        self.descents = []

    def respawn(self, *, lost=None, age=0, route=()):
        ex, state = self.session()
        state._record_death()
        death = memo_for(state).record_death(
            self.DEATH, now=time.monotonic() - age, lost_items=self.LOST if lost is None else lost, mine_route=route,
        )
        state.respawn_corpse = (state.death_epoch, "overworld", death["id"])
        voxel_cache_for(state).get_block(self, (12, 62, 0))
        return ex, state

    def find_blocks(self, types=None, radius=16, limit=20, **_):
        cells = sorted(self.wood | self.stone | {
            p for p, name in self.blocks.items() if name == "crafting_table"
        }, key=lambda p: math.dist(p, self.st["pos"]))
        return {"blocks": [
            {"name": self.blocks[p], "pos": list(p)} for p in cells
            if self.blocks.get(p) in types and math.dist(p, self.st["pos"]) <= radius
        ][:limit]}

    def craft(self, item, count=1, *, stop_on=None):
        materials, output = {
            "oak_planks": ({"oak_log": 1}, 4),
            "stick": ({"oak_planks": 2}, 4),
            "crafting_table": ({"oak_planks": 4}, 1),
            "wooden_pickaxe": ({"oak_planks": 3, "stick": 2}, 1),
            "stone_pickaxe": ({"cobblestone": 3, "stick": 2}, 1),
        }[item]
        if item.endswith("_pickaxe"):
            assert any(name == "crafting_table" and math.dist(p, self.st["pos"]) <= 4
                       for p, name in self.blocks.items())
        for name, amount in materials.items():
            assert self.items.get(name, 0) >= amount * count
            self.items[name] -= amount * count
        self.items[item] = self.items.get(item, 0) + output * count
        self.calls.append(("craft", {"item": item}))
        return {"crafted": item, "gained": output * count}

    def dig(self, pos, collect=True, *, tool=None, stop_on=None):
        if tuple(pos) in self.stone:
            assert tool and tool.endswith("_pickaxe") and self.items.get(tool, 0) >= 1
            receipt = super().dig(pos, collect=False, tool=tool, stop_on=stop_on)
            self.items["cobblestone"] = self.items.get("cobblestone", 0) + 1
            return {**receipt, "gained": {"cobblestone": 1}}
        if not collect and pos[1] < 64:
            self.descents.append((self.items.get("stone_pickaxe", 0), self.items.get("cobblestone", 0)))
        return super().dig(pos, collect=collect, tool=tool, stop_on=stop_on)


class CoveredStoneWorld(StarterCorpseWorld):
    def __init__(self):
        super().__init__(nearby_wood=False, items={"oak_log": 3})
        for p in self.stone:
            del self.blocks[p]
        self.stone = {(x, 61, z) for x in range(-8, 6) for z in range(-2, 3)}
        self.covers = {(x, y, z) for x, _, z in self.stone for y in (62, 63)}
        self.blocks.update({p: "grass_block" if p[1] == 63 else "dirt" for p in self.covers})
        self.blocks.update(dict.fromkeys(self.stone | {(x, 60, z) for x, _, z in self.stone}, "stone"))

    def find_blocks(self, types=None, radius=16, limit=20, **kwargs):
        if {"dirt", "grass_block", "stone", "cobblestone"}.isdisjoint(types):
            return super().find_blocks(types, radius, limit, **kwargs)
        # Buried stone only enters the scan after the cover is actually removed.
        cells = sorted(self.stone | self.covers, key=lambda p: (math.dist(p, self.st["pos"]), p))
        return {"blocks": [
            {"name": self.blocks[p], "pos": list(p)} for p in cells
            if self.blocks.get(p) in types and math.dist(p, self.st["pos"]) <= radius
            and self.get_block((p[0], p[1] + 1, p[2]))["name"] == "air"
        ][:limit]}

    def dig(self, pos, collect=True, *, tool=None, stop_on=None):
        cell = tuple(pos)
        assert cell[::2] != (0, 0), "starter quarry altered the spawn column"
        assert cell[::2] != tuple(math.floor(v) for v in self.st["pos"][::2]), "dug underfoot"
        if cell in self.covers:
            assert not collect, "gateway may walk into the cut to pick up soil"
        receipt = super().dig(pos, collect=collect, tool=tool, stop_on=stop_on)
        if cell in self.stone and collect:
            # Exercise the gateway's follow-up movement to collect the drop (§4.2).
            assert abs(pos[1] - self.st["pos"][1]) <= 1, "no one-block return step from pickup"
            self.st["pos"] = [pos[0] + 0.5, pos[1], pos[2] + 0.5]
        return receipt


def record_loss(state, pos, *, age=0, cause="", dimension="overworld"):
    return memo_for(state).record_death(
        pos, now=time.monotonic() - age, cause=cause, dimension=dimension,
        lost_items={"iron_pickaxe": 1, "iron_chestplate": 1},
    )


def record_respawn(state, pos, *, age=0):
    state._record_death()
    death = record_loss(state, pos, age=age)
    state.respawn_corpse = (state.death_epoch, state.world_scope()[0], death["id"])
    return death


def recovery_chosen(state, *, target=None):
    return RulePlanner(min_verified="offline", target_goal=target).choose(state)


class CorpseRecoveryTests(unittest.TestCase):
    def test_must_recover_covers_diamond_tools_obsidian_and_the_lava_kit(self):
        for item in ("diamond_pickaxe", "obsidian", "diamond", "diamond_chestplate",
                     "lava_bucket", "flint_and_steel", "netherite_sword"):
            with self.subTest(item=item):
                self.assertTrue(must_recover_loot({item: 1}))
        for item in ("iron_pickaxe", "iron_chestplate", "bucket", "water_bucket", "cobblestone"):
            with self.subTest(item=item):
                self.assertFalse(must_recover_loot({item: 1}))

    def assert_recovers(self, decision):
        self.assertEqual(decision.skill.name, "manage_camp_chest")
        self.assertEqual(decision.skill.args, {"mode": "recover_corpse"})

    def assert_skips(self, decision):
        self.assertFalse(decision.skill and decision.skill.name == "manage_camp_chest"
                         and decision.skill.args["mode"] == "recover_corpse")

    def assert_recovery_deferred(self, state, failed_at, duration):
        with patch("mcagent.skills.corpse_recovery.monotonic") as now:
            for elapsed, allowed in ((0, False), (duration - 0.1, False), (duration, True)):
                with self.subTest(elapsed=elapsed):
                    now.return_value = failed_at + elapsed
                    self.assertEqual(plan_corpse_recovery(state, state.snapshot()) is not None, allowed)

    def test_empty_respawn_prioritizes_recovery_even_with_focused_goal(self):
        _, state = CorpseWorld().session()
        record_loss(state, (60, 64, 0))
        self.assert_recovers(recovery_chosen(state))
        self.assert_recovers(recovery_chosen(state, target="shiny_gear"))

    def test_fresh_respawn_recovers_before_food_and_focused_work(self):
        world = CorpseWorld(items={"apple": 1})
        world.st["food"] = 14
        _, state = world.session()
        self.assertEqual(recovery_chosen(state, target="shiny_gear").skill.name, "eat_food")
        death = record_respawn(state, (10, 64, 0))

        with (patch("mcagent.skills.corpse_recovery.monotonic", return_value=death["recorded_at"] + 300),
              patch("mcagent.loop.policy.card_hit") as hits):
            decision = recovery_chosen(state, target="shiny_gear")

        self.assert_recovers(decision)
        self.assertEqual(decision.skill.corpse_plan.death_id, death["id"])
        self.assertFalse(decision.skill.corpse_plan.delayed)
        self.assertIsNone(state.respawn_corpse)
        self.assertTrue(any(call.args[0] == "C-1305" for call in hits.call_args_list))

    def test_daytime_focus_mode_recovers_before_focused_skill(self):
        world = CorpseWorld(items={"apple": 1})
        world.st["food"] = 14
        _, state = world.session()
        planner = CampaignPlanner(mode="focus", focus_skill="eat_food")
        self.assertEqual(planner.select(state, []).skill.name, "eat_food")
        death = record_respawn(state, (10, 64, 0))
        decision = planner.select(state, [])
        self.assert_recovers(decision)
        self.assertEqual(decision.skill.corpse_plan.death_id, death["id"])

    def test_stale_respawn_does_not_expedite_but_unloaded_death_can_retry(self):
        world = CorpseWorld()
        _, state = world.session()
        death = record_respawn(state, (140, 64, 0), age=301)
        memo = memo_for(state)

        with patch("mcagent.skills.corpse_recovery.card_hit") as hits:
            self.assert_skips(recovery_chosen(state, target="shiny_gear"))

        self.assertTrue(any(call.args[0] == "C-1305" for call in hits.call_args_list))
        self.assertIsNone(state.respawn_corpse)
        self.assertEqual(memo.get_last_death()["status"], "pending")
        self.assertEqual(memo.get_last_death()["loaded_s"], 0)

        world.items["apple"] = 1
        state.set_inventory(world.inventory())
        decision = recovery_chosen(state)
        self.assert_recovers(decision)
        self.assertEqual(decision.skill.corpse_plan.death_id, death["id"])
        self.assertTrue(decision.skill.corpse_plan.delayed)

    def test_respawn_does_not_override_safe_mode_or_current_lava(self):
        for in_lava in (False, True):
            with self.subTest(in_lava=in_lava):
                world = CorpseWorld()
                _, state = world.session()
                record_respawn(state, (10, 64, 0))
                if in_lava:
                    world.st["in_lava"] = True
                    state.set_status(world.status())
                else:
                    state.safe_mode_until = time.monotonic() + 60

                decision = recovery_chosen(state)

                self.assert_skips(decision)
                if in_lava:
                    self.assertTrue(decision.safety_escape, decision.reason)
                else:
                    self.assertIn("safe_mode", decision.reason)

    def test_daytime_respawn_rejects_lava_or_deep_water_even_with_nearby_dry_bank(self):
        death = (5, 64, 0)
        for blocks in ({death: "lava"}, {death: "water", (5, 63, 0): "flowing_water"}):
            with self.subTest(blocks=blocks):
                world = CorpseWorld(floor=[(4, 64, 0)])
                world.blocks.update(blocks)
                ex, state = world.session()
                record_respawn(state, death)
                for cell in (*blocks, (4, 63, 0), (4, 64, 0), (4, 65, 0)):
                    voxel_cache_for(state).get_block(world, cell)

                with patch("mcagent.skills.corpse_recovery.card_hit") as hits:
                    self.assert_skips(recovery_chosen(state))

                self.assertTrue(any(call.args[0] == "C-1305" for call in hits.call_args_list))
                with self.assertRaises(Replan):
                    drive(ManageCampChest(mode="recover_corpse"), ex, state)
                self.assertFalse(any(op == "move_to" for op, _ in world.calls))

    def test_immediate_dispatch_range_and_unrecoverable_causes(self):
        for x, cause, dim, allowed in (
            (160, "", "overworld", True), (161, "", "overworld", False),
            (50, "lava", "overworld", False), (50, "fell out of the world", "overworld", False),
            (50, "bot burned to death", "overworld", False), (50, "", "the_nether", False),
        ):
            with self.subTest(x=x, cause=cause, dim=dim):
                _, state = CorpseWorld().session()
                record_loss(state, (x, 64, 0), cause=cause, dimension=dim)
                (self.assert_recovers if allowed else self.assert_skips)(recovery_chosen(state))

    def test_delayed_dispatch_uses_tools_or_four_inventory_food_points_up_to_400_blocks(self):
        for x, items, allowed in (
            (200, {}, False),
            (200, {"carrot": 1}, False),
            (200, {"apple": 1}, True),
            (200, {"stone_pickaxe": 1}, True),
            (200, {"stone_sword": 1}, True),
            (400, {"apple": 1}, True),
            (401, {"apple": 1}, False),
        ):
            with self.subTest(x=x, items=items):
                _, state = CorpseWorld(items=items).session()
                record_loss(state, (x, 64, 0), age=1200)
                (self.assert_recovers if allowed else self.assert_skips)(recovery_chosen(state))

    def test_arrival_budget_uses_loaded_seconds_not_wall_age(self):
        world = CorpseWorld(items={"apple": 1})
        _, state = world.session()
        memo = memo_for(state)
        death = record_loss(state, (80, 64, 0), age=1200)
        seen = time.monotonic() - 290
        memo.observe_death_position(None, now=death["recorded_at"])
        memo.observe_death_position(state.pos, now=seen)
        self.assert_recovers(recovery_chosen(state))

        memo.observe_death_position(state.pos, now=seen + 290)
        self.assertAlmostEqual(memo.get_last_death()["loaded_s"], 290)
        self.assert_skips(recovery_chosen(state))
        entry = memo.get_last_death()
        self.assertEqual(entry["status"], "abandoned")
        self.assertIn("30秒", entry["deferred_reason"])

    def test_running_recovery_abandons_before_the_next_hop_at_the_stop_loss(self):
        world = CorpseWorld(floor=[(x, 64, 0) for x in range(61)])
        ex, state = world.session()
        death = record_respawn(state, (60, 64, 0))
        with patch("mcagent.skills.corpse_recovery.monotonic", return_value=death["recorded_at"]) as clock:
            skill = recovery_chosen(state).skill
            self.assertEqual(skill.args, {"mode": "recover_corpse"})
            self.assertFalse(skill.step(ex, state))
            self.assertEqual(skill.last["op"], "move_to")
            clock.return_value += 271
            with self.assertRaisesRegex(Replan, "30秒止损线"):
                skill.step(ex, state)
        self.assertEqual([op for op, _ in world.calls if op == "move_to"], ["move_to"])
        self.assertEqual(memo_for(state).get_last_death()["status"], "abandoned")

    def test_night_near_only_and_active_threat_blocks_dispatch(self):
        for x, armor, sword, hostile, allowed in (
            (64, False, False, None, True), (65, False, False, None, False),
            (80, True, False, None, True), (80, False, True, None, True),
            (97, True, False, None, False), (30, True, False, {"name": "zombie", "dist": 6}, False),
        ):
            with self.subTest(x=x, armor=armor, sword=sword, hostile=hostile):
                world = CorpseWorld(night=True, items={"stone_sword": 1} if sword else None)
                world.st.update(nearest_hostile=hostile, armor_points=5 if armor else 0)
                _, state = world.session()
                record_respawn(state, (x, 64, 0))
                (self.assert_recovers if allowed else self.assert_skips)(recovery_chosen(state))

    def test_distant_night_death_waits_for_daylight_and_retry_kit(self):
        world = CorpseWorld(night=True)
        _, state = world.session()
        memo = memo_for(state)
        death = record_loss(state, (80, 64, 0), age=1200)
        with patch("mcagent.skills.corpse_recovery.monotonic", return_value=death["recorded_at"]):
            self.assert_skips(recovery_chosen(state))
        self.assertEqual(memo.get_last_death()["status"], "pending")

        world.st["is_day"] = True
        state.set_status(world.status())
        self.assert_skips(recovery_chosen(state))
        world.items["apple"] = 1
        state.set_inventory(world.inventory())
        self.assert_recovers(recovery_chosen(state))

    def test_open_hillside_below_high_spawn_is_a_surface_death(self):
        death = (12, 110, 0)
        world = CorpseWorld(floor=[death])
        world.st["pos"] = [0.5, 127, 0.5]
        _, state = world.session()
        memo_for(state).set_spawn(state.pos)
        for y in range(109, 130):
            voxel_cache_for(state).get_block(world, (death[0], y, death[2]))
        record_loss(state, death)

        self.assert_recovers(recovery_chosen(state))

    def test_lava_escape_has_priority_over_an_eligible_pending_death(self):
        world = CorpseWorld()
        _, state = world.session()
        record_loss(state, (10, 64, 0))
        self.assert_recovers(recovery_chosen(state))

        world.st["in_lava"] = True
        state.set_status(world.status())
        decision = recovery_chosen(state)
        self.assertTrue(decision.safety_escape, decision.reason)
        self.assert_skips(decision)
        self.assertEqual(memo_for(state).get_last_death()["status"], "pending")

    def test_night_mine_seal_has_priority_over_a_nearby_pending_death(self):
        route = ((-3, 13, 0), (-2, 12, 0), (-1, 12, 0), (0, 12, 0), (1, 12, 0), (2, 12, 0))
        world = CorpseWorld(floor=route, night=True, items={"cobblestone": 8, "stone_pickaxe": 1})
        world.st.update(pos=[0.5, 12, 0.5], time_of_day=12630)
        _, state = world.session()
        memo = memo_for(state)
        memo.set_mine_shaft(route[0], lowest_pos=route[-1], route=route)
        memo.record_death(route[-1], mine_route=route, lost_items={"iron_pickaxe": 1})
        self.assertTrue(can_seal_mine(state, state.st))

        decision = recovery_chosen(state)

        self.assertEqual(decision.skill and decision.skill.name, "night_shelter", decision.reason)
        self.assertEqual(memo.get_last_death()["status"], "pending")

    def test_water_at_death_blocks_night_dispatch_even_with_dry_neighbor(self):
        death = (-5, 64, -2)
        for pos, name in ((death, "water"), ((-5, 63, -2), "minecraft:flowing_water")):
            with self.subTest(pos=pos, name=name):
                world = CorpseWorld(floor=[(-4, 64, -2)], night=True)
                world.blocks[pos] = name
                _, state = world.session()
                record_loss(state, death)
                voxel_cache_for(state).get_block(world, pos)
                self.assertIsNone(plan_corpse_recovery(state, state.snapshot()))
                self.assert_skips(recovery_chosen(state))
                self.assertIsNotNone(memo_for(state).get_last_death())

    def test_daytime_water_recovery_requires_dry_bank_and_does_not_step_into_water(self):
        death = (5, 64, 0)
        for bank_x in (4, 3, None):
            with self.subTest(bank_x=bank_x):
                bank = (bank_x + 0.5, 64, 0.5) if bank_x is not None else None
                drops = [(1, "iron_pickaxe", bank)] if bank else []
                world = CorpseWorld(floor=[(bank_x, 64, 0)] if bank else (),
                                    drops=[*drops, (2, "diamond_sword", (5.5, 64, 0.5))])
                world.blocks[death] = "water"
                ex, state = world.session()
                record_loss(state, death)
                if bank:
                    steps = drive(ManageCampChest(mode="recover_corpse"), ex, state)
                    self.assertEqual(steps[-1]["result"]["recovered"], ["iron_pickaxe"])
                    self.assertEqual([tuple(args["pos"]) for op, args in world.calls if op == "move_to"], [bank])
                else:
                    self.assertIsNone(plan_corpse_recovery(state, state.snapshot(), client=world))
                    with self.assertRaises(Replan):
                        drive(ManageCampChest(mode="recover_corpse"), ex, state)
                    self.assertFalse(any(op == "move_to" for op, _ in world.calls))

    def test_shallow_water_uses_new_cobblestone_stance_when_no_dry_bank(self):
        death, drop = (4, 64, 0), (4.25, 65, 0.5)
        for start in (1, 2):
            with self.subTest(blocks=3 - start):
                world = CorpseWorld(floor=[(x, 65, 0) for x in range(start + 1)],
                                    drops=[(1, "iron_pickaxe", drop)], items={"cobblestone": 3 - start})
                world.st["pos"] = [start + 0.5, 65, 0.5]
                world.blocks.update({(x, 64, 0): "water" for x in range(start + 1, 5)})
                ex, state = world.session()
                record_respawn(state, death)
                voxel_cache_for(state).get_block(world, death)
                decision = recovery_chosen(state)
                self.assert_recovers(decision)
                steps = drive(decision.skill, ex, state)
                self.assertEqual(steps[-1]["result"]["recovered"], ["iron_pickaxe"])
                actions = [(op, tuple(args["pos"])) for op, args in world.calls if op in ("place", "move_to")]
                expected = [entry for x in range(start + 1, 4)
                            for entry in (("place", (x, 64, 0)), ("move_to", (x + 0.5, 65, 0.5)))]
                self.assertEqual(actions, expected + [("move_to", (3.69, 65, 0.5))])

    def test_pickup_refreshes_entity_ids_after_a_passive_batch(self):
        drop = (5.5, 64, 0.5)
        world = CorpseWorld(floor=[(x, 64, 0) for x in range(6)],
                            drops=[(1, "iron_pickaxe", drop), (2, "iron_chestplate", drop)])
        world.st["pos"] = [4.5, 64, 0.5]
        ex, state = world.session()
        record_loss(state, (4, 64, 0))
        drive(ManageCampChest(mode="recover_corpse"), ex, state)
        entry = memo_for(state).get_last_death()
        self.assertEqual(entry["status"], "recovered")
        self.assertEqual(entry["recovered_items"], {"iron_pickaxe": 1, "iron_chestplate": 1})
        self.assertEqual([op for op, _ in world.calls if op == "move_to"], ["move_to"])

    def test_fresh_roofed_death_60_blocks_away_stages_then_cuts_a_new_stair(self):
        death = (60, 60, 0)
        world = CorpseWorld(floor=[(x, 64, 0) for x in range(61)],
                            drops=[(1, "iron_pickaxe", (60.5, 60, 0.5))],
                            items={"iron_pickaxe": 1, "cobblestone": 2}, night=True)
        for x in range(55, 62):
            for y in range(59, 64):
                for z in range(-1, 2):
                    world.blocks[x, y, z] = "stone"
        del world.blocks[death], world.blocks[60, 61, 0]
        ex, state = world.session()
        record_respawn(state, death)
        voxel_cache_for(state).get_block(world, (60, 62, 0))
        decision = recovery_chosen(state, target="shiny_gear")
        self.assert_recovers(decision)
        self.assertFalse(decision.skill.corpse_plan.stairs)
        steps = drive(decision.skill, ex, state)
        self.assertTrue(any(step["op"] == "dig" and step["pos"][1] < 64 for step in steps))
        self.assertEqual(steps[-1]["result"]["recovered"], ["iron_pickaxe"])

    def test_roofed_rush_can_plan_starter_kit_from_stock_or_nearby_sources(self):
        for items, nearby_wood, expected in (
            ({}, True, True),
            ({"oak_planks": 4}, False, True),
            ({"iron_pickaxe": 1}, False, True),
            ({}, False, False),
        ):
            with self.subTest(items=items, nearby_wood=nearby_wood):
                world = StarterCorpseWorld(nearby_wood=nearby_wood, items=items)
                _, state = world.respawn()
                plan = plan_corpse_recovery(state, state.snapshot(), client=world)
                if not expected:
                    self.assertIsNone(plan)
                    continue
                self.assertTrue(plan.rush and plan.excavate and plan.needs_starter_kit)
                self.assertFalse(plan.stairs)
                self.assertFalse(memo_for(state).get_last_death().get("deferred_reason"))

        for loss in ({"diamond_sword": 1}, None):
            world = StarterCorpseWorld()
            _, state = world.respawn(lost=loss, age=301 if loss is None else 0)
            self.assertIsNone(plan_corpse_recovery(state, state.snapshot(), client=world))

    def test_empty_respawn_crafts_stone_pick_and_keeps_two_seals_before_cutting(self):
        world = StarterCorpseWorld()
        ex, state = world.respawn()

        steps = drive(ManageCampChest(mode="recover_corpse"), ex, state)

        self.assertTrue(world.descents)
        self.assertTrue(all(pick == 1 and cobble >= 2 for pick, cobble in world.descents))
        self.assertEqual(steps[-1]["result"]["recovered"], sorted(world.LOST))
        self.assertEqual(memo_for(state).get_last_death()["recovered_items"], world.LOST)

    def test_empty_respawn_crafts_kit_before_following_the_recorded_mine(self):
        world = StarterCorpseWorld()
        route = tuple((x, max(60, 71 - x), 0) for x in range(7, 13))
        for x, y, z in route:
            for dy in range(3):
                world.blocks.pop((x, y + dy, z), None)
        ex, state = world.respawn(route=route)

        plan = plan_corpse_recovery(state, state.snapshot(), client=world)
        self.assertTrue(plan.rush and plan.needs_starter_kit)
        self.assertEqual(plan.stairs, route)
        self.assertFalse(plan.excavate)
        # can_start() gates dispatch without an executor client; the route must still be offered,
        # and recover_corpse re-plans with observations before deciding to resupply.
        self.assertIsNotNone(plan_corpse_recovery(state, state.snapshot()))
        steps = drive(ManageCampChest(mode="recover_corpse"), ex, state)

        craft_at = next(i for i, step in enumerate(steps)
                        if step["op"] == "craft" and step.get("item") == "stone_pickaxe")
        down_at = next(i for i, step in enumerate(steps) if step["op"] == "move_to" and step["pos"][1] < 64)
        self.assertLess(craft_at, down_at)
        self.assertEqual(state.count("cobblestone"), 2)
        self.assertEqual(memo_for(state).get_last_death()["recovered_items"], world.LOST)

    def test_underground_death_off_route_uses_starter_kit_for_saved_mine_prefix(self):
        world = StarterCorpseWorld()
        _, state = world.session()
        memo = memo_for(state)
        route = [(2, 63, 2), (3, 62, 2), (4, 61, 2), (5, 60, 2)]
        memo.set_mine_shaft(route[0], lowest_y=58, lowest_pos=route[-1], heading=(1, 0), route=route)
        world.blocks[(6, 57, 2)] = "stone"
        world.blocks[(6, 61, 2)] = "stone"  # A roof above the death classifies it as underground.
        voxel_cache_for(state).get_block(world, (6, 61, 2))
        memo.record_death((6, 58, 2), lost_items={"iron_pickaxe": 1})

        plan = plan_corpse_recovery(state, state.snapshot(), client=world)

        self.assertIsNotNone(plan)
        self.assertTrue(plan.rush and plan.excavate and plan.needs_starter_kit)
        self.assertEqual(plan.stairs, tuple(route))
        self.assertFalse(memo.get_last_death().get("deferred_reason"))

    def test_strips_dry_cover_and_returns_with_stone_pick_and_two_seals(self):
        world = CoveredStoneWorld()
        ex, state = world.session()
        origin = state.pos
        memo_for(state).set_spawn(origin)

        self.assertFalse(world.find_blocks(types=("stone", "cobblestone"))["blocks"])
        self.assertTrue(starter_kit_possible(state, origin, world))
        steps = drive(prepare_starter_kit(ex, state, origin, deadline=time.monotonic() + 35,
                                          check=lambda: state.refresh_status(world, max_age_s=0)), ex)

        wood_pick_at = next(i for i, step in enumerate(steps)
                            if step["op"] == "craft" and step.get("item") == "wooden_pickaxe")
        cuts = [(i, tuple(step["pos"])) for i, step in enumerate(steps) if step["op"] == "dig"]
        self.assertTrue(all(i > wood_pick_at for i, _ in cuts))
        self.assertEqual(sum(p in world.stone for _, p in cuts), 5)
        self.assertEqual(state.count("stone_pickaxe"), 1)
        self.assertEqual(state.count("cobblestone"), 2)
        self.assertEqual(state.pos[1], origin[1])

    def test_ready_pick_only_mines_the_missing_seals_before_cutting(self):
        world = StarterCorpseWorld(nearby_wood=False, items={"iron_pickaxe": 1, "cobblestone": 1})
        ex, state = world.respawn()

        drive(ManageCampChest(mode="recover_corpse"), ex, state)

        self.assertTrue(world.descents)
        self.assertEqual(world.descents[0], (0, 2))
        self.assertFalse(any(op == "craft" for op, _ in world.calls))
        self.assertEqual(memo_for(state).get_last_death()["recovered_items"], world.LOST)

    def test_starter_kit_stops_before_the_next_action_at_the_kit_deadline(self):
        world = StarterCorpseWorld()
        ex, state = world.respawn()
        started = time.monotonic()
        skill = ManageCampChest(mode="recover_corpse")
        with patch("mcagent.skills.corpse_recovery.monotonic", return_value=started) as clock:
            self.assertFalse(skill.step(ex, state))
            self.assertEqual(skill.last["op"], "move_to")
            clock.return_value += 35
            with self.assertRaisesRegex(Replan, "补给已用完时间预算"):
                skill.step(ex, state)
        self.assertEqual(ex.acts, ["move_to"])

    def test_close_corpse_keeps_going_past_the_thirty_second_cutoff(self):
        world = StarterCorpseWorld()
        ex, state = world.respawn(age=239)
        memo = memo_for(state)
        started = time.monotonic()
        memo.observe_death_position(None)
        memo.observe_death_position(state.pos, now=started - 239)
        memo.observe_death_position(state.pos, now=started)
        skill = ManageCampChest(mode="recover_corpse")
        skill.corpse_plan = plan_corpse_recovery(state, state.snapshot(), client=world)
        self.assertIsNotNone(skill.corpse_plan)
        self.assertFalse(skill.corpse_plan.delayed)
        self.assertLess(skill.corpse_plan.dist, 20)
        with patch("mcagent.skills.corpse_recovery.monotonic", return_value=started) as clock:
            self.assertFalse(skill.step(ex, state))
            clock.return_value += 31
            # 12 blocks from the corpse: the old 30-second reserve no longer abandons the run.
            self.assertFalse(skill.step(ex, state))
            clock.return_value += 31
            with self.assertRaisesRegex(Replan, "补给已用完时间预算|剩余时间"):
                skill.step(ex, state)
        self.assertEqual(memo.get_last_death()["status"], "pending")

    def test_nondry_surface_death_falls_back_to_dry_ground_and_collects_nearby_drop(self):
        death = (6, 64, 0)
        drop = (5.5, 64, 1.5)
        world = CorpseWorld(floor=[*((x, 64, 0) for x in range(6)), (5, 64, 1)],
                            drops=[(1, "iron_pickaxe", drop)])
        world.blocks[death] = "oak_leaves"
        ex, state = world.session()
        record_loss(state, death)

        steps = drive(ManageCampChest(mode="recover_corpse"), ex, state)

        moves = [tuple(args["pos"]) for op, args in world.calls if op == "move_to"]
        landing = moves[0]
        self.assertLessEqual(math.dist(landing, (6.5, 64, 0.5)), 2)
        self.assertNotEqual(landing, (6.5, 64, 0.5))
        x, y, z = map(math.floor, landing)
        self.assertEqual(world.get_block((x, y - 1, z))["name"], "stone")
        self.assertEqual(world.get_block((x, y, z))["name"], "air")
        self.assertEqual(world.get_block((x, y + 1, z))["name"], "air")
        self.assertEqual(moves[-1], drop)
        self.assertEqual(steps[-1]["result"]["recovered"], ["iron_pickaxe"])
        death_entry = memo_for(state).get_last_death()
        self.assertEqual(death_entry["status"], "pending")
        self.assertEqual(death_entry["recovered_items"], {"iron_pickaxe": 1})

    def test_water_in_short_hop_corridor_uses_observed_dry_side(self):
        death = (17, 64, 0)
        drop = (17.5, 64, 0.5)
        bank = (8, 64, 2)
        world = CorpseWorld(floor=[(0, 64, 0), bank, death], drops=[(1, "iron_pickaxe", drop)])
        for x in range(4, 11):
            for z in (-1, 0, 1):
                world.blocks[(x, 64, z)] = "water"
        ex, state = world.session()
        memo_for(state).record_death(death, lost_items={"iron_pickaxe": 1})

        drive(ManageCampChest(mode="recover_corpse"), ex, state)

        moves = [tuple(args["pos"]) for op, args in world.calls if op == "move_to"]
        self.assertEqual(moves[0], (8.5, 64, 2.5))
        self.assertEqual(memo_for(state).get_last_death()["status"], "recovered")

    def test_blocked_route_defers_this_death_but_not_a_new_death(self):
        # No dry intermediate stance to a known dry destination beyond the short-hop range.
        world = CorpseWorld(floor=[(24, 64, 0)])
        ex, state = world.session()
        record_loss(state, (24, 64, 0))
        memo = memo_for(state)
        failed_at = time.monotonic()
        with patch("mcagent.skills.corpse_recovery.monotonic", return_value=failed_at):
            with self.assertRaisesRegex(Replan, "无已观察到的安全短跳落点"):
                drive(ManageCampChest(mode="recover_corpse"), ex, state)
        with patch("mcagent.skills.corpse_recovery.monotonic", return_value=failed_at + 60):
            self.assertIsNone(plan_corpse_recovery(state, state.snapshot()))
        world.items["apple"] = 1
        state.set_inventory(world.inventory())
        self.assert_recovery_deferred(state, failed_at, 60)
        self.assert_skips(recovery_chosen(state))
        world.items.clear()
        state.set_inventory(world.inventory())
        memo.record_death((24, 64, 0), now=failed_at + 5, lost_items={"iron_pickaxe": 1})
        with patch("mcagent.skills.corpse_recovery.monotonic", return_value=failed_at + 5):
            self.assertIsNotNone(plan_corpse_recovery(state, state.snapshot()))

    def test_two_unsafe_approaches_defer_dispatch_past_oscillation_window(self):
        death, bank = (24, 64, 0), (23.5, 64, 0.5)
        for failures in ((False, True), (True, False), (True, True), (False, False)):
            with self.subTest(hostile_on_each_attempt=failures):
                world = CorpseWorld(floor=[(0, 64, 0), (17, 64, 0), (23, 64, 0)], items={"apple": 1})
                world.blocks[death] = "water"
                ex, state = world.session()
                record_loss(state, death)
                cache = voxel_cache_for(state)
                for cell in (death, (23, 63, 0), (23, 64, 0), (23, 65, 0)):
                    cache.get_block(world, cell)
                first_failure = time.monotonic()
                with patch("mcagent.skills.corpse_recovery.monotonic") as now:
                    now.return_value = first_failure
                    for hostile in failures:
                        world.st["pos"] = [17.5 if hostile else 0.5, 64, 0.5]
                        world.hostile_on_arrival = bank if hostile else None
                        world.hostile_on_arrival_name = "creeper"
                        state.set_status(world.status())
                        decision = recovery_chosen(state)
                        self.assert_recovers(decision)
                        reason = "回收装备途中遇近敌" if hostile else "无已观察到的安全短跳落点"
                        with self.assertRaisesRegex(Replan, reason):
                            drive(decision.skill, ex, state)
                        world.st.pop("nearest_hostile", None)
                        state.set_status(world.status())
                        self.assert_skips(recovery_chosen(state))
                        now.return_value += 30 if hostile else 60

                    self.assert_skips(recovery_chosen(state))
                    now.return_value = first_failure + 180
                    self.assert_skips(recovery_chosen(state))
                    now.return_value = first_failure + 181
                    self.assert_recovers(recovery_chosen(state))

    def test_interleaved_deaths_keep_separate_approach_failures(self):
        world = CorpseWorld(floor=[(24, 64, 0), (28, 64, 0)], items={"apple": 1})
        ex, state = world.session()
        old = record_loss(state, (24, 64, 0))
        first_failure = time.monotonic()
        with patch("mcagent.skills.corpse_recovery.monotonic") as now:
            for elapsed, death in ((0, old), (1, None), (60, old)):
                now.return_value = first_failure + elapsed
                if death is None:
                    new = memo_for(state).record_death((28, 64, 0), now=now.return_value,
                                                       lost_items={"iron_pickaxe": 1})
                    death = new
                decision = recovery_chosen(state)
                self.assert_recovers(decision)
                self.assertEqual(decision.skill.corpse_plan.death_id, death["id"])
                with self.assertRaisesRegex(Replan, "无已观察到的安全短跳落点"):
                    drive(decision.skill, ex, state)

            self.assert_skips(recovery_chosen(state))
            now.return_value = first_failure + 61
            decision = recovery_chosen(state)
            self.assert_recovers(decision)
            self.assertEqual(decision.skill.corpse_plan.death_id, new["id"])

    def test_missing_pickup_breaks_the_approach_failure_streak(self):
        world = CorpseWorld(floor=[(24, 64, 0)], items={"apple": 1})
        ex, state = world.session()
        record_loss(state, (24, 64, 0))
        first_failure = time.monotonic()
        with patch("mcagent.skills.corpse_recovery.monotonic") as now:
            for elapsed, x, reason in (
                (0, 0.5, "无已观察到的安全短跳落点"),
                (60, 24.5, "未确认拾取本条台账的贵重掉落"),
                (120, 0.5, "无已观察到的安全短跳落点"),
            ):
                now.return_value = first_failure + elapsed
                world.st["pos"] = [x, 64, 0.5]
                state.set_status(world.status())
                decision = recovery_chosen(state)
                self.assert_recovers(decision)
                with self.assertRaisesRegex(Replan, reason):
                    drive(decision.skill, ex, state)

            now.return_value = first_failure + 180
            self.assert_recovers(recovery_chosen(state))

    def test_failed_route_recheck_breaks_the_approach_failure_streak(self):
        world = CorpseWorld(floor=[(24, 64, 0)], items={"apple": 1})
        ex, state = world.session()
        record_loss(state, (24, 64, 0))
        first_failure = time.monotonic()
        with patch("mcagent.skills.corpse_recovery.monotonic") as now:
            now.return_value = first_failure
            with self.assertRaisesRegex(Replan, "无已观察到的安全短跳落点"):
                drive(recovery_chosen(state).skill, ex, state)

            now.return_value = first_failure + 60
            decision = recovery_chosen(state)
            self.assert_recovers(decision)
            world.st["on_ground"] = False
            state.set_status(world.status())
            with self.assertRaisesRegex(Replan, "安全路线不满足回收条件"):
                drive(decision.skill, ex, state)

            world.st["on_ground"] = True
            state.set_status(world.status())
            with self.assertRaisesRegex(Replan, "无已观察到的安全短跳落点"):
                drive(recovery_chosen(state).skill, ex, state)
            now.return_value = first_failure + 120
            self.assert_recovers(recovery_chosen(state))

    def test_same_death_does_not_inherit_approach_failure_after_dimension_round_trip(self):
        world = CorpseWorld(floor=[(24, 64, 0)], items={"apple": 1})
        ex, state = world.session()
        record_loss(state, (24, 64, 0))
        first_failure = time.monotonic()
        with patch("mcagent.skills.corpse_recovery.monotonic") as now:
            for elapsed in (0, 60):
                now.return_value = first_failure + elapsed
                with self.assertRaisesRegex(Replan, "无已观察到的安全短跳落点"):
                    drive(ManageCampChest(mode="recover_corpse"), ex, state)
                if not elapsed:
                    state.set_status({**world.status(), "dimension": "the_nether"})
                    state.set_status(world.status())
            now.return_value = first_failure + 120
            self.assert_recovers(recovery_chosen(state))

    def test_blocked_mine_route_retries_after_each_60_second_cooldown(self):
        route = ((0, 64, 0), (1, 63, 0))
        world = CorpseWorld(floor=route, items={"stone_pickaxe": 1})
        world.blocks[route[-1]] = "stone"
        ex, state = world.session()
        memo = memo_for(state)
        failed_at = time.monotonic()
        memo.record_death(route[-1], now=failed_at - 30, mine_route=route, lost_items={"iron_pickaxe": 1})
        with patch("mcagent.skills.corpse_recovery.monotonic") as now:
            for elapsed in (0, 60, 120, 180):
                now.return_value = failed_at + elapsed
                self.assertIsNotNone(plan_corpse_recovery(state, state.snapshot()))
                with self.assertRaisesRegex(Replan, "旧矿道有阻塞"):
                    drive(ManageCampChest(mode="recover_corpse"), ex, state)
                now.return_value += 59.9
                self.assertIsNone(plan_corpse_recovery(state, state.snapshot()))
            now.return_value = failed_at + 240
            self.assertIsNotNone(plan_corpse_recovery(state, state.snapshot()))
        self.assertEqual(memo.get_last_death()["status"], "pending")

    def test_deep_death_requires_route_and_walks_recorded_steps(self):
        # Turn before heading down: this death cannot be reached using a straight shaft guess.
        route = [(1, 64, 1), (1, 63, 2), *((i, 64 - i, 2) for i in range(2, 105))]
        drop = (104.5, -40, 2.5)
        world = CorpseWorld(floor=[(0, 64, 0), *route], drops=[(1, "iron_pickaxe", drop)], items={"apple": 1})
        roof = (104, -34, 2)
        world.blocks[roof] = "stone"
        ex, state = world.session()
        memo = memo_for(state)
        voxel_cache_for(state).get_block(world, roof)
        memo.record_death(drop, lost_items={"iron_pickaxe": 1})
        self.assert_skips(recovery_chosen(state))
        memo.set_mine_shaft(route[0], lowest_y=-40, lowest_pos=route[-1], heading=(1, 0), route=route)
        skill = recovery_chosen(state).skill
        self.assertEqual(skill.args, {"mode": "recover_corpse"})
        steps = drive(skill, ex, state)
        positions = [tuple(args["pos"]) for name, args in world.calls if name == "move_to"]
        self.assertEqual(positions[0], (1.5, 64, 1.5))
        self.assertIn((1.5, 63, 2.5), positions)
        self.assertEqual(steps[-1]["result"]["recovered"], ["iron_pickaxe"])
        self.assertEqual(skill.verify_done(state), "")
        self.assertEqual(memo_for(state).get_last_death()["status"], "recovered")

    def test_recovering_the_latest_death_leaves_older_death_available(self):
        world = CorpseWorld(floor=[(x, 64, 0) for x in range(31)], drops=[
            (1, "diamond_sword", (5.5, 64, 0.5)), (2, "iron_pickaxe", (30.5, 64, 0.5)),
        ])
        ex, state = world.session()
        memo = memo_for(state)
        old = memo.record_death((5, 64, 0), now=time.monotonic() - 5,
                                lost_items={"diamond_sword": 1})
        latest = memo.record_death((30, 64, 0), lost_items={"iron_pickaxe": 1})

        first = recovery_chosen(state)
        self.assert_recovers(first)
        steps = drive(first.skill, ex, state)
        self.assertEqual(steps[-1]["result"]["recovered"], ["iron_pickaxe"])
        self.assertEqual(first.skill.verify_done(state), "")
        self.assertEqual([(row["id"], row["status"]) for row in memo.death_ledger()],
                         [(latest["id"], "recovered"), (old["id"], "pending")])
        self.assertEqual(memo.get_last_death()["id"], latest["id"])

        second = recovery_chosen(state)
        self.assert_recovers(second)
        steps = drive(second.skill, ex, state)
        self.assertEqual(steps[-1]["result"]["recovered"], ["diamond_sword"])
        self.assertEqual(second.skill.verify_done(state), "")
        self.assertEqual([row["status"] for row in memo.death_ledger()], ["recovered", "recovered"])

    def test_live_mine_route_can_be_saved_at_death_not_reused_as_live_work(self):
        from mcagent.skills.mine_return import death_mine_route, recorded_mine_waypoints

        _, state = CorpseWorld().session()
        route = [(i + 0.5, 64 - i, 0.5) for i in range(12)]
        record_mine_trail(state, route, scope=state.world_scope(), dry_descent=True, surface_entry=True)
        state._record_death()
        self.assertEqual(death_mine_route(state, route[-1], "overworld"), tuple((i, 64 - i, 0) for i in range(12)))
        self.assertEqual(list(recorded_mine_waypoints(state)), [])

    def test_prioritizes_gear_equips_armor_before_next_pickup_and_reports_gains(self):
        world = CorpseWorld(floor=[(x, 64, 0) for x in range(13)], drops=[
            (1, "dirt", (7.5, 64, 0.5)), (2, "iron_chestplate", (8.5, 64, 0.5)),
            (3, "iron_pickaxe", (10.5, 64, 0.5)), (4, "diamond_sword", (12.5, 64, 0.5)),
        ])
        ex, state = world.session()
        record_loss(state, (5, 64, 0))
        steps = drive(ManageCampChest(mode="recover_corpse"), ex, state)
        pickup = [(name, tuple(args["pos"]) if name == "move_to" else (args["item"], args["slot"]))
                  for name, args in world.calls if name in ("move_to", "equip")]
        armor = pickup.index(("equip", ("iron_chestplate", "torso")))
        self.assertEqual(pickup[armor - 1], ("move_to", (8.5, 64, 0.5)))
        self.assertLess(armor, pickup.index(("move_to", (10.5, 64, 0.5))))
        self.assertLess(pickup.index(("equip", ("diamond_sword", "hand"))), pickup.index(("move_to", (7.5, 64, 0.5))))
        self.assertIn(("equip", ("iron_pickaxe", "hand")), pickup)
        self.assertEqual(steps[-1]["op"], "corpse_recovery")
        self.assertCountEqual(steps[-1]["result"]["recovered"], ["iron_chestplate", "iron_pickaxe", "diamond_sword", "dirt"])
        self.assertEqual(world.armor["torso"]["name"], "iron_chestplate")

    def test_recovery_collects_restart_supplies_before_other_valuables(self):
        items = ["dirt", "diamond_sword", "diamond_pickaxe", "bucket", "water_bucket", "iron_ingot"]
        drops = [(i, item, (i + 7.5, 64, 0.5)) for i, item in enumerate(items)]
        world = CorpseWorld(floor=[(x, 64, 0) for x in range(13)], drops=drops)
        ex, state = world.session()
        memo_for(state).record_death((5, 64, 0), lost_items={item: 1 for item in items})

        with patch("mcagent.skills.corpse_recovery.card_hit") as hits:
            steps = drive(ManageCampChest(mode="recover_corpse"), ex, state)

        moves = [tuple(args["pos"]) for name, args in world.calls if name == "move_to"]
        self.assertCountEqual(moves[1:5], [drop[2] for drop in drops[2:]])
        self.assertEqual(moves[5:], [drops[1][2], drops[0][2]])
        self.assertCountEqual(steps[-1]["result"]["recovered"], items)
        self.assertTrue(any(call.args[0] == "C-1305" for call in hits.call_args_list))

    def test_creeper_on_arrival_prevents_pickup(self):
        world = CorpseWorld(floor=[(x, 64, 0) for x in range(9)], items={"apple": 1},
                            drops=[(1, "iron_pickaxe", (8.5, 64, 0.5))])
        world.hostile_on_arrival = (5.5, 64, 0.5)
        world.hostile_on_arrival_name = "creeper"
        ex, state = world.session()
        record_loss(state, (5, 64, 0))
        failed_at = time.monotonic()
        with patch("mcagent.skills.corpse_recovery.monotonic", return_value=failed_at):
            with self.assertRaisesRegex(Replan, "回收装备途中遇近敌"):
                drive(ManageCampChest(mode="recover_corpse"), ex, state)
        self.assertEqual(state.count("iron_pickaxe"), 0)
        self.assertEqual(state.pos, [0.5, 64.0, 0.5])
        self.assertNotIn((8.5, 64, 0.5), [tuple(args["pos"]) for name, args in world.calls if name == "move_to"])
        self.assertIsNotNone(memo_for(state).get_last_death())
        world.st.pop("nearest_hostile")
        state.set_status(world.status())
        self.assert_recovery_deferred(state, failed_at, 30)
        self.assert_skips(recovery_chosen(state))

    def _valuable_respawn(self, world, pos, *, loaded_s=0):
        ex, state = world.session()
        state._record_death()
        death = memo_for(state).record_death(pos, now=time.monotonic() - 5,
                                             lost_items={"diamond_pickaxe": 1})
        state.respawn_corpse = (state.death_epoch, state.world_scope()[0], death["id"])
        if loaded_s:
            memo = memo_for(state)
            now = time.monotonic()
            memo.observe_death_position(None)
            memo.observe_death_position(state.pos, now=now - loaded_s)
            memo.observe_death_position(state.pos, now=now)
        return ex, state, death

    def test_night_valuable_respawn_recovers_before_refuge_and_skips_starter_kit(self):
        from mcagent.skills.night_shelter import night_respawn_eligible

        world = CorpseWorld(night=True, floor=[(x, 64, 0) for x in range(40)],
                            drops=[(1, "diamond_pickaxe", (35.5, 64, 0.5))])
        ex, state, death = self._valuable_respawn(world, (35, 64, 0))
        state.night_deaths_streak = 1
        self.assertTrue(night_respawn_eligible(state))

        decision = recovery_chosen(state)

        self.assert_recovers(decision)
        self.assertEqual(decision.skill.corpse_plan.death_id, death["id"])
        self.assertTrue(decision.skill.corpse_plan.must_recover)
        self.assertFalse(decision.skill.corpse_plan.needs_starter_kit)
        steps = drive(decision.skill, ex, state)
        self.assertFalse(any(op == "craft" for op, _ in world.calls))
        self.assertEqual(steps[-1]["result"]["recovered"], ["diamond_pickaxe"])
        self.assertEqual(memo_for(state).get_last_death()["status"], "recovered")

    def test_single_zombie_at_corpse_still_recovers_valuable_loot(self):
        world = CorpseWorld(floor=[(x, 64, 0) for x in range(8)],
                            drops=[(1, "diamond_pickaxe", (5.5, 64, 0.5))])
        ex, state, _ = self._valuable_respawn(world, (5, 64, 0), loaded_s=100)
        world.hostile_on_arrival = (5.5, 64, 0.5)
        world.hostile_on_arrival_name = "zombie"

        decision = recovery_chosen(state)
        self.assert_recovers(decision)
        steps = drive(decision.skill, ex, state)

        self.assertEqual(steps[-1]["result"]["recovered"], ["diamond_pickaxe"])
        self.assertEqual(memo_for(state).get_last_death()["status"], "recovered")

    def test_close_pickup_with_twenty_five_seconds_still_runs(self):
        world = CorpseWorld(floor=[(x, 64, 0) for x in range(14)],
                            drops=[(1, "iron_pickaxe", (12.5, 64, 0.5))])
        ex, state = world.session()
        death = memo_for(state).record_death((12, 64, 0), now=time.monotonic() - 5,
                                             lost_items={"iron_pickaxe": 1})
        memo = memo_for(state)
        now = time.monotonic()
        memo.observe_death_position(None)
        memo.observe_death_position(state.pos, now=now - 275)
        memo.observe_death_position(state.pos, now=now)
        self.assertAlmostEqual(memo.corpse_remaining("overworld", death["id"]), 25)

        plan = plan_corpse_recovery(state, state.snapshot(), client=world)
        self.assertIsNotNone(plan)
        self.assertLess(plan.dist, 20)
        decision = recovery_chosen(state)
        self.assert_recovers(decision)
        steps = drive(decision.skill, ex, state)
        self.assertEqual(steps[-1]["result"]["recovered"], ["iron_pickaxe"])

    def test_two_zombies_at_corpse_defer_without_abandoning(self):
        world = CorpseWorld(floor=[(x, 64, 0) for x in range(9)],
                            drops=[(1, "diamond_pickaxe", (5.5, 64, 0.5))])
        ex, state, death = self._valuable_respawn(world, (5, 64, 0))
        world.hostile_on_arrival = (5.5, 64, 0.5)
        world.hostile_count_on_arrival = 2
        failed_at = time.monotonic()
        with patch("mcagent.skills.corpse_recovery.monotonic", return_value=failed_at):
            with self.assertRaisesRegex(Replan, "多只敌怪守尸"):
                drive(ManageCampChest(mode="recover_corpse"), ex, state)
        entry = memo_for(state).get_last_death()
        self.assertEqual(entry["id"], death["id"])
        self.assertEqual(entry["status"], "pending")
        self.assertGreater(entry["recovery_retry_at"], failed_at)

    def test_valuable_loot_retries_after_an_old_defer_without_supplies(self):
        for lost, expected in (({"diamond_pickaxe": 1}, True), ({"iron_pickaxe": 1}, False)):
            with self.subTest(lost=lost):
                world = CorpseWorld(floor=[(x, 64, 0) for x in range(40)],
                                    drops=[(1, next(iter(lost)), (35.5, 64, 0.5))])
                _, state = world.session()
                memo = memo_for(state)
                death = memo.record_death((35, 64, 0), now=time.monotonic() - 301, lost_items=lost)
                memo.defer_corpse_recovery("overworld", death["id"], "苦力怕守尸", now=time.monotonic())
                plan = plan_corpse_recovery(state, state.snapshot(), client=world)
                if not expected:
                    self.assertIsNone(plan)  # Ordinary loot still waits for a pick, sword or four food.
                    continue
                self.assertIsNotNone(plan)
                self.assertTrue(plan.delayed and plan.must_recover)
                with patch("mcagent.skills.corpse_recovery.card_hit") as hits:
                    self.assert_recovers(recovery_chosen(state))
                self.assertTrue(any(call.args[0] == "C-1516" for call in hits.call_args_list))

    @staticmethod
    def _loaded_death(state, pos, lost, *, loaded_s=0, age=5):
        memo = memo_for(state)
        death = memo.record_death(pos, now=time.monotonic() - age, lost_items=lost)
        if loaded_s:
            now = time.monotonic()
            memo.observe_death_position(None)
            memo.observe_death_position(pos, now=now - loaded_s)
            memo.observe_death_position(pos, now=now)
        return death, memo

    def test_valuable_walk_budget_uses_remaining_seconds_not_48_blocks(self):
        self.assertTrue(valuable_walk_budget(135.0, 290.0))
        self.assertFalse(valuable_walk_budget(135.0, 40.0))
        self.assertFalse(valuable_walk_budget(135.0, 0.0))

        world = CorpseWorld(night=True, floor=[(x, 64, 0) for x in range(140)],
                            drops=[(1, "obsidian", (135.5, 64, 0.5))])
        _, state = world.session()
        state._record_death()
        death, memo = self._loaded_death(state, (135, 64, 0), {"obsidian": 10}, loaded_s=10)
        state.respawn_corpse = (state.death_epoch, "overworld", death["id"])

        plan = plan_corpse_recovery(state, state.snapshot(), client=world)

        self.assertIsNotNone(plan)
        self.assertAlmostEqual(plan.dist, 135.0)
        self.assertAlmostEqual(plan.remaining_s, 290.0)
        self.assertTrue(plan.must_recover)
        self.assertTrue(plan.valuable_rush)
        self.assertFalse(plan.delayed)
        decision = recovery_chosen(state)
        self.assert_recovers(decision)
        self.assertEqual(decision.skill.corpse_plan.death_id, death["id"])
        self.assertIn("respawn_at", memo.get_last_death())

    def test_ordinary_loot_at_135_blocks_still_waits_for_daylight(self):
        world = CorpseWorld(night=True, floor=[(x, 64, 0) for x in range(140)],
                            drops=[(1, "iron_pickaxe", (135.5, 64, 0.5))])
        _, state = world.session()
        death, memo = self._loaded_death(state, (135, 64, 0), {"iron_pickaxe": 1}, loaded_s=10)

        self.assertIsNone(plan_corpse_recovery(state, state.snapshot(), client=world))
        self.assert_skips(recovery_chosen(state))
        self.assertEqual(memo.get_last_death()["status"], "pending")

    def test_valuable_loot_beyond_the_walk_budget_waits(self):
        world = CorpseWorld(night=True, floor=[(x, 64, 0) for x in range(140)],
                            drops=[(1, "obsidian", (135.5, 64, 0.5))])
        _, state = world.session()
        death, memo = self._loaded_death(state, (135, 64, 0), {"obsidian": 1}, loaded_s=260)

        self.assertIsNone(plan_corpse_recovery(state, state.snapshot(), client=world))
        self.assert_skips(recovery_chosen(state))
        self.assertEqual(memo.get_last_death()["status"], "pending")

    def test_valuable_close_pickup_runs_with_20_seconds_left(self):
        world = CorpseWorld(floor=[(x, 64, 0) for x in range(30)],
                            drops=[(1, "obsidian", (25.5, 64, 0.5))])
        ex, state = world.session()
        state._record_death()
        death, memo = self._loaded_death(state, (25, 64, 0), {"obsidian": 1}, loaded_s=280)
        state.respawn_corpse = (state.death_epoch, "overworld", death["id"])
        self.assertAlmostEqual(memo.corpse_remaining("overworld", death["id"]), 20.0)

        plan = plan_corpse_recovery(state, state.snapshot(), client=world)
        self.assertIsNotNone(plan)
        self.assertTrue(plan.valuable_rush)

        decision = recovery_chosen(state)
        self.assert_recovers(decision)
        steps = drive(decision.skill, ex, state)

        self.assertEqual(steps[-1]["result"]["recovered"], ["obsidian"])
        self.assertEqual(memo.get_last_death()["status"], "recovered")

    def test_single_mob_near_valuable_corpse_does_not_wait_for_expiry(self):
        world = CorpseWorld(floor=[(x, 64, 0) for x in range(8)],
                            drops=[(1, "obsidian", (5.5, 64, 0.5))])
        _, state = world.session()
        state._record_death()
        death, memo = self._loaded_death(state, (5, 64, 0), {"obsidian": 1}, loaded_s=280)
        state.respawn_corpse = (state.death_epoch, "overworld", death["id"])
        world.st["nearest_hostile"] = {"id": 30, "name": "zombie", "dist": 4.0, "pos": [6.5, 64, 0.5]}
        state.set_status(world.status())

        # One ordinary mob may be fought or bypassed even in the last minute; the safety layer
        # (C-1514) still owns the actual engagement.
        self.assertIsNotNone(plan_corpse_recovery(state, state.snapshot(), client=world))
        self.assertEqual(memo.get_last_death()["status"], "pending")

    def test_valuable_respawn_pickup_records_seconds_for_the_walk_coefficient(self):
        drops = [(i, "obsidian", (135.5, 64, 0.5)) for i in range(1, 11)]
        world = CorpseWorld(night=True, floor=[(x, 64, 0) for x in range(140)], drops=drops)
        ex, state = world.session()
        state._record_death()
        death, memo = self._loaded_death(state, (135, 64, 0), {"obsidian": 10}, loaded_s=10)
        state.respawn_corpse = (state.death_epoch, "overworld", death["id"])

        decision = recovery_chosen(state)
        self.assert_recovers(decision)
        steps = drive(decision.skill, ex, state)

        self.assertEqual(steps[-1]["result"]["recovered"], ["obsidian"])
        entry = memo.get_last_death()
        self.assertEqual(entry["status"], "recovered")
        self.assertIn("respawn_at", entry)
        self.assertIn("pickup_s", entry)
        self.assertGreaterEqual(entry["pickup_s"], 0.0)
        self.assertAlmostEqual(entry["pickup_dist"], 135.0)

    def test_pickup_timings_survive_checkpoint_roundtrip(self):
        memo = WorldResourceMemo(clock=lambda: 170)
        death = memo.record_death((5, 64, 0), now=100, lost_items={"obsidian": 1})
        memo.note_corpse_respawn("overworld", death["id"], now=110)
        self.assertTrue(memo.record_corpse_pickup(
            "overworld", death["id"], {"obsidian": 1}, now=170, distance=25.5,
        ))
        entry = memo.get_last_death()
        self.assertEqual(entry["pickup_s"], 60.0)
        self.assertEqual(entry["pickup_dist"], 25.5)

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "memo.json"
            memo.save_checkpoint(path)
            restored = WorldResourceMemo(clock=lambda: 170)
            self.assertTrue(restored.load_checkpoint(path))
            self.assertEqual(restored.get_last_death(), entry)
