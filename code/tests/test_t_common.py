import unittest
from dataclasses import replace
from types import MappingProxyType, SimpleNamespace
from unittest.mock import Mock, patch

from mcagent.client import ApiError
from mcagent.runtime import Replan
from mcagent.skills import (
    archaeology_sniffer,
    end_rush,
    t2_trials_oriented,
    t3_biomes,
    t4_arbalistic_and_height,
    t4_end_and_frogs,
    t4_nether_endgame,
    t4_ominous_combat,
    t4_quick_exploits,
    t4_strider_and_trident,
)
from mcagent.skills.landmark_nav import select_landmark_anchor
from mcagent.skills.ore_ledger import record_ore_observations
from mcagent.skills.t_common import (
    approach_block_cell,
    approach_entity,
    cell_overlaps,
    cell_point,
    chunk_env_blocked,
    equip_hand_if_needed,
    find_retreat,
    inv_entries,
    inv_names,
    is_preemption,
    obs_call,
    pick_melee,
    require_scan_ready,
    reset_posture,
    scan_blocks,
    scan_entities,
    skill_dim,
    stack_ench_level,
)
from mcagent.skills.testing import GridWorld, drive
from mcagent.skills.voxel_cache import voxel_cache_for
from mcagent.skills.world_memo import memo_for
from mcagent.skills.workstations import record_placed_station


class CommonSkillContracts(unittest.TestCase):
    def test_dimension_keys_keep_each_skills_existing_policy(self):
        _, state = GridWorld().session()
        state.set_status({**state.st, "dimension": "minecraft:NeThEr"})
        self.assertEqual(t2_trials_oriented._dim(state), "minecraft:NeThEr")
        self.assertEqual(t4_quick_exploits._dim(state), "minecraft:NeThEr")
        self.assertEqual(t4_arbalistic_and_height._dim(state), "NeThEr")
        self.assertEqual(t4_nether_endgame._dim(state), "nether")
        self.assertEqual(t4_strider_and_trident._dim(state), "the_nether")
        self.assertEqual(skill_dim(state, canonical_nether=True), "the_nether")
        self.assertEqual(end_rush._dim({"dimension": "minecraft:end"}), "the_end")
        self.assertEqual(t4_end_and_frogs._dim(MappingProxyType({"dimension": "minecraft:end"})), "the_end")
        self.assertEqual(skill_dim({}), "overworld")

    def test_dimension_keys_keep_memo_case_but_lowercase_station_and_ore_keys(self):
        _, state = GridWorld().session()
        state.set_status({**state.st, "dimension": "minecraft:NeThEr "})
        memo = memo_for(state)
        anchor = (12, 64, 0)
        memo.record_landmark("fortress", anchor, dimension="minecraft:NeThEr ")
        self.assertEqual(memo.landmarks("fortress", dimension="NeThEr"), [anchor])
        self.assertEqual(memo.landmarks("fortress", dimension="nether"), [])
        self.assertIsNone(select_landmark_anchor(state, state.st, "fortress"))
        memo.record_landmark("fortress", anchor, dimension="the_nether")
        self.assertEqual(select_landmark_anchor(state, state.st, "fortress"), ("the_nether", anchor))

        self.assertTrue(record_placed_station(state, "crafting_table", (1, 64, 0)))
        self.assertEqual(memo.stations("crafting_table", dimension="nether"), [(1, 64, 0)])
        self.assertEqual(memo.stations("crafting_table", dimension="the_nether"), [])
        record_ore_observations(state, [{"name": "coal_ore", "pos": (2, 64, 0)}], dimension=" ")
        self.assertEqual([entry.pos for entry in memo.query("coal_ore", dimension="overworld")], [(2, 64, 0)])
        self.assertEqual(memo.query("coal_ore", dimension="nether"), [])

    def test_melee_preserves_priority_and_distinct_inventory_fallbacks(self):
        _, state = GridWorld(items={"mace": 1, "stone_axe": 1, "trident": 1}).session()
        self.assertEqual(pick_melee(state), "stone_axe")
        self.assertEqual(pick_melee(state, allow_trident=True), "trident")

        state.set_inventory({"items": [{"name": "minecraft:COPPER_AXE", "count": 1}],
                             "offhand": {"name": "golden_sword", "count": 1}})
        self.assertEqual(pick_melee(state), "golden_sword")
        self.assertEqual(pick_melee(state, normalized_stacks=True), "copper_axe")

    def test_combat_gate_preserves_readiness_then_skill_specific_stop_reasons(self):
        _, state = GridWorld().session()
        state.config = replace(state.config, hp_crit=7.0)
        trial = t2_trials_oriented.UnlockTrialVault
        biome = t3_biomes.CatchTadpole
        ominous = t4_ominous_combat.UnlockOminousVault
        state.set_status({**state.st, "ready": False, "alive": False, "health": 6})
        for skill in (trial, biome, ominous):
            self.assertEqual(skill.blocked(state), "世界尚未就绪（ready=false）")
        state.set_status({**state.st, "ready": True})
        self.assertEqual(biome.blocked(state), "残血危急(hp=6<=7)，暂停高风险群系/结构探索优先回血")
        self.assertEqual(ominous.blocked(state), "角色当前未存活，无法执行不祥战斗技能")
        state.set_status({**state.st, "alive": True, "health": 10})
        self.assertEqual(biome.blocked(state), "背包缺少水桶（water_bucket）或空桶（bucket）")
        self.assertEqual(ominous.blocked(state), "背包为空，缺少不祥试炼钥匙或不祥之瓶与武器")

    def test_retreat_uses_given_snapshot_or_fresh_position_and_rejects_blocked_footing(self):
        world = GridWorld(blocks={
            (0, 63, 0): "stone", (-1, 63, 0): "stone", (-1, 65, 0): "stone",
            (0, 63, -1): "stone", (1, 63, 0): "stone",
            (8, 63, 0): "stone", (9, 63, 0): "stone", (10, 63, 0): "stone",
        })
        ex, state = world.session()
        snapshot = state.snapshot()
        world.st["pos"] = [9.5, 64.0, 0.5]
        self.assertEqual(find_retreat(ex, snapshot, [3.5, 64.0, 0.5]), [0.5, 64.0, -0.5])
        self.assertEqual(find_retreat(ex, state, [3.5, 64.0, 0.5]), (10.5, 64.0, 0.5))

    def test_cell_point_is_at_foot_height_and_overlap_floors_negative_coordinates(self):
        cell = (-2, 64, 3)
        self.assertEqual(cell_point(cell), (-1.5, 64.0, 3.5))
        for pos in ([-1.1, 65.9, 3.6], [-1.1, 63.9, 3.6]):
            self.assertTrue(cell_overlaps(cell, pos))
            self.assertTrue(cell_overlaps(cell, {"pos": pos}))
        self.assertFalse(cell_overlaps(cell, [-1.1, 66.0, 3.6]))
        self.assertFalse(cell_overlaps(cell, {"pos": [-0.9, 64.0, 3.6]}))

    def test_not_ready_replans_instead_of_recording_environment_failure(self):
        scan = {"blocks": []}
        self.assertEqual(require_scan_ready(scan)["blocks"], [])
        with self.assertRaisesRegex(Replan, "ready=false"):
            require_scan_ready({"ready": False, "blocks": []})
        blocked = chunk_env_blocked("缺工作台", "crafting_table", "半径 16 格", wake_on="inventory_changed")
        self.assertEqual(blocked.evidence(), {
            "message": "缺工作台", "missing_predicate": "crafting_table",
            "searched_volume": "半径 16 格", "wake_on": "inventory_changed",
        })

    def test_equipping_uses_status_as_fallback_but_inventory_takes_precedence(self):
        world = GridWorld(items={"iron_pickaxe": 1})
        world.st["held"] = {"name": "minecraft:iron_pickaxe"}
        ex, state = world.session()
        self.assertEqual(drive(equip_hand_if_needed(ex, state, "iron_pickaxe"), ex), [])
        self.assertEqual(world.calls, [])

        state.set_inventory({**state.inventory, "held": {"name": "stone_pickaxe"}})
        drive(equip_hand_if_needed(ex, state, "minecraft:iron_pickaxe"), ex)
        self.assertEqual(world.calls, [("equip", {"item": "iron_pickaxe", "slot": "hand"})])

    def test_placement_invalidates_legacy_cache_key_and_only_records_opted_in_stations(self):
        variants = (
            (t2_trials_oriented, "minecraft:NeThEr", False),
            (t4_arbalistic_and_height, "NeThEr", False),
            (t4_nether_endgame, "nether", True),
            (t4_quick_exploits, "minecraft:NeThEr", True),
        )
        for mod, dim, records_station in variants:
            with self.subTest(skill_module=mod.__name__):
                world = GridWorld(items={"crafting_table": 1})
                world.st["dimension"] = "minecraft:NeThEr"
                ex, state = world.session()
                cell, other = (1, 64, 0), (2, 64, 0)
                cache = voxel_cache_for(state)
                for pos in (cell, other):
                    self.assertEqual(cache.get_block(world, pos, dimension=dim)["name"], "air")

                steps = drive(mod._place_cell(ex, state, "crafting_table", cell), ex)
                self.assertEqual([(s["op"], s["pos"]) for s in steps], [("place", list(cell))])
                self.assertEqual(world.blocks[cell], "crafting_table")
                self.assertEqual(cache.peek_block(cell, dimension=dim), {})
                self.assertEqual(cache.peek_block(other, dimension=dim)["name"], "air")
                self.assertEqual(memo_for(state).stations("crafting_table", dimension="nether"),
                                 [cell] if records_station else [])


class ScanContracts(unittest.TestCase):
    def test_only_unavailable_observations_become_replans(self):
        for code in ("not_ready", "not_loaded"):
            error = ApiError(code)
            with self.subTest(code=code), self.assertRaisesRegex(Replan, "not_ready") as caught:
                obs_call(Mock(side_effect=error))
            self.assertIs(caught.exception.__cause__, error)
        with self.assertRaisesRegex(Replan, "ready=false"):
            obs_call(lambda: {"ready": False, "blocks": []})
        error = ApiError("bad_args")
        with self.assertRaises(ApiError) as caught:
            obs_call(Mock(side_effect=error))
        self.assertIs(caught.exception, error)

    def test_preemption_uses_the_underlying_code_or_legacy_message(self):
        interrupted = Replan("move stopped")
        interrupted.__cause__ = ApiError("interrupted")
        self.assertTrue(is_preemption(interrupted))
        self.assertTrue(is_preemption(Replan("refresh")))
        self.assertTrue(is_preemption(RuntimeError("安全抢占")))
        interrupted.__cause__ = ApiError("path_not_found")
        self.assertFalse(is_preemption(interrupted))

    def test_block_summary_and_explicit_rows_keep_geometry_and_metadata(self):
        scan = Mock(side_effect=[
            {"blocks": {"minecraft:vault": {"nearest": [-0.1, 64.7, 2], "dist": 4}}},
            [{"name": "minecraft:vault", "pos": [-0.1, 64.7, 2], "properties": {"ominous": True}},
             {"name": "vault"}],
        ])
        ex = SimpleNamespace(client=SimpleNamespace(find_blocks=scan))
        self.assertEqual(scan_blocks(ex, (), radius=48, limit=24), [
            {"name": "vault", "pos": [-1, 64, 2], "dist": 4},
        ])
        self.assertEqual(scan_blocks(ex, ("minecraft:vault",), radius=16, limit=8), [
            {"name": "vault", "pos": [-1, 64, 2], "properties": {"ominous": True}},
        ])
        scan.assert_called_with(types=["vault"], radius=16, limit=8)

    def test_entity_scan_preserves_server_and_local_only_filter_modes(self):
        by_name = {"name": "minecraft:cow", "type": "animal", "id": 1, "pos": [1, 64, 0]}
        by_type = {"name": "zombie", "type": "minecraft:hostile", "id": 2, "pos": [2, 64, 0]}
        rows = [by_name, {**by_name, "id": True}, by_type, {**by_type, "pos": []},
                {**by_type, "name": "sheep", "type": "animal"}]
        scan = Mock(side_effect=[{"entities": rows}, rows])
        ex = SimpleNamespace(client=SimpleNamespace(get_entities=scan))
        types = ("minecraft:cow", "hostile")
        self.assertEqual(scan_entities(ex, radius=32, types=types), [by_name, by_type])
        scan.assert_called_with(radius=32, types=["cow", "hostile"])
        self.assertEqual(t4_arbalistic_and_height._get_entities(ex, None, types=types), [by_name, by_type])
        scan.assert_called_with(radius=16)


class InventoryContracts(unittest.TestCase):
    def test_inventory_views_preserve_counts_slot_order_and_raw_archaeology_rows(self):
        item = {"name": "minecraft:crossbow", "count": 1}
        empty = {"name": "minecraft:iron_hoe", "count": 0}
        held = MappingProxyType({"name": "crossbow"})
        offhand = {"name": "minecraft:shield"}
        helmet = {"name": "iron_helmet"}
        state = SimpleNamespace(inventory={
            "items": [None, item, empty], "held": held, "offhand": offhand,
            "armor": {"helmet": helmet},
        })
        self.assertEqual(list(inv_entries(state)), [item, held, offhand])
        self.assertEqual(list(inv_entries(state, include_armor=True)), [item, held, offhand, helmet])
        self.assertEqual(inv_names(state), ["crossbow", "iron_hoe", "shield"])
        self.assertEqual(archaeology_sniffer._inv_entries(state), [item, empty, offhand])
        self.assertEqual(t4_ominous_combat._inv_stacks(state), [item, held, offhand, helmet])

    def test_enchantment_levels_accept_both_shapes_but_not_boolean_levels(self):
        self.assertEqual(stack_ench_level({"enchantments": {"minecraft:piercing": 4}}, "piercing"), 4)
        rows = [{"name": "piercing", "level": True}, {"id": "minecraft:piercing", "lvl": 3}]
        self.assertEqual(stack_ench_level({"enchantments": rows}, "piercing"), 3)
        self.assertEqual(stack_ench_level({"enchantments": {"piercing": True}}, "piercing"), 0)


class ActionContracts(unittest.TestCase):
    def test_posture_variants_preserve_jump_release_and_cached_flags(self):
        world = GridWorld()
        world.st.update(sneaking=True, blocking=True, jumping=True)
        ex, state = world.session()
        end_rush._cleanup_posture(ex, state)
        self.assertTrue(state.st["sneaking"])
        self.assertTrue(world.st["jumping"])
        reset_posture(ex, state)
        self.assertFalse(state.st["sneaking"])
        self.assertFalse(state.st["blocking"])
        self.assertTrue(state.st["jumping"])
        t4_ominous_combat._reset_posture(ex, state)
        self.assertFalse(state.st["jumping"])
        self.assertFalse(world.st["jumping"])
        self.assertEqual(world.calls, [
            ("posture", {"sneak": False, "shield": False}),
            ("posture", {"sneak": False, "shield": False}),
            ("posture", {"sneak": False, "shield": False, "jump": False}),
        ])

    def test_failed_forced_posture_reset_propagates_only_for_ominous_combat(self):
        ex, state = GridWorld().session()
        with patch.object(ex, "posture", side_effect=ApiError("busy")) as posture:
            t4_end_and_frogs._reset_posture(ex, state, force=True)
            with self.assertRaises(ApiError):
                t4_ominous_combat._reset_posture(ex, state, force=True)
            self.assertEqual(posture.call_count, 2)

    def test_approach_entity_moves_once_then_skips_when_in_eye_reach(self):
        world = GridWorld()
        ex, state = world.session()
        ent = {"pos": [8, 64, 0]}
        steps = drive(approach_entity(ex, state, ent), ex)
        self.assertEqual([(s["op"], s["pos"]) for s in steps], [("move_to", [8.0, 64.0, 0.0])])
        self.assertEqual(drive(approach_entity(ex, state, ent), ex), [])
        self.assertEqual(ex.acts, ["move_to"])

    def test_block_approach_uses_the_nearby_supported_stand(self):
        target = (7, 64, 0)
        ex, state = GridWorld(blocks={target: "stone", (5, 63, 0): "stone"}).session()
        steps = drive(approach_block_cell(ex, state, target), ex)
        self.assertEqual([(s["op"], s["pos"]) for s in steps], [("move_to", [5.5, 64.0, 0.5])])

    def test_block_approach_switches_stands_and_skips_the_failed_stand_next_time(self):
        origin = [0.5, 64.0, 0.5]
        target, first, second = (8, 64, 0), (5, 64, 0), (6, 64, 0)
        world = GridWorld(pos=origin, blocks={
            target: "stone", (5, 63, 0): "stone", (6, 63, 0): "stone", (4, 64, 0): "water",
        })
        ex, state = world.session()
        real_move = world.move_to
        first_pos, second_pos = list(cell_point(first)), list(cell_point(second))
        attempted = []

        def move(*args, pos, **kwargs):
            attempted.append(pos)
            if pos == first_pos:
                raise ApiError("path_not_found", "首选站位无路")
            return real_move(*args, pos=pos, **kwargs)

        with patch.object(world, "move_to", side_effect=move):
            drive(approach_block_cell(ex, state, target), ex)
            self.assertEqual(state.pos, second_pos)
            self.assertEqual(attempted, [first_pos, second_pos])

            world.st["pos"] = origin
            drive(approach_block_cell(ex, state, target), ex)
            self.assertEqual(state.pos, second_pos)
            self.assertEqual(attempted, [first_pos, second_pos, second_pos])

    def test_block_approach_does_not_try_another_stand_after_damage(self):
        target = (8, 64, 0)
        world = GridWorld(blocks={target: "stone", (5, 63, 0): "stone", (6, 63, 0): "stone"})
        ex, state = world.session()
        real_move = world.move_to

        def move(*args, **kwargs):
            world.st["health"] = 15
            return real_move(*args, **kwargs)

        with patch.object(world, "move_to", side_effect=move) as attempted:
            with self.assertRaisesRegex(Replan, "安全状态或会话变化抢占"):
                drive(approach_block_cell(ex, state, target), ex)
            self.assertEqual(attempted.call_count, 1)

    def test_block_approach_keeps_nether_fallback_out_of_arbalistic(self):
        ex, state = GridWorld().session()
        target = (7, 64, 0)
        with self.assertRaisesRegex(Replan, "无实心承重站位"):
            drive(approach_block_cell(ex, state, target), ex)
        self.assertEqual(ex.acts, [])
        steps = drive(t4_nether_endgame._approach_block(ex, state, target), ex)
        self.assertEqual([(s["op"], s["pos"]) for s in steps], [("move_to", [7.5, 64.0, 0.5])])
