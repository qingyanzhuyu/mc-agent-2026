import unittest
from types import MappingProxyType

from mcagent.runtime import Replan
from mcagent.skills import (
    end_rush,
    t2_trials_oriented,
    t4_arbalistic_and_height,
    t4_end_and_frogs,
    t4_nether_endgame,
    t4_quick_exploits,
    t4_strider_and_trident,
)
from mcagent.skills.t_common import (
    cell_overlaps,
    cell_point,
    chunk_env_blocked,
    equip_hand_if_needed,
    require_scan_ready,
    skill_dim,
)
from mcagent.skills.testing import GridWorld, drive
from mcagent.skills.voxel_cache import voxel_cache_for
from mcagent.skills.world_memo import memo_for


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
