import unittest

from mcagent.skills.items import SOLID_SUPPORT, is_open_air_block, is_standable_top
from mcagent.skills.mining import matches_fluid


class OpenAirTests(unittest.TestCase):
    def test_only_air_names_pass_with_void_air_opt_in(self):
        for name in ("air", "minecraft:cave_air"):
            with self.subTest(name=name):
                self.assertTrue(is_open_air_block({"name": name}))
        void = {"name": "minecraft:void_air"}
        self.assertFalse(is_open_air_block(void))
        self.assertTrue(is_open_air_block(void, allow_void_air=True))
        for block in ({}, {"name": "occluded"}, {"name": "short_grass"}, {"name": "water"}):
            with self.subTest(block=block):
                self.assertFalse(is_open_air_block(block, allow_void_air=True))

    def test_wet_check_is_opt_in(self):
        dry = {"name": "cave_air", "properties": {"waterlogged": "false"}}
        wet = {"name": "cave_air", "properties": {"waterlogged": "true"}}
        self.assertTrue(is_open_air_block(dry, is_wet=matches_fluid))
        self.assertFalse(is_open_air_block(wet, is_wet=matches_fluid))
        self.assertTrue(is_open_air_block(wet))


class StandableTopTests(unittest.TestCase):
    def test_village_and_biome_surfaces(self):
        for name in (
            "dirt_path", "farmland", "hay_block", "packed_mud", "mud_bricks", "mud", "podzol",
            "snow_block", "smooth_stone", "glass", "packed_ice", "blue_ice", "terracotta",
            "red_terracotta", "white_terracotta", "yellow_terracotta", "purple_glazed_terracotta",
            "sandstone", "red_sandstone", "smooth_sandstone", "cut_sandstone", "cut_red_sandstone",
            "chiseled_sandstone", "oak_planks", "spruce_log", "oak_log", "oak_wood",
            "stripped_spruce_log", "stripped_dark_oak_wood", "stripped_warped_stem", "bricks",
            "deepslate_bricks", "oak_slab", "cobbled_deepslate_stairs", "white_concrete", "red_wool",
            "chest", "barrel", "crafting_table", "furnace", "composter", "blast_furnace",
            "smoker", "smithing_table", "cartography_table", "fletching_table", "loom",
        ):
            with self.subTest(name=name):
                self.assertTrue(is_standable_top(name))
                self.assertTrue(is_standable_top(f"minecraft:{name}"))

    def test_hazards_and_decoration_are_not_support(self):
        for name in (
            "water", "lava", "air", "cave_air", "void_air", "snow", "red_carpet", "moss_carpet",
            "oak_pressure_plate", "light_weighted_pressure_plate", "wheat", "carrots", "pumpkin_stem",
            "poppy", "short_grass", "oak_fence", "cobblestone_wall", "magma_block", "campfire",
            "soul_campfire", "powder_snow", "cactus", "sweet_berry_bush", "scaffolding", "oak_leaves",
        ):
            with self.subTest(name=name):
                self.assertFalse(is_standable_top(name))

    def test_standing_does_not_change_the_mining_allowlist(self):
        for name in SOLID_SUPPORT:
            with self.subTest(name=name):
                self.assertTrue(is_standable_top(name))
        for name in ("deepslate", "dirt", "sandstone", "terracotta", "raw_iron_block"):
            self.assertIn(name, SOLID_SUPPORT)
        for name in ("dirt_path", "mud_bricks", "oak_slab", "chest", "crafting_table"):
            self.assertNotIn(name, SOLID_SUPPORT)
