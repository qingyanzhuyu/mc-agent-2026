"""Static terrain metadata from minecraft-data for Minecraft Java 1.21.11.

Generated from blocks.json and its adjacent items.json. From the repo root:
    python tools/gen_block_table.py /path/to/blocks.json > code/mcagent/skills/block_table.py
"""

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True, slots=True)
class BlockInfo:
    has_states: bool
    collision: Literal["block", "empty"]
    transparent: bool
    diggable: bool
    hardness: float
    min_pickaxe: Literal["wooden", "stone", "iron", "diamond"] | None
    fluid: bool
    falling: bool
    danger: bool
    dynamic_state: bool


# Blocks with identical metadata share a BlockInfo.
BLOCK_TABLE: dict[str, BlockInfo] = {
    name: info
    for info, names in (
        (BlockInfo(True, 'empty', True, True, 0.5, None, False, False, False, True), (
            'acacia_button', 'acacia_pressure_plate', 'bamboo_button', 'bamboo_pressure_plate',
            'birch_button', 'birch_pressure_plate', 'cherry_button', 'cherry_pressure_plate',
            'crimson_button', 'crimson_pressure_plate', 'dark_oak_button',
            'dark_oak_pressure_plate', 'heavy_weighted_pressure_plate', 'jungle_button',
            'jungle_pressure_plate', 'lever', 'light_weighted_pressure_plate',
            'mangrove_button', 'mangrove_pressure_plate', 'oak_button', 'oak_pressure_plate',
            'pale_oak_button', 'pale_oak_pressure_plate', 'polished_blackstone_button',
            'polished_blackstone_pressure_plate', 'spruce_button', 'spruce_pressure_plate',
            'stone_button', 'stone_pressure_plate', 'warped_button', 'warped_pressure_plate',
        )),
        (BlockInfo(True, 'block', True, True, 3.0, None, False, False, False, True), (
            'acacia_door', 'acacia_trapdoor', 'bamboo_door', 'bamboo_trapdoor', 'birch_door',
            'birch_trapdoor', 'cherry_door', 'cherry_trapdoor', 'conduit', 'copper_door',
            'copper_golem_statue', 'crimson_door', 'crimson_trapdoor', 'dark_oak_door',
            'dark_oak_trapdoor', 'exposed_copper_door', 'exposed_copper_golem_statue',
            'jungle_door', 'jungle_trapdoor', 'mangrove_door', 'mangrove_trapdoor', 'oak_door',
            'oak_trapdoor', 'oxidized_copper_door', 'oxidized_copper_golem_statue',
            'pale_oak_door', 'pale_oak_trapdoor', 'spruce_door', 'spruce_trapdoor',
            'warped_door', 'warped_trapdoor', 'waxed_copper_door', 'waxed_copper_golem_statue',
            'waxed_exposed_copper_door', 'waxed_exposed_copper_golem_statue',
            'waxed_oxidized_copper_door', 'waxed_oxidized_copper_golem_statue',
            'waxed_weathered_copper_door', 'waxed_weathered_copper_golem_statue',
            'weathered_copper_door', 'weathered_copper_golem_statue',
        )),
        (BlockInfo(True, 'block', False, True, 2.0, None, False, False, False, True), (
            'acacia_fence', 'acacia_fence_gate', 'acacia_shelf', 'acacia_slab', 'acacia_stairs',
            'bamboo_fence', 'bamboo_fence_gate', 'bamboo_mosaic_slab', 'bamboo_mosaic_stairs',
            'bamboo_shelf', 'bamboo_slab', 'bamboo_stairs', 'birch_fence', 'birch_fence_gate',
            'birch_shelf', 'birch_slab', 'birch_stairs', 'cherry_fence', 'cherry_fence_gate',
            'cherry_shelf', 'cherry_slab', 'cherry_stairs', 'crimson_fence',
            'crimson_fence_gate', 'crimson_shelf', 'crimson_slab', 'crimson_stairs',
            'dark_oak_fence', 'dark_oak_fence_gate', 'dark_oak_shelf', 'dark_oak_slab',
            'dark_oak_stairs', 'jungle_fence', 'jungle_fence_gate', 'jungle_shelf',
            'jungle_slab', 'jungle_stairs', 'mangrove_fence', 'mangrove_fence_gate',
            'mangrove_shelf', 'mangrove_slab', 'mangrove_stairs', 'oak_fence', 'oak_fence_gate',
            'oak_shelf', 'oak_slab', 'oak_stairs', 'pale_oak_fence', 'pale_oak_fence_gate',
            'pale_oak_shelf', 'pale_oak_slab', 'pale_oak_stairs', 'spruce_fence',
            'spruce_fence_gate', 'spruce_shelf', 'spruce_slab', 'spruce_stairs', 'warped_fence',
            'warped_fence_gate', 'warped_shelf', 'warped_slab', 'warped_stairs',
        )),
        (BlockInfo(True, 'empty', True, True, 1.0, None, False, False, False, True), (
            'acacia_hanging_sign', 'acacia_sign', 'acacia_wall_sign', 'bamboo_hanging_sign',
            'bamboo_sign', 'bamboo_wall_sign', 'birch_hanging_sign', 'birch_sign',
            'birch_wall_sign', 'cherry_hanging_sign', 'cherry_sign', 'cherry_wall_sign',
            'crimson_hanging_sign', 'crimson_sign', 'crimson_wall_sign',
            'dark_oak_hanging_sign', 'dark_oak_sign', 'dark_oak_wall_sign',
            'jungle_hanging_sign', 'jungle_sign', 'jungle_wall_sign', 'mangrove_hanging_sign',
            'mangrove_sign', 'mangrove_wall_sign', 'oak_hanging_sign', 'oak_sign',
            'oak_wall_sign', 'pale_oak_hanging_sign', 'pale_oak_sign', 'pale_oak_wall_sign',
            'spruce_hanging_sign', 'spruce_sign', 'spruce_wall_sign', 'warped_hanging_sign',
            'warped_sign', 'warped_wall_sign',
        )),
        (BlockInfo(True, 'block', True, True, 0.2, None, False, False, False, True), (
            'acacia_leaves', 'azalea_leaves', 'birch_leaves', 'cherry_leaves', 'cocoa',
            'dark_oak_leaves', 'flowering_azalea_leaves', 'jungle_leaves', 'mangrove_leaves',
            'oak_leaves', 'pale_oak_leaves', 'spruce_leaves',
        )),
        (BlockInfo(True, 'block', False, True, 2.0, None, False, False, False, False), (
            'acacia_log', 'acacia_wood', 'bamboo_block', 'birch_log', 'birch_wood',
            'cherry_log', 'cherry_wood', 'crimson_hyphae', 'crimson_stem', 'dark_oak_log',
            'dark_oak_wood', 'jukebox', 'jungle_log', 'jungle_wood', 'mangrove_log',
            'mangrove_wood', 'oak_log', 'oak_wood', 'pale_oak_log', 'pale_oak_wood',
            'spruce_log', 'spruce_wood', 'stripped_acacia_log', 'stripped_acacia_wood',
            'stripped_bamboo_block', 'stripped_birch_log', 'stripped_birch_wood',
            'stripped_cherry_log', 'stripped_cherry_wood', 'stripped_crimson_hyphae',
            'stripped_crimson_stem', 'stripped_dark_oak_log', 'stripped_dark_oak_wood',
            'stripped_jungle_log', 'stripped_jungle_wood', 'stripped_mangrove_log',
            'stripped_mangrove_wood', 'stripped_oak_log', 'stripped_oak_wood',
            'stripped_pale_oak_log', 'stripped_pale_oak_wood', 'stripped_spruce_log',
            'stripped_spruce_wood', 'stripped_warped_hyphae', 'stripped_warped_stem',
            'warped_hyphae', 'warped_stem',
        )),
        (BlockInfo(False, 'block', False, True, 2.0, None, False, False, False, False), (
            'acacia_planks', 'bamboo_mosaic', 'bamboo_planks', 'birch_planks', 'cherry_planks',
            'crimson_planks', 'dark_oak_planks', 'jungle_planks', 'mangrove_planks',
            'oak_planks', 'pale_oak_planks', 'spruce_planks', 'warped_planks',
        )),
        (BlockInfo(True, 'empty', True, True, 0.0, None, False, False, False, False), (
            'acacia_sapling', 'attached_melon_stem', 'attached_pumpkin_stem', 'birch_sapling',
            'cave_vines_plant', 'cherry_sapling', 'copper_wall_torch', 'dark_oak_sapling',
            'jungle_sapling', 'large_fern', 'leaf_litter', 'lilac', 'oak_sapling',
            'pale_hanging_moss', 'pale_oak_sapling', 'peony', 'pink_petals', 'pitcher_plant',
            'rose_bush', 'soul_wall_torch', 'spruce_sapling', 'sunflower', 'tall_grass',
            'wall_torch', 'wildflowers',
        )),
        (BlockInfo(True, 'block', True, True, 1.0, None, False, False, False, True), (
            'acacia_wall_hanging_sign', 'bamboo', 'bamboo_wall_hanging_sign',
            'birch_wall_hanging_sign', 'cherry_wall_hanging_sign', 'creeper_head',
            'crimson_wall_hanging_sign', 'dark_oak_wall_hanging_sign', 'dragon_head',
            'jungle_wall_hanging_sign', 'mangrove_wall_hanging_sign', 'oak_wall_hanging_sign',
            'pale_oak_wall_hanging_sign', 'piglin_head', 'player_head', 'skeleton_skull',
            'spruce_wall_hanging_sign', 'warped_wall_hanging_sign', 'wither_skeleton_skull',
            'zombie_head',
        )),
        (BlockInfo(True, 'empty', True, True, 0.7, None, False, False, False, True), (
            'activator_rail', 'detector_rail', 'powered_rail', 'rail',
        )),
        (BlockInfo(False, 'empty', True, False, 0.0, None, False, False, False, False), (
            'air', 'cave_air', 'void_air',
        )),
        (BlockInfo(False, 'empty', True, True, 0.0, None, False, False, False, False), (
            'allium', 'azure_bluet', 'blue_orchid', 'brown_mushroom', 'bush', 'cactus_flower',
            'closed_eyeblossom', 'copper_torch', 'cornflower', 'crimson_fungus',
            'crimson_roots', 'dandelion', 'dead_bush', 'fern', 'firefly_bush', 'frogspawn',
            'lily_of_the_valley', 'nether_sprouts', 'open_eyeblossom', 'orange_tulip',
            'oxeye_daisy', 'pink_tulip', 'poppy', 'red_mushroom', 'red_tulip',
            'short_dry_grass', 'short_grass', 'soul_torch', 'spore_blossom', 'structure_void',
            'tall_dry_grass', 'torch', 'torchflower', 'twisting_vines_plant', 'warped_fungus',
            'warped_roots', 'weeping_vines_plant', 'white_tulip',
        )),
        (BlockInfo(False, 'block', False, True, 1.5, 'wooden', False, False, False, False), (
            'amethyst_block', 'andesite', 'blackstone', 'brain_coral_block',
            'bubble_coral_block', 'budding_amethyst', 'chiseled_polished_blackstone',
            'chiseled_resin_bricks', 'chiseled_stone_bricks', 'chiseled_tuff',
            'chiseled_tuff_bricks', 'cracked_polished_blackstone_bricks',
            'cracked_stone_bricks', 'dark_prismarine', 'dead_brain_coral_block',
            'dead_bubble_coral_block', 'dead_fire_coral_block', 'dead_horn_coral_block',
            'dead_tube_coral_block', 'diorite', 'dripstone_block', 'fire_coral_block',
            'gilded_blackstone', 'granite', 'horn_coral_block', 'mossy_stone_bricks',
            'mud_bricks', 'polished_andesite', 'polished_blackstone_bricks', 'polished_diorite',
            'polished_granite', 'polished_tuff', 'prismarine', 'prismarine_bricks',
            'purpur_block', 'resin_bricks', 'stone', 'stone_bricks', 'tube_coral_block', 'tuff',
            'tuff_bricks',
        )),
        (BlockInfo(True, 'block', True, True, 1.5, None, False, False, False, True), (
            'amethyst_cluster', 'large_amethyst_bud', 'medium_amethyst_bud',
            'small_amethyst_bud',
        )),
        (BlockInfo(False, 'block', False, True, 30.0, 'diamond', False, False, False, False), (
            'ancient_debris',
        )),
        (BlockInfo(True, 'block', False, True, 1.5, 'wooden', False, False, False, True), (
            'andesite_slab', 'andesite_stairs', 'andesite_wall', 'blackstone_stairs',
            'blackstone_wall', 'dark_prismarine_slab', 'dark_prismarine_stairs', 'diorite_slab',
            'diorite_stairs', 'diorite_wall', 'granite_slab', 'granite_stairs', 'granite_wall',
            'mossy_stone_brick_slab', 'mossy_stone_brick_stairs', 'mossy_stone_brick_wall',
            'mud_brick_slab', 'mud_brick_stairs', 'mud_brick_wall', 'polished_andesite_slab',
            'polished_andesite_stairs', 'polished_blackstone_brick_stairs',
            'polished_blackstone_brick_wall', 'polished_diorite_slab',
            'polished_diorite_stairs', 'polished_granite_slab', 'polished_granite_stairs',
            'polished_tuff_slab', 'polished_tuff_stairs', 'polished_tuff_wall',
            'prismarine_brick_slab', 'prismarine_brick_stairs', 'prismarine_slab',
            'prismarine_stairs', 'prismarine_wall', 'purpur_stairs', 'resin_brick_slab',
            'resin_brick_stairs', 'resin_brick_wall', 'stone_brick_stairs', 'stone_brick_wall',
            'stone_stairs', 'tuff_brick_slab', 'tuff_brick_stairs', 'tuff_brick_wall',
            'tuff_slab', 'tuff_stairs', 'tuff_wall',
        )),
        (BlockInfo(True, 'block', False, True, 5.0, 'wooden', False, True, False, False), (
            'anvil', 'chipped_anvil', 'damaged_anvil',
        )),
        (BlockInfo(False, 'block', True, True, 0.0, None, False, False, False, False), (
            'azalea', 'flower_pot', 'flowering_azalea', 'honey_block', 'lily_pad',
            'potted_acacia_sapling', 'potted_allium', 'potted_azalea_bush',
            'potted_azure_bluet', 'potted_bamboo', 'potted_birch_sapling', 'potted_blue_orchid',
            'potted_brown_mushroom', 'potted_cactus', 'potted_cherry_sapling',
            'potted_closed_eyeblossom', 'potted_cornflower', 'potted_crimson_fungus',
            'potted_crimson_roots', 'potted_dandelion', 'potted_dark_oak_sapling',
            'potted_dead_bush', 'potted_fern', 'potted_flowering_azalea_bush',
            'potted_jungle_sapling', 'potted_lily_of_the_valley', 'potted_mangrove_propagule',
            'potted_oak_sapling', 'potted_open_eyeblossom', 'potted_orange_tulip',
            'potted_oxeye_daisy', 'potted_pale_oak_sapling', 'potted_pink_tulip',
            'potted_poppy', 'potted_red_mushroom', 'potted_red_tulip', 'potted_spruce_sapling',
            'potted_torchflower', 'potted_warped_fungus', 'potted_warped_roots',
            'potted_white_tulip', 'potted_wither_rose', 'slime_block',
        )),
        (BlockInfo(False, 'empty', True, True, 1.0, None, False, False, False, False), (
            'bamboo_sapling',
        )),
        (BlockInfo(True, 'block', False, True, 2.5, None, False, False, False, True), (
            'barrel', 'chest', 'lectern', 'trapped_chest',
        )),
        (BlockInfo(True, 'block', True, False, -1.0, None, False, False, False, True), (
            'barrier',
        )),
        (BlockInfo(True, 'block', False, True, 1.25, 'wooden', False, False, False, False), (
            'basalt', 'polished_basalt',
        )),
        (BlockInfo(False, 'block', True, True, 3.0, None, False, False, False, False), (
            'beacon',
        )),
        (BlockInfo(False, 'block', False, False, -1.0, None, False, False, False, False), (
            'bedrock',
        )),
        (BlockInfo(True, 'block', False, True, 0.3, None, False, False, False, False), (
            'bee_nest', 'ochre_froglight', 'pearlescent_froglight', 'verdant_froglight',
        )),
        (BlockInfo(True, 'block', False, True, 0.6, None, False, False, False, False), (
            'beehive', 'composter', 'grass_block', 'mycelium',
        )),
        (BlockInfo(True, 'empty', True, True, 0.0, None, False, False, False, True), (
            'beetroots', 'brain_coral', 'brain_coral_fan', 'brain_coral_wall_fan',
            'bubble_coral', 'bubble_coral_fan', 'bubble_coral_wall_fan', 'carrots',
            'cave_vines', 'fire_coral', 'fire_coral_fan', 'fire_coral_wall_fan',
            'hanging_roots', 'horn_coral', 'horn_coral_fan', 'horn_coral_wall_fan',
            'mangrove_propagule', 'melon_stem', 'nether_wart', 'potatoes', 'pumpkin_stem',
            'redstone_torch', 'redstone_wall_torch', 'redstone_wire', 'resin_clump',
            'small_dripleaf', 'sugar_cane', 'torchflower_crop', 'tripwire', 'tripwire_hook',
            'tube_coral', 'tube_coral_fan', 'tube_coral_wall_fan', 'twisting_vines',
            'weeping_vines', 'wheat',
        )),
        (BlockInfo(True, 'block', False, True, 5.0, None, False, False, False, True), (
            'bell',
        )),
        (BlockInfo(True, 'block', False, True, 0.1, None, False, False, False, True), (
            'big_dripleaf',
        )),
        (BlockInfo(True, 'empty', True, True, 0.1, None, False, False, False, True), (
            'big_dripleaf_stem',
        )),
        (BlockInfo(True, 'empty', True, True, 1.0, None, False, False, False, False), (
            'black_banner', 'black_wall_banner', 'blue_banner', 'blue_wall_banner',
            'brown_banner', 'brown_wall_banner', 'cyan_banner', 'cyan_wall_banner',
            'gray_banner', 'gray_wall_banner', 'green_banner', 'green_wall_banner',
            'light_blue_banner', 'light_blue_wall_banner', 'light_gray_banner',
            'light_gray_wall_banner', 'lime_banner', 'lime_wall_banner', 'magenta_banner',
            'magenta_wall_banner', 'orange_banner', 'orange_wall_banner', 'pink_banner',
            'pink_wall_banner', 'purple_banner', 'purple_wall_banner', 'red_banner',
            'red_wall_banner', 'white_banner', 'white_wall_banner', 'yellow_banner',
            'yellow_wall_banner',
        )),
        (BlockInfo(True, 'block', True, True, 0.2, None, False, False, False, False), (
            'black_bed', 'blue_bed', 'brown_bed', 'cyan_bed', 'gray_bed', 'green_bed',
            'light_blue_bed', 'light_gray_bed', 'lime_bed', 'magenta_bed', 'orange_bed',
            'pink_bed', 'purple_bed', 'red_bed', 'white_bed', 'yellow_bed',
        )),
        (BlockInfo(True, 'block', True, True, 0.1, None, False, False, False, True), (
            'black_candle', 'blue_candle', 'brown_candle', 'candle', 'cyan_candle',
            'gray_candle', 'green_candle', 'light_blue_candle', 'light_gray_candle',
            'lime_candle', 'magenta_candle', 'orange_candle', 'pink_candle', 'purple_candle',
            'red_candle', 'white_candle', 'yellow_candle',
        )),
        (BlockInfo(True, 'block', False, True, 0.5, None, False, False, False, True), (
            'black_candle_cake', 'blue_candle_cake', 'brown_candle_cake', 'candle_cake',
            'cyan_candle_cake', 'gray_candle_cake', 'green_candle_cake',
            'light_blue_candle_cake', 'light_gray_candle_cake', 'lime_candle_cake',
            'magenta_candle_cake', 'orange_candle_cake', 'pink_candle_cake',
            'purple_candle_cake', 'red_candle_cake', 'target', 'white_candle_cake',
            'yellow_candle_cake',
        )),
        (BlockInfo(False, 'block', False, True, 0.1, None, False, False, False, False), (
            'black_carpet', 'blue_carpet', 'brown_carpet', 'cyan_carpet', 'gray_carpet',
            'green_carpet', 'light_blue_carpet', 'light_gray_carpet', 'lime_carpet',
            'magenta_carpet', 'moss_block', 'moss_carpet', 'orange_carpet', 'pale_moss_block',
            'pink_carpet', 'purple_carpet', 'red_carpet', 'white_carpet', 'yellow_carpet',
        )),
        (BlockInfo(False, 'block', False, True, 1.8, 'wooden', False, False, False, False), (
            'black_concrete', 'blue_concrete', 'brown_concrete', 'cyan_concrete',
            'gray_concrete', 'green_concrete', 'light_blue_concrete', 'light_gray_concrete',
            'lime_concrete', 'magenta_concrete', 'orange_concrete', 'pink_concrete',
            'purple_concrete', 'red_concrete', 'white_concrete', 'yellow_concrete',
        )),
        (BlockInfo(False, 'block', False, True, 0.5, None, False, True, False, False), (
            'black_concrete_powder', 'blue_concrete_powder', 'brown_concrete_powder',
            'cyan_concrete_powder', 'gray_concrete_powder', 'green_concrete_powder',
            'light_blue_concrete_powder', 'light_gray_concrete_powder', 'lime_concrete_powder',
            'magenta_concrete_powder', 'orange_concrete_powder', 'pink_concrete_powder',
            'purple_concrete_powder', 'red_concrete_powder', 'red_sand', 'sand',
            'white_concrete_powder', 'yellow_concrete_powder',
        )),
        (BlockInfo(True, 'block', False, True, 1.4, 'wooden', False, False, False, False), (
            'black_glazed_terracotta', 'blue_glazed_terracotta', 'brown_glazed_terracotta',
            'cyan_glazed_terracotta', 'gray_glazed_terracotta', 'green_glazed_terracotta',
            'light_blue_glazed_terracotta', 'light_gray_glazed_terracotta',
            'lime_glazed_terracotta', 'magenta_glazed_terracotta', 'orange_glazed_terracotta',
            'pink_glazed_terracotta', 'purple_glazed_terracotta', 'red_glazed_terracotta',
            'white_glazed_terracotta', 'yellow_glazed_terracotta',
        )),
        (BlockInfo(True, 'block', True, True, 2.0, None, False, False, False, False), (
            'black_shulker_box', 'blue_shulker_box', 'brown_shulker_box', 'cyan_shulker_box',
            'gray_shulker_box', 'green_shulker_box', 'light_blue_shulker_box',
            'light_gray_shulker_box', 'lime_shulker_box', 'magenta_shulker_box',
            'orange_shulker_box', 'pink_shulker_box', 'purple_shulker_box', 'red_shulker_box',
            'shulker_box', 'white_shulker_box', 'yellow_shulker_box',
        )),
        (BlockInfo(False, 'block', True, True, 0.3, None, False, False, False, False), (
            'black_stained_glass', 'blue_stained_glass', 'brown_stained_glass',
            'cyan_stained_glass', 'glass', 'gray_stained_glass', 'green_stained_glass',
            'light_blue_stained_glass', 'light_gray_stained_glass', 'lime_stained_glass',
            'magenta_stained_glass', 'orange_stained_glass', 'pink_stained_glass',
            'purple_stained_glass', 'red_stained_glass', 'tinted_glass', 'white_stained_glass',
            'yellow_stained_glass',
        )),
        (BlockInfo(True, 'block', True, True, 0.3, None, False, False, False, True), (
            'black_stained_glass_pane', 'blue_stained_glass_pane', 'brown_stained_glass_pane',
            'cyan_stained_glass_pane', 'glass_pane', 'gray_stained_glass_pane',
            'green_stained_glass_pane', 'light_blue_stained_glass_pane',
            'light_gray_stained_glass_pane', 'lime_stained_glass_pane',
            'magenta_stained_glass_pane', 'orange_stained_glass_pane',
            'pink_stained_glass_pane', 'purple_stained_glass_pane', 'red_stained_glass_pane',
            'white_stained_glass_pane', 'yellow_stained_glass_pane',
        )),
        (BlockInfo(False, 'block', False, True, 1.25, 'wooden', False, False, False, False), (
            'black_terracotta', 'blue_terracotta', 'brown_terracotta', 'cyan_terracotta',
            'gray_terracotta', 'green_terracotta', 'light_blue_terracotta',
            'light_gray_terracotta', 'lime_terracotta', 'magenta_terracotta',
            'orange_terracotta', 'pink_terracotta', 'purple_terracotta', 'red_terracotta',
            'smooth_basalt', 'terracotta', 'white_terracotta', 'yellow_terracotta',
        )),
        (BlockInfo(False, 'block', False, True, 0.8, None, False, False, False, False), (
            'black_wool', 'blue_wool', 'brown_wool', 'cyan_wool', 'gray_wool', 'green_wool',
            'light_blue_wool', 'light_gray_wool', 'lime_wool', 'magenta_wool', 'orange_wool',
            'pink_wool', 'purple_wool', 'red_wool', 'white_wool', 'yellow_wool',
        )),
        (BlockInfo(True, 'block', False, True, 2.0, 'wooden', False, False, False, True), (
            'blackstone_slab', 'brick_slab', 'brick_stairs', 'brick_wall', 'cobblestone_slab',
            'cobblestone_stairs', 'cobblestone_wall', 'cut_red_sandstone_slab',
            'cut_sandstone_slab', 'mossy_cobblestone_slab', 'mossy_cobblestone_stairs',
            'mossy_cobblestone_wall', 'nether_brick_fence', 'nether_brick_slab',
            'nether_brick_stairs', 'nether_brick_wall', 'petrified_oak_slab',
            'polished_blackstone_brick_slab', 'polished_blackstone_slab',
            'polished_blackstone_stairs', 'polished_blackstone_wall', 'purpur_slab',
            'quartz_slab', 'red_nether_brick_slab', 'red_nether_brick_stairs',
            'red_nether_brick_wall', 'red_sandstone_slab', 'sandstone_slab',
            'smooth_quartz_slab', 'smooth_quartz_stairs', 'smooth_red_sandstone_slab',
            'smooth_red_sandstone_stairs', 'smooth_sandstone_slab', 'smooth_sandstone_stairs',
            'smooth_stone_slab', 'stone_brick_slab', 'stone_slab',
        )),
        (BlockInfo(True, 'block', False, True, 3.5, 'wooden', False, False, False, True), (
            'blast_furnace', 'cobbled_deepslate_slab', 'cobbled_deepslate_stairs',
            'cobbled_deepslate_wall', 'deepslate_brick_slab', 'deepslate_brick_stairs',
            'deepslate_brick_wall', 'deepslate_tile_slab', 'deepslate_tile_stairs',
            'deepslate_tile_wall', 'furnace', 'polished_deepslate_slab',
            'polished_deepslate_stairs', 'polished_deepslate_wall', 'smoker',
        )),
        (BlockInfo(False, 'block', False, True, 2.8, None, False, False, False, False), (
            'blue_ice',
        )),
        (BlockInfo(True, 'block', False, True, 2.0, 'wooden', False, False, False, False), (
            'bone_block', 'grindstone',
        )),
        (BlockInfo(False, 'block', False, True, 1.5, None, False, False, False, False), (
            'bookshelf',
        )),
        (BlockInfo(True, 'block', True, True, 0.5, None, False, False, False, False), (
            'brewing_stand', 'sniffer_egg', 'turtle_egg',
        )),
        (BlockInfo(False, 'block', False, True, 2.0, 'wooden', False, False, False, False), (
            'bricks', 'chiseled_nether_bricks', 'cobblestone', 'cracked_nether_bricks',
            'mossy_cobblestone', 'nether_bricks', 'polished_blackstone', 'red_nether_bricks',
            'smooth_quartz', 'smooth_red_sandstone', 'smooth_sandstone', 'smooth_stone',
        )),
        (BlockInfo(True, 'block', False, True, 0.2, None, False, False, False, False), (
            'brown_mushroom_block', 'mushroom_stem', 'red_mushroom_block',
        )),
        (BlockInfo(True, 'empty', True, True, 0.0, None, True, False, False, False), (
            'bubble_column', 'tall_seagrass',
        )),
        (BlockInfo(True, 'block', False, True, 0.4, None, False, False, True, True), (
            'cactus',
        )),
        (BlockInfo(True, 'block', False, True, 0.5, None, False, False, False, False), (
            'cake', 'hay_block', 'podzol',
        )),
        (BlockInfo(False, 'block', False, True, 0.75, 'wooden', False, False, False, False), (
            'calcite',
        )),
        (BlockInfo(True, 'block', False, True, 1.5, None, False, False, False, True), (
            'calibrated_sculk_sensor', 'piston', 'sculk_sensor', 'sticky_piston',
        )),
        (BlockInfo(True, 'block', True, True, 2.0, None, False, False, True, True), (
            'campfire', 'soul_campfire',
        )),
        (BlockInfo(False, 'block', False, True, 2.5, None, False, False, False, False), (
            'cartography_table', 'crafting_table', 'fletching_table', 'smithing_table',
        )),
        (BlockInfo(True, 'block', False, True, 1.0, None, False, False, False, False), (
            'carved_pumpkin', 'jack_o_lantern',
        )),
        (BlockInfo(False, 'block', True, True, 2.0, 'wooden', False, False, False, False), (
            'cauldron', 'lava_cauldron',
        )),
        (BlockInfo(True, 'block', False, False, -1.0, None, False, False, False, False), (
            'chain_command_block', 'command_block', 'end_portal_frame', 'jigsaw',
            'repeating_command_block', 'structure_block', 'test_block',
        )),
        (BlockInfo(True, 'block', False, True, 1.5, None, False, False, False, False), (
            'chiseled_bookshelf', 'crafter', 'infested_deepslate', 'piston_head',
        )),
        (BlockInfo(False, 'block', False, True, 3.0, 'stone', False, False, False, False), (
            'chiseled_copper', 'copper_block', 'copper_ore', 'cut_copper',
            'exposed_chiseled_copper', 'exposed_copper', 'exposed_cut_copper', 'iron_ore',
            'lapis_block', 'lapis_ore', 'oxidized_chiseled_copper', 'oxidized_copper',
            'oxidized_cut_copper', 'waxed_chiseled_copper', 'waxed_copper_block',
            'waxed_cut_copper', 'waxed_exposed_chiseled_copper', 'waxed_exposed_copper',
            'waxed_exposed_cut_copper', 'waxed_oxidized_chiseled_copper',
            'waxed_oxidized_copper', 'waxed_oxidized_cut_copper',
            'waxed_weathered_chiseled_copper', 'waxed_weathered_copper',
            'waxed_weathered_cut_copper', 'weathered_chiseled_copper', 'weathered_copper',
            'weathered_cut_copper',
        )),
        (BlockInfo(False, 'block', False, True, 3.5, 'wooden', False, False, False, False), (
            'chiseled_deepslate', 'cobbled_deepslate', 'cracked_deepslate_bricks',
            'cracked_deepslate_tiles', 'deepslate_bricks', 'deepslate_tiles', 'lodestone',
            'polished_deepslate',
        )),
        (BlockInfo(False, 'block', False, True, 0.8, 'wooden', False, False, False, False), (
            'chiseled_quartz_block', 'chiseled_red_sandstone', 'chiseled_sandstone',
            'cut_red_sandstone', 'cut_sandstone', 'quartz_block', 'quartz_bricks',
            'red_sandstone', 'sandstone',
        )),
        (BlockInfo(True, 'block', True, True, 0.4, None, False, False, False, True), (
            'chorus_flower', 'ladder',
        )),
        (BlockInfo(True, 'block', True, True, 0.4, None, False, False, False, False), (
            'chorus_plant',
        )),
        (BlockInfo(False, 'block', False, True, 0.6, None, False, False, False, False), (
            'clay', 'honeycomb_block', 'sponge', 'wet_sponge',
        )),
        (BlockInfo(False, 'block', False, True, 5.0, 'wooden', False, False, False, False), (
            'coal_block', 'enchanting_table', 'redstone_block',
        )),
        (BlockInfo(False, 'block', False, True, 3.0, 'wooden', False, False, False, False), (
            'coal_ore', 'end_stone', 'end_stone_bricks', 'nether_gold_ore', 'nether_quartz_ore',
        )),
        (BlockInfo(False, 'block', False, True, 0.5, None, False, False, False, False), (
            'coarse_dirt', 'dirt', 'dried_kelp_block', 'mud', 'packed_ice', 'rooted_dirt',
            'soul_sand', 'soul_soil',
        )),
        (BlockInfo(False, 'empty', True, True, 4.0, None, False, False, False, False), (
            'cobweb',
        )),
        (BlockInfo(True, 'block', False, True, 0.0, None, False, False, False, True), (
            'comparator', 'repeater',
        )),
        (BlockInfo(True, 'block', True, True, 5.0, 'wooden', False, False, False, True), (
            'copper_bars', 'copper_chain', 'exposed_copper_bars', 'exposed_copper_chain',
            'iron_bars', 'iron_chain', 'iron_trapdoor', 'oxidized_copper_bars',
            'oxidized_copper_chain', 'waxed_copper_bars', 'waxed_copper_chain',
            'waxed_exposed_copper_bars', 'waxed_exposed_copper_chain',
            'waxed_oxidized_copper_bars', 'waxed_oxidized_copper_chain',
            'waxed_weathered_copper_bars', 'waxed_weathered_copper_chain',
            'weathered_copper_bars', 'weathered_copper_chain',
        )),
        (BlockInfo(True, 'block', False, True, 3.0, 'stone', False, False, False, True), (
            'copper_bulb', 'copper_chest', 'cut_copper_slab', 'cut_copper_stairs',
            'exposed_copper_bulb', 'exposed_copper_chest', 'exposed_cut_copper_slab',
            'exposed_cut_copper_stairs', 'oxidized_copper_bulb', 'oxidized_copper_chest',
            'oxidized_cut_copper_slab', 'oxidized_cut_copper_stairs', 'waxed_copper_bulb',
            'waxed_copper_chest', 'waxed_cut_copper_slab', 'waxed_cut_copper_stairs',
            'waxed_exposed_copper_bulb', 'waxed_exposed_copper_chest',
            'waxed_exposed_cut_copper_slab', 'waxed_exposed_cut_copper_stairs',
            'waxed_oxidized_copper_bulb', 'waxed_oxidized_copper_chest',
            'waxed_oxidized_cut_copper_slab', 'waxed_oxidized_cut_copper_stairs',
            'waxed_weathered_copper_bulb', 'waxed_weathered_copper_chest',
            'waxed_weathered_cut_copper_slab', 'waxed_weathered_cut_copper_stairs',
            'weathered_copper_bulb', 'weathered_copper_chest', 'weathered_cut_copper_slab',
            'weathered_cut_copper_stairs',
        )),
        (BlockInfo(True, 'block', True, True, 3.0, 'stone', False, False, False, True), (
            'copper_grate', 'copper_trapdoor', 'exposed_copper_grate',
            'exposed_copper_trapdoor', 'exposed_lightning_rod', 'lightning_rod',
            'oxidized_copper_grate', 'oxidized_copper_trapdoor', 'oxidized_lightning_rod',
            'waxed_copper_grate', 'waxed_copper_trapdoor', 'waxed_exposed_copper_grate',
            'waxed_exposed_copper_trapdoor', 'waxed_exposed_lightning_rod',
            'waxed_lightning_rod', 'waxed_oxidized_copper_grate',
            'waxed_oxidized_copper_trapdoor', 'waxed_oxidized_lightning_rod',
            'waxed_weathered_copper_grate', 'waxed_weathered_copper_trapdoor',
            'waxed_weathered_lightning_rod', 'weathered_copper_grate',
            'weathered_copper_trapdoor', 'weathered_lightning_rod',
        )),
        (BlockInfo(True, 'block', True, True, 3.5, None, False, False, False, True), (
            'copper_lantern', 'exposed_copper_lantern', 'lantern', 'oxidized_copper_lantern',
            'soul_lantern', 'waxed_copper_lantern', 'waxed_exposed_copper_lantern',
            'waxed_oxidized_copper_lantern', 'waxed_weathered_copper_lantern',
            'weathered_copper_lantern',
        )),
        (BlockInfo(True, 'block', False, True, 10.0, None, False, False, False, False), (
            'creaking_heart',
        )),
        (BlockInfo(True, 'block', False, True, 1.0, None, False, False, False, True), (
            'creeper_wall_head', 'dragon_wall_head', 'piglin_wall_head', 'player_wall_head',
            'skeleton_wall_skull', 'wither_skeleton_wall_skull', 'zombie_wall_head',
        )),
        (BlockInfo(False, 'block', False, True, 0.4, 'wooden', False, False, False, False), (
            'crimson_nylium', 'netherrack', 'warped_nylium',
        )),
        (BlockInfo(False, 'block', False, True, 50.0, 'diamond', False, False, False, False), (
            'crying_obsidian', 'netherite_block', 'obsidian',
        )),
        (BlockInfo(True, 'block', False, True, 0.2, None, False, False, False, True), (
            'daylight_detector',
        )),
        (BlockInfo(True, 'empty', True, True, 0.0, 'wooden', False, False, False, True), (
            'dead_brain_coral', 'dead_brain_coral_fan', 'dead_brain_coral_wall_fan',
            'dead_bubble_coral', 'dead_bubble_coral_fan', 'dead_bubble_coral_wall_fan',
            'dead_fire_coral', 'dead_fire_coral_fan', 'dead_fire_coral_wall_fan',
            'dead_horn_coral', 'dead_horn_coral_fan', 'dead_horn_coral_wall_fan',
            'dead_tube_coral', 'dead_tube_coral_fan', 'dead_tube_coral_wall_fan',
        )),
        (BlockInfo(True, 'block', True, True, 0.0, None, False, False, False, True), (
            'decorated_pot', 'dried_ghast', 'pitcher_crop', 'scaffolding', 'sea_pickle',
        )),
        (BlockInfo(True, 'block', False, True, 3.0, 'wooden', False, False, False, False), (
            'deepslate',
        )),
        (BlockInfo(False, 'block', False, True, 4.5, 'wooden', False, False, False, False), (
            'deepslate_coal_ore',
        )),
        (BlockInfo(False, 'block', False, True, 4.5, 'stone', False, False, False, False), (
            'deepslate_copper_ore', 'deepslate_iron_ore', 'deepslate_lapis_ore',
        )),
        (BlockInfo(False, 'block', False, True, 4.5, 'iron', False, False, False, False), (
            'deepslate_diamond_ore', 'deepslate_emerald_ore', 'deepslate_gold_ore',
        )),
        (BlockInfo(True, 'block', False, True, 4.5, 'iron', False, False, False, True), (
            'deepslate_redstone_ore',
        )),
        (BlockInfo(False, 'block', False, True, 5.0, 'iron', False, False, False, False), (
            'diamond_block', 'emerald_block', 'raw_gold_block',
        )),
        (BlockInfo(False, 'block', False, True, 3.0, 'iron', False, False, False, False), (
            'diamond_ore', 'emerald_ore', 'gold_block', 'gold_ore',
        )),
        (BlockInfo(False, 'block', False, True, 0.65, None, False, False, False, False), (
            'dirt_path',
        )),
        (BlockInfo(True, 'block', False, True, 3.5, 'wooden', False, False, False, False), (
            'dispenser', 'dropper', 'stonecutter',
        )),
        (BlockInfo(False, 'block', True, True, 3.0, None, False, True, False, False), (
            'dragon_egg',
        )),
        (BlockInfo(False, 'empty', True, False, -1.0, None, False, False, False, False), (
            'end_gateway', 'end_portal',
        )),
        (BlockInfo(True, 'block', True, True, 0.0, None, False, False, False, False), (
            'end_rod',
        )),
        (BlockInfo(True, 'block', False, True, 3.0, 'wooden', False, False, False, True), (
            'end_stone_brick_slab', 'end_stone_brick_stairs', 'end_stone_brick_wall',
            'observer',
        )),
        (BlockInfo(True, 'block', False, True, 22.5, None, False, False, False, True), (
            'ender_chest',
        )),
        (BlockInfo(True, 'block', False, True, 0.6, None, False, False, False, True), (
            'farmland',
        )),
        (BlockInfo(True, 'empty', True, True, 0.0, None, False, False, True, True), (
            'fire', 'sweet_berry_bush',
        )),
        (BlockInfo(True, 'block', True, True, 0.5, None, False, False, False, True), (
            'frosted_ice',
        )),
        (BlockInfo(True, 'empty', True, True, 0.2, None, False, False, False, True), (
            'glow_lichen', 'sculk_vein',
        )),
        (BlockInfo(False, 'block', False, True, 0.3, None, False, False, False, False), (
            'glowstone', 'sea_lantern',
        )),
        (BlockInfo(False, 'block', False, True, 0.6, None, False, True, False, False), (
            'gravel',
        )),
        (BlockInfo(True, 'block', False, True, 10.0, None, False, False, False, True), (
            'heavy_core',
        )),
        (BlockInfo(True, 'block', True, True, 3.0, 'wooden', False, False, False, False), (
            'hopper',
        )),
        (BlockInfo(False, 'block', True, True, 0.5, None, False, False, False, False), (
            'ice',
        )),
        (BlockInfo(False, 'block', False, True, 0.75, None, False, False, False, False), (
            'infested_chiseled_stone_bricks', 'infested_cracked_stone_bricks',
            'infested_mossy_stone_bricks', 'infested_stone', 'infested_stone_bricks',
        )),
        (BlockInfo(False, 'block', False, True, 1.0, None, False, False, False, False), (
            'infested_cobblestone', 'melon', 'nether_wart_block', 'packed_mud', 'pumpkin',
            'shroomlight', 'warped_wart_block',
        )),
        (BlockInfo(False, 'block', False, True, 5.0, 'stone', False, False, False, False), (
            'iron_block', 'raw_copper_block', 'raw_iron_block',
        )),
        (BlockInfo(True, 'block', True, True, 5.0, None, False, False, False, True), (
            'iron_door',
        )),
        (BlockInfo(True, 'empty', True, True, 0.0, None, True, False, False, True), (
            'kelp',
        )),
        (BlockInfo(False, 'empty', True, True, 0.0, None, True, False, False, False), (
            'kelp_plant', 'seagrass',
        )),
        (BlockInfo(True, 'empty', True, True, 100.0, None, True, False, True, False), (
            'lava',
        )),
        (BlockInfo(True, 'empty', True, False, -1.0, None, False, False, False, True), (
            'light',
        )),
        (BlockInfo(True, 'block', False, True, 2.5, None, False, False, False, False), (
            'loom',
        )),
        (BlockInfo(False, 'block', False, True, 0.5, 'wooden', False, False, True, False), (
            'magma_block',
        )),
        (BlockInfo(True, 'block', True, True, 0.7, None, False, False, False, True), (
            'mangrove_roots',
        )),
        (BlockInfo(True, 'empty', True, False, -1.0, None, False, False, False, False), (
            'moving_piston', 'nether_portal',
        )),
        (BlockInfo(True, 'block', False, True, 0.7, None, False, False, False, False), (
            'muddy_mangrove_roots',
        )),
        (BlockInfo(True, 'block', False, True, 0.8, None, False, False, False, True), (
            'note_block',
        )),
        (BlockInfo(True, 'block', True, True, 0.1, None, False, False, False, False), (
            'pale_moss_carpet',
        )),
        (BlockInfo(True, 'block', True, True, 1.5, None, False, True, True, True), (
            'pointed_dripstone',
        )),
        (BlockInfo(False, 'empty', True, True, 0.25, None, False, False, True, False), (
            'powder_snow',
        )),
        (BlockInfo(True, 'block', True, True, 2.0, 'wooden', False, False, False, False), (
            'powder_snow_cauldron', 'water_cauldron',
        )),
        (BlockInfo(True, 'block', False, True, 1.5, 'wooden', False, False, False, False), (
            'purpur_pillar',
        )),
        (BlockInfo(True, 'block', False, True, 0.8, 'wooden', False, False, False, False), (
            'quartz_pillar',
        )),
        (BlockInfo(True, 'block', False, True, 0.8, 'wooden', False, False, False, True), (
            'quartz_stairs', 'red_sandstone_stairs', 'red_sandstone_wall', 'sandstone_stairs',
            'sandstone_wall',
        )),
        (BlockInfo(True, 'block', False, True, 0.3, None, False, False, False, True), (
            'redstone_lamp',
        )),
        (BlockInfo(True, 'block', False, True, 3.0, 'iron', False, False, False, True), (
            'redstone_ore',
        )),
        (BlockInfo(False, 'block', False, True, 55.0, None, False, False, False, False), (
            'reinforced_deepslate',
        )),
        (BlockInfo(False, 'block', False, True, 0.0, None, False, False, False, False), (
            'resin_block',
        )),
        (BlockInfo(True, 'block', False, True, 50.0, 'diamond', False, False, False, False), (
            'respawn_anchor',
        )),
        (BlockInfo(False, 'block', False, True, 0.2, None, False, False, False, False), (
            'sculk', 'snow_block',
        )),
        (BlockInfo(True, 'block', False, True, 3.0, None, False, False, False, False), (
            'sculk_catalyst',
        )),
        (BlockInfo(True, 'block', False, True, 3.0, None, False, False, False, True), (
            'sculk_shrieker',
        )),
        (BlockInfo(True, 'empty', False, True, 0.1, None, False, False, False, False), (
            'snow',
        )),
        (BlockInfo(False, 'empty', True, True, 0.0, None, False, False, True, False), (
            'soul_fire', 'wither_rose',
        )),
        (BlockInfo(False, 'block', True, True, 5.0, 'wooden', False, False, False, False), (
            'spawner',
        )),
        (BlockInfo(True, 'block', False, True, 0.25, None, False, True, False, False), (
            'suspicious_gravel', 'suspicious_sand',
        )),
        (BlockInfo(False, 'block', True, False, -1.0, None, False, False, False, False), (
            'test_instance_block',
        )),
        (BlockInfo(True, 'block', False, True, 0.0, None, False, False, False, False), (
            'tnt',
        )),
        (BlockInfo(True, 'block', True, True, 50.0, None, False, False, False, False), (
            'trial_spawner', 'vault',
        )),
        (BlockInfo(True, 'empty', True, True, 0.2, None, False, False, False, False), (
            'vine',
        )),
        (BlockInfo(True, 'empty', True, True, 100.0, None, True, False, False, False), (
            'water',
        )),
    )
    for name in names
}

# States relevant to water or collision; unrelated states do not require point reads.
NAV_STATE_BLOCKS = frozenset((
    'acacia_door', 'acacia_fence', 'acacia_fence_gate', 'acacia_hanging_sign', 'acacia_leaves',
    'acacia_shelf', 'acacia_sign', 'acacia_slab', 'acacia_stairs', 'acacia_trapdoor',
    'acacia_wall_hanging_sign', 'acacia_wall_sign', 'activator_rail', 'amethyst_cluster',
    'andesite_slab', 'andesite_stairs', 'andesite_wall', 'azalea_leaves', 'bamboo_door',
    'bamboo_fence', 'bamboo_fence_gate', 'bamboo_hanging_sign', 'bamboo_mosaic_slab',
    'bamboo_mosaic_stairs', 'bamboo_shelf', 'bamboo_sign', 'bamboo_slab', 'bamboo_stairs',
    'bamboo_trapdoor', 'bamboo_wall_hanging_sign', 'bamboo_wall_sign', 'barrier',
    'big_dripleaf', 'big_dripleaf_stem', 'birch_door', 'birch_fence', 'birch_fence_gate',
    'birch_hanging_sign', 'birch_leaves', 'birch_shelf', 'birch_sign', 'birch_slab',
    'birch_stairs', 'birch_trapdoor', 'birch_wall_hanging_sign', 'birch_wall_sign',
    'black_candle', 'black_stained_glass_pane', 'blackstone_slab', 'blackstone_stairs',
    'blackstone_wall', 'blue_candle', 'blue_stained_glass_pane', 'brain_coral',
    'brain_coral_fan', 'brain_coral_wall_fan', 'brick_slab', 'brick_stairs', 'brick_wall',
    'brown_candle', 'brown_stained_glass_pane', 'bubble_column', 'bubble_coral',
    'bubble_coral_fan', 'bubble_coral_wall_fan', 'calibrated_sculk_sensor', 'campfire',
    'candle', 'cherry_door', 'cherry_fence', 'cherry_fence_gate', 'cherry_hanging_sign',
    'cherry_leaves', 'cherry_shelf', 'cherry_sign', 'cherry_slab', 'cherry_stairs',
    'cherry_trapdoor', 'cherry_wall_hanging_sign', 'cherry_wall_sign', 'chest',
    'cobbled_deepslate_slab', 'cobbled_deepslate_stairs', 'cobbled_deepslate_wall',
    'cobblestone_slab', 'cobblestone_stairs', 'cobblestone_wall', 'conduit', 'copper_bars',
    'copper_chain', 'copper_chest', 'copper_door', 'copper_golem_statue', 'copper_grate',
    'copper_lantern', 'copper_trapdoor', 'crimson_door', 'crimson_fence', 'crimson_fence_gate',
    'crimson_hanging_sign', 'crimson_shelf', 'crimson_sign', 'crimson_slab', 'crimson_stairs',
    'crimson_trapdoor', 'crimson_wall_hanging_sign', 'crimson_wall_sign', 'cut_copper_slab',
    'cut_copper_stairs', 'cut_red_sandstone_slab', 'cut_sandstone_slab', 'cyan_candle',
    'cyan_stained_glass_pane', 'dark_oak_door', 'dark_oak_fence', 'dark_oak_fence_gate',
    'dark_oak_hanging_sign', 'dark_oak_leaves', 'dark_oak_shelf', 'dark_oak_sign',
    'dark_oak_slab', 'dark_oak_stairs', 'dark_oak_trapdoor', 'dark_oak_wall_hanging_sign',
    'dark_oak_wall_sign', 'dark_prismarine_slab', 'dark_prismarine_stairs', 'dead_brain_coral',
    'dead_brain_coral_fan', 'dead_brain_coral_wall_fan', 'dead_bubble_coral',
    'dead_bubble_coral_fan', 'dead_bubble_coral_wall_fan', 'dead_fire_coral',
    'dead_fire_coral_fan', 'dead_fire_coral_wall_fan', 'dead_horn_coral', 'dead_horn_coral_fan',
    'dead_horn_coral_wall_fan', 'dead_tube_coral', 'dead_tube_coral_fan',
    'dead_tube_coral_wall_fan', 'decorated_pot', 'deepslate_brick_slab',
    'deepslate_brick_stairs', 'deepslate_brick_wall', 'deepslate_tile_slab',
    'deepslate_tile_stairs', 'deepslate_tile_wall', 'detector_rail', 'diorite_slab',
    'diorite_stairs', 'diorite_wall', 'dried_ghast', 'end_stone_brick_slab',
    'end_stone_brick_stairs', 'end_stone_brick_wall', 'ender_chest', 'exposed_copper_bars',
    'exposed_copper_chain', 'exposed_copper_chest', 'exposed_copper_door',
    'exposed_copper_golem_statue', 'exposed_copper_grate', 'exposed_copper_lantern',
    'exposed_copper_trapdoor', 'exposed_cut_copper_slab', 'exposed_cut_copper_stairs',
    'exposed_lightning_rod', 'fire_coral', 'fire_coral_fan', 'fire_coral_wall_fan',
    'flowering_azalea_leaves', 'glass_pane', 'glow_lichen', 'granite_slab', 'granite_stairs',
    'granite_wall', 'gray_candle', 'gray_stained_glass_pane', 'green_candle',
    'green_stained_glass_pane', 'hanging_roots', 'heavy_core', 'horn_coral', 'horn_coral_fan',
    'horn_coral_wall_fan', 'iron_bars', 'iron_chain', 'iron_door', 'iron_trapdoor',
    'jungle_door', 'jungle_fence', 'jungle_fence_gate', 'jungle_hanging_sign', 'jungle_leaves',
    'jungle_shelf', 'jungle_sign', 'jungle_slab', 'jungle_stairs', 'jungle_trapdoor',
    'jungle_wall_hanging_sign', 'jungle_wall_sign', 'ladder', 'lantern', 'large_amethyst_bud',
    'lava', 'light', 'light_blue_candle', 'light_blue_stained_glass_pane', 'light_gray_candle',
    'light_gray_stained_glass_pane', 'lightning_rod', 'lime_candle', 'lime_stained_glass_pane',
    'magenta_candle', 'magenta_stained_glass_pane', 'mangrove_door', 'mangrove_fence',
    'mangrove_fence_gate', 'mangrove_hanging_sign', 'mangrove_leaves', 'mangrove_propagule',
    'mangrove_roots', 'mangrove_shelf', 'mangrove_sign', 'mangrove_slab', 'mangrove_stairs',
    'mangrove_trapdoor', 'mangrove_wall_hanging_sign', 'mangrove_wall_sign',
    'medium_amethyst_bud', 'mossy_cobblestone_slab', 'mossy_cobblestone_stairs',
    'mossy_cobblestone_wall', 'mossy_stone_brick_slab', 'mossy_stone_brick_stairs',
    'mossy_stone_brick_wall', 'mud_brick_slab', 'mud_brick_stairs', 'mud_brick_wall',
    'nether_brick_fence', 'nether_brick_slab', 'nether_brick_stairs', 'nether_brick_wall',
    'oak_door', 'oak_fence', 'oak_fence_gate', 'oak_hanging_sign', 'oak_leaves', 'oak_shelf',
    'oak_sign', 'oak_slab', 'oak_stairs', 'oak_trapdoor', 'oak_wall_hanging_sign',
    'oak_wall_sign', 'orange_candle', 'orange_stained_glass_pane', 'oxidized_copper_bars',
    'oxidized_copper_chain', 'oxidized_copper_chest', 'oxidized_copper_door',
    'oxidized_copper_golem_statue', 'oxidized_copper_grate', 'oxidized_copper_lantern',
    'oxidized_copper_trapdoor', 'oxidized_cut_copper_slab', 'oxidized_cut_copper_stairs',
    'oxidized_lightning_rod', 'pale_moss_carpet', 'pale_oak_door', 'pale_oak_fence',
    'pale_oak_fence_gate', 'pale_oak_hanging_sign', 'pale_oak_leaves', 'pale_oak_shelf',
    'pale_oak_sign', 'pale_oak_slab', 'pale_oak_stairs', 'pale_oak_trapdoor',
    'pale_oak_wall_hanging_sign', 'pale_oak_wall_sign', 'petrified_oak_slab', 'pink_candle',
    'pink_stained_glass_pane', 'piston', 'piston_head', 'pointed_dripstone',
    'polished_andesite_slab', 'polished_andesite_stairs', 'polished_blackstone_brick_slab',
    'polished_blackstone_brick_stairs', 'polished_blackstone_brick_wall',
    'polished_blackstone_slab', 'polished_blackstone_stairs', 'polished_blackstone_wall',
    'polished_deepslate_slab', 'polished_deepslate_stairs', 'polished_deepslate_wall',
    'polished_diorite_slab', 'polished_diorite_stairs', 'polished_granite_slab',
    'polished_granite_stairs', 'polished_tuff_slab', 'polished_tuff_stairs',
    'polished_tuff_wall', 'powder_snow_cauldron', 'powered_rail', 'prismarine_brick_slab',
    'prismarine_brick_stairs', 'prismarine_slab', 'prismarine_stairs', 'prismarine_wall',
    'purple_candle', 'purple_stained_glass_pane', 'purpur_slab', 'purpur_stairs', 'quartz_slab',
    'quartz_stairs', 'rail', 'red_candle', 'red_nether_brick_slab', 'red_nether_brick_stairs',
    'red_nether_brick_wall', 'red_sandstone_slab', 'red_sandstone_stairs', 'red_sandstone_wall',
    'red_stained_glass_pane', 'resin_brick_slab', 'resin_brick_stairs', 'resin_brick_wall',
    'resin_clump', 'sandstone_slab', 'sandstone_stairs', 'sandstone_wall', 'scaffolding',
    'sculk_sensor', 'sculk_shrieker', 'sculk_vein', 'sea_pickle', 'small_amethyst_bud',
    'small_dripleaf', 'smooth_quartz_slab', 'smooth_quartz_stairs', 'smooth_red_sandstone_slab',
    'smooth_red_sandstone_stairs', 'smooth_sandstone_slab', 'smooth_sandstone_stairs',
    'smooth_stone_slab', 'snow', 'soul_campfire', 'soul_lantern', 'spruce_door', 'spruce_fence',
    'spruce_fence_gate', 'spruce_hanging_sign', 'spruce_leaves', 'spruce_shelf', 'spruce_sign',
    'spruce_slab', 'spruce_stairs', 'spruce_trapdoor', 'spruce_wall_hanging_sign',
    'spruce_wall_sign', 'sticky_piston', 'stone_brick_slab', 'stone_brick_stairs',
    'stone_brick_wall', 'stone_slab', 'stone_stairs', 'trapped_chest', 'tube_coral',
    'tube_coral_fan', 'tube_coral_wall_fan', 'tuff_brick_slab', 'tuff_brick_stairs',
    'tuff_brick_wall', 'tuff_slab', 'tuff_stairs', 'tuff_wall', 'warped_door', 'warped_fence',
    'warped_fence_gate', 'warped_hanging_sign', 'warped_shelf', 'warped_sign', 'warped_slab',
    'warped_stairs', 'warped_trapdoor', 'warped_wall_hanging_sign', 'warped_wall_sign', 'water',
    'water_cauldron', 'waxed_copper_bars', 'waxed_copper_chain', 'waxed_copper_chest',
    'waxed_copper_door', 'waxed_copper_golem_statue', 'waxed_copper_grate',
    'waxed_copper_lantern', 'waxed_copper_trapdoor', 'waxed_cut_copper_slab',
    'waxed_cut_copper_stairs', 'waxed_exposed_copper_bars', 'waxed_exposed_copper_chain',
    'waxed_exposed_copper_chest', 'waxed_exposed_copper_door', 'waxed_exposed_copper_golem_statue',
    'waxed_exposed_copper_grate', 'waxed_exposed_copper_lantern', 'waxed_exposed_copper_trapdoor',
    'waxed_exposed_cut_copper_slab', 'waxed_exposed_cut_copper_stairs',
    'waxed_exposed_lightning_rod', 'waxed_lightning_rod', 'waxed_oxidized_copper_bars',
    'waxed_oxidized_copper_chain', 'waxed_oxidized_copper_chest', 'waxed_oxidized_copper_door',
    'waxed_oxidized_copper_golem_statue', 'waxed_oxidized_copper_grate',
    'waxed_oxidized_copper_lantern', 'waxed_oxidized_copper_trapdoor',
    'waxed_oxidized_cut_copper_slab', 'waxed_oxidized_cut_copper_stairs',
    'waxed_oxidized_lightning_rod', 'waxed_weathered_copper_bars',
    'waxed_weathered_copper_chain', 'waxed_weathered_copper_chest',
    'waxed_weathered_copper_door', 'waxed_weathered_copper_golem_statue',
    'waxed_weathered_copper_grate', 'waxed_weathered_copper_lantern',
    'waxed_weathered_copper_trapdoor', 'waxed_weathered_cut_copper_slab',
    'waxed_weathered_cut_copper_stairs', 'waxed_weathered_lightning_rod',
    'weathered_copper_bars', 'weathered_copper_chain', 'weathered_copper_chest',
    'weathered_copper_door', 'weathered_copper_golem_statue', 'weathered_copper_grate',
    'weathered_copper_lantern', 'weathered_copper_trapdoor', 'weathered_cut_copper_slab',
    'weathered_cut_copper_stairs', 'weathered_lightning_rod', 'white_candle',
    'white_stained_glass_pane', 'yellow_candle', 'yellow_stained_glass_pane',
))
