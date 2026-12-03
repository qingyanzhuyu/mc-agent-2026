"""Emit the Python block table from minecraft-data's 1.21.11 JSON files."""

import argparse
import json
from pathlib import Path
from textwrap import wrap


FLUID = frozenset({
    "water", "lava", "bubble_column", "kelp", "kelp_plant", "seagrass", "tall_seagrass",
})
FALLING = frozenset({
    "sand", "red_sand", "gravel", "suspicious_sand", "suspicious_gravel",
    "anvil", "dragon_egg", "pointed_dripstone",
})
DANGER = frozenset({
    "lava", "magma_block", "fire", "soul_fire", "campfire", "soul_campfire", "cactus",
    "sweet_berry_bush", "powder_snow", "wither_rose", "pointed_dripstone",
})
DYNAMIC_STATES = frozenset({
    "age", "lit", "moisture", "open", "power", "powered", "distance", "extended", "waterlogged",
})
PICKAXE_TIERS = (
    ("wooden", {"wooden_pickaxe", "golden_pickaxe"}),
    ("stone", {"stone_pickaxe", "copper_pickaxe"}),
    ("iron", {"iron_pickaxe"}),
    ("diamond", {"diamond_pickaxe", "netherite_pickaxe"}),
)

HEADER = '''"""Static terrain metadata from minecraft-data for Minecraft Java 1.21.11.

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
'''


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("blocks_json", type=Path, help="path to data/pc/1.21.11/blocks.json")
    path = parser.parse_args().blocks_json
    blocks = json.loads(path.read_text(encoding="utf-8"))
    items = json.loads(path.with_name("items.json").read_text(encoding="utf-8"))
    name_by_id = {str(item["id"]): item["name"] for item in items}

    groups = {}
    for block in sorted(blocks, key=lambda b: b["name"]):
        name = block["name"]
        tools = {
            name_by_id[item_id]
            for item_id, allowed in block.get("harvestTools", {}).items()
            if allowed
        }
        min_pickaxe = next((tier for tier, pickaxes in PICKAXE_TIERS if pickaxes & tools), None)
        states = block["states"]
        info = (
            bool(states),
            block["boundingBox"],
            block["transparent"],
            block["diggable"],
            block["hardness"],
            min_pickaxe,
            name in FLUID,
            name in FALLING or name.endswith(("_anvil", "_concrete_powder")),
            name in DANGER,
            any(state["name"] in DYNAMIC_STATES for state in states),
        )
        groups.setdefault(info, []).append(name)

    print(HEADER, end="")
    for info, names in groups.items():
        print(f"        (BlockInfo{info!r}, (")
        print(*wrap(
            " ".join(f"{name!r}," for name in names), width=96,
            initial_indent=" " * 12, subsequent_indent=" " * 12,
            break_long_words=False, break_on_hyphens=False,
        ), sep="\n")
        print("        )),")
    print("    )\n    for name in names\n}")


if __name__ == "__main__":
    main()
