"""Fixtures and read-only witnesses for disposable Vanilla 1.21.11 shortage scenes."""
from dataclasses import dataclass
import os
from pathlib import Path
import re
import sys
import time


@dataclass(frozen=True)
class FoodScene:
    item: str | None = None
    food: int = 12
    supplies: tuple[tuple[str, int], ...] = ()
    reserve: int = 0
    source: tuple[str, ...] = ()

    def expected_kit(self):
        return {"stone_sword": 1, **dict(self.supplies)}


SCENES = {
    "food_carrot": FoodScene("carrot", reserve=8, source=("carrots",)),
    "food_kelp": FoodScene("dried_kelp", supplies=(("coal", 4),), reserve=8, source=("kelp", "kelp_plant")),
    "food_empty_surface": FoodScene(),
    "food_empty_mine": FoodScene(),
    "food_pantry_bread": FoodScene("bread", supplies=(("wheat", 3),)),
    "food_pantry_stew": FoodScene("mushroom_stew", supplies=(("red_mushroom", 1), ("brown_mushroom", 1), ("bowl", 1))),
    "food_rotten_flesh": FoodScene("rotten_flesh", food=8, supplies=(("rotten_flesh", 1),)),
    "food_leaves": FoodScene("apple", source=("oak_leaves",)),
}
DAYTIME = 1000
LOCAL_ADDRESSES = ("127.0.0.1", "::1")
RULES = {"advance_time": "false", "advance_weather": "false", "spawn_mobs": "false", "random_tick_speed": "0"}
_OW = "execute in minecraft:overworld"


def xyz(pos):
    return " ".join(map(str, pos))


def validate_site(player, origin):
    if not re.fullmatch(r"[A-Za-z0-9_]{2,16}", player):
        raise ValueError("explicit Minecraft player name required; selectors are not allowed")
    if len(origin) != 3 or not 64 <= origin[1] <= 310:
        raise ValueError("origin must be x,y,z with surface Y in 64..310")


def start_pos(scene, origin):
    x, y, z = origin
    return x + 0.5, y - 8 if scene == "food_empty_mine" else y, z + 0.5


def station_pos(scene, origin):
    x, y, z = origin
    if scene == "food_kelp":
        return x + 2, y, z
    if scene == "food_pantry_bread":
        return x - 2, y, z
    return None


def special_blocks(scene, origin):
    x, y, z = origin
    if scene == "food_carrot":
        for dx in (-1, 1):
            for dz in (-1, 0, 1):
                yield (x + dx, y - 1, z + dz), "farmland[moisture=7]"
                yield (x + dx, y, z + dz), "carrots[age=7]"
    elif scene == "food_kelp":
        # One-cell-deep troughs, with an uninterrupted dry lane between them.
        for dx in (-1, 1):
            for dz in range(-3, 4):
                yield (x + dx, y - 1, z + dz), "kelp[age=25]"
        yield station_pos(scene, origin), "furnace[lit=false]"
    elif scene == "food_pantry_bread":
        yield station_pos(scene, origin), "crafting_table"
    elif scene == "food_leaves":
        for dx in (1, 2, 3):
            for dz in (-1, 0, 1):
                yield (x + dx, y + 1, z + dz), "oak_leaves[persistent=true]"


def scene_commands(scene, player, origin, base_reset):
    validate_site(player, origin)
    x, y, z = origin
    start = start_pos(scene, origin)
    cmds = ["tick unfreeze", "tick rate 20", "difficulty normal",
            *(f"gamerule minecraft:{rule} {value}" for rule, value in RULES.items()),
            f"{_OW} run time set {DAYTIME}", f"{_OW} run weather clear", f"gamemode spectator {player}",
            f"{_OW} run tp {player} {xyz(start)} -90 0",
            f"{_OW} run fill {x-24} {y-2} {z-24} {x+24} {y-1} {z+24} minecraft:stone",
            f"{_OW} run fill {x-24} {y} {z-24} {x+24} {y+5} {z+24} minecraft:air"]
    if scene == "food_empty_mine":
        low = y - 8
        cmds.extend([f"{_OW} run fill {x-3} {low-1} {z-3} {x+3} {low+2} {z+3} minecraft:stone",
                     f"{_OW} run fill {x-2} {low} {z-1} {x+2} {low+1} {z+1} minecraft:air"])
    for pos, block in special_blocks(scene, origin):
        if block.startswith("kelp["):
            cmds.append(f"{_OW} run setblock {xyz(pos)} minecraft:water")
        cmds.append(f"{_OW} run setblock {xyz(pos)} minecraft:{block}")
    return [*cmds, f"{_OW} positioned {xyz(start)} run kill @e[type=!minecraft:player,distance=..64]",
            *base_reset, f"xp set {player} 0 points", f"advancement revoke {player} everything",
            f"{_OW} run spawnpoint {player} {x} {start[1]} {z} -90",
            f"effect give {player} minecraft:instant_health 1 10 true",
            f"effect give {player} minecraft:saturation 1 19 true",
            *(f"item replace entity {player} inventory.{i} with minecraft:{item} {count}"
              for i, (item, count) in enumerate(SCENES[scene].expected_kit().items()))]


def require_only_player(command, player):
    reply = command(f"execute if entity @a[name={player}] unless entity @a[name=!{player}] run time query daytime")
    if not re.fullmatch(r"The time is \d+", reply.strip()):
        raise ValueError(f"only dedicated player {player} may be online during fixture preparation")


def calibrate_food(command, player, target):
    # Vanilla /data is read-only for players. Exhaust food slowly enough to clear Hunger before the next decrement.
    time.sleep(1.1)  # preparation Saturation must expire first
    command(f"effect give {player} minecraft:hunger 45 9 true")
    try:
        end = time.monotonic() + 44
        while time.monotonic() < end:
            reply = command(f"data get entity {player} foodLevel").strip()
            match = re.fullmatch(r".+ has the following entity data: (\d+)", reply)
            if match is None or int(match[1]) < target:
                raise ValueError(f"cannot calibrate hunger to {target}: {reply!r}")
            if int(match[1]) == target:
                return
            time.sleep(0.1)
        raise ValueError(f"hunger did not reach {target}")
    finally:
        command(f"effect clear {player} minecraft:hunger")


def witness_blocks(scene, origin):
    x, y, z = origin
    terrain = {(x + dx, y + dy, z + dz): "stone" if dy == -1 else "air"
               for dx in range(-2, 3) for dz in range(-3, 4) for dy in (-1, 0, 1)}
    if scene == "food_kelp":
        terrain.update({(x + dx, y - 2, z + dz): "stone" for dx in (-1, 1) for dz in range(-3, 4)})
    if scene == "food_empty_mine":
        terrain.update({(x + dx, y - 8 + dy, z + dz):
                        "air" if abs(dx) <= 2 and abs(dz) <= 1 and dy in (0, 1) else "stone"
                        for dx in range(-3, 4) for dz in range(-3, 4) for dy in (-1, 0, 1, 2)})
    terrain.update(special_blocks(scene, origin))
    return terrain


def verify_scene(command, scene, player, origin):
    """Verify actual restored terrain and player data, without mutating either."""
    validate_site(player, origin)
    start, spec = start_pos(scene, origin), SCENES[scene]
    require_only_player(command, player)
    if not command("tick query").strip().startswith("The game is running"):
        raise ValueError("fixture server is not ticking normally")
    for rule, expected in RULES.items():
        if not command(f"gamerule minecraft:{rule}").strip().endswith(f" is currently set to: {expected}"):
            raise ValueError(f"fixture gamerule {rule} must be {expected}")

    def require(label, conditions):
        value = command(f"{_OW} positioned {xyz(start)} {conditions} run time query daytime").strip()
        if value != f"The time is {DAYTIME}":
            raise ValueError(f"{scene}: {label} or fixed daytime mismatch: {value!r}")

    require("weather", 'if predicate {condition:"minecraft:weather_check",raining:false,thundering:false}')
    require("player", f"if entity @a[name={player},distance=..0.05,gamemode=survival,"
            f"nbt={{Health:20.0f,foodLevel:{spec.food},foodSaturationLevel:0.0f,OnGround:1b}}]"
            f" unless data entity {player} active_effects[0]")
    require("nearby mobs or drops", "unless entity @e[type=!minecraft:player,distance=..64]")
    kit = spec.expected_kit()
    require("inventory size", f"if data entity {player} Inventory[{len(kit)-1}] unless data entity {player} Inventory[{len(kit)}]")
    for i, (item, count) in enumerate(kit.items()):
        damage = ",damage=0" if item == "stone_sword" else ""
        require(item, f"if items entity {player} inventory.{i} minecraft:{item}[count={count}{damage}]")
    terrain = list(witness_blocks(scene, origin).items())
    for i in range(0, len(terrain), 16):
        batch = terrain[i:i + 16]
        require(f"terrain {batch[0][0]}..{batch[-1][0]}",
                " ".join(f"if block {xyz(pos)} minecraft:{block}" for pos, block in batch))
    if scene == "food_kelp":
        require("empty furnace", f"unless data block {xyz(station_pos(scene, origin))} Items[0]")
    return {"pos": list(start), "food": spec.food, "health": 20, "time_of_day": DAYTIME, "inventory": kit,
            "nearby_entities": 0, "terrain": [[list(pos), block] for pos, block in terrain]}


def mark_hit(what):
    if not os.environ.get("MCAGENT_CARD_HITS"):
        return
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "code"))
    try:
        from mcagent.cardhit import card_hit
    finally:
        sys.path.pop(0)
    card_hit("C-256", what)
