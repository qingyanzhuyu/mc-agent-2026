#!/usr/bin/env python3
"""自建测试服专用 RCON 场景搭建与快照恢复工具（物理隔离于 `code/mcagent/`）。

合规边界声明（AGENTS.md §2B）：
- 本脚本仅用于队内自建 `1.21.11` 测试服的赛前测试环境准备（裁切近似虚空岛、切换
  `keepInventory`、快速布置黑夜/残血/深坑测试场景、轮间清理与快照恢复）。
- `code/mcagent/` 严禁导入本文件；正式比赛服无 RCON 权限且严禁任何人工/OP 干预。
"""
from __future__ import annotations

import argparse
import os
import re
import socket
import struct
import subprocess
import sys
import time
from typing import Iterable

import food_forage_scene as food_forage

RCON_AUTH = 3
RCON_EXEC = 2
WOOL_SCENE = "day1_wool_bed"
NO_WOOL_SCENE = "day1_wool_bed_no_sheep"
WOOL_SCENES = (WOOL_SCENE, NO_WOOL_SCENE)
WOOL_DAYTIME = 8000
WOOL_FLOCK = ((7, 0), (8, 4), (10, -3))
WOOL_KIT = {
    "stone_sword": 1, "stone_pickaxe": 1, "oak_log": 8, "oak_planks": 12,
    "stick": 4, "cobblestone": 3, "cooked_beef": 8,
}
WOOL_PREREQS = ("minecraft:story/root", "minecraft:story/mine_stone", "minecraft:story/upgrade_tools")
WOOL_RULES = {
    "advance_weather": "false", "spawn_mobs": "false", "spawn_patrols": "false",
    "spawn_wandering_traders": "false", "spawn_phantoms": "false",
    "keep_inventory": "false", "block_drops": "true", "mob_drops": "true",
    "limited_crafting": "false", "players_sleeping_percentage": "100",
}
LOOPBACK = ("127.0.0.1", "::1")
OVERWORLD = "execute in minecraft:overworld"
_WHITE_ADULT = "Age:0,Color:0b,Sheared:0b"

HONEY_SCENES = {"honey_full": 5, "honey_unripe": 0, "honey_wax_full": 5}
HONEY_DAYTIME = 1000
HONEY_RULES = {"advance_time": "false", "advance_weather": "false", "spawn_mobs": "false", "block_drops": "true"}


def require_honey_player(player: str) -> None:
    if not re.fullmatch(r"[A-Za-z0-9_]{2,16}", player):
        raise ValueError("蜂巢夹具需要明确的 Minecraft 玩家名，不允许选择器")


def honey_layout(origin):
    x, y, z = origin
    if not -60 <= y <= 313:
        raise ValueError("蜂巢夹具 origin 的 Y 必须在 -60..313")
    return {
        "start": (x + 0.5, y, z + 0.5),
        "nest": (x + 5, y + 3, z),
        "fire": (x + 5, y, z),
        "smoke_gap": ((x + 5, y + 1, z), (x + 5, y + 2, z)),
        "table": (x - 2, y, z),
        "furnace": (x - 2, y, z - 2),
        "sand": tuple((x + dx, y, z + 2) for dx in range(3)),
    }


def honey_kit(scene):
    kit = {"oak_log": 8, "coal": 4, "bread": 8}
    if scene == "honey_wax_full":
        kit.update(shears=1, copper_block=1, iron_axe=1)
    return kit


def _xyz(pos):
    return " ".join(map(str, pos))


def honey_nest_command(layout, level):
    return (f"{OVERWORLD} run setblock {_xyz(layout['nest'])} "
            f"minecraft:bee_nest[facing=west,honey_level={level}]{{bees:[]}}")


def _honey_scene_commands(scene, player, origin, base_reset):
    require_honey_player(player)
    x, y, z = origin
    layout = honey_layout(origin)
    start = _xyz(layout["start"])
    return [
        *(f"gamerule minecraft:{rule} {value}" for rule, value in HONEY_RULES.items()),
        f"{OVERWORLD} run time set {HONEY_DAYTIME}",
        f"{OVERWORLD} run weather clear",
        f"{OVERWORLD} run fill {x-12} {y-4} {z-12} {x+12} {y-1} {z+12} minecraft:stone",
        f"{OVERWORLD} run fill {x-12} {y} {z-12} {x+12} {y+6} {z+12} minecraft:air",
        f"{OVERWORLD} positioned {start} run kill @e[type=!minecraft:player,distance=..64]",
        f"{OVERWORLD} positioned {start} run kill @e[type=minecraft:item,distance=..64]",
        honey_nest_command(layout, HONEY_SCENES[scene]),
        f"{OVERWORLD} run setblock {_xyz(layout['table'])} minecraft:crafting_table",
        f"{OVERWORLD} run setblock {_xyz(layout['furnace'])} minecraft:furnace",
        *(f"{OVERWORLD} run setblock {_xyz(pos)} minecraft:sand" for pos in layout["sand"]),
        f"{OVERWORLD} run tp {player} {start} -90 0",
        f"{OVERWORLD} run spawnpoint {player} {x} {y} {z}",
        *base_reset,
        f"xp set {player} 0 points",
        f"advancement revoke {player} everything",
        f"effect give {player} minecraft:instant_health 1 10 true",
        f"effect give {player} minecraft:saturation 1 10 true",
        *(f"give {player} minecraft:{item} {count}" for item, count in honey_kit(scene).items()),
    ]


class RconError(RuntimeError):
    pass


class RconClient:
    """零第三方依赖的 Minecraft RCON 二进制协议客户端（Python 标准库实现）。"""

    def __init__(self, host: str, port: int, password: str, timeout: float = 10.0):
        self.host = host
        self.port = port
        self.password = password
        self.timeout = timeout
        self._sock: socket.socket | None = None
        self._req_id = 0

    def __enter__(self) -> "RconClient":
        sock = socket.create_connection((self.host, self.port), timeout=self.timeout)
        sock.settimeout(self.timeout)
        self._sock = sock
        resp_id, _ = self._exchange(RCON_AUTH, self.password)
        if resp_id == -1:
            self.close()
            raise RconError("RCON 认证失败：请检查 rcon.password")
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            finally:
                self._sock = None

    def _recv_exact(self, n: int) -> bytes:
        assert self._sock is not None
        buf = bytearray()
        while len(buf) < n:
            chunk = self._sock.recv(n - len(buf))
            if not chunk:
                raise RconError("RCON 连接意外断开")
            buf.extend(chunk)
        return bytes(buf)

    def _exchange(self, pkt_type: int, body: str) -> tuple[int, str]:
        assert self._sock is not None
        self._req_id += 1
        req_id = self._req_id
        payload = body.encode("utf-8") + b"\x00\x00"
        header = struct.pack("<iii", 8 + len(payload), req_id, pkt_type)
        self._sock.sendall(header + payload)

        raw_len = self._recv_exact(4)
        (length,) = struct.unpack("<i", raw_len)
        rest = self._recv_exact(length)
        resp_id, _resp_type = struct.unpack("<ii", rest[:8])
        text = rest[8:-2].decode("utf-8", errors="replace")
        return resp_id, text

    def command(self, cmd: str) -> str:
        _, out = self._exchange(RCON_EXEC, cmd.lstrip("/"))
        return out


def wool_start_pos(origin: tuple[int, int, int]) -> tuple[float, int, float]:
    x, y, z = origin
    if not -59 <= y <= 312:
        raise ValueError("首夜夹具 origin 的 Y 必须在 -59..312")
    return x + 0.5, y, z + 0.5


def require_wool_player(player: str) -> None:
    if not re.fullmatch(r"[A-Za-z0-9_]{2,16}", player):
        raise ValueError("首夜夹具需要明确的 Minecraft 玩家名，不允许选择器")


def _wool_scene_commands(scene, player, origin, base_reset, *, stage):
    require_wool_player(player)
    x, y, z = wool_start_pos(origin)
    cx, _, cz = origin

    def fill(x1, y1, z1, x2, y2, z2, block):
        return (f"{OVERWORLD} run fill {cx+x1} {y+y1} {cz+z1} "
                f"{cx+x2} {y+y2} {cz+z2} minecraft:{block}")

    cmds = [
        "gamerule minecraft:advance_time false",
        *(f"gamerule minecraft:{name} {value}" for name, value in WOOL_RULES.items()),
        f"{OVERWORLD} run weather clear",
        f"gamemode spectator {player}",
        fill(-20, -5, -20, 20, -2, 20, "stone"),
        fill(-20, -1, -20, 20, -1, 20, "grass_block"),
        fill(-20, 0, -20, 20, 7, 20, "air"),
        fill(-20, 0, -20, -20, 1, 20, "bedrock"),
        fill(20, 0, -20, 20, 1, 20, "bedrock"),
        fill(-19, 0, -20, 19, 1, -20, "bedrock"),
        fill(-19, 0, 20, 19, 1, 20, "bedrock"),
        fill(-9, 0, -2, -8, 1, 2, "iron_ore"),
        fill(-9, 0, 4, -8, 1, 7, "coal_ore"),
        f"{OVERWORLD} run setblock {cx-4} {y} {cz+4} minecraft:crafting_table",
        f"{OVERWORLD} run setblock {cx-5} {y} {cz+4} minecraft:furnace",
        f"{OVERWORLD} positioned {x} {y} {z} run kill @e[type=!player,distance=..64]",
        f"{OVERWORLD} positioned {x} {y} {z} run kill @e[type=item,distance=..64]",
        f"{OVERWORLD} run tp {player} {x} {y} {z} -90 0",
        f"{OVERWORLD} run spawnpoint {player} {cx} {y} {cz}",
        *base_reset,
        f"xp set {player} 0 points",
        f"advancement revoke {player} everything",
        f"effect give {player} minecraft:instant_health 1 10 true",
        f"effect give {player} minecraft:saturation 1 10 true",
        *(f"give {player} minecraft:{item} {count}" for item, count in WOOL_KIT.items()),
        *(f"advancement grant {player} only {adv}" for adv in WOOL_PREREQS),
    ]
    if scene == WOOL_SCENE:
        nbt = _WHITE_ADULT + (",NoAI:1b" if stage else "")
        cmds.extend(f"{OVERWORLD} run summon minecraft:sheep {x+dx} {y} {z+dz} {{{nbt}}}"
                    for dx, dz in WOOL_FLOCK)
    cmds.append(f"{OVERWORLD} run time set {WOOL_DAYTIME}")
    if not stage:
        cmds.append("gamerule minecraft:advance_time true")
    return cmds


def wool_time(command, kind):
    reply = command(f"{OVERWORLD} run time query {kind}").strip()
    match = re.fullmatch(r"The time is (\d+)", reply)
    if not match:
        raise RconError(f"首夜夹具 time query {kind}: {reply!r}")
    return int(match[1])


def verify_wool_exclusive(command, player):
    reply = command(f"execute unless entity @a[name=!{player}] if entity @a[name={player}]").strip()
    if reply != "Test passed, count: 1":
        raise RconError(f"首夜夹具需要唯一在线角色 {player}：{reply!r}")


def verify_wool_archive(command, scene, player, origin):
    """Read-only staging checks; the bridge does not expose sheep age, color or shearing."""
    verify_wool_exclusive(command, player)
    if wool_time(command, "daytime") != WOOL_DAYTIME or wool_time(command, "day") != 0:
        raise RconError("首夜归档须冻结在第 0 日 8000 tick")
    for name, value in {**WOOL_RULES, "advance_time": "false"}.items():
        reply = command(f"gamerule minecraft:{name}").strip()
        if not reply.endswith(f" is currently set to: {value}"):
            raise RconError(f"首夜夹具规则不符 {name}={value}：{reply!r}")

    cx, y, cz = origin
    x, _, z = wool_start_pos(origin)
    at_start = f"{OVERWORLD} positioned {x} {y} {z}"
    checks = [
        "unless entity @e[type=!player,type=!sheep,distance=..64]",
        f"if block {cx} {y-1} {cz} minecraft:grass_block",
        f"if block {cx} {y} {cz} minecraft:air",
        f"if block {cx} {y+1} {cz} minecraft:air",
        f"if block {cx-8} {y} {cz} minecraft:iron_ore",
        f"if block {cx-4} {y} {cz+4} minecraft:crafting_table",
        f"if block {cx-5} {y} {cz+4} minecraft:furnace",
    ]
    if scene == NO_WOOL_SCENE:
        checks.append("unless entity @e[type=sheep]")
    for condition in checks:
        reply = command(f"{at_start} {condition} run time query daytime").strip()
        if reply != f"The time is {WOOL_DAYTIME}":
            raise RconError(f"首夜夹具不符 {condition}：{reply!r}")
    if scene == WOOL_SCENE:
        for condition in ("if entity @e[type=sheep]",
                          f"if entity @e[type=sheep,nbt={{{_WHITE_ADULT},NoAI:1b}},distance=6..12]"):
            reply = command(f"{at_start} {condition}").strip()
            if reply != f"Test passed, count: {len(WOOL_FLOCK)}":
                raise RconError(f"首夜夹具羊群不符：{reply!r}")


def release_wool_archive(command, scene):
    if scene == WOOL_SCENE:
        command(f"{OVERWORLD} as @e[type=sheep] run data merge entity @s {{NoAI:0b}}")
        reply = command(f"{OVERWORLD} if entity @e[type=sheep,nbt={{NoAI:1b}}]").strip()
        if reply != "Test failed":
            raise RconError(f"未解除羊群暂存：{reply!r}")
    reply = command("gamerule minecraft:advance_time true").strip()
    if not reply.endswith(" is now set to: true"):
        raise RconError(f"未启动首夜时钟：{reply!r}")



def verify_honey_scene(command, scene, player, origin):
    """Read-only checks on the actual restored server, not just the setup command list."""
    require_honey_player(player)
    layout = honey_layout(origin)
    nest = _xyz(layout["nest"])
    furnace = _xyz(layout["furnace"])
    start = _xyz(layout["start"])
    x, y, z = origin
    checks = {
        "player": f"if entity @a[name={player},distance=..0.05,gamemode=survival] unless entity @a[name=!{player}]",
        "nest": (f"if block {nest} minecraft:bee_nest[facing=west,honey_level={HONEY_SCENES[scene]}]"
                 f" unless data block {nest} bees[0] unless entity @e[type=minecraft:bee,distance=..64]"),
        "furnace": f"if block {furnace} minecraft:furnace[lit=false] unless data block {furnace} Items[0]",
        "crafting_table": f"if block {_xyz(layout['table'])} minecraft:crafting_table",
        "nearby_sand": " ".join(f"if block {_xyz(pos)} minecraft:sand" for pos in layout["sand"]),
        "smoke": " ".join(f"if block {_xyz(pos)} minecraft:air" for pos in (layout["fire"], *layout["smoke_gap"])),
    }
    for dz in (-1, 0, 1):
        checks[f"walkway_z{dz:+}"] = " ".join(
            f"if block {x+dx} {y+dy} {z+dz} minecraft:{'stone' if dy == -1 else 'air'}"
            for dx in range(7) for dy in (-1, 0, 1)
        )
    replies = {}
    for rule, value in HONEY_RULES.items():
        reply = command(f"gamerule minecraft:{rule}").strip()
        if not reply.endswith(f" is currently set to: {value}"):
            raise RconError(f"蜂巢夹具 gamerule {rule}: {reply!r}")
        replies[rule] = reply
    for name, check in checks.items():
        reply = command(f"{OVERWORLD} positioned {start} {check} run time query daytime").strip()
        if reply != f"The time is {HONEY_DAYTIME}":
            raise RconError(f"蜂巢夹具 {name}/日时: {reply!r}")
        replies[name] = reply
    return replies


def build_scene_commands(scene: str, player: str, cx: int = 0, cy: int = 70, cz: int = 0, *,
                         stage: bool = False) -> list[str]:
    """生成指定测试场景的 RCON 指令序列（纯函数，便于离线测试审查）。"""
    base_reset = [
        f"clear {player}",
        f"effect clear {player}",
        f"xp set {player} 0 levels",
        f"gamemode survival {player}",
    ]
    if scene in food_forage.SCENES:
        return food_forage.scene_commands(scene, player, (cx, cy, cz), base_reset)
    if scene in WOOL_SCENES:
        return _wool_scene_commands(scene, player, (cx, cy, cz), base_reset, stage=stage)
    if scene in HONEY_SCENES:
        return _honey_scene_commands(scene, player, (cx, cy, cz), base_reset)
    if scene == "empty_day":
        return [
            *base_reset,
            "time set day",
            "weather clear",
            f"tp {player} {cx} {cy} {cz}",
        ]
    if scene == "night_combat":
        return [
            *base_reset,
            "time set midnight",
            "weather clear",
            f"tp {player} {cx} {cy} {cz}",
            f"give {player} minecraft:stone_sword 1",
            f"give {player} minecraft:shield 1",
            f"give {player} minecraft:bread 8",
            f"summon minecraft:zombie {cx + 8} {cy} {cz}",
            f"summon minecraft:skeleton {cx - 10} {cy} {cz}",
        ]
    if scene == "low_hp_hunger":
        return [
            *base_reset,
            "time set day",
            f"tp {player} {cx} {cy} {cz}",
            f"give {player} minecraft:cooked_beef 4",
            f"damage {player} 10 minecraft:generic",
            f"effect give {player} minecraft:hunger 15 20 true",
        ]
    if scene == "stone_tier":
        return [
            *base_reset,
            "time set day",
            f"tp {player} {cx} {cy} {cz}",
            f"give {player} minecraft:wooden_pickaxe 1",
            f"give {player} minecraft:oak_log 4",
        ]
    raise ValueError(f"未知场景: {scene}")


def build_void_perimeter_commands(cx: int, cz: int, radius: int, ring_width: int = 16, y_min: int = -64, y_max: int = 128) -> list[str]:
    """在方形近似岛外围挖出一圈到底的虚空沟壑（分片 fill 防止单次超过 32768 方块上限）。"""
    cmds: list[str] = []
    r = radius
    w = ring_width
    strips = [
        (cx - r - w, cz - r - w, cx + r + w, cz - r - 1),  # 北侧虚空带
        (cx - r - w, cz + r + 1, cx + r + w, cz + r + w),  # 南侧虚空带
        (cx - r - w, cz - r, cx - r - 1, cz + r),          # 西侧虚空带
        (cx + r + 1, cz - r, cx + r + w, cz + r),          # 东侧虚空带
    ]
    step_xz = 16
    step_y = 32
    for x1, z1, x2, z2 in strips:
        for xs in range(x1, x2 + 1, step_xz):
            xe = min(x2, xs + step_xz - 1)
            for zs in range(z1, z2 + 1, step_xz):
                ze = min(z2, zs + step_xz - 1)
                for ys in range(y_min, y_max + 1, step_y):
                    ye = min(y_max, ys + step_y - 1)
                    cmds.append(f"fill {xs} {ys} {zs} {xe} {ye} {ze} minecraft:air")
    return cmds


def _exec_batch(rcon: RconClient, cmds: Iterable[str], dry: bool = False) -> None:
    for c in cmds:
        if dry:
            print(f"[dry-rcon] /{c}")
        else:
            out = rcon.command(c)
            print(f"/{c} -> {out or 'ok'}")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="自建测试服 RCON 虚空岛/场景/快照控制工具")
    p.add_argument("--host", default=os.environ.get("RCON_HOST", "127.0.0.1"))
    p.add_argument("--port", type=int, default=int(os.environ.get("RCON_PORT", "25575")))
    p.add_argument("--password", default=os.environ.get("RCON_PASS", ""))
    p.add_argument("--dry", action="store_true", help="只打印将发送的 RCON 指令，不连服务器")

    sub = p.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("gamerule", help="切换 keepInventory 等测试服规则")
    g.add_argument("--keep-inventory", choices=("true", "false"), required=True)

    s = sub.add_parser("scene", help="一键布置测试场景")
    s.add_argument("name", choices=("empty_day", "night_combat", "low_hp_hunger", "stone_tier",
                                    *WOOL_SCENES, *HONEY_SCENES, *food_forage.SCENES))
    s.add_argument("--player", required=True)
    s.add_argument("--origin", default="0,70,0", help="x,y,z 整数坐标")
    s.add_argument("--exclusive", action="store_true", help="确认独占队内靶场；配对夹具会覆写地形和世界规则")
    s.add_argument("--stage", action="store_true", help="首夜夹具归档专用：暂存羊群和 8000 tick 时钟")

    v = sub.add_parser("carve-void", help="在指定中心四周清出到底的虚空边界带")
    v.add_argument("--center", default="0,0", help="cx,cz")
    v.add_argument("--radius", type=int, default=40)
    v.add_argument("--ring-width", type=int, default=12)

    r = sub.add_parser("reset-episode", help="清理掉落物、重置玩家状态或触发外部世界快照脚本")
    r.add_argument("--player", required=True)
    r.add_argument("--origin", default="0,70,0")
    r.add_argument("--restore-hook", default="", help="可选：停服恢复世界快照的本地 shell 脚本路径")

    args = p.parse_args(sys.argv[1:] if argv is None else argv)

    wool_scene = args.cmd == "scene" and args.name in WOOL_SCENES  # card_hit: 无（仅靶场工具，无挂机 bot 改动）
    honey_scene = args.cmd == "scene" and args.name in HONEY_SCENES  # card_hit: 无（仅靶场工具，无挂机 bot 改动）
    shortage = args.cmd == "scene" and args.name in food_forage.SCENES  # card_hit: 无（仅靶场工具，无挂机 bot 改动）
    if args.cmd == "scene" and args.stage and not wool_scene:
        p.error("--stage 只适用于首夜夹具")
    if wool_scene and not args.dry and (not args.exclusive or args.host not in LOOPBACK):
        p.error("首夜夹具只允许在独占队内靶场布置，须传 --exclusive 并使用数字回环 RCON")
    if honey_scene and args.host not in LOOPBACK:
        p.error("蜂巢夹具仅限 local-target：RCON 必须使用数字回环地址")

    if args.cmd == "reset-episode" and args.restore_hook:
        snap_id = time.strftime("snap-%Y%m%d-%H%M%S")
        if args.dry:
            print(f"[dry-hook] {args.restore_hook} -> {snap_id}")
            return 0
        subprocess.run(args.restore_hook, shell=True, check=True)
        print(snap_id)
        return 0

    cmds: list[str] = []
    if args.cmd == "gamerule":
        cmds = [f"gamerule keepInventory {args.keep_inventory}"]
    elif args.cmd == "scene":
        try:
            cx, cy, cz = (int(x) for x in args.origin.split(","))
            cmds = build_scene_commands(args.name, args.player, cx, cy, cz, stage=args.stage)
        except ValueError as err:
            p.error(str(err))
    elif args.cmd == "carve-void":
        cx, cz = (int(x) for x in args.center.split(","))
        cmds = build_void_perimeter_commands(cx, cz, args.radius, args.ring_width)
    elif args.cmd == "reset-episode":
        cx, cy, cz = (int(x) for x in args.origin.split(","))
        cmds = [
            "kill @e[type=item]",
            "advancement revoke " + args.player + " everything",
            *build_scene_commands("empty_day", args.player, cx, cy, cz),
        ]

    if args.dry:
        preview = cmds if wool_scene or honey_scene or shortage else cmds[:20]
        for c in preview:
            print(f"[dry-rcon] /{c}")
        if shortage:
            print(f"[dry-rcon] calibrate and verify food={food_forage.SCENES[args.name].food}")
        elif len(preview) < len(cmds):
            print(f"... 共 {len(cmds)} 条分片指令")
        return 0

    if not args.password:
        print("缺少 RCON 密码（--password 或环境变量 RCON_PASS）", file=sys.stderr)
        return 2

    if shortage and args.host not in food_forage.LOCAL_ADDRESSES:
        p.error("shortage scenes require a numeric loopback RCON endpoint")
    with RconClient(args.host, args.port, args.password) as rcon:
        if wool_scene:
            verify_wool_exclusive(rcon.command, args.player)
        if shortage:
            food_forage.require_only_player(rcon.command, args.player)
        _exec_batch(rcon, cmds, dry=False)
        if shortage:
            food_forage.calibrate_food(rcon.command, args.player, food_forage.SCENES[args.name].food)
            food_forage.verify_scene(rcon.command, args.name, args.player, (cx, cy, cz))
            food_forage.mark_hit(f"布置并核验缺粮场景：{args.name}")
        if wool_scene and args.stage:
            verify_wool_archive(rcon.command, args.name, args.player, (cx, cy, cz))
    return 0


if __name__ == "__main__":
    sys.exit(main())
