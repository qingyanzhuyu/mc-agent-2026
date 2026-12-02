"""Read-only local target and C-262 iron_vein snapshot checks for C-270."""
from http.client import HTTPConnection, HTTPException
from ipaddress import ip_address
import json
import os
import re

from furnace_resume_evidence import bare, counts
from rcon_ctl import RconClient


_API_BASE = re.compile(r"http://(\[[0-9a-fA-F:]+\]|[0-9.]+):([0-9]{1,5})/api/v1")
_PLAYER = re.compile(r"[A-Za-z0-9_]{2,16}")
# C-262's scene generator is in bf3a0dc:tools/test-island/rcon_ctl.py.
_DAYTIME = 1000
_RULES = {
    "advance_time": "false", "advance_weather": "false", "spawn_mobs": "false", "spawn_patrols": "false",
    "spawn_wandering_traders": "false", "spawn_phantoms": "false", "block_drops": "true",
    "keep_inventory": "false", "limited_crafting": "false",
}
_KIT = {
    "stone_pickaxe": 2, "stone_sword": 1, "cobblestone": 3, "oak_log": 8, "oak_planks": 8, "stick": 4,
    "coal": 4, "furnace": 1, "crafting_table": 1, "cooked_beef": 8,
}
# The generator revokes progress before giving the kit. In vanilla 1.21.11,
# its crafting table, cobblestone, and stone pickaxes trigger these advancements.
_KIT_ADVANCEMENTS = {"minecraft:story/root", "minecraft:story/mine_stone", "minecraft:story/upgrade_tools"}


def _loopback(host):
    if not isinstance(host, str) or "%" in host:
        return False
    try:
        return ip_address(host).is_loopback
    except ValueError:
        return False


def _api_endpoint(api_base):
    match = _API_BASE.fullmatch(api_base)
    if match:
        host, port_text = match.groups()
        host, port = host.strip("[]"), int(port_text)
        if _loopback(host) and 1 <= port <= 65535:
            return host, port
    raise ValueError("HTTP /api/v1 必须显式指向数字回环，不得代理或转发")


def _require_rcon(host, port, password):
    if not _loopback(host):
        raise ValueError("RCON 必须指向数字回环")
    if type(port) is not int or not 1 <= port <= 65535 or not isinstance(password, str) or not password:
        raise ValueError("需要有效的 RCON_PORT / RCON_PASS")


def rcon_config(api_base):
    _api_endpoint(api_base)
    host = os.environ.get("RCON_HOST", "127.0.0.1")
    try:
        port = int(os.environ.get("RCON_PORT", "25575"))
    except ValueError as exc:
        raise ValueError("需要有效的 RCON_PORT") from exc
    password = os.environ.get("RCON_PASS", "")
    _require_rcon(host, port, password)
    return {"rcon_host": host, "rcon_port": port, "rcon_pass": password}


def _healthz(host, port):
    # A direct connection doesn't follow redirects or use environment proxies.
    conn = HTTPConnection(host, port, timeout=5)
    try:
        conn.request("GET", "/healthz")
        response = conn.getresponse()
        if response.status != 200:
            raise ValueError(f"本地桥 /healthz 拒绝请求: HTTP {response.status}")
        body = response.read(65537)
        if len(body) > 65536:
            raise ValueError("本地桥 /healthz 响应过大")
        return json.loads(body)
    except (HTTPException, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError("无效的本地桥 /healthz 响应") from exc
    finally:
        conn.close()


def check_target(args, player=None, workshop=None) -> str:
    """Require the idle bridge and vanilla server to agree on the expected online player."""
    host, port = _api_endpoint(args.api_base)
    _require_rcon(args.rcon_host, args.rcon_port, args.rcon_pass)
    if player is not None and not _PLAYER.fullmatch(player):
        raise ValueError("需要明确的 Minecraft 玩家名")
    if workshop is not None and (player is None or len(workshop) != 3 or any(type(n) is not int for n in workshop)):
        raise ValueError("工位核验需要在线角色与整数方块坐标")

    bridge = _healthz(host, port)
    if not isinstance(bridge, dict) or bridge.get("ok") is not True or bridge.get("mc_version") != "1.21.11":
        raise ValueError("需要 1.21.11 本地桥")
    target, bots = bridge.get("mc_target"), bridge.get("active_bots")
    # server.js formats IPv6 as ::1:<port>, without URL brackets.
    mc_host, _, mc_port = target.rpartition(":") if isinstance(target, str) else ("", "", "")
    if mc_host.startswith("[") and mc_host.endswith("]"):
        mc_host = mc_host[1:-1]
    if not (_loopback(mc_host) and re.fullmatch(r"[0-9]{1,5}", mc_port) and 1 <= int(mc_port) <= 65535):
        raise ValueError("桥的 Minecraft 后端必须指向数字回环")
    if not isinstance(bots, list):
        raise ValueError("本地桥未提供角色列表")
    active = []
    for bot in bots:
        if (not isinstance(bot, dict) or type(bot.get("ready")) is not bool
                or not isinstance(bot.get("username"), str) or not bot["username"]
                or "busy" not in bot or bot["busy"] is not None):
            raise ValueError("桥的角色数据无效或有正执行动作的角色")
        if bot["ready"]:
            active.append(bot["username"])
    # A disconnected account remains in the bridge's session table. Vanilla
    # list independently detects connected players even before the bridge marks them ready.
    expected = [] if player is None else [player]
    if active != expected:
        raise ValueError("桥在线角色与验收阶段不符")

    with RconClient(args.rcon_host, args.rcon_port, args.rcon_pass) as rcon:
        names = f" {player}" if player is not None else ""
        if not re.fullmatch(rf"There are {len(expected)} of a max of [0-9]+ players online:{names}",
                            rcon.command("list").strip()):
            raise ValueError("RCON 在线角色与验收阶段不符")
        if workshop is not None:
            pos = " ".join(map(str, workshop))
            reply = rcon.command(f"execute in minecraft:overworld if block {pos} minecraft:furnace[lit=false] "
                                 f"unless data block {pos} Items[0] run time query daytime").strip()
            if reply != f"The time is {_DAYTIME}":
                raise ValueError("C-262 工位不是未点燃的空炉，或日时不符")
            for rule, value in _RULES.items():
                reply = rcon.command(f"gamerule minecraft:{rule}").strip()
                if not reply.endswith(f" is currently set to: {value}"):
                    raise ValueError(f"C-262 游戏规则不符: {rule}")
    return target


def workshop_at(origin) -> list[int]:
    """Coordinates of the C-262 workshop furnace."""
    x, y, z = origin
    return [x + 5, y - 4, z - 2]


def _fixture_cells(origin):
    x, y, z = origin
    cells = {(x + dx, y + dy, z + dz): "iron_ore" for dx in range(2, 5) for dy in (-1, 0) for dz in (1, 2)}
    # Witness the landing, first/open-to-closed steps, workshop and exposed side ores.
    cells.update({
        (x, y - 2, z): "bedrock", (x + 1, y - 1, z): "air", (x + 1, y - 2, z): "stone",
        (x + 1, y, z + 1): "air", (x + 8, y - 8, z): "air", (x + 9, y - 9, z): "stone",
        (x + 19, y - 20, z): "bedrock", tuple(workshop_at(origin)): "furnace",
        (x + 6, y - 4, z - 1): "crafting_table", (x + 4, y - 3, z - 3): "gold_ore",
        (x + 1, y - 1, z - 1): "coal_ore", (x + 7, y - 7, z + 1): "copper_ore",
    })
    return cells


def verify_fixture(client, st, origin) -> dict:
    """Verify on-join fixture witnesses without opening a window or changing game state."""
    x, y, z = origin
    expected = {
        "pos": [x + 0.5, y, z + 0.5], "gamemode": "survival", "health": 20, "food": 20, "ready": True,
        "alive": True, "time_of_day": _DAYTIME, "raining": False, "thundering": False, "on_ground": True,
        # Vanilla -90°, 0° is +3π/2, 0 in Mineflayer, rounded by the bridge.
        "yaw": 4.7, "pitch": 0,
        "xp_level": 0, "xp_progress": 0, "effects": [],
    }
    if bare(st.get("dimension")) != "overworld" or any(st.get(k) != v for k, v in expected.items()):
        raise ValueError("C-262 初始玩家状态不符")
    inv = client.inventory()
    items = inv["items"]
    slots = [item["slot"] for item in items]
    if (any(type(slot) is not int or slot < 0 for slot in slots) or len(set(slots)) != len(slots)
            or counts(items) != _KIT or inv["offhand"] is not None or any(inv["armor"].values())):
        raise ValueError("C-262 初始背包或装备不符")
    for item in items:
        if bare(item["name"]) in ("stone_pickaxe", "stone_sword"):
            if (item["count"] != 1 or item.get("durability") != [131, 131]
                    or item.get("enchantments") or item.get("custom_name")):
                raise ValueError("C-262 石制工具的耐久或属性不符")

    cells = _fixture_cells(origin)
    blocks = client.get_blocks_batch(cells, use_cache=False)
    for pos, kind in cells.items():
        found = bare(blocks.get(pos, {}).get("name"))
        if found != kind:
            raise ValueError(f"C-262 iron_vein 夹具方块不符: {pos} {found or '未加载'} != {kind}")

    progress = client.advancements(status="completed", include_recipes=False)
    if progress.get("ready") is not True:
        raise ValueError("C-262 初始进度尚未就绪")
    advancements = progress["advancements"]
    completed = sorted(row["id"] for row in advancements if row.get("status") == "completed")
    if len(completed) != len(advancements) or completed != sorted(_KIT_ADVANCEMENTS):
        raise ValueError(f"C-262 初始非配方进度不符: {completed!r}")
    return {
        "status": {k: st[k] for k in (*expected, "dimension", "saturation")},
        "items": sorted(items, key=lambda item: item["slot"]), "held": inv["held"], "advancements": completed,
    }
