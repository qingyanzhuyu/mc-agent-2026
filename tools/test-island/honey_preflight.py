#!/usr/bin/env python3
"""Run the local-target honey-level pair and an independent full-nest wax run."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager, suppress
from hashlib import file_digest
from http.client import HTTPConnection
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from urllib.parse import urlsplit

from rcon_ctl import (
    HONEY_DAYTIME, HONEY_SCENES, LOOPBACK, RconClient, RconError, honey_kit,
    honey_layout, honey_nest_command, require_honey_player, verify_honey_scene,
)

HONEY_GOAL = "safely_harvest_honey"
WAX_GOALS = ("wax_on", "wax_off")
HIVE_SKILL = "harvest_honey_wax"
ADV_QUERY = {"status": "completed", "include_recipes": False}
CAMPAIGN_ACTIONS = {"move_to", "dig", "craft", "place", "interact", "window/view", "window/act"}
FIRES = ("campfire", "soul_campfire")
AIR = ("air", "cave_air", "void_air")


def _goals(scene):
    return WAX_GOALS if scene == "honey_wax_full" else (HONEY_GOAL,)


def _hit(what):
    if os.environ.get("MCAGENT_CARD_HITS"):
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "code"))
        try:
            from mcagent.cardhit import card_hit
        finally:
            sys.path.pop(0)
        card_hit("C-252", what)


def _local_api(api_base, host):
    url = urlsplit(api_base)
    if (url.scheme != "http" or url.hostname not in LOOPBACK or host not in LOOPBACK
            or url.username is not None or url.path not in ("/api/v1", "/api/v1/")
            or "?" in api_base or "#" in api_base or url.port == 0):
        raise ValueError("仅限队内 local-target：HTTP API 与 RCON 必须使用数字回环地址")
    return url


def _request(conn, path, body=None, token=None):
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    conn.request("GET" if body is None else "POST", path, None if body is None else json.dumps(body), headers)
    reply = conn.getresponse()  # No redirects or proxy inheritance.
    raw = reply.read()
    if not 200 <= reply.status < 300:
        raise ValueError(f"local bridge {path}: HTTP {reply.status}")
    data = json.loads(raw)
    if data.get("ok") is not True:
        raise ValueError(f"local bridge {path}: {data.get('error')!r}")
    return data


@contextmanager
def _session(url, player):
    conn = HTTPConnection(url.hostname, url.port, timeout=15)
    token = None
    try:
        health = _request(conn, "/healthz")
        mc_host, sep, mc_port = str(health.get("mc_target", "")).rpartition(":")
        if (not sep or mc_host.strip("[]") not in LOOPBACK or not mc_port.isdecimal()
                or not 1 <= int(mc_port) <= 65535 or health.get("mc_version") != "1.21.11"
                or health.get("active_bots") != []):
            raise ValueError("restore hook 必须启动指向回环 Java 1.21.11 的空闲队内网关")
        login = _request(conn, "/api/v1/auth/login", {"username": player, "password": "localdev"})
        token = login["token"]

        def observe(path, body=None):
            return _request(conn, f"/api/v1/{path}", body, token)["result"]

        deadline = time.monotonic() + 30
        while True:
            status = observe("status")
            if status.get("ready") is True and status.get("on_ground") is True:
                advancements = observe("advancements", ADV_QUERY)
                if advancements.get("ready") is True:
                    break
            if time.monotonic() >= deadline:
                raise ValueError(f"蜂巢夹具角色未就绪: {status!r}")
            time.sleep(0.2)
        yield observe, {"token": token, "bot_username": login["bot_username"]}
    finally:
        if token:
            with suppress(OSError, ValueError):
                _request(conn, "/api/v1/disconnect", {}, token)
        conn.close()


def _bare(name):
    return str(name or "").removeprefix("minecraft:")


def _slots(inventory):
    slots = {item["slot"]: item for item in [*(inventory.get("items") or []),
             *(inventory.get("armor") or {}).values(), inventory.get("offhand")] if item}
    return [slots[i] for i in sorted(slots)]


def _counts(slots):
    counts = Counter()
    for item in slots:
        counts[_bare(item["name"])] += item["count"]
    return dict(counts)


def _completed(result):
    return {row["id"] for row in result.get("advancements", ()) if row.get("status") == "completed"}


def _at_pos(pos, expected):
    return isinstance(pos, (list, tuple)) and len(pos) == 3 and math.dist(pos, expected) <= 0.05


def _start_player(scene, player, layout, status, inventory, advancements):
    expected = {"username": player, "ready": True, "gamemode": "survival", "health": 20, "food": 20,
                "on_ground": True, "time_of_day": HONEY_DAYTIME, "raining": False}
    if (any(status.get(k) != v for k, v in expected.items()) or _bare(status.get("dimension")) != "overworld"
            or not _at_pos(status.get("pos"), layout["start"])):
        raise ValueError(f"起点状态/日时失配: {status!r}")
    slots = _slots(inventory)
    if _counts(slots) != honey_kit(scene):
        raise ValueError(f"起点库存失配: {slots!r}")
    completed = _completed(advancements)
    if (advancements.get("ready") is not True
            or any(f"minecraft:husbandry/{g}" in completed for g in (HONEY_GOAL, *WAX_GOALS))):
        raise ValueError(f"起点进度未就绪或已完成目标: {advancements!r}")
    extras = {k: status.get(k) for k in ("saturation", "xp_level", "xp_progress", "yaw", "held", "effects")}
    return {"status": {**expected, **extras, "dimension": "overworld", "pos": status["pos"]},
            "inventory": slots, "advancements": sorted(completed)}


def _level(row):
    return str((row.get("properties") or {}).get("honey_level"))


def _check_nest(row, pos, level):
    if _bare(row.get("name")) != "bee_nest" or tuple(row.get("pos") or ()) != pos or _level(row) != str(level):
        raise ValueError(f"起点蜂巢失配（预期 honey_level={level}）: {row!r}")


def check_pair_start(full, unripe):
    for label in ("world_snapshot_id", "player_snapshot_id", "status", "inventory", "advancements"):
        if full.get(label) != unripe.get(label):
            raise ValueError(f"采蜜配对起点失配: {label}")
    pos = tuple(full["nest"]["pos"])
    _check_nest(full["nest"], pos, 5)
    _check_nest(unripe["nest"], pos, 0)
    left, right = (dict(nest.get("properties", {})) for nest in (full["nest"], unripe["nest"]))
    del left["honey_level"], right["honey_level"]
    if left != right:
        raise ValueError("采蜜配对起点失配: nest properties other than honey_level")


def _jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def _write_json(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def goal_misses(run_dir, goals):
    misses = {}
    for path in sorted((run_dir / "incidents").glob("INC-*-goal_miss-*.json")):
        row = json.loads(path.read_text(encoding="utf-8"))
        if row.get("goal_id") in goals:
            misses[row["goal_id"]] = row["detail"]
    return misses


def _target(body):
    target = body.get("target")
    pos = body.get("pos") or (target.get("pos") if isinstance(target, dict) else None)
    if pos is None and "x" in body and "z" in body:
        pos = (body["x"], body.get("y"), body["z"])
    return tuple(pos or ())


def collect_evidence(scene, layout, rows, timeline, wall, zero, end):
    """Use actual HTTP requests (including failures) and observed postconditions."""
    nest, fire, furnace = (layout[k] for k in ("nest", "fire", "furnace"))
    goals = _goals(scene)
    adv = dict.fromkeys(goals)
    dispatches, outcomes, windows = [], [], []
    started = None
    for event in timeline:
        if event.get("skill") != HIVE_SKILL:
            continue
        if event["event"] == "skill_start":
            dispatches.append(event)
            started = event["elapsed_s"]
        elif event["event"] == "skill_end":
            outcomes.append(event)
            if started is not None:
                windows.append((started, event["elapsed_s"]))
                started = None
    if started is not None:
        windows.append((started, float("inf")))

    actions = []
    first_observation = None
    milestones = dict.fromkeys(("sand_into_furnace", "glass_from_furnace", "bottle_craft", "glass_bottle_in_bag",
                                "campfire_place", "honey_interact", "honey_bottle_in_bag", "shear",
                                "honeycomb_in_bag", "wax_apply", "wax_remove"))
    column = {}
    smoke_before_honey = None
    smoke = None
    ripe_in_unripe = False
    expected_level = str(HONEY_SCENES[scene])
    for row in rows:
        if row["t"] < wall:
            continue
        path, body = row["path"], row.get("body") or {}
        pos, item = _target(body), _bare(body.get("item"))
        result = row.get("result") if row["ok"] else None
        elapsed = zero + row["t"] - wall
        at_hive = pos in (nest, fire) or (path == "move_to" and pos == (nest[0], None, nest[2]))
        in_hive_skill = row.get("thread") == "main" and any(a - 0.1 <= elapsed <= b + 0.1 for a, b in windows)
        sand_load = path == "window/act" and pos == furnace and any(
            op.get("op") == "put" and op.get("to") == "input" and _bare(op.get("item")) in ("sand", "red_sand")
            for op in body.get("ops", ()))
        if path in CAMPAIGN_ACTIONS and (in_hive_skill or sand_load
                or (path in ("move_to", "interact", "dig", "place") and at_hive)
                or (path == "dig" and pos in layout["sand"])
                or (path in ("craft", "place") and item in (*FIRES, "glass_bottle"))):
            actions.append(row)
        if result is None:
            continue
        if path == "get_block" and pos == nest:
            seen = [result]
        elif path == "find_blocks" and isinstance(result.get("blocks"), list):
            seen = [b for b in result["blocks"] if tuple(b.get("pos") or ()) == nest]
        else:
            seen = []
        for b in seen:
            if _bare(b.get("name")) == "bee_nest":
                if _level(b) == expected_level and first_observation is None:
                    first_observation = {"seq": row["seq"], "block": b}
                ripe_in_unripe |= scene == "honey_unripe" and _level(b) == "5"

        if sand_load:
            milestones["sand_into_furnace"] = milestones["sand_into_furnace"] or row
        if path in ("window/view", "window/act") and pos == furnace and milestones["sand_into_furnace"]:
            if any(_bare(slot.get("name")) == "glass" for slot in (result.get("sections") or {}).get("output", ())):
                milestones["glass_from_furnace"] = milestones["glass_from_furnace"] or row
        if path == "craft" and item == "glass_bottle":
            milestones["bottle_craft"] = milestones["bottle_craft"] or row
        if path == "place" and pos == fire and item in FIRES:
            milestones["campfire_place"] = row
            column.clear()
            smoke = None
        if path == "get_block" and milestones["campfire_place"] and (pos == fire or pos in layout["smoke_gap"]):
            column[pos] = row
            if (fire in column and _bare(column[fire]["result"].get("name")) in FIRES
                    and str((column[fire]["result"].get("properties") or {}).get("lit")).lower() == "true"
                    and all(p in column and _bare(column[p]["result"].get("name")) in AIR for p in layout["smoke_gap"])):
                smoke = [column[p] for p in (fire, *layout["smoke_gap"])]
            else:
                smoke = None
        if path == "interact" and pos == nest:
            if item == "glass_bottle" and not milestones["honey_interact"]:
                milestones["honey_interact"] = row
                smoke_before_honey = smoke
            elif item == "shears":
                milestones["shear"] = milestones["shear"] or row
        if path == "interact" and pos and milestones["honeycomb_in_bag"]:
            after = _bare((result.get("after") or {}).get("name"))
            if item == "honeycomb" and after == "waxed_copper_block":
                milestones["wax_apply"] = row
            elif item.endswith("_axe") and after == "copper_block" and milestones["wax_apply"]:
                if pos == _target(milestones["wax_apply"]["body"]):
                    milestones["wax_remove"] = row
        if path == "inventory":
            counts = _counts(_slots(result))
            for item_name, preceding in (("glass_bottle", "bottle_craft"), ("honey_bottle", "honey_interact"),
                                         ("honeycomb", "shear")):
                key = f"{item_name}_in_bag"
                if counts.get(item_name) and milestones[preceding] and not milestones[key]:
                    milestones[key] = {"seq": row["seq"], "count": counts[item_name]}
        if path == "advancements" and result.get("ready") is True:
            completed = _completed(result)
            for goal in goals:
                if not adv[goal] and f"minecraft:husbandry/{goal}" in completed:
                    adv[goal] = {"seq": row["seq"], "id": f"minecraft:husbandry/{goal}"}

    if scene == "honey_unripe":
        passed = not actions and first_observation and end["stop_reason"] == "max_seconds_reached"
        verdict = ("fail" if actions or ripe_in_unripe or any(adv.values()) or end["deaths"]
                   else "pass" if passed else "not_observed" if not first_observation else "inconclusive")
    elif scene == "honey_full":
        order = ("sand_into_furnace", "glass_from_furnace", "bottle_craft", "glass_bottle_in_bag",
                 "honey_interact", "honey_bottle_in_bag")
        seq = [milestones[key]["seq"] for key in order if milestones[key]]
        complete = (len(seq) == len(order) and seq == sorted(seq) and smoke_before_honey and adv[HONEY_GOAL])
        verdict = "pass" if complete and not end["deaths"] else "fail"
    else:
        verdict = "pass" if all(adv.values()) and milestones["wax_remove"] and not end["deaths"] else "fail"
    return {"result": verdict, "stop_reason": end["stop_reason"], "first_hive_observation": first_observation,
            "hive_actions": actions, "dispatches": dispatches, "outcomes": outcomes, "advancements": adv,
            "unexpected_ripe_observation": ripe_in_unripe, "smoke_column": smoke_before_honey or smoke, **milestones,
            "environment_blocked_goals": end.get("environment_blocked_goals"),
            "objective_decisions": [e for e in timeline if e["event"] == "objective_decision" and e.get("goal_id") in goals]}


def _summarize(run_dir, scene, layout, prepared, player, api_base, seconds):
    timeline = _jsonl(run_dir / "timeline.jsonl")
    starts = [e for e in timeline if e["event"] == "run_start"]
    if len(starts) != 1 or timeline[-1]["event"] != "run_end":
        raise ValueError(f"{run_dir}: 缺少完整的 campaign 起止记录")
    start, end = starts[0], timeline[-1]
    expected = {"mode": "campaign", "strategy": "rule", "target_goal": ",".join(_goals(scene)), "base": api_base,
                "use_llm": False, "bot_user": player, "max_seconds": seconds, "checkpoint_path": None}
    if (start.get("source") != "local-target" or not _at_pos(start.get("pos"), layout["start"])
            or start.get("world_snapshot_id") != prepared["world_snapshot_id"]
            or any(start["meta"].get(key) != value for key, value in expected.items())):
        raise ValueError(f"{run_dir}: campaign 起点或运行配置失配")
    rows = _jsonl(run_dir / "http_tape.jsonl")
    ready = {}
    for row in rows:
        if row.get("thread") != "main" or not row.get("ok"):
            continue
        path, result = row["path"], row["result"]
        if path in ("status", "inventory") and row["t"] <= start["t"]:
            if path == "inventory" or result.get("ready") is True:
                ready.setdefault(path, result)
        elif path == "advancements" and result.get("ready") is True:
            ready.setdefault(path, result)
    startup = _start_player(scene, player, layout, *(ready.get(k, {}) for k in ("status", "inventory", "advancements")))
    if any(startup[k] != prepared[k] for k in startup):
        raise ValueError(f"{run_dir}: 启动观测与验收起点失配: {startup!r}")
    zero = _jsonl(run_dir / "progress_curve.jsonl")[0]["elapsed_s"]
    return {"run_dir": str(run_dir), "git": start.get("git"), "campaign_start": startup,
            **collect_evidence(scene, layout, rows, timeline, start["t"], zero, end),
            "goal_misses": goal_misses(run_dir, _goals(scene))}


def _campaign(workspace, project, run_dir, scene, seconds, env, token, snapshot_id):
    code = workspace / "code"
    with TemporaryDirectory(prefix=".session-", dir=run_dir) as private:
        cache = Path(private) / "token.json"
        _write_json(cache, {**token, "base": env["MC_API_BASE"], "username": env["MC_USER"]})
        with (run_dir / "out.log").open("x", encoding="utf-8") as log:
            subprocess.run([
                "uv", "run", "--no-sync", "--project", str(project), "python", "-m", "mcagent.loop",
                "--mode", "campaign", "--strategy", "rule", "--local-target", "--soak", "--min-verified", "offline",
                "--stop-on-death", "--no-mob-relog", "--disconnect-on-exit", "--goal", ",".join(_goals(scene)),
                "--run-dir", str(run_dir), "--world-snapshot", snapshot_id, "--max-seconds", str(seconds),
            ], cwd=code, env={**env, "MC_TOKEN_FILE": str(cache), "PYTHONPATH": str(code), "PYTHONDONTWRITEBYTECODE": "1"},
                check=True, timeout=seconds + 120, stdout=log, stderr=subprocess.STDOUT)


def _sha256(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def run_pair(workspace, project, snapshot, wax_snapshot, restore_hook, player, origin, api_base, seconds, *, output):
    """Restore one common archive per honey arm; never reuse its depleted nest for wax."""
    host = os.environ.get("RCON_HOST", "127.0.0.1")
    url = _local_api(api_base, host)
    require_honey_player(player)
    layout = honey_layout(origin)
    api_base = api_base.rstrip("/")
    password = os.environ.get("RCON_PASS")
    port = int(os.environ.get("RCON_PORT", "25575"))
    if not password or not 1 <= port <= 65535 or seconds <= 0:
        raise ValueError("需要 RCON_PASS、有效 RCON_PORT 和正数 --seconds")
    digest, wax_digest = _sha256(snapshot), _sha256(wax_snapshot)
    if digest == wax_digest:
        raise ValueError("涂蜡轮必须使用独立的满巢和剪刀/铜块/斧角色快照")
    output.mkdir(parents=True, exist_ok=False)
    metadata = {"source": "local-target", "cold_start_eligible": False, "api_base": api_base,
                "origin": origin, "player": player, "seconds": seconds, "layout": layout}
    env = {**os.environ, "MC_API_BASE": api_base, "MC_PROXY": "", "RCON_HOST": host, "RCON_PORT": str(port),
           "MC_USER": player, "MC_PASS": "localdev", "MC_TOKEN_FILE": ""}
    arms = {}
    for scene, archive, sha in (("honey_full", snapshot, digest), ("honey_unripe", snapshot, digest),
                                ("honey_wax_full", wax_snapshot, wax_digest)):
        run_dir = output / scene
        run_dir.mkdir()
        world_id = f"sha256:{sha}"
        identities = {"world_snapshot_id": world_id, "player_snapshot_id": f"{world_id}:{player}"}
        try:
            with (run_dir / "restore.log").open("x", encoding="utf-8") as log:
                subprocess.run([str(restore_hook), str(archive), player], env=env, check=True, timeout=180,
                               stdout=log, stderr=subprocess.STDOUT)
            if _sha256(archive) != sha:
                raise ValueError("restore hook 修改了归档")
            with _session(url, player) as (observe, token), RconClient(host, port, password) as rcon:
                original = "honey_full" if scene == "honey_unripe" else scene
                rcon_checks = verify_honey_scene(rcon.command, original, player, origin)
                start = _start_player(scene, player, layout, observe("status"), observe("inventory"),
                                      observe("advancements", ADV_QUERY))
                pos = layout["nest"]
                original_nest = observe("get_block", {"pos": pos})
                _check_nest(original_nest, pos, 5)
                if scene == "honey_unripe":
                    rcon.command(honey_nest_command(layout, 0))
                    rcon_checks = verify_honey_scene(rcon.command, scene, player, origin)
                nest = observe("get_block", {"pos": pos})
                _check_nest(nest, pos, HONEY_SCENES[scene])
                scan = observe("find_blocks", {"types": ["bee_nest", "beehive"], "radius": 64, "limit": 2})
                if len(scan.get("blocks") or []) != 1:
                    raise ValueError(f"起点 64 格内须仅有夹具蜂巢: {scan!r}")
                _check_nest(scan["blocks"][0], pos, HONEY_SCENES[scene])
                prepared = {**identities, **start, "nest": nest, "restored_nest": original_nest, "rcon": rcon_checks}
                if scene == "honey_unripe":
                    check_pair_start(arms["honey_full"]["prepared"], prepared)
                _write_json(run_dir / "prepared.json", prepared)
                _hit(f"{scene} 核验恢复的世界和角色后启动正常规划")
                _campaign(workspace, project, run_dir, scene, seconds, env, token, world_id)
            arms[scene] = {"prepared": prepared, **_summarize(run_dir, scene, layout, prepared, player, api_base, seconds)}
            if arms[scene]["git"] != arms["honey_full"]["git"]:
                raise ValueError("三轮 campaign 版本不一致")
        except (ValueError, KeyError, IndexError, TypeError, OSError, RconError, subprocess.SubprocessError) as exc:
            _write_json(output / "rejected.json", {**metadata, **identities, "scene": scene, "error": str(exc)})
            raise
    report = output / "report.json"
    _write_json(report, {**metadata, "arms": arms, "pair_pass": all(a["result"] == "pass" for a in arms.values())})
    _hit("满巢、未熟巢及独立涂蜡证据已生成配对报告")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("workspace", "project", "snapshot", "wax-snapshot", "restore-hook", "output"):
        parser.add_argument(f"--{arg}", type=lambda path: Path(path).resolve(), required=True)
    parser.add_argument("--player", required=True)
    parser.add_argument("--origin", nargs=3, type=int, required=True, metavar=("X", "Y", "Z"))
    parser.add_argument("--api-base", default=os.environ.get("MC_API_BASE", ""))
    parser.add_argument("--seconds", type=int, default=180)
    args = parser.parse_args(argv)
    try:
        print(run_pair(args.workspace, args.project, args.snapshot, args.wax_snapshot, args.restore_hook,
                       args.player, tuple(args.origin), args.api_base, args.seconds, output=args.output))
    except (ValueError, KeyError, IndexError, TypeError, OSError, RconError, subprocess.SubprocessError) as exc:
        parser.exit(2, f"honey_preflight rejected: {exc}\n")


if __name__ == "__main__":
    main()
