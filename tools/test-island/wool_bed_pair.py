#!/usr/bin/env python3
"""Run one first-night A/B on an exclusive loopback fixture, outside cold-start soak."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
from http.client import HTTPConnection
import json
import math
from contextlib import contextmanager, suppress
import os
from pathlib import Path
import signal
import subprocess
import time
from urllib.parse import urlsplit

from rcon_ctl import (
    LOOPBACK, NO_WOOL_SCENE, WOOL_DAYTIME, WOOL_FLOCK, WOOL_KIT, WOOL_PREREQS, WOOL_SCENE, WOOL_SCENES,
    RconClient, RconError, release_wool_archive, require_wool_player, verify_wool_archive, wool_start_pos, wool_time,
)

SLEEP_ADV = "minecraft:adventure/sleep_in_bed"
_READY_TICK_LIMIT = 100  # Reject >5 s of startup drift at 20 TPS.
_PAIR_TICK_LIMIT = 40
_WATCHDOG_S = 1100  # Not a planner budget. Natural dawn is ~800 s at 20 TPS.
_ADV_QUERY = {"status": "completed", "include_recipes": False}
_IRON_SKILLS = {"mine_stone", "smelt_iron", "craft_iron_gear"}


def _hit(detail):
    if os.environ.get("MCAGENT_CARD_HITS"):
        from mcagent.cardhit import card_hit

        card_hit("C-241", detail)


def _local_api(api_base, rcon_host):
    url = urlsplit(api_base)
    if (url.scheme != "http" or url.hostname not in LOOPBACK or rcon_host not in LOOPBACK
            or url.username is not None or url.path.rstrip("/") != "/api/v1"
            or url.query or url.fragment or url.port == 0):
        raise ValueError("首夜配对仅限队内 local-target：HTTP API 和 RCON 必须使用数字回环地址")
    return url


def _jsonl(path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def _write_json(path, data):
    with path.open("x", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write("\n")


def _bare(name):
    return str(name or "").removeprefix("minecraft:")


def _inventory(result):
    slots = {}
    for item in [*(result.get("items") or []), *(result.get("armor") or {}).values(), result.get("offhand")]:
        if item:
            slots[item["slot"]] = item  # §3.2: the equipment views can repeat inventory slots.
    counts = Counter()
    for item in slots.values():
        counts[_bare(item["name"])] += item["count"]
    return dict(counts), sorted(slots.values(), key=lambda item: item["slot"])


def _completed(result):
    return {row["id"]: row for row in result.get("advancements", []) if row.get("status") == "completed"}


def _sheep(result):
    return [ent for ent in result.get("entities", []) if _bare(ent.get("name")) == "sheep"]


def _start_status(status, player, pos):
    expected = {"username": player, "ready": True, "gamemode": "survival", "health": 20, "food": 20,
                "on_ground": True, "raining": False, "thundering": False}
    if (any(status.get(k) != v for k, v in expected.items()) or _bare(status.get("dimension")) != "overworld"
            or not status.get("pos") or math.dist(status["pos"], pos) > 0.05):
        raise ValueError(f"wrong starting status: {status!r}")
    # Exclude transient packet timing and the day clock; validate the clock separately.
    return {**expected, "dimension": "overworld", "pos": list(pos),
            **{k: status.get(k) for k in ("saturation", "xp_level", "xp_progress", "yaw", "held", "effects")}}


def check_staged(scene, player, origin, status, inventory, advancements, entities):
    pos = wool_start_pos(origin)
    start = _start_status(status, player, pos)
    if status.get("time_of_day") != WOOL_DAYTIME:
        raise ValueError(f"wrong staged daytime: {status.get('time_of_day')!r}")
    counts, slots = _inventory(inventory)
    if counts != WOOL_KIT:
        raise ValueError(f"wrong staged inventory: {counts!r}")
    completed = sorted(_completed(advancements))
    if advancements.get("ready") is not True or completed != sorted(WOOL_PREREQS):
        raise ValueError(f"wrong staged advancements: {completed!r}")
    flock = _sheep(entities)
    expected = sorted((pos[0] + dx, pos[1], pos[2] + dz) for dx, dz in WOOL_FLOCK) if scene == WOOL_SCENE else []
    actual = sorted(tuple(ent["pos"]) for ent in flock)
    if len(entities["entities"]) != len(expected) or len(actual) != len(expected) or any(
        math.dist(want, got) > 0.05 for want, got in zip(expected, actual)
    ):
        raise ValueError(f"wrong staged flock: expected {expected!r}, observed {entities!r}")
    return {"status": start, "daytime": WOOL_DAYTIME, "inventory": slots, "advancements": completed,
            "flock_positions": [list(p) for p in expected], "sheep_color": "white" if expected else None}


def _request(conn, path, body=None, token=None):
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    conn.request("GET" if body is None else "POST", path, None if body is None else json.dumps(body), headers)
    reply = conn.getresponse()
    raw = reply.read()
    if not 200 <= reply.status < 300:  # http.client does not follow redirects or use proxies.
        raise ValueError(f"local bridge {path}: HTTP {reply.status}")
    data = json.loads(raw)
    if data.get("ok") is not True:
        raise ValueError(f"local bridge {path}: {data.get('error', {}).get('code', 'unknown')}")
    return data


@contextmanager
def _stage_from_bridge(url, scene, player, origin):
    conn = HTTPConnection(url.hostname, url.port, timeout=15)
    token = None
    try:
        health = _request(conn, "/healthz")
        if (str(health.get("mc_target", "")).rsplit(":", 1)[0] not in LOOPBACK
                or health.get("mc_version") != "1.21.11" or health.get("active_bots") != []):
            raise ValueError("restore hook must start a fresh local bridge targeting loopback Java 1.21.11")
        token = _request(conn, "/api/v1/auth/login", {"username": player, "password": "localdev"})["token"]
        deadline = time.monotonic() + 30
        while True:
            status = _request(conn, "/api/v1/status", token=token)["result"]
            if status.get("ready") is True and status.get("on_ground") is True:
                adv = _request(conn, "/api/v1/advancements", _ADV_QUERY, token)["result"]
                if adv.get("ready") is True:
                    break
            if time.monotonic() >= deadline:
                raise ValueError("staging bot did not become ready")
            time.sleep(0.2)
        inv = _request(conn, "/api/v1/inventory", token=token)["result"]
        ents = _request(conn, "/api/v1/get_entities", {"radius": 64}, token)["result"]
        yield check_staged(scene, player, origin, status, inv, adv, ents)
    finally:
        if token:
            # The campaign replaces this token; this only disconnects the staging session if still owned.
            with suppress(OSError, ValueError):
                _request(conn, "/api/v1/disconnect", {}, token)
        conn.close()


def _campaign(workspace, project, player, api_base, snapshot_id, run_dir, command):
    code = workspace / "code"
    env = {**os.environ, "MC_API_BASE": api_base, "MC_PROXY": "", "MC_USER": player, "MC_PASS": "localdev",
           "MC_TOKEN_FILE": "", "PYTHONPATH": str(code), "PYTHONDONTWRITEBYTECODE": "1"}
    args = ["uv", "run", "--no-sync", "--project", str(project), "python", "-m", "mcagent.loop",
            "--mode", "campaign", "--strategy", "rule", "--local-target", "--soak", "--user", player,
            "--disconnect-on-exit", "--world-snapshot", snapshot_id, "--run-dir", str(run_dir)]
    deadline = time.monotonic() + _WATCHDOG_S
    with (run_dir / "out.log").open("x", encoding="utf-8") as log:
        proc = subprocess.Popen(args, cwd=code, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            while (exit_code := proc.poll()) is None:
                day = wool_time(command, "day")
                if day == 1:
                    dawn = time.time()
                    os.killpg(proc.pid, signal.SIGINT)
                    if (exit_code := proc.wait(timeout=30)) not in (0, 130, -signal.SIGINT):
                        raise ValueError(f"campaign failed at dawn: exit {exit_code}; see {run_dir / 'out.log'}")
                    return dawn
                if day != 0 or time.monotonic() >= deadline:
                    raise ValueError(f"invalid day or first dawn not reached within {_WATCHDOG_S}s: day={day}")
                time.sleep(0.25)
            raise ValueError(f"campaign exited before dawn: exit {exit_code}; see {run_dir / 'out.log'}")
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()


def _timeline_evidence(rows, zero, cutoff):
    dedicated, returns, pickups, sleep, iron, wool_outcomes, shelter, hunt_steps = [], [], [], [], [], [], [], []
    active = None
    for raw in rows:
        elapsed = round(raw["elapsed_s"] - zero, 3)
        if elapsed > cutoff:
            break
        row = {**raw, "elapsed_s": elapsed}
        skill, event = row.get("skill"), row["event"]
        record, args = row.get("record") or {}, row.get("args") or {}
        reason = row.get("reason") or record.get("reason") or ""
        is_wool = skill == "gather_food" and args.get("for_wool") is True
        if event == "skill_start":
            if active and active[0] == "night_shelter":
                shelter.append((active[1], elapsed))
            active = (skill, elapsed, is_wool)
            if is_wool:
                dedicated.append(row)
            elif skill == "sleep_in_bed":
                sleep.append(row)
            elif skill in _IRON_SKILLS:
                iron.append(row)
            if "wool_mine_return" in reason or ("返表" in reason and ("羊" in reason or "睡床" in reason)):
                returns.append(row)
        elif event == "skill_end" and active and active[0] == skill:
            if skill == "night_shelter":
                shelter.append((active[1], elapsed))
            elif active[2] or skill == "sleep_in_bed":
                wool_outcomes.append(row)
            active = None
        elif event == "step":
            if skill == "gather_food" and row.get("op") == "wool_pickup":
                pickups.append(row)
            if skill == "gather_food" and row.get("op") == "move_to" and reason == "wool_mine_return":
                returns.append(row)
            if skill == "gather_food" and (row.get("op") == "wool_hunt_blocked"
                    or (row.get("op") in ("attack", "move_to")
                        and (str(record.get("mode", "")).startswith("wool_") or reason.startswith("wool_")))):
                hunt_steps.append(row)
    if active and active[0] == "night_shelter":
        shelter.append((active[1], cutoff))
    return {"dedicated_hunt": dedicated, "wool_returns": returns, "wool_pickup": pickups,
            "wool_hunt_steps": hunt_steps, "sleep_dispatches": sleep, "bed_chain_outcomes": wool_outcomes,
            "iron_dispatches": iron,
            "night_shelter_s": round(sum(max(0, end - start) for start, end in shelter), 3)}


def _tape_evidence(rows, start, dawn, prepared):
    ready = initial_inventory = roadside = first_seen = first_wool = same_three = bed = sleep = None
    scans, bed_attempts, wool_counters, iron, iron_items = [], [], {}, {}, {}
    for row in rows:
        wall, path, ok = row["t"], row["path"], row["ok"]
        body, result = row.get("body") or {}, row.get("result") or {}
        elapsed = round(wall - start, 3)
        if path == "advancements" and ok and result.get("ready") is True:
            for aid, adv in _completed(result).items():
                if aid not in (SLEEP_ADV, "minecraft:story/smelt_iron"):
                    continue
                stamp = adv.get("completed_at")
                completed = stamp / 1000 if isinstance(stamp, (int, float)) and stamp > 0 else None
                if (completed is not None and start <= completed <= dawn) or (completed is None and start <= wall <= dawn):
                    proof = {"observed_elapsed_s": elapsed, "completed_elapsed_s": (
                        round(completed - start, 3) if completed is not None else None)}
                    if aid == SLEEP_ADV and sleep is None:
                        sleep = proof
                    elif aid != SLEEP_ADV:
                        iron.setdefault(aid, proof)
        if wall <= start and ok and row["thread"] == "main":
            if path == "status" and ready is None and result.get("ready") is True:
                ready = result
            elif path == "inventory" and initial_inventory is None and "items" in result:
                initial_inventory = _inventory(result)[1]
        if wall < start or wall > dawn:
            continue
        if path == "get_entities":
            types = set(body.get("types") or [])
            flock = _sheep(result) if ok else []
            if flock:
                first_seen = first_seen or {"elapsed_s": elapsed, "sheep": flock}
                if {"sheep", "villager", "wandering_trader"} <= types:
                    roadside = roadside or {"elapsed_s": elapsed, "sheep": flock}
            if types in ({"sheep", "hostile"}, {"item", "hostile"}):
                scans.append({"elapsed_s": elapsed, "body": body, "ok": ok,
                              "entities": result.get("entities"), "error": row.get("error") or None})
        elif path == "inventory" and ok:
            for item, count in _inventory(result)[0].items():
                if count > 0 and item in ("raw_iron", "iron_ingot", "iron_pickaxe"):
                    iron_items.setdefault(item, elapsed)
                if item.endswith("_wool"):
                    wool_counters[item] = max(count, wool_counters.get(item, 0))
                    first_wool = first_wool or {"elapsed_s": elapsed, "item": item, "count": count}
                    if count >= 3 and same_three is None:
                        same_three = {"elapsed_s": elapsed, "item": item, "count": count}
        elif path == "craft" and _bare(body.get("item")).endswith("_bed"):
            entry = {"elapsed_s": elapsed, "item": _bare(body["item"]), "ok": ok,
                     "receipt": result if ok else row.get("error")}
            bed_attempts.append(entry)
            if ok and _bare(result.get("crafted")) == entry["item"] and result.get("gained", 0) > 0:
                bed = bed or entry
    if ready is None or _start_status(ready, prepared["status"]["username"], prepared["status"]["pos"]) != prepared["status"]:
        raise ValueError("campaign first ready status does not match staging")
    tick = ready.get("time_of_day")
    if type(tick) is not int or not WOOL_DAYTIME <= tick <= WOOL_DAYTIME + _READY_TICK_LIMIT:
        raise ValueError(f"campaign first ready daytime outside launch window: {tick!r}")
    if initial_inventory != prepared["inventory"]:
        raise ValueError("campaign first inventory does not match staging")
    return {"ready_tick": tick, "first_sheep": first_seen, "first_roadside_sheep": roadside,
            "scan_wool": scans, "first_wool_in_inventory": first_wool, "peak_wool_by_color": wool_counters,
            "first_same_color_three": same_three, "bed_craft_attempts": bed_attempts, "first_bed_craft": bed,
            "sleep_progress": sleep, "iron_progress": iron, "first_iron_in_inventory_s": iron_items}


def summarize_arm(run_dir, prepared, snapshot_id, commit, api_base, dawn):
    timeline = list(_jsonl(run_dir / "timeline.jsonl"))
    if len(timeline) < 2 or timeline[0]["event"] != "run_start" or timeline[-1]["event"] != "run_end":
        raise ValueError(f"{run_dir}: incomplete campaign timeline")
    start, end = timeline[0], timeline[-1]
    meta, version = start["meta"], start["git"]
    expected = {"mode": "campaign", "strategy": "rule", "use_llm": False, "target_goal": None, "skill": None,
                "checkpoint_path": None, "bot_user": prepared["status"]["username"], "base": api_base}
    if (start.get("world_snapshot_id") != snapshot_id or start.get("source") != "local-target"
            or any(meta.get(k) != v for k, v in expected.items()) or version.get("dirty") is not False
            or not version.get("commit") or not commit.startswith(version["commit"])):
        raise ValueError(f"{run_dir}: wrong snapshot, campaign metadata or Git provenance")
    first_point = next(_jsonl(run_dir / "progress_curve.jsonl"))
    cutoff = round(dawn - start["t"], 3)
    if cutoff <= 0 or end["stop_reason"] not in ("keyboard_interrupt", "stopped"):
        raise ValueError(f"{run_dir}: run did not reach its scheduled dawn: {end['stop_reason']}")
    evidence = _tape_evidence(_jsonl(run_dir / "http_tape.jsonl"), start["t"], dawn, prepared)
    steps = _timeline_evidence((row for row in timeline[1:-1] if "elapsed_s" in row), first_point["elapsed_s"], cutoff)
    return {"run_dir": str(run_dir), "commit": commit, "staged": prepared, "first_dawn_elapsed_s": cutoff,
            **evidence, **steps}


def check_pair_start(base, card):
    if base.get("staged") != card.get("staged"):
        raise ValueError("staged status, inventory, advancements or flock differs between arms")
    if abs(base["ready_tick"] - card["ready_tick"]) > _PAIR_TICK_LIMIT:
        raise ValueError("first ready daytime differs by more than 40 ticks")


def _verify_workspace(workspace):
    code = workspace / "code" / "mcagent"
    if not (code / "loop" / "__main__.py").is_file() or (code / ".env").exists():
        raise ValueError(f"{workspace}: need campaign worktree without per-arm mcagent/.env")
    git = ["git", "-C", str(workspace)]
    if subprocess.check_output([*git, "status", "--porcelain"], encoding="utf-8").strip():
        raise ValueError(f"{workspace}: campaign worktree must be clean")
    return subprocess.check_output([*git, "rev-parse", "HEAD"], encoding="utf-8").strip()


def _sha256(snapshot):
    digest = hashlib.sha256()
    with snapshot.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _diagnosis(arm):
    if arm["sleep_progress"]:
        return "slept"
    if arm["first_bed_craft"]:
        return "crafted_bed_without_confirmed_sleep"
    if arm["first_same_color_three"]:
        return "three_same_color_without_bed"
    if arm["dedicated_hunt"] or arm["wool_pickup"] or arm["first_wool_in_inventory"]:
        return "hunt_or_pickup_incomplete"
    if arm["first_sheep"]:
        return "sheep_seen_without_wool_dispatch_or_pickup"
    return "no_sheep_observed_by_campaign"


def run_pair(scene, base, card, snapshot, restore_hook, output, project, player, origin, api_base):
    host = os.environ.get("RCON_HOST", "127.0.0.1")
    url = _local_api(api_base, host)
    require_wool_player(player)
    wool_start_pos(origin)
    if scene not in WOOL_SCENES:
        raise ValueError(f"unknown wool scenario: {scene}")
    api_base = api_base.rstrip("/")
    password = os.environ.get("RCON_PASS")
    if not password:
        raise ValueError("需要本地靶场 RCON_PASS")
    port = int(os.environ.get("RCON_PORT", "25575"))
    versions = {role: _verify_workspace(ws) for role, ws in (("base", base), ("card", card))}
    if versions["base"] == versions["card"]:
        raise ValueError("需要两个不同提交的 campaign 工作树")
    digest = _sha256(snapshot)
    snapshot_id = f"{scene}-sha256-{digest}"
    pair_dir = output / scene / digest
    pair_dir.mkdir(parents=True, exist_ok=False)
    metadata = {"scene": scene, "source": "local-target", "cold_start_eligible": False,
                "random_mob_spawning": False, "world_snapshot_id": snapshot_id, "snapshot_sha256": digest}
    arms = {}
    for role, workspace in (("base", base), ("card", card)):
        run_dir = pair_dir / role
        run_dir.mkdir()
        with (run_dir / "restore.log").open("x", encoding="utf-8") as log:
            subprocess.run([str(restore_hook), str(snapshot), player], check=True, stdout=log, stderr=subprocess.STDOUT)
        if _sha256(snapshot) != digest:
            raise ValueError(f"{role}: restore hook modified the snapshot archive")
        with _stage_from_bridge(url, scene, player, origin) as staged, RconClient(host, port, password) as rcon:
            verify_wool_archive(rcon.command, scene, player, origin)
            if arms and arms["base"]["staged"] != staged:
                raise ValueError("staged status, inventory, advancements or flock differs between arms")
            _write_json(run_dir / "prepared.json", {**metadata, "role": role, "commit": versions[role], **staged})
            release_wool_archive(rcon.command, scene)
            _hit(f"{scene}/{role} 已核验归档并解除时钟/羊群暂存")
            dawn = _campaign(workspace, project, player, api_base, snapshot_id, run_dir, rcon.command)
        arms[role] = summarize_arm(run_dir, staged, snapshot_id, versions[role], api_base, dawn)
        arms[role]["bed_chain_result"] = _diagnosis(arms[role])
    check_pair_start(arms["base"], arms["card"])
    if scene == NO_WOOL_SCENE:
        if any(arm["first_sheep"] for arm in arms.values()):
            raise ValueError("羊出现在无羊负对照中，不收该对轮次")
        metadata["negative_control_pass"] = all(not arm["dedicated_hunt"] and not arm["wool_returns"] for arm in arms.values())
    report = pair_dir / "report.json"
    _write_json(report, {**metadata, **arms})
    _hit(f"{scene} 两臂首黎明证据已通过起点一致性校验")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", choices=WOOL_SCENES, required=True)
    for name in ("base", "card", "snapshot", "restore-hook", "output", "project"):
        parser.add_argument(f"--{name}", type=lambda path: Path(path).resolve(), required=True)
    parser.add_argument("--player", required=True)
    parser.add_argument("--origin", nargs=3, type=int, metavar=("X", "Y", "Z"), required=True)
    parser.add_argument("--api-base", default=os.environ.get("MC_API_BASE", ""))
    parser.add_argument("--exclusive", action="store_true", required=True, help="独占队内本地靶场")
    args = parser.parse_args(argv)
    try:
        report = run_pair(args.scene, args.base, args.card, args.snapshot, args.restore_hook, args.output, args.project,
                          args.player, tuple(args.origin), args.api_base)
    except (ValueError, OSError, RconError, subprocess.SubprocessError) as exc:
        parser.exit(2, f"wool_bed_pair rejected: {exc}\n")
    print(report)


if __name__ == "__main__":
    main()
