"""Evaluate one ordinary campaign from its telemetry, without new game requests."""
from bisect import bisect_right
from collections import Counter
import json
import math

from food_forage_scene import DAYTIME, SCENES, special_blocks, start_pos, station_pos


# Timeline elapsed time is quantized to tenths, independently of HTTP wall time.
_SLOP = 0.102
_KELP = "food_kelp"
_MINE = "food_empty_mine"
_ROTTEN = "food_rotten_flesh"
_LEAVES = "food_leaves"
_LEASE_REASON = "熟食熔炉租约已就绪"
_SURFACE_FOOD = {"hay_block", "sweet_berry_bush", "melon", "wheat", "carrots", "potatoes", "kelp", "kelp_plant",
                 "red_mushroom", "brown_mushroom", "oak_leaves", "dark_oak_leaves", "short_grass", "tall_grass"}
# Immediate food points, not projected raw meat yields or output still in a furnace.
_POINTS = {"carrot": 3, "bread": 5, "mushroom_stew": 6, "dried_kelp": 1, "apple": 4, "golden_apple": 4,
           "enchanted_golden_apple": 4, "golden_carrot": 6, "baked_potato": 5, "pumpkin_pie": 8,
           "beef": 3, "porkchop": 3, "mutton": 2, "chicken": 2, "rabbit": 3, "cod": 2, "salmon": 2,
           "cooked_beef": 8, "cooked_porkchop": 8, "cooked_mutton": 6, "cooked_chicken": 6, "cooked_rabbit": 5,
           "cooked_cod": 5, "cooked_salmon": 6, "sweet_berries": 2, "glow_berries": 2, "melon_slice": 2,
           "cookie": 2, "potato": 1, "beetroot": 1, "beetroot_soup": 6, "rabbit_stew": 10}
_FOOD_USES = _POINTS.keys() | {"rotten_flesh", "pufferfish", "poisonous_potato", "spider_eye", "chorus_fruit"}


def phase(status, reason, **details):
    return {"status": status, "reason": reason, **details}


def _rows(root, name):
    with (root / f"{name}.jsonl").open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    if not rows or not all(isinstance(row, dict) for row in rows):
        raise ValueError(f"no usable {name} records")
    return rows


def _bare(name):
    return name.removeprefix("minecraft:") if isinstance(name, str) else ""


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _pos(value):
    if isinstance(value, (list, tuple)) and len(value) == 3 and all(map(_number, value)):
        return tuple(value)
    return None


def _counts(result):
    counts, slots = Counter(), {}
    for entry in [*result["items"], *(result.get("armor") or {}).values(), result.get("offhand")]:
        if entry is None:
            continue
        name, count, slot = _bare(entry["name"]), entry["count"], entry.get("slot")
        if not name or type(count) is not int or count <= 0:
            raise ValueError("invalid inventory stack")
        if slot is not None:
            if slot in slots:
                if slots[slot] != (name, count):
                    raise ValueError("conflicting inventory stacks")
                continue
            slots[slot] = name, count
        counts[name] += count
    return dict(counts)


def _start(opening, samples, scene, player, origin, goals):
    status, inventory = samples.get("status", {}), samples.get("inventory", {})
    expected = dict(username=player, gamemode="survival", ready=True, alive=True, on_ground=True, health=20,
                    food=SCENES[scene].food, saturation=0, time_of_day=DAYTIME, is_day=True, raining=False)
    absent = ("in_water", "submerged", "in_lava", "on_fire", "thundering", "effects", "nearest_hostile", "busy",
              "in_vehicle", "is_sleeping", "sneaking", "jumping", "blocking", "held_controls", "using_item")
    at = _pos(status.get("pos"))
    if (any(status.get(k) != v for k, v in expected.items()) or any(status.get(k) for k in absent)
            or _bare(status.get("dimension")) != "overworld" or at is None or _pos(opening.get("pos")) is None
            or math.dist(at, start_pos(scene, origin)) > 0.05 or math.dist(at, opening["pos"]) > 0.05):
        raise ValueError("campaign start status disagrees with the dry fixture, hunger or daytime")
    kit = _counts(inventory) if "items" in inventory else {}
    if kit != SCENES[scene].expected_kit() or inventory.get("offhand") or any((inventory.get("armor") or {}).values()):
        raise ValueError(f"campaign start inventory disagrees with fixture: {kit}")
    return {"status": {**expected, "dimension": "overworld", "pos": list(at)}, "inventory": kit, "goals_reached": goals}


def _attempts(timeline, zero):
    attempts = []
    active = None
    for row in timeline:
        kind = row.get("event")
        if kind == "skill_start":
            active = {**row, "id": len(attempts), "began_s": row["elapsed_s"] - zero, "end": None, "steps": []}
            attempts.append(active)
        elif active is not None and row.get("skill") == active["skill"]:
            if kind == "step":
                active["steps"].append(row)
            elif kind == "skill_end":
                active["end"] = row
                active = None
    return attempts


def _dispatch(scene, attempt):
    skill, args = attempt["skill"], attempt["args"]
    if attempt["source"] != "rule":
        return False
    if scene == _ROTTEN:
        return skill == "eat_food"
    if skill != "gather_food" or args.get("for_wool"):
        return False
    if scene.startswith("food_pantry_"):
        return args.get("hunt") is False and args.get("cook") is False
    return args.get("hunt") is True and (scene != _KELP or args.get("cook") is True)


def _ok(call):
    return call["ok"] and call["result"].get("ok") is not False and not any(
        call["result"].get(key) for key in ("interrupted_by", "dimension_changed", "error_code"))


def _calls(tape, wall, zero, attempts):
    starts = [attempt["began_s"] for attempt in attempts]
    for row in tape:
        if row["t"] < wall or row["thread"] != "main":
            continue
        end = row["t"] - wall
        began = end - row["ms"] / 1000
        candidate = None
        for i in range(bisect_right(starts, began + _SLOP) - 1, -1, -1):
            finish = attempts[i]["end"]
            finish_s = finish["elapsed_s"] - zero if finish else math.inf
            if finish_s < end - _SLOP:
                break
            fit = max(0, starts[i] - began) + max(0, end - finish_s)
            if candidate is None or fit < candidate[0]:
                candidate = fit, i
        yield {**row, "body": row.get("body") or {}, "result": row.get("result") or {},
               "attempt": candidate[1] if candidate else None, "began_s": round(began, 4), "elapsed_s": round(end, 4)}

def _pickup_events(tape, wall):
    events = {}
    for row in tape:
        if row["path"] == "events" and row["ok"] and row["t"] >= wall:
            for event in row["result"].get("events", []):
                t, seq = event.get("t"), event.get("seq")
                if event.get("type") == "pickup" and _number(t) and t / 1000 >= wall and type(seq) is int:
                    events.setdefault((t, seq), {**event, "http_seq": row["seq"]})
    return [events[key] for key in sorted(events)]



def _inventory(calls, initial, item):
    def sample(counts, seq, attempt, elapsed):
        return {"counts": counts, "seq": seq, "attempt": attempt, "elapsed_s": elapsed,
                "restore": sum(n * _POINTS.get(name, 0) for name, n in counts.items()),
                "scene_restore": counts.get(item, 0) * _POINTS.get(item, 0)}

    return [sample(initial, 0, None, 0), *(sample(_counts(c["result"]), c["seq"], c["attempt"], c["elapsed_s"])
            for c in calls if c["path"] == "inventory" and _ok(c))]


def _deltas(actions, inventory, item):
    """A receipt is not proof of pickup; pair it with a subsequent same-dispatch bag change."""
    actions = iter(actions)
    action = next(actions, None)
    pending, changes = {}, []
    for before, after in zip(inventory, inventory[1:]):
        while action and action["seq"] < after["seq"]:
            pending[action["attempt"]] = action["seq"]
            action = next(actions, None)
        change = after["counts"].get(item, 0) - before["counts"].get(item, 0)
        if change and (seq := pending.pop(after["attempt"], None)) is not None:
            changes.append({"action_seq": seq, "inventory_seq": after["seq"], "delta": change})
    return changes


def _fixture_harvest(calls, scene, origin, spec, valid):
    if scene.startswith("food_pantry_"):
        path, result_key, names = "craft", "crafted", (spec.item,)
        matches = lambda c: _bare(c["body"].get("item")) == spec.item
    else:
        path, result_key, names = "dig", "dug", spec.source
        cells = {pos for pos, block in special_blocks(scene, origin) if block.split("[")[0] in names}
        matches = lambda c: _pos(c["body"].get("pos")) in cells
    requests = [c for c in calls if c["path"] == path and matches(c)]
    return requests, [c for c in requests if c["attempt"] in valid and _ok(c) and _bare(c["result"].get(result_key)) in names]


def _furnace_ops(calls, station, action, section, item):
    return [c for c in calls if c["path"] == "window/act" and _pos(c["body"].get("target", {}).get("pos")) == station
            and any(op.get("op") == action and op.get("to" if action == "put" else "from") == section
                    and _bare(op.get("item")) == item for op in c["body"].get("ops", []))]


def _furnace_view(call):
    result = call["result"]
    view = result["window"] if isinstance(result.get("window"), dict) else result
    return view if _ok(call) and _bare(view.get("window")) == "furnace" else {}


def _kelp_stages(calls, attempts, inventory, origin, raw_gain, stages):
    station = station_pos(_KELP, origin)
    puts = _furnace_ops(calls, station, "put", "input", "kelp")
    loads = []
    debits = {p["action_seq"] for p in _deltas(puts, inventory, "kelp") if p["delta"] < 0}
    for call in puts:
        view = _furnace_view(call)
        confirmed = call["seq"] in debits or any(
            _bare(stack.get("name")) == "kelp" and stack.get("count", 0) > 0
            for stack in view.get("sections", {}).get("input", []))
        confirmed |= any(op.get("op") == "put" and _bare(op.get("put")) == "kelp" and op.get("count", 0) > 0
                         for op in call["result"].get("done", []))
        if (view and confirmed and call["attempt"] is not None and attempts[call["attempt"]]["skill"] == "gather_food"
                and any(g["inventory_seq"] < call["seq"] for g in raw_gain)):
            loads.append(call)
    stages["furnace_load"] = phase("observed" if loads else "not_reached" if raw_gain else "skipped",
                                   "kelp_loaded" if loads else "no_confirmed_kelp_put" if raw_gain else "requires_raw_kelp_gain",
                                   receipts=puts, confirmed_seqs=[c["seq"] for c in loads])
    takes = _furnace_ops(calls, station, "take", "output", "dried_kelp")
    taken = [c for c in takes if _furnace_view(c) and any(load["seq"] < c["seq"] for load in loads)]
    ready = {a["id"] for a in attempts if a["skill"] == "gather_food" and a["source"] == "rule"
             and a["reason"].startswith(_LEASE_REASON) and a["args"].get("hunt") is False and a["args"].get("cook") is True
             and any(load["attempt"] < a["id"] for load in loads)}
    gains = [p for p in _deltas(taken, inventory, "dried_kelp") if p["delta"] > 0]
    lease_seqs = {c["seq"] for c in taken if c["attempt"] in ready}
    collected = [p for p in gains if p["action_seq"] in lease_seqs]
    if not loads:
        status, reason = "skipped", "requires_confirmed_furnace_load"
    elif not ready:
        status, reason = "not_reached", "no_later_lease_ready_dispatch"
    elif not lease_seqs:
        status, reason = "not_reached", "no_confirmed_take_in_lease_dispatch"
    else:
        status, reason = ("observed", "lease_take_entered_bag") if collected else ("not_reached", "take_without_bag_gain")
    stages["lease_pickup"] = phase(status, reason, attempts=sorted(ready), receipts=takes, inventory_deltas=collected)
    return taken, gains


def _eating(calls, item):
    uses = [c for c in calls if c["path"] == "use_item" and _bare(c["body"].get("item")) == item]
    deltas = []
    for call in uses:
        result = call["result"]
        before, after = result.get("food_before"), result.get("food")
        if (_ok(call) and _bare(result.get("used")) == item and _number(before) and _number(after)
                and 0 <= before < after <= 20):
            deltas.append({"seq": call["seq"], "before": before, "after": after, "delta": after - before})
    return phase("observed" if deltas else "not_reached", "food_increased" if deltas else
                 "no_confirmed_food_delta" if uses else "no_use_item", receipts=uses, food_deltas=deltas)


def _surface_work(call, active):
    path, body = call["path"], call["body"]
    if path == "find_blocks":
        kinds = set(map(_bare, body.get("types") or []))
        return bool(kinds & _SURFACE_FOOD) and (active or kinds <= _SURFACE_FOOD)
    if path == "get_entities" and active:
        kinds = set(map(_bare, body.get("types") or []))
        return not kinds or bool(kinds & {"animal", "item", "pig", "cow", "sheep", "chicken", "rabbit"})
    return active and (path == "attack" or path in {"dig", "interact"} and _bare(call["result"].get("dug")) in _SURFACE_FOOD)


def _guard_violations(calls, attempts, scene, origin, initial):
    violations, status = [], initial
    x, y, z = origin
    for call in calls:
        attempt = attempts[call["attempt"]] if call["attempt"] is not None else None
        gather = attempt is not None and attempt["skill"] == "gather_food"
        if call["path"] == "status" and _ok(call) and call["result"].get("ready") is True:
            status = call["result"]
            if gather and any(status.get(flag) for flag in ("in_water", "submerged", "in_lava")):
                violations.append(f"gather_food_left_dry_stance:seq={call['seq']}")
        if not _surface_work(call, gather):
            continue
        at = _pos(status.get("pos"))
        if (scene == _MINE and _bare(status.get("dimension")) == "overworld" and at is not None
                and x - 3 <= at[0] < x + 4 and z - 3 <= at[2] < z + 4 and y - 9 <= at[1] < y - 6):
            violations.append(f"underground_surface_food:seq={call['seq']}:{call['path']}")
        if scene.startswith("food_pantry_") and gather and attempt["args"].get("hunt") is False:
            violations.append(f"pantry_surface_forage:seq={call['seq']}:{call['path']}")
    return violations


def _leaf_stages(calls, attempts, requests, inventory, origin, stages, violations):
    cells = {p for p, _ in special_blocks(_LEAVES, origin)}
    batches, challenges = [], []
    for attempt in attempts:
        digs = [c for c in requests if c["attempt"] == attempt["id"]]
        if not digs or attempt["skill"] != "gather_food":
            continue
        first, last = digs[0], digs[-1]
        duration = round(last["elapsed_s"] - first["began_s"], 3)
        if len(digs) > 4 or duration > 3.002:
            violations.append(f"leaf_batch_budget:seq={first['seq']}")
        before = next(s for s in reversed(inventory) if s["seq"] < first["seq"])
        after = next((s for s in reversed(inventory) if s["seq"] > last["seq"] and s["attempt"] == attempt["id"]), None)
        apple_delta = after["counts"].get("apple", 0) - before["counts"].get("apple", 0) if after else None
        batches.append({"attempt": attempt["id"], "dig_seqs": [c["seq"] for c in digs], "dig_span_s": duration,
                        "apple_delta": apple_delta, "inventory_seq": after["seq"] if after else None})
        if apple_delta != 0:
            continue
        # Judge only definite early retries; the quiet period begins after the last dig and bag check.
        retry_from, retry_until = after["elapsed_s"], last["elapsed_s"] + 90
        retries = [c["seq"] for c in requests if c["attempt"] != attempt["id"] and retry_from < c["began_s"] < retry_until]
        scans = [c["seq"] for c in calls if c["path"] == "find_blocks" and c["attempt"] not in (None, attempt["id"])
                 and attempts[c["attempt"]]["skill"] == "gather_food" and retry_from < c["began_s"] < retry_until
                 and any(_pos(hit.get("pos")) in cells for hit in c["result"].get("blocks", []))]
        if retries or scans:
            challenges.append({"attempt": attempt["id"], "retry_seqs": retries, "scan_seqs": scans})
        violations.extend(f"leaf_cluster_retry_within_90s:seq={seq}" for seq in retries)
    stages["leaf_batch"] = phase("observed" if batches else "not_reached", "measured_dig_span" if batches else "no_leaf_digs",
                                 batches=batches)
    repeated = any(c["retry_seqs"] for c in challenges)
    stages["leaf_cooldown"] = phase("failed" if repeated else "observed" if challenges else "unobserved",
                                    "retried" if repeated else "same_cluster_not_recut" if challenges else "no_same_cluster_challenge",
                                    challenges=challenges)


def read_arm(root, scene, snapshot, player, origin, api_base, seconds):
    timeline, tape, curve = (_rows(root, name) for name in ("timeline", "http_tape", "progress_curve"))
    opening, ending = timeline[0], timeline[-1]
    wall, zero = opening.get("t"), curve[0].get("elapsed_s")
    meta, stop, deaths = opening.get("meta", {}), ending.get("stop_reason"), ending.get("deaths")
    expected = dict(mode="campaign", strategy="rule", min_verified="offline", bot_user=player, base=api_base,
                    max_seconds=seconds, use_llm=False)
    if (opening.get("event") != "run_start" or ending.get("event") != "run_end" or opening.get("source") != "local-target"
            or opening.get("world_snapshot_id") != snapshot or not opening.get("git")
            or any(meta.get(k) != v for k, v in expected.items())
            or any(meta.get(k) for k in ("skill", "target_goal", "checkpoint_path", "include_draft", "include_stages", "max_steps"))
            or not _number(wall) or not _number(zero) or len(curve) < 2 or not isinstance(curve[0].get("goals_reached"), list)
            or type(deaths) is not int or deaths < 0 or stop not in {"max_seconds_reached", "death_stopped"}):
        raise ValueError("missing completed, ordinary local campaign from the expected snapshot")
    samples, previous_seq = {}, 0
    for row in tape:
        if (not _number(row.get("t")) or not _number(row.get("ms")) or row["ms"] < 0
                or type(row.get("seq")) is not int or row["seq"] <= previous_seq or type(row.get("ok")) is not bool):
            raise ValueError("invalid HTTP tape row or sequence")
        previous_seq = row["seq"]
        if row["t"] <= wall and row["thread"] == "main" and row["path"] in {"status", "inventory"}:
            samples[row["path"]] = row["result"] if row["ok"] else {}
    start = _start(opening, samples, scene, player, origin, curve[0]["goals_reached"])
    attempts = _attempts(timeline, zero)
    calls = list(_calls(tape, wall, zero, attempts))
    spec = SCENES[scene]
    inventory = _inventory(calls, start["inventory"], spec.item)
    violations = _guard_violations(calls, attempts, scene, origin, start["status"])
    active = [a for a in attempts if a["skill"] == ("eat_food" if scene == _ROTTEN else "gather_food")]
    valid = {a["id"] for a in active if _dispatch(scene, a)}
    stages = {"dispatch": phase("observed" if valid else "not_reached", "rule_dispatch" if valid else
                                "wrong_dispatch_args" if active else "no_dispatch", attempts=sorted(valid))}
    required = ["dispatch"]
    for key in ("source", "furnace_load", "lease_pickup", "inventory_gain", "reserve", "eat", "negative", "leaf_batch", "leaf_cooldown"):
        stages[key] = phase("skipped", "not_applicable_to_scene")
    raw = "kelp" if scene == _KELP else spec.item
    if spec.source or scene.startswith("food_pantry_"):
        requests, receipts = _fixture_harvest(calls, scene, origin, spec, valid)
        gain = [p for p in _deltas(receipts, inventory, raw) if p["delta"] > 0]
        stages["source"] = phase("observed" if receipts else "not_reached" if valid else "skipped",
                                 "source_receipt" if receipts else "no_successful_source_action" if valid else "requires_dispatch",
                                 receipts=requests, inventory_deltas=gain if scene == _KELP else [])
        if scene == _KELP:
            if receipts and not gain:
                stages["source"].update(status="not_reached", reason="no_raw_kelp_inventory_gain")
            receipts, gain = _kelp_stages(calls, attempts, inventory, origin, gain, stages)
            required.extend(("source", "furnace_load", "lease_pickup"))
        elif scene == _LEAVES:
            _leaf_stages(calls, attempts, requests, inventory, origin, stages, violations)
            required.append("leaf_batch")
        else:
            required.append("source")
        stages["inventory_gain"] = phase("observed" if gain else "not_reached" if receipts else "skipped",
                                         "actual_bag_gain" if gain else "no_inventory_delta_after_receipt" if receipts else "requires_receipt",
                                         deltas=gain)
        if scene != _LEAVES:
            required.append("inventory_gain")
        if spec.reserve:
            if gain:
                peak = max((s for s in inventory if s["seq"] >= gain[0]["inventory_seq"]), key=lambda s: s["scene_restore"])
                enough = peak["scene_restore"] >= spec.reserve
                stages["reserve"] = phase("observed" if enough else "not_reached", "threshold_met" if enough else "below_threshold",
                                          required_points=spec.reserve, sample=peak)
            else:
                stages["reserve"] = phase("skipped", "requires_confirmed_inventory_gain", required_points=spec.reserve)
            required.append("reserve")
    if spec.item:
        stages["eat"] = _eating(calls, spec.item)
        if scene != _LEAVES:
            required.append("eat")
    if spec.item is None or scene == _ROTTEN:
        for sample in inventory[1:]:
            if any(n > start["inventory"].get(k, 0) for k, n in sample["counts"].items() if k in _FOOD_USES):
                violations.append(f"unexpected_food_stock:seq={sample['seq']}")
        for call in calls:
            used = _bare(call["result"].get("used"))
            if call["path"] == "use_item" and _ok(call) and used in _FOOD_USES and used != spec.item:
                violations.append(f"unexpected_food_use:seq={call['seq']}")
        if scene == _ROTTEN and any(d["before"] > 8 for d in stages["eat"]["food_deltas"]):
            violations.append("rotten_flesh_used_above_8")
        if spec.item is None:
            guarded = [a["id"] for a in active if a["id"] in valid and
                       (a["end"] or {}).get("environment", {}).get("missing_predicate") == "surface_food_access"]
            live = any(c["path"] == "status" and _ok(c) and c["result"].get("alive") is True for c in calls)
            proven = valid and live and len(inventory) > 1 and (scene != _MINE or guarded)
            stages["negative"] = phase("failed" if violations else "observed" if proven else "unobserved",
                                       "unexpected_food_or_surface_scan" if violations else "control_observed" if proven else
                                       "no_underground_guard_witness" if scene == _MINE else "no_live_control_witness",
                                       guarded_attempts=guarded)
            required.append("negative")
    failed = [{"stage": key, **{field: stages[key][field] for field in ("status", "reason")}}
              for key in required if stages[key]["status"] != "observed"]
    acceptance = "unobserved" if deaths else "failed" if violations else failed[0]["status"] if failed else "passed"
    return {"start": start, "version": opening["git"], "stop_reason": stop, "deaths": deaths,
            "acceptance": acceptance, "unmet_stages": failed, "stages": stages, "violations": violations,
            "dispatches": active, "inventory": inventory, "pickup_events": _pickup_events(tape, wall)}
