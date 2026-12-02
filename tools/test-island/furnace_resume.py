#!/usr/bin/env python3
"""Pair C-260 restarts of an untaken iron batch on an exclusive local target."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import time

from furnace_resume_evidence import MARKER_FIELDS, analyze_resume, contents, same_batch
from furnace_resume_target import check_target, rcon_config


WORKER = Path(__file__).resolve().parents[2] / "code" / "mcagent" / "furnace_resume_trial.py"
WRITE_HIT = "活跃熔炉租约变更已写入检查点"
RESTORE_HIT = "启动时从检查点恢复熔炉租约"
MIN_RECONNECT_S = 31
ERRORS = (OSError, ValueError, KeyError, TypeError, RuntimeError, subprocess.SubprocessError)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path, *, through_seq=None):
    if path.is_file():
        with path.open(encoding="utf-8") as stream:
            for row in map(json.loads, stream):
                yield row
                if through_seq is not None and row["seq"] == through_seq:
                    break  # The next line of a live tape may still be in flight.


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def checkpoint_leases(payload, batch):
    leases = payload.get("furnace_leases", [])
    if payload.get("schema_version") != 1 or not isinstance(leases, list) or any(not isinstance(r, dict) for r in leases):
        raise ValueError("无效 v1 检查点")
    return [r for r in leases if r.get("pos") == batch["pos"] and r.get("dimension") == batch["dimension"]]


def valid_saved_batch(entries, batch):
    if len(entries) != 1 or not same_batch(entries[0], batch):
        return False
    start, ready = (entries[0].get(k) for k in ("started_at_wall", "ready_at_wall"))
    now = time.time()
    # C-260 import range, not an assertion that an unloaded furnace has ticked.
    return (type(start) in (int, float) and type(ready) in (int, float)
            and now - 7200 <= start <= now and start <= ready <= now + 7200)


def hits(run, card, what=None):
    return [r for r in rows(run / "card_hits.jsonl") if r.get("card") == card and (what is None or r.get("what") == what)]


def clean_session(tape, after_seq, through_seq=None):
    sessions = [r for r in tape if r["path"] in ("connect", "disconnect")]
    if not sessions or not all(r["ok"] and r["result"].get("ok") is True for r in sessions):
        return False
    return (sessions[-1]["path"] == "disconnect" and sessions[-1]["seq"] > (through_seq or after_seq)
            and all(r["path"] == "connect" and r["seq"] <= after_seq for r in sessions[:-1])
            and sum(not r["result"].get("already_connected") for r in sessions[:-1]) == 1)


def phase_args(manifest, run):
    argv = ["--local-target", "--mode", "campaign", "--soak", "--strategy", "rule", "--no-mob-relog",
            "--stop-on-death", "--disconnect-on-exit", "--max-seconds", str(manifest["seconds"]), "--match-seconds", "28800",
            "--user", manifest["player"], "--world-snapshot", manifest["world_snapshot_id"],
            "--checkpoint", manifest["checkpoint"], "--run-dir", str(run)]
    if manifest["stage"] == "load":
        return argv + ["--goal", "smelt_iron", "--no-stop-on-goal"]
    return argv + ["--match-elapsed", str(manifest["match_elapsed"])]


def run_process(command, log, *, cwd, env, timeout):
    with log.open("w", encoding="utf-8") as stream, subprocess.Popen(
        command, cwd=cwd, env=env, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True,
    ) as child:
        try:
            return child.wait(timeout=timeout)
        except (KeyboardInterrupt, subprocess.TimeoutExpired):
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            child.wait()
            raise


def run_phase(args, worktree, arm, stage, manifest):
    run = arm / stage
    run.mkdir()
    limit = args.load_seconds if stage == "load" else args.resume_seconds
    spec = run / "manifest.json"
    write_json(spec, {**manifest, "worktree": str(worktree), "stage": stage, "seconds": limit})
    code = worktree / "code"
    env = {**os.environ, "PYTHONPATH": os.pathsep.join((str(code), str(Path(__file__).resolve().parent))),
           "MC_API_BASE": args.api_base, "MC_PROXY": "", "MC_PASS": os.environ.get("MC_PASS") or "localdev",
           "MCAGENT_CARD_HITS": str(run / "card_hits.jsonl")}
    # Both arms run the same trial adapter; all campaign imports come from the selected historical arm.
    command = ["uv", "run", "--offline", "--locked", "--project", str(args.project), "python", "-B", "-P", "-u",
               str(WORKER), str(spec)]
    try:
        rc = run_process(command, run / "out.log", cwd=code, env=env, timeout=limit + 180)
    except subprocess.TimeoutExpired:
        rc = None
    if rc != 0:
        return {"returncode": rc}
    evidence = read_json(run / "observation.json")
    timeline = [r for r in rows(run / "timeline.jsonl") if r["event"] in {"run_start", "run_end", "skill_start"}
                or (r.get("skill") == "smelt_iron" and r.get("op") in {"smelt_lease_started", "dig"})]
    start = next((r for r in timeline if r["event"] == "run_start"), {})
    run_meta = start.get("meta", {})
    actual_commit = start.get("git", {}).get("commit", "")
    if (not actual_commit or not manifest["commit"].startswith(actual_commit)
            or start.get("source") != "local-target" or start.get("world_snapshot_id") != manifest["world_snapshot_id"]
            or run_meta.get("bot_user") != manifest["player"] or run_meta.get("checkpoint_path") != manifest["checkpoint"]
            or run_meta.get("target_goal") != ("smelt_iron" if stage == "load" else None)):
        evidence.setdefault("issue", f"{stage}_provenance_unverified")
    return {"returncode": rc, "evidence": evidence, "timeline": timeline, "start": start,
            "end": next((r for r in timeline if r["event"] == "run_end"), {}), "trial_hits": hits(run, "C-270"),
            "disconnected": evidence["logins"] == 1 and clean_session(
                rows(run / "http_tape.jsonl"), evidence.get("after_seq", 0), evidence.get("through_seq"))}


def restore_snapshot(args, arm, manifest):
    if digest(args.snapshot) != manifest["snapshot_sha256"]:
        raise ValueError("源归档已更改")
    rc = run_process([str(args.restore_hook), str(args.snapshot), manifest["player"]], arm / "restore.log",
                     cwd=arm, env={**os.environ, "MC_API_BASE": args.api_base, "MC_PROXY": ""}, timeout=180)
    if rc:
        raise ValueError(f"恢复 hook 退出码 {rc}")
    if digest(args.snapshot) != manifest["snapshot_sha256"]:
        raise ValueError("恢复 hook 修改了源归档")


def run_arm(args, worktree, arm, manifest):
    result = {"comparison_issue": None}
    checkpoint = arm / "checkpoint.json"

    def reject(issue):
        result["comparison_issue"] = issue
        return result

    def phase(stage, config):
        data = run_phase(args, worktree, arm, stage, config)
        result[stage] = {k: v for k, v in data.items() if k != "timeline"}
        return data

    try:
        target = check_target(args)
        restore_snapshot(args, arm, manifest)
        if check_target(args) != target or checkpoint.exists():
            return reject("load_inputs_changed")
        result["bridge_target"] = target
        config = {**manifest, "checkpoint": str(checkpoint), "bridge_target": target}
        load = phase("load", config)
        if load["returncode"] != 0:
            return reject("load_process_failed")
        result["write_hits"] = hits(arm / "load", "C-260", WRITE_HIT)
        smelting = [r for r in load["timeline"] if r.get("skill") == "smelt_iron"]
        result["load_dispatch"] = [r for r in smelting if r["event"] == "skill_start"]
        marker = result["lease_started"] = next((r for r in smelting if r["event"] == "step" and
                                                 r.get("op") == "smelt_lease_started"), None)
        observed, end = load["evidence"], load["end"]
        if observed.get("issue"):
            return reject(observed["issue"])
        batch = observed.get("batch")
        slots = contents(observed.get("before_stop_window"), batch["station_kind"]) if batch else None
        if (marker is None or not batch or not all(marker["record"]["result"].get(k) == batch[k] for k in MARKER_FIELDS)
                or slots is None or sum(slots) != batch["count"] or end.get("deaths") != 0
                or end.get("stop_reason") != "pair_loaded"):
            return reject("no_verified_uncollected_lease")
        if not load["disconnected"]:
            return reject("load_disconnect_unconfirmed")
        if not checkpoint.is_file():
            return reject("checkpoint_missing")
        saved_bytes = checkpoint.read_bytes()
        (arm / "checkpoint-before-restart.json").write_bytes(saved_bytes)
        saved = result["checkpoint_before"] = checkpoint_leases(json.loads(saved_bytes), batch)
        if manifest["role"] == "card" and not (valid_saved_batch(saved, batch) and result["write_hits"]):
            return reject("checkpoint_batch_missing")
        if manifest["role"] == "base" and (saved or result["write_hits"]):
            return reject("baseline_has_checkpoint_lease")

        # API v1.3.21 §7: a new Client has no record of the prior disconnect.
        time.sleep(args.reconnect_seconds)
        if check_target(args) != target or checkpoint.read_bytes() != saved_bytes:
            return reject("restart_inputs_changed")
        if saved and not valid_saved_batch(saved, batch):
            return reject("checkpoint_batch_expired_before_restart")
        resume = phase("resume", {**config, "batch": batch, "world": observed["world"], "loaded_slots": slots,
                                  "loaded_ingots": observed["loaded_ingots"], "match_elapsed": end["elapsed_s"]})
        if resume["returncode"] != 0:
            return reject("resume_process_failed")
        result["restore_hits"] = hits(arm / "resume", "C-260", RESTORE_HIT)
        observed, end = resume["evidence"], resume["end"]
        if observed.get("issue"):
            return reject(observed["issue"])
        stop = end.get("stop_reason")
        expected = stop in {"pair_collected", "max_seconds_reached"} or (
            stop == "keyboard_interrupt" and "refill_prevented" in observed)
        if not resume["disconnected"] or end.get("deaths") != 0 or not expected:
            return reject("resume_end_unverified")
        if check_target(args) != target:
            return reject("bridge_target_changed")
        result["metrics"] = analyze_resume(resume["timeline"], rows(arm / "resume" / "http_tape.jsonl"), observed, batch)
        result["checkpoint_after"] = checkpoint_leases(read_json(checkpoint), batch)
        if result["metrics"]["outcome"] == "batch_not_verified":
            return reject("batch_not_verified")
        return result
    except ERRORS as exc:
        result["error"] = str(exc)
        return reject("arm_evidence_error")


def run_pair(args, root, trees, commits, meta):
    arms = {}
    for role, worktree in trees.items():
        if arms:
            time.sleep(args.reconnect_seconds)  # Dedicated account reused across arms too.
        arm = root / role
        arm.mkdir()
        config = {**meta, "role": role, "commit": commits[role]}
        arms[role] = {"commit": commits[role], **run_arm(args, worktree, arm, config)}
        write_json(arm / "report.json", arms[role])
    base, card = arms["base"], arms["card"]
    a, b = (arm.get("load", {}).get("evidence", {}) for arm in (base, card))
    starts_match = bool(a.get("start") and a["start"] == b.get("start") and a.get("world") == b.get("world")
                        and base.get("bridge_target") == card.get("bridge_target"))
    batches_match = bool(a.get("batch") and a["batch"] == b.get("batch"))
    pre_restart_ingots_match = a.get("loaded_ingots") is not None and a["loaded_ingots"] == b.get("loaded_ingots")
    comparable = (starts_match and batches_match and pre_restart_ingots_match
                  and all(arm["comparison_issue"] is None for arm in arms.values()))
    passed = (comparable and bool(card["restore_hits"]) and not card["checkpoint_after"]
              and card["metrics"]["outcome"] == "restored_and_collected")
    report = root / "report.json"
    write_json(report, {**meta, "arms": arms, "starts_match": starts_match, "batches_match": batches_match,
                        "pre_restart_ingots_match": pre_restart_ingots_match, "comparable": comparable, "passed": passed})
    print(report)
    return int(not passed)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("project", "base", "card", "snapshot", "restore-hook", "output"):
        parser.add_argument(f"--{name}", required=True, type=lambda value: Path(value).resolve())
    parser.add_argument("--isolated-local-target", action="store_true", required=True)
    parser.add_argument("--api-base", default=os.environ.get("MC_API_BASE", ""))
    parser.add_argument("--player", required=True)
    parser.add_argument("--origin", nargs=3, type=int, metavar=("X", "Y", "Z"), required=True)
    parser.add_argument("--load-seconds", type=int, default=600)
    parser.add_argument("--resume-seconds", type=int, default=180)
    parser.add_argument("--reconnect-seconds", type=int, default=MIN_RECONNECT_S)
    args = parser.parse_args(argv)
    args.api_base = args.api_base.rstrip("/")

    def git(tree, *parts):
        return subprocess.check_output(["git", "--no-optional-locks", "-C", str(tree), *parts], encoding="utf-8").strip()

    with socket.socket(socket.AF_UNIX) as lock:
        try:
            vars(args).update(rcon_config(args.api_base))
            if (not re.fullmatch(r"[A-Za-z0-9_]{2,16}", args.player) or not -40 <= args.origin[1] <= 315
                    or min(args.load_seconds, args.resume_seconds) <= 0 or args.reconnect_seconds < MIN_RECONNECT_S):
                raise ValueError("需要有效角色、夹具高度、阶段预算和至少 31 秒的重连间隔")
            trees = {"base": args.base, "card": args.card}
            commits = {role: git(tree, "rev-parse", "HEAD") for role, tree in trees.items()}
            if (git(args.card, "rev-list", "--parents", "-n", "1", "HEAD").split() != [commits["card"], commits["base"]]
                    or not git(args.card, "show", "-s", "--format=%s", "HEAD").startswith("card: C-260 ")):
                raise ValueError("需要 C-260 的单卡提交及其直接父提交")
            for tree in trees.values():
                if git(tree, "status", "--porcelain", "--", "code/mcagent"):
                    raise ValueError(f"运行时代码有未提交改动: {tree}")
            if not args.restore_hook.is_file() or not os.access(args.restore_hook, os.X_OK):
                raise ValueError("恢复 hook 必须可执行")
            lock.bind(f"\0mcagent-furnace-resume-{args.rcon_port}")  # Independent of output path.
            sha = digest(args.snapshot)
            root = args.output / "furnace-resume" / sha
            root.mkdir(parents=True, exist_ok=False)
        except ERRORS as exc:
            parser.exit(2, f"C-270: {exc}\n")

        meta = {"source": "local-target", "scene": "iron_vein", "world_snapshot_id": f"iron_vein-sha256-{sha}",
                "snapshot_sha256": sha, "player": args.player, "origin": args.origin, "api_base": args.api_base,
                "load_seconds": args.load_seconds, "resume_seconds": args.resume_seconds,
                "reconnect_seconds": args.reconnect_seconds}
        return run_pair(args, root, trees, commits, meta)


if __name__ == "__main__":
    raise SystemExit(main())
