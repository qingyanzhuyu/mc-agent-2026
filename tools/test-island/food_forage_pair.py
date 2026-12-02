#!/usr/bin/env python3
"""Compare two ordinary campaigns restored from one local food-shortage snapshot."""
import argparse
import hashlib
from http.client import HTTPConnection, HTTPException
import json
import os
from pathlib import Path
import signal
import subprocess
from urllib.parse import urlsplit

from food_forage_evidence import read_arm
from food_forage_scene import LOCAL_ADDRESSES, SCENES, mark_hit, validate_site, verify_scene
from rcon_ctl import RconClient, RconError


def require_local_api(base, rcon_host):
    url = urlsplit(base)
    if (url.scheme != "http" or url.hostname not in LOCAL_ADDRESSES or url.username is not None
            or url.path not in ("/api/v1", "/api/v1/") or url.query or url.fragment or rcon_host not in LOCAL_ADDRESSES):
        raise ValueError("API and RCON must use numeric loopback addresses; official endpoints are forbidden")
    if url.port == 0:
        raise ValueError("invalid local API port")
    return url


def verify_bridge(url, player):
    # No redirects, proxies or credentials for this identity/backend check.
    conn = HTTPConnection(url.hostname, url.port, timeout=3)
    try:
        conn.request("GET", "/healthz")
        reply = conn.getresponse()
        data = json.loads(reply.read(65536)) if reply.status == 200 else {}
    except HTTPException as exc:
        raise ValueError("invalid local bridge /healthz response") from exc
    finally:
        conn.close()
    if not isinstance(data, dict) or data.get("ok") is not True or data.get("mc_version") != "1.21.11":
        raise ValueError("requires the local Minecraft 1.21.11 bridge")
    target = data.get("mc_target")
    if not isinstance(target, str) or target.rpartition(":")[0].strip("[]") not in LOCAL_ADDRESSES:
        raise ValueError("bridge backend must also be on numeric loopback")
    bots = data.get("active_bots")
    if (not isinstance(bots, list) or len(bots) != 1 or not isinstance(bots[0], dict)
            or bots[0].get("username") != player or bots[0].get("ready") is not True or bots[0].get("busy") is not None):
        raise ValueError(f"restore hook must leave only {player} ready and idle on a dedicated bridge")


def _digest(archive):
    with archive.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def run_process(cmd, *, cwd, env, log, timeout):
    with log.open("w", encoding="utf-8") as stream, subprocess.Popen(
            cmd, cwd=cwd, env=env, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True) as process:
        try:
            return process.wait(timeout=timeout)
        except (KeyboardInterrupt, subprocess.TimeoutExpired):
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            raise


def _arm(args, workspace, run_dir, meta, url, rcon_args, env):
    run_dir.mkdir()
    result = {"run_dir": str(run_dir), "returncode": None}
    try:
        if _digest(args.snapshot) != meta["snapshot_sha256"]:
            raise ValueError("archive digest mismatch before restore")
        code = run_process([str(args.restore_hook), str(args.snapshot), args.player], cwd=args.project,
                           env=env, log=run_dir / "restore.log", timeout=300)
        if code:
            raise ValueError(f"restore hook exited {code}")
        if _digest(args.snapshot) != meta["snapshot_sha256"]:
            raise ValueError("archive digest mismatch after restore")
        verify_bridge(url, args.player)
        with RconClient(*rcon_args) as rcon:
            result["prepared"] = verify_scene(rcon.command, args.scene, args.player, args.origin)
        _write_json(run_dir / "prepared.json", {**meta, **result["prepared"]})
        mark_hit(f"逐臂核验快照后的缺粮起点：{args.scene}")
    except (ValueError, OSError, RconError, subprocess.TimeoutExpired) as exc:
        return {**result, "invalid_reason": f"restore/preflight: {exc}"}

    code_dir = workspace / "code"
    command = ["uv", "run", "--project", str(args.project), "python", "-m", "mcagent.loop",
               "--mode", "campaign", "--strategy", "rule", "--min-verified", "offline", "--local-target", "--soak",
               "--disconnect-on-exit", "--stop-on-death", "--user", args.player, "--world-snapshot", meta["world_snapshot_id"],
               "--run-dir", str(run_dir), "--max-seconds", str(args.seconds)]
    try:
        result["returncode"] = code = run_process(command, cwd=code_dir, env={**env, "PYTHONPATH": str(code_dir)},
                                                 log=run_dir / "out.log", timeout=args.seconds + 90)
        if code:
            raise ValueError(f"campaign exited {code}")
        return {**result, **read_arm(run_dir, args.scene, meta["world_snapshot_id"], args.player,
                                     args.origin, args.api_base.rstrip("/"), args.seconds)}
    except (ValueError, OSError, KeyError, TypeError, subprocess.TimeoutExpired) as exc:
        return {**result, "invalid_reason": f"campaign/evidence: {exc}"}


def compare(arms):
    errors = {role: arm["invalid_reason"] for role, arm in arms.items() if "invalid_reason" in arm}
    if not errors:
        for key in ("prepared", "start"):
            if arms["base"][key] != arms["card"][key]:
                errors[key] = "arms disagree on verified starting state"
    if errors:
        return {"comparison": "invalid", "invalid_reasons": errors}, 2
    acceptance = {role: arm["acceptance"] for role, arm in arms.items()}
    return {"comparison": "comparable", "acceptance": acceptance}, int(acceptance["card"] != "passed")


def run_pair(args):
    host = os.environ.get("RCON_HOST", "127.0.0.1")
    url = require_local_api(args.api_base, host)
    rcon_args = (host, int(os.environ.get("RCON_PORT", "25575")), os.environ.get("RCON_PASS"))
    validate_site(args.player, args.origin)
    if not rcon_args[-1]:
        raise ValueError("RCON_PASS is required for fixture verification")
    if args.base == args.card or args.seconds <= 0:
        raise ValueError("use two distinct worktrees and positive --seconds")
    if {"main", "exp", "seg", "reports"}.intersection(args.output.parts):
        raise ValueError("use a separate output directory, not the cold-start or segment report trees")
    for worktree in (args.base, args.card):
        if not (worktree / "code" / "mcagent" / "loop" / "__main__.py").is_file():
            raise ValueError(f"missing campaign entry point: {worktree}")
    if not args.restore_hook.is_file() or not os.access(args.restore_hook, os.X_OK):
        raise ValueError("--restore-hook must be an executable file")
    digest = _digest(args.snapshot)
    pair_dir = args.output / args.scene / digest
    pair_dir.mkdir(parents=True, exist_ok=False)
    api_base = args.api_base.rstrip("/")
    meta = {"source": "local-target", "scene": args.scene, "snapshot_sha256": digest,
            "world_snapshot_id": f"{args.scene}-sha256-{digest}", "seconds": args.seconds, "player": args.player,
            "origin": list(args.origin), "api_base": api_base}
    env = {**os.environ, "MC_API_BASE": api_base, "MC_USER": args.player, "MC_PASS": "localdev",
           "MC_PROXY": "", "MC_TOKEN_FILE": "", "PYTHONDONTWRITEBYTECODE": "1"}
    env.pop("MCAGENT_CARD_HITS", None)
    arms = {role: _arm(args, worktree, pair_dir / role, meta, url, rcon_args, env)
            for role, worktree in (("base", args.base), ("card", args.card))}
    comparison, status = compare(arms)
    report = pair_dir / "report.json"
    _write_json(report, {**meta, **comparison, **arms})
    if comparison["comparison"] == "comparable":
        mark_hit(f"同快照缺粮配对生成阶段证据：{args.scene}")
    return report, status


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scene", choices=SCENES, required=True)
    for name in ("base", "card", "project", "snapshot", "restore-hook", "output"):
        p.add_argument(f"--{name}", type=lambda path: Path(path).resolve(), required=True)
    p.add_argument("--player", required=True)
    p.add_argument("--origin", nargs=3, type=int, metavar=("X", "Y", "Z"), required=True)
    p.add_argument("--api-base", default=os.environ.get("MC_API_BASE", ""))
    p.add_argument("--seconds", type=int, default=180)
    return p


def main(argv=None):
    p = parser()
    try:
        path, status = run_pair(p.parse_args(argv))
    except (ValueError, OSError) as exc:
        p.exit(2, f"food forage pair rejected: {exc}\n")
    print(path)
    return status


if __name__ == "__main__":
    raise SystemExit(main())
