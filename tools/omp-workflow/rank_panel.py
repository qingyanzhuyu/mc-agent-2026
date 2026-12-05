#!/usr/bin/env python3
"""12-05 正式赛：独立排行榜前端（端口 8801）。

只读官方公开积分榜接口与本地 rank_watch.jsonl，不修改 match_panel.py，不碰 bot 进程。
对官方接口强制缓存 >= 125 秒（满足轮询间隔 >= 2 分钟要求），并使用非 Python User-Agent。
"""
from __future__ import annotations

import argparse
import json
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

API_URL = "https://mc-panel.windywindie.top/api/public/scores"
USER_AGENT = "curl/8.10.1"
ME_KEY = "survivaltest2:SaQWuraba_eMa_ds"
from _root import MATCH as DEFAULT_MATCH_ROOT
HTML_PATH = Path(__file__).resolve().parent / "rank_panel.html"
MIN_FETCH_INTERVAL_S = 125

TOOL_MAX_DURABILITY = {
    "wooden": 59,
    "stone": 131,
    "iron": 250,
    "golden": 32,
    "diamond": 1561,
    "netherite": 2031,
}


def _tool_max_durability(name: str) -> int | None:
    if not any(t in name for t in ("pickaxe", "axe", "sword", "shovel", "hoe")):
        return None
    for prefix, val in TOOL_MAX_DURABILITY.items():
        if name.startswith(prefix + "_"):
            return val
    return None


def _tail_jsonl(path: Path, max_bytes: int = 512 * 1024) -> list[dict]:
    try:
        size = path.stat().st_size
    except OSError:
        return []
    start = max(0, size - max_bytes)
    try:
        with path.open("rb") as f:
            if start > 0:
                f.seek(start)
                f.readline()  # drop partial first line
            raw = f.read().decode("utf-8", errors="replace")
    except OSError:
        return []
    out = []
    for ln in raw.splitlines():
        if not ln.strip():
            continue
        try:
            out.append(json.loads(ln))
        except ValueError:
            continue
    return out


class BotLiveReader:
    """Read local match run-* telemetry and memo.json without calling any game API."""

    def __init__(self, match_root: Path):
        self.match_root = match_root
        self._lock = threading.Lock()
        self._memo_at = 0.0
        self._memo_summary: dict = {}

    def _read_memo_summary(self) -> dict:
        now = time.time()
        with self._lock:
            if self._memo_summary and now - self._memo_at < 15:
                return self._memo_summary
        p = self.match_root / "memo.json"
        summary: dict = {}
        try:
            memo = json.loads(p.read_text(encoding="utf-8"))
            counts: dict[str, int] = {}
            for r in memo.get("resources", []):
                if not isinstance(r, dict):
                    continue
                cat = r.get("category") or ""
                if cat in ("diamond_ore", "deepslate_diamond_ore", "iron_ore", "coal_ore", "lava", "water"):
                    counts[cat] = counts.get(cat, 0) + 1
            summary = {
                "diamondNodes": counts.get("diamond_ore", 0) + counts.get("deepslate_diamond_ore", 0),
                "ironNodes": counts.get("iron_ore", 0),
                "coalNodes": counts.get("coal_ore", 0),
                "lavaNodes": counts.get("lava", 0),
                "waterNodes": counts.get("water", 0),
                "landmarkKinds": list((memo.get("landmarks", {}).get("overworld") or {}).keys()),
                "beds": len(memo.get("respawn_beds", []) or []),
            }
        except Exception:
            summary = {}
        with self._lock:
            self._memo_summary = summary
            self._memo_at = now
        return summary

    def read(self) -> dict:
        runs = sorted(p for p in self.match_root.glob("run-*") if p.is_dir())
        if not runs:
            return {"ok": False, "error": "尚无 run-* 目录"}
        run_dir = runs[-1]
        hb = {}
        try:
            hb = json.loads((run_dir / "heartbeat.json").read_text(encoding="utf-8"))
        except Exception:
            pass

        versions = sorted(p.name for p in (self.match_root / "versions").glob("fix-*") if p.is_dir()) if (self.match_root / "versions").is_dir() else []

        # Read status & inventory from http_tape tail (expand window if inventory wasn't recent)
        tape_path = run_dir / "http_tape.jsonl"
        last_status, last_inv = None, None
        for limit in (512 * 1024, 4 * 1024 * 1024):
            rows = _tail_jsonl(tape_path, max_bytes=limit)
            for rec in rows:
                path_name = rec.get("path")
                res = rec.get("result")
                if not isinstance(res, dict):
                    continue
                if path_name == "status" and res.get("ready") is True:
                    last_status = res
                elif path_name == "inventory" and "items" in res:
                    last_inv = res
            if last_status and last_inv:
                break

        items: dict[str, int] = {}
        tools: list[dict] = []
        if last_inv:
            for x in last_inv.get("items", []):
                name = x.get("name") or ""
                cnt = int(x.get("count") or 0)
                if not name or cnt <= 0:
                    continue
                items[name] = items.get(name, 0) + cnt
                if (max_dur := _tool_max_durability(name)) is not None:
                    used = x.get("durability_used") or 0
                    tools.append({
                        "name": name,
                        "used": used,
                        "max": max_dur,
                        "left": max(0, max_dur - used),
                    })

        # Read timeline milestones
        tl_path = run_dir / "timeline.jsonl"
        events = _tail_jsonl(tl_path, max_bytes=1024 * 1024)
        last_obj = None
        last_skill = None
        milestones: list[dict] = []
        last_step = None
        for ev in events:
            kind = ev.get("event")
            if kind == "objective_decision":
                last_obj = ev
            elif kind == "skill_start":
                last_skill = ev
            if kind in ("objective_decision", "skill_start", "skill_end", "brake_response", "advancement"):
                milestones.append(ev)
            elif kind == "step":
                last_step = ev

        return {
            "ok": True,
            "now": time.time(),
            "run": run_dir.name,
            "latestVersion": versions[-1] if versions else "–",
            "heartbeat": hb,
            "status": {
                "pos": last_status.get("pos") if last_status else (last_step.get("pos") if last_step else None),
                "hp": last_status.get("health") if last_status else (last_step.get("hp") if last_step else None),
                "food": last_status.get("food") if last_status else (last_step.get("food") if last_step else None),
                "tod": last_status.get("time_of_day") if last_status else None,
                "isDay": last_status.get("is_day") if last_status else None,
                "dimension": last_status.get("dimension") if last_status else None,
                "inWater": last_status.get("in_water") if last_status else None,
                "nearestHostile": last_status.get("nearest_hostile") if last_status else None,
            },
            "inventory": items,
            "tools": tools,
            "objective": last_obj,
            "skillStart": last_skill,
            "lastStep": last_step,
            "milestones": milestones[-15:][::-1],
            "memo": self._read_memo_summary(),
        }


class ScoreCache:
    """Thread-safe upstream leaderboard cache with minimum fetch interval."""

    def __init__(self, match_root: Path, min_interval: int = MIN_FETCH_INTERVAL_S):
        self.match_root = match_root
        self.min_interval = min_interval
        self._lock = threading.Lock()
        self._last_fetch_at = 0.0
        self._last_ok_at = 0.0
        self._last_error: str | None = None
        self._raw_result: dict | None = None

    def _fetch_upstream(self) -> dict:
        req = urllib.request.Request(
            API_URL,
            headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=20) as resp:
            data = json.load(resp)
        return data.get("result") or {}

    def get_snapshot(self) -> dict:
        now = time.time()
        with self._lock:
            should_fetch = self._raw_result is None or (now - self._last_fetch_at >= self.min_interval)
            if should_fetch:
                self._last_fetch_at = now
                try:
                    self._raw_result = self._fetch_upstream()
                    self._last_ok_at = time.time()
                    self._last_error = None
                except Exception as exc:
                    self._last_error = f"{type(exc).__name__}: {exc}"
            raw = self._raw_result
            last_fetch_at = self._last_fetch_at
            last_ok_at = self._last_ok_at
            last_error = self._last_error

        history = self._read_history()
        return self._build_payload(raw, history, last_fetch_at, last_ok_at, last_error)

    def _read_history(self, limit: int = 500) -> list[dict]:
        p = self.match_root / "rank_watch.jsonl"
        try:
            lines = p.read_text(encoding="utf-8").splitlines()
        except OSError:
            return []
        out = []
        for ln in lines[-limit:]:
            if not ln.strip():
                continue
            try:
                out.append(json.loads(ln))
            except ValueError:
                continue
        return out

    def _build_payload(
        self,
        raw: dict | None,
        history: list[dict],
        last_fetch_at: float,
        last_ok_at: float,
        last_error: str | None,
    ) -> dict:
        if not raw:
            return {
                "ok": False,
                "error": last_error or "no data",
                "meKey": ME_KEY,
                "lastOkAt": last_ok_at,
                "nextFetchIn": max(0, round(self.min_interval - (time.time() - last_fetch_at))),
                "history": history,
            }

        players = [p for p in raw.get("players", []) if isinstance(p, dict)]
        official = [p for p in players if p.get("role") == "official_bot"]

        def sort_key(p: dict):
            return (-p.get("rawScore", 0), p.get("lastScoredAt") or 9e18, p.get("teamName") or "")

        harness = sorted([p for p in official if p.get("track") == "harness"], key=sort_key)
        model = sorted([p for p in official if p.get("track") == "model"], key=sort_key)

        for idx, p in enumerate(harness, 1):
            p = dict(p)
            p["trackRank"] = idx
            harness[idx - 1] = p

        for idx, p in enumerate(model, 1):
            p = dict(p)
            p["trackRank"] = idx
            model[idx - 1] = p

        return {
            "ok": True,
            "error": last_error,
            "meKey": ME_KEY,
            "generatedAt": raw.get("generatedAt"),
            "lastOkAt": last_ok_at,
            "nextFetchIn": max(0, round(self.min_interval - (time.time() - last_fetch_at))),
            "competition": raw.get("competition"),
            "rules": raw.get("rules"),
            "catalog": raw.get("catalog", []),
            "harness": harness,
            "model": model,
            "history": history,
        }


def serve(cache: ScoreCache, live_reader: BotLiveReader, port: int):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, code: int, body: bytes, ctype: str = "application/json; charset=utf-8"):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path.startswith("/api/rank"):
                try:
                    payload = json.dumps(cache.get_snapshot(), ensure_ascii=False).encode("utf-8")
                    self._send(200, payload)
                except Exception as exc:
                    self._send(500, json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False).encode("utf-8"))
            elif self.path.startswith("/api/bot_live"):
                try:
                    payload = json.dumps(live_reader.read(), ensure_ascii=False).encode("utf-8")
                    self._send(200, payload)
                except Exception as exc:
                    self._send(500, json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False).encode("utf-8"))
            elif self.path in ("/", "/index.html"):
                self._send(200, HTML_PATH.read_bytes(), "text/html; charset=utf-8")
            else:
                self._send(404, b'{"error":"not found"}')

    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", type=int, default=8801)
    ap.add_argument("--match-root", type=Path, default=DEFAULT_MATCH_ROOT)
    args = ap.parse_args()
    root = args.match_root.resolve()
    cache = ScoreCache(root)
    live_reader = BotLiveReader(root)
    print(f"排行榜页面：http://127.0.0.1:{args.port} （历史数据 {args.match_root}）", flush=True)
    serve(cache, live_reader, args.port)


if __name__ == "__main__":
    main()
