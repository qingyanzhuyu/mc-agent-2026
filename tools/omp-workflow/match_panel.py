#!/usr/bin/env python3
"""比赛实时监督前端（12-05）：浏览器打开 http://127.0.0.1:8800 看比赛。

只读比赛目录（match_run 的 --run-root）和卡片流水线，不连官方服务器、不碰 bot 进程。
唯一会写的是「提交修复卡」：往卡片队列加一张加急卡，由 Codex 执行者写、门禁过了由 match_fix.py 合进比赛分支待换。
卡里只能写通用规则的修法，不能写「去某个坐标」这类人工指挥（比赛规则禁止代打）。

用法：
  python3 match_panel.py --root <比赛目录> --ends-at 2026-12-05T22:00:00+08:00 [--port 8800]
  测试：--root 指向挂机的 main 目录也能看（会跟最新的段目录）。
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import re
import sys
import threading
import time
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cards  # noqa: E402
from match_watch import find_loop  # noqa: E402

from _root import SOAK as S
HTML = Path(__file__).resolve().parent / "match_panel.html"
MATCH_SECONDS = 8 * 3600
WAIT_SKILLS = ("night_shelter", "smelt", "sleep")


def jload(p: Path, default=None):
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def jlines(p: Path, tail_bytes: int = 200_000) -> list[dict]:
    try:
        size = p.stat().st_size
        with p.open("rb") as f:
            f.seek(max(0, size - tail_bytes))
            raw = f.read()
    except OSError:
        return []
    out = []
    for ln in raw.splitlines()[1 if size > tail_bytes else 0:]:
        try:
            out.append(json.loads(ln))
        except ValueError:
            pass
    return out


class RunCache:
    """一个运行目录的 timeline 增量读。"""

    def __init__(self, d: Path):
        self.d = d
        self.off = 0
        self.t0 = None
        self.events: collections.deque = collections.deque(maxlen=20000)
        self.score: list[tuple[float, float]] = []
        self.score_off = 0

    def poll(self):
        p = self.d / "timeline.jsonl"
        try:
            with p.open("rb") as f:
                f.seek(self.off)
                chunk = f.read()
        except OSError:
            return
        cut = chunk.rfind(b"\n")
        if cut < 0:
            return
        self.off += cut + 1
        for ln in chunk[:cut].splitlines():
            try:
                e = json.loads(ln)
            except ValueError:
                continue
            if e.get("event") == "run_start" and isinstance(e.get("t"), (int, float)):
                self.t0 = e["t"]
            el = e.get("elapsed_s")
            if self.t0 is not None and isinstance(el, (int, float)):
                e["_w"] = self.t0 + el
            self.events.append(e)
        # 分数曲线
        p = self.d / "progress_curve.jsonl"
        try:
            with p.open("rb") as f:
                f.seek(self.score_off)
                chunk = f.read()
        except OSError:
            return
        cut = chunk.rfind(b"\n")
        if cut >= 0 and self.t0 is not None:
            self.score_off += cut + 1
            for ln in chunk[:cut].splitlines():
                try:
                    r = json.loads(ln)
                except ValueError:
                    continue
                s, el = r.get("server_score_v2"), r.get("elapsed_s")
                if isinstance(s, (int, float)) and isinstance(el, (int, float)) and s > 0:
                    self.score.append((self.t0 + el, s))


class Panel:
    def __init__(self, root: Path, ends_at: float | None):
        self.root = root
        self.ends_at = ends_at
        self.runs: dict[Path, RunCache] = {}
        self.lock = threading.Lock()
        self.adv_cache: tuple[float, list] = (0.0, [])

    def run_dirs(self) -> list[Path]:
        ds = [p.parent for p in self.root.glob("*/timeline.jsonl")]
        return sorted(ds, key=lambda d: (d / "timeline.jsonl").stat().st_mtime)

    def advancements(self, d: Path) -> list[dict]:
        tape = d / "http_tape.jsonl"
        try:
            mt = tape.stat().st_mtime
        except OSError:
            return self.adv_cache[1]
        if mt == self.adv_cache[0]:
            return self.adv_cache[1]
        try:
            size = tape.stat().st_size
            with tape.open("rb") as f:
                f.seek(max(0, size - 6_000_000))
                raw = f.read()
        except OSError:
            return self.adv_cache[1]
        i = raw.rfind(b'"path": "advancements"')
        if i < 0:
            return self.adv_cache[1]
        s = raw.rfind(b"\n", 0, i) + 1
        e = raw.find(b"\n", i)
        try:
            r = json.loads(raw[s:e if e > 0 else None]).get("result") or {}
        except ValueError:
            return self.adv_cache[1]
        out = []
        for a in r.get("advancements") or []:
            if a.get("status") == "completed" and "recipes/" not in a.get("id", ""):
                out.append({"id": a["id"].removeprefix("minecraft:"), "at": (a.get("completed_at") or 0) / 1000})
        out.sort(key=lambda a: -a["at"])
        self.adv_cache = (mt, out)
        return out

    def snapshot(self) -> dict:
        with self.lock:
            return self._snapshot()

    def _snapshot(self) -> dict:
        now = time.time()
        dirs = self.run_dirs()
        recent = dirs[-12:]
        for d in recent:
            self.runs.setdefault(d, RunCache(d)).poll()
        cur = self.runs.get(dirs[-1]) if dirs else None
        out: dict = {"now": now, "root": str(self.root)}
        if self.ends_at:
            out["clock"] = {"ends_at": self.ends_at, "remaining": self.ends_at - now,
                            "elapsed": MATCH_SECONDS - (self.ends_at - now)}
        # 分数曲线（所有运行目录拼起来）
        pts = sorted(p for d in recent for p in self.runs[d].score)
        out["score_series"] = pts[-600:]
        out["score"] = pts[-1][1] if pts else None
        if pts:
            last_up = next((t for (t, s), (_, s0) in zip(reversed(pts), reversed([(0, -1)] + pts[:-1])) if s != s0), pts[0][0])
            out["score_since"] = now - last_up
        if cur is None:
            out["alerts"] = [{"lvl": "warn", "msg": "还没找到运行目录（比赛还没开始？）"}]
            return out
        ev = list(cur.events)
        hb = jload(cur.d / "heartbeat.json", {}) or {}
        out["run"] = {"dir": cur.d.name, "runs": len(dirs), "heartbeat_age": now - hb["time"] if hb.get("time") else None,
                      "online_since": hb.get("online_at"), "git": next((e.get("git") for e in ev if e.get("event") == "run_start"), None)}
        # 状态
        st = {}
        for e in reversed(ev):
            if e.get("event") == "step" and e.get("pos"):
                st = {"pos": e.get("pos"), "hp": e.get("hp"), "food": e.get("food"), "at": e.get("_w")}
                break
        cur_skill = None
        for e in reversed(ev):
            if e.get("event") == "skill_end":
                break
            if e.get("event") == "skill_start":
                cur_skill = {"skill": e.get("skill"), "since": e.get("_w"), "reason": (e.get("reason") or "")[:120]}
                break
        goal = next(({"goal": e.get("goal_id"), "source": e.get("source"), "why": (e.get("why") or "")[:120], "at": e.get("_w")}
                     for e in reversed(ev) if e.get("event") == "objective_decision" and e.get("goal_id")), None)
        last_action = next((e.get("_w") for e in reversed(ev) if e.get("event") in ("step", "skill_start", "skill_end") and e.get("_w")), None)
        out["bot"] = {**st, "skill": cur_skill, "goal": goal, "last_action_age": now - last_action if last_action else None}
        # 近 30 分钟：时间去向、失败、技能结果
        win = [e for d in recent for e in self.runs[d].events if (e.get("_w") or 0) > now - 1800]
        win.sort(key=lambda e: e.get("_w") or 0)
        spent, starts, fails, ends = collections.Counter(), {}, collections.Counter(), []
        for e in win:
            if e.get("event") == "skill_start":
                starts[e.get("skill")] = e["_w"]
            elif e.get("event") == "skill_end":
                s = e.get("skill")
                if s in starts:
                    spent[s] += e["_w"] - starts.pop(s)
                ok = e.get("outcome") in ("completed", "success")
                ends.append({"at": e["_w"], "skill": s, "ok": ok, "outcome": e.get("outcome"), "msg": (e.get("error_msg") or "")[:90]})
                if not ok:
                    fails[f"{s}：{re.sub(r'[-0-9.]+', '#', (e.get('error_msg') or e.get('outcome') or ''))[:60]}"] += 1
        busy = sum(spent.values())
        span = min(1800, max(1, now - (win[0]["_w"] if win else now)))
        out["time30"] = {"span": span, "idle": max(0.0, 1 - busy / span),
                         "skills": [[k, v] for k, v in spent.most_common(8)]}
        out["fails30"] = fails.most_common(8)
        out["ends"] = ends[-20:][::-1]
        out["deaths"] = [{"at": e.get("_w"), "pos": e.get("death_pos"), "cause": e.get("cause")}
                         for d in recent for e in self.runs[d].events if e.get("event") == "death_recovered"][-10:][::-1]
        # 报警
        alerts = []
        if out["run"]["heartbeat_age"] and out["run"]["heartbeat_age"] > 120:
            alerts.append({"lvl": "bad", "msg": f"心跳 {int(out['run']['heartbeat_age'])} 秒没更新：程序可能卡住或掉线（守护 180 秒会重启）"})
        la = out["bot"]["last_action_age"]
        lim = 240 if cur_skill and str(cur_skill.get("skill") or "").startswith(WAIT_SKILLS) else 120
        if la and la > lim:
            alerts.append({"lvl": "bad", "msg": f"疑似卡死：{int(la)} 秒没有任何动作（{(cur_skill or {}).get('skill') or '技能之间'}）"})
        sigs = [f"{e['skill']}:{e['msg'][:30]}" for e in ends[::-1] if not e["ok"] and e["at"] > now - 300]
        laps, cyc = find_loop(sigs)
        if laps >= 4 and cyc:
            alerts.append({"lvl": "warn", "msg": f"回环：5 分钟内同一组失败绕了 {laps} 圈 → {' → '.join(cyc)}"})
        n5 = len([e for e in ends if e["at"] > now - 300])
        if n5 >= 150:
            alerts.append({"lvl": "warn", "msg": f"技能空转：5 分钟内技能起停 {n5} 次"})
        if out.get("score_since") and out["score_since"] > 45 * 60:
            alerts.append({"lvl": "warn", "msg": f"分数 {int(out['score_since'] // 60)} 分钟没涨"})
        if out["deaths"] and out["deaths"][0]["at"] and now - out["deaths"][0]["at"] < 600:
            alerts.append({"lvl": "bad", "msg": f"10 分钟内死过：{out['deaths'][0].get('cause') or '原因未知'}"})
        if out["time30"]["idle"] > 0.35 and span > 600:
            alerts.append({"lvl": "warn", "msg": f"近 30 分钟 {out['time30']['idle']:.0%} 的时间没有技能在跑"})
        out["alerts"] = alerts
        # 成就
        out["advancements"] = self.advancements(cur.d)[:40]
        # 守护：事故、换版本、token
        out["incidents"] = jlines(self.root / "incidents.jsonl", 20000)[-10:][::-1]
        out["handoffs"] = jlines(self.root / "handoffs.jsonl", 20000)[-10:][::-1]
        staged = self.root / "staged" / "VERSION"
        vers = sorted((self.root / "versions").glob("*"), key=lambda p: p.stat().st_mtime) if (self.root / "versions").is_dir() else []
        out["versions"] = {"staged": staged.read_text().strip() if staged.is_file() else None,
                           "archived": [v.name for v in vers][-8:][::-1],
                           "live": (out["handoffs"][0].get("version") if out["handoffs"] else "开赛版本")}
        try:
            out["tokens"] = (self.root / "llm-tokens").read_text().strip()[:40]
        except OSError:
            out["tokens"] = None
        # 热修流水线
        db = cards.load(S)
        pipe = collections.defaultdict(list)
        for c in db.values():
            if isinstance(c, dict) and c.get("status") in ("queued", "building", "merge", "held"):
                pipe[c["status"]].append({"id": c["id"], "title": (c.get("title") or "")[:70], "pri": c.get("priority"),
                                          "reason": (c.get("reason") or "")[:60]})
        for v in pipe.values():
            v.sort(key=lambda c: int(c.get("pri") or 50))
        fx = jload(S / "match_fix.json", {}) or {}
        out["pipeline"] = {k: pipe.get(k, []) for k in ("queued", "building", "merge", "held")}
        out["fix"] = {"log": (fx.get("log") or [])[-12:][::-1], "staged": fx.get("staged"), "pending": fx.get("pending_cards"),
                      "updated_age": now - fx["updated_at"] if fx.get("updated_at") else None}
        return out


def add_card(form: dict) -> str:
    title = (form.get("title") or "").strip()
    why = (form.get("why") or "").strip()
    change = (form.get("change") or "").strip() or "按 why 里描述的现象查清根因并修掉；只改通用规则，不写死坐标，不做人工指挥。"
    if not title or not why:
        raise ValueError("标题和现象都要填")
    try:
        pri = int(form.get("priority") or -30)
    except ValueError:
        pri = -30
    card = {"title": f"【比赛热修】{title}"[:120], "layer": "bug", "change": change, "why": why,
            "expect": (form.get("expect") or "").strip() or "比赛里这个现象不再出现，分数不受影响",
            "test": "补一个能重现这个现象的离线单测；只跑相关单测和一次全量单测，全绿再交",
            "files": [f.strip() for f in (form.get("files") or "code/mcagent/skills,code/mcagent/loop,code/tests").split(",") if f.strip()],
            "priority": pri}
    msg = cards.add(S, "main", card)
    cid = re.search(r"C-\d+", msg)[0]
    with cards.locked(S):
        cards.put(S, {"id": cid, "direct": True, "kind": "bug", "ab_first": True}, "main")
    return msg


def serve(panel: Panel, port: int):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, body: bytes, ctype="application/json; charset=utf-8"):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path.startswith("/api/state"):
                try:
                    body = json.dumps(panel.snapshot(), ensure_ascii=False, default=str).encode()
                    self._send(200, body)
                except Exception as x:  # 读文件出错也要让页面能显示
                    self._send(500, json.dumps({"error": str(x)[:300]}, ensure_ascii=False).encode())
            elif self.path in ("/", "/index.html"):
                self._send(200, HTML.read_bytes(), "text/html; charset=utf-8")
            else:
                self._send(404, b"{}")

        def do_POST(self):
            if self.path != "/api/card":
                return self._send(404, b"{}")
            try:
                n = int(self.headers.get("Content-Length") or 0)
                form = json.loads(self.rfile.read(min(n, 100_000)) or b"{}")
                msg = add_card(form)
                self._send(200, json.dumps({"ok": True, "msg": msg}, ensure_ascii=False).encode())
            except Exception as x:
                self._send(400, json.dumps({"ok": False, "msg": str(x)[:300]}, ensure_ascii=False).encode())

    ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True, help="比赛目录（match_run 的 --run-root）")
    ap.add_argument("--ends-at", help="比赛结束时刻，带时区，例如 2026-12-05T22:00:00+08:00")
    ap.add_argument("--port", type=int, default=8800)
    ap.add_argument("--dump", action="store_true", help="只打印一次数据（调试用）")
    a = ap.parse_args()
    ends = datetime.fromisoformat(a.ends_at).timestamp() if a.ends_at else None
    panel = Panel(a.root.resolve(), ends)
    if a.dump:
        print(json.dumps(panel.snapshot(), ensure_ascii=False, default=str, indent=1)[:6000])
        return
    print(f"比赛监督页面：http://127.0.0.1:{a.port}  （比赛目录 {a.root}）", flush=True)
    serve(panel, a.port)


if __name__ == "__main__":
    main()
