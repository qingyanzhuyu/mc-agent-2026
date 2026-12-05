#!/usr/bin/env python3
"""一体化前端：每个角色在干什么 + 卡片 + 常驻挂机 + 每个 bot 在服务器里的状态。只读，只监听本机。
  panel.py <会话目录> [--port 8799] [--gateway http://127.0.0.1:8787]
bot 详情复用仓库 tools/agent-console 的解析器（轨迹、技能、事件、异常包）。"""
import argparse
import collections
import json
import os
import subprocess
import sys
import threading
import time
import urllib.request
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import cards

sys.dont_write_bytecode = True
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("session")
ap.add_argument("--port", type=int, default=8799)
ap.add_argument("--gateway", default="http://127.0.0.1:8787")
ap.add_argument("--omp-sessions", default=str(Path.home() / ".omp/agent/sessions"))
A = ap.parse_args()
KIT, S, ROOT = Path(__file__).resolve().parent, Path(A.session).resolve(), Path(A.omp_sessions).resolve()
WS = S / "worktrees" / "fixer"
ROLES = ["main", "advisor", "innovator", "builder", "reviewer", "judge", "triage"]
FROZEN = ("code/mcagent/client.py", "code/mcagent/runtime.py", "code/mcagent/skills/base.py", "code/mcagent/skills/registry.py",
          "code/mcagent/skills/testing.py", "code/mcagent/planner/decision.py", "code/mcagent/loop/engine.py")


def git(*a):
    r = subprocess.run(["git", "-C", str(WS), "-c", "core.quotepath=off", *a], capture_output=True, encoding="utf-8")
    return r.stdout.strip() if r.returncode == 0 else ""


CONSOLE = None
try:
    d = git("rev-parse", "--path-format=absolute", "--git-common-dir")  # 挂机还没起来时没有工作区，退回到仓库默认位置
    repo = Path(d).parent if d else Path(os.environ.get("AIAMC_MAIN_REPO") or KIT.parent / "mc-agent-2026")
    sys.path.insert(0, str(repo / "tools/agent-console"))
    import server as CONSOLE  # noqa: E402
except Exception as e:  # 没有旧控制台也能用，只是 bot 详情少一些
    print("没加载到 agent-console 解析器：", e, file=sys.stderr)


def clean(s, n=200):
    s = " ".join("".join(c if c.isprintable() else " " for c in str(s)).split())
    return s if len(s) <= n else s[:n] + "…"


class Log:
    """一个 omp 会话文件，增量读。"""

    def __init__(self, path):
        self.path, self.pos, self.buf, self.mine, self.role, self.model = path, 0, b"", None, None, ""
        self.events, self.tools, self.done, self.task, self.err, self.mtime, self.pending = collections.deque(maxlen=160), 0, False, "", "", 0, ""

    def read(self):
        st = self.path.stat()
        if st.st_size == self.pos:
            return
        self.mtime = st.st_mtime
        with open(self.path, "rb") as f:
            f.seek(self.pos)
            data = f.read()
        self.pos += len(data)
        *lines, self.buf = (self.buf + data).split(b"\n")
        for line in lines:
            try:
                r = json.loads(line)
            except ValueError:
                continue
            k = r.get("type")
            if k == "session":
                self.mine = Path(r.get("cwd") or "/").is_relative_to(S)
                self.role = (None if r.get("parentSession") else self.path.relative_to(S / "omprole").parts[1] if self.path.is_relative_to(S / "omprole")
                             else "advisor" if self.path.is_relative_to(S / "advisor-sessions") else "main")
            elif self.mine is False:
                return
            elif k == "session_init":
                self.role, self.task = r.get("agent") or self.role, clean(r.get("task") or "", 600)
                self.model = r.get("resolvedModel") or self.model
            elif k == "model_change":
                self.model = r.get("model") or self.model
            elif k == "message":
                self.message(r)

    def message(self, r):
        m = r.get("message") or {}
        try:
            at = datetime.fromisoformat((r.get("timestamp") or "").replace("Z", "+00:00")).astimezone().strftime("%H:%M:%S")
        except ValueError:
            at = ""
        c = m.get("content")
        for x in [{"type": "text", "text": c}] if isinstance(c, str) else c or []:
            if x.get("type") == "toolCall":
                self.tools += 1
                self.done = x.get("name") == "yield"
                self.pending = x.get("name") or ""
                self.events.append([at, "call", x.get("name"), clean(json.dumps(x.get("arguments"), ensure_ascii=False), 400)])
            elif x.get("type") == "text" and clean(x.get("text")):
                kind = {"assistant": "say", "toolResult": "result", "user": "task"}.get(m.get("role"), "note")
                if kind == "result":
                    self.pending = ""
                self.events.append([at, kind, m.get("toolName") or "", clean(x["text"], 900 if kind == "say" else 300)])
        self.err = clean(m["errorMessage"], 200) if m.get("errorMessage") else ("" if m.get("role") == "assistant" else self.err)
        if self.err and m.get("errorMessage"):
            self.events.append([at, "error", "", self.err])
        if m.get("role") == "user" and not self.task and isinstance(c, list):
            self.task = clean(" ".join(x.get("text", "") for x in c if x.get("type") == "text"), 600)
        if m.get("role") == "assistant" and m.get("stopReason") == "stop":
            self.pending = ""
            self.done = self.role not in ("main", "advisor")


LOGS, LK = {}, threading.Lock()


RECENT_H = 8  # 12-03：omprole 下已有近 4000 个角色日志、2.8GB，前端重启后全读一遍要好几分钟；只看最近 8 小时开的角色


def scan():
    cut = time.time() - RECENT_H * 3600
    runs = [d for d in (S / "omprole").glob("*") if d.is_dir() and d.stat().st_mtime >= cut] if (S / "omprole").exists() else []
    for p in [*(ROOT.rglob("*.jsonl") if ROOT.exists() else ()), *(q for d in runs for q in d.glob("*/log/**/*.jsonl")), *(S / "advisor-sessions").rglob("*.jsonl")]:
        if not p.name.startswith("__advisor") and p not in LOGS:
            LOGS[p] = Log(p)
    for p in [p for p, lg in LOGS.items() if lg.mtime and lg.mtime < cut and lg.done]:
        LOGS.pop(p, None)
    for lg in LOGS.values():
        if lg.mine is not False:
            try:
                lg.read()
            except OSError:
                pass


def live_jobs():
    """12-03：派工记的在跑任务（进程还活着的），按角色数。执行者 xhigh 一想就好几分钟不写日志，按日志 2 分钟内有动静来数会少算。"""
    try:
        js = json.loads((S / "dispatch" / "state.json").read_text(encoding="utf-8")).get("jobs") or {}
    except (OSError, ValueError):
        return collections.Counter()
    return collections.Counter(j.get("role") for j in js.values() if j.get("pid") and Path(f"/proc/{int(j['pid'])}").exists())


def roles():
    now, out = time.time(), []
    live = live_jobs()
    for role in ROLES:
        L = sorted((x for x in LOGS.values() if x.mine and x.role == role and x.mtime), key=lambda x: x.mtime)
        d = {"role": role, "runs": len(L), "state": "never", "model": "", "now": "", "at": "", "idle": None, "err": "", "task": "", "tools": 0}
        if L:
            x = L[-1]
            idle = now - x.mtime
            state = "done" if x.done else "working" if idle < 120 or (x.pending and idle < 1800) else "idle"
            if role in ("main", "advisor"):
                state = "working" if idle < 60 else "idle"
            last = next((e for e in reversed(x.events) if e[1] in ("call", "say", "error")), None)
            # 网络断一下（ECONNRESET、429 之类）omp 会自己重试：报错后 2 分钟内还有新动作就不算出错，只标注一句
            last_ev = x.events[-1] if x.events else None
            retrying = bool(x.err) and not x.done and idle < 120
            if retrying or (x.err and last_ev and last_ev[1] != "error"):
                state, x_err = ("working" if not x.done else state), ""
                d["note"] = "连接断过，已自动重试"
            else:
                x_err = x.err
            d.update(state="error" if x_err and idle < 600 else state, model=(x.model or "").split("/")[-1], idle=int(idle), err=x_err, task=x.task, tools=x.tools,
                     now=f"{'→ ' + last[2] + ' ' if last and last[1] == 'call' else ''}{last[3] if last else ''}"[:260], at=last[0] if last else "",
                     active=max(live.get(role, 0), sum(not y.done and now - y.mtime < 120 for y in L)))
            if live.get(role) and d["state"] in ("idle", "done"):
                d["state"] = "working"
        out.append(d)
    return out


def gateway():
    try:
        with urllib.request.urlopen(A.gateway + "/healthz", timeout=1.5) as r:
            return json.load(r)
    except urllib.error.HTTPError:  # 12-03 官方网关 1.3.27 没有 /healthz：有回应就算在线
        return {"ok": True, "official": True}
    except Exception as e:
        return {"ok": False, "error": type(e).__name__}


CACHE = {}


def dispatch():
    try:
        d = json.loads((S / "dispatch/state.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"alive": False}
    try:
        up = b"dispatch.py" in Path(f"/proc/{d['pid']}/cmdline").read_bytes()
    except (OSError, KeyError):
        up = False
    done = [{**x, "item": x.get("card") or ""} for x in (d.get("done") or [])[-12:][::-1]]
    return {"alive": up, "paused": d.get("paused", False), "queue": [f"门禁 {g}" for g in d.get("gating") or []], "stuck": [], "done": done,
            "jobs": [{"role": j["role"], "item": j.get("card") or "", "what": clean(j["what"], 100), "secs": int(time.time() - j["t0"]), "ch": "omp"} for j in (d.get("jobs") or {}).values()]}


def cached(key, ttl, f):
    v = CACHE.get(key)
    if not v or time.time() - v[0] > ttl:
        try:
            v = (time.time(), f())
        except Exception as e:
            v = (time.time(), {"error": f"{type(e).__name__}: {e}"})
        CACHE[key] = v
    return v[1]


def run_detail(d, full=False):
    d = Path(d)
    if not CONSOLE or not (d / "timeline.jsonl").exists():
        return {}
    x = cached(("run", str(d)), 1.5, lambda: CONSOLE.parse_run_detail(d, is_active=True))
    if "error" in x:
        return x
    pts = (x.get("trajectory") or {}).get("points") or []
    out = {"vitals": x.get("vitals"), "scores": {k: v for k, v in (x.get("scores") or {}).items() if k != "inferred_milestones"}, "points": pts[-240:]}
    if full:
        out.update(events=(x.get("events") or [])[-80:], skills=x.get("skill_stats"), incidents=x.get("incidents"), tokens=x.get("tokens"), points=pts)
    return out


def allowed(d):
    p = Path(d).resolve()
    return any(p.is_relative_to(S / k) for k in ("main", "exp")) and p.is_dir()


def alive(pid):
    try:
        return b"soak.py" in Path(f"/proc/{int(pid)}/cmdline").read_bytes()
    except (OSError, ValueError, TypeError):
        return False


def merge_report():
    commits = [x.split("\x1f") for x in git("log", "--format=%h%x1f%s%x1f%cr", "main..HEAD").splitlines()][:60]
    files = git("diff", "--name-only", "main...HEAD").splitlines()
    return {"branch": git("branch", "--show-current"), "commits": commits, "files": len(files), "frozen": [f for f in files if f in FROZEN]}


_ACTIONS = {"move_to", "dig", "place", "craft", "attack", "shoot", "use_item", "interact", "control", "window/act", "window/view", "smelt"}


def tape_gw(d):
    """12-03 官方网关没有 /healthz 的在线名单：从这条道 http_tape 的最后几十条推在线状态（60 秒没动静 = 不在线）。"""
    f = Path(d or "") / "http_tape.jsonl"
    try:
        with open(f, "rb") as fh:
            fh.seek(max(0, f.stat().st_size - 30000))
            rows = [json.loads(x) for x in fh.read().decode("utf-8", "replace").splitlines()[1:] if x.startswith("{")]
    except (OSError, ValueError):
        return None
    now = time.time()
    rows = [r for r in rows if now - float(r.get("t") or 0) < 60]
    if not rows:
        return None
    st = next((r for r in reversed(rows) if r.get("path") == "status"), None)
    if st is not None and not st.get("ok"):
        return {"ready": False}
    act = next((r.get("path") for r in reversed(rows) if r.get("path") in _ACTIONS and now - float(r.get("t") or 0) < 15), None)
    return {"ready": bool(((st or {}).get("result") or {}).get("ready", True)), "busy": act}


def snapshot():
    with LK:
        scan()
        rs = roles()
    try:
        st = json.loads((S / "state.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        st = {}
    db = cards.load(S)
    gw = cached("gw", 2, gateway)
    bots = {b["username"]: b for b in gw.get("active_bots", [])}
    lanes = []
    nl = max(1, int(cards.flow().get("main_lanes", 1))) + int(cards.flow().get("exp_lanes", 2))  # 12-04：主线道可以不止 1 条
    for k, v in sorted(((k, v) for k, v in (st.get("lanes") or {}).items() if int(k) < nl), key=lambda z: int(z[0])):
        lanes.append({"lane": int(k), **{a: v.get(a) for a in ("kind", "exp", "arm", "tip", "user", "since", "dir")}, "gw": bots.get(v.get("user")) if "active_bots" in gw else tape_gw(v.get("dir")),
                      **run_detail(v["dir"])})
    eps = [{a: e.get(a) for a in ("ep_id", "lane", "commit", "valid", "server_score", "deaths", "at")} for e in (st.get("episodes") or [])[-160:]]
    def base_n(c):
        key, b = f"{c.get('base')}:{st.get('seconds', 1200)}", c.get("base")
        return len((st.get("base_runs") or {}).get(key, [])) + sum(1 for e in st.get("episodes") or [] if e.get("valid") and e.get("commit") == b and e.get("seconds", 900) == st.get("seconds", 1200))
    exps = []
    for c in cards.by_status(db, "testing", "merge", "probation", "kept", "lost", "reverted"):
        r, runs = c.get("result") or {}, (st.get("exp_runs") or {}).get(c["id"], {})
        if not r and c["status"] != "testing":
            continue  # bug 卡不跑 A/B
        exps.append({"id": c["id"], "variants": ["base", c["id"]], "metric": c.get("metric") or "score_t", "rounds": int(c.get("rounds") or cards.flow().get("exp_rounds", 4)),
                     "blocked": None, "done": len(runs.get("card", [])) + min(base_n(c), int(c.get("rounds") or cards.flow().get("exp_rounds", 4))),
                     "result": r and {"结果": {"win": "win", "lost": "lose", "more": "inconclusive"}.get(r.get("outcome"), r.get("outcome")),
                                      f"{r.get('base')}→{r.get('card')} p={r.get('p')}": "win" if r.get("outcome") == "win" else "lose"}})
    zh = {"pool": "想法池", "queued": "排队", "building": "在写", "review": "审核", "testing": "A/B", "judging": "待判", "merge": "等合入", "probation": "观察期", "lurk": "潜伏",
          "kept": "已留下", "lost": "输了", "reverted": "已回退", "held": "扣下", "dropped": "丢弃"}
    cs = sorted((c for c in db.values() if c.get("type") == "card"), key=lambda c: c["id"], reverse=True)
    items = [{"id": c["id"], "type": c.get("layer"), "what": clean(c.get("title", ""), 120), "by": c.get("source"), "at": c.get("at"),
              "status": zh.get(c.get("status"), c.get("status")), "note": clean(c.get("reason") or "", 200)} for c in cs[:80]]
    todo = [[0 if c["status"] == "held" else 2 if c["status"] in cards.ACTIVE else 8, c["id"], zh.get(c["status"], c["status"]), clean(c.get("title", ""), 80)]
            for c in cards.by_status(db, "held", *cards.ACTIVE, "queued")]
    full = []
    for c in sorted((c for c in db.values() if c.get("type") == "card"), key=lambda c: c["id"]):
        u = db.get(c.get("group")) or c if c.get("group") else c  # 在组里的卡看组的进度
        r, runs = c.get("result") or u.get("result") or {}, (st.get("exp_runs") or {}).get(u["id"]) or {}
        full.append({k: c.get(k) for k in ("id", "title", "layer", "source", "status", "priority", "attempts", "today", "change", "why", "expect", "test", "files",
                                           "metric", "detail", "reason", "feedback", "lessons", "log", "at", "group")}
                    | {"review": c.get("review"), "result": {k: r.get(k) for k in ("outcome", "metric", "base", "card", "p", "n", "new_adv", "worse")} if r else None,
                       "ab": [len(runs.get("card", [])) if runs.get("sha") == u.get("sha") else 0, base_n(u), int(u.get("rounds") or cards.flow().get("exp_rounds", 2)),
                              max(int(u.get("rounds") or cards.flow().get("exp_rounds", 2)), int(cards.flow().get("base_rounds", 5)))],
                       "gstatus": u.get("status") if c.get("group") else None, "gmembers": u.get("members") if c.get("group") else None})
    notes = []
    try:
        for line in (S / "dispatch/notices.jsonl").read_text(encoding="utf-8").splitlines()[-40:]:
            notes.append(json.loads(line))
    except (OSError, ValueError):
        pass
    return {"session": S.name, "now": time.time(), "roles": rs, "todo": todo, "cards": full, "notices": notes[::-1], "flow": cards.flow(), "items": items, "experiments": exps,
            "soak": {"alive": alive(st.get("pid")), "tip": st.get("hot_tip"), "hot": (st.get("hot") or [])[-8:][::-1], "env_down": st.get("env_down", 0), "started": bool(st)},
            "lanes": lanes, "episodes": eps, "gateway": gw, "agy": {}, "dispatch": dispatch(), "merge": cached("merge", 15, merge_report)}


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, body, ctype="application/json; charset=utf-8", code=200):
        b = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False, default=str).encode()
        self.send_response(code)
        self.send_header("content-type", ctype)
        self.send_header("content-length", str(len(b)))
        self.send_header("cache-control", "no-store")
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if (self.headers.get("host") or "").rsplit(":", 1)[0] not in ("127.0.0.1", "localhost"):
            return self.send({"error": "只允许本机"}, code=403)
        u = urlsplit(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        try:
            if u.path == "/":
                return self.send((KIT / "panel.html").read_bytes(), "text/html; charset=utf-8")
            if u.path == "/api/state":
                return self.send(cached("snap", 1, snapshot))
            if u.path == "/api/role":
                with LK:
                    L = sorted((x for x in LOGS.values() if x.mine and x.role == q.get("name") and x.mtime), key=lambda x: -x.mtime)[:6]
                    return self.send([{"name": x.path.stem[:40], "model": x.model, "task": x.task, "done": x.done, "idle": int(time.time() - x.mtime),
                                       "tools": x.tools, "events": list(x.events)} for x in L])
            if u.path == "/api/run" and allowed(q.get("dir", "")):
                return self.send(run_detail(q["dir"], full=True))
            self.send({"error": "没有这个地址"}, code=404)
        except BrokenPipeError:
            pass


if __name__ == "__main__":
    srv = ThreadingHTTPServer(("127.0.0.1", A.port), H)
    print(f"前端 http://127.0.0.1:{A.port}/  会话 {S}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
