#!/usr/bin/env python3
"""只读监控：看每个角色在干什么。不影响 omp，关掉窗口也不会停任何东西。
  monitor.py <会话目录>                     总览：每个角色一行 + 等你拍板的事
  monitor.py <会话目录> verifier            只跟这个角色的过程（新派的会自动跟上）
  monitor.py <会话目录> --open              一个 Konsole 窗口，总览和每个角色各一个标签
  monitor.py <会话目录> --open tracker coder  总览和指定角色各开一个独立窗口
"""
import argparse
import json
import shlex
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("session")
ap.add_argument("roles", nargs="*")
ap.add_argument("--open", action="store_true")
ap.add_argument("--once", action="store_true", help="只打印一次就退出")
ap.add_argument("--omp-sessions", default=str(Path.home() / ".omp/agent/sessions"))
a = ap.parse_args()
kit, sess, root = Path(__file__).resolve().parent, Path(a.session).resolve(), Path(a.omp_sessions).resolve()
ROLES = ["main", *sorted(p.stem for p in (kit / "agents").glob("*.md"))]
for r in a.roles:
    if r not in ROLES:
        sys.exit(f"没有角色 {r}，可选：{' '.join(ROLES)}")


def clean(s, n=160):
    s = "".join(c if c.isprintable() else " " for c in str(s))
    s = " ".join(s.split())
    return s if len(s) <= n else s[:n] + "…"


class Log:
    def __init__(self, path):
        self.path, self.pos, self.buf = path, 0, b""
        self.role = self.model = None
        self.mine, self.last, self.at, self.tools = None, "", "", 0

    def read(self):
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
            yield from self.event(r)

    def event(self, r):
        k = r.get("type")
        if k == "session":
            self.mine = Path(r.get("cwd") or "/").is_relative_to(sess)
            self.role = None if r.get("parentSession") else "main"
        elif k == "session_init":
            self.role = r.get("agent") or self.role
        elif k == "model_change":
            self.model = r.get("model")
        elif k == "message":
            m = r.get("message") or {}
            c = m.get("content")
            c = [{"type": "text", "text": c}] if isinstance(c, str) else c or []
            out = []
            for x in c:
                if x.get("type") == "toolCall":
                    self.tools += 1
                    out.append(f"→ {x.get('name')} {clean(json.dumps(x.get('arguments'), ensure_ascii=False))}")
                elif x.get("type") == "text" and clean(x.get("text")):
                    tag = {"assistant": "说", "toolResult": "  ←", "user": "任务"}.get(m.get("role"), m.get("role"))
                    out.append(f"{tag} {clean(x['text'], 600 if m.get('role') == 'assistant' else 160)}")
            if m.get("errorMessage"):
                out.append("!! " + clean(m["errorMessage"]))
            ts = r.get("timestamp") or ""
            try:
                self.at = datetime.fromisoformat(ts.replace("Z", "+00:00")).astimezone().strftime("%m-%d %H:%M:%S")
            except ValueError:
                pass
            for o in out:
                self.last = o
                yield self.at, o


logs = {}


def scan():
    for p in root.rglob("*.jsonl") if root.exists() else ():
        if not p.name.startswith("__advisor"):
            logs.setdefault(p, Log(p))
    for lg in logs.values():
        if lg.mine is False:
            continue
        try:
            ev = list(lg.read())
        except OSError:
            continue
        if lg.mine and ev:
            yield lg, ev


def overview():
    for _ in scan():
        pass
    out = [f"会话 {sess.name}   {datetime.now():%H:%M:%S}   （Ctrl+C 关闭，不影响运行）", ""]
    for role in ROLES:
        L = [x for x in logs.values() if x.mine and x.role == role]
        if not L:
            out.append(f"{role:14s} 还没派过")
            continue
        x = max(L, key=lambda q: q.path.stat().st_mtime)
        idle = int(time.time() - x.path.stat().st_mtime)
        out.append(f"{role:14s} {'刚有动作' if idle < 60 else f'静默 {idle // 60} 分'}  派过 {len(L)} 次  {x.path.stem[:28] if role != 'main' else ''}  {(x.model or '').split('/')[-1]}  工具 {x.tools}")
        out.append(f"{'':14s}   {x.at}  {clean(x.last, 110)}")
    r = subprocess.run([sys.executable, "-B", str(kit / "ledger.py"), "--file", str(sess / "ledger.jsonl"), "--role", "x", "next"],
                       capture_output=True, encoding="utf-8") if (sess / "ledger.jsonl").exists() else None
    out += ["", "待办（0 = 等你拍板）："] + ([clean(x, 130) for x in r.stdout.splitlines()] if r else ["台账还没有内容"])
    return "\n".join(out)


def command(role):
    c = [sys.executable, "-B", str(Path(__file__).resolve()), str(sess), "--omp-sessions", str(root)]
    return c + ([role] if role else [])


if a.open:
    if a.roles:
        for r in ["", *a.roles]:
            subprocess.Popen(["konsole", "--separate", "-p", f"tabtitle={r or '总览'}", "-e", *command(r)], start_new_session=True)
    else:
        f = tempfile.NamedTemporaryFile("w", suffix=".tabs", delete=False, encoding="utf-8")
        with f:
            for r in ["", *ROLES]:
                f.write(f"title: {r or '总览'};; command: {shlex.join(command(r))}\n")
        subprocess.Popen(["konsole", "--separate", "--tabs-from-file", f.name], start_new_session=True)
    sys.exit()
try:
    while True:
        if a.roles:
            for lg, ev in scan():
                if lg.role in a.roles:
                    for t, o in ev:
                        print(f"{t} [{lg.role}:{lg.path.stem[:20]}] {o}", flush=True)
        else:
            print(("" if a.once else "\033[2J\033[H") + overview(), flush=True)
        if a.once:
            break
        time.sleep(2)
except KeyboardInterrupt:
    pass
