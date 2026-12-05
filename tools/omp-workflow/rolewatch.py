#!/usr/bin/env python3
"""在 tern 里实时看后台角色在干什么（12-03 用户：判卡改走 Claude 后「也都放到 tern 里我好看」）。
  rolewatch.py <会话目录> [角色 ...]      默认看 judge；例：rolewatch.py S judge triage innovator
盯 <会话>/omprole/<时间>/<角色>/log/session.jsonl（omprole.py 写给前端的那份），每有新的一轮就打一个标题，
接着滚动显示：调了什么工具、结果第一行、说的话、最后交回的结论。只读，不影响流程；Ctrl-C 退出。
"""
import json
import sys
import time
from pathlib import Path

E = "\x1b["
DIM, BOLD, CYAN, YEL, RED, GRN, MAG, OFF = E + "2m", E + "1m", E + "36m", E + "33m", E + "31m", E + "32m", E + "35m", E + "0m"
S = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else sys.exit(__doc__)
ROLES = sys.argv[2:] or ["judge"]
NAME = {"judge": "判卡", "triage": "分诊", "innovator": "innovator", "reviewer": "审核", "builder": "执行者"}


def short(s, n=150):
    s = " ".join(str(s).split()).replace(str(S), "<会话>")
    return s if len(s) <= n else s[:n] + "…"


def show(path, ev):
    m = ev.get("message") or {}
    t = ev.get("type")
    if t == "session_init":
        role = path.parts[-3]
        print(f"\n{CYAN}{BOLD}━━ {time.strftime('%H:%M:%S')} {NAME.get(role, role)} · {ev.get('resolvedModel', '')} · {path.parts[-4]}{OFF}")
        print(f"{DIM}  任务：{short(ev.get('task', ''), 300)}{OFF}")
        return
    if t != "message":
        return
    role = m.get("role")
    for c in m.get("content") or []:
        if not isinstance(c, dict):
            continue
        if c.get("type") == "toolCall":
            a = c.get("arguments") or {}
            if isinstance(a, dict) and a.get("ToolName"):
                desc = f"{a['ToolName']} {short(json.dumps(a.get('Arguments'), ensure_ascii=False), 110)}"
            else:
                desc = short(json.dumps(a, ensure_ascii=False), 120)
            print(f"  {MAG}▸ {c.get('name')}{OFF} {desc}")
        elif c.get("type") == "text" and role == "toolResult":
            first = next((x for x in str(c.get("text", "")).splitlines() if x.strip()), "")
            if first:
                print(f"    {DIM}⎿ {short(first, 140)}{OFF}")
        elif c.get("type") == "text" and role == "assistant" and str(c.get("text", "")).strip():
            txt = c["text"].strip()
            if m.get("stopReason") == "stop":
                try:
                    res = json.loads(txt)
                    print(f"  {GRN}{BOLD}✔ 交回{OFF}")
                    for k, v in res.items():
                        print(f"    {GRN}{k}{OFF}: {short(v, 600)}")
                    continue
                except ValueError:
                    pass
            for ln in txt.splitlines()[:12]:
                print(f"  {CYAN}◆{OFF} {short(ln, 160)}")
    if m.get("errorMessage"):
        print(f"  {RED}✗ {short(m['errorMessage'], 200)}{OFF}")


def main():
    print(f"{BOLD}后台角色实时查看{OFF} {DIM}· 看 {'、'.join(NAME.get(r, r) for r in ROLES)} · 会话 {S} · Ctrl-C 退出{OFF}")
    pos, start = {}, time.time() - 600  # 开窗时把最近 10 分钟内开始的也补上
    while True:
        files = []
        for r in ROLES:
            files += [p for p in S.glob(f"omprole/*/{r}/log/session.jsonl") if p.stat().st_mtime > start]
        for p in sorted(files, key=lambda x: x.parts[-4]):
            try:
                with open(p, encoding="utf-8", errors="replace") as f:
                    f.seek(pos.get(p, 0))
                    for line in f:
                        if not line.endswith("\n"):
                            break
                        pos[p] = pos.get(p, 0) + len(line.encode("utf-8"))
                        try:
                            show(p, json.loads(line))
                        except ValueError:
                            continue
            except OSError:
                continue
        sys.stdout.flush()
        time.sleep(2)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
