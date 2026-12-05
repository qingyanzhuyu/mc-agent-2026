#!/usr/bin/env python3
"""agy 角色用的专用工具（MCP stdio 服务）：game_query / py_analyze / cards / remember / finding，和 guard.ts 里给 omp 的同名工具一样。
由 agyws/.agents/mcp_config.json 起；角色、会话目录取自 agy 进程继承下来的环境变量 AIAMC_ROLE / AIAMC_SESSION / AIAMC_REPO（由 omprole.py / start.sh 设，模型改不了）。
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

KIT = Path(__file__).resolve().parent
SESS = os.environ.get("AIAMC_SESSION", "")
REPO = os.environ.get("AIAMC_REPO", "")
ROLE = os.environ.get("AIAMC_ROLE", "")
DB = str(Path(SESS) / "game.sqlite")
ANALYST = {"main", "advisor", "innovator", "reviewer", "judge"}
NOTES = Path(SESS) / ("参谋备忘.md" if ROLE == "advisor" else "总控备忘.md")
LIMIT = 20000


def run(cmd, stdin="", secs=120):
    try:
        r = subprocess.run(cmd, input=stdin, capture_output=True, encoding="utf-8", errors="replace", timeout=secs)
        out = (r.stdout + (f"\n[stderr] {r.stderr}" if r.stderr.strip() else "")).strip()
    except subprocess.TimeoutExpired:
        out = f"[error] 超时 {secs}s"
    except OSError as e:
        out = f"[error] {e}"
    return out[:LIMIT] + "\n…(截断)" if len(out) > LIMIT else out or "(无输出)"


def cards_cli(op, arg=""):
    return run([sys.executable, "-B", str(KIT / "cards.py"), "--session", SESS, "--role", ROLE or "x", op, *([arg] if arg else [])])


def game_query(a):
    cmd = a.get("cmd", "")
    if cmd not in ("report", "recur", "loss", "const", "moves", "sql"):
        return "cmd 只能是 report recur loss const moves sql"
    extra = [REPO] if cmd == "const" else [a["arg"]] if a.get("arg") else []
    return run([sys.executable, "-B", str(KIT / "gamelog.py"), cmd, "--db", DB, *extra])


def py_analyze(a):
    if ROLE not in ANALYST:
        return f"拒绝：{ROLE or '未知角色'} 无分析权限"
    home = os.environ.get("HOME", "/root")
    masked = set()
    for d in (REPO, f"{SESS}/worktrees/fixer", f"{SESS}/worktrees/runner"):
        for f in ("code/mcagent/.env", ".env", "code/mcagent/.token.json", "tools/local-api-bridge/.env"):
            p = Path(d) / f
            if d and p.exists():
                masked.add(str(p.resolve()))  # 会话工作区里的 .env 是软链接，遮真身
    mask = [x for m in sorted(masked) if m.startswith(f"{REPO}/") or m.startswith(f"{SESS}/") for x in ("--ro-bind", "/dev/null", m)]
    pre = f"import sys;sys.path.insert(0,{json.dumps(str(KIT))});DB={json.dumps(DB)};SESS={json.dumps(SESS)};REPO={json.dumps(REPO)}\n"
    return run(["bwrap", "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc", "--tmpfs", "/tmp", "--tmpfs", home, "--tmpfs", "/run",
                "--ro-bind", REPO, REPO, "--ro-bind", SESS, SESS, "--ro-bind", str(KIT), str(KIT), *mask, "--unshare-all", "--die-with-parent", "--clearenv",
                "--setenv", "PATH", "/usr/bin:/bin", "--setenv", "HOME", "/tmp", "python3", "-B", "-"], pre + str(a.get("code", "")), 300)


def cards(a):
    op = a.get("op", "")
    if op not in ("list", "show", "add", "note", "edit", "queue", "hold", "drop"):
        return "op 只能是 list show add note edit queue hold drop"
    if ROLE in ("builder", "triage") and op not in ("list", "show"):
        return "拒绝：执行者和分诊员只能看卡"
    return cards_cli(op, str(a.get("arg") or ""))


def remember(a):
    if ROLE not in ("main", "advisor"):
        return "拒绝：只有总控和参谋能记"
    t = " ".join(str(a.get("text", "")).split())[:300]
    if not t:
        return "空的，没记"
    with open(NOTES, "a", encoding="utf-8") as f:
        f.write(f"- {time.strftime('%Y-%m-%d %H:%M')} {t}\n")
    return "已记"


def finding(a):
    """查清的原因、机制追加进会话目录的 已查明.md（12-02 用户要求：查出来的结论别的角色也要看得到，启动时会读到这份）。"""
    if ROLE not in ("main", "advisor", "innovator", "judge"):
        return f"拒绝：{ROLE} 不能记查明的事"
    title = " ".join(str(a.get("title", "")).split())[:80]
    text = str(a.get("text", "")).strip()[:1500]
    if not title or not text:
        return "要 title 和 text"
    with open(Path(SESS) / "已查明.md", "a", encoding="utf-8") as f:
        f.write(f"\n## {time.strftime('%m-%d')} {title}（{ROLE}）\n{text}\n")
    return "已记进 已查明.md"


S = {"type": "string"}
TOOLS = {
    "finding": (finding, "把查清的原因或机制追加进 已查明.md（所有角色启动时都会读到）。只记核实过的事：现象+数字、原因链、出处（文件:行、段目录）、对应卡号。不记猜测、不记用户偏好（那用 remember）。",
                {"type": "object", "properties": {"title": S, "text": S}, "required": ["title", "text"]}),
    "game_query": (game_query, "只读查询游戏日志库。cmd: report 处境对照 | recur 连续几轮错误走势 | loss 损失账本 | const 从没变过/试过的 | moves 移动成功率与死磕 | sql 只读 SQL（表 runs state act obs ev skill death mv）",
                   {"type": "object", "properties": {"cmd": {"type": "string", "enum": ["report", "recur", "loss", "const", "moves", "sql"]}, "arg": S}, "required": ["cmd"]}),
    "py_analyze": (py_analyze, "在只读、断网的沙箱里跑一段 Python 统计脚本（可 import gamelog；DB、SESS、REPO 变量已给出；密钥文件不可见）。用于自定义切片、复核、查 git 历史。",
                   {"type": "object", "properties": {"code": S}, "required": ["code"]}),
    "cards": (cards, "卡片队列。op: list(arg=状态，可空格分开多个) | show(arg=卡号) | add(arg=JSON，字段 title layer(goal/skill/arch/bug) today change why expect test files[] 可选 metric priority detail) | note(arg={\"id\":..,\"lesson\":..}) | edit(arg={\"id\":..,\"reason\":为什么改, 再加要改的字段 title/change/why/expect/test/files/layer/metric/detail/today}，只能改想法池/排队/扣下/输了/丢了的卡，输了丢了的改完回想法池；innovator 不能改用户提的卡) | queue/hold/drop(arg={\"id\":..,\"priority\":..,\"why\":..}，只有总控)。状态由程序推进，谁能做什么由程序判。",
              {"type": "object", "properties": {"op": {"type": "string", "enum": ["list", "show", "add", "note", "edit", "queue", "hold", "drop"]}, "arg": S}, "required": ["op"]}),
    "remember": (remember, "把用户的长期要求或决定记进备忘（总控、参谋各一份；重启后会自动带回来）。一条一句，只记用户说的，不记技术结论（结论在卡片里）。",
                 {"type": "object", "properties": {"text": S}, "required": ["text"]}),
}


def main():
    def send(o):
        sys.stdout.write(json.dumps(o, ensure_ascii=False) + "\n")
        sys.stdout.flush()

    for line in sys.stdin:
        try:
            m = json.loads(line)
        except ValueError:
            continue
        mid, meth, p = m.get("id"), m.get("method"), m.get("params") or {}
        if mid is None:
            continue  # 通知（initialized 等）不用回
        if meth == "initialize":
            send({"jsonrpc": "2.0", "id": mid, "result": {"protocolVersion": p.get("protocolVersion", "2024-11-05"), "capabilities": {"tools": {}},
                                                         "serverInfo": {"name": "aiamc", "version": "1"}}})
        elif meth == "tools/list":
            send({"jsonrpc": "2.0", "id": mid, "result": {"tools": [{"name": k, "description": d, "inputSchema": s} for k, (_, d, s) in TOOLS.items()]}})
        elif meth == "tools/call":
            fn = TOOLS.get(p.get("name"), (None,))[0]
            try:
                text = fn(p.get("arguments") or {}) if fn else f"没有工具 {p.get('name')}"
            except Exception as e:  # 一个工具出错不能让服务退出
                text = f"[error] {type(e).__name__}: {e}"
            send({"jsonrpc": "2.0", "id": mid, "result": {"content": [{"type": "text", "text": text}], "isError": text.startswith(("[error]", "拒绝", "没有工具"))}})
        elif meth == "ping":
            send({"jsonrpc": "2.0", "id": mid, "result": {}})
        else:
            send({"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": f"不支持 {meth}"}})


if __name__ == "__main__":
    main()
