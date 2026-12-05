#!/usr/bin/env python3
"""总控 / 参谋的对话窗口（agy 版，12-02 起由 start.sh 调用）。
agy 的交互界面在我们的工作区里有时不加载专用工具和权限钩子（12-02 实测），所以改成：后台常驻一个无头 agy
（--input-format stream-json，一个进程连续多轮，钩子和专用工具都可靠），这个窗口负责收你打的字、把回复和工具调用显示出来。
总控窗口还替总控等派工通知：后台跑 watch.py，有通知就作为一条【派工通知】消息发给总控（总控自己不再跑 watch）。
  chat.py --session <会话> --role main|advisor --agent <agent 名> --model <模型> [--add-dir 目录 ...] [--resume] [开场白]
界面：上面滚动的是对话（工具调用一行一个，✓ 成功 / ✗ 出错 / ⛔ 被权限钩子拦下，⎿ 后面是结果第一行）；
底部三行固定：状态栏（在不在干活、正在调什么工具、这一轮多久、上下文多大）、额度栏（agy 和 Codex 剩余额度，2 分钟刷新）、输入行。
额度用官方命令查：`agy -p /usage --output-format json` 和 `omp usage --json`，不碰登录令牌；结果缓存在 <会话>/.quota.json，两个窗口共用。
对话另存一份 omp 格式的 <会话>/omprole/chat-<时间>/<角色>/log/session.jsonl 给前端看；会话号存在 <会话>/.chat-<角色>.json，--resume 接着上次聊。
窗口里出现过的每一行都追加到 <会话>/chat-<角色>.history（带颜色，`less -R` 能看），窗口重开时先把最近 REPLAY 行放回屏幕，历史一直留着（12-02 用户要求）。
窗口里：打字回车发送；/s 看状态；/q 或 Ctrl-D 退出；/compact 立刻压缩；这一轮没做完时发的话会排在后面。
自动压缩（12-03 用户要求）：一轮做完后上下文（最后一次调模型的 input_tokens）过了 flow.json chat_compact_k（默认 500，单位千 token），
先让它写一份交接摘要，再开新的 agy 对话把摘要发过去接上；排队的消息接着重发。摘要另存 <会话>/chat-<角色>-交接-<时间>.md。
"""
import argparse
import json
import os
import readline  # noqa: F401  让 input() 支持方向键、历史和中文删除
import shutil
import signal
import subprocess
import sys
import threading
import time
import unicodedata
from pathlib import Path

KIT = Path(__file__).resolve().parent
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--session", required=True)
ap.add_argument("--role", required=True, choices=["main", "advisor"])
ap.add_argument("--agent", required=True)
ap.add_argument("--model", required=True)
ap.add_argument("--add-dir", action="append", default=[])
ap.add_argument("--resume", action="store_true")
ap.add_argument("opening", nargs="?", default="")
A = ap.parse_args()
S = Path(A.session).resolve()
NAME = {"main": "总控", "advisor": "参谋"}[A.role]
HOME = str(Path.home())
E = "\x1b["
DIM, BOLD, CYAN, YEL, RED, GRN, MAG, OFF = E + "2m", E + "1m", E + "36m", E + "33m", E + "31m", E + "32m", E + "35m", E + "0m"
BAR = E + "48;5;236m" + E + "37m"
SPIN = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"
OUT = threading.Lock()
st = {"busy": 0, "conv": "", "phase": "", "t0": 0.0, "last": 0.0, "watch": "", "ctx": 0, "tick": 0, "partial": "", "quota": None, "qerr": "",
      "compact": 0, "grab": [], "compact_fail": 0}  # compact：0 没在压缩，1 在等交接摘要
H, W = 24, 80
HIST = None  # 历史文件，启动时打开
REPLAY = 5000  # 重开窗口时放回屏幕的行数（文件里一直全留着）


# ---------- 画面 ----------
def width(s):
    return sum(0 if unicodedata.combining(c) else 2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in s)


def clip(s, n):
    s = " ".join(str(s).split())
    if width(s) <= n:
        return s
    out, w = "", 0
    for c in s:
        cw = 2 if unicodedata.east_asian_width(c) in "WF" else 1
        if w + cw > n - 1:
            break
        out, w = out + c, w + cw
    return out + "…"


def short(p):
    p = str(p)
    for a, b in ((str(S), "<会话>"), (str(KIT), "<套件>"), (HOME, "~")):
        p = p.replace(a, b)
    return p


def setup():
    global H, W
    W, H = shutil.get_terminal_size((100, 30))
    H = max(H, 8)
    with OUT:
        sys.stdout.write(f"{E}1;{H - 3}r{E}{H};1H")  # 上面 1..H-3 行滚动，底部三行固定
        sys.stdout.flush()
    bars()


def line(text="", keep=True):
    """往滚动区底部加一行（长了终端自己折行），不动输入行；keep=True 的同时记进历史文件。"""
    with OUT:
        sys.stdout.write(f"\x1b7{E}{H - 3};1H\r\n{text}{OFF}\x1b8")
        sys.stdout.flush()
        if keep and HIST:
            try:
                HIST.write(text.replace("\n", " ") + OFF + "\n")
                HIST.flush()
            except (OSError, ValueError):
                pass


def paint(row, text, bg=""):
    pad = max(0, W - width(strip(text)))
    return f"{E}{row};1H{E}2K{bg}{text}{' ' * pad}{OFF}"


def strip(s):
    out, i = "", 0
    while i < len(s):
        if s[i] == "\x1b":
            j = s.find("m", i)
            i = j + 1 if j > 0 else i + 1
            continue
        out, i = out + s[i], i + 1
    return out


def status_text():
    now = time.time()
    if P.poll() is not None:
        return f" {RED}●{OFF}{BAR} {NAME} · agy 已退出（看 {short(run / 'agy.err')}）", f"{NAME} · agy 已退出"
    right = f"agy/{A.model} "
    if not st["busy"]:
        left = f" {GRN}●{OFF}{BAR} {BOLD}{NAME}{OFF}{BAR} · 空闲" + (f" · {st['watch']}" if st["watch"] else "")
        title = f"{NAME} · 空闲"
    else:
        sp = SPIN[st["tick"] % len(SPIN)]
        quiet = int(now - st["last"])
        what = st["phase"] or "思考中"
        left = (f" {CYAN}{sp}{OFF}{BAR} {BOLD}{NAME}{OFF}{BAR} · {what} · {int(now - st['t0'])}s"
                + (f" · {YEL}{quiet}s 没新动静{OFF}{BAR}" if quiet >= 60 else "") + (f" · 还有 {st['busy'] - 1} 条排队" if st["busy"] > 1 else ""))
        title = f"{sp} {NAME} · {clip(what, 30)}"
    left = clip_ansi(left, W - width(right) - 1)
    gap = max(1, W - width(strip(left)) - width(right))
    return left + " " * gap + DIM + right + OFF + BAR, title


def clip_ansi(s, n):
    if width(strip(s)) <= n:
        return s
    return clip(strip(s), n)


def pct(f, label, bar):
    c = GRN if f >= 0.5 else YEL if f >= 0.2 else RED
    k = round(f * bar)
    return f"{label} " + (f"{c}{'█' * k}{DIM}{'░' * (bar - k)}{OFF} " if bar else "") + f"{c}{f * 100:.0f}%{OFF}"


def quota_text():
    q = st["quota"]
    if not q:
        return f" {DIM}额度 · {st['qerr'] or '查询中…'}{OFF}"
    for bar, resets, tail in ((8, True, True), (6, True, False), (5, False, False), (0, False, False)):  # 窗口窄就逐步省掉
        parts = []
        groups = [(n, sorted(bs, key=lambda b: b["w"] != "5时")) for n, bs in q.get("agy", [])] + ([("Codex", q["codex"])] if q.get("codex") else [])
        for name, bs in groups:
            segs = [pct(b["f"], b["w"], bar) + (f"{DIM} {b['reset']}{OFF}" if resets and b.get("reset") and (b["w"] == "5时" or len(bs) == 1) else "") for b in bs]
            parts.append(f"{BOLD}{name}{OFF} " + "  ".join(segs))
        s = " 额度 " + f" {DIM}│{OFF} ".join(parts) + (f"  {DIM}{q.get('at', '')} 更新{OFF}" if tail else "")
        if width(strip(s)) <= W:
            return s
    return clip_ansi(s, W)


def bars():
    s, title = status_text()
    with OUT:
        sys.stdout.write("\x1b7" + paint(H - 2, s, BAR) + paint(H - 1, quota_text()) + f"\x1b]0;{title}\x07" + "\x1b8")
        sys.stdout.flush()


def ticker():
    while True:
        st["tick"] += 1
        if st.get("resize"):
            st["resize"] = False
            setup()
        bars()
        time.sleep(0.2)


# ---------- 额度（官方命令，两分钟一次，两个窗口共用缓存） ----------
QCACHE = S / ".quota.json"


def hm(iso_or_ms):
    try:
        t = iso_or_ms / 1000 if isinstance(iso_or_ms, (int, float)) else time.mktime(time.strptime(iso_or_ms[:19], "%Y-%m-%dT%H:%M:%S")) - time.timezone
        if t < 86400 * 365:
            return ""
        return time.strftime("%H:%M 重置" if t - time.time() < 86400 else "%m-%d 重置", time.localtime(t))
    except (ValueError, TypeError):
        return ""


def fetch_quota():
    q = {"agy": [], "codex": [], "at": time.strftime("%H:%M")}
    try:
        r = subprocess.run(["agy", "-p", "/usage", "--output-format", "json"], cwd=KIT / "agyws", capture_output=True, encoding="utf-8", errors="replace", timeout=60)
        for g in json.loads(r.stdout)["command"]["data"]["groups"]:
            if g["name"].startswith("Gemini"):
                q["agy"].append(("Gemini", [{"w": {"5h": "5时", "weekly": "周"}.get(b["window"], b["window"]), "f": b["remaining_fraction"], "reset": hm(b["reset_time"])}
                                            for b in g["buckets"]]))
    except (OSError, ValueError, KeyError, subprocess.TimeoutExpired) as e:
        q["agy_err"] = type(e).__name__
    try:
        r = subprocess.run(["omp", "usage", "--json", "-p", "openai-codex"], capture_output=True, encoding="utf-8", errors="replace", timeout=60,
                           env={**os.environ, "OMP_SKIP_SETUP": "1"})
        for rep in json.loads(r.stdout)["reports"]:
            for lim in rep.get("limits", []):
                q["codex"].append({"w": {"7d": "7天", "5h": "5时"}.get(lim["window"]["id"], lim["window"]["label"]), "f": lim["amount"]["remainingFraction"],
                                   "reset": hm(lim["window"].get("resetsAt"))})
    except (OSError, ValueError, KeyError, subprocess.TimeoutExpired) as e:
        q["codex_err"] = type(e).__name__
    return q


def quota_loop():
    while True:
        try:
            if QCACHE.exists() and time.time() - QCACHE.stat().st_mtime < 110:
                st["quota"] = json.loads(QCACHE.read_text(encoding="utf-8"))
            else:
                st["quota"] = fetch_quota()
                tmp = QCACHE.with_name(f".quota.{os.getpid()}")
                tmp.write_text(json.dumps(st["quota"], ensure_ascii=False), encoding="utf-8")
                os.replace(tmp, QCACHE)
        except Exception as e:  # 额度查不到不影响对话
            st["qerr"] = f"查不到：{type(e).__name__}"
        time.sleep(120)


# ---------- agy ----------
run = S / "omprole" / f"chat-{time.strftime('%m%d-%H%M%S')}" / A.role / "log"
run.mkdir(parents=True, exist_ok=True)
SES = open(run / "session.jsonl", "a", encoding="utf-8")


def emit(kind, **kw):
    SES.write(json.dumps({"type": kind, "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **kw}, ensure_ascii=False) + "\n")
    SES.flush()


emit("session", cwd=str(S / "worktrees" / "fixer"))
emit("session_init", agent=A.role, task=f"{NAME}对话窗口", resolvedModel=f"agy/{A.model}")
saved = S / f".chat-{A.role}.json"
BACKEND = "claude" if A.model.startswith("claude:") else "agy"  # 12-03：agy.json 里写 claude:<模型>:<effort> 的角色走 Claude Code（claude_shim.py 装成 agy）
cmd = [str(KIT / "claude_shim.py") if BACKEND == "claude" else os.environ.get("AIAMC_AGY", "agy"), "--agent", A.agent, "--model", A.model,
       "--input-format", "stream-json", "--output-format", "stream-json"]
for d in A.add_dir:
    cmd += ["--add-dir", d]
if A.resume and saved.exists():
    try:
        _sv = json.loads(saved.read_text(encoding="utf-8"))
        if _sv.get("backend", "agy") == BACKEND:  # 换了通道（agy ↔ Claude Code）就开新对话，会话号不通用
            cmd += ["--conversation", _sv["conversation_id"]]
    except (OSError, ValueError, KeyError):
        pass
def launch():
    return subprocess.Popen(cmd, cwd=KIT / "agyws", stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=open(run / "agy.err", "a"),
                            encoding="utf-8", errors="replace", bufsize=1, start_new_session=True)


P = launch()
SEND = threading.Lock()
pending = []  # 发出去还没做完的消息；agy 重连后要重发


def write(text):
    P.stdin.write(json.dumps({"event": "user", "message": {"role": "user", "content": text}}, ensure_ascii=False) + "\n")
    P.stdin.flush()


def restart():
    """几个 agy 同时起时，偶尔模型列表还没加载好就报"不认识这个模型"（12-02 实测）：等一下重连，把没做完的消息重发。"""
    global P
    time.sleep(10)
    try:
        os.killpg(P.pid, signal.SIGTERM)
    except OSError:
        pass
    with SEND:
        P = launch()
        threading.Thread(target=reader, daemon=True).start()
        for t in pending:
            write(t)
        st["busy"] = len(pending)
        st["t0"] = st["last"] = time.time()
    st["restarting"] = False
    line(f"{DIM}  （已重连 agy，重发了 {len(pending)} 条消息）")


def compact_at():
    try:
        return int(json.loads((KIT / "flow.json").read_text(encoding="utf-8")).get("chat_compact_k", 500)) * 1000
    except (OSError, ValueError, TypeError):
        return 500_000


def flow_int(k, d):
    try:
        return int(json.loads((KIT / "flow.json").read_text(encoding="utf-8")).get(k, d))
    except (OSError, ValueError, TypeError):
        return d


def stall_guard():
    """卡住自动重连（12-03 参谋卡死：调模型的数据流断了，agy 重试的请求一直不回、也不超时）：
    在干活却 flow chat_stall_s（默认 600）秒没任何动静，就杀掉 agy、接着同一个对话重连，把没做完的消息重发。"""
    global P
    while True:
        time.sleep(15)
        lim = flow_int("chat_stall_s", 600)
        if not st["busy"] or st.get("restarting") or lim <= 0 or time.time() - st["last"] < lim:
            continue
        st["restarting"] = True
        st["stalls"] = st.get("stalls", 0) + 1
        line(f"{YEL}  {int(time.time() - st['last'])}s 没任何动静，像是调模型的请求挂住了：接着同一个对话重连，重发没做完的 {len(pending)} 条消息"
             + (f"（连着第 {st['stalls']} 次）" if st["stalls"] > 1 else ""))
        if st["conv"]:
            if "--conversation" in cmd:
                cmd[cmd.index("--conversation") + 1] = st["conv"]
            else:
                cmd.extend(["--conversation", st["conv"]])
        try:
            os.killpg(P.pid, signal.SIGTERM)
        except OSError:
            pass
        time.sleep(3)
        with SEND:
            P = launch()
            threading.Thread(target=reader, daemon=True).start()
            for t in pending:
                write(("【窗口程序：上次调模型卡住没回，已重连，这条消息重发一遍；已经做过的步骤不用重做】\n" if st["stalls"] else "") + t)
            st["busy"] = len(pending)
            st["t0"] = st["last"] = time.time()
        st["restarting"] = False


COMPACT_ASK = ("【自动压缩，窗口程序发的，不是用户说的】这段对话的上下文已经很大了，马上要换一个新对话接着干。"
               "请现在写一份交接摘要给新对话里的你自己，不要调用任何工具，直接写，3000 字以内：\n"
               "1. 用户的要求、偏好和红线（原话里要紧的照抄）；\n2. 这段对话里讨论过的主要话题和已经得出的结论；\n"
               "3. 还没做完 / 答应了用户但还没回的事，下一步打算；\n4. 要紧的卡号、文件路径、数字。\n只写摘要本身。")


def compact_start(why):
    st["compact"], st["grab"], st["compact_from"] = 1, [], st["ctx"]
    line(f"{YEL}  上下文 {why}，先让{NAME}写交接摘要，再换新对话接着聊")
    send(COMPACT_ASK, who="自动压缩")


def compact_finish(ok):
    """交接摘要写好了（reader 收到那一轮的 result 时调）：换新的 agy 对话，发摘要，排队的消息接着重发。"""
    global P
    text = "\n".join(t for t in st["grab"] if t.strip()).strip()
    st["compact"], st["grab"] = 0, []
    if not ok or len(text) < 200:
        st["compact_fail"] = time.time()
        line(f"{RED}  交接摘要没写成（{'出错' if not ok else '太短'}），这次不换对话，30 分钟后再试；也可以输入 /compact 手动再来")
        return False
    (S / f"chat-{A.role}-交接-{time.strftime('%m%d-%H%M%S')}.md").write_text(text, encoding="utf-8")
    st["restarting"] = True
    if "--conversation" in cmd:
        i = cmd.index("--conversation")
        del cmd[i:i + 2]
    try:
        os.killpg(P.pid, signal.SIGTERM)
    except OSError:
        pass
    old = st.get("compact_from") or st["ctx"]
    with SEND:
        P = launch()
        threading.Thread(target=reader, daemon=True).start()
        hand = (f"【自动压缩，窗口程序发的，不是用户说的】上一个对话上下文到了 {old // 1000}k token，已经换成新对话。"
                f"下面是你在上一个对话末尾自己写的交接摘要，照着接着干；读完只回一句「已接上」加一句现在手上在做什么，不要调用工具。\n\n{text}")
        rest = list(pending)
        pending[:] = [hand, *rest]
        for t in pending:
            write(t)
        st["busy"], st["ctx"] = len(pending), 0
        st["t0"] = st["last"] = time.time()
    st["restarting"] = False
    line(f"{GRN}  已换新对话（原来 {old // 1000}k token）；交接摘要已发过去" + (f"，排队的 {len(rest)} 条接着重发" if rest else ""))
    return True


def send(text, who="你"):
    with SEND:
        write(text)
        pending.append(text)
        st["busy"] += 1
        if st["busy"] == 1:
            st["t0"] = st["last"] = time.time()
            st["phase"] = ""
    emit("message", message={"role": "user", "content": [{"type": "text", "text": text}]})
    if st["busy"] > 1:
        line(f"{DIM}  （{who}的消息已排队，{NAME}做完这一轮再看）")


def brief(ti):
    n, p = ti.get("name") or "", ti.get("parameters") or {}
    if n == "call_mcp_tool":
        args = p.get("Arguments") or p.get("arguments") or {}
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError:
                args = {"arg": args}
        return f"{MAG}{p.get('ToolName') or p.get('toolName')}{OFF} " + " ".join(short(v) for v in args.values())
    if n == "run_command":
        return f"{MAG}${OFF} {short(p.get('CommandLine', ''))}"
    if n in ("view_file", "read_file"):
        rng = f" :{p['StartLine']}-{p.get('EndLine', '')}" if p.get("StartLine") else ""
        return f"{MAG}读{OFF} {short(p.get('AbsolutePath') or p.get('Path') or '')}{rng}"
    if n == "grep_search":
        return f"{MAG}搜{OFF} {p.get('Query', '')} {DIM}in {short(p.get('SearchPath') or p.get('SearchDirectory') or '')}"
    if n in ("find_by_name", "list_dir"):
        return f"{MAG}列{OFF} {short(p.get('SearchDirectory') or p.get('DirectoryPath') or p.get('Path') or '')} {p.get('Pattern', '')}"
    if n == "search_web":
        return f"{MAG}网搜{OFF} {p.get('query') or p.get('Query') or ''}"
    if n == "read_url_content":
        return f"{MAG}读网页{OFF} {p.get('Url') or p.get('url') or ''}"
    return f"{MAG}{n}{OFF} {short(json.dumps(p, ensure_ascii=False))}"


def first_line(out):
    out = str(out or "")
    if "Command output:" in out:
        out = out.split("Command output:", 1)[1]
    for ln in out.splitlines():
        ln = ln.strip()
        if ln and not ln.startswith(("Created At", "Completed At", "Command exited")):
            n = len([x for x in out.splitlines() if x.strip()])
            return ln + (f"  {DIM}(共 {n} 行)" if n > 1 else "")
    return ""


def say(text, first):
    for i, ln in enumerate(text.split("\n")):
        line((f"{CYAN}◆ {OFF}" if first and i == 0 else "  ") + ln)
        first = False


def reader():
    buf, started, tstart, full = {}, set(), {}, {}
    proc = P  # 重连后旧进程的读线程自己退出，不再处理、不报"agy 退出了"
    for raw in proc.stdout:
        if proc is not P:
            return
        try:
            ev = json.loads(raw)
        except ValueError:
            continue
        u = ev.get("step_update") or {}
        st["last"] = time.time()
        k, s, i = u.get("step_type"), u.get("state"), u.get("step_index")
        if ev.get("event") == "init":
            st["conv"] = ev.get("conversation_id") or ""
            saved.write_text(json.dumps({"conversation_id": st["conv"], "backend": BACKEND, "at": time.strftime("%F %T")}), encoding="utf-8")
        elif k == "agent_response":
            d = u.get("text_delta") or ""
            if d:
                st["phase"] = "写回复"
                b = buf.get(i, "") + d
                full[i] = full.get(i, "") + d
                if "\n" in b:  # 整行整行地吐，界面不闪
                    done, b = b.rsplit("\n", 1)
                    say(done, i not in started)
                    started.add(i)
                buf[i] = b
            if s == "DONE":
                if buf.get(i, "").strip() or i not in started and buf.get(i):
                    say(buf[i], i not in started)
                    started.add(i)
                buf.pop(i, None)
                if st["compact"] == 1 and full.get(i, "").strip():
                    st["grab"].append(full[i])
                if full.get(i, "").strip():  # 回复正文也记给前端
                    emit("message", message={"role": "assistant", "content": [{"type": "text", "text": full.pop(i)}]})
                if (u.get("usage") or {}).get("input_tokens"):
                    st["ctx"] = u["usage"]["input_tokens"] + u["usage"].get("output_tokens", 0)
                st["phase"] = ""
        elif k == "tool":
            ti = u.get("tool_info") or {}
            if s == "ACTIVE":
                tstart.setdefault(i, time.time())
                st["phase"] = "调用 " + strip(brief(ti))
            elif s in ("DONE", "ERROR"):
                dur = u.get("duration_seconds") or time.time() - tstart.pop(i, time.time())
                if "/antigravity-cli/mcp/" in json.dumps(ti.get("parameters") or {}):  # agy 调专用工具前自己读一下工具说明，不显示
                    st["phase"] = ""
                    continue
                err = (ti.get("error") or {}).get("message") if isinstance(ti.get("error"), dict) else ti.get("error")
                if err and "pre-tool hook" in str(err):
                    line(f"  {RED}⛔{OFF} {clip_ansi(brief(ti), W - 14)}")
                    line(f"    {DIM}⎿{OFF} {YEL}被权限钩子拦下：{clip(str(err).split('hook:', 1)[-1], W - 22)}")
                elif err or s == "ERROR":
                    line(f"  {RED}✗{OFF} {clip_ansi(brief(ti), W - 14)} {DIM}{dur:.1f}s")
                    line(f"    {DIM}⎿ {RED}{clip(err or ti.get('output') or '出错', W - 8)}")
                else:
                    line(f"  {GRN}✓{OFF} {clip_ansi(brief(ti), W - 14)} {DIM}{dur:.1f}s")
                    fl = first_line(ti.get("output"))
                    if fl:
                        line(f"    {DIM}⎿ {clip(strip(fl), W - 8)}")
                st["phase"] = ""
                emit("message", message={"role": "assistant", "content": [{"type": "toolCall", "name": ti.get("name"), "arguments": ti.get("parameters")}]})
                emit("message", message={"role": "toolResult", "toolName": ti.get("name"), "content": [{"type": "text", "text": str(ti.get("output") or err or "")[:3000]}]})
        elif ev.get("event") == "result":
            r = ev.get("result") or {}
            if "not recognized as a known model" in str(r.get("error") or "") and not st.get("restarting"):
                st["restarting"] = True
                line(f"{YEL}  agy 的模型列表还没加载好，10 秒后自动重连并重发")
                threading.Thread(target=restart, daemon=True).start()
                return
            if pending:
                pending.pop(0)
            st["stalls"] = 0
            for j, b in list(buf.items()):
                if b.strip():
                    say(b, j not in started)
            buf.clear()
            st["busy"] = max(0, st["busy"] - 1)
            took = int(time.time() - st["t0"])
            st["t0"], st["phase"] = time.time(), ""
            if r.get("status") != "SUCCESS":
                err = f"{r.get('status')} {r.get('error') or r.get('finished_reason') or ''}".strip()
                line(f"{RED}  这一轮出错：{clip(err, W - 12)}")
                emit("message", message={"role": "assistant", "content": [{"type": "text", "text": ""}], "errorMessage": err})
            for d in r.get("denied_actions") or []:
                line(f"  {RED}⛔{OFF} {YEL}被拦下：{d.get('display_name') or d.get('action')}")
            line(f"{DIM}  ── {took}s · 上下文 {st['ctx'] // 1000}k · 累计 {(r.get('usage') or {}).get('total_tokens', 0) // 1000}k tokens{' · 还有排队的' if st['busy'] else ''} ──")
            line()
            emit("message", message={"role": "assistant", "content": [{"type": "text", "text": ""}], "stopReason": "stop"})
            used = st["ctx"]  # 最后一次调模型的 input_tokens = 现在的上下文；result 里的 total_tokens 是整段对话累计的，不能用
            if st["compact"] == 1:
                st["grab"].extend(v for v in full.values() if v.strip())
                full.clear()
                if compact_finish(r.get("status") == "SUCCESS"):
                    return  # 新的 reader 接手了
            elif (used >= compact_at() and not st.get("restarting") and r.get("status") == "SUCCESS"
                  and time.time() - st["compact_fail"] > 1800):
                compact_start(f"到了 {used // 1000}k token（门槛 {compact_at() // 1000}k）")
    if not st.get("restarting") and proc is P:
        line(f"{RED}agy 退出了，退出码 {P.wait()}；看 {short(run / 'agy.err')}。输入 /q 关窗口")


def watcher():
    """替总控等派工通知：watch.py 退出就说明有事，把内容作为一条消息发过去，再接着等。"""
    while P.poll() is None:
        st["watch"] = "在等派工通知"
        try:
            r = subprocess.run([sys.executable, "-B", str(KIT / "watch.py"), "--session-dir", str(S)], capture_output=True, encoding="utf-8", errors="replace")
        except OSError as e:
            line(f"{RED}watch.py 起不来：{e}")
            st["watch"] = "watch 起不来"
            return
        try:
            n = json.loads(r.stdout.strip().splitlines()[-1])
        except (ValueError, IndexError):
            line(f"{RED}watch.py 异常退出：{clip((r.stderr or r.stdout).strip()[-200:], W - 30)}，一分钟后重试")
            time.sleep(60)
            continue
        if n.get("event") == "already_watching":
            st["watch"] = "别处已有 watch，一分钟后再试"
            time.sleep(60)
            continue
        if P.poll() is not None:
            return
        items = n.get("items") or []
        line(f"{YEL}▶ 派工通知{OFF}{DIM}（{'心跳' if n.get('event') == 'heartbeat' else f'{len(items)} 条要紧的'}，已转给{NAME}）")
        for x in items[-5:]:
            line(f"  {YEL}·{OFF} {clip(x.get('text') or json.dumps(x, ensure_ascii=False), W - 6)}")
        send("【派工通知，由窗口程序代 watch 转来，不是用户说的】\n" + json.dumps(n, ensure_ascii=False), who="派工通知")


def quit_(*_):
    try:
        os.killpg(P.pid, signal.SIGTERM)
    except OSError:
        pass
    SES.close()
    with OUT:
        sys.stdout.write(f"{E}r{E}{H};1H\n{DIM}已退出。接着聊：start.sh <会话> {A.role} --resume{OFF}\n\x1b]0;{NAME} · 已退出\x07")
        sys.stdout.flush()
    os._exit(0)


signal.signal(signal.SIGTERM, quit_)
signal.signal(signal.SIGHUP, quit_)
signal.signal(signal.SIGWINCH, lambda *_: st.update(resize=True))
HPATH = S / f"chat-{A.role}.history"
try:
    with open(HPATH, encoding="utf-8", errors="replace") as f:
        old = f.read().splitlines()[-REPLAY:]
except OSError:
    old = []
HIST = open(HPATH, "a", encoding="utf-8")
sys.stdout.write(f"{E}2J{E}H")
setup()
if old:  # 以前的对话放回屏幕，往上翻得到
    with OUT:
        sys.stdout.write(f"\x1b7{E}{H - 3};1H" + "".join(f"\r\n{x}{OFF}" for x in old) + "\x1b8")
        sys.stdout.flush()
    line(f"{DIM}  ── 以上是以前的对话（全部在 {short(HPATH)}，less -R 看）· {time.strftime('%m-%d %H:%M')} 重开窗口 ──", keep=False)
    line(keep=False)
line(f"{CYAN}{BOLD}{NAME}{OFF}  {DIM}agy/{A.model} · agent {A.agent}{' · 接着上次的对话' if A.resume else ''}")
line(f"{DIM}打字回车发送 · /s 看状态 · /compact 压缩换新对话 · /q 或 Ctrl-D 退出 · 前端日志 {short(run)}")
line()
for f in (reader, ticker, quota_loop, stall_guard):
    threading.Thread(target=f, daemon=True).start()
if A.opening:
    line(f"{GRN}›{OFF} {DIM}（开场）{OFF}{A.opening}")
    send(A.opening, who="开场")
if A.role == "main":
    threading.Thread(target=watcher, daemon=True).start()
PROMPT = f"\001{GRN}{BOLD}\002›\001{OFF}\002 "
while True:
    with OUT:
        sys.stdout.write(f"{E}{H};1H{E}2K")
        sys.stdout.flush()
    try:
        text = input(PROMPT).strip()
    except EOFError:
        quit_()
    except KeyboardInterrupt:
        line(f"{DIM}  （Ctrl-C 不能打断正在做的这一轮；要退出按 Ctrl-D 或输入 /q）")
        continue
    if P.poll() is not None or text in ("/q", "/quit", "/exit"):
        quit_()
    if text == "/compact":
        if st["compact"]:
            line(f"{DIM}  （已经在压缩了）")
        else:
            compact_start(f"{st['ctx'] // 1000}k token，手动压缩")
        continue
    if text in ("/s", "/status"):
        line(f"{DIM}  {strip(status_text()[0]).strip()} · agy 进程 {P.pid} · 会话号 {st['conv'] or '?'}")
        continue
    if text:
        line(f"{GRN}›{OFF} {text}")
        send(text)
