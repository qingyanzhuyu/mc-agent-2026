#!/usr/bin/env python3
"""把 Claude Code 装成 agy 的样子（12-03 用户：agy 额度不够，总控用 sonnet-5.5 medium、判卡用 opus-5.5 medium，走 Claude Code）。
omprole.py / chat.py / check_models.py 原来怎么调 agy，就怎么调这个；agy.json 里角色的模型写成 claude:<模型>:<effort> 就走这里。
  claude_shim.py --agent aiamc-judge --model claude:claude-opus-5-5:medium --output-format stream-json --json-schema '{..}' --add-dir S -p "任务"
  claude_shim.py --agent aiamc-main --model claude:claude-sonnet-5-5:medium --input-format stream-json --output-format stream-json [--conversation <会话号>]
系统提示和能用的工具取自 agyconf.prepare 写好的 agent 文件（agyws/.agents/agents/<名>.md）；专用工具走同一个 agy_mcp.py（MCP），
权限走 claude_guard.py 钩子（规则就是 agy_guard 的）。claude 的事件流原样转成 agy 的：init / step_update(agent_response, tool) / result。
不读用户自己的 Claude 设置（--setting-sources project,local，工作目录是没有 CLAUDE.md 的 agyws），不存会话以外的东西。
"""
import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

KIT = Path(__file__).resolve().parent
WS = KIT / "agyws"
LIMIT = Path(os.environ.get("AIAMC_CLAUDE_LIMIT") or WS / ".claude-limit.json")  # 最近一次看到的 Claude 额度（rate_limit_event），所有角色共用
FBLOG = WS / "claude-fallback.log"
TOOLMAP = {"view_file": "Read", "grep_search": "Grep", "find_by_name": "Glob", "list_dir": "Glob", "run_command": "Bash",
           "search_web": "WebSearch", "read_url_content": "WebFetch"}
NOTE = ("\n\n# 在 Claude Code 里的用法（覆盖上面按 agy 写的说法）\n"
        "- 专用工具直接按工具名调：mcp__aiamc__cards、mcp__aiamc__game_query、mcp__aiamc__py_analyze、mcp__aiamc__remember 等，参数就是上面写的 Arguments 对象；不要找 call_mcp_tool。\n"
        "- 读文件用 Read（绝对路径），搜内容用 Grep，找文件用 Glob，终端用 Bash（规则同上：一条命令一件事，不用管道、分号、cd）。\n"
        "- 结果按要求的 JSON 交回（有结构化输出工具就用它交）。\n")


def args(argv):
    a = {"add_dir": [], "agent": "", "model": "", "input": "", "schema": "", "conv": "", "prompt": None, "timeout": 0}
    i = 0
    while i < len(argv):
        k = argv[i]
        v = argv[i + 1] if i + 1 < len(argv) else ""
        if k == "--agent":
            a["agent"] = v
        elif k == "--model":
            a["model"] = v
        elif k == "--input-format":
            a["input"] = v
        elif k == "--json-schema":
            a["schema"] = v
        elif k in ("--conversation", "-r", "--resume"):
            a["conv"] = v
        elif k == "--add-dir":
            a["add_dir"].append(v)
        elif k == "-p":
            a["prompt"] = v
        elif k == "--print-timeout":
            a["timeout"] = int(re.sub(r"\D", "", v) or 0)
        elif k in ("--disable-slash-commands",):
            i += 1
            continue
        elif k == "--output-format":
            pass
        else:
            i += 1
            continue
        i += 2
    return a


def agent_file(name):
    """agyconf.prepare 写的 agent 文件 → (系统提示, Claude 工具名列表)。没写过就只给只读工具。"""
    p = WS / ".agents" / "agents" / f"{name}.md"
    if not p.exists():
        return "", ["Read", "Grep", "Glob"]
    fm, body = p.read_text(encoding="utf-8").split("---\n", 2)[1:3]
    tools = [TOOLMAP[t] for t in re.findall(r"^\s+- (\w+)\s*$", fm, re.M) if t in TOOLMAP]
    return body.strip() + NOTE, list(dict.fromkeys(tools)) or ["Read"]


def prep(a, run_dir):
    m = a["model"].split(":")
    model, effort = (m[1] if len(m) > 1 else "sonnet"), (m[2] if len(m) > 2 else "medium")
    system, tools = agent_file(a["agent"])
    run_dir.mkdir(parents=True, exist_ok=True)
    sp = run_dir / f"{a['agent'] or 'role'}.system.md"
    sp.write_text(system, encoding="utf-8")
    mcp = run_dir / "mcp.json"
    mcp.write_text(json.dumps({"mcpServers": {"aiamc": {"command": sys.executable, "args": ["-B", str(KIT / "agy_mcp.py")]}}}), encoding="utf-8")
    settings = run_dir / "settings.json"
    settings.write_text(json.dumps({"hooks": {"PreToolUse": [{"matcher": "*", "hooks": [
        {"type": "command", "command": f"{sys.executable} -B {KIT / 'claude_guard.py'}", "timeout": 15}]}]}}), encoding="utf-8")
    cmd = ["claude", "-p", "--model", model, "--effort", effort, "--output-format", "stream-json", "--verbose",
           "--tools", ",".join(tools), "--mcp-config", str(mcp), "--strict-mcp-config", "--settings", str(settings),
           "--setting-sources", "project,local", "--append-system-prompt-file", str(sp), "--disable-slash-commands"]
    for d in a["add_dir"]:
        cmd += ["--add-dir", d]
    if a["schema"]:
        cmd += ["--json-schema", a["schema"]]
    if a["conv"]:
        cmd += ["--resume", a["conv"]]
    return cmd


def out(ev):
    sys.stdout.write(json.dumps(ev, ensure_ascii=False) + "\n")
    sys.stdout.flush()


# ---- 12-03 用户「额度用完后自动换成 agy」：Claude 额度满了（或快满）就改走 agy，模型取 agy.json 的 claude_fallback[角色] ----
def conf():
    try:
        return json.loads((KIT / "agy.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def fallback_model(agent):
    return (conf().get("claude_fallback") or {}).get(agent.removeprefix("aiamc-"), "")


def note(msg):
    try:
        with open(FBLOG, "a", encoding="utf-8") as f:
            f.write(f"{time.strftime('%m-%d %H:%M:%S')} {msg}\n")
    except OSError:
        pass
    sys.stderr.write(msg + "\n")
    sys.stderr.flush()


def save_limit(info):
    try:
        LIMIT.write_text(json.dumps({**info, "seen": time.time()}, ensure_ascii=False), encoding="utf-8")
    except OSError:
        pass


def limited():
    """现在该不该绕开 Claude：返回原因（空 = 照常走 Claude）。依据是最近一次的额度信息（各角色每次调用都会刷新）。"""
    c = conf()
    if c.get("claude_force_fallback"):
        return "agy.json claude_force_fallback=true"
    try:
        d = json.loads(LIMIT.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return ""
    now, at = time.time(), float(c.get("claude_fallback_at", 0.98))
    if d.get("status") not in (None, "allowed", "allowed_warning") and now < float(d.get("resetsAt") or now + 600):
        return f"Claude 额度已满（{d.get('rateLimitType', '')}，{time.strftime('%H:%M', time.localtime(float(d.get('resetsAt') or now)))} 重置）"
    for k, w in (d.get("unifiedWindows") or {}).items():
        if float(w.get("utilization") or 0) >= at and now < float(w.get("resetsAt") or 0):
            return f"Claude {k} 额度已用 {float(w['utilization']):.0%}（{time.strftime('%H:%M', time.localtime(float(w['resetsAt'])))} 重置）"
    return ""


LIMIT_ERR = re.compile(r"usage limit|rate.?limit|limit reached|limit will reset|429|out of (extra )?usage", re.I)


def agy_argv(argv, model):
    """原来给 shim 的参数 → 给 agy 的：换模型；对话号只认 agy 的（带 agy: 前缀），Claude 的会话号丢掉开新对话。"""
    res, i = [], 0
    while i < len(argv):
        k = argv[i]
        if k == "--model" and i + 1 < len(argv):
            res += [k, model]
            i += 2
            continue
        if k in ("--conversation", "-r", "--resume") and i + 1 < len(argv):
            if argv[i + 1].startswith("agy:"):
                res += ["--conversation", argv[i + 1][4:]]
            i += 2
            continue
        res.append(k)
        i += 1
    return [os.environ.get("AIAMC_AGY", "agy"), *res]


def relay(p):
    """agy 的事件原样转出去，只把 init 的会话号加上 agy: 前缀（chat.py 存下来，下次续对话时 shim 认得是 agy 的）。"""
    for raw in p.stdout:
        try:
            ev = json.loads(raw)
        except ValueError:
            continue
        if ev.get("event") == "init" and ev.get("conversation_id") and not str(ev["conversation_id"]).startswith("agy:"):
            ev["conversation_id"] = "agy:" + str(ev["conversation_id"])
        out(ev)


def say(text):
    out({"event": "step_update", "step_update": {"step_type": "agent_response", "step_index": 0, "state": "ACTIVE", "text_delta": text}})
    out({"event": "step_update", "step_update": {"step_type": "agent_response", "step_index": 0, "state": "DONE", "usage": {}}})


def agy_tool(name, inp):
    """Claude 的工具调用 → agy 窗口认得的样子（chat.py 的 brief() 按 agy 的参数名显示）。"""
    inp = inp if isinstance(inp, dict) else {}
    if name.startswith("mcp__"):
        _, server, tool = (name.split("__", 2) + ["", ""])[:3]
        return "call_mcp_tool", {"ServerName": server, "ToolName": tool, "Arguments": inp}
    if name == "Bash":
        return "run_command", {"CommandLine": inp.get("command", "")}
    if name == "Read":
        return "view_file", {"AbsolutePath": inp.get("file_path", ""), **({"StartLine": inp["offset"]} if inp.get("offset") else {})}
    if name == "Grep":
        return "grep_search", {"Query": inp.get("pattern", ""), "SearchPath": inp.get("path", "")}
    if name == "Glob":
        return "find_by_name", {"SearchDirectory": inp.get("path", ""), "Pattern": inp.get("pattern", "")}
    if name == "WebSearch":
        return "search_web", {"query": inp.get("query", "")}
    if name == "WebFetch":
        return "read_url_content", {"Url": inp.get("url", "")}
    return name, inp


def text_of(c):
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        return "\n".join(x.get("text", "") for x in c if isinstance(x, dict) and x.get("type") == "text")
    return str(c or "")


def pump(p, fb=None):
    """claude stdout → agy 事件。每个 result 之后清零本轮计数；累计 token 跨轮相加（agy 的 total_tokens 也是累计的）。
    fb 不为空（有 agy 可退）时：看到额度被拒、或者这一轮因额度报错，就不再往下转，返回 "fallback" 让调用方改走 agy。"""
    step, tools, total, sent_init = 0, {}, 0, False
    for raw in p.stdout:
        try:
            ev = json.loads(raw)
        except ValueError:
            continue
        t = ev.get("type")
        if t == "rate_limit_event":
            info = ev.get("rate_limit_info") or {}
            save_limit(info)
            if fb and info.get("status") not in (None, "allowed", "allowed_warning"):
                return "fallback"
            continue
        if t == "result" and fb and (ev.get("is_error") or ev.get("subtype") not in (None, "success")) \
                and LIMIT_ERR.search(f"{ev.get('result')} {ev.get('subtype')} {ev.get('api_error_status') or ''}"):
            save_limit({"status": "rejected", "resetsAt": time.time() + 900, "from": "result_error"})
            return "fallback"
        if t == "system" and ev.get("subtype") == "init" and not sent_init:
            sent_init = True
            out({"event": "init", "conversation_id": ev.get("session_id", "")})
        elif t == "assistant":
            msg = ev.get("message") or {}
            u = msg.get("usage") or {}
            ctx = int(u.get("input_tokens") or 0) + int(u.get("cache_read_input_tokens") or 0) + int(u.get("cache_creation_input_tokens") or 0)
            usage = {"input_tokens": ctx, "output_tokens": int(u.get("output_tokens") or 0)}
            for b in msg.get("content") or []:
                if b.get("type") == "text" and b.get("text", "").strip():
                    step += 1
                    out({"event": "step_update", "step_update": {"step_type": "agent_response", "step_index": step, "state": "ACTIVE", "text_delta": b["text"]}})
                    out({"event": "step_update", "step_update": {"step_type": "agent_response", "step_index": step, "state": "DONE", "usage": usage}})
                elif b.get("type") == "tool_use":
                    step += 1
                    name, params = agy_tool(b.get("name", ""), b.get("input"))
                    tools[b.get("id")] = (step, name, params, time.time())
                    out({"event": "step_update", "step_update": {"step_type": "tool", "step_index": step, "state": "ACTIVE",
                                                                  "tool_info": {"name": name, "parameters": params}}})
        elif t == "user":
            for b in (ev.get("message") or {}).get("content") or []:
                if not isinstance(b, dict) or b.get("type") != "tool_result":
                    continue
                i, name, params, t0 = tools.pop(b.get("tool_use_id"), (step, "tool", {}, time.time()))
                body = text_of(b.get("content"))
                err = bool(b.get("is_error"))
                if err and re.search(r"hook|权限闸|不能用|只能", body):
                    body = "pre-tool hook: " + body
                out({"event": "step_update", "step_update": {"step_type": "tool", "step_index": i, "state": "ERROR" if err else "DONE",
                                                              "duration_seconds": round(time.time() - t0, 1),
                                                              "tool_info": {"name": name, "parameters": params,
                                                                            **({"error": body[:2000]} if err else {"output": body[:6000]})}}})
        elif t == "result":
            u = ev.get("usage") or {}
            total += sum(int(u.get(k) or 0) for k in ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens", "output_tokens"))
            so = ev.get("structured_output")
            resp = json.dumps(so, ensure_ascii=False) if isinstance(so, dict) else (ev.get("result") or "")
            bad = bool(ev.get("is_error")) or ev.get("subtype") not in (None, "success")
            out({"event": "result", "result": {"status": "ERROR" if bad else "SUCCESS", "response": resp,
                                              **({"error": f"{ev.get('subtype')} {text_of(ev.get('result'))[:300]}".strip()} if bad else {}),
                                              "usage": {"total_tokens": total}, "cost_usd": ev.get("total_cost_usd")}})
            step, tools = 0, {}


def main():
    argv = sys.argv[1:]
    a = args(argv)
    env = {**os.environ}
    fb = fallback_model(a["agent"])
    why = limited() if fb else ""
    if fb and not why and a["conv"].startswith("agy:"):
        a["conv"] = ""  # 上次是 agy 续的对话，Claude 这边接不上，开新对话
        note(f"{a['agent']}：Claude 额度回来了，从 agy 换回 Claude（开新对话）")
    if why:  # 额度满了：直接走 agy
        note(f"{a['agent']}：{why}，改走 agy {fb}")
        if a["prompt"] is None:
            say(f"（{why}，这次起改走 agy {fb}" + ("，接着上次的 agy 对话）" if a["conv"].startswith("agy:") else "，开了新对话）"))
        p = subprocess.Popen(agy_argv(argv, fb), cwd=WS, env=env, stdin=subprocess.DEVNULL if a["prompt"] is not None else None,
                             stdout=subprocess.PIPE, encoding="utf-8", errors="replace", bufsize=1)
        relay(p)
        os._exit(p.wait() or 0)
    run_dir = Path(os.environ.get("AIAMC_SESSION") or "/tmp") / "claude-shim" / f"{a['agent'] or 'x'}-{os.getpid()}"
    cmd = prep(a, run_dir)
    if a["prompt"] is not None:  # 无头一次性
        p = subprocess.Popen([*cmd, a["prompt"]], cwd=WS, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, encoding="utf-8", errors="replace")
        if a["timeout"]:
            threading.Timer(a["timeout"] + 60, p.kill).start()
        if pump(p, fb) == "fallback":  # 跑到一半额度满了：整个任务交给 agy 重跑（Claude 这边的半截结果不交）
            p.kill()
            p.wait()
            note(f"{a['agent']}：{limited() or 'Claude 额度满了'}，这次任务改走 agy {fb} 重跑")
            q = subprocess.Popen(agy_argv(argv, fb), cwd=WS, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, encoding="utf-8", errors="replace")
            relay(q)
            os._exit(q.wait() or 0)
        p.wait()
        os._exit(p.returncode or 0)
    # 对话窗口：stdin 上是 agy 格式的 {"event":"user","message":{...}}，转成 claude 的 {"type":"user","message":{...}}
    p = subprocess.Popen([*cmd, "--input-format", "stream-json"], cwd=WS, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         encoding="utf-8", errors="replace", bufsize=1)
    cur = {"p": p, "agy": False, "pending": []}  # pending：Claude 还没答完的那几条，换 agy 时重发
    lock = threading.Lock()

    def send(raw_ev):
        m = raw_ev.get("message") or {}
        if cur["agy"]:
            line = json.dumps(raw_ev, ensure_ascii=False)
        else:
            line = json.dumps({"type": "user", "message": {"role": "user", "content": m.get("content", "")}}, ensure_ascii=False)
            cur["pending"].append(raw_ev)
        cur["p"].stdin.write(line + "\n")
        cur["p"].stdin.flush()

    def feed():
        for raw in sys.stdin:
            try:
                ev = json.loads(raw)
            except ValueError:
                continue
            try:
                with lock:
                    send(ev)
            except (BrokenPipeError, OSError):
                time.sleep(1)  # 正在换 agy：等一下再发一次
                try:
                    with lock:
                        send(ev)
                except (BrokenPipeError, OSError):
                    return
        try:
            cur["p"].stdin.close()
        except OSError:
            pass

    threading.Thread(target=feed, daemon=True).start()

    # 每答完一轮清掉 pending：包一层 out，看到 result 就清
    global out
    _out = out

    def out(ev):  # noqa: F811
        if ev.get("event") == "result" and not cur["agy"]:
            cur["pending"].clear()
        _out(ev)

    if pump(p, fb) != "fallback":
        os._exit(p.wait() or 0)
    note(f"{a['agent']}：{limited() or 'Claude 额度满了'}，对话改走 agy {fb}（新对话，重发没答完的 {len(cur['pending'])} 条）")
    with lock:
        p.kill()
        q = subprocess.Popen(agy_argv(argv, fb), cwd=WS, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                             encoding="utf-8", errors="replace", bufsize=1)
        cur.update(p=q, agy=True)
        say(f"（{limited() or 'Claude 额度满了'}，改走 agy {fb}，开了新对话；之前的来龙去脉看 总控备忘.md）")
        for ev in cur["pending"]:
            q.stdin.write(json.dumps(ev, ensure_ascii=False) + "\n")
        q.stdin.flush()
    relay(q)
    os._exit(q.wait() or 0)


if __name__ == "__main__":
    main()
