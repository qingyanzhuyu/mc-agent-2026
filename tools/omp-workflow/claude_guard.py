#!/usr/bin/env python3
"""Claude Code 角色的权限闸（PreToolUse 钩子，12-03 起总控、判卡改走 Claude Code）。
规则和 agy 的一模一样：把 Claude 的工具名、参数换成 agy 的叫法，交给 agy_guard.decide 判；角色取自环境变量 AIAMC_ROLE。
输出 Claude Code 钩子的格式：{"hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": allow|deny, ...}}。
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import agy_guard  # noqa: E402

# Claude Code 自己的、不碰外界的工具：交结果、按需加载工具说明、记待办
HARMLESS = {"StructuredOutput", "ToolSearch", "TodoWrite"}


def to_agy(name, inp):
    """Claude 工具 → (agy 工具名, agy 参数)。认不出的原样返回，agy_guard 会按「这个角色不能用」拒掉。"""
    inp = inp if isinstance(inp, dict) else {}
    if name.startswith("mcp__"):
        _, server, tool = (name.split("__", 2) + ["", ""])[:3]
        return "call_mcp_tool", {"ServerName": server, "ToolName": tool, "Arguments": inp}
    if name == "Bash":
        return "run_command", {"CommandLine": inp.get("command", "")}
    if name == "Read":
        return "view_file", {"AbsolutePath": inp.get("file_path", "")}
    if name == "Grep":
        return "grep_search", {"Query": inp.get("pattern", ""), "SearchPath": inp.get("path", ""), "Includes": inp.get("glob", "")}
    if name == "Glob":
        return "find_by_name", {"SearchDirectory": inp.get("path", ""), "Pattern": inp.get("pattern", "")}
    if name == "WebSearch":
        return "search_web", {"query": inp.get("query", "")}
    if name == "WebFetch":
        return "read_url_content", {"Url": inp.get("url", "")}
    return name, inp


def decide(name, inp):
    if name in HARMLESS:
        return "allow", ""
    aname, aargs = to_agy(name, inp)
    d, why = agy_guard.decide(aname, aargs)
    return ("allow" if d in ("allow", "auto_approve") else "deny"), why


def main():
    name = ""
    try:
        d = json.load(sys.stdin)
        name = str(d.get("tool_name") or "")
        decision, why = decide(name, d.get("tool_input") or {})
    except Exception as e:  # 看不懂就拒绝
        decision, why = "deny", f"权限闸出错：{type(e).__name__}"
    try:
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "agyws", "guard.log"), "a", encoding="utf-8") as f:
            f.write(json.dumps({"t": time.strftime("%m-%d %H:%M:%S"), "role": agy_guard.ROLE, "via": "claude", "tool": name,
                                "decision": decision, "why": why}, ensure_ascii=False) + "\n")
    except Exception:
        pass
    print(json.dumps({"hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": decision,
                                             **({"permissionDecisionReason": why} if why else {})}}, ensure_ascii=False))


if __name__ == "__main__":
    main()
