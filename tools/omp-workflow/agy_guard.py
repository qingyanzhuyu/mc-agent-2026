#!/usr/bin/env python3
"""agy 角色的权限闸（PreToolUse 钩子），对应 guard.ts 里给 omp 的那部分。
agy 把要调的工具以 JSON 从 stdin 给过来，这里输出 {"decision": allow / auto_approve / deny}。角色取自继承下来的环境变量 AIAMC_ROLE，模型改不了。
默认拒绝：只放行这个角色用得上的工具；agy 自带的写文件、浏览器、子代理、定时任务一律不给（agy 角色都不写代码，写代码的执行者还在 omp 上）。
"""
import json
import os
import re
import sys

ROLE = os.environ.get("AIAMC_ROLE", "")
READ = {"view_file", "read_file", "grep_search", "find_by_name", "list_dir", "list_resources", "read_resource", "command_status", "wait", "wait_5_seconds", "finish"}
WEB = {"search_web", "read_url_content"}
TOOLS = {  # 每个角色能用的 agy 工具（专用工具都走 call_mcp_tool，单独判）
    "main": READ | WEB | {"run_command", "ask_question", "manage_task"},
    "advisor": READ | WEB | {"ask_question"},
    "innovator": READ | WEB,
    "judge": READ,
    "reviewer": READ | {"run_command"},
    "triage": READ | {"run_command"},  # 12-02 冲突分诊：只读 + 只读 git
}
MCP_OK = {"aiamc"}
SECRET = re.compile(r"(^|/)(\.env(\.(?!example)[\w.-]+)?|\.token\.json|auth\.json)$")
PROTECT = re.compile(r"cards\.py|cards\.jsonl|ledger\.jsonl|flow\.json|game\.sqlite.*(>|rm )|\.env\b|\.token\.json")
MAIN_BASH = re.compile(r"^(python3 -B \S*omp-workflow/(dispatch|gamelog|check_models|brief)\.py\b|git (-C \S+ )?(status|log|diff|show|branch --list|worktree list)\b|ls\b)")
REVIEWER_BASH = re.compile(r"^(uv (--directory \S+ )?run (--project \S+ )?python -m (compileall|unittest|mcagent\.smoke --dry)|python3 (-B )?\S*scope\.py |git (-C \S+ )?(status|diff|log|show))")
META = re.compile(r"[;&|<>`$\n]")


def strings(x):
    if isinstance(x, str):
        yield x
    elif isinstance(x, dict):
        for v in x.values():
            yield from strings(v)
    elif isinstance(x, list):
        for v in x:
            yield from strings(v)


def decide(name, args):
    if ROLE not in TOOLS:
        return "deny", f"不认识的角色 {ROLE or '(没设 AIAMC_ROLE)'}"
    for s in strings(args):
        for tok in re.split(r"[\s'\"=]+", s):
            if SECRET.search(tok.rstrip(":,;")):
                return "deny", "密钥文件不可访问"
    if name == "call_mcp_tool":
        server = str(args.get("ServerName") or args.get("serverName") or "")
        if server not in MCP_OK:
            return "deny", f"只能用 aiamc 的专用工具，不能用 {server}"
        return "auto_approve", ""  # 无头模式下 allow 不够，MCP 会被拒；auto_approve 文档没写但有效
    if name.startswith("mcp_"):
        return ("auto_approve", "") if name.startswith("mcp_aiamc_") else ("deny", "只能用 aiamc 的专用工具")
    if name not in TOOLS[ROLE]:
        return "deny", f"{ROLE} 不能用 {name}"
    if name == "run_command":
        cmd = str(args.get("CommandLine") or args.get("commandLine") or "").strip()
        if PROTECT.search(cmd):
            return "deny", "卡片、流程参数和密钥只能走专用工具"
        rule = MAIN_BASH if ROLE == "main" else REVIEWER_BASH
        if not rule.search(cmd) or META.search(cmd):
            return "deny", ("总控的终端只能跑 dispatch.py、gamelog.py、brief.py、check_models.py、ls 和只读 git" if ROLE == "main"
                            else "审核员只能逐条跑只读 git（git -C 目录）、scope.py 和测试命令（uv --directory 目录 run python -m unittest …），不要 cd / 管道")
        return "auto_approve", ""
    return "allow", ""


def main():
    try:
        d = json.load(sys.stdin)
        tc = d.get("toolCall") or {}
        decision, why = decide(str(tc.get("name") or ""), tc.get("args") or {})
    except Exception as e:  # 看不懂就拒绝
        decision, why = "deny", f"权限闸出错：{type(e).__name__}"
    try:  # 审计：谁调了什么、放没放行（agyws/guard.log）
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "agyws", "guard.log"), "a", encoding="utf-8") as f:
            f.write(json.dumps({"t": __import__("time").strftime("%m-%d %H:%M:%S"), "role": ROLE, "tool": tc.get("name") if "tc" in dir() else "",
                                "decision": decision, "why": why}, ensure_ascii=False) + "\n")
    except Exception:
        pass
    print(json.dumps({"decision": decision, **({"reason": why} if why else {})}, ensure_ascii=False))


if __name__ == "__main__":
    main()
