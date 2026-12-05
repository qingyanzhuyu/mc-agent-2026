#!/usr/bin/env python3
"""agy 角色的准备工作：工作区 agyws/（已在 agy 设置里信任）里的自定义 agent、MCP 专用工具、权限钩子。
  agyconf.py model <角色>                       这个角色走 agy 就打印模型名，否则什么都不打
  agyconf.py prepare <角色> <提示词文件> <omp 工具名,逗号分开>   写好交互窗口用的 agent 文件，打印 agent 名
自定义 agent 的 frontmatter 里不能写模型全名（写了 agy 就不认这个 agent），模型由命令行 --model 给。
"""
import json
import os
import sys
from pathlib import Path

KIT = Path(__file__).resolve().parent
WS = KIT / "agyws"
# omp 工具名 → agy 自带工具名；game_query / py_analyze / cards / remember 走 MCP（agy 自带 call_mcp_tool，不用列）
TOOLMAP = {"read": ["view_file"], "grep": ["grep_search"], "glob": ["find_by_name", "list_dir"], "web_search": ["search_web", "read_url_content"],
           "bash": ["run_command", "command_status"], "ask": ["ask_question"], "wait": ["wait"]}


def model(role):
    try:
        return json.loads((KIT / "agy.json").read_text(encoding="utf-8"))["roles"].get(role, "")
    except (OSError, ValueError, KeyError):
        return ""


def put(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.read_text(encoding="utf-8") == text:
        return
    tmp = path.with_name(f".{path.name}.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)  # 几个角色同时起也不会读到写了一半的文件


def ensure_ws():
    put(WS / ".agents" / "mcp_config.json", json.dumps({"mcpServers": {"aiamc": {
        "command": sys.executable, "args": ["-B", str(KIT / "agy_mcp.py")], "timeoutSeconds": 320}}}, ensure_ascii=False, indent=2) + "\n")
    hooks = json.dumps({"aiamc-guard": {"PreToolUse": [{"matcher": "*", "hooks": [
        {"type": "command", "command": f"{sys.executable} -B {KIT / 'agy_guard.py'}", "timeout": 15}]}]}}, ensure_ascii=False, indent=2) + "\n"
    put(WS / "hooks.json", hooks)  # agent frontmatter 里引用的那份
    put(WS / ".agents" / "hooks.json", hooks)  # 工作区那份（文档里的位置）：交互窗口里光靠 frontmatter 引用时有时不触发


def tool_notes():
    """专用工具的参数说明直接写进提示词：不然 agy 每次调之前要先读 ~/.gemini/antigravity-cli/mcp/aiamc/*.json，多一轮模型思考（12-02 实测约 10 秒）。"""
    sys.path.insert(0, str(KIT))
    from agy_mcp import TOOLS
    rows = [f"- `{k}`：{d}\n  参数 {json.dumps(s['properties'], ensure_ascii=False)}，必填 {s.get('required', [])}" for k, (_, d, s) in TOOLS.items()]
    return ("\n\n# 专用工具（不用先读说明文件，直接调）\n"
            "用 call_mcp_tool 调，ServerName 固定 \"aiamc\"，ToolName 是工具名，Arguments 是参数对象，例如 "
            "{\"ServerName\": \"aiamc\", \"ToolName\": \"cards\", \"Arguments\": {\"op\": \"show\", \"arg\": \"C-048\"}}。\n" + "\n".join(rows) +
            "\n\n提示词里的工具名是按 omp 写的，在这里对应：`web_search` = search_web；用 `read` 打开网页 = read_url_content；`read` 文件 = view_file；"
            "`grep` = grep_search；`glob` = find_by_name / list_dir；`bash` = run_command。" +
            "\n\n# 省时间\n- 每想一步都要等好几秒，所以互不依赖的工具调用（查几张卡、跑几个查询、读几个文件）放在同一步里一起发，不要一个一个等。\n"
            "- 能一次查清的别分几次查（cards list 可以一次给多个状态；py_analyze 一段脚本里把几个数一起算出来）。\n")


# omp 自带系统提示里管"怎么干活"的那部分（12-02 抓 omp 实际请求对比出来的），agy 没有，按我们这几个只读角色改写
GUIDE = """# 工作守则
- 证据优先：每个判断都带出处（日志库查询、报告、卡片、文件行号、数字）。没亲眼看到的写成「推测」，不要编造输出。
- 能再查一次就能减少不确定性时，就去查，不要停在「看起来说得通」。查回来是空的、太少或太窄，换个查法（换切片、换表、换时间段）再查。
- 工具和日志能回答的，不要问用户、也不要等用户确认；只有真要用户拍板的事才问。
- 还有能推进的就接着做，做完一个阶段不等于该停。卡住只算「工具够不着」：那就说清试过什么、还缺什么。
- 不打开猜出来的路径；小文件整篇读，大文件按行段读；读过的内容不要重读。
- 只解决真正要解决的，不加戏；按要求的格式交结果。
- 回复简洁：事实、决定、风险；不要客套、铺垫和套话总结。
"""


def project_rules(session):
    """omp 会自动把仓库 AGENTS.md 整篇塞进提示词（1.3 万字，大半是写代码的规矩）；agy 角色只做分析，用压缩版 项目要点.md（12-02 用户要求压缩）。"""
    try:
        return "\n\n" + (KIT / "项目要点.md").read_text(encoding="utf-8").strip() + "\n"
    except OSError:
        return ""


def prepare(role, body, omp_tools, headless=True, session=None):
    ensure_ws()
    body = GUIDE + project_rules(session or os.environ.get("AIAMC_SESSION", "")) + "\n" + body.strip() + tool_notes()
    tools = [t for o in omp_tools for t in TOOLMAP.get(o.strip(), [])] + (["finish"] if headless else [])  # 无头带 --json-schema 时要用 finish 交结果
    tools = list(dict.fromkeys(tools))
    name = f"aiamc-{role}"
    fm = "\n".join(["---", f"name: {name}", f"description: AIAMC 挂机流程的 {role} 角色（由 omp-workflow 生成，别手改）", "tools:",
                    *[f"  - {t}" for t in tools], "inheritCustomizations: false", "hooks:", "  - ../../hooks.json", "---", ""])
    put(WS / ".agents" / "agents" / f"{name}.md", fm + body.strip() + "\n")
    return name


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["model"] and len(a) == 2:
        print(model(a[1]))
    elif a[:1] == ["prepare"] and len(a) == 4:
        print(prepare(a[1], Path(a[2]).read_text(encoding="utf-8", errors="ignore"), a[3].split(","), headless=False))
    else:
        sys.exit(__doc__)
