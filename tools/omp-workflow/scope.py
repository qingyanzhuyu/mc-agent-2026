#!/usr/bin/env python3
"""改动范围硬检查：越界就非 0 退出。不看谁写的、怎么写的，只看 git 里实际变了什么。
用法：scope.py <工作区> [--base <提交>] [--arch]   （--arch 用于架构层的卡：放开白名单，冻结文件仍然拦）"""
import argparse
import re
import subprocess

# 2026-11-28 用户解冻了 client/runtime/skills base|registry|testing/planner decision/loop engine（main 上可回退）
FROZEN = re.compile(r"^(AGENTS\.md|docs/05-.*"
                    r"|pyproject\.toml|uv\.lock|.*\.env|.*\.token\.json)$")
OK = re.compile(r"^(code/mcagent/(skills|loop|planner)/\w+\.py|code/mcagent/(client|runtime)\.py|code/tests/test_\w+\.py|docs/0[46]-.*\.md)$")
ap = argparse.ArgumentParser()
ap.add_argument("workspace")
ap.add_argument("--base", default="HEAD")
ap.add_argument("--arch", action="store_true")
a = ap.parse_args()


def git(*args):
    r = subprocess.run(["git", "-c", "core.quotepath=off", "-C", a.workspace, *args],
                       check=True, capture_output=True, encoding="utf-8")
    return [x for x in r.stdout.split("\0") if x]


files = sorted(set(git("diff", "--name-only", "--no-renames", "-z", a.base)) | set(git("ls-files", "-o", "--exclude-standard", "-z")))
# --arch（架构层的卡）：不限白名单，但冻结文件照样不许动（AGENTS.md 规定那几处要人类批准）
bad = [f for f in files if FROZEN.match(f) or (not a.arch and not OK.match(f))]
print(f"改动 {len(files)} 个文件，越界 {len(bad)} 个")
for f in bad:
    print("越界:", f, "(冻结)" if FROZEN.match(f) else "(不在白名单)")
raise SystemExit(1 if bad else 0)
