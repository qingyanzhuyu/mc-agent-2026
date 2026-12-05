#!/usr/bin/env python3
"""逐个真调 config.yml 和 agy.json 里的模型（agy 的 hydrogen/neon、Codex 6.2-sol）。列表里有不等于能调通。每个模型只发一句话。
  check_models.py [角色]    只查一个角色，比如 default / advisor / builder"""
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

kit = Path(__file__).resolve().parent
roles = {}
for f in ["config.yml", *(["fallback.yml"] if os.environ.get("AIAMC_FALLBACK") else [])]:
    block = re.search(r"^modelRoles:.*?\n((?:   .*\n)+)", (kit / f).read_text(encoding="utf-8"), re.M).group(1)
    roles.update(re.findall(r"^   ([\w-]+):\s+(\S+)", block, re.M))
agy = json.loads((kit / "agy.json").read_text(encoding="utf-8")).get("roles", {}) if (kit / "agy.json").exists() else {}
for k, v in agy.items():  # agy.json 里列了的角色走 agy（总控在 config.yml 叫 default，在 agy.json 叫 main）
    roles.pop("default" if k == "main" else k, None)
    roles[k] = f"agy/{v}"
only = sys.argv[1] if len(sys.argv) > 1 else None  # 只查一个角色：check_models.py default
if only:
    only = "main" if only == "default" and "main" in roles else only
    roles = {only: roles[only]}
bad = 0
with tempfile.TemporaryDirectory() as d:
    for sel in sorted(set(roles.values())):
        if sel.startswith("agy/"):
            try:
                if sel[4:].startswith("claude:"):  # 12-03：走 Claude Code 的角色用 claude_shim.py 测
                    r = subprocess.run([sys.executable, "-B", str(Path(__file__).resolve().parent / "claude_shim.py"), "--model", sel[4:], "--output-format", "stream-json",
                                        "-p", "只回复 OK"], cwd=d, stdin=subprocess.DEVNULL, capture_output=True, encoding="utf-8", timeout=180)
                    j = next((e["result"] for e in map(json.loads, [x for x in r.stdout.splitlines() if x.startswith("{")]) if e.get("event") == "result"), {})
                else:
                    r = subprocess.run(["agy", "--model", sel[4:], "--output-format", "json", "--disable-slash-commands", "-p", "只回复 OK"], cwd=d,
                                       stdin=subprocess.DEVNULL, capture_output=True, encoding="utf-8", timeout=180)
                    j = json.loads(r.stdout or "{}")
                ok, why = j.get("status") == "SUCCESS", f"{sel} {j.get('error') or ''}{'' if r.stdout else r.stderr.strip()[-200:]}"
            except (subprocess.TimeoutExpired, ValueError) as e:
                ok, why = False, f"{sel} {type(e).__name__}"
            bad += not ok
            print("通" if ok else "不通", sel, "|", why[:140], "|", ",".join(k for k, v in roles.items() if v == sel))
            continue
        try:
            r = subprocess.run(["omp", "-p", "--no-session", "--no-tools", "--no-title", "--no-skills", "--no-rules", "--no-context-files",
                                "--mode", "json", "--model", sel, "只回复 OK"], cwd=d, stdin=subprocess.DEVNULL, capture_output=True, encoding="utf-8", timeout=120)
            msgs = [m for m in (json.loads(x).get("message") or {} for x in r.stdout.splitlines() if x.startswith("{")) if m.get("stopReason")]
            m = msgs[-1] if msgs else {}
            ok, why = m.get("stopReason") == "stop", f"{m.get('provider')}/{m.get('model')} {m.get('errorMessage') or ''}{'' if msgs else r.stderr.strip()}"
        except subprocess.TimeoutExpired:
            ok, why = False, "120 秒无响应"
        bad += not ok
        print("通" if ok else "不通", sel, "|", re.sub(r"projects/\d+", "projects/<id>", why)[:140], "|", ",".join(k for k, v in roles.items() if v == sel))
raise SystemExit(bad > 0)
