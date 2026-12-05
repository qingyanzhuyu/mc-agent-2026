#!/usr/bin/env python3
"""命中标记检查（门禁的一步，12-02 用户要求）：卡的 card_hit("C-xxx", ...) 要打在这次真正改动的代码里，
不然挂机里"命中了"也不代表改动被走到，判卡员只能判"没走到"，白占一条道。
  markcheck.py <工作区> --base <提交> --card C-xxx      不合格非 0 退出，输出写给执行者看的原因
规则（都只看 git diff，不看谁写的）：
1. 至少有一处本卡的 card_hit。实在没有能打的地方（比如只改了常量），在任一改动行上加注释 `# card_hit: 无（原因）` 就放行。
2. 标记要在 code/mcagent/ 下的代码里；打在 tools/、测试、脚本里的不算（挂机跑的 bot 走不到那里）。
3. 标记前后 10 行内要有这次改动的其他代码行（不算标记本身、import、注释、空行）；离改动远的标记测不出改动。
4. 不打在旧函数的入口：标记缩进和所在函数体第一层一样、而且这个函数不是这次新加的，就算入口（每次调用都命中）。
   确实只能打在那里的，在标记那一行末尾加注释 `# card_hit 在入口：理由` 放行。
版本里没有 code/mcagent/cardhit.py（太旧）的不检查。
"""
import argparse
import re
import subprocess
import sys
from pathlib import Path

NEAR = 10
ap = argparse.ArgumentParser()
ap.add_argument("workspace")
ap.add_argument("--base", required=True)
ap.add_argument("--card", required=True)
a = ap.parse_args()
WT = Path(a.workspace)


def git(*args):
    return subprocess.run(["git", "-c", "core.quotepath=off", "-C", str(WT), *args], check=True, capture_output=True,
                          encoding="utf-8", errors="replace").stdout


if not (WT / "code" / "mcagent" / "cardhit.py").exists():
    print("版本里没有 cardhit.py，不检查命中标记")
    sys.exit(0)

diff = git("diff", "-U0", "--no-renames", a.base, "HEAD")
HIT = re.compile(r"card_hit\(\s*[\"']" + re.escape(a.card) + r"[\"']")
TRIVIAL = re.compile(r"^\s*($|#|from\s+\S+\s+import\b|import\b)")
if re.search(r"^\+.*#\s*card_hit\s*[:：]\s*无", diff, re.M):
    print("执行者注明了本卡没有可打标记的地方，放行")
    sys.exit(0)

# 每个文件：新文件里加了的行号 → 内容；删掉的行落在新文件的哪个位置
files, cur, nline = {}, None, 0
for ln in diff.splitlines():
    if ln.startswith("+++ "):
        cur = ln[6:] if ln.startswith("+++ b/") else None
        if cur:
            files.setdefault(cur, {"add": {}, "del_at": []})
    elif ln.startswith("@@") and cur:
        m = re.match(r"@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@", ln)
        nline = int(m.group(1))
        if m.group(2) == "0":  # 纯删除：删在这一行之后
            files[cur]["del_at"].append(nline)
    elif cur and ln.startswith("+") and not ln.startswith("+++"):
        files[cur]["add"][nline] = ln[1:]
        nline += 1
    elif cur and ln.startswith("-") and not ln.startswith("---"):
        files[cur]["del_at"].append(nline)

bad, ok = [], []
marks = [(f, n, t) for f, d in files.items() for n, t in d["add"].items() if HIT.search(t)]
if not marks:
    print(f"没找到本卡的命中标记 card_hit(\"{a.card}\", ...)。挂机要靠它判断改动有没有被走到。"
          "请打在新行为真正发生的那一行附近；实在没有能打的地方（比如只改了常量），在任一改动行加注释 `# card_hit: 无（原因）`。")
    sys.exit(1)
for f, n, t in marks:
    where = f"{f}:{n}"
    if not f.startswith("code/mcagent/"):
        bad.append(f"{where} 不在 bot 代码里（code/mcagent/ 下），挂机跑的 bot 走不到这里")
        continue
    d = files[f]
    real = [k for k, v in d["add"].items() if k != n and not HIT.search(v) and not TRIVIAL.match(v)] + d["del_at"]
    if not any(abs(k - n) <= NEAR for k in real):
        bad.append(f"{where} 前后 {NEAR} 行内没有这次改动的代码，测不出改动有没有生效；请挪到改动的分支里")
        continue
    if "在入口" not in t:
        try:
            src = (WT / f).read_text(encoding="utf-8").splitlines()
        except OSError:
            src = []
        ind = len(t) - len(t.lstrip())
        for k in range(n - 2, -1, -1):  # 往上找所在函数：缩进比标记浅的第一个 def（跳过上面并列的内嵌函数）
            m = re.match(r"^(\s*)(async\s+)?def\s", src[k]) if k < len(src) else None
            if m and len(m.group(1)) < ind:
                body = len(m.group(1)) + 4
                code = [x for x in src[k + 1:n - 1] if x.strip() and not x.strip().startswith(("#", '"""', "'''"))]
                if ind <= body and len(code) <= 5 and (k + 1) not in d["add"]:  # 函数第一层、开头几行：每次调用都命中
                    bad.append(f"{where} 打在旧函数 {src[k].strip()[:60]} 的开头（入口），每次调用都会命中；"
                               "请挪进新加的判断分支里，确实只能打这里就在行末加 `# card_hit 在入口：理由`")
                break
    if not bad or not bad[-1].startswith(where):
        ok.append(where)

print(f"命中标记 {len(marks)} 处：合格 {len(ok)}，不合格 {len(bad)}")
for b in bad:
    print("不合格:", b)
if bad and not ok:
    sys.exit(1)
