#!/usr/bin/env python3
"""git 合并驱动：两边改的不是同一处，就都留下，不算冲突。
12-04 用户「代码冲突判定放宽，如果是写的不一样的地方可以不动」。

git 自带的三方合并把「挨得太近」的改动也判成冲突（比如两张卡在同一个函数里各改了相邻几行，
或者都在工作日志同一处末尾追加一段）。这里先照常合（histogram 差分），剩下的每个冲突块再细看：
  - 一边没改 / 两边改得一样 → 取改了的那边；
  - 两边改的原行不重叠（只是相邻）→ 两边的改动都套上；
  - 两边在同一处都是纯新增（没删原行）→ 两段都留（先测试分支已有的，再这张卡的）；
  - 两边改了同一批原行 → 真冲突，照旧报冲突（交对齐重写）。
套歪了靠后面的门禁（编译 + 全量单测）拦。

只在挂机会话目录（soak-omp 下的测试分支工作区、variants 工作区）里放宽；别处合并照 git 原样。
由 .git/info/attributes 里 `*.py merge=aiamc-relax` 等启用，驱动配置：
  git config merge.aiamc-relax.driver "python3 -B <本文件> %O %A %B %L %P"
用法（git 调）：merge_relax.py <base> <ours，结果写回这里> <theirs> <标记长度> <路径>
"""
import difflib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

SCOPE = "/mcagent/logs/soak-omp/"
from _root import SOAK
LOG = SOAK / "dispatch" / "merge_relax.jsonl"


def merge_file(ours, base, theirs, marker):
    """git merge-file --diff3，返回 (文本, 冲突数)。不改文件。"""
    r = subprocess.run(["git", "merge-file", "-p", "--diff3", "--diff-algorithm=histogram", f"--marker-size={marker}",
                        "-L", "ours", "-L", "base", "-L", "theirs", ours, base, theirs], capture_output=True)
    if r.returncode < 0 or r.returncode > 127:
        raise RuntimeError(r.stderr.decode("utf-8", "replace"))
    return r.stdout.decode("utf-8", "surrogateescape"), r.returncode


def changes(base, side):
    """base → side 的改动：[(起, 止, 新行)]，按 base 行号。纯新增是 起 == 止。"""
    out = []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, base, side, autojunk=False).get_opcodes():
        if tag != "equal":
            out.append((i1, i2, side[j1:j2]))
    return out


def resolve(ours, base, theirs):
    """一个冲突块；合得上返回合并后的行，合不上返回 None。"""
    if ours == base or ours == theirs:
        return theirs
    if theirs == base:
        return ours
    a, b = changes(base, ours), changes(base, theirs)
    for i1, i2, _ in a:
        for j1, j2, _ in b:
            if i1 == i2 and j1 == j2:
                continue  # 同一处都是纯新增：两段都留
            if i1 == i2 and j1 < i1 < j2 or j1 == j2 and i1 < j1 < i2:
                return None  # 一边往另一边删改的原行中间插：分不清
            if i1 < j2 and j1 < i2:
                return None  # 改了同一批原行：真冲突
            # 其余：只是相邻（含紧挨着别人改的行新增），位置明确，两边都套
    edits = sorted([(i1, i2, 0, new) for i1, i2, new in a] + [(j1, j2, 1, new) for j1, j2, new in b])
    out, pos = [], 0
    for i1, i2, _, new in edits:
        out += base[pos:i1]
        out += new
        pos = max(pos, i2)
    return out + base[pos:]


def relax(text, marker):
    """把 merge-file 的 diff3 输出里能合的冲突块合掉；返回 (文本, 剩几个冲突, 合掉几个)。"""
    lines = text.splitlines(keepends=True)
    lt, mid, eq, gt = "<" * marker, "|" * marker, "=" * marker, ">" * marker
    out, i, left, fixed = [], 0, 0, 0
    while i < len(lines):
        if not lines[i].startswith(lt):
            out.append(lines[i])
            i += 1
            continue
        try:
            b = next(k for k in range(i + 1, len(lines)) if lines[k].startswith(mid))
            m = next(k for k in range(b + 1, len(lines)) if lines[k].startswith(eq))
            e = next(k for k in range(m + 1, len(lines)) if lines[k].startswith(gt))
        except StopIteration:
            out += lines[i:]
            left += 1
            break
        got = resolve(lines[i + 1:b], lines[b + 1:m], lines[m + 1:e])
        if got is None:
            out += lines[i:e + 1]
            left += 1
        else:
            out += got
            fixed += 1
        i = e + 1
    return "".join(out), left, fixed


def note(**kw):
    try:
        with LOG.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"at": time.strftime("%F %T"), "cwd": os.getcwd(), **kw}, ensure_ascii=False) + "\n")
    except OSError:
        pass


def main():
    base, ours, theirs, marker, path = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4] or 7), sys.argv[5]
    text, n = merge_file(ours, base, theirs, marker)
    if n and (SCOPE in os.getcwd() + "/" or os.environ.get("AIAMC_RELAX_ANY")):
        text, left, fixed = relax(text, marker)
        if fixed:
            note(path=path, fixed=fixed, left=left)
        n = left
    if n:
        # 合不上：照 git 原样留冲突标记（两段式，和平时一样），报冲突
        plain = subprocess.run(["git", "merge-file", "-p", "--diff-algorithm=histogram", f"--marker-size={marker}",
                                "-L", "ours", "-L", "base", "-L", "theirs", ours, base, theirs], capture_output=True).stdout
        Path(ours).write_bytes(plain)
        return 1
    Path(ours).write_text(text, encoding="utf-8", errors="surrogateescape")
    return 0


if __name__ == "__main__":
    sys.exit(main())
