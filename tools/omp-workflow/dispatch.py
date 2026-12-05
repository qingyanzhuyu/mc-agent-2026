#!/usr/bin/env python3
"""常驻派工程序：机械的事由它直接做，要判断的事叫醒总控。不调模型，自己不写代码。
  dispatch.py <会话目录> run                          常驻（go.sh 会起）
  dispatch.py <会话目录> status                       在跑什么、卡片各在哪一步
  dispatch.py <会话目录> pause|resume                 暂停/恢复派新活（在跑的不动）
  dispatch.py <会话目录> ask innovator|reviewer "<任务>"   插一个临时任务，结果作为 reply 通知回来
  dispatch.py <会话目录> innovate ["<方向>"]          马上让 innovator 做一次全局审视（可给方向）

程序直接做：取卡派执行者（最多 flow.json builders 个并行，声明要改的文件重叠的不同时做）→ 门禁（越界、冻结文件、编译、全量单测）
  → 审核员 → 交挂机 A/B → 挂机判输赢、热合入、观察期、回退 → 结果出来派 innovator 复盘。
  主线每 innovate_every 轮、想法池少于 pool_min 张时派 innovator；P0 异常、bot 卡死自动生成 bug 卡。
叫醒总控（通知 level=wake）：卡输了/被回退/被审核否决/写了几次还不过/执行者说要做设计决定、主线停滞、想法池空了。
"""
import argparse
import collections
import fcntl
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import cards

KIT = Path(__file__).resolve().parent
ROLES = ("innovator", "builder", "reviewer", "judge", "triage")
MINUTES = {"builder": 5, "reviewer": 15, "innovator": 30, "judge": 20, "triage": 10}

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("session")
ap.add_argument("op", choices=["run", "status", "pause", "resume", "ask", "innovate", "regroup", "judging", "apply-judge"])
ap.add_argument("a", nargs="?", default="")
ap.add_argument("b", nargs="?", default="")
ap.add_argument("--poll", type=float, default=5)
ap.add_argument("--runner", default="", help="测试用：替换 omprole.py 的命令")
ap.add_argument("--gate", default="", help="测试用：替换门禁命令（cwd=卡工作区/code）")
A = ap.parse_args()
S = Path(A.session).resolve()
OUT, CTL, NOTE = S / "dispatch", S / "dispatch" / "ctl.jsonl", S / "dispatch" / "notices.jsonl"
WS = S / "worktrees" / "fixer"


def load(p, d):
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return d


def append(p, o):
    with open(p, "a", encoding="utf-8") as f:
        f.write(json.dumps({**o, "at": time.strftime("%F %T")}, ensure_ascii=False) + "\n")


if A.op != "run":
    OUT.mkdir(parents=True, exist_ok=True)
    if A.op == "judging":  # 等判的单位：批量判卡时先看这个
        db = cards.load(S)
        out = []
        for u in cards.units(db, "judging"):
            ms = u.get("members") or [u["id"]]
            out.append({"unit": u["id"], "report": u.get("report"), "result": u.get("result"),
                        "members": [{"id": m, "title": (db.get(m) or {}).get("title", ""), "change": (db.get(m) or {}).get("change", "")[:600],
                                     "expect": (db.get(m) or {}).get("expect", ""), "test": (db.get(m) or {}).get("test", "")} for m in ms]})
        print(json.dumps(out, ensure_ascii=False, indent=1))
        sys.exit(0)
    if A.op == "apply-judge" and not (A.a and Path(A.a).exists()):
        sys.exit("apply-judge <判卡结论 JSON 文件>")
    if A.op == "apply-judge":
        A.a = str(Path(A.a).resolve())
    if A.op == "status":
        st = load(OUT / "state.json", {})
        db = cards.load(S)
        print(json.dumps({"暂停": st.get("paused", False),
                          "在跑": [f"{j['role']} {j.get('card') or ''} {int(time.time() - j['t0'])}s：{j['what'][:60]}" for j in st.get("jobs", {}).values()],
                          "门禁": list(st.get("gating", [])),
                          "卡片": {s: [c["id"] for c in cards.by_status(db, s)] for s in cards.STATES if cards.by_status(db, s)},
                          "最近": st.get("done", [])[-8:]}, ensure_ascii=False, indent=1))
    else:
        if A.op == "ask" and (A.a not in ("innovator", "reviewer", "judge") or not A.b):
            sys.exit('ask innovator|reviewer|judge "<任务>"')
        append(CTL, {"op": A.op, "a": A.a, "b": A.b})
        print("已交给派工程序")
    sys.exit(0)

# ---------- 常驻 ----------
OUT.mkdir(parents=True, exist_ok=True)
LOCK = open(OUT / "lock", "w")
try:
    fcntl.flock(LOCK, fcntl.LOCK_EX | fcntl.LOCK_NB)
except OSError:
    sys.exit("派工程序已经在跑")
st = load(OUT / "state.json", {})
if st.get("version") != 2:  # 旧版（12 角色）留下的派工状态不认，只留最近完成记录
    st = {"version": 2, "done": st.get("done", [])[-50:], "ctl": st.get("ctl", 0)}
for k, d in (("jobs", {}), ("seen", {}), ("done", []), ("ctl", 0), ("cur", {}), ("status", {}), ("tries", {}), ("gating", [])):
    st.setdefault(k, d)
st["pid"] = os.getpid()
st["gating"] = []  # 重启时没跑完的门禁重新跑
KIDS, GATES, GL, BUNDLES = {}, {}, threading.Lock(), {}


def save():
    t = OUT / "state.tmp"
    t.write_text(json.dumps(st, ensure_ascii=False), encoding="utf-8")
    t.replace(OUT / "state.json")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def notice(level, text, **kw):
    """level: user=要让用户知道 | wake=要总控判断 | reply=回总控的临时任务 | info=只留痕"""
    append(NOTE, {"level": level, "text": text, **kw})
    log(f"[{level}]", text[:160])


def once(key, again=0):
    t = st["seen"].get(key)
    if t and (not again or time.time() - t < again):
        return False
    st["seen"][key] = time.time()
    return True


def git(cwd, *a, check=True):
    r = subprocess.run(["git", "-C", str(cwd), *a], capture_output=True, encoding="utf-8")
    if check and r.returncode:
        raise RuntimeError(f"git {' '.join(a)}: {r.stderr.strip()[:200]}")
    return r.stdout.strip()


def pin_card_commits():
    """12-03 用户「卡的记录之后能给工程分，别丢」：卡上记过的提交（sha/base/merged/lurk_tip）都在本地挂 refs/cards/<卡号>/<前12位>，
    丢弃、拆组、重写后的旧版本也不会被 git gc 清掉。只读 cards.jsonl 新增的部分，十分钟一次；不推送、不碰分支。"""
    if not once("pin-cards", 600):
        return
    f = S / "cards.jsonl"
    off = int(st.get("pin_off") or 0)
    size = f.stat().st_size
    if size < off:
        off = 0
    lines = []
    with open(f, "rb") as fh:
        fh.seek(off)
        for raw in fh:
            if not raw.endswith(b"\n"):
                break
            off += len(raw)
            try:
                e = json.loads(raw)
            except ValueError:
                continue
            for k in ("sha", "base", "merged", "lurk_tip"):
                v = e.get(k)
                if e.get("id") and isinstance(v, str) and len(v) == 40:
                    lines.append(f"update refs/cards/{e['id']}/{v[:12]} {v}\n")
    if lines:
        r = subprocess.run(["git", "-C", str(WS), "update-ref", "--stdin"], input="".join(sorted(set(lines))),
                           capture_output=True, encoding="utf-8")
        if r.returncode:  # 个别提交不在库里（极少）：逐条挂，挂不上的跳过
            for ln in sorted(set(lines)):
                subprocess.run(["git", "-C", str(WS), "update-ref", *ln.split()[1:]], capture_output=True)
    st["pin_off"] = off


def repo():
    return Path(git(WS, "rev-parse", "--path-format=absolute", "--git-common-dir")).parent


def set_card(cid, **kw):
    with cards.locked(S):
        cards.put(S, {"id": cid, **kw}, "派工")


_LAG = {}


def behind(base, state):
    """base 落后测试分支几次热合入：从最近一次合入往回数，数到某次合入的版本已经在 base 里为止。
    base 里带着后来被回退的那批、或者往回数 12 次都不在 base 里（太旧、不在测试分支上），按 99 算（马上换最新版）。"""
    tip = state.get("hot_tip")
    if not base or not tip or base == tip:
        return 0
    key = (base, tip)
    if key not in _LAG:
        n = 99
        k = 0
        for h in reversed((state.get("hot") or [])[-int(cards.flow().get("base_lag_lookback", 12)):]):  # 12-04：回看条数可调（原来固定 12 条，热合入一多就全算"太旧"）
            t = h.get("tip")
            if not t:
                continue
            inside = t == base or subprocess.run(["git", "-C", str(WS), "merge-base", "--is-ancestor", t, base], capture_output=True).returncode == 0
            if h.get("status") == "reverted":
                if inside:
                    break  # n 保持 99
                continue
            if inside:
                n = k
                break
            k += 1
        _LAG[key] = n
    return _LAG[key]


def must_have(base):
    """12-03 用户：直接上线的卡（direct，如整块查方块）合入后要让所有道都用上——基线里没有它的待测卡不能在自己的旧版本上测，要先搬到最新版。"""
    if not base or not cards.flow().get("must_have_direct", True):  # 12-04 用户「减少返工」：关掉后加急卡合入不再逼所有待测卡搬版本（A/B 两边同一基线照样公平）
        return True
    for c in cards.load(S).values():
        sha = c.get("merged") if c.get("type") == "card" and c.get("direct") and c.get("status") in ("probation", "kept") else None
        if not sha:
            continue
        key = ("must", base, sha)
        if key not in _LAG:
            _LAG[key] = base == sha or subprocess.run(["git", "-C", str(WS), "merge-base", "--is-ancestor", sha, base], capture_output=True).returncode == 0
        if not _LAG[key]:
            return False
    return True


def lag_ok(base, state, f=None):
    f = f or cards.flow()
    return bool(f.get("test_on_own_base", True)) and behind(base, state) <= int(f.get("max_base_lag", 2)) and must_have(base)


# ---------- 起角色 ----------
def start(role, what, task, card="", reply=False, model=""):
    jid = f"{time.strftime('%m%d%H%M%S')}-{len(st['done']) + len(st['jobs']):04d}"
    base = shlex.split(A.runner) if A.runner else [sys.executable, "-B", str(KIT / "omprole.py")]
    mins = MINUTES[role]
    if role == "builder":
        try:
            fm = cards.flow().get("builder_minutes")
            if fm is not None:
                mins = max(1, int(fm))
        except (TypeError, ValueError):
            pass
    if role == "builder" and card:  # 12-03：大改造卡可以在卡上写 minutes 放宽写卡时间
        try:
            mins = max(mins, int((cards.load(S).get(card) or {}).get("minutes") or 0))
        except (TypeError, ValueError):
            pass
    cmd = shlex.join([*base, str(S), role, task, "--minutes", str(mins), *(["--card", card] if card else [])])
    out = OUT / f"{jid}.json"
    p = subprocess.Popen(["sh", "-c", f"{cmd} > {shlex.quote(str(out))} 2> {shlex.quote(str(out))}.err", f"job-{jid}"],
                         stdin=subprocess.DEVNULL, start_new_session=True, env={**os.environ, "AIAMC_JOB": jid, **({"AIAMC_MODEL": model} if model else {})})
    st["jobs"][jid] = {"id": jid, "pid": p.pid, "role": role, "card": card, "what": what, "task": task, "t0": time.time(), "reply": reply, **({"model": model} if model else {})}
    KIDS[jid] = p
    log("派", role, card, what[:80])


def running(role=None, card=None):
    return [j for j in st["jobs"].values() if (role is None or j["role"] == role) and (card is None or j.get("card") == card)]


def pid_alive(j):
    try:
        return f"job-{j['id']}".encode() in Path(f"/proc/{j['pid']}/cmdline").read_bytes()
    except OSError:
        return False


# ---------- 卡片的每一步 ----------
def card_text(c):
    keep = {k: c[k] for k in ("id", "title", "layer", "source", "today", "change", "why", "expect", "test", "files", "metric", "detail") if c.get(k)}
    return json.dumps(keep, ensure_ascii=False, indent=1)


def workspace(c, start_at=None):
    """卡的工作区：variants/C-xxx，分支 card/<会话>-C-xxx，从当前测试分支最新版开（预分组时从组的版本开）。要重做时把旧改动存成 diff 再重开。"""
    wt, br = S / "variants" / c["id"], f"card/{S.name}-{c['id']}"
    if wt.exists() and c.get("redo"):
        old = c.get("base") or git(WS, "merge-base", "HEAD", br, check=False)
        diff = git(wt, "diff", old, check=False) if old else ""
        (S / "variants" / f"{c['id']}.prev.diff").write_text(diff, encoding="utf-8")
        git(WS, "worktree", "remove", "--force", str(wt), check=False)
        git(WS, "branch", "-D", br, check=False)
    if not wt.exists():
        git(WS, "branch", "-D", br, check=False)
        git(WS, "worktree", "add", "-b", br, str(wt), start_at or git(WS, "rev-parse", "HEAD"))
        env = repo() / "code/mcagent/.env"
        if env.exists() and not (wt / "code/mcagent/.env").exists():
            (wt / "code/mcagent/.env").symlink_to(env)
    if start_at:
        return wt, start_at
    return wt, git(WS, "merge-base", "HEAD", br)


def pick_pregroup(c, db, state):
    """预分组：执行者开工前给卡挑一个等测的组，在组的版本上写，写完直接并进去，不会再和组里的卡冲突。
    挑：还没开跑、基线是最新版、没满、和这张卡冲突最少（摘不上过的罚很重，改同一个文件罚 1）、在队列里排得靠后（给执行者留时间）。"""
    f = cards.flow()
    if not f.get("pregroup", True) or c.get("kind") == "bug" or c.get("direct") or c.get("lurk_direct") or c.get("keep_redo") or int(f.get("group_target_max", 0)) <= 0:
        return None
    tip, cap = state.get("hot_tip"), int(f.get("group_max", 12))
    planned = collections.Counter(tuple(x.get("pre_members") or ()) for x in cards.by_status(db, "building", "review"))
    cand = []
    for g in cards.groups(db, "testing"):
        ms = list(g.get("members") or [])
        if ((g.get("then") or "testing") != "testing" or g.get("nomerge") or not g.get("sha") or g.get("base") != tip
                or cards.has_runs(g, state) or len(ms) + planned[tuple(ms)] + 1 > cap):
            continue
        av = set(c.get("avoid") or [])
        bad = sum(1000 * (m in av or c["id"] in ((db.get(m) or {}).get("avoid") or [])) + cards.overlap(c, db.get(m) or {}) for m in ms)
        cand.append((bad, len(ms) + planned[tuple(ms)], [-ord(ch) for ch in cards.waited_since(g, db)], g))
    if not cand:
        return None
    cand.sort(key=lambda x: x[:3])
    return None if cand[0][0] >= 1000 else cand[0][3]


def conflict_size(c):
    """12-02：卡的旧改动搬到测试分支最新版会冲突多少（git merge-tree 试合，不动工作区）。量不了返回 None。"""
    base, sha = c.get("base"), c.get("sha")
    if not base or not sha:
        return None
    tip = git(WS, "rev-parse", "HEAD")
    r = subprocess.run(["git", "-C", str(WS), "merge-tree", "--write-tree", "--name-only", "--no-messages", f"--merge-base={base}", tip, sha],
                       capture_output=True, encoding="utf-8", errors="replace")
    if r.returncode not in (0, 1):
        return None
    out = r.stdout.split("\n")
    tree, files = out[0].strip(), list(dict.fromkeys(x.strip() for x in out[1:] if x.strip()))
    hunks = lines = 0
    for p in files if r.returncode == 1 else []:
        t = subprocess.run(["git", "-C", str(WS), "show", f"{tree}:{p}"], capture_output=True, encoding="utf-8", errors="replace")
        if t.returncode:  # 一边删了一边改了：整份文件都算冲突
            hunks, lines = hunks + 1, lines + 200
            continue
        inside = False
        for ln in t.stdout.split("\n"):
            if ln.startswith("<<<<<<<"):
                hunks, inside = hunks + 1, True
            elif ln.startswith(">>>>>>>"):
                inside = False
            elif inside:
                lines += 1
    return {"tip": tip, "files": files if r.returncode == 1 else [], "hunks": hunks, "lines": lines}


def triage_gate(c, f):
    """12-02 用户：冲突重写前先分诊。没测过的卡不在这里（合组冲突时先在自己的版本上测）；要搬到最新版的卡先量冲突：
    小的直接交便宜模型对齐；大的交分诊员（agy，不占 Codex）判 PORT 对齐 / REWRITE 大量重写 / DROP 放弃。返回 True 才开写。"""
    if not (c.get("keep_redo") or c.get("port_redo") or c.get("lurk_redo")) or not f.get("triage", True):
        return True
    t, tip = c.get("triage") or {}, git(WS, "rev-parse", "HEAD")
    if t.get("tip") == tip:
        return True  # 这个版本已经分过诊（结论在 build 里用）
    size = conflict_size(c)
    if size is None:
        return True
    brief = f"{len(size['files'])} 个文件 {size['hunks']} 处 {size['lines']} 行"
    if size["hunks"] <= int(f.get("triage_small_hunks", 3)) and size["lines"] <= int(f.get("triage_small_lines", 60)):
        set_card(c["id"], triage={"verdict": "PORT", "auto": True, "tip": tip, "size": brief})
        return True
    if running("triage", c["id"]) or len(running("triage")) >= int(f.get("triagers", 2)):
        return False
    task = (f"冲突分诊：{c['id']} 要搬到测试分支最新版，试合冲突 {brief}。\n测试分支目录 {WS}，最新版 {tip[:12]}；卡的基线 {c['base'][:12]}，卡的提交 {c['sha'][:12]}。\n"
            f"冲突文件：{', '.join(size['files'])[:1500]}\n"
            f"为什么要搬：{'A/B 已判留下，合入时冲突' if c.get('keep_redo') else '少见场景的潜伏卡，合入时冲突' if c.get('lurk_redo') else '写完了但版本太旧，测之前要换到最新版'}。\n"
            f"卡片：\n{card_text(c)}\n复盘：{json.dumps(c.get('lessons') or [], ensure_ascii=False)[:1500]}")
    start("triage", f"{c['id']} 冲突分诊", task, card=c["id"])
    notice("info", f"{c['id']} 搬到最新版冲突较大（{brief}），交分诊员判断：对齐 / 重写 / 放弃", card=c["id"])
    return False


def build(c):
    f = cards.flow()
    if c.get("status") == "queued" and not triage_gate(c, f):
        return False
    c = cards.load(S).get(c["id"]) or c
    tri = c.get("triage") or {}
    g = pick_pregroup(c, cards.load(S), load(S / "state.json", {}))
    # 12-03 用户：跟进卡不等前置卡合入，先在「测试分支最新版 + 前置卡」上写（卡上 base_on；前置卡已合入就照常用最新版）
    dep = cards.load(S).get(c.get("base_on") or "") or {}
    on_dep = dep.get("sha") if c.get("base_on") and dep.get("status") in ("review", "testing", "merge") and dep.get("sha") else None
    if on_dep:
        g = None
    try:
        wt, base = workspace(c, on_dep or (g["sha"] if g else None))
        # 12-03 踩过：跟进卡第一次在前置卡版本上写、半路重排时前置卡已合入（合入版是摘过去的新提交），
        # 工作区里还是前置卡原来那份提交——基线必须仍记成前置卡的提交，否则合入时会把前置卡的改动再摘一遍而冲突
        dsha = dep.get("sha") if c.get("base_on") else None
        if dsha and not on_dep and subprocess.run(["git", "-C", str(wt), "merge-base", "--is-ancestor", dsha, "HEAD"], capture_output=True).returncode == 0:
            base = dsha
    except RuntimeError as x:
        set_card(c["id"], status="held", reason=f"建不了工作区：{x}"[:300])
        notice("wake", f"{c['id']} 建不了工作区：{x}"[:300], card=c["id"])
        return
    port = bool(c.get("port_redo")) and not c.get("keep_redo") and not c.get("lurk_redo")
    set_card(c["id"], status="building", base=base, redo=False, rounds=0, extended=False, pre_members=(g.get("members") if g else None), skips=0, port_redo=False,
             reason=f"第 {c.get('attempts', 0) + 1} 次" + (f"，预分到 {g['id']}（在它的版本上写）" if g else ""))
    prev = S / "variants" / f"{c['id']}.prev.diff"
    where = (f"基于 {c['base_on']} 的版本 {base[:7]}：测试分支最新版加上 {c['base_on']}（已写完、过了门禁、等合入）的改动，那些改动不是本卡的，不要动它们，"
             f"在它们之上实现本卡" if on_dep else
             f"基于组 {g['id']} 的版本 {base[:7]}：测试分支最新版加上 {'、'.join(g.get('members') or [])} 的改动，这些改动是别的卡的，不要动它们，"
             f"在它们之上实现本卡，和它们共用的代码要兼容" if g else f"基于测试分支最新版 {base[:7]}")
    task = (f"实现这张卡。工作区 {wt}（分支已建好，{where}），只改这个工作区里的文件，一律用绝对路径。\n卡片：\n{card_text(c)}\n"
            f"这是第 {c.get('attempts', 0) + 1} 次（最多 {f.get('max_attempts', 3)} 次）。")
    if c.get("lurk_redo"):
        task += ("\n这张卡是少见场景的潜伏卡，在旧版本上写的，合进测试分支最新版时冲突了。这次只做对齐：把旧改动（下面的旧版 diff）按原来的逻辑移植到最新版上，"
                 "命中标记照原样保留，单测全绿就交，不要加新功能、不要改思路。")
    elif c.get("keep_redo"):
        task += ("\n这张卡 A/B 已经判了留下（证明有效），只是合入时和测试分支最新版冲突。这次只做对齐：把旧改动（下面的旧版 diff）按原来的逻辑移植到最新版上，"
                 "和新合进来的代码兼容、单测全绿就交，不要加新功能、不要改思路。")
    elif port and tri.get("verdict") != "REWRITE":  # 12-02：写完了只是换不到最新版（别的卡先合进去了），不用从头想，搬过去就行
        task += ("\n这张卡上一版已经写完、过了门禁，只是测试分支后来又合进了别的卡，旧版本换不到最新版。这次只做对齐：把旧改动（下面的旧版 diff）"
                 "按原来的逻辑移植到最新版上，命中标记照原样保留，和新合进来的代码兼容、单测全绿就交，不要加新功能、不要改思路。")
    elif c.get("feedback"):
        task += f"\n上一次没通过，原因（照着改，别重来一遍）：\n{c['feedback'][:4000]}"
    if c.get("redo") is not None and prev.exists() and prev.stat().st_size:
        task += f"\n这张卡以前做过一版，因为测试分支变了要在新版本上重做，旧改动在 {prev}，可以参考。"
    if tri.get("notes") and not tri.get("auto"):
        task += f"\n冲突分诊员看过新旧版本（结论 {tri.get('verdict')}：{str(tri.get('reason', ''))[:600]}），给你的提示：\n{str(tri['notes'])[:3000]}"
    # 已判留下、只因合入冲突要对齐重写的：任务简单，用快一档的模型（12-02 用户要求，flow.json align_model）；分诊判了大量重写的用正常模型
    quick = (c.get("keep_redo") or port) and tri.get("verdict") != "REWRITE"
    start("builder", "对齐重写" if quick else "实现", task, card=c["id"], model=f.get("align_model", "") if quick else "")
    return True


def _fast_gate_tests(wt, base, sha):
    r = subprocess.run(["git", "-C", str(wt), "diff", "--name-only", f"{base}..{sha}"], capture_output=True, encoding="utf-8")
    tests_dir, picked, stems = wt / "code" / "tests", [], []
    for raw in (r.stdout or "").splitlines():
        p = Path(raw.strip())
        if p.parts[:2] == ("code", "tests") and p.name.startswith("test_") and p.suffix == ".py" and (wt / p).is_file():
            rel = str(Path("tests") / p.name)
            if rel not in picked:
                picked.append(rel)
        elif p.parts[:2] == ("code", "mcagent") and p.suffix == ".py":
            cand = tests_dir / f"test_{p.stem}.py"
            if cand.is_file():
                rel = str(Path("tests") / cand.name)
                if rel not in stems:
                    stems.append(rel)
    if picked:
        return picked
    if stems:
        return stems
    if (tests_dir / "test_objective_strategy.py").is_file():
        return ["tests/test_objective_strategy.py"]
    return []


def gate_cmds(wt, c=None, sha=""):
    if A.gate:
        return [A.gate]
    run = ["uv", "run", "--project", str(repo()), "python"]
    if cards.flow().get("fast_gate") and c is not None and sha:
        targeted = _fast_gate_tests(wt, c.get("base") or sha, sha)
        cmds = [shlex.join([*run, "-m", "compileall", "-q", "mcagent", "tests"])]
        if targeted:
            cmds.append(shlex.join([*run, "-m", "unittest", *targeted]))
        return cmds
    par = str(KIT / "tools" / "parallel_unittest.py")
    return [shlex.join([*run, "-m", "compileall", "-q", "mcagent", "tests"]), shlex.join([*run, "-B", par, "-s", "tests", "-j", "8"])]


def gate(c):
    """门禁（后台线程跑）：提交 → 越界 → 编译 → 单测（支持 fast_gate 简化门禁）。返回 (过没过, 输出, 提交)。"""
    wt, base = S / "variants" / c["id"], c.get("base")
    try:
        if git(wt, "status", "--porcelain"):
            git(wt, "add", "-A")
            git(wt, "commit", "-q", "-m", f"card: {c['id']} {c.get('title', '')[:60]}")
        sha = git(wt, "rev-parse", "HEAD")
        if sha == base:
            return False, "没有任何改动", sha
        sc = subprocess.run([sys.executable, "-B", str(KIT / "scope.py"), str(wt), "--base", base, *(["--arch"] if c.get("layer") == "arch" or c.get("direct") or c.get("lurk_direct") else [])],
                            capture_output=True, encoding="utf-8")
        if sc.returncode:
            return False, "改动越界：\n" + sc.stdout.strip()[-1500:], sha
        mk = subprocess.run([sys.executable, "-B", str(KIT / "markcheck.py"), str(wt), "--base", base, "--card", c["id"]],
                            capture_output=True, encoding="utf-8")  # 12-02：标记要打在真改动的分支里，不然挂机测不出
        if mk.returncode and c.get("kind") != "bug" and not c.get("direct") and not str(c["id"]).startswith("G-"):
            return False, "命中标记不合格：\n" + (mk.stdout + mk.stderr).strip()[-1500:], sha
        env ={**os.environ, "PYTHONPATH": f"{wt / 'code'}:{wt / 'code' / 'tests'}", "PYTHONDONTWRITEBYTECODE": "1"}
        for cmd in gate_cmds(wt, c, sha):
            r = subprocess.run(cmd, shell=True, cwd=wt / "code", env=env, capture_output=True, encoding="utf-8", errors="replace", timeout=1800)
            if r.returncode:
                return False, f"门禁命令不过：{cmd}\n" + (r.stdout + r.stderr).strip()[-2500:], sha
        return True, sc.stdout.strip(), sha
    except (RuntimeError, subprocess.TimeoutExpired) as x:
        return False, f"门禁出错：{x}", ""


def start_gate(c):
    st["gating"].append(c["id"])

    def run():
        res = gate(c)
        with GL:
            GATES[c["id"]] = res
    threading.Thread(target=run, daemon=True).start()
    log("门禁", c["id"])


def skip_ab(c):
    """12-04 用户「为了加快进度，卡直接不过 A/B」：flow.json skip_ab=true 时，门禁过了的卡都按直接上线（direct）等合入，不进 A/B、不等判卡。
    潜伏直合（lurk_direct）的照旧潜伏。实时读 flow.json，改回 false 就恢复 A/B。"""
    return bool(cards.flow().get("skip_ab")) and not c.get("lurk_direct")


def retry_or_hold(c, why, by):
    """写不过：次数没用完就带着原因重排队，用完了扣下交总控。"""
    n, f = c.get("attempts", 0) + 1, cards.flow()
    if n >= f.get("max_attempts", 3):
        set_card(c["id"], status="held", attempts=n, feedback=why[:6000], reason=f"{by}：写了 {n} 次还不过")
        notice("wake", f"{c['id']}「{c.get('title', '')[:40]}」写了 {n} 次还不过（最后一次：{by}）。扣下了，要你决定：改卡后 queue、换方向或 drop。最后的原因：{why[:600]}", card=c["id"])
    else:
        set_card(c["id"], status="queued", attempts=n, feedback=why[:6000], reason=f"{by}，退回重写")


# ---------- 组：几张卡合成一个版本一起 A/B，输了对半拆 ----------
def bundle(gid, members):
    """后台线程：在测试分支最新版上依次摘每张卡的提交，摘不上的跳过，再跑编译 + 全量单测。返回 (过没过, 输出, 提交, 基线, 摘上的成员)。"""
    wt, br = S / "variants" / gid, f"group/{S.name}-{gid}"
    try:
        git(WS, "worktree", "remove", "--force", str(wt), check=False)
        git(WS, "branch", "-D", br, check=False)
        base = git(WS, "rev-parse", "HEAD")
        git(WS, "worktree", "add", "-q", "-b", br, str(wt), base)
        env = repo() / "code/mcagent/.env"
        if env.exists() and not (wt / "code/mcagent/.env").exists():
            (wt / "code/mcagent/.env").symlink_to(env)
        db, ok = cards.load(S), []
        for m in members:
            c = db.get(m) or {}
            commits = git(wt, "rev-list", "--reverse", f"{c.get('base')}..{c.get('sha')}", check=False).split()
            if not commits or not cards.pick(wt, commits)[0]:  # 12-04：冲突先自动试（换差分算法、放宽上下文），不行再退
                continue
            ok.append(m)
        if len(ok) < (2 if len(members) >= 2 else 1):
            return own_version(gid, members, f"能合到一起的卡不够（摘上 {ok}）") or (False, f"能合到一起的卡不够（摘上 {ok}）", "", base, ok)
        envv = {**os.environ, "PYTHONPATH": str(wt / "code"), "PYTHONDONTWRITEBYTECODE": "1"}
        for cmd in gate_cmds(wt):
            r = subprocess.run(cmd, shell=True, cwd=wt / "code", env=envv, capture_output=True, encoding="utf-8", errors="replace", timeout=1800)
            if r.returncode:
                why = f"合到一起后门禁不过：{cmd}\n" + (r.stdout + r.stderr).strip()[-1500:]
                return own_version(gid, members, why) or (False, why, "", base, ok)
        return True, "", git(wt, "rev-parse", "HEAD"), base, ok
    except (RuntimeError, subprocess.TimeoutExpired) as x:
        return False, f"组版本建不起来：{x}", "", "", []


def own_version(gid, members, why):
    """单卡换不到最新版（冲突或门禁不过）：test_on_own_base 开着、它的版本不太旧时，就用它自己写好的版本测（它在自己的版本上过过门禁），
    不退回重写。判留下后热合入照旧摘到最新版，冲突了再对齐重写。要合入的组（then=merge）不走这条。"""
    if len(members) != 1:
        return None
    db = cards.load(S)
    g, c = db.get(gid) or {}, db.get(members[0]) or {}
    if (g.get("then") or "testing") != "testing" or not c.get("sha") or not c.get("base"):
        return None
    state = load(S / "state.json", {})
    if not lag_ok(c["base"], state):
        return None
    first = why.splitlines()[0][:120]
    return True, f"换不到最新版（{first}），就在自己的版本 {c['base'][:7]} 上测（落后 {behind(c['base'], state)} 次热合入）", c["sha"], c["base"], [members[0]]


def make_group(members, why, then="testing", nomerge=False):
    db = cards.load(S)
    with cards.locked(S):
        gid = cards.new_id(cards.load(S), "G")
        since = min((db[m].get("test_since") or "~" for m in members), default="~")
        cards.put(S, {"id": gid, "type": "group", "members": members, "status": "gating", "priority": min(db[m].get("priority", 50) for m in members),
                      "metric": "score_t", "ab_since": since, "then": then, "reason": why, **({"nomerge": True} if nomerge else {})}, "派工")
        for m in members:
            cards.put(S, {"id": m, "group": gid}, "派工")
    start_bundle(gid, members)
    log("组", gid, members, why)
    return gid


def start_bundle(gid, members):
    st["gating"].append(gid)

    def run():
        res = bundle(gid, members)
        with GL:
            BUNDLES[gid] = res
    threading.Thread(target=run, daemon=True).start()


def bundles_done():
    with GL:
        done = list(BUNDLES.items())
        BUNDLES.clear()
    for gid, (ok, out, sha, base, kept) in done:
        if gid in st["gating"]:
            st["gating"].remove(gid)
        g = cards.load(S).get(gid) or {}
        if g.get("status") != "gating":
            continue  # 合成期间被重新分组或丢掉了
        then = g.get("then") or "testing"
        with cards.locked(S):
            if ok:
                cards.put(S, {"id": gid, "status": then, "sha": sha, "base": base, "members": kept, "test_since": time.strftime("%F %T"),
                              **({"own_base": True} if out else {}),  # bundle 成功还带着说明的，只有 own_version：在卡自己的版本上测
                              "reason": out[:300] if out else f"{len(kept)} 张卡合成一个版本，门禁过" + ("，判卡都是留下，等热合入" if then == "merge" else "")}, "派工")
                if then == "merge":
                    for m in kept:
                        cards.put(S, {"id": m, "status": "merge"}, "派工")
            else:
                cards.put(S, {"id": gid, "status": "dropped", "reason": out[:400]}, "派工")
            for m in g.get("members") or []:
                if not ok or m not in kept:
                    cards.put(S, {"id": m, "group": None}, "派工")
        members = g.get("members") or []
        skipped = [m for m in members if m not in kept]
        if kept and skipped:  # 摘不上（和组里先摘上的卡冲突）：记下来，以后并组时和这些卡分开放
            dbx, fl = cards.load(S), cards.flow()
            redo_at = int(fl.get("redo_skips", 3)) if fl.get("pregroup", True) else 0
            with cards.locked(S):
                for m in skipped:
                    c0 = dbx.get(m) or {}
                    n = int(c0.get("skips") or 0) + 1
                    rec = {"id": m, "avoid": sorted(set(c0.get("avoid") or []) | set(kept)), "skips": n}
                    if redo_at and n >= redo_at and c0.get("status") == "testing" and c0.get("kind") != "bug":
                        if not c0.get("result") and c0.get("sha") and c0.get("base") and lag_ok(c0["base"], load(S / "state.json", {}), fl):
                            # 12-02 用户：还没测过的卡不为合组冲突去重写（测输了就白写了），先在自己写好的版本上单独测，赢了合入时再对齐
                            rec.update(group=None, solo=True, nomerge=True, own_base=True, skips=0,
                                       reason=f"合组时 {n} 次和别的卡冲突：还没测过，先在自己的版本 {c0['base'][:7]} 上单独测，测赢了合入时再对齐")
                        else:
                            # 版本太旧或已经有结果：退回把旧改动搬到最新版（便宜的对齐；冲突大时先交分诊员判断），优先级不变
                            rec.update(status="queued", redo=True, port_redo=True, group=None, solo=False, skips=0,
                                       reason=f"合组时 {n} 次和别的卡冲突，版本太旧，退回把旧改动搬到最新版（之前的版本留作参考）")
                    cards.put(S, rec, "派工")
            skipped = [m for m in skipped if (cards.load(S).get(m) or {}).get("status") == "testing"]
        retry = []  # 重新合成的几组：门禁不过的对半拆；合不进去的另凑一组（组越拆越小，不会死循环）
        if not ok and kept and "门禁不过" in out and len(kept) >= 2:
            retry += [kept[:len(kept) // 2], kept[len(kept) // 2:]]
        elif not ok:
            skipped = [m for m in members if (cards.load(S).get(m) or {}).get("status") == "testing"]  # 刚退回重写的不再拉进组
        if ok or retry:
            retry.append(skipped) if len(skipped) < len(members) else None
        else:
            retry = [[m] for m in skipped]
            if len(members) == 1:  # 单卡换不到最新版（冲突或单测不过）：在旧版本上测完也合不进去，退回执行者在最新版上重写（不算失败次数）
                set_card(members[0], status="queued", redo=True, group=None, solo=False, port_redo=True,
                         reason=f"换不到最新版（{out[:120]}），退回在最新版上对齐重写")
                retry = []
        for part in retry:
            if len(part) >= 2:
                halves = not ok and "门禁不过" in out
                make_group(part, f"{gid} " + ("门禁不过，对半拆开重新合成" if halves else "里合不进去的卡，另凑一组"), then=then, nomerge=halves)
            elif part:  # 剩一张：要合入的单独合，要测的单独测（以后也不再拉进组）
                set_card(part[0], **({"status": "merge"} if then == "merge" else {"solo": True, **({"nomerge": True} if not ok and "门禁不过" in out else {})}))
        notice("info", f"组 {gid}：" + (f"{' '.join(kept)} 合成一个版本，上实验道" + (f"（{out[:160]}）" if out else "") if ok else f"没组成：{out[:200]}")
               + (f"；另外重新合成 {[p for p in retry if len(p) >= 2]}" if any(len(p) >= 2 for p in retry) else ""))


def group_events():
    """把还没开跑的 testing 卡合成组；组输了对半拆（剩一张就单独测）。"""
    f = cards.flow()
    size, low = int(f.get("group_size", 4)), int(f.get("group_min", 2))
    db = cards.load(S)
    for g in cards.groups(db, "lost"):
        ms = [m for m in g.get("members") or [] if (db.get(m) or {}).get("status") == "testing"]
        with cards.locked(S):
            cards.put(S, {"id": g["id"], "status": "split", "reason": f"组输了，对半拆：{g.get('reason', '')}"[:300]}, "派工")
            for m in g.get("members") or []:
                cards.put(S, {"id": m, "group": None, **({"solo": True, "nomerge": True} if len(ms) <= 3 else {})}, "派工")  # 拆到一张的单独测，不再拉进组
        halves = [ms[:len(ms) // 2], ms[len(ms) // 2:]]
        for h in halves:
            if len(h) >= 2:
                make_group(h, f"{g['id']} 输了，拆出的一半", nomerge=True)
        notice("info", f"组 {g['id']} A/B 输了（{g.get('reason', '')[:120]}），拆成 {halves} 分开测")
        db = cards.load(S)
    state = load(S / "state.json", {})
    refresh_groups(db, state)
    if first_batch(db, state, f):  # 插队先测的卡先单独成组（group_min 设 0 关掉拼组时也照样单测）
        return
    if low < 2 or size < 2:
        return
    if int(f.get("group_target_max", 0)) > 0:
        consolidate(db, state, f)
        return
    free = sorted((c for c in cards.by_status(db, "testing") if not c.get("group") and c.get("sha") and not c.get("solo") and not c.get("ab_first") and not cards.has_runs(c, state)),
                  key=lambda c: (c.get("test_since") or "~", c.get("priority", 50)))  # 已经开跑或跑过的、拆到只剩一张的，不再拉进组
    while len(free) >= size:  # 积压时凑满再组，一组省下的实验道时间最多
        make_group([c["id"] for c in free[:size]], f"{size} 张卡还没开跑，合成一组先测")
        free = free[size:]
    if not free:
        return
    lanes = state.get("lanes") or {}
    idle = any(v.get("kind") == "main" for k, v in lanes.items() if int(k) > 0)  # 实验道在跑主线 = 现在没东西可测
    try:
        waited = time.time() - time.mktime(time.strptime(free[0].get("test_since") or "", "%Y-%m-%d %H:%M:%S"))
    except ValueError:
        waited = 0
    if idle or waited > 60 * float(f.get("group_wait_minutes", 40)):
        why = "实验道有空" if idle else f"最早一张已等了 {int(waited // 60)} 分钟"
        if len(free) >= low:
            make_group([c["id"] for c in free], f"{why}，{len(free)} 张先合成一组")
        else:
            with cards.locked(S):
                for c in free:
                    cards.put(S, {"id": c["id"], "solo": True, "reason": f"{why}，凑不够组，单独测"}, "派工")


def first_batch(db, state, f):
    """插队先测的卡（ab_first，12-02 用户要求）单独成组、不和别的卡拼：同一批还有没写完的（queued/building/review）就先等，
    最早写完的一张等了 group_wait_minutes 还没齐就先测已写完的。成组或单测后返回 True（这一轮不再做别的拼组）。"""
    if any(x.startswith("G-") for x in st["gating"]):
        return False
    ready = sorted((c for c in cards.by_status(db, "testing") if c.get("ab_first") and not c.get("group") and c.get("sha") and not c.get("solo")
                    and not cards.has_runs(c, state)), key=lambda c: c.get("test_since") or "~")
    if not ready:
        return False
    zero = set(f.get("seg_zero_until") or []) | {c["id"] for c in db.values() if c.get("zero_fix")}
    if [c for c in ready if c["id"] in zero]:  # 12-02 用户"修完再上"：修零分开局的卡写完就单独测（坏开局的道停着等它），不等同批、不拼组
        with cards.locked(S):
            for c in ready:
                if c["id"] in zero:
                    cards.put(S, {"id": c["id"], "solo": True, "reason": "修零分开局，写完就单独测（用停着的坏开局号）"}, "派工")
        return True
    pending = [c["id"] for c in cards.by_status(db, "queued", "building", "review") if c.get("ab_first")]
    try:
        waited = time.time() - time.mktime(time.strptime(ready[0].get("test_since") or "", "%Y-%m-%d %H:%M:%S"))
    except ValueError:
        waited = 0
    if pending and waited < 60 * float(f.get("group_wait_minutes", 40)):
        return False
    ids = [c["id"] for c in ready]
    if len(ids) >= 2:
        make_group(ids, "插队先测的卡" + ("到齐" if not pending else f"等了 {int(waited // 60)} 分钟，{' '.join(pending)} 还没写完") + "，单独成组先测")
    else:
        with cards.locked(S):
            cards.put(S, {"id": ids[0], "solo": True, "reason": "插队先测，单独测"}, "派工")
    return True


def consolidate(db, state, f):
    """等测的单位（还没开跑的组和单卡）保持在 group_target_min~group_target_max 个：
    新进 A/B 的卡并进最小的那组（在最新版上重新合成），单位太多就把最小的两个并起来。一次只并一个，合成中不动。
    挑组时先挑改动文件不冲突的。门禁不过对半拆出的、合不进去另凑的、输了拆开的（nomerge）不再并，免得来回拆并。"""
    if any(x.startswith("G-") for x in st["gating"]):
        return
    lo, hi, cap = int(f.get("group_target_min", 3)), int(f.get("group_target_max", 4)), int(f.get("group_max", 12))
    free = sorted((c for c in cards.by_status(db, "testing") if not c.get("group") and c.get("sha") and not c.get("solo") and not c.get("ab_first") and not cards.has_runs(c, state)),
                  key=lambda c: (c.get("test_since") or "~", c.get("priority", 50)))
    wait = [u for u in cards.units(db, "testing") if not cards.has_runs(u, state) and (u.get("type") == "group" or u.get("solo"))]
    wait += [g for g in cards.groups(db, "gating") if (g.get("then") or "testing") == "testing"]
    ms = lambda u: list(u.get("members") or []) if u.get("type") == "group" else [u["id"]]
    can = [u for u in wait if u.get("status") == "testing" and not u.get("nomerge") and not u.get("rebase_failed") and not cards.first(u, db)  # 插队组不收别的卡
           and not (u.get("own_base") and u.get("base") != state.get("hot_tip"))  # 在自己旧版本上等测的不拉去重新合成，免得又撞冲突
           and all(int((db.get(m) or {}).get("skips") or 0) < int(f.get("max_skips", 8)) for m in ms(u))]  # 每挤出一次都记下冲突的卡，下次分开放（冲突记录只增不减，不会无限来回）

    def pair(a, b):  # 摘不上过的两张卡放一起罚很重；改同一个文件罚 1；预分组时在对方版本上写的，往一起拉
        A, B = db.get(a) or {}, db.get(b) or {}
        pull = 5 * (b in (A.get("pre_members") or []) or a in (B.get("pre_members") or []))
        return 1000 * (b in (A.get("avoid") or []) or a in (B.get("avoid") or [])) + (cards.overlap(A, B) if A and B else 0) - pull

    def clash(u, ids):
        return sum(pair(a, b) for a in ms(u) for b in ids)

    def merge(u, add, why):
        if u.get("type") == "group":
            with cards.locked(S):
                cards.put(S, {"id": u["id"], "status": "dropped", "reason": why[:300]}, "派工")
                for m in ms(u):
                    cards.put(S, {"id": m, "group": None}, "派工")
        return make_group(ms(u) + add, why)

    pre = [c for c in free if c.get("pre_members")]
    for c in pre:  # 预分组的卡：并回包含它写的时候那些成员的组（组号可能已经变了，按成员找）
        want = set(c["pre_members"])
        home = max(can, key=lambda u: len(want & set(ms(u))), default=None)
        if home and want <= set(ms(home)) and len(ms(home)) < cap:  # 写的时候那些成员都还在才并回去，缺了就按普通卡并
            gid = merge(home, [c["id"]], f"{c['id']} 是在 {home['id']} 的版本上写的（预分组），并回去")
            notice("info", f"{c['id']} 进 A/B，并回预分的组 → {gid}")
            return
    if free:
        ids = [c["id"] for c in free]
        room = sorted((u for u in can if len(ms(u)) + len(ids) <= cap), key=lambda u: (clash(u, ids), len(ms(u)), cards.waited_since(u, db)))
        if len(wait) < hi or not room:
            # 12-03 09:25 用户「都改」（子代理查到 12 小时建了 313 个组、只有 21 个走到判卡）：等测单位没到上限就让新卡自己成组，
            # 不拆已合成好的组去重合；一张也等够 group_wait_minutes 或实验道有空才单独成组
            lanes = state.get("lanes") or {}
            idle = any(v.get("kind") == "main" for k, v in lanes.items() if int(k) > 0)
            try:
                waited = time.time() - time.mktime(time.strptime(free[0].get("test_since") or "", "%Y-%m-%d %H:%M:%S"))
            except ValueError:
                waited = 0
            if len(ids) < 2 and len(wait) >= lo and not idle and waited < 60 * float(f.get("group_wait_minutes", 40)) and room:
                return  # 等第二张进来一起成组
            gid = make_group(ids, f"等测的有 {len(wait)} 个单位（上限 {hi}），{len(ids)} 张新进 A/B 的卡自己合成一组")
        else:
            gid = merge(room[0], ids, f"等测单位已有 {len(wait)} 个，新进 A/B 的 {'、'.join(ids)} 并进 {room[0]['id']}")
        notice("info", f"{'、'.join(ids)} 进 A/B，合成 {gid}（等测单位 {len(wait)} 个，目标 {lo}~{hi}）")
        return
    if len(wait) <= hi + 2 or len(can) < 2:  # 12-03：超出不多不重装；真超太多也只把最小的两个并起来，不整盘拆了重装
        return
    small = sorted(can, key=lambda u: (len(ms(u)), cards.waited_since(u, db)))
    if len(ms(small[0])) + len(ms(small[1])) <= cap:
        why = f"等测单位 {len(wait)} 个超过 {hi}：把最小的 {small[0]['id']}、{small[1]['id']} 并成一组"
        with cards.locked(S):
            for u in small[:2]:
                if u.get("type") == "group":
                    cards.put(S, {"id": u["id"], "status": "dropped", "reason": why[:300]}, "派工")
                for m in ms(u):
                    cards.put(S, {"id": m, "group": None, "solo": False}, "派工")
        notice("info", f"{why} → {make_group(ms(small[0]) + ms(small[1]), why)}")
    return
    # 单位太多：能并的一次装成 k 箱，每箱只合成一次（不两两串行并，省掉中间版本的门禁）
    pool = [m for u in can for m in ms(u)]
    k = max(hi - (len(wait) - len(can)), -(-len(pool) // max(1, cap)))  # 一组装不下 cap 张时多开几组，开够了就不再重装（不来回拆并）
    if len(can) <= k:
        return
    pool = sorted(pool, key=lambda m: ((db.get(m) or {}).get("test_since") or "~", (db.get(m) or {}).get("priority", 50)))
    bins = [[] for _ in range(k)]
    for m in pool:  # 放进文件冲突最少的箱，平手放人少的；都满了再开一箱
        ok = [i for i in range(len(bins)) if len(bins[i]) < cap] or [bins.append([]) or len(bins) - 1]
        i = min(ok, key=lambda i: (sum(pair(m, x) for x in bins[i]), len(bins[i])))
        bins[i].append(m)
    why = f"等测单位 {len(wait)} 个超过 {hi}：把 {'、'.join(u['id'] for u in can)} 重新装成 {len(bins)} 组"
    with cards.locked(S):
        for u in can:
            if u.get("type") == "group":
                cards.put(S, {"id": u["id"], "status": "dropped", "reason": why[:300]}, "派工")
            for m in ms(u):
                cards.put(S, {"id": m, "group": None, "solo": False}, "派工")
    made = []
    for bn in bins:
        if bn:  # 预分组写的卡排在它依赖的成员后面摘，摘的时候上下文才对得上
            bn.sort(key=lambda m: bool(set((db.get(m) or {}).get("pre_members") or []) & set(bn)))
            made.append(make_group(bn, f"{why}（这组 {len(bn)} 张）"))
    notice("info", f"{why}：{made}，每组 {[len(bn) for bn in bins]} 张")


def refresh_groups(db, state):
    """排在前面、还没开跑、基线不是测试分支最新版的组：在最新版上重新合成。这样基线就是主线道正在跑的版本，主线轮直接当基线。
    一次最多 2 个组在合成（要跑全量单测）。"""
    tip = state.get("hot_tip")
    if not tip:
        return
    stale = [g for g in cards.groups(db, "testing") if g.get("base") != tip and not cards.has_runs(g, state)]
    stale += [c for c in cards.by_status(db, "testing") if c.get("solo") and not c.get("group") and c.get("base") != tip and not c.get("rebase_failed")
              and not cards.has_runs(c, state)]  # 单卡也换：合成一张卡的组，基线就是主线道
    f, keep = cards.flow(), []
    for u in stale:  # test_on_own_base：版本不太旧的就在自己的版本上测，不换；太旧的（或带着被回退的那批）照旧换最新版
        if lag_ok(u.get("base"), state, f):
            if not u.get("own_base"):
                set_card(u["id"], own_base=True, reason=f"测试分支已到 {tip[:7]}，落后 {behind(u.get('base'), state)} 次热合入，就在自己的版本 {str(u.get('base'))[:7]} 上测，不换最新版")
        else:
            if u.get("own_base"):
                set_card(u["id"], own_base=False)
            keep.append(u)
    stale = keep
    stale.sort(key=lambda g: (cards.waited_since(g, db), g.get("priority", 50)))
    busy = sum(1 for x in st["gating"] if x.startswith("G-"))
    for g in stale[:max(0, 2 - busy)]:
        if g.get("type") != "group":
            make_group([g["id"]], f"单卡开测前换到最新版 {tip[:7]}")
            continue
        with cards.locked(S):
            cards.put(S, {"id": g["id"], "status": "gating", "reason": f"测试分支已到 {tip[:7]}，开测前换到最新版重新合成"}, "派工")
        start_bundle(g["id"], g.get("members") or [])
        log("组换版本", g["id"], g.get("base", "")[:7], "→", tip[:7])


def gates_done():
    with GL:
        done = list(GATES.items())
        GATES.clear()
    db = cards.load(S)
    for cid, (ok, out, sha) in done:
        if cid in st["gating"]:
            st["gating"].remove(cid)
        c = db.get(cid) or {}
        if c.get("status") != "building":
            continue  # 中途被总控丢掉了
        log("门禁", cid, "过" if ok else "不过")
        if not ok:
            retry_or_hold(c, out, "门禁")
            continue
        if c.get("lurk_redo"):  # 潜伏合入时冲突、在最新版上对齐重写的：门禁过了直接回去潜伏（12-02）
            set_card(cid, status="lurk", lurk_tip=None, sha=sha, gate=out[-500:], keep_redo=False, lurk_redo=False, reason="潜伏卡在最新版上对齐重写、门禁过，回去潜伏合入")
            continue
        if c.get("lurk_direct"):  # 12-03 用户「这种卡写好了直接上去，所有 bot 统一用，也当潜伏处理」：不测 A/B，门禁过直接按潜伏合进测试主线，哪条道用到再单独交判
            set_card(cid, status="lurk", lurk_tip=None, sha=sha, gate=out[-500:], keep_redo=False, lurk_redo=False,
                     reason="加急卡门禁过：不测 A/B，直接按潜伏合进测试主线，所有号统一用；哪条道用到再单独交判")
            continue
        if c.get("keep_redo"):  # A/B 已判留下、只因合入冲突重写的：门禁过了直接等合入，不再测 A/B（合入后还有观察期）
            set_card(cid, status="merge", sha=sha, gate=out[-500:], keep_redo=False, reason="已判留下的卡在最新版上对齐重写、门禁过，直接等合入（不再测 A/B）")
            continue
        mode = cards.flow().get("review", "normal")
        if mode == "off":
            skip = skip_ab(c)
            nxt = "merge" if c.get("kind") == "bug" or c.get("direct") or skip else "testing"
            # 12-03 用户「A/B 能不能合并合并」：重写过的卡是新版本，以前拆组/冲突留下的单测标记清掉，重新参与并组（插队、修零分的照旧单测）
            fresh = {} if c.get("ab_first") or c.get("zero_fix") else {"solo": False, "nomerge": False, "own_base": False, "rebase_failed": False, "idle_total": 0}
            set_card(cid, status=nxt, sha=sha, gate=out[-500:], test_since=time.strftime("%F %T"), reason="门禁过（审核已关）" + ("，不测 A/B 直接等合入（flow skip_ab）" if skip else ""),
                     **({"direct": True} if skip else {}), **fresh)
        else:
            set_card(cid, status="review", sha=sha, gate=out[-500:], reason="门禁过")


def review(c):
    f = cards.flow()
    wt = S / "variants" / c["id"]
    task = (f"审这张卡的改动。严格度：{f.get('review', 'normal')}。工作区 {wt}，基线 {c['base']}，卡的提交 {c['sha']}"
            f"（看改动：git diff {c['base'][:12]} {c['sha'][:12]}，bash 的 cwd 设成工作区）。\n门禁已过：{c.get('gate', '')[:300]}\n卡片：\n{card_text(c)}\n"
            + ("这是 bug 卡：只看改动合不合理、会不会引入新问题，不用预测进度。" if c.get("kind") == "bug" else ""))
    start("reviewer", "审核", task, card=c["id"])


def save_issues(name, res):
    """innovator / 审核员交回的问题清单存下来：简报会带上最新一份，下次接着核对。"""
    txt = str((res or {}).get("issues") or "").strip()
    if not txt:
        return
    d = S / "issues"
    d.mkdir(exist_ok=True)
    (d / f"{name}-{time.strftime('%m%d-%H%M')}.md").write_text(f"# {name} 问题清单 {time.strftime('%F %T')}\n\n{txt}\n", encoding="utf-8")


def after(j, res):
    """一个角色交活之后。"""
    role, cid, v = j["role"], j.get("card"), (res or {}).get("verdict")
    db = cards.load(S)
    c = db.get(cid) or {}
    if role == "builder" and c.get("status") == "building":
        if v == "DONE":
            start_gate(c)
        elif v == "BLOCKED" and (c.get("direct") or c.get("lurk_direct")) and re.search(r"smoke|冒烟|真机|网关|凭据|端点|探活", str(res.get("note") or ""))\
                and git(S / "variants" / cid, "status", "--porcelain", check=False):
            # 12-03：加急卡写完了、只因连不上网关跑不了真机冒烟就报卡住（今晚三次）——真机交给挂机，直接过门禁
            log("执行者", cid, "只因跑不了真机报卡住，改动已在工作区，直接过门禁")
            start_gate(c)
        elif v == "BLOCKED":
            set_card(cid, status="held", attempts=c.get("attempts", 0) + 1, reason=f"执行者卡住：{str(res.get('note'))[:300]}")
            notice("wake", f"{cid}「{c.get('title', '')[:40]}」执行者停下来要一个设计决定：{str(res.get('note'))[:800]}。改卡后 queue，或 drop。", card=cid)
    elif role == "reviewer" and c.get("status") == "review":
        reason = str(res.get("reason", ""))[:3000]
        if v == "PASS":
            metric = res.get("metric") if res.get("metric") in cards.METRICS else c.get("metric") or "score_t"
            nxt = "lurk" if c.get("lurk_direct") else "merge" if c.get("kind") == "bug" or c.get("direct") or skip_ab(c) else "testing"
            if nxt == "merge" and skip_ab(c):
                set_card(cid, direct=True)
            set_card(cid, status=nxt, metric=metric, review={"verdict": v, "reason": reason, "expect": str(res.get("expect", ""))[:500], "metric": metric},
                     test_since=time.strftime("%F %T"), reason=f"审核通过，主指标 {metric}")
        elif v == "REVISE":
            retry_or_hold(c, f"审核打回：{reason}", "审核")
        elif v == "REJECT":
            set_card(cid, status="dropped", review={"verdict": v, "reason": reason}, reason=f"审核否决：{reason[:200]}")
            notice("wake", f"{cid}「{c.get('title', '')[:40]}」被审核员否决：{reason[:600]}。不同意就 queue 它（会重写）。", card=cid)
    elif role == "judge" and c.get("status") == "judging":
        save_issues(f"judge-{cid}", res)
        judged(c, res)
    elif role == "triage" and c.get("status") == "queued":
        tip = git(WS, "rev-parse", "HEAD")
        tri = {"verdict": v, "reason": str(res.get("reason", ""))[:1500], "notes": str(res.get("notes", ""))[:4000], "tip": tip}
        if v == "DROP":
            set_card(cid, status="held", triage=tri, reason=f"冲突分诊：放弃（{tri['reason'][:200]}）")
            notice("info", f"{cid}「{c.get('title', '')[:40]}」冲突分诊判放弃，扣下了（innovator 可改卡救回）：{tri['reason'][:400]}", card=cid)
        elif v == "REWRITE":  # 大量重写：用正常模型；已判留下的重写后要重新 A/B，不直接合入
            set_card(cid, triage=tri, keep_redo=False, port_redo=False, feedback=f"冲突分诊判大量重写：{tri['reason']}\n{tri['notes']}"[:6000],
                     reason=f"冲突分诊：大量重写（{tri['reason'][:150]}）")
            notice("info", f"{cid} 冲突分诊判大量重写：{tri['reason'][:300]}", card=cid)
        else:
            set_card(cid, triage=tri, reason=f"冲突分诊：简单对齐（{tri['reason'][:150]}）")
    elif role == "innovator":
        save_issues("innovator", res)
        notice("info", f"innovator：{str((res or {}).get('summary', ''))[:400]}（新卡 {res.get('ids', '')}）")
        if v == "NOTHING" and not cards.by_status(db, "pool", "queued") and once("pool-empty", 3600):
            notice("wake", f"想法池空了，innovator 这次也没提出新卡：{str(res.get('summary', ''))[:400]}")


def parse_decisions(dec, members):
    """判卡结论是一段 JSON 字符串；模型有时少写结尾的括号或多写几句话：整段解析不了就按卡号逐张截出来。"""
    if isinstance(dec, dict):
        return dec
    s = str(dec or "")
    for t in (s, s + "}", s + "}}"):
        try:
            v = json.loads(t)
            if isinstance(v, dict):
                return v
        except ValueError:
            pass
    out, jd = {}, json.JSONDecoder()
    for m in members:
        i = s.find(f'"{m}"')
        j = s.find("{", i) if i >= 0 else -1
        if j < 0:
            continue
        try:
            v, _ = jd.raw_decode(s, j)
            if isinstance(v, dict):
                out[m] = v
        except ValueError:
            pass
    if len(out) < len(members):
        log("判卡结论没解析全：", [m for m in members if m not in out])
    return out


def judged(u, res):
    """审核员读完 A/B 日志，按每张卡的结论分别处理：KEEP 合入，FIX / NOT_REACHED 带着日志证据退回执行者在最新版上重写，DROP 判输。"""
    members = u.get("members") or [u["id"]]
    dec = parse_decisions(res.get("decisions"), members)
    f, db = cards.flow(), cards.load(S)
    keep, back, drop = [], [], []
    lurked = 0
    r0 = u.get("result") or {}
    if r0.get("lurk") and u.get("type") != "group":
        return judged_lurk(u, dec.get(u["id"]) or {"d": "NOT_REACHED", "why": "审核员没给这张卡结论"}, r0, res)
    # 分段模式：打了标记、这一段没命中的卡，判"没走到"不算次数（只是这段没轮到它）
    free_nr = set(r0.get("marked") or []) - set(r0.get("hits") or {}) if r0.get("seg") else set()
    with cards.locked(S):
        for m in members:
            d = dec.get(m) or {"d": "NOT_REACHED", "why": "审核员没给这张卡结论"}
            k, why, fix = str(d.get("d", "")).upper(), str(d.get("why", ""))[:1500], str(d.get("fix", ""))[:2500]
            c = db.get(m) or {}
            if k == "KEEP":
                keep.append(m)
                cards.put(S, {"id": m, "lessons": (c.get("lessons") or []) + [f"judge({u['id']}): 留下：{why}"]}, "派工")
            elif k == "DROP":
                drop.append(m)
                cards.put(S, {"id": m, "status": "lost", "group": None, "result": u.get("result"), "reason": f"A/B 判卡（{u['id']}）丢掉：{why}"[:400],
                              "lessons": (c.get("lessons") or []) + [f"judge({u['id']}): 丢掉：{why}"]}, "派工")
            elif k == "NOT_REACHED" and not fix.strip().startswith("改") and (m in free_nr or (c.get("not_reached", 0) + 1) < 2):
                back.append(m)  # 没走到、代码不用改：不重写，回 A/B 队列等下次换到最新版再测（省执行者和审核的额度）
                cards.put(S, {"id": m, "status": "testing", "group": None, "solo": False, "not_reached": c.get("not_reached", 0) + (0 if m in free_nr else 1),  # 单卡自己就是判卡单位，状态要放回 testing
                              "reason": f"A/B 判卡（{u['id']}）没走到，代码不改，下次再测：{why[:200]}",
                              "lessons": (c.get("lessons") or []) + [f"judge({u['id']}): 没走到：{why}"]}, "派工")
            elif (k == "NOT_REACHED" and not fix.strip().startswith("改") and c.get("base") and c.get("sha")
                  and not c.get("keep_redo") and not c.get("lurk_failed")
                  and len(cards.by_status(db, "lurk")) + lurked < int(f.get("lurk_max", 8))):
                # 12-03 23:30 用户「都改」：判卡第二次说"没走到"且代码不用改 → 不再退回执行者重写，转潜伏合进测试主线，
                # 所有道都带着，真被用到时再单独判（今天 40 张卡被判 3 次以上没走到，每次都白占一条道 30 分钟或一次重写）
                back.append(m)
                lurked += 1
                cards.put(S, {"id": m, "status": "lurk", "group": None, "solo": False, "lurk_tip": None,
                              "not_reached": c.get("not_reached", 0) + 1,
                              "reason": f"A/B 判卡（{u['id']}）第 {c.get('not_reached', 0) + 1} 次没走到，代码不改，转潜伏：所有道带着，被用到时单独判",
                              "lessons": (c.get("lessons") or []) + [f"judge({u['id']}): 没走到（转潜伏）：{why}"]}, "派工")
            else:
                back.append(m)
                n = c.get("attempts", 0) + 1
                fb = f"A/B 判卡（{u['id']}，{'没走到' if k == 'NOT_REACHED' else '没修好'}）：{why}\n怎么改：{fix}\n日志对比报告：{u.get('report', '')}"
                held = n >= int(f.get("max_attempts", 3))
                wait = r0.get("parked_lane") is not None and m in (r0.get("hits") or {}) and not held  # 稀有场景：有条道停着等它，插到队首、改好单独测
                cards.put(S, {"id": m, "status": "held" if held else "queued", "redo": True, "group": None, "attempts": n,
                              "feedback": fb + (f"\n道{r0['parked_lane']} 的号停在这个稀有场景（{r0.get('rare', '')}）等你改好接着测，优先做。" if wait else ""),
                              **({"priority": 0, "solo": True} if wait else {}),
                              "reason": (f"写了 {n} 次，A/B 还是{'没走到' if k == 'NOT_REACHED' else '没修好'}，扣下" if held else f"A/B 判卡：{'没走到' if k == 'NOT_REACHED' else '没修好'}，带着日志退回重写")}, "派工")
                if held:
                    notice("wake", f"{m}「{c.get('title', '')[:40]}」写了 {n} 次，A/B 判卡还是不行：{why[:400]}。改卡后 queue，或 drop。", card=m)
        if u.get("type") == "group":
            cards.put(S, {"id": u["id"], "status": "judged", "reason": f"判卡：留下 {keep or '无'}，退回 {back or '无'}，丢掉 {drop or '无'}"}, "派工")
    if u.get("type") != "group":
        if keep:
            set_card(u["id"], status="merge", reason="A/B 判卡：留下")
    elif keep and set(keep) == set(members):
        with cards.locked(S):
            cards.put(S, {"id": u["id"], "status": "merge", "reason": "A/B 判卡：整组留下"}, "派工")
            for m in keep:
                cards.put(S, {"id": m, "status": "merge"}, "派工")
    elif len(keep) >= 2:
        make_group(keep, f"{u['id']} 判卡留下的 {len(keep)} 张，在最新版上合成后热合入", then="merge")
    elif keep:
        set_card(keep[0], status="merge", group=None, reason=f"{u['id']} 判卡留下")
    notice("info", f"{u['id']} 判卡：留下 {keep or '无'}，退回重写 {back or '无'}，丢掉 {drop or '无'}。{str(res.get('summary', ''))[:300]}")


def judged_lurk(u, d, r0, res):
    """潜伏卡（已在测试分支上）被用到后的判卡：留下 → kept（程序撤下过的就重新正常合入）；没走到 → 接着潜伏；
    退回 / 丢掉 → 状态改了，挂机程序看到后把它从测试分支撤下。"""
    m, c = u["id"], cards.load(S).get(u["id"]) or {}
    k, why, fix = str(d.get("d", "")).upper(), str(d.get("why", ""))[:1500], str(d.get("fix", ""))[:2500]
    gone = bool(r0.get("lurk_reverted"))  # 用到后出了事，挂机程序已先撤下
    lessons = (c.get("lessons") or []) + [f"judge({m}, 潜伏): {k}：{why}"]
    if k == "KEEP":
        rec = {"status": "merge" if gone else "kept", "reason": "潜伏卡被用到，判留下" + ("（之前出事撤下了，重新合入观察）" if gone else "，转正")}
    elif k == "NOT_REACHED" and not fix.strip().startswith("改"):
        rec = {"status": "testing" if gone else "lurk", "reason": f"潜伏卡这次不算真用到，{'回 A/B 队列' if gone else '接着潜伏'}：{why[:200]}"}
    elif k == "DROP":
        rec = {"status": "lost", "reason": f"潜伏卡被用到后判丢掉：{why}"[:400]}
    else:
        n = c.get("attempts", 0) + 1
        held = n >= int(cards.flow().get("max_attempts", 3))
        rec = {"status": "held" if held else "queued", "redo": True, "attempts": n, "lurk_tip": None,
               "feedback": f"潜伏卡被用到后判卡（{'没走到' if k == 'NOT_REACHED' else '没修好'}）：{why}\n怎么改：{fix}\n报告：{u.get('report', '')}",
               "reason": f"潜伏卡被用到后{'没走到' if k == 'NOT_REACHED' else '没修好'}，从测试主线撤下、退回重写" + ("（写了 3 次，扣下）" if held else "")}
    set_card(m, lessons=lessons, **rec)
    notice("info", f"潜伏卡 {m} 被用到后判卡：{k}。{rec['reason'][:200]}。{str(res.get('summary', ''))[:200]}", card=m)


def keep_alone(c):
    """12-02：插队的、零分修复的卡要上指定的号单独测，重新分组时不动它们。"""
    return bool(c.get("ab_first") or c.get("zero_fix") or c.get("zero_users"))


def regroup(n):
    """把所有还没出结果的 testing 卡重新分组：n=0 按 flow 的 group_size 自动算组数。原来的组解散（正在实验道上跑的不动）；
    按要改的文件尽量把冲突的卡分到不同组。"""
    db = cards.load(S)
    state = load(S / "state.json", {})
    running_ids = {u["id"] for u in cards.units(db, "testing") if cards.has_runs(u, state)}
    with cards.locked(S):
        for g in cards.groups(db, "testing", "gating"):
            if g["id"] in running_ids:
                continue
            cards.put(S, {"id": g["id"], "status": "dropped", "reason": "用户要求重新分组"}, "派工")
            for m in g.get("members") or []:
                cards.put(S, {"id": m, "group": None}, "派工")
        busy = {g["id"] for g in cards.groups(db) if g.get("status") in ("judging", "merge", "probation")} | running_ids  # 等判、等合入、正在跑的不动
        for c in cards.by_status(db, "testing"):
            if c.get("group") not in busy and c["id"] not in running_ids and not keep_alone(c):
                cards.put(S, {"id": c["id"], "group": None, "solo": False}, "派工")
    pool = sorted((c for c in cards.by_status(cards.load(S), "testing") if c.get("sha") and not c.get("group") and c["id"] not in running_ids and not keep_alone(c)),
                  key=lambda c: (c.get("test_since") or "~", c.get("priority", 50)))
    if n <= 0:
        n = max(1, -(-len(pool) // max(2, int(cards.flow().get("group_size", 6)))))
        if int(cards.flow().get("group_target_max", 0)) > 0:
            n = min(n, int(cards.flow().get("group_target_max", 4)))
    bins = [[] for _ in range(max(1, n))]
    for c in pool:  # 放进和它文件冲突最少的组，平手放人少的
        k = min(range(len(bins)), key=lambda i: (sum(cards.overlap(c, x) for x in bins[i]), len(bins[i])))
        bins[k].append(c)
    made = []
    for b in bins:
        if len(b) >= 2:
            made.append(make_group([c["id"] for c in b], f"用户要求把积压的卡合成 {n} 组快速赶进度（{len(b)} 张）"))
        elif b:
            set_card(b[0]["id"], solo=True, reason="重新分组时一组只剩一张，单独测")
    notice("info", f"重新分组：{len(pool)} 张 testing 卡分成 {made}，每组 {[len(b) for b in bins]} 张")


def reap():
    for jid, j in list(st["jobs"].items()):
        k = KIDS.get(jid)
        limit = MINUTES[j["role"]] * 60 + 600
        if (k.poll() is None if k else pid_alive(j)) and time.time() - j["t0"] < limit:
            continue
        if k is None or k.poll() is None:
            try:
                os.killpg(j["pid"], signal.SIGTERM)
            except OSError:
                pass
        KIDS.pop(jid, None)
        del st["jobs"][jid]
        o = load(OUT / f"{jid}.json", {})
        res = o.get("result") if o.get("ok") else None
        ef = Path(f"{OUT / jid}.json.err")
        err = "" if o.get("ok") else o.get("why") or (ef.read_text(encoding="utf-8", errors="replace")[-300:] if ef.exists() else "") or "没有结果"
        st["done"] = (st["done"] + [{"role": j["role"], "card": j.get("card"), "what": j["what"][:80], "ok": bool(res), "verdict": (res or {}).get("verdict"),
                                     "why": (err or "")[:200], "secs": int(time.time() - j["t0"]), "ch": o.get("channel", ""), "at": time.strftime("%H:%M")}])[-300:]
        log("完", j["role"], j.get("card"), (res or {}).get("verdict") if res else f"失败：{(err or '')[:120]}")
        if j.get("reply"):
            notice("reply", f"{j['role']} 的答复：{json.dumps(res, ensure_ascii=False)[:6000] if res else '没跑成：' + (err or '')}", task=j["task"][:200])
        key = f"{j['role']}:{j.get('card')}"
        if res is not None:
            st["tries"].pop(key, None)
            after(j, res)
            continue
        if j["role"] == "triage":  # 分诊没跑成：不扣卡，按简单对齐处理
            if j.get("card"):
                set_card(j["card"], triage={"verdict": "PORT", "auto": True, "tip": git(WS, "rev-parse", "HEAD"), "reason": f"分诊没跑成：{(err or '')[:150]}"})
            continue
        # 没跑成（模型调不通、超时、格式不对）：卡退回原状态重来，连续 3 次就扣下
        st["tries"][key] = st["tries"].get(key, 0) + 1
        c = cards.load(S).get(j.get("card")) or {}
        if j.get("card") and st["tries"][key] >= 3:
            set_card(j["card"], status="held", reason=f"{j['role']} 连续 3 次没跑成：{(err or '')[:200]}")
            notice("wake", f"{j['card']}：{j['role']} 连续 3 次没跑成（{(err or '')[:200]}），多半是模型通道或环境问题，扣下了", card=j["card"])
        elif j["role"] == "builder" and c.get("status") == "building":
            set_card(j["card"], status="queued", reason=f"执行者没跑成，重排：{(err or '')[:150]}")
        elif j["role"] == "innovator" and st["tries"][key] >= 3 and once("innovator-down", 3600):
            notice("wake", f"innovator 连续没跑成：{(err or '')[:200]}")


# ---------- 游戏事件 ----------
def soak_events():
    s = load(S / "state.json", None)
    if s is None:
        return
    f = cards.flow()
    eps = [e for e in s.get("episodes") or []]
    cur = st["cur"]
    cur.setdefault("innov_at", len(eps))
    if len(eps) - cur["innov_at"] >= f.get("innovate_every", 12):
        cur["innov_at"] = len(eps)
        want_innovator(f"主线又跑了 {f.get('innovate_every', 12)} 轮，做一次全局审视。")
    sc = [e.get("server_score") or 0 for e in eps if e.get("valid")]
    k = 3 * f.get("innovate_every", 12)
    if not s.get("seg") and len(sc) > k and max(sc[-k:]) <= max(sc[:-k]) and once("plateau", 6 * 3600):  # 分段模式的分是号的累计分，不能这样比
        notice("wake", f"主线停滞：最近 {k} 个有效轮最高分 {max(sc[-k:])}，没超过以前的 {max(sc[:-k])}。考虑让 innovator 换方向，或者调卡片优先级。")
    if s.get("env_down", 0) >= 5 and not cur.get("env"):
        notice("user", f"环境坏了：连续 {s['env_down']} 轮无效（网关或服务器连不上），不是代码问题")
    cur["env"] = s.get("env_down", 0) >= 5
    for key, inc in (s.get("incidents") or {}).items():
        if once(f"inc:{key}"):
            bug_card(f"P0 异常 {key}", f"挂机报了 P0 异常 {key}，异常包 {inc.get('incident_path')}。先读异常包和那一轮的 timeline/http_tape，找到原因再改。", key)
    for v in (s.get("lanes") or {}).values():
        if v.get("kind") == "main":
            live(v)


def live(lane):
    """正在跑的主线轮：同一技能同一报错连着失败，而且人没动 → bug 卡。"""
    f = cards.flow()
    d, run, pending = Path(lane.get("dir") or "/nonexistent"), [], {}
    for e in cards.rows(d / "timeline.jsonl"):
        if e.get("event") == "run_end":
            return
        if e.get("event") == "skill_start":
            at = e.get("pos")
            if run and at and run[-1].get("pos") and max(abs(a - b) for a, b in zip(at, run[-1]["pos"])) > 4:
                run = []
            pending = e
        elif e.get("event") == "skill_end":
            ok = e.get("outcome") in ("completed", "budget_stopped")
            k = (e.get("skill"), (e.get("error_msg") or "")[:80])
            if ok or (run and run[-1]["k"] != k):
                run = []
            if not ok:
                run.append({"k": k, "t": e.get("elapsed_s") or 0, "pos": pending.get("pos"), "why": pending.get("reason")})
    if len(run) >= f.get("stuck_fails", 8) and run[-1]["t"] - run[0]["t"] >= f.get("stuck_seconds", 90):
        sk, msg = run[-1]["k"]
        bug_card(f"{sk} 卡死：{msg[:40]}",
                 f"正在跑的一轮卡死：{d}，技能 {sk} 从 {run[0]['t']:.0f}s 到 {run[-1]['t']:.0f}s 在 {run[-1]['pos']} 连续失败 {len(run)} 次，报错「{msg}」，触发理由「{run[-1]['why']}」。"
                 "查清失败条件哪一条不满足、失败后为什么没有别的出路，再改。", f"stuck:{sk}:{msg}")


def bug_card(title, detail, key):
    if not once(f"bug:{key}"):
        return
    try:
        out = cards.add(S, "程序", {"title": title, "layer": "bug", "change": "按 detail 查清原因后修", "why": "程序检测到", "expect": "这类异常不再出现",
                                    "test": "门禁 + 观察期", "files": [], "detail": detail})
        notice("info", f"自动 bug 卡：{out}：{title}")
    except cards.Bad as x:
        log("bug 卡没加：", x)


def want_innovator(why):
    st["cur"].setdefault("innov_want", [])
    if why not in st["cur"]["innov_want"]:
        st["cur"]["innov_want"].append(why)


def card_events():
    """卡片状态变化 → 通知、复盘。"""
    db = cards.load(S)
    for c in db.values():
        if c.get("type") != "card":
            continue
        old, new = st["status"].get(c["id"]), c.get("status")
        if old == new:
            continue
        st["status"][c["id"]] = new
        if old is None:
            continue
        r = c.get("result") or {}
        brief = f"{c['id']}「{c.get('title', '')[:40]}」"
        if new == "lost":
            notice("wake", f"{brief} A/B 输了：{c.get('reason', '')}。innovator 会复盘。", card=c["id"])
            want_innovator(f"复盘 {c['id']}（输了：{c.get('reason', '')[:120]}），再想下一批。")
        elif new == "probation":
            notice("info", f"{brief} 赢了，已热合入：{c.get('reason', '')}")
        elif new == "lurk" and old != "judging":
            notice("info", f"{brief} 连几段没走到，像是少见场景：转潜伏，合进测试主线等任一条道用到再判")
        elif new == "kept":
            vf = load(S / "state.json", {}).get("verified") or {}
            how = (f"合 main 请用 {vf['branch']} 分支（已去掉还没判过的潜伏卡 {'、'.join(vf['excluded']) or '无'}"
                   + (f"；{'、'.join(vf['carried'])} 撤不干净（后来留下的卡在它的代码上接着改了），只能带上" if vf.get("carried") else "") + "）"
                   if vf.get("branch") and (vf.get("excluded") or vf.get("carried"))
                   else f"合 main 前注意：测试分支上还有没判过的潜伏卡 {'、'.join(vf['excluded'])}，去掉它们的分支没生成成功（{vf.get('error', '')}）" if vf.get("excluded")
                   else "")
            notice("user", f"{brief} {'潜伏卡被用到、判留下' if c.get('lurk_tip') else '观察期通过'}，留在测试分支上，可以合 main 了" + (f"（A/B {r.get('metric')} {r.get('base')}→{r.get('card')}）" if r and not c.get('lurk_tip') else "") + (f"。{how}" if how else ""), card=c["id"])
            want_innovator(f"复盘 {c['id']}（赢了并留下：{r.get('metric')} {r.get('base')}→{r.get('card')}，多拿到 {r.get('new_adv')}），沿着有效的方向再想。")
        elif new == "reverted":
            notice("user", f"{brief} 热合入后被回退：{c.get('reason', '')}", card=c["id"])
            want_innovator(f"复盘 {c['id']}（A/B 赢了但合入后被回退：{c.get('reason', '')[:120]}）。")
        elif new == "queued" and c.get("redo"):
            notice("info", f"{brief} 要在新版本上重做：{c.get('reason', '')[:200]}")


# ---------- 主循环 ----------
def control():
    lines = Path(CTL).read_text(encoding="utf-8").splitlines() if CTL.exists() else []
    for line in lines[st["ctl"]:]:
        c = json.loads(line)
        if c["op"] in ("pause", "resume"):
            st["paused"] = c["op"] == "pause"
        elif c["op"] == "ask":
            st.setdefault("asks", []).append(c)
        elif c["op"] == "regroup":
            regroup(int(c["a"] or 0))
        elif c["op"] == "apply-judge":  # 批量判卡的结论：{"G-xxx": {"decisions": {...}, "summary": "..."}}
            try:
                res_all = json.loads(Path(c["a"]).read_text(encoding="utf-8"))
            except (OSError, ValueError) as x:
                notice("wake", f"批量判卡结论读不了：{c['a']}：{x}")
                res_all = {}
            db0, done, skip = cards.load(S), [], []
            for uid, res in res_all.items():
                u = db0.get(uid)
                if u and u.get("status") == "judging" and isinstance(res, dict):
                    judged(u, res)
                    done.append(uid)
                else:
                    skip.append(uid)
            notice("info", f"批量判卡：处理了 {len(done)} 个单位 {done}" + (f"；跳过（不在等判）{skip}" if skip else ""))
        elif c["op"] == "innovate":
            want_innovator(f"总控要求马上做一次全局审视。{('方向：' + c['a']) if c['a'] else ''}")
        log("控制", c["op"], c["a"], c["b"][:60])
    st["ctl"] = len(lines)


def watch_bugs(db, f):
    """12-02 用户：卡上 watch_bugs=true 的（不走 A/B、写完直接合进测试分支、所有 bot 都用上），合入后每过 watch_every_minutes
    派一次判卡员翻合入后的段日志，查这张卡有没有带来新问题；有就直接写 bug 卡（layer=bug，判卡员写的 bug 卡直接排队最前）。
    一共查 watch_rounds 次。"""
    w = st.setdefault("watch", {})
    every, rounds = 60 * float(f.get("watch_every_minutes", 35)), int(f.get("watch_rounds", 3))
    for c in cards.by_status(db, "probation", "kept"):
        if not c.get("watch_bugs"):
            continue
        x = w.setdefault(c["id"], {"n": 0, "next": time.time() + every, "since": time.strftime("%F %T"), "tip": c.get("merged", "")})
        if x["n"] >= rounds or time.time() < x["next"] or any(j["what"].startswith(f"{c['id']} 合入后") for j in running("judge")):
            continue
        x["n"] += 1
        x["next"] = time.time() + every
        task = (f"【合入后查问题，第 {x['n']}/{rounds} 次】{c['id']}「{c.get('title', '')}」没走 A/B，{x['since']} 直接热合进测试分支 {str(x['tip'])[:7]}，"
                f"之后所有道（<会话>/seg/*/seg-*、<会话>/main/ep-*，timeline 第一行 git.commit 是这个版本或更新的）都带着它跑。"
                f"按《查错因》翻这些段的 timeline、out.log、actions.jsonl、http_tape，和合入前同阶段的段对比，查这张卡的改动有没有带来新问题："
                f"新出现或变多的报错/中断原因、某技能反复失败或空转、bot 发呆不动、死亡变多、卡的预期指标没改善甚至变差。\n"
                f"卡片：\n{card_text(c)}\n"
                f"发现问题就用 cards 工具 add 一张 bug 卡（layer=bug，title 以「【{c['id']} 合入后】」开头，today 写清现象、数字和段目录，change 落到函数和条件，"
                f"files 写要改的文件），会直接排进写卡队列最前面；同一个问题只写一张，先 cards list queued building 看有没有人写过。查清的原因用 finding 记下。"
                f"没发现问题就不写卡。最后按要求输出 JSON：verdict 填 JUDGED，decisions 填空列表，其他字段写一句结论。")
        start("judge", f"{c['id']} 合入后查问题 {x['n']}/{rounds}", task, reply=True)  # 不挂卡号：没跑成时别把已合入的卡扣下
        notice("info", f"{c['id']} 合入后第 {x['n']}/{rounds} 次查问题，已派判卡员")


def plan():
    f = cards.flow()
    db = cards.load(S)
    for a in list(st.get("asks", [])):  # 插单不受暂停影响
        if a["a"] == "innovator" and not f.get("innovator", True):
            st["asks"].remove(a)
            notice("reply", "innovator 已关（flow.json 的 innovator=false），这条插单没派：" + a["b"][:200])
            continue
        if len(running(a["a"])) < 2:
            st["asks"].remove(a)
            start(a["a"], "总控插单", a["b"], reply=True)
    watch_bugs(db, f)
    if st.get("paused"):
        return
    # 判卡：A/B 跑完、报告整理好的
    for u in cards.units(db, "judging") if f.get("judge_auto", True) else []:  # judge_auto=false：攒着等批量判
        if not running("judge", u["id"]) and len(running("judge")) < int(cards.flow().get("judges", 4)):
            members = u.get("members") or [u["id"]]
            seg = (u.get("result") or {}).get("seg")
            start("judge", "判卡", f"判 {u['id']}（成员：{'、'.join(members)}）。日志对比报告：{u.get('report')}\n每张成员卡都要给结论。"
                  + ("\n这是分段 A/B（同一个号连续跑、每段换代码版本）：按 judge 说明里「分段模式」那一节判。" if seg else "")
                  + (f"\n道{(u.get('result') or {}).get('parked_lane')} 的号停在稀有场景（{(u.get('result') or {}).get('rare', '')}）等这次结论：命中的卡要改就判 FIX 并把改法写细，程序会插队首改好后在这个局面上接着测。"
                     if (u.get("result") or {}).get("parked_lane") is not None else ""), card=u["id"])
    # 审核：门禁过了的（审核关了：等审的直接进 A/B，bug 卡直接等合入）
    for c in cards.by_status(db, "review"):
        if f.get("review", "normal") == "off":
            if not running("reviewer", c["id"]):
                skip = skip_ab(c)
                set_card(c["id"], status="lurk" if c.get("lurk_direct") else "merge" if c.get("kind") == "bug" or c.get("direct") or skip else "testing", test_since=time.strftime("%F %T"), reason="门禁过（审核已关）",
                         **({"direct": True} if skip else {}))
            continue
        if not running("reviewer", c["id"]) and len(running("reviewer")) < 2:
            review(c)
    # 12-03：扣着等别的卡的（after_card，如换网关跟进卡等整块看地形模块）：那张合入后自动排队
    for c in cards.by_status(db, "held"):
        dep = db.get(c.get("after_card") or "") or {}
        # 12-03 用户：潜伏卡真合进测试分支（lurk 且有 lurk_tip）也算合入，等它的卡（如 C-984 等 C-908）自动排队
        if c.get("after_card") and (dep.get("status") in ("probation", "kept") or (dep.get("status") == "lurk" and dep.get("lurk_tip"))):
            set_card(c["id"], status="queued", after_card=None, reason=f"{c['after_card']} 已合入（{dep.get('status')}），自动排队")
            notice("info", f"{c['id']}「{c.get('title', '')[:40]}」等的 {c['after_card']} 已合入，自动排队", card=c["id"])
    # 已判留下、合入时冲突退回重写的卡：标记成只对齐、写完直接合入，优先做
    for c in cards.by_status(db, "queued"):
        why = c.get("reason") or ""
        if c.get("redo") and not c.get("keep_redo") and ("热合入失败" in why or "合到最新版本后门禁不过" in why):
            set_card(c["id"], keep_redo=True, priority=min(int(c.get("priority", 50)), 3))
    db = cards.load(S)
    pend = [m for u in cards.units(db, "merge") for m in (u.get("members") or [u["id"]])]
    # 已经在 building 但没有执行者、也不在门禁的（重启后）：先处理它们，再开新卡。
    # 12-02：工作区里已经有改动（没提交的，或执行者已经提交了、HEAD 不在 base 上）就直接过门禁，不占执行者、不从头重写
    for c in cards.by_status(db, "building"):
        if running("builder", c["id"]) or c["id"] in st["gating"]:
            continue
        wt = S / "variants" / c["id"]
        done = wt.exists() and (git(wt, "status", "--porcelain", check=False)
                                or (c.get("base") and git(wt, "rev-parse", "HEAD", check=False) not in ("", c.get("base"))))
        if done:
            start_gate(c)
        elif len(running("builder")) < int(f.get("builders", 3)) and (c.get("direct") or c.get("lurk_direct") or c.get("port_redo") or c.get("keep_redo") or c.get("lurk_redo") or not f.get("build_direct_only")):
            build(c)  # 已在 building 的不分诊
    db = cards.load(S)
    # 执行者
    busy = cards.by_status(db, "building", "review")  # 只和还在改代码的卡比；已在 A/B、等合入的真撞上了，合入时会在最新版本上重做
    free = int(f.get("builders", 3)) - len(running("builder")) - len([c for c in cards.by_status(db, "building") if c["id"] in st["gating"]])
    # 先排队区，再想法池：排队区里的卡被文件冲突挡住时，执行者不空等，从想法池按排序取能开工的
    cand = cards.by_status(db, "queued") + (cards.by_status(db, "pool") if f.get("auto_queue", True) else [])
    cand.sort(key=lambda c: not c.get("ab_first"))  # 插队先测的卡（钻石线、零分开局）先开工
    if f.get("build_direct_only"):  # 12-03 用户：剩下的卡没啥分，API 钱只给换网关的加急卡（卡上 direct）
        cand = [c for c in cand if c.get("direct") or c.get("lurk_direct") or c.get("port_redo") or c.get("keep_redo") or c.get("lurk_redo")]  # 对齐重写照做（12-03 用户：冲突让 Codex 修）
    shared = tuple(f.get("build_shared_files") or ())
    # A/B 积压时只做你的卡（优先级 0），别的先在排队区、想法池里等着，免得写出来也测不过来（也省额度）
    backlog = len(cards.ab_queue(db, load(S / "state.json", {}))) + len(cards.groups(db, "gating"))
    limit = int(f.get("build_pause_backlog", 2 * int(f.get("exp_lanes", 5))))
    if backlog >= limit:
        cand = [c for c in cand if c.get("priority", 50) <= 0]
        if once("build-pause", 3600):
            notice("info", f"A/B 还有 {backlog} 个单位在排队（上限 {limit}），执行者暂停开新卡，只做优先级 0 的卡")
    for c in cand:
        if free <= 0:
            break
        if int(c.get("priority", 50)) >= 0 and any(cards.overlap(c, b, shared) for b in busy if b["id"] != c["id"]):
            continue  # 优先级 <0 的（用户点名最急的，12-02）不等文件锁，真撞上了合入时再对齐
        # 12-03 05:58：恢复照常写卡后，等合入的卡几乎总和加急卡撞文件，加急卡（优先级 <0）永远排不上；加急卡不等
        if c.get("keep_redo") and int(c.get("priority", 50)) >= 0 and any(cards.overlap(c, db.get(m) or {}) for m in pend if m != c["id"]):
            continue  # 和等合入的卡改同一个文件：等它合进去再在最新版上写，免得合入时又冲突
        if c["status"] == "pool":
            set_card(c["id"], status="queued", reason="执行者有空、排队区没有能开工的，按 innovator 的排序自动取")
            c = cards.load(S)[c["id"]]
        if not build(c):
            continue  # 在等冲突分诊
        busy.append(c)
        free -= 1
    # innovator
    pool = cards.by_status(db, "pool", "queued")
    if len(pool) < f.get("pool_min", 3) and once("pool-low", 1800):
        want_innovator(f"想法池只剩 {len(pool)} 张，补一批。")
    want = st["cur"].get("innov_want") or []
    # 积压时 innovator 也歇着：等开工的卡（排队区 + 想法池）够多了，就不再自动做全局审视，
    # 复盘攒着一小时做一次，只有总控叫的马上做（省额度，新卡写出来也只是排队、等到了多半要重写）
    waiting = len(pool)
    stop = int(f.get("innovate_pause_backlog", 10))
    calm = waiting >= stop
    if calm:
        drop = [w for w in want if "复盘" not in w and "总控" not in w]
        if drop:
            want = [w for w in want if w not in drop]
            st["cur"]["innov_want"] = want
            log("积压，跳过 innovator：", "；".join(d[:40] for d in drop))
            if once("innov-pause", 3600):
                notice("info", f"排队区和想法池还有 {waiting} 张卡没开工（上限 {stop}），innovator 暂停自动全局审视；复盘攒着一小时一次，总控叫的照常")
    forced = any("总控" in w for w in want) or (not calm and any("复盘" in w for w in want))
    mins = f.get("innovate_backlog_minutes", 60) if calm else f.get("innovate_min_minutes", 20)
    gap = time.time() - st["cur"].get("innov_last", 0) >= 60 * mins
    if want and not f.get("innovator", True):  # innovator 关了：想派的攒着，打开后一次做
        if once("innov-off", 3600):
            notice("info", f"innovator 已关（flow.json 的 innovator=false），攒着 {len(want)} 件复盘/审视等打开后做")
    elif want and not running("innovator") and (forced or gap):
        st["cur"]["innov_last"] = time.time()
        st["cur"]["innov_want"] = []
        subprocess.run([sys.executable, "-B", str(KIT / "brief.py"), str(S)], capture_output=True, timeout=300)
        extra = (f"\n现在排队区和想法池已有 {waiting} 张卡没开工，执行者忙不过来：这次以复盘为主，新卡最多 3 张，"
                 "宁可用 cards note 给已有卡补充做法，也不要再写相近的新卡。") if calm else ""
        start("innovator", "全局审视" if len(want) == 1 and "复盘" not in want[0] else "复盘 + 全局审视",
              f"全局简报在 {S / 'brief.md'}（刚生成，先读它）。这次要做的：\n- " + "\n- ".join(want) + extra)


if __name__ == "__main__":
    log(f"派工开始：{S}")
    for c in cards.load(S).values():  # 已有的卡记下现状，重启不重报
        if c.get("type") == "card":
            st["status"].setdefault(c["id"], c.get("status"))
    if "inc_init" not in st["cur"]:  # 第一次跑：挂机以前攒下的异常不再生成 bug 卡，只管新的
        st["cur"]["inc_init"] = True
        for k in (load(S / "state.json", {}).get("incidents") or {}):
            st["seen"][f"inc:{k}"] = time.time()
    for g in cards.groups(cards.load(S), "gating"):  # 上次停的时候没合成完的组：重新合成
        start_bundle(g["id"], g.get("members") or [])
        log("重启，重新合成", g["id"])
    while not (S / "dispatch" / "STOP").exists():
        try:
            control()
            reap()
            gates_done()
            bundles_done()
            group_events()
            soak_events()
            card_events()
            plan()
            pin_card_commits()
        except Exception as e:  # 一次出错不能让整条流程停
            log("出错", type(e).__name__, e)
            if once(f"err:{e}", 3600):
                notice("wake", f"派工程序出错：{type(e).__name__}: {e}")
        save()
        time.sleep(A.poll)
    log("停")
