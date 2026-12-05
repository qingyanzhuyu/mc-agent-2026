#!/usr/bin/env python3
"""卡片队列：一个想法 = 一张卡，从想法池一路走到热合入。状态只由程序推进，模型只能加卡、写复盘、排队。

  cards.py --session S --role R add '<json>'        加卡（innovator 进想法池；advisor / main 直接排队）
  cards.py --session S --role R list [状态]          一行一张
  cards.py --session S --role R show C-001
  cards.py --session S --role R note '{"id":"C-001","lesson":"..."}'     复盘、补充（innovator / advisor / main）
  cards.py --session S --role R edit '{"id":"C-001","reason":"...","change":"..."}'   改没开工或输了/丢了的卡（innovator / advisor / main；输了的改完回想法池）
  cards.py --session S --role main queue|hold|drop '{"id":"C-001","priority":1,"why":"..."}'   只有总控能调度
  cards.py --session S score <run_dir>...            看几轮的成绩（调试用）

状态：pool 想法池 → queued 排队 → building 执行者在写 → review 审核员在看 → testing 实验道 A/B → judging 审核员读日志对比判每张卡
      → merge 等热合入 → probation 观察期 → kept 留下 ｜ lost 输了 ｜ reverted 回退 ｜ held 总控扣下 ｜ dropped 丢弃
bug 卡（程序发现崩溃/卡死时生成）跳过 A/B：审核过了直接 merge。
"""
import argparse
import contextlib
import fcntl
import json
import math
import os
import random
import re
import sys
import time
from pathlib import Path

KIT = Path(__file__).resolve().parent
STATES = ("pool", "queued", "building", "review", "testing", "judging", "merge", "probation", "lurk", "kept", "lost", "reverted", "held", "dropped")
ACTIVE = ("building", "review", "testing", "judging", "merge", "probation", "lurk")  # lurk：潜伏卡，已在测试分支上等被用到（12-02）
DONE = ("kept", "lost", "reverted", "dropped")
LAYERS = ("goal", "skill", "arch", "bug")
NEED = ("title", "layer", "change", "why", "expect", "test", "files")
METRICS = ("score_t", "score", "adv", "goals", "deaths")


class Bad(Exception):
    pass


def flow():
    p = os.environ.get("AIAMC_FLOW") or KIT / "flow.json"  # AIAMC_FLOW 只给替身测试用
    return json.loads(Path(p).read_text(encoding="utf-8"))


def pick(repo, commits):
    """把一串提交摘到 repo 当前分支上（12-04 用户「减少返工」：冲突先自动试，别马上交分诊/执行者重写）。
    依次试：① 普通 cherry-pick；② 换 histogram 差分算法再摘（很多假冲突是差分对齐错位）；③ flow auto_fuzzy_pick 开着时，
    把这串提交的总改动放宽上下文（git apply -C1，再不行 -C0：被改的原行必须对得上）套上去，成了就按第一个提交的说明和作者提交成一个。
    都不行就还原、返回 (False, 报错)。成了返回 (True, 用的哪种)。之后调用方照常跑门禁，套歪了门禁会拦。"""
    import subprocess

    def run(*a, inp=None):
        return subprocess.run(["git", "-C", str(repo), *a], capture_output=True, input=inp)

    if not commits:
        return False, "没有提交"
    r = run("cherry-pick", "--empty=drop", *commits)  # 12-04：某个提交的改动测试分支已经有了（空提交）就跳过，不再整卡报冲突退回（C-1148）
    if r.returncode == 0:
        return True, "直接摘上"
    err = r.stderr.decode("utf-8", "replace").strip()
    run("cherry-pick", "--abort")
    try:
        f = flow()
    except (OSError, ValueError):
        f = {}
    if not f.get("auto_pick_retry", True):
        return False, err
    r = run("cherry-pick", "--empty=drop", "-X", "diff-algorithm=histogram", *commits)
    if r.returncode == 0:
        return True, "换差分算法后摘上"
    run("cherry-pick", "--abort")
    if f.get("auto_fuzzy_pick", True):
        diff = run("diff", "--binary", f"{commits[0]}^", commits[-1]).stdout
        for ctx in ("-C1", "-C0"):  # 上下文行被别的卡改过：只要求被删/被改的原行还对得上（-C0），位置由行号就近找
            # 12-04：-C0 下只有新增行、不删改任何原行的块没有锚点，git 只按行号硬塞，会塞错地方
            # （C-1110 的 `on_carve=None,` 被塞进 test_temp_station.py 的字典里，组 G-2499/G-2500 编译不过）。这种不套。
            if ctx == "-C0" and _has_unanchored_hunk(diff):
                continue
            if not diff or run("apply", "--check", ctx, "--recount", inp=diff).returncode:
                continue
            if run("apply", "--index", ctx, "--recount", inp=diff).returncode == 0 and not _broken_python(repo, run):
                msg = run("log", "-1", "--format=%B", commits[0]).stdout
                who = run("log", "-1", "--format=%an <%ae>", commits[0]).stdout.decode("utf-8", "replace").strip()
                if run("commit", "-q", "--no-verify", f"--author={who}", "-F", "-", inp=msg).returncode == 0:
                    return True, f"放宽上下文（{ctx}）后套上"
            run("reset", "-q", "--hard", "HEAD")
    return False, err


def _has_unanchored_hunk(diff):
    """diff 里有没有「只加行、不删改原行」的块（-C0 时这种块没有锚点）。"""
    plus = minus = False
    for line in diff.splitlines():
        if line.startswith(b"@@"):
            if plus and not minus:
                return True
            plus = minus = False
        elif line.startswith(b"+") and not line.startswith(b"+++"):
            plus = True
        elif line.startswith(b"-") and not line.startswith(b"---"):
            minus = True
    return plus and not minus


def _broken_python(repo, run):
    """放宽套上之后，暂存区里改到的 .py 有没有编译不过的（套错位置最常见的后果）。"""
    import ast
    for name in run("diff", "--cached", "--name-only", "--diff-filter=AM").stdout.decode("utf-8", "replace").split():
        if not name.endswith(".py"):
            continue
        try:
            ast.parse((Path(repo) / name).read_bytes(), filename=name)
        except (SyntaxError, ValueError, OSError):
            return True
    return False


# ---------- 存储：追加式 JSONL，同编号的记录按顺序合并 ----------
@contextlib.contextmanager
def locked(sess):
    f = open(Path(sess) / "cards.lock", "a")
    try:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield
    finally:
        f.close()


def load(sess):
    db, p = {}, Path(sess) / "cards.jsonl"
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
            except ValueError:
                continue
            c = db.setdefault(r["id"], {})
            hist = c.get("log", [])
            if r.get("status") and r.get("status") != c.get("status"):
                hist = hist + [f"{r.get('at', '')[5:16]} {r.get('by', '')}: {c.get('status', '-')}→{r['status']} {str(r.get('reason') or '')[:80]}".strip()]
            c.update(r)
            c["log"] = hist[-30:]
    return db


def put(sess, rec, by="程序"):
    """写一条补丁。调用方自己负责拿锁（lock=True 时这里拿）。"""
    rec = {**rec, "by": by, "at": time.strftime("%F %T")}
    with open(Path(sess) / "cards.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return rec


def update(sess, cid, by="程序", **kw):
    with locked(sess):
        if cid not in load(sess):
            raise Bad(f"没有 {cid}")
        return put(sess, {"id": cid, **kw}, by)


def new_id(db, prefix="C"):
    n = max([int(k[2:]) for k in db if re.fullmatch(rf"{prefix}-\d+", k)] or [0])
    return f"{prefix}-{n + 1:03d}"


def by_status(db, *st):
    return sorted((c for c in db.values() if c.get("type") == "card" and c.get("status") in st), key=lambda c: (c.get("priority", 50), c["id"]))


# ---------- 组：几张卡合成一个版本一起做 A/B ----------
# 组记录 type=group：members 成员卡号、base 基线、sha 合成后的提交、status gating/testing/merge/probation/kept/lost/reverted/split/dropped。
# 成员卡在组里时带 group=G-xxx，自身仍是 testing，不单独上实验道；组的结局（合入、观察、留下、回退）会同步到成员。
def groups(db, *st):
    return sorted((g for g in db.values() if g.get("type") == "group" and (not st or g.get("status") in st)), key=lambda g: (g.get("priority", 50), g["id"]))


def units(db, *st):
    """会上实验道 / 热合入的单位：不在组里的卡 + 组。"""
    one = [c for c in by_status(db, *st) if not c.get("group")]
    return sorted(one + groups(db, *st), key=lambda u: (u.get("priority", 50), u["id"]))


def first(u, db):
    """插队先测（12-02 用户要求）：卡上 ab_first 为真，或组里有这样的成员。A/B 队列排最前，卡道会让道给它。"""
    return bool(u.get("ab_first") or any((db.get(m) or {}).get("ab_first") for m in u.get("members") or []))


def waited_since(u, db):
    """进 A/B 队列的时间：单卡是 test_since，组取成员里最早的（重新合成也不变）。"""
    if u.get("type") == "group":
        return u.get("ab_since") or min(((db.get(m) or {}).get("test_since") or "~" for m in u.get("members") or []), default="~")
    return u.get("test_since") or "~"


def has_runs(u, state):
    r = (state.get("exp_runs") or {}).get(u["id"]) or {}
    on_lane = {v.get("exp") for v in (state.get("lanes") or {}).values()} | {v.get("id") for v in (state.get("seg_unit") or {}).values()}  # 分段模式：段与段之间也占着道
    return u["id"] in on_lane or bool(r.get("sha") == u.get("sha") and r.get("card"))


def ab_queue(db, state, f=None):
    """实验道排队：先进 A/B 的先测，优先级只在同时进来的之间排次序。
    不排：还在等拼组的单卡（没标 solo、没开跑过）；基线不是测试分支最新版、还没开跑、等着换版本重新合成的组。
    own_base（派工判定版本不太旧、就在自己的版本上测）的组和单卡，基线不是最新版也排。"""
    f = f or flow()
    grouping = int(f.get("group_min", 2)) >= 2 and int(f.get("group_size", 4)) >= 2
    tip = state.get("hot_tip")
    out = []
    for u in units(db, "testing"):
        if has_runs(u, state):
            out.append(u)
        elif u.get("type") == "group":
            if not tip or u.get("base") == tip or u.get("own_base"):
                out.append(u)
        elif (u.get("solo") or not grouping) and (not tip or u.get("base") == tip or u.get("rebase_failed") or u.get("own_base")):  # 单卡也要先换到最新版
            out.append(u)
    return sorted(out, key=lambda u: (not first(u, db), waited_since(u, db), u.get("priority", 50), u["id"]))


def files_of(c):
    f = c.get("files") or []
    return [f] if isinstance(f, str) else list(f)


def is_test(p):
    return any(part in ("tests", "test") for part in p.strip("/").split("/")[:-1]) or p.strip("/").split("/")[-1] in ("tests", "test")


def overlap(a, b, shared=()):
    """两张卡声明要改的文件有没有重叠（目录前缀也算）。没声明的（程序生成的 bug 卡）不挡，真冲突时热合入会让它重做。
    测试目录例外（12-02）：几乎每张卡都写"code/tests/"，按目录前缀算会让一张卡挡住全部执行者；测试大多是新文件，
    所以写成测试目录的不算，测试文件只在两张卡写了同一个文件时才算重叠。"""
    fa, fb = files_of(a), files_of(b)
    if shared:  # 12-02：几个大文件几乎每张卡都改，执行者写的时候不互相挡（不同函数 git 能自动合；真撞上了合入时在最新版上重写）
        # 12-03 用户嫌执行者开不满：写卡时测试文件也不互挡（多是各加各的用例，撞上了合入时对齐）
        fa = [x for x in fa if not any(x.rstrip("/").endswith(s) for s in shared) and not is_test(x)]
        fb = [x for x in fb if not any(x.rstrip("/").endswith(s) for s in shared) and not is_test(x)]
    if not fa or not fb:
        return False

    def hit(x, y):
        if is_test(x) or is_test(y):
            return x.rstrip("/") == y.rstrip("/") and "." in x.rsplit("/", 1)[-1]  # 同一个测试文件才算；目录不算
        return x == y or x.startswith(y.rstrip("/") + "/") or y.startswith(x.rstrip("/") + "/")
    return any(hit(x, y) for x in fa for y in fb)


# ---------- 模型能做的操作 ----------
def add(sess, role, arg):
    miss = [k for k in NEED if not arg.get(k) and not (k == "files" and role == "程序")]
    if miss:
        raise Bad(f"缺字段 {miss}；必填 {list(NEED)}，可选 today、priority、metric")
    if arg["layer"] not in LAYERS:
        raise Bad(f"layer 只能是 {LAYERS}")
    if arg.get("metric") and arg["metric"] not in METRICS:
        raise Bad(f"metric 只能是 {METRICS}")
    src = {"innovator": "innovator", "judge": "judge", "advisor": "user", "main": "user", "程序": "bug"}.get(role)
    if not src:
        raise Bad(f"{role} 不能加卡")
    with locked(sess):
        db = load(sess)
        same = [c for c in db.values() if c.get("type") == "card" and c.get("title", "").strip() == arg["title"].strip() and c.get("status") not in DONE]
        if same:
            raise Bad(f"已有同名卡 {same[0]['id']}（{same[0]['status']}）")
        cid = new_id(db)
        keep = {k: arg[k] for k in (*NEED, "today", "metric", "detail") if arg.get(k)}
        judge_bug = src == "judge" and arg["layer"] == "bug"  # 12-02 用户：直接合入的卡出了问题，判卡员写的 bug 卡直接排队、排最前
        status = "pool" if src in ("innovator", "judge") and not judge_bug else "queued"
        prio = int(arg.get("priority", 0 if src == "user" or judge_bug else 1 if src == "bug" else 20 if src == "judge" else 50))
        put(sess, {"id": cid, "type": "card", "kind": "bug" if arg["layer"] == "bug" else "idea", "source": src, **keep,
                   "files": files_of(arg), "priority": prio, "status": status, "attempts": 0, "reason": f"{src} 提出",
                   **({"ab_first": True} if judge_bug else {})}, role)
    return f"已加 {cid}（{status}，优先级 {prio}）"


def note(sess, role, arg):
    if role not in ("innovator", "advisor", "main", "reviewer", "judge"):
        raise Bad(f"{role} 不能写复盘")
    if not arg.get("id") or not arg.get("lesson"):
        raise Bad("要 id 和 lesson")
    with locked(sess):
        db = load(sess)
        c = db.get(arg["id"])
        if not c:
            raise Bad(f"没有 {arg['id']}")
        put(sess, {"id": arg["id"], "lessons": (c.get("lessons") or []) + [f"{role}: {str(arg['lesson'])[:1500]}"]}, role)
    return "已记"


EDIT_FIELDS = (*NEED, "today", "metric", "detail")
EDIT_OK = ("pool", "queued", "held", "lost", "dropped")


def edit(sess, role, arg):
    """改一张还没开工、或者输了/丢了的卡的内容（12-02 用户要求：innovator 复盘时直接把旧卡改对，不用另开一张重复的）。
    旧内容存进 versions；输了/丢了的改完回想法池、重写次数清零（排不排队仍由总控定）；
    正在写/测/判、已合入的不能改；innovator 不能改用户、参谋、总控提的卡。"""
    if role not in ("innovator", "advisor", "main"):
        raise Bad(f"{role} 不能改卡")
    cid, why = arg.get("id", ""), str(arg.get("reason") or "").strip()[:300]
    new = {k: arg[k] for k in EDIT_FIELDS if k in arg}
    if not cid or not new or not why:
        raise Bad(f"要 id、reason（为什么改）和至少一个要改的字段 {list(EDIT_FIELDS)}")
    if any(not new[k] for k in NEED if k in new):
        raise Bad("必填字段不能改成空的")
    if "layer" in new and new["layer"] not in LAYERS:
        raise Bad(f"layer 只能是 {LAYERS}")
    if new.get("metric") and new["metric"] not in METRICS:
        raise Bad(f"metric 只能是 {METRICS}")
    if "files" in new:
        new["files"] = files_of(new)
    with locked(sess):
        db = load(sess)
        c = db.get(cid)
        if not c or c.get("type") != "card":
            raise Bad(f"没有 {cid}")
        if c.get("status") not in EDIT_OK or c.get("group"):
            raise Bad(f"{cid} 正在 {c.get('status')}{'（在组 ' + c['group'] + ' 里）' if c.get('group') else ''}，只能改 {'/'.join(EDIT_OK)} 且不在组里的卡")
        if role == "innovator" and c.get("source") == "user":
            raise Bad(f"{cid} 是用户/参谋/总控提的卡，innovator 不能改；有意见用 note 写上")
        if "title" in new:
            same = [x for x in db.values() if x.get("type") == "card" and x["id"] != cid and x.get("title", "").strip() == new["title"].strip() and x.get("status") not in DONE]
            if same:
                raise Bad(f"已有同名卡 {same[0]['id']}（{same[0]['status']}）")
        old = {k: c.get(k) for k in new}
        rec = {"id": cid, **new, "versions": ((c.get("versions") or []) + [{"at": time.strftime("%F %T"), "by": role, "reason": why, "old": old}])[-5:],
               "edited": (c.get("edited") or 0) + 1, "keep_redo": False, "lurk_redo": False, "port_redo": False, "redo": False}
        if c["status"] in ("lost", "dropped"):
            rec.update(status="pool", attempts=0, reason=f"{role} 改过内容再给一次机会：{why}")
        put(sess, rec, role)
    back = "，回到想法池" if c["status"] in ("lost", "dropped") else ""
    return f"{cid} 已改 {'、'.join(new)}（第 {rec['edited']} 次改{back}）"


def schedule(sess, role, op, arg):
    if role != "main":
        raise Bad("排队、扣下、丢弃只有总控能做")
    cid = arg.get("id", "")
    with locked(sess):
        db = load(sess)
        c = db.get(cid)
        if not c or c.get("type") != "card":
            raise Bad(f"没有 {cid}")
        why = str(arg.get("why") or "")[:300]
        if op == "queue":
            if c["status"] not in ("pool", "queued", "held", "lost", "dropped"):
                raise Bad(f"{cid} 正在 {c['status']}，不能重排")
            rec = {"status": "queued", "priority": int(arg.get("priority", c.get("priority", 50))), "reason": why or "总控排队"}
            if c["status"] in ("lost", "dropped"):
                rec["attempts"] = 0  # 重新给一次机会
            put(sess, {"id": cid, **rec}, role)
        elif op == "hold":
            if c["status"] not in ("pool", "queued"):
                raise Bad(f"{cid} 正在 {c['status']}，只能扣下还没开工的卡；要停正在做的用 drop")
            put(sess, {"id": cid, "status": "held", "reason": why or "总控扣下"}, role)
        elif op == "drop":
            if c["status"] in ("merge", "probation", "kept"):
                raise Bad(f"{cid} 已经在合入或已合入，要回退请用户 /decline")
            put(sess, {"id": cid, "status": "dropped", "reason": why or "总控丢弃"}, role)
    return f"{cid} → {op}"


def line(c):
    r = c.get("result") or {}
    tail = f" ｜ {r.get('metric')} {r.get('base', 0):.1f}→{r.get('card', 0):.1f} p={r.get('p', 1):.2f}" if r else ""
    if c.get("type") == "group":
        return f"{c['id']} [组 {c.get('status')}] p{c.get('priority')} 成员 {' '.join(c.get('members') or [])}{tail}"
    grp = f" 〔组 {c['group']}〕" if c.get("group") else ""
    return f"{c['id']} [{c.get('status')}]{grp} p{c.get('priority')} {c.get('layer')} {c.get('source')} 写{c.get('attempts', 0)}次 · {c.get('title', '')[:70]}{tail}"


def show(c):
    keep = {k: v for k, v in c.items() if k not in ("by", "at")}
    return json.dumps(keep, ensure_ascii=False, indent=1)


# ---------- 成绩：每轮从日志算 ----------
_TABLE = None


def points():
    """计分表：advancement → 分值（— 记 0）。来自工作区的 rules-v2-draft.md。"""
    global _TABLE
    if _TABLE is None:
        _TABLE = {}
        p = Path(os.environ.get("AIAMC_RULES") or KIT.parent / "rules-v2-draft.md")
        if p.exists():
            for m in re.finditer(r"^\|\s*`(minecraft:[\w/]+)`\s*\|([^|]*)\|\s*(\d+)\s*\|\s*([\d—-]+)\s*\|([^|]*)\|", p.read_text(encoding="utf-8"), re.M):
                _TABLE[m[1]] = {"name": m[2].strip(), "diff": int(m[3]), "pts": int(m[4]) if m[4].isdigit() else 0, "cond": m[5].strip()}
    return _TABLE


def rows(p):
    try:
        with open(p, encoding="utf-8", errors="replace") as f:
            for x in f:
                try:
                    yield json.loads(x)
                except ValueError:
                    pass
    except OSError:
        return


def run_score(d, seconds=900, win=None):
    """一轮的成绩：score 终局分，score_t 按拿到的早晚加权的分（早拿分更值），adv 计分项数，goals，deaths，got 拿到的 id。
    win=(a, b)：只看开局后第 a~b 秒这一截（分段模式拿以前的整轮当基线时截前 30 分钟或后 30 分钟），a 之前拿的算 pre。"""
    d = Path(d)
    t0 = None
    got = {}
    for x in rows(d / "http_tape.jsonl"):
        t0 = x.get("t") if t0 is None else t0
        if x.get("path") == "advancements" and x.get("ok"):
            for a in (x.get("result") or {}).get("advancements") or []:
                if a.get("status") == "completed" and a.get("id"):
                    got[a["id"]] = (a.get("completed_at") or 0) / 1000
    a0, b0 = win or (0.0, None)
    if win and t0:
        got = {k: v for k, v in got.items() if not v or v <= t0 + b0}
    first = last = {}
    for r in rows(d / "progress_curve.jsonl"):
        el = r.get("elapsed_s") or 0
        if win and el > b0:
            break
        if win and el <= a0:
            first = r
        last = r
    start = (t0 or 0) + a0
    T = float(b0 - a0) if win else max(float(seconds), float(last.get("elapsed_s") or 0), 1.0)
    tab = points()
    score = score_t = pre = gain_t = 0.0
    for aid, ca in got.items():
        p = tab.get(aid, {}).get("pts", 0)
        score += p
        frac = 1.0 if not t0 or not ca else min(1.0, max(0.0, (start + T - ca) / T))
        score_t += p * frac
        if t0 and ca and ca < start - 5:  # 这一轮（这一截）开始前就拿到的（分段续跑时上一段拿的）
            pre += p
        else:
            gain_t += p * frac
    if not got and last:  # 没抓到 advancements 时退回 bot 自己报的分
        score = score_t = gain_t = float(last.get("server_score_v2") or 0)
    # pre：开局时这个号已有的分（分段模式里当"阶段"用）；gain / gain_t：这一轮新拿的分（及按早晚加权）
    return {"score": score, "score_t": round(score_t, 2), "adv": len([a for a in got if tab.get(a, {}).get("pts", 0) > 0]),
            "goals": len(last.get("goals_reached") or []), "deaths": float(last.get("deaths") or 0) - float(first.get("deaths") or 0), "got": sorted(got),
            "pre": pre, "gain": score - pre, "gain_t": round(gain_t, 2), "got_new": sorted(a for a, ca in got.items() if not (t0 and ca and ca < start - 5))}


def perm(base, card, sign=1, n=4000):
    """整轮打乱标签的置换检验，返回 (基线均值, 卡均值, 单侧 p)。sign=1 越大越好。"""
    if not base or not card:
        return 0.0, 0.0, 1.0
    mb, mc = sum(base) / len(base), sum(card) / len(card)
    allv, rng, hit = base + card, random.Random(0), 0
    for _ in range(n):
        rng.shuffle(allv)
        a, b = allv[:len(base)], allv[len(base):]
        hit += sign * (sum(b) / len(b) - sum(a) / len(a)) >= sign * (mc - mb) - 1e-9
    return mb, mc, (hit + 1) / (n + 1)


def decide(card, base_runs, card_runs, f=None, seconds=900):
    """A/B 判输赢。主指标显著变好（p < win_p）且护栏没显著变差 = win；同方向但 p 在 win_p~0.3 = more（加跑一次）；其余 lost。"""
    f = f or flow()
    B = [run_score(d, seconds) for d in base_runs]
    C = [run_score(d, seconds) for d in card_runs]
    m = card.get("metric") or (card.get("review") or {}).get("metric") or "score_t"
    sign = -1 if m == "deaths" else 1
    b, c, p = perm([x[m] for x in B], [x[m] for x in C], sign)
    guards = {}
    for g, s in (("score", 1), ("deaths", -1)):
        if g == m:
            continue
        gb, gc, gp = perm([x[g] for x in C], [x[g] for x in B], s)  # 反过来：检验基线是不是显著更好
        guards[g] = {"base": gb, "card": gc, "p_worse": round(gp, 3)}
    worse = [g for g, v in guards.items() if v["p_worse"] < 0.1]
    if p < f.get("win_p", 0.1) and not worse:
        out = "win"
    elif sign * (c - b) > 0 and p < 0.3 and not card.get("extended"):
        out = "more"
    else:
        out = "lost"
    gained = sorted(set().union(*[x["got"] for x in C]) - set().union(*[x["got"] for x in B])) if B and C else []
    return {"outcome": out, "metric": m, "base": round(b, 2), "card": round(c, 2), "p": round(p, 3), "n": [len(B), len(C)], "guards": guards,
            "worse": worse, "new_adv": gained[:20], "base_runs": [str(x) for x in base_runs], "card_runs": [str(x) for x in card_runs]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", required=True)
    ap.add_argument("--role", default=os.environ.get("AIAMC_ROLE", ""))
    ap.add_argument("op")
    ap.add_argument("rest", nargs="*")
    a = ap.parse_args()
    S = Path(a.session).resolve()
    arg = {}
    if a.rest and a.op in ("add", "note", "edit", "queue", "hold", "drop"):
        try:
            arg = json.loads(a.rest[0])
        except ValueError:
            print("参数要是 JSON 字符串")
            return 2
    try:
        if a.op == "add":
            print(add(S, a.role, arg))
        elif a.op == "note":
            print(note(S, a.role, arg))
        elif a.op == "edit":
            print(edit(S, a.role, arg))
        elif a.op in ("queue", "hold", "drop"):
            print(schedule(S, a.role, a.op, arg))
        elif a.op == "list":
            db = load(S)
            want = set(a.rest) if a.rest else set(STATES)
            cs = by_status(db, *[s for s in STATES if s in want])
            gs = [g for g in groups(db) if g.get("status") in want | {"gating"} and (a.rest or g.get("status") not in ("split", "dropped"))]
            print("\n".join(line(c) for c in cs + gs) or "（没有）")
        elif a.op == "show":
            c = load(S).get(a.rest[0] if a.rest else "")
            print(show(c) if c else "没有这张卡")
        elif a.op == "score":
            for d in a.rest:
                print(d, json.dumps(run_score(d), ensure_ascii=False))
        else:
            print(f"不认识 {a.op}")
            return 2
    except Bad as e:
        print(f"拒绝：{e}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
