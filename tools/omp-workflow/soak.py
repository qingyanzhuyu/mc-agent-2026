#!/usr/bin/env python3
"""常驻挂机：永不为实验停下。所有测试都在这里完成。

  soak.py <会话目录> [--branch feat/x --base-ref main] [--lanes 3] [--seconds 1200]

- 0 号道（主线道）一直跑测试分支最新的热合入版本，轮与轮之间自动切换。
- 其余道（实验道）跑状态为 testing 的卡：卡的版本和它的基线版本轮流跑，基线也可以用同时段、同版本的主线轮。
  没有要测的卡就也跑主线，多攒数据。
- 轮间自动：并入日志库 → 卡跑满自动判输赢（cards.decide）→ 赢了或 bug 卡审过了自动热合入 → 观察期 → 变差或崩溃自动 revert。
- 一次只热合入一张卡，观察期过了才合下一张，变差时才知道是谁造成的。
停止：touch <会话目录>/STOP（各道跑完当前轮退出）。只连本机网关。
"""
import argparse
import collections
import json
import os
import random
import re
import shlex
import signal
import sqlite3
import subprocess
import sys
import threading
import time
from pathlib import Path
import urllib.error
import urllib.request
from urllib.parse import urlsplit

import abdiff
import cards
import gamelog

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("session")
ap.add_argument("--branch", default="")
ap.add_argument("--base-ref", default="main")
ap.add_argument("--lanes", type=int, default=0, help="总道数，默认 flow.json 的 main_lanes（主线道，默认 1）+ exp_lanes")
ap.add_argument("--seconds", type=int, default=3600, help="每轮多少秒；1200 = 一个游戏日，3600 = 三个游戏日（中期打法能被走到）")
ap.add_argument("--args", default="--mode campaign --strategy rule --min-verified offline --include-draft --no-stop-on-goal")
ap.add_argument("--prep", default="", help="每轮 bot 上线后执行一次的命令，可用 {user} {x}（x=道号*400）")
ap.add_argument("--prep-delay", type=float, default=20)
ap.add_argument("--base-url", default="http://127.0.0.1:8787/api/v1")
ap.add_argument("--user-prefix", default="hs")
ap.add_argument("--runner", default="", help="跑游戏用的 python，默认 uv run --project <仓库> python")
ap.add_argument("--gate", default="", help="热合入后的门禁命令（cwd=工作区/code），默认 compileall + 全量单测")
ap.add_argument("--probation", type=int, default=0, help="热合入后观察多少个主线有效轮，默认 flow.json 的 probation")
ap.add_argument("--grace", type=float, default=120)
A = ap.parse_args()
# 12-04 用户「服务器上限 20，加 4 实验道 2 主线」：前 main_lanes 条道（0..main_lanes-1）都是主线道，其余是实验道
MAIN = max(1, int(cards.flow().get("main_lanes", 1)))
A.lanes = A.lanes or MAIN + int(cards.flow().get("exp_lanes", 2))
A.probation = A.probation or int(cards.flow().get("probation", 4))
SEG = int(cards.flow().get("segment_seconds", 0) or 0)  # 分段模式（12-01 用户要求）：每条道一个号连续跑，每段这么多秒，段与段之间换代码版本接着跑
if SEG:
    A.seconds = SEG
STRAT = "llm" if cards.flow().get("bot_llm") else "rule"  # bot 的战略层：llm = 用官方 AIA 代理的 qwen 选目标（仍连自建服）；rule = 规则选目标
if STRAT == "llm" and "--llm" not in shlex.split(A.args):
    A.args = (A.args.replace("--strategy rule", "") + " --llm").strip()
if urlsplit(A.base_url).hostname not in ("127.0.0.1", "localhost", "::1"):
    sys.exit("拒绝：只连本机网关")
if {"--live", "--user", "--run-dir", "--max-seconds"} & set(shlex.split(A.args)):
    sys.exit("拒绝：--args 不能带 --live / --user / --run-dir / --max-seconds")

S = Path(A.session).resolve()
WS = S / "worktrees" / "fixer"
MAIN_DB, EXP_DB, STATE = S / "game.sqlite", S / "exp.sqlite", S / "state.json"
L = threading.RLock()
poke = threading.Event()
CHILD = {}


def git(cwd, *a, check=True):
    r = subprocess.run(["git", "-C", str(cwd), *a], capture_output=True, encoding="utf-8")
    if check and r.returncode:
        raise RuntimeError(f"git {' '.join(a)}: {r.stderr.strip()[:200]}")
    return r.stdout.strip()


if not WS.exists():
    if not A.branch or A.branch in ("main", "master"):
        sys.exit("新会话要给 --branch（不能是 main）")
    WS.parent.mkdir(parents=True, exist_ok=True)
    git(Path.cwd(), "worktree", "add", "-b", A.branch, str(WS), A.base_ref)
for d in ("lanes", "main", "exp", "variants"):
    (S / d).mkdir(exist_ok=True)
REPO = Path(git(WS, "rev-parse", "--path-format=absolute", "--git-common-dir")).parent
RUNNER = shlex.split(A.runner) or ["uv", "run", "--project", str(REPO), "python"]
st = {"episodes": [], "incidents": {}, "hot": [], "env_down": 0, "exp_runs": {}}
if STATE.exists():
    st.update(json.loads(STATE.read_text(encoding="utf-8")))
st["hot_tip"] = git(WS, "rev-parse", "HEAD")
st["pid"] = os.getpid()
st["seconds"] = A.seconds
st["strategy"] = STRAT
st["seg"] = SEG
st.setdefault("exp_runs", {})
st["lanes"] = {k: v for k, v in (st.get("lanes") or {}).items() if int(k) < A.lanes}  # 道数改少了，旧道的记录不留
for _r in st["exp_runs"].values():  # 旧版把基线轮记在各卡名下，挪进按版本共用的基线池
    for _d in _r.pop("base", None) or []:
        if _r.get("seconds", 900) == A.seconds and _r.get("base_sha"):
            _pool = st.setdefault("base_runs", {}).setdefault(f"{_r['base_sha']}:{A.seconds}", [])
            if _d not in _pool:
                _pool.append(_d)


def save():
    tmp = STATE.with_suffix(".tmp")
    tmp.write_text(json.dumps(st, ensure_ascii=False), encoding="utf-8")
    tmp.replace(STATE)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


FOLLOW = ("merge", "probation", "kept", "reverted")  # 组的这些结局同步到每张成员卡


def note(cid, **kw):
    """往卡或组上写一笔（旧版留下的 V-xxx 也照写，不报错）。组走到合入/观察/留下/回退时，成员卡跟着走；
    组的热合入失败要重做时（status=queued），组解散，成员卡各自退回重做。"""
    with cards.locked(S):
        g = cards.load(S).get(cid) or {}
        if g.get("type") == "group" and kw.get("status") == "queued":
            cards.put(S, {"id": cid, "status": "dropped", "reason": kw.get("reason", "")}, "挂机")
            for m in g.get("members") or []:
                cards.put(S, {"id": m, **kw, "group": None, "reason": f"随组 {cid} 解散：{kw.get('reason', '')}"[:400]}, "挂机")
            return
        cards.put(S, {"id": cid, **kw}, "挂机")
        if g.get("type") == "group" and kw.get("status") in FOLLOW:
            for m in g.get("members") or []:
                cards.put(S, {"id": m, "status": kw["status"], "result": kw.get("result") or g.get("result"), "reason": f"随组 {cid}：{kw.get('reason', '')}"[:400],
                              **({"merged": kw["merged"]} if kw.get("merged") else {})}, "挂机")


def wire(wt):
    src, dst = REPO / "code/mcagent/.env", wt / "code/mcagent/.env"
    if src.exists() and not dst.exists() and not dst.is_symlink():
        dst.symlink_to(src)


# ---------- 分段模式：一条道一个号连续跑，每段换一次代码版本 ----------
def fget(k, d):
    return cards.flow().get(k, d)


def keep_gen(g):
    """高分号（到过 flow seg_keep_score 分，默认 40）：死满次数不换号，累计时长放宽到 seg_keep_hours（默认 24）才换。"""
    best = max([float(g.get("best") or 0)] + [float(e.get("pre") or 0) + float(e.get("gain") or 0) for e in st.get("episodes") or [] if e.get("user") == g.get("user")])
    g["best"] = best
    return best >= float(fget("seg_keep_score", 40)) and g.get("played", 0) < 3600 * float(fget("seg_keep_hours", 24))


def gen_hours(g):
    return float(fget("seg_keep_hours", 24)) if g and keep_gen(g) else float(fget("seg_gen_hours", 8))


def gen_of(lane):
    """这条道现在用的号。死满 seg_reset_deaths 次或累计打满 seg_gen_hours 小时，换新号从头开。"""
    g = st.setdefault("gens", {}).get(str(lane))
    try:  # 12-02：服务器换了地图生成（补全群系等）时，flow.json 写 seg_regen_before，这之前开的号下一段一律换新号
        regen = time.mktime(time.strptime(str(fget("seg_regen_before", "")), "%Y-%m-%d %H:%M:%S"))
    except ValueError:
        regen = 0.0
    if g and g.get("since", 0) < regen:
        log(f"道{lane} 换新号从头开：{g['user']} 在 {fget('seg_regen_before', '')} 之前开的（服务器地图换了），打了 {g.get('played', 0) / 3600:.1f}h、{g.get('n', 0)} 段")
        g = None
    if g and g.get("zero_out"):
        log(f"道{lane} 换新号从头开：{g['user']} {g['zero_out']}")
        g = None
    if g and keep_gen(g):  # 12-03 用户「那些分比较高的号别丢了，很珍贵」：高分号死多少次都不换，时长放到 seg_keep_hours
        if g.get("deaths", 0) >= int(fget("seg_reset_deaths", 3)) and not g.get("kept_note"):
            g["kept_note"] = True
            log(f"道{lane} {g['user']} 已到 {g.get('best', 0):.0f} 分，死了 {g.get('deaths', 0)} 次也不换号")
    elif g and (g.get("deaths", 0) >= int(fget("seg_reset_deaths", 3)) or g.get("played", 0) >= 3600 * float(fget("seg_gen_hours", 8))):
        log(f"道{lane} 换新号从头开：{g['user']} 死了 {g.get('deaths', 0)} 次、打了 {g.get('played', 0) / 3600:.1f}h、{g.get('n', 0)} 段")
        g = None
    if not g:
        user = f"{A.user_prefix}{lane}_{int(time.time()) % 100000}"
        g = st["gens"][str(lane)] = {"user": user, "since": time.time(), "played": 0.0, "deaths": 0, "n": 0, "polluted": False, "last_end": 0.0,
                                     "memo": str(S / "lanes" / f"memo-{user}.json")}
    return g


MARK = {}


def marked(u):
    """这个版本里打了命中标记（card_hit("C-xxx", ...)）的卡号。"""
    key = (u.get("base"), u.get("sha"))
    if key not in MARK:
        diff = git(WS, "diff", u["base"], u["sha"], check=False) if u.get("base") and u.get("sha") else ""
        MARK[key] = sorted(set(re.findall(r"card_hit\(\s*[\"'](C-\d+)", diff)))
    return MARK[key]


def zero_trial(lane):
    """12-03 用户「卡写完直接放到这几个零分号上试」：修开局的加急卡（zero_fix + direct）合入后，卡上 zero_users 列的号
    所在的道改跑主线（主线里带着这张卡），直到这个号拿到分、或跑满 flow seg_zero_trial 段（默认 3）。返回卡号或 None。"""
    me = ((st.get("gens") or {}).get(str(lane)) or {}).get("user", "")
    if not me:
        return None
    tr = st.setdefault("zero_trial", {})
    if (tr.get(me) or {}).get("done"):
        return None
    for c in cards.load(S).values():
        if c.get("type") == "card" and c.get("zero_fix") and c.get("direct") and c.get("status") in ("probation", "kept") and me in (c.get("zero_users") or []):
            rec = tr.setdefault(me, {"card": c["id"], "segs": 0, "since": time.time()})
            if rec["segs"] >= int(fget("seg_zero_trial", 3)):
                rec["done"] = True
                log(f"道{lane} {me} 试 {c['id']} 跑满 {rec['segs']} 段还没拿到分，照常跑")
                return None
            return c["id"]
    return None


def acct_scene(g):
    """号的记忆里见过什么：地标种类 + 资源种类（读 memo-<号>.json）。"""
    try:
        d = json.loads(Path(g["memo"]).read_text(encoding="utf-8"))
    except (OSError, ValueError, KeyError):
        return set()
    have = {k for dim in (d.get("landmarks") or {}).values() if isinstance(dim, dict) for k, v in dim.items() if v}
    have |= {r.get("category") for r in (d.get("resources") or []) if isinstance(r, dict) and r.get("category")}
    return have


def acct_items(g):
    """号上一段结束时身上有什么（读上一段 http_tape 里最后一次 inventory / status）：{物品名: 数量, "armor_points": n}。
    12-04 05:50 查到：高分号的分是历史拿到的，十几小时里死了很多次、装备早丢了（17 个号没一个有钻石镐），
    按「拿到过 iron_tools/钻石镐」派黑曜石、试炼定向段，bot 一进服就因缺装备判止损退出。读不到返回 None（不拦）。"""
    for d in reversed(g.get("dirs") or []):
        tape = Path(d) / "http_tape.jsonl"
        if not tape.exists():
            continue
        inv = arm = None
        try:
            with tape.open(encoding="utf-8", errors="ignore") as f:
                for line in f:
                    if '"path": "inventory"' not in line and '"path": "status"' not in line:
                        continue
                    try:
                        x = json.loads(line)
                    except ValueError:
                        continue
                    r = x.get("result")
                    if not isinstance(r, dict):
                        continue
                    if x.get("path") == "inventory" and isinstance(r.get("items"), list):
                        inv = r["items"]
                    elif x.get("path") == "status" and isinstance(r.get("armor_points"), (int, float)):
                        arm = r["armor_points"]
        except OSError:
            continue
        if inv is None:
            continue
        out = collections.Counter()
        for it in inv:
            if isinstance(it, dict) and it.get("name"):
                out[it["name"]] += int(it.get("count") or 1)
        out["armor_points"] = int(arm or 0)
        return out
    return None


def gear_ok(r, inv):
    """规则 have：每一项都要满足；一项里 a|b 任一满足即可，可写 name>=n。inv 读不到就不拦。"""
    if inv is None:
        return True
    for need in r.get("have") or []:
        ok = False
        for alt in str(need).split("|"):
            name, _, n = alt.partition(">=")
            if inv.get(name.strip(), 0) >= int(n or 1):
                ok = True
                break
        if not ok:
            return False
    return True


def focus_pick(lane, g, job):
    """12-03 用户「有的号有了对应场景，指定卡去那个号测」：主线道（不含 0 道）的号记忆里见过某个稀有场景、
    又还没拿到对应目标时，这一段用 --goal 让 bot 专门去做它，好让潜伏/刚合入的卡真被用到、看能不能达成。
    规则在 flow.json seg_focus；同时最多 seg_focus_max 条道；同一个号同一条规则连着几段没拿到就歇 seg_focus_rest 段。
    定向段不当基线（polluted），下一段也不当。返回规则或 None。"""
    rules = fget("seg_focus", []) or []
    pre = set(fget("seg_focus_preempt", []) or [])  # 12-04 用户「岩浆这种主线放最前，定向去试」：这些规则 1 道和实验道也能用
    if lane == 0 or not rules or job.get("kind") != "main":
        return None
    if lane < MAIN:
        rules = [r for r in rules if isinstance(r, dict) and r.get("id") in pre]
    try:
        if "--no-stop-on-goal" not in (job["wt"] / "code/mcagent/loop/__main__.py").read_text(encoding="utf-8"):
            return None
    except OSError:
        return None
    busy = {v.get("focus") for k, v in (st.get("lanes") or {}).items() if k != str(lane) and v.get("focus")}
    if len(busy) >= int(fget("seg_focus_max", 2)):
        return None
    have, reached = acct_scene(g), set(g.get("goals") or [])
    inv = acct_items(g)
    db = cards.load(S)
    rest = g.setdefault("focus_rest", {})
    for r in rules:
        if not isinstance(r, dict) or not r.get("goal") or r["goal"] in reached or r.get("id") in busy:
            continue
        if r.get("need") and not any(k in have for k in r["need"]):  # need 为空＝不挑地方（岩浆在深层到处都有）
            continue
        if not gear_ok(r, inv):  # 身上现在得有这些（have），不看历史拿到过没有
            continue
        if any(a not in reached for a in r.get("after") or []):  # 前置目标还没拿到（例：黑曜石要先有钻石镐）
            continue
        if r.get("cards") and not any((db.get(c) or {}).get("status") in ("lurk", "kept", "probation", "merge") for c in r["cards"]):
            continue
        if rest.get(r["id"], 0) > 0:
            rest[r["id"]] -= 1
            continue
        return r
    return None


def focus_preempt(lane):
    """实验道这一段要不要让给「主线类」定向段（flow seg_focus_preempt 里的规则，如岩浆桶、黑曜石、进下界）：
    号满足规则（见过地方、前置目标已拿到、还没拿到这个目标、没在歇）且这条规则没别的道在跑、定向段没满，就返回规则 id。"""
    pre = set(fget("seg_focus_preempt", []) or [])
    g = (st.get("gens") or {}).get(str(lane)) or {}
    if lane == 0 or not pre or not g.get("user"):
        return None
    busy = {v.get("focus") for k, v in (st.get("lanes") or {}).items() if k != str(lane) and v.get("focus")}
    if len(busy) >= int(fget("seg_focus_max", 2)):
        return None
    have, reached, rest = acct_scene(g), set(g.get("goals") or []), g.get("focus_rest") or {}
    db = cards.load(S)
    for r in fget("seg_focus", []) or []:
        if not isinstance(r, dict) or r.get("id") not in pre or r.get("id") in busy or r.get("goal") in reached:
            continue
        if (r.get("need") and not any(k in have for k in r["need"])) or any(a not in reached for a in r.get("after") or []):
            continue
        if not gear_ok(r, acct_items(g)):
            continue
        if r.get("cards") and not any((db.get(c) or {}).get("status") in ("lurk", "kept", "probation", "merge") for c in r["cards"]):
            continue
        if rest.get(r["id"], 0) > 0:
            continue
        return r["id"]
    return None


def seg_pick(lane):
    """卡道这一段跑哪个单位：上一段的还在测、没到 seg_idle_max 段没命中，就接着跑；否则按 A/B 队列取下一个
    （刚放回去的先让一让）。没有可测的返回 None（这一段跑基线）。"""
    lanes = st.setdefault("seg_unit", {})
    pk = park_check(lane)
    if pk == "wait":
        return "wait"
    if pk is None and (tc := zero_trial(lane)):
        cur0 = lanes.get(str(lane))
        if cur0:
            drop_unit(lane, cur0["id"])
        log(f"道{lane} 用原来零分的号跑主线（带 {tc}），看能不能离开坏开局")
        return None
    if pk is None and (fp := focus_preempt(lane)):
        cur0 = lanes.get(str(lane))
        if cur0:
            drop_unit(lane, cur0["id"])  # 在测的单位放回 A/B 队列
        log(f"道{lane} 这一段让给主线类定向段 {fp}（号有条件、还没拿到）")
        return None
    if pk is None and (tc := low_trial(lane)):
        cur0 = lanes.get(str(lane))
        if cur0:
            drop_unit(lane, cur0["id"])
        log(f"道{lane} 低分号修好了：用原来的号跑主线（带 {tc}），看能不能涨分")
        return None
    db = cards.load(S)
    if pk:
        lanes[str(lane)] = {"id": pk["id"], "sha": pk["sha"], "idle": 0, "segs": [], "marked": marked(pk), "since": time.time()}
        return pk
    cur = lanes.get(str(lane))
    if cur:
        u = db.get(cur["id"]) or {}
        if u.get("status") == "testing" and u.get("sha") == cur["sha"] and cur.get("idle", 0) < int(fget("seg_idle_max", 4)):
            zh = set(zero_fix_ids(db)) if any(v.get("zero") for k, v in (st.get("parked") or {}).items() if k != str(lane)) else set()
            jump = [] if cards.first(u, db) else [c for c in cards.ab_queue(db, st) if cards.first(c, db) and c.get("sha") and c.get("base")
                                                   and not ({c["id"], *(c.get("members") or [])} & zh)  # 留给坏开局停着的道的，不用让
                                                   and c["id"] not in {v["id"] for k, v in lanes.items() if k != str(lane)}]
            if not jump:
                return u
            log(f"道{lane} 让道：插队先测的 {jump[0]['id']} 在等，{cur['id']} 放回 A/B 队列")
        drop_unit(lane, cur["id"])
    taken = {v["id"] for k, v in lanes.items() if k != str(lane)}
    held = {c for k, v in (st.get("parked") or {}).items() if k != str(lane) for c in v["cards"]}  # 别的道停着等这些卡修好
    if any(v.get("zero") for k, v in (st.get("parked") or {}).items() if k != str(lane)):
        held |= set(zero_fix_ids(db))  # 修开局的卡留给坏开局停着的道测
    rest = st.setdefault("seg_rest", {})
    q = [c for c in cards.ab_queue(db, st) if c["id"] not in taken and c.get("sha") and c.get("base") and not ({c["id"], *(c.get("members") or [])} & held)]
    for c in sorted(q, key=lambda c: time.time() - rest.get(c["id"], 0) < 3600):  # 一小时内放回去过的排到后面
        lanes[str(lane)] = {"id": c["id"], "sha": c["sha"], "idle": 0, "segs": [], "marked": marked(c), "since": time.time()}
        rest.pop(c["id"], None)
        return c
    return None


RARE = {"at": 0.0}


def rare_info():
    """稀有场景的依据（一小时刷新一次）：各技能在以前有效主线轮里出现的比例和完成次数；分段里开段已有分的 90 分位。"""
    if time.time() - RARE["at"] < 3600:
        return RARE
    share, done, n = {}, {}, 0
    try:
        con = sqlite3.connect(MAIN_DB)
        n = con.execute("select count(*) from runs where hours>=0.25").fetchone()[0] or 0
        for sk, k, ok in con.execute("select skill, count(distinct run), sum(outcome='completed') from skill "
                                     "where run in (select run from runs where hours>=0.25) group by skill"):
            share[sk], done[sk] = k / max(1, n), ok or 0
        con.close()
    except sqlite3.Error:
        pass
    pres = sorted(e["pre"] for e in st["episodes"] if e.get("seg") and e["valid"] and e.get("pre") is not None)
    RARE.update(at=time.time(), n=n, share=share, done=done, top=pres[int(0.9 * len(pres))] if len(pres) >= 20 else None)
    return RARE


def scene_rare(rd, hits, pre):
    """这一段命中时的场景难不难再碰到，返回原因（空 = 不稀有）：
    命中时正在跑的技能在以前的有效轮里出现不到 seg_rare_share（默认 15%）、而且累计完成不到 10 次（钻石、传送门、附魔、岩浆桶、睡床……，
    从没跑到过的下界、末地也算）；或者开段时这个号已有的分进了所有分段的前 10%（局面靠后）。"""
    info, thr = rare_info(), float(fget("seg_rare_share", 0.15))
    why = []
    if info["n"] >= 20:
        starts = [(float(e.get("elapsed_s") or 0), e.get("skill")) for e in cards.rows(Path(rd) / "timeline.jsonl") if e.get("event") == "skill_start"]
        sks = set()
        for hs in hits.values():
            for h in hs:
                last = [sk for t, sk in starts if t <= h["at"]]
                if last and last[-1]:
                    sks.add(last[-1])
        rare = sorted(sk for sk in sks if info["share"].get(sk, 0) < thr and info["done"].get(sk, 0) < 10)
        if rare:
            why.append(f"命中时在跑 {'、'.join(rare)}（以前 {info['n']} 轮里出现 {', '.join(f'{info['share'].get(sk, 0):.0%}' for sk in rare)}）")
    if info.get("top") is not None and pre is not None and pre >= info["top"] > 0:
        why.append(f"开段时已有 {pre:.0f} 分，进了所有分段的前 10%（≥{info['top']:.0f}）")
    return "；".join(why)


def park_check(lane):
    """停着等修卡的道：返回 None（没在等 / 不用再等）、"wait"（接着等）、或者修好重新进 A/B 的单位（这一段就跑它）。"""
    pk = (st.get("parked") or {}).get(str(lane))
    if not pk:
        return None
    if pk.get("low"):
        return low_wait(lane, pk)
    db = cards.load(S)
    if pk.get("zero"):  # 新地图坏开局停着的道：修开局的卡有版本了（没被别的道占着）就用这个号测它；都合入或都作废了才照常跑
        fix = set(zero_fix_ids(db))
        taken = {v["id"] for k, v in (st.get("seg_unit") or {}).items() if k != str(lane)}
        me = ((st.get("gens") or {}).get(str(lane)) or {}).get("user", "")
        live = {g.get("user") for g in (st.get("gens") or {}).values() if g}

        def fits(u):  # 12-02：修哪种坏开局的卡只上对应的号（卡上 zero_users 列号名；没写就哪个停着的号都行），免得修上岸的卡拿恶地号测
            for m in {u["id"], *(u.get("members") or [])} & fix:
                want = (db.get(m) or {}).get("zero_users") or []
                # 12-02 晚：卡上列的号都已换掉（零分号会换新号重开）时，谁都对不上，停着的道就永远等下去；这时哪个停着的号都行
                if not want or me in want or not (set(want) & live):
                    return True
            return False
        for u in cards.ab_queue(db, st):
            if u["id"] not in taken and u.get("sha") and u.get("base") and {u["id"], *(u.get("members") or [])} & fix and fits(u):
                st["parked"].pop(str(lane))
                log(f"道{lane} 修开局的 {u['id']} 有版本了，用原来坏开局的号测它")
                return u
        left = [c for c in fix if (db.get(c) or {}).get("status") not in ZERO_DONE + ZERO_DEAD
                or ((db.get(c) or {}).get("direct") and (db.get(c) or {}).get("status") == "merge")]  # 直接上线的卡等真合进主线再放
        if left:
            return "wait"
        st["parked"].pop(str(lane))
        res = "、".join(f"{c} {(db.get(c) or {}).get('status', '?')}" for c in sorted(fix))
        log(f"道{lane} 不再停：修开局的卡都有结果了（{res}），原号接着跑、照常算")
        return None
    for u in cards.ab_queue(db, st):
        ms = {u["id"], *(u.get("members") or [])}
        if any(c in ms and (db.get(c) or {}).get("sha") != pk["shas"].get(c) for c in pk["cards"]):
            st["parked"].pop(str(lane))
            log(f"道{lane} 等到 {pk['cards']} 修好（{u['id']}），带着新版本接着原来的局面跑")
            return u
    waiting = []
    for c in pk["cards"]:
        x = db.get(c) or {}
        if x.get("keep_redo") and x.get("status") in ("queued", "building", "review", "merge"):
            continue  # 12-03：判留下、只是合入冲突在对齐重写的，写完直接合入、不回来测，停着的道不用等它
        if (db.get(pk["unit"]) or {}).get("status") == "judging" or x.get("status") in ("queued", "building", "review") \
                or (x.get("status") == "testing" and x.get("sha") != pk["shas"].get(c)):
            waiting.append(c)
    mins = (time.time() - pk["since"]) / 60
    if waiting and mins < float(fget("seg_park_minutes", 90)):
        return "wait"
    st["parked"].pop(str(lane))
    log(f"道{lane} 不再等：" + (f"等了 {mins:.0f} 分钟 {waiting} 还没修好" if waiting else f"{pk['cards']} 判完不用改（{', '.join((db.get(c) or {}).get('status', '?') for c in pk['cards'])}）"))
    return None


def drop_unit(lane, uid):
    st.setdefault("seg_unit", {}).pop(str(lane), None)
    git(WS, "worktree", "remove", "--force", str(S / "variants" / f"run-{uid}"), check=False)


def fast_guard(job):
    """快速护栏（段内每 30 秒查一次）：死亡、或同一技能同一报错连续失败卡死，之前 seg_guard_window 秒内有卡命中 → 返回原因，停掉这一段交判。"""
    return guard_for(job["dir"], set(job.get("members") or []))


def guard_for(d, ms):
    """这一段里 ms 这几张卡命中之后 seg_guard_window 秒内有没有死亡或卡死；有就返回原因。"""
    d, f = Path(d), cards.flow()
    t0, deaths, run = None, [], []
    for e in cards.rows(d / "timeline.jsonl"):
        ev = e.get("event")
        if ev == "run_start":
            t0 = e.get("t")
        elif ev == "death_recovered":
            deaths.append(float(e.get("elapsed_s") or 0))
        elif ev == "skill_end":
            ok = e.get("outcome") in ("completed", "budget_stopped")
            k = (e.get("skill"), (e.get("error_msg") or "")[:80])
            if ok or (run and run[-1][0] != k):
                run = []
            if not ok:
                run.append((k, float(e.get("elapsed_s") or 0)))
    if t0 is None or not ms:
        return ""
    hits =[(h["t"] - t0, h["card"]) for h in cards.rows(d / "card_hits.jsonl") if h.get("card") in ms and h.get("t")]
    w = float(f.get("seg_guard_window", 180))
    for at in deaths:
        sus = sorted({c for ht, c in hits if at - w <= ht <= at + 5})
        if sus:
            return f"开段后 {at:.0f}s 死亡，之前 {w:.0f}s 内命中 {'、'.join(sus)}"
    if len(run) >= int(f.get("stuck_fails", 8)) and run[-1][1] - run[0][1] >= float(f.get("stuck_seconds", 90)):
        sus = sorted({c for ht, c in hits if run[0][1] - w <= ht <= run[-1][1] + 5})
        if sus:
            return f"开段后 {run[0][1]:.0f}~{run[-1][1]:.0f}s {run[-1][0][0]} 连续失败 {len(run)} 次（{run[-1][0][1][:40]}），期间命中 {'、'.join(sus)}"
    return ""


_SEA_SKILLS = ("depart_ocean_spawn", "escape_water_to_shore")


def ocean_watch(lane, job, g):
    """12-04 09:25 用户「为什么有开局在海岛的不重置」：新号（累计在线不到 seg_ocean_renew.max_played_s）这一段要盯着看是不是开局在海上。"""
    cfg = fget("seg_ocean_renew", {}) or {}
    return bool(isinstance(cfg, dict) and cfg.get("on", True) and g and lane != 0
                and float(g.get("played", 0) or 0) < float(cfg.get("max_played_s", 900)))


def ocean_start(job, g, elapsed):
    """开段 check_after_s 秒后：离岛找岸类技能累计 ≥ min_ocean_s 秒、服务器分 ≤ max_score，就判为海岛开局，返回说明。"""
    cfg = fget("seg_ocean_renew", {}) or {}
    if elapsed < float(cfg.get("check_after_s", 240)):
        return ""
    sea, start = 0.0, None
    for x in gamelog.rows(Path(job["dir"]) / "timeline.jsonl"):
        ev = x.get("event")
        if ev == "skill_start":
            start = (x.get("skill"), float(x.get("elapsed_s") or 0))
        elif ev == "skill_end" and start:
            if start[0] in _SEA_SKILLS:
                sea += float(x.get("elapsed_s") or 0) - start[1]
            start = None
    score = 0.0
    for r in gamelog.rows(Path(job["dir"]) / "progress_curve.jsonl"):
        score = float(r.get("server_score_v2") or 0)
    if sea >= float(cfg.get("min_ocean_s", 120)) and score <= float(cfg.get("max_score", 10)):
        return f"开局在海上（{elapsed:.0f}s 里离岛找岸 {sea:.0f}s、{score:.0f} 分）"
    return ""


def early_done(lane, job):
    """12-03 10:00 用户「A/B 还是有点慢」：这一段要测的卡（带命中标记的成员）都已经走到，而且最后一张走到后又跑了
    flow seg_after_hit 秒（默认 600）看后果，就提前收段交判，不必等满整段。返回说明（空 = 接着跑）。"""
    after = float(fget("seg_after_hit", 600))
    if after <= 0:
        return ""
    cur = (st.get("seg_unit") or {}).get(str(lane)) or {}
    ms = set(job.get("members") or []) & set(cur.get("marked") or [])
    if not ms:
        return ""
    first = {}
    for h in cards.rows(Path(job["dir"]) / "card_hits.jsonl"):
        if h.get("card") in ms and h.get("t"):
            first[h["card"]] = min(first.get(h["card"], h["t"]), h["t"])
    if set(first) != ms:
        return ""
    last = max(first.values())
    if time.time() - last < after:
        return ""
    return f"{'、'.join(sorted(ms))} 都已走到，最后一张走到后又跑了 {after:.0f}s"


def seg_hits(d, members):
    t0 = next((e.get("t") for e in cards.rows(Path(d) / "timeline.jsonl") if e.get("event") == "run_start"), None) or 0
    out = {m: [] for m in members}
    for h in cards.rows(Path(d) / "card_hits.jsonl"):
        if h.get("card") in out and h.get("t"):
            out[h["card"]].append({"at": round(h["t"] - t0, 1), "what": str(h.get("what", ""))[:120]})
    return out


def old_mid(e):
    """以前一小时整轮在 30 分钟时已有的分（读 progress_curve，缓存进 state）。"""
    c = st.setdefault("old_mid", {})
    if e["run_dir"] not in c:
        v = 0.0
        for r in cards.rows(Path(e["run_dir"]) / "progress_curve.jsonl"):
            if (r.get("elapsed_s") or 0) > A.seconds:
                break
            v = float(r.get("server_score_v2") or 0)
        c[e["run_dir"]] = v
    return c[e["run_dir"]]


def base_match(pre, n=3):
    """一段卡版本的同阶段基线，返回 (基线列表, 说明)。基线是目录，或 (目录, (a, b)) = 以前整轮的第 a~b 秒。
    12-01 用户要求先尽量复用以前的、不用太严。候选：
    - 分段模式下跑测试分支版本的有效段（不含污染段），阶段 = 开段时已有的分；
    - 以前一小时整轮的前 30 分钟（阶段 0 分）和后 30 分钟（阶段 = 30 分钟时已有的分）。
    取已有分相差不超过 max(10, 30%) 的，按相差大小、分段优先、越新越先挑 n 个；一个都没有就取最接近的，注明只作参考。"""
    cand = []
    for i, e in enumerate(st["episodes"]):
        if not e["valid"] or e.get("strat", "rule") != STRAT:
            continue
        if e.get("seg") and not e.get("polluted") and e.get("pre") is not None and e.get("seconds") == A.seconds:
            cand.append((abs(e["pre"] - pre), 0, -i, e["run_dir"], "分段"))
        elif not e.get("seg") and (e.get("seconds") or 0) >= 2 * A.seconds and i >= len(st["episodes"]) - 300:
            cand.append((abs(0 - pre), 1, -i, (e["run_dir"], (0, A.seconds)), "旧整轮前段"))
            cand.append((abs(old_mid(e) - pre), 1, -i, (e["run_dir"], (A.seconds, 2 * A.seconds)), "旧整轮后段"))
    cand.sort(key=lambda x: x[:3])
    near = [x for x in cand if x[0] <= max(10.0, 0.3 * pre)][:n]
    pick = near or cand[:n]
    kinds = collections.Counter(x[4] for x in pick)
    note = "、".join(f"{k} {v} 段" for k, v in kinds.items()) or "暂时没有可比的基线，只看机制"
    if pick and not near:
        note += "（开段时已有分差得多，只作参考）"
    return [x[3] for x in pick], note


ZERO_DONE = ("merge", "probation", "kept")
ZERO_DEAD = ("dropped", "lost", "reverted", "held", "split")


def zero_fix_ids(db=None):
    """修新地图坏开局的卡：flow.json seg_zero_until 里列的，加上卡上带 zero_fix 的（innovator 加急写的，派工/人工打上）。"""
    db = db if db is not None else cards.load(S)
    return sorted(set(fget("seg_zero_until", []) or []) | {c["id"] for c in db.values() if c.get("type") == "card" and c.get("zero_fix")})


def zero_void(sc, ok, unit=""):
    """12-02 用户要求：新地图（补全群系）有的号出生在海上、沙滩、恶地，周围没树，整段 0 分。修这种开局的卡
    （flow.json seg_zero_until 列的卡号）合入前，段末总分还是 0 的号退下来（下一段换新号），这一段不交判、不当基线、
    不算"没命中"；这些卡都合入（merge/probation/kept）后照常算。返回说明，空串 = 照常算。"""
    if not ok or (sc.get("score") or 0) > 0:
        return ""
    db = cards.load(S)
    wait = zero_fix_ids(db)
    if not wait:
        return ""
    u = db.get(unit) or {}
    if set(u.get("members") or [unit]) & set(wait):  # 测的就是修这种开局的卡：0 分正是要看的结果，照常算
        return ""
    pend = [c for c in wait if (db.get(c) or {}).get("status") not in ZERO_DONE + ZERO_DEAD]
    return f"整段 0 分（开局卡在没树的出生点），{'、'.join(pend)} 合入前这种段不算" if pend else ""


LOW_LIVE = ("lurk", "kept", "probation")
LOW_DEAD = ("dropped", "lost", "reverted", "held", "split")


def low_cfg():
    c = fget("seg_low_park", {}) or {}
    return c if isinstance(c, dict) and c.get("on", True) else {}


def focus_card(job):
    """12-04 用户「开始做」：定向段（号见过这个地方、专门让 bot 去做某个目标）没拿到，同一条规则累计 seg_focus_card_after 段
    （默认 2，可以是不同号）都没拿到，就开一张修复卡：加急、门禁过直接潜伏合入主线；detail 带这几段目录和中断原因。
    每条规则同一时间只有一张在路上的修复卡；那张合入后（或作废后）再失败够数才开下一张。"""
    rule, goal = job["focus"], job["focus_goal"]
    fails = [e for e in st.get("focus_log", []) if e.get("rule") == rule and not e.get("got") and e.get("ok")]
    fc = st.setdefault("focus_cards", {})
    prev = fc.get(rule) or {}
    if prev:
        c0 = cards.load(S).get(prev.get("card")) or {}
        if c0.get("status") in ("queued", "building", "review", "gating", "testing", "merge"):
            return  # 上一张还在路上
        if c0.get("status") in LOW_LIVE and not c0.get("merged"):
            return
        fails = [e for e in fails if e["at"] > prev.get("at", "")]
    if len(fails) < int(fget("seg_focus_card_after", 2)):
        return
    dirs = [e["dir"] for e in fails[-4:]]
    why = collections.Counter()
    for d in dirs:
        try:
            t = (Path(d) / "out.log").read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for m in re.finditer(r"技能中断 <([a-z_]+)[^>]*>: ([^\n]{0,80})", t):
            why[f"{m.group(1)}：{re.sub(r'-?[0-9]+(?:[.][0-9]+)?', 'N', m.group(2))}"] += 1
    top = "；".join(f"{k}（{v} 次）" for k, v in why.most_common(10))
    users = sorted({e.get("user") or "" for e in fails[-4:]})
    detail = (f"定向段：号的记忆里见过这个地方、用 --goal {goal} 让 bot 专门去做，{len(fails)} 段都没拿到（号 {', '.join(users)}）。"
              f"段目录：{'；'.join(dirs)}。这些段里最多的中断原因：{top or '（无）'}。号的记忆在 lanes/memo-<号>.json（landmarks/resources）。"
              f"正式赛新地图（12-05）一定有这个地方，这一项要在 8 小时里能拿到。请读这几段 out.log / timeline.jsonl 和 exp.sqlite（skill 表按 run=段目录查），"
              f"沿 {goal} 的前置和技能链查清卡在哪一步（找不到、走不过去、站位/安全判断太严、缺材料、动作失败），修掉根因；"
              f"先用 cards.py list 查有没有在写/已合入的同类卡，已有的只补没覆盖的那处。")
    try:
        out = cards.add(S, "程序", {"title": f"【定向段没拿到·{goal}】见过这个地方的号专门去做 {len(fails)} 次都没成：查清卡在哪步并修掉",
                                    "layer": "goal", "change": "按 detail 查清原因后修（只修根因，打 card_hit 命中标记）",
                                    "why": f"12-04 用户「末地和特殊群系没验证的要补齐」：定向段 {rule}/{goal} 连续没拿到",
                                    "expect": f"见过这个地方的号能拿到 {goal}", "test": "门禁（全量单测）+ 补针对这个卡点的单测",
                                    "files": [], "metric": "score_t", "detail": detail})
    except cards.Bad as x:
        log("定向段修复卡没加：", x)
        return
    cid = (re.search(r"C-\d+", str(out)) or [None])[0]
    if not cid:
        return
    with cards.locked(S):
        c = cards.load(S).get(cid) or {}
        c.update(priority=int(fget("seg_focus_card_priority", 1)), ab_first=True, lurk_direct=True, focus_rule=rule)
        cards.put(S, c, "挂机")
    fc[rule] = {"card": cid, "at": time.strftime("%F %T")}
    log(f"定向段 {goal} 累计 {len(fails)} 段没拿到，开修复卡 {cid}")


def low_card(lane, g, job, score):
    """给低分号开一张修复卡（bug 类、加急、门禁过直接潜伏合入主线），detail 里给号、分、拿到的进度、最近几段目录和中断原因。"""
    dirs = list(dict.fromkeys([*(g.get("dirs") or []), str(job["dir"])]))[-4:]
    last = {}
    for r0 in gamelog.rows(job["dir"] / "progress_curve.jsonl"):
        last = r0
    why = collections.Counter()
    for d in dirs:
        try:
            t = (Path(d) / "out.log").read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for m in re.finditer(r"技能中断 <([a-z_]+)[^>]*>: ([^\n]{0,80})", t):
            why[f"{m.group(1)}：{re.sub(r'-?[0-9]+(?:[.][0-9]+)?', 'N', m.group(2))}"] += 1
    top = "；".join(f"{k}（{v} 次）" for k, v in why.most_common(8))
    hrs = g.get("played", 0) / 3600
    detail = (f"号 {g['user']}（道{lane}）累计玩了 {hrs:.1f} 小时、死 {g.get('deaths', 0)} 次，服务器分只有 {score:.0f}。"
              f"已拿到：{', '.join(last.get('goals_reached') or []) or '无'}。最近几段目录：{'；'.join(dirs)}。"
              f"这几段最多的中断原因：{top or '（无）'}。号的记忆 {g.get('memo', '')}。"
              "请读这几段的 out.log / timeline.jsonl / progress_curve.jsonl 和 exp.sqlite（skill、state 表，按 run=段目录查），"
              "查清这个号为什么拿不到分（卡在哪个技能、哪条判断、缺什么），在代码里修掉根因。先用 cards.py list 看有没有在写/已合入的同类卡"
              "（如 C-969 吃饱、C-968 挖钻够数、C-970 跑不掉还手、C-971 穿护甲、C-981 随地放台），已有的就只补它们没覆盖到的那一处，别重复改。")
    try:
        out = cards.add(S, "程序", {"title": f"【低分号停住·{g['user']}】玩了 {hrs:.1f} 小时只有 {score:.0f} 分：查清卡在哪并修掉根因",
                                    "layer": "bug", "change": "按 detail 查清原因后修（只修根因，打 card_hit 命中标记）",
                                    "why": f"12-03 用户「过了前 30 分钟还 ≤60 分的号都当问题，停住然后修复」；{g['user']} 玩 {hrs:.1f}h 只有 {score:.0f} 分",
                                    "expect": "这个号修好后接着跑能涨分；同类开局不再卡住", "test": "门禁（全量单测）+ 补针对这个卡点的单测",
                                    "files": [], "metric": "score_t", "detail": detail})
    except cards.Bad as x:
        log("低分号修复卡没加：", x)
        return None
    cid = (re.search(r"C-\d+", str(out)) or [None])[0]
    if not cid:
        return None
    with cards.locked(S):
        c = cards.load(S).get(cid) or {}
        c.update(priority=-1, ab_first=True, lurk_direct=True, kind="bug", low_user=g["user"])
        cards.put(S, c, "挂机")
    return cid


def low_check(lane, job, ok):
    """12-03 21:58 用户「把不是前 30min 但 ≤60 分的都当问题，停住然后修复」：一段跑完，号累计玩过 min_played_s 以上、
    服务器分 ≤ max_score，就开一张修复卡、这条道停住（号下线留着现场）；卡合进主线后用原号跑 trial_segs 段主线看涨没涨。
    每个号只停一次；0 道（主线基线道）不停；同时最多 max_lanes 条道停着。"""
    cfg = low_cfg()
    g = (st.get("gens") or {}).get(str(lane))
    if not g or g.get("user") != job.get("user"):
        return
    g["dirs"] = [*(g.get("dirs") or []), str(job["dir"])][-6:]
    rec = (st.get("low_park") or {}).get(g["user"])
    if rec and rec.get("fixed") and not rec.get("done") and job["kind"] == "main":  # 修好后的试跑段
        sc = cards.run_score(job["dir"], A.seconds)
        rec["trial"] = rec.get("trial", 0) + 1
        rec.setdefault("runs", []).append({"dir": str(job["dir"]), "score": sc.get("score"), "gain": sc.get("gain")})
        if rec["trial"] >= int(cfg.get("trial_segs", 2)) or (sc.get("score") or 0) > float(cfg.get("max_score", 60)):
            rec["done"] = True
        log(f"道{lane} 低分号 {g['user']} 试修复 {rec['card']} 第 {rec['trial']} 段：{sc.get('score') or 0:.0f} 分（本段 +{sc.get('gain') or 0:.0f}）")
        return
    if not cfg or lane < MAIN or not ok or rec or str(lane) in (st.get("parked") or {}):
        return
    sc = cards.run_score(job["dir"], A.seconds)
    score = float(sc.get("score") or 0)
    if g.get("played", 0) < float(cfg.get("min_played_s", 1800)) or score > float(cfg.get("max_score", 60)):
        return
    if sum(1 for v in (st.get("parked") or {}).values() if v.get("low")) >= int(cfg.get("max_lanes", 4)):
        return
    cid = low_card(lane, g, job, score)
    if not cid:
        return
    st.setdefault("low_park", {})[g["user"]] = {"card": cid, "lane": lane, "score": score, "played": g.get("played", 0), "since": time.time()}
    st.setdefault("parked", {})[str(lane)] = {"low": True, "cards": [cid], "user": g["user"], "since": time.time(),
                                              "why": f"玩 {g.get('played', 0) / 3600:.1f}h 只有 {score:.0f} 分"}
    cur0 = (st.get("seg_unit") or {}).get(str(lane))
    if cur0:
        drop_unit(lane, cur0["id"])  # 在测的单位放回 A/B 队列，让别的道接着测
    log(f"道{lane} {g['user']} 玩 {g.get('played', 0) / 3600:.1f}h 只有 {score:.0f} 分，停住，开修复卡 {cid}，修好后用这个号接着跑")


def low_wait(lane, pk):
    """低分号停着的道：修复卡合进主线 → 解除停住（下一段用原号跑主线试）；卡作废或等太久 → 不等了照常跑。"""
    c = cards.load(S).get(pk["cards"][0]) or {}
    rec = (st.get("low_park") or {}).get(pk.get("user", "")) or {}
    mins = (time.time() - pk["since"]) / 60
    if c.get("status") in LOW_LIVE and c.get("merged"):
        st["parked"].pop(str(lane))
        rec["fixed"] = time.time()
        log(f"道{lane} 低分号 {pk.get('user')} 的修复卡 {c['id']} 已合进主线（{str(c.get('merged'))[:7]}），用原号跑主线试")
        return None
    if c.get("status") in LOW_DEAD or mins >= float(low_cfg().get("wait_minutes", 150)):
        st["parked"].pop(str(lane))
        rec["done"] = True
        log(f"道{lane} 低分号 {pk.get('user')} 不再等：{c.get('id')} {c.get('status')}，等了 {mins:.0f} 分钟，照常跑")
        return None
    return "wait"


def low_trial(lane):
    me = ((st.get("gens") or {}).get(str(lane)) or {}).get("user", "")
    rec = (st.get("low_park") or {}).get(me) or {}
    return rec.get("card") if rec.get("fixed") and not rec.get("done") else None


def seg_after(lane, job, ok, fault):
    _seg_after(lane, job, ok, fault)
    try:
        low_check(lane, job, ok)
    except Exception as x:  # 低分停住出错不影响主流程
        log(f"道{lane} 低分号检查出错：{type(x).__name__}: {x}")


def _seg_after(lane, job, ok, fault):
    """一段跑完（在 finish 里、持锁）：记号的累计；卡道看命中决定交判、接着跑还是放回队列。"""
    g = (st.get("gens") or {}).get(str(lane))
    sc = cards.run_score(job["dir"], A.seconds)
    if g and g.get("user") == job.get("user"):
        g["deaths"] = g.get("deaths", 0) + int(sc.get("deaths") or 0)
        g["n"] = g.get("n", 0) + 1
        g["best"] = max(float(g.get("best") or 0), float(sc.get("score") or 0))  # 12-03 用户「分高的号别丢」：记这个号到过的最高累计分
        g["polluted"] = bool(job.get("guard") or job.get("focus"))  # 定向段改了号的走向，下一段也不当基线
        last = {}
        for r0 in gamelog.rows(job["dir"] / "progress_curve.jsonl"):
            last = r0
        if last.get("goals_reached") is not None:
            g["goals"] = list(last["goals_reached"])
        if job.get("focus"):
            got = job["focus_goal"] in (g.get("goals") or [])
            if not got:
                g.setdefault("focus_rest", {})[job["focus"]] = int(fget("seg_focus_rest", 2))
            st.setdefault("focus_log", []).append({"at": time.strftime("%F %T"), "lane": lane, "user": job.get("user"), "rule": job["focus"],
                                                   "goal": job["focus_goal"], "cards": job.get("focus_cards"), "got": got, "ok": ok, "dir": str(job["dir"])})
            st["focus_log"] = st["focus_log"][-300:]
            log(f"道{lane} 定向段 {job['focus_goal']}：" + ("拿到了" if got else "没拿到") + (f"（{job.get('user')}）"))
            if not got and ok:
                try:
                    focus_card(job)
                except Exception as x:  # 开卡出错不影响主流程
                    log(f"道{lane} 定向段开修复卡出错：{type(x).__name__}: {x}")
    rec = (st.get("zero_trial") or {}).get(job.get("user") or "")
    if rec and not rec.get("done") and job["kind"] == "main" and ok:
        rec["segs"] = rec.get("segs", 0) + 1
        rec.setdefault("runs", []).append({"dir": str(job["dir"]), "score": sc.get("score"), "gain": sc.get("gain")})
        if (sc.get("score") or 0) > 0:
            rec["done"] = True
        log(f"道{lane} {job.get('user')} 试 {rec['card']} 第 {rec['segs']} 段：{sc.get('score') or 0:.0f} 分" + ("，离开零分了" if rec.get("done") else ""))
    void = zero_void(sc, ok, job.get("exp", "") if job["kind"] != "main" else "")
    if void:  # 号退下来、这一段整个不算：不扫潜伏卡、主线不当基线、卡道不交判也不记没命中
        # 12-02 用户："修完再上"：实验道停着（号留着，正好是坏开局的现场），修开局的卡出版本了就用这个号测它，合入后照常跑；
        # 主线道（0 道）不能停，换新号
        if lane < MAIN:
            db1 = cards.load(S)
            keep = any(job.get("user") in ((db1.get(c) or {}).get("zero_users") or []) for c in zero_fix_ids(db1))
            if g and g.get("user") == job.get("user") and not keep:  # 12-03：修开局的卡点名要试的号，主线道也留着它
                g["zero_out"] = void
        else:
            db0 = cards.load(S)
            fix = [c for c in zero_fix_ids(db0) if (db0.get(c) or {}).get("status") not in ZERO_DONE + ZERO_DEAD]
            st.setdefault("parked", {})[str(lane)] = {"zero": True, "cards": fix, "shas": {c: (db0.get(c) or {}).get("sha") for c in fix},
                                                      "unit": job.get("exp", ""), "since": time.time(), "why": void}
            cur0 = (st.get("seg_unit") or {}).get(str(lane))
            if cur0 and job["kind"] != "main" and cur0["id"] == job.get("exp"):
                drop_unit(lane, cur0["id"])  # 测的单位放回 A/B 队列，让好开局的道接着测
        if job["kind"] == "main":
            e = st["episodes"][-1]
            if e.get("run_dir") == str(job["dir"].resolve()):
                e.update(seg=True, pre=sc.get("pre"), gain=sc.get("gain"), user=job.get("user"), polluted=True, zero_void=True)
        log(f"道{lane}", job.get("exp", "主线"), f"{job.get('user')} 退下来，这一段不算：{void}" + ("（换新号）" if lane < MAIN else "（号留着，这条道停着等修开局的卡）"))
        return
    lurk_hit = lurk_scan(lane, job, ok, fault)  # 任何一条道（主线也算）都可能用到潜伏卡
    if job["kind"] == "main":
        e = st["episodes"][-1]
        if e.get("run_dir") == str(job["dir"].resolve()):
            e.update(seg=True, pre=sc.get("pre"), gain=sc.get("gain"), user=job.get("user"), polluted=bool(job.get("polluted")))
        return
    cur = (st.get("seg_unit") or {}).get(str(lane))
    if not cur or cur["id"] != job["exp"]:
        return
    u = cards.load(S).get(cur["id"]) or {}
    if u.get("status") != "testing" or u.get("sha") != cur["sha"]:  # 段中间被总控丢掉、重组了
        drop_unit(lane, cur["id"])
        return
    if not ok and fault:  # 环境问题：这一段不算，下一段接着跑这个单位
        return
    if not ok and not job.get("guard"):  # 跑崩 / 没跑满、又不像环境问题：偶发一次不算（同老模式），同一个单位连着两段这样才交判
        cur["crash"] = cur.get("crash", 0) + 1
        if cur["crash"] < 2:
            log(f"道{lane}", cur["id"], "这一段没跑起来（不像环境问题），先不算，下一段再看")
            return
        job["guard"] = f"连着 {cur['crash']} 段跑崩了或没跑满（不是环境问题），看 out.log"
    elif ok:
        cur["crash"] = 0
    rd = str(job["dir"].resolve())
    cur["segs"].append(rd)
    members = u.get("members") or [u["id"]]
    hits = seg_hits(rd, members)
    legacy_n = int(fget("seg_legacy_segments", 2))
    legacy = not cur.get("marked")
    if not (job.get("guard") or any(hits.values()) or (legacy and len(cur["segs"]) >= legacy_n)):
        cur["idle"] = cur.get("idle", 0) + 1
        # 12-03 09:25 用户「都改」：不只看这条道上连着几段，累计（换道也算）满 seg_idle_total 段没命中也转潜伏/扣下（C-183 空跑过 7 段）
        total = int(u.get("idle_total") or 0) + 1
        note(cur["id"], idle_total=total)
        cap = int(fget("seg_idle_total", 3))
        idle_hit = cur["idle"] >= int(fget("seg_idle_max", 4)) or (cap > 0 and total >= cap)
        if not legacy and idle_hit and lurk_ok(u, cur, job.get("guard")):
            note(cur["id"], status="lurk", lurk_tip=None,
                 reason=f"分段：在道{lane} 连 {cur['idle']} 段没走到，像是少见场景：先潜伏合进测试主线，所有道都带着它，被用到时再单独判")
            log(f"道{lane}", cur["id"], f"连 {cur['idle']} 段没命中，转潜伏（合进测试主线等被用到）")
            drop_unit(lane, cur["id"])
            poke.set()
        elif not legacy and idle_hit and (moved := lurk_group(lane, cur, u, job.get("guard"))):
            log(f"道{lane}", cur["id"], f"连 {cur['idle']} 段没命中，拆组：{'、'.join(moved)} 转潜伏，其余回队列单独排")
            drop_unit(lane, cur["id"])
            poke.set()
        elif not legacy and cap > 0 and total >= cap and u.get("type") != "group" and not u.get("ab_first") and not u.get("zero_fix"):
            note(cur["id"], status="held", reason=f"分段：累计 {total} 段没走到（潜伏不了：名额满/出过事/合入失败过），先扣下，等总控看要不要改命中条件或丢掉")
            log(f"道{lane}", cur["id"], f"累计 {total} 段没命中，扣下")
            drop_unit(lane, cur["id"])
        elif not legacy and idle_hit:
            st.setdefault("seg_rest", {})[cur["id"]] = time.time()
            note(cur["id"], reason=f"分段：在道{lane} 连 {cur['idle']} 段没命中，先放回 A/B 队列换别的，以后再测")
            log(f"道{lane}", cur["id"], f"连 {cur['idle']} 段没命中，放回队列")
            drop_unit(lane, cur["id"])
        return
    segs = cur["segs"][-legacy_n:] if legacy and not job.get("guard") else [rd]
    first = cards.run_score(segs[0], A.seconds)
    ctx = {"lane": lane, "user": job.get("user"), "idx": job.get("idx"), "elapsed": job.get("elapsed", 0), "polluted": bool(job.get("polluted")),
           "guard": job.get("guard", ""), "window": float(fget("seg_guard_window", 180)), "hits": hits, "marked": cur.get("marked") or []}
    base, notes = [], []
    for d in segs:  # 每段按它自己开段时的阶段配基线（老卡跑两段时，第二段的局面已经不是新号开局）
        pre_d = first.get("pre") if d == segs[0] else cards.run_score(d, A.seconds).get("pre")
        b, why = base_match(pre_d or 0.0, 3 if len(segs) == 1 else 2)
        base += [x for x in b if x not in base]
        notes.append(f"第 {len(notes) + 1} 段（开段已有 {pre_d or 0:.0f} 分）配{why}")
    ctx["base_note"] = "；".join(notes)
    try:
        md, summ = abdiff.report(S, cur["id"], segs, base, A.seconds, seg=ctx)
    except Exception as x:
        md, summ = f"报告生成出错：{type(x).__name__}: {x}", {"card_runs": segs, "base_runs": base, "guards": []}
    rp = S / "reports" / cur["id"] / f"seg-{time.strftime('%m%d-%H%M')}-lane{lane}.md"
    rp.parent.mkdir(parents=True, exist_ok=True)
    if lurk_hit:
        md += f"\n\n> 注意：这一段潜伏卡 {'、'.join(lurk_hit)} 也被用到了（它们已在测试主线上、单独交判），对比时把它们的影响分开看。\n"
    rp.write_text(md, encoding="utf-8")
    hit_n ={m: len(v) for m, v in hits.items() if v}
    why = ("快速护栏：" + job["guard"]) if job.get("guard") else (f"命中 {hit_n}" if hit_n else f"老卡没打标记，跑满 {len(segs)} 段")
    rare = scene_rare(rd, hits, first.get("pre")) if hit_n else ""
    park = bool(rare) and bool(fget("seg_park", True)) and not sc.get("deaths")  # 死过的局面已经不是原来那个了，不等
    if park:
        db0 = cards.load(S)
        st.setdefault("parked", {})[str(lane)] = {"cards": sorted(hit_n), "shas": {m: (db0.get(m) or {}).get("sha") for m in hit_n}, "unit": cur["id"],
                                                  "since": time.time(), "why": rare}
        log(f"道{lane} 稀有场景（{rare}），号先下线，等 {sorted(hit_n)} 的判卡和修改")
    note(cur["id"], status="judging", report=str(rp),
         result={"outcome": "judging", "seg": True, "hits": hit_n, "marked": cur.get("marked") or [], "guard": job.get("guard", ""), "polluted": bool(job.get("polluted")),
                 "rare": rare, "parked_lane": lane if park else None, **summ},
         reason=f"分段（道{lane} 第 {job.get('idx')} 段）{why}，本段新拿分 {summ.get('base')}→{summ.get('card')}（同阶段基线 {len(base)} 段），交审核员判"[:400])
    log(f"道{lane}", cur["id"], "交判：", why[:120])
    drop_unit(lane, cur["id"])


# ---------- 潜伏卡（12-02 用户要求）----------
# 少见场景的卡在实验道上连 seg_idle_max 段没走到：不再干占一条道，先合进测试主线（平时走不到等于没改，所有道都带着它，
# 其他卡的 A/B 两边都有它，对比照样公平）。任何一条道用到它，就出单独报告交判卡员按机制判；用到后紧接着死亡/卡死/跑崩就先撤下。
# 判留下 → kept；退回 / 丢掉 → 从测试主线撤掉；没走到 → 接着潜伏。合 main 用 <分支>-verified（去掉了还没判过的潜伏卡）。
def lurk_ok(u, cur, guard):
    f = cards.flow()
    if not f.get("lurk", False) or guard or cur.get("crash") or not cur.get("marked"):
        return False
    if u.get("type") == "group" or u.get("members") or u.get("keep_redo") or u.get("lurk_failed"):
        return False  # 组的提交混在一起撤不干净；合入失败过一次的不再潜伏
    return len(cards.by_status(cards.load(S), "lurk")) < int(f.get("lurk_max", 8))


def lurk_group(lane, cur, g, guard):
    """组连几段没命中：组拆开，每张自己有提交、打了自己标记的成员各自转潜伏（只摘它自己的提交，撤也只撤它），其余成员回 A/B 队列。
    返回转潜伏的卡号；不满足条件（关着、出过事、不是组、名额满了）返回空。"""
    f = cards.flow()
    if not f.get("lurk", False) or guard or cur.get("crash") or g.get("type") != "group":
        return []
    db = cards.load(S)
    room = int(f.get("lurk_max", 8)) - len(cards.by_status(db, "lurk"))
    picks = []
    for m in g.get("members") or []:
        c = db.get(m) or {}
        if (len(picks) < room and c.get("status") == "testing" and c.get("base") and c.get("sha") and not c.get("keep_redo")
                and not c.get("lurk_failed") and m in marked(c)):
            picks.append(m)
    if not picks:
        return []
    note(g["id"], status="dropped", reason=f"分段：在道{lane} 连 {cur['idle']} 段没命中，拆开：{'、'.join(picks)} 转潜伏")
    for m in g.get("members") or []:
        if m in picks:
            note(m, status="lurk", group=None, lurk_tip=None,
                 reason=f"随 {g['id']} 在道{lane} 连 {cur['idle']} 段没走到，像是少见场景：先潜伏合进测试主线，被用到时再单独判")
        elif (db.get(m) or {}).get("status") == "testing":
            note(m, group=None, solo=False, reason=f"{g['id']} 连 {cur['idle']} 段没命中拆开，回 A/B 队列等重新并组")
    return picks


def lurk_scan(lane, job, ok, fault):
    """一段跑完（finish 里、持锁）：潜伏卡有没有被用到；用到了出单独报告交判，用到后出事的标记先撤下。返回被用到的卡号。"""
    if not ok and fault:  # 环境坏了的段不算
        return []
    lk = [c["id"] for c in cards.by_status(cards.load(S), "lurk") if c.get("lurk_tip")]
    if not lk:
        return []
    rd = str(job["dir"].resolve())
    out = []
    for cid, hs in seg_hits(rd, lk).items():
        if not hs:
            continue
        bad = guard_for(job["dir"], {cid}) or ("" if ok else "用到它的这一段跑崩了或没跑满（不像环境问题）")
        pre = cards.run_score(rd, A.seconds).get("pre") or 0.0
        base, bwhy = base_match(pre, 3)
        where = "主线道" if job["kind"] == "main" else f"在测 {job.get('exp')} 的实验道"
        ctx = {"lane": lane, "user": job.get("user"), "idx": job.get("idx"), "elapsed": job.get("elapsed", 0), "polluted": bool(job.get("polluted")),
               "guard": bad, "window": float(fget("seg_guard_window", 180)), "hits": {cid: hs}, "marked": [cid],
               "base_note": f"潜伏卡在道{lane}（{where}）被用到；同阶段基线配{bwhy}，少见场景的基线多半没有同样局面"}
        try:
            md, summ = abdiff.report(S, cid, [rd], base, A.seconds, seg=ctx)
        except Exception as x:
            md, summ = f"报告生成出错：{type(x).__name__}: {x}", {"card_runs": [rd], "base_runs": base, "guards": []}
        head = (f"> **潜伏卡**：{cid} 已经合进测试主线，平时走不到；这一段在道{lane}（{where}）被用到 {len(hs)} 次，"
                f"第一次在开段后 {hs[0]['at']}s（{hs[0]['what']}）。基线里很难有同样局面，主要按机制判：新逻辑有没有按设计跑、有没有报错、结果对不对。"
                + (f"\n> 用到后出了问题，程序已先把它从测试主线撤下：{bad}" if bad else "") + "\n\n")
        rp = S / "reports" / cid / f"lurk-{time.strftime('%m%d-%H%M')}-lane{lane}.md"
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(head + md, encoding="utf-8")
        note(cid, status="judging", report=str(rp),
             result={"outcome": "judging", "seg": True, "lurk": True, "lurk_reverted": bool(bad), "hits": {cid: len(hs)}, "marked": [cid], "guard": bad, **summ},
             reason=f"潜伏卡在道{lane}被用到 {len(hs)} 次，交审核员判" + (f"；用到后出事已先撤下：{bad}" if bad else ""))
        if bad:
            for h in st["hot"]:
                if h["id"] == cid and h["status"] == "lurk":
                    h["revert_now"] = bad
        log(f"道{lane} 潜伏卡 {cid} 被用到 {len(hs)} 次，交判" + (f"；出事先撤下：{bad[:80]}" if bad else ""))
        out.append(cid)
    if out:
        poke.set()
    return out


def lurk_merge(db):
    """把转潜伏的卡摘到测试分支上。12-03 09:40 用户「潜伏放宽」：先整批摘、只跑一次门禁；门禁不过再退回逐张摘、逐张门禁。
    冲突：退回在最新版上对齐重写后回去潜伏；单张门禁不过：退回重写，不再潜伏。"""
    todo = [c for c in cards.by_status(db, "lurk") if not c.get("lurk_tip")]
    if len(todo) >= 2 and not git(WS, "status", "--porcelain"):
        start, got = git(WS, "rev-parse", "HEAD"), []
        for c in todo:
            before = git(WS, "rev-parse", "HEAD")
            try:
                cherry(c)
            except RuntimeError as x:
                note(c["id"], status="queued", redo=True, keep_redo=True, lurk_redo=True, priority=min(int(c.get("priority", 50)), 3),
                     reason=f"潜伏合入和测试分支冲突，在最新版本上对齐重写后回去潜伏：{x}"[:400])
                log("潜伏合入", c["id"], "被拒：", str(x)[:120])
                continue
            got.append((c, before, git(WS, "rev-list", "--reverse", f"{before}..HEAD").split()))
        if got:
            bad = gate()
            if not bad:
                for c, before, new in got:
                    st["hot"].append({"id": c["id"], "units": [c["id"]], "shas": new, "tip": None, "status": "lurk", "from": len(st["episodes"]), "prev": before})
                st["hot_tip"] = git(WS, "rev-parse", "HEAD")
                for h in st["hot"][-len(got):]:
                    h["tip"] = st["hot_tip"]
                for c, _, _ in got:
                    note(c["id"], lurk_tip=st["hot_tip"], merged=st["hot_tip"], reason=f"潜伏合入 {st['hot_tip'][:7]}（和 {len(got) - 1} 张一起过门禁）：平时走不到，任一条道用到时单独交判")
                log("潜伏合入", [c["id"] for c, _, _ in got], "一起 →", st["hot_tip"][:7])
                return
            err = revert(git(WS, "rev-list", "--reverse", f"{start}..HEAD").split(), "潜伏整批门禁不过，改逐张")
            log("潜伏合入", [c["id"] for c, _, _ in got], "整批门禁不过，改逐张" + (f"；回退失败：{err}" if err else ""))
            if err:
                return
            db = cards.load(S)
    for c in cards.by_status(db, "lurk"):
        if c.get("lurk_tip"):
            continue
        before = git(WS, "rev-parse", "HEAD")
        try:
            cherry(c)
        except RuntimeError as x:
            note(c["id"], status="queued", redo=True, keep_redo=True, lurk_redo=True, priority=min(int(c.get("priority", 50)), 3),
                 reason=f"潜伏合入和测试分支冲突，在最新版本上对齐重写后回去潜伏：{x}"[:400])
            log("潜伏合入", c["id"], "被拒：", str(x)[:120])
            continue
        new = git(WS, "rev-list", "--reverse", f"{before}..HEAD").split()
        bad = gate()
        if bad:
            err = revert(new, "潜伏合入门禁不过")
            st["hot_tip"] = git(WS, "rev-parse", "HEAD")
            note(c["id"], status="queued", redo=True, lurk_failed=True, reason=f"潜伏合入后门禁不过，要重做：{bad}"[:400])
            log("潜伏合入", c["id"], "门禁不过，已退回" + (f"；回退失败：{err}" if err else ""))
            continue
        st["hot_tip"] = git(WS, "rev-parse", "HEAD")
        st["hot"].append({"id": c["id"], "units": [c["id"]], "shas": new, "tip": st["hot_tip"], "status": "lurk", "from": len(st["episodes"]), "prev": before})
        note(c["id"], lurk_tip=st["hot_tip"], merged=st["hot_tip"], reason=f"潜伏合入 {st['hot_tip'][:7]}：平时走不到，任一条道用到时单独交判")
        log("潜伏合入", c["id"], "→", st["hot_tip"][:7])


def lurk_since(c):
    """卡最近一次转成潜伏的时间（从卡的 log 里找「→lurk」那行的 MM-DD HH:MM）。"""
    for row in reversed(c.get("log") or []):
        m = re.match(r"(\d\d-\d\d \d\d:\d\d) .*→lurk", str(row))
        if m:
            try:
                return time.mktime(time.strptime(f"{time.strftime('%Y')}-{m.group(1)}", "%Y-%m-%d %H:%M"))
            except ValueError:
                return None
    return None


def lurk_retire():
    """12-04 用户「减少返工」：潜伏超过 lurk_retire_hours 小时还没被任何一条道用到的卡，从测试主线撤下（卡转 held，想再试就重新排队）。
    一小时最多撤 lurk_retire_per_hour 张，免得一下撤太多搅动主线。0 = 关掉。"""
    hrs = float(fget("lurk_retire_hours", 0) or 0)
    if hrs <= 0:
        return
    now = time.time()
    done = [t for t in st.get("lurk_retired_at", []) if now - t < 3600]
    room = int(fget("lurk_retire_per_hour", 4)) - len(done)
    if room <= 0:
        st["lurk_retired_at"] = done
        return
    db = cards.load(S)
    cand = []
    for h in st["hot"]:
        c = db.get(h["id"]) or {}
        if h.get("status") != "lurk" or h.get("revert_now") or c.get("status") != "lurk":
            continue
        if c.get("no_retire"):  # 12-04 08:25 用户「先放里，提前准备」：下界/弓箭这类等场景的卡不按时撤
            continue
        t = lurk_since(c)
        if t and now - t >= hrs * 3600:
            cand.append((t, h, c))
    for t, h, c in sorted(cand, key=lambda x: x[0])[:room]:
        why = f"潜伏 {(now - t) / 3600:.0f} 小时没被任何一条道用到，撤下（12-04 用户「长时间没用到的潜伏卡定期撤」）"
        h["revert_now"] = why
        note(c["id"], status="held", reason=why + "；想再试就重新排队")
        done.append(now)
        log("潜伏卡", c["id"], why)
    st["lurk_retired_at"] = done


def lurk_sync():
    """按判卡结果处理已合入的潜伏卡：留下 → kept；退回、丢掉、出事 → 从测试分支撤下（只撤它自己的提交）。"""
    db = cards.load(S)
    for h in st["hot"]:
        if h.get("status") != "lurk":
            continue
        by = (db.get(h["id"]) or {}).get("undone_by")  # 12-03：撤不干净的潜伏卡由另一张反向卡在最新版上撤，那张合入后这里只记账、不再 git revert
        if by and (db.get(by) or {}).get("status") in ("probation", "kept"):
            h["status"] = "reverted"
            note(h["id"], status="dropped", reason=f"潜伏卡已由 {by} 在最新版上撤下")
            log("潜伏卡", h["id"], "已由", by, "撤下")
            continue
        s = (db.get(h["id"]) or {}).get("status")
        why = h.pop("revert_now", "") or ("" if s in ("lurk", "judging", "kept", "merge") else f"判卡结果 {s}")
        if not why and s in ("kept", "merge"):
            h["status"] = "kept"
            if s == "merge":
                note(h["id"], status="kept", reason="潜伏卡被用到、判留下（本来就在测试主线上）")
            log("潜伏卡", h["id"], "判留下，转正")
        elif why:
            err = revert(h["shas"], why)
            if err:
                h["status"] = "stuck"
                note(h["id"], revert_error=err)
                log("潜伏卡", h["id"], err)
                continue
            h["status"], st["hot_tip"] = "reverted", git(WS, "rev-parse", "HEAD")
            for p in st["hot"]:  # 观察期里的批次接着按新版本数轮次（撤掉的是平时走不到的代码，不影响它的观察）
                if p.get("status") == "probation":
                    p["tip"] = st["hot_tip"]
            log("撤下潜伏卡", h["id"], "：", why[:120])


def update_verified():
    """<分支>-verified = 测试分支最新版去掉还没判过的潜伏卡，合 main 用它。只在有变化时重算；用独立工作区，不动 fixer。
    12-03 用户要修：逐张（从新到旧）整卡撤；撤不干净的（后来留下的卡在它的代码上接着改了）就带上、记进 carried，不再整个失败。"""
    lk = [h for h in st["hot"] if h.get("status") == "lurk"]
    key = [st["hot_tip"], [s for h in lk for s in h["shas"]]]
    if (st.get("verified") or {}).get("key") == key:
        return
    name = git(WS, "rev-parse", "--abbrev-ref", "HEAD") + "-verified"
    out, carried = [], []
    try:
        if not lk:
            git(WS, "branch", "-f", name, st["hot_tip"])
            sha = st["hot_tip"]
        else:
            vw = S / "worktrees" / "verified"
            if not vw.exists():
                git(WS, "worktree", "add", "--detach", str(vw), st["hot_tip"])
            git(vw, "revert", "--abort", check=False)
            git(vw, "checkout", "-q", "-f", "--detach", st["hot_tip"])
            for h in reversed(lk):
                r = subprocess.run(["git", "-C", str(vw), "revert", "--no-edit", "--no-commit", *reversed(h["shas"])],
                                   capture_output=True, encoding="utf-8")
                if r.returncode:
                    files = [l[3:] for l in git(vw, "status", "--porcelain", check=False).splitlines() if l[:2] in ("UU", "AA", "DU", "UD", "AU", "UA")]
                    git(vw, "revert", "--abort", check=False)
                    git(vw, "reset", "-q", "--hard", "HEAD")  # 只动 verified 这个私有工作区
                    carried.append({"id": h["id"], "files": files[:4]})
                    continue
                if git(vw, "status", "--porcelain", check=False):
                    git(vw, "commit", "-q", "-m", f"verified: 去掉没判过的潜伏卡 {h['id']}")
                out.append(h["id"])
            sha = git(vw, "rev-parse", "HEAD")
            git(WS, "branch", "-f", name, sha)
        st["verified"] = {"key": key, "branch": name, "sha": sha, "excluded": out, "carried": [c["id"] for c in carried],
                          "carried_files": carried, "at": time.strftime("%F %T")}
        if carried:
            log("可合 main 分支", name, sha[:7], "：去掉潜伏卡", "、".join(out) or "无", "；撤不干净只能带上",
                "、".join(f"{c['id']}（{'、'.join(c['files']) or '冲突'}）" for c in carried))
    except RuntimeError as x:
        st["verified"] = {"key": key, "branch": None, "error": str(x)[:200], "excluded": [h["id"] for h in lk], "at": time.strftime("%F %T")}
        log("更新可合 main 分支失败：", str(x)[:150])


# ---------- 实验排程：testing 的卡，卡版本和基线版本轮流跑 ----------
busy, CUT = set(), []


def detached(path, sha):
    if not path.exists():
        git(WS, "worktree", "add", "--detach", str(path), sha)
    elif git(path, "rev-parse", "HEAD") != sha:
        git(path, "checkout", "-q", "--detach", "--force", sha)
    return path


def overlay(wt, sha):
    """12-03 用户：加急卡合进主线后所有实验道也要用上——实验道跑卡的版本前，把测试分支最新版（hot_tip）合进这个临时工作区。
    合得上返回 True（卡的改动 + 主线最新版）；冲突就还原成卡原来的版本、返回 False。"""
    tip = st.get("hot_tip")
    if not tip or tip == sha or subprocess.run(["git", "-C", str(wt), "merge-base", "--is-ancestor", tip, sha], capture_output=True).returncode == 0:
        return True
    r = subprocess.run(["git", "-C", str(wt), "-c", "user.name=soak", "-c", "user.email=soak@local", "merge", "--no-edit", "-q", tip],
                       capture_output=True, encoding="utf-8")
    if r.returncode:
        git(wt, "merge", "--abort", check=False)
        git(wt, "checkout", "-q", "--detach", "--force", sha)
        return False
    return True


def missing_urgent(sha):
    """测试分支上已热合入（观察期、已留下，或直接按潜伏上的 lurk_direct）的加急卡（卡上 direct），哪些的改动不在 sha 的历史里。"""
    db = cards.load(S)
    out = []
    for h in st.get("hot") or []:
        if h.get("status") not in ("probation", "kept", "lurk") or not h.get("tip"):
            continue
        ids = [h["id"], *((db.get(h["id"]) or {}).get("members") or [])]
        # 12-03：直接按潜伏上的加急卡（lurk_direct）也要所有道都带着
        if not any((db.get(i) or {}).get("direct") or (db.get(i) or {}).get("lurk_direct") for i in ids):
            continue
        if subprocess.run(["git", "-C", str(WS), "merge-base", "--is-ancestor", h["tip"], sha], capture_output=True).returncode:
            out.append(h["id"])
    return out


def need(c):
    """卡版本要跑几轮。"""
    f = cards.flow()
    if f.get("judge_ab", True):  # 读日志判卡时轮数统一按 flow，卡上以前统计判卡留下的加跑轮数不算
        return int(f.get("exp_rounds", 1))
    return int(c.get("rounds") or f.get("exp_rounds", 2))


def need_base(c):
    """基线要几轮：基线按版本共用、主线道也算，所以可以比卡版本多，统计上才有判赢的余地（卡 2 对基线 5，最好的 p=0.048）。"""
    return max(need(c), int(cards.flow().get("base_rounds", 5)))


JOBS = {}  # 正在跑（含排队等进服）的实验轮：目录 → job


def base_key(sha):
    return f"{sha}:{A.seconds}" + (":llm" if STRAT == "llm" else "")  # 规则和大模型的基线轮分开存


def base_pool(c):
    """这张卡能用的基线轮：同一基线版本、同样轮长的轮次，不分是哪张卡跑出来的，主线道跑这个版本的轮也算。"""
    b = c.get("base")
    main = [e["run_dir"] for e in st["episodes"] if e["valid"] and e["commit"] == b and e.get("seconds", 900) == A.seconds and e.get("strat", "rule") == STRAT]
    return list(st.setdefault("base_runs", {}).get(base_key(b), [])) + main


def runs_of(c):
    """这张卡当前这一版（卡的提交 + 基线提交）攒下的实验轮。卡重做过、版本变了就从零开始，旧轮次不算。"""
    r = st["exp_runs"].get(c["id"])
    if not r or r.get("sha") != c.get("sha") or r.get("base_sha") != c.get("base") or r.get("seconds", 900) != A.seconds or r.get("strat", "rule") != STRAT:
        r = st["exp_runs"][c["id"]] = {"sha": c.get("sha"), "base_sha": c.get("base"), "seconds": A.seconds, "strat": STRAT, "card": []}  # 轮长变了也从零开始；基线轮在 base_runs 里共用
    return r


def counts(c):
    r = runs_of(c)
    n_card = len(r.get("card", [])) + sum(j["arm"] == "card" and j["exp"] == c["id"] for j in JOBS.values())
    n_base = (len(base_pool(c)) + sum(j["arm"] == "base" and j["tip"] == c.get("base") for j in JOBS.values())  # 别的卡正在跑的同版本基线也算
              + sum(v.get("kind") == "main" and v.get("tip") == c.get("base") and v.get("seconds", A.seconds) == A.seconds and v.get("strat", "rule") == STRAT for v in (st.get("lanes") or {}).values()))  # 主线道正在跑同版本，跑完就是基线
    return n_card, n_base


def next_job(lane):
    with L:
        if SEG and lane >= MAIN:
            u = seg_pick(lane)
            if u == "wait":
                st.setdefault("lanes", {})[str(lane)] = {**(st.get("lanes") or {}).get(str(lane), {}), "kind": "park", "since": time.time()}
                return None
            for _try in range(4):  # 12-03 用户「排队提速」：合不上主线最新版的单位退回后，这条道接着挑下一个，不再整段空跑主线
                if not u:
                    break
                try:
                    wt = detached(S / "variants" / f"run-{u['id']}", u["sha"])
                except RuntimeError as x:
                    drop_unit(lane, u["id"])
                    note(u["id"], status="queued", reason=f"实验道建不了工作区，退回重做：{x}"[:300])
                    raise
                if overlay(wt, u["sha"]):
                    break
                miss = missing_urgent(u["sha"])
                if not miss:  # 合不上的只是普通热合入，加急卡的改动自己版本里已经都有：就跑自己的版本（overlay 已还原），不退回重写
                    log(f"道{lane} {u['id']} 合不上主线最新版 {st['hot_tip'][:7]}，但加急改动都已带着，就跑自己的版本")
                    break
                # 缺加急卡的改动又合不上：交 Codex 在最新版上对齐（12-03 用户），这条道换下一个单位
                drop_unit(lane, u["id"])
                note(u["id"], status="queued", redo=True, port_redo=True, group=None, solo=False, nomerge=False, own_base=False,
                     reason=f"实验道合不上主线最新版 {st['hot_tip'][:7]}，又缺加急卡 {'、'.join(miss[:4])} 的改动，交执行者在最新版上对齐"[:300])
                log(f"道{lane} {u['id']} 合不上主线最新版 {st['hot_tip'][:7]}（缺加急 {'、'.join(miss[:4])}），退回对齐，换下一个")
                u = seg_pick(lane)
                if u == "wait":
                    u = None
            else:
                u = None
            if u:
                k = 0
                while (S / "seg" / u["id"] / f"seg-{k:03d}").exists() or S / "seg" / u["id"] / f"seg-{k:03d}" in busy:
                    k += 1
                rd = S / "seg" / u["id"] / f"seg-{k:03d}"
                busy.add(rd)
                job = JOBS[rd] = {"kind": "exp", "dir": rd, "wt": wt, "exp": u["id"], "arm": "card", "tip": u["sha"], "members": u.get("members") or [u["id"]]}
                return job
        if lane >= MAIN and not SEG:
            for c in cards.ab_queue(cards.load(S), st):  # 先进 A/B 的先测；组的成员卡、等拼组的卡、等换版本的组不在里面
                if not c.get("sha") or not c.get("base"):
                    continue
                n_card, n_base = counts(c)
                lag_c, lag_b = n_card / need(c), n_base / need_base(c)  # 两边谁落后先补谁，免得基线拖到最后
                arm = ("card" if lag_c <= lag_b else "base") if n_card < need(c) and n_base < need_base(c) else "card" if n_card < need(c) else "base" if n_base < need_base(c) else None
                if arm is None:
                    continue
                try:
                    wt = detached(S / "variants" / (f"run-{c['id']}" if arm == "card" else f"base-{c['base'][:12]}"), c["sha" if arm == "card" else "base"])
                except RuntimeError as x:
                    note(c["id"], status="queued", reason=f"实验道建不了工作区，退回重做：{x}"[:300])
                    continue
                k = 0
                while (S / "exp" / c["id"] / f"{arm}-{k:03d}").exists() or S / "exp" / c["id"] / f"{arm}-{k:03d}" in busy:
                    k += 1  # 目录要等错开进服之后才建，正在排队的名字也要跳过
                rd = S / "exp" / c["id"] / f"{arm}-{k:03d}"
                busy.add(rd)
                job = JOBS[rd] = {"kind": "exp", "dir": rd, "wt": wt, "exp": c["id"], "arm": arm, "tip": c["sha" if arm == "card" else "base"]}
                return job
        wt = S / "lanes" / f"lane-{lane}"
        tip = st["hot_tip"]
        if not wt.exists():
            git(WS, "worktree", "add", "--detach", str(wt), tip)
        elif git(wt, "rev-parse", "HEAD") != tip:
            git(wt, "checkout", "-q", "--detach", tip)
        st["n"] = st.get("n", 0) + 1
        d = S / "main" / f"ep-{st['n']:06d}"
        # 先登记：几条道同时挑任务时，别的道能马上看到主线道在跑哪个版本，不会再去重复跑同版本的基线
        st.setdefault("lanes", {})[str(lane)] = {"kind": "main", "dir": str(d), "exp": None, "arm": None, "tip": tip, "user": "",
                                                 "since": time.time(), "seconds": A.seconds, "strat": STRAT}
        return {"kind": "main", "dir": d, "wt": wt, "tip": tip}


def stop(p, sig=signal.SIGINT):
    """连 uv 带游戏进程一起停：只发给 uv 它不转发。"""
    try:
        os.killpg(p.pid, sig)
    except OSError:
        pass


JOIN, LAST_JOIN = threading.Lock(), [0.0]


def spaced():
    """进服错开：服务器的防机器人插件会在短时间内多个新账号进服时开保护模式、把人踢掉。"""
    gap = float(cards.flow().get("join_gap_seconds", 20))
    with JOIN:
        wait = LAST_JOIN[0] + gap - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        LAST_JOIN[0] = time.monotonic()


def play(lane, job):
    g = None
    if SEG:
        with L:
            g = gen_of(lane)
        gap = float(fget("seg_relog_gap", 35)) - (time.time() - g.get("last_end", 0))
        if gap > 0:  # 同一个号刚下线，隔一会儿再上
            time.sleep(gap)
    spaced()
    if CUT or (S / "STOP").exists():  # 排队等错开进服的时候收到了停止，就别再拉起游戏了
        raise RuntimeError("已在停止，这一轮不开")
    job["dir"].mkdir(parents=True)
    wire(job["wt"])
    user = g["user"] if g else f"{A.user_prefix}{lane}_{int(time.time()) % 100000}"
    env = {**os.environ, "PYTHONPATH": str(job["wt"] / "code"), "MC_API_BASE": A.base_url, "PYTHONDONTWRITEBYTECODE": "1"}
    extra = []
    if g:
        env["MCAGENT_CARD_HITS"] = str(job["dir"] / "card_hits.jsonl")
        extra = ["--checkpoint", g["memo"]]
        try:
            if "--match-seconds" in (job["wt"] / "code/mcagent/loop/__main__.py").read_text(encoding="utf-8"):  # 老版本没有这两个参数
                extra += ["--match-seconds", str(int(3600 * gen_hours(g))), "--match-elapsed", str(int(g.get("played", 0)))]
        except OSError:
            pass
        with L:
            job.update(user=user, idx=g.get("n", 0) + 1, elapsed=g.get("played", 0.0), polluted=bool(g.get("polluted")))
            g["polluted"] = False
            fr = focus_pick(lane, g, job)
            if fr:
                extra += ["--goal", fr["goal"], "--no-stop-on-goal"]
                job.update(focus=fr["id"], focus_goal=fr["goal"], focus_cards=fr.get("cards") or [], polluted=True)
                log(f"道{lane} {user} 见过 {'/'.join(fr.get('need') or [])}，这一段定向去做 {fr['goal']}（验 {'、'.join(fr.get('cards') or []) or '效果'}，不当基线）")
    cmd = [*RUNNER, "-m", "mcagent.loop", "--local-target", "--soak", "--disconnect-on-exit", "--user", user,
           "--max-seconds", str(A.seconds), "--run-dir", str(job["dir"]), *extra, *shlex.split(A.args)]
    t0 = time.monotonic()
    with L:
        st.setdefault("lanes", {})[str(lane)] = {"kind": job["kind"], "dir": str(job["dir"]), "exp": job.get("exp"), "arm": job.get("arm"), "tip": job["tip"], "user": user, "since": time.time(), "seconds": A.seconds, "strat": STRAT,
                                                 **({"focus": job["focus"]} if job.get("focus") else {})}
        save()
    with open(job["dir"] / "out.log", "w") as o:
        p = CHILD[lane] = subprocess.Popen(cmd, cwd=job["wt"] / "code", env=env, stdout=o, stderr=subprocess.STDOUT, start_new_session=True)
    if A.prep:
        time.sleep(A.prep_delay)
        subprocess.run(A.prep.format(user=user, x=lane * 400), shell=True, cwd=REPO)
    deadline = t0 + A.seconds + A.grace
    sea = ocean_watch(lane, job, g)
    watch = bool(g) and (job["kind"] == "exp" or sea)
    while True:
        try:
            p.wait(min(30.0, max(2.0, A.seconds / 10)) if watch else max(1.0, deadline - time.monotonic()))
            break
        except subprocess.TimeoutExpired:
            pass
        if time.monotonic() < deadline:
            if sea:
                try:
                    out = ocean_start(job, g, time.monotonic() - t0)
                except Exception as x:
                    out = ""
                    log(f"道{lane} 海岛开局检查出错：", type(x).__name__, x)
                if out:
                    with L:
                        if g.get("user") == job.get("user"):
                            g["zero_out"] = out
                    job["early"] = out
                    log(f"道{lane} {job.get('user')} {out}，掐掉、下一段换新号")
                    stop(p)
                    try:
                        p.wait(60)
                    except subprocess.TimeoutExpired:
                        stop(p, signal.SIGKILL)
                    break
                if job["kind"] != "exp":
                    continue
            why = ""
            if watch and not job.get("guard"):
                try:
                    why = fast_guard(job)
                except Exception as x:
                    log(f"道{lane} 快速护栏出错：", type(x).__name__, x)
            if not why:
                try:
                    done = watch and early_done(lane, job)
                except Exception as x:
                    done = ""
                    log(f"道{lane} 命中收段检查出错：", type(x).__name__, x)
                if not done:
                    continue
                job["early"] = done
                log(f"道{lane} {job.get('exp')} 提前收段：{done}")
            else:
                job["guard"] = why
                log(f"道{lane} 快速护栏停段：", why)
        stop(p)
        try:
            p.wait(60)
        except subprocess.TimeoutExpired:
            stop(p, signal.SIGKILL)
        break
    secs = time.monotonic() - t0
    rc = p.returncode
    # 12-03 用户同意（原 C-233）：实验段里 bot 进程自己带 Python 报错栈提前退出，算代码崩溃交判，不当正常跑完的一段
    if (job["kind"] == "exp" and rc not in (0, None) and secs < A.seconds * 0.9
            and not job.get("guard") and not job.get("early") and not CUT):
        try:
            tail = (job["dir"] / "out.log").read_text(encoding="utf-8", errors="replace")[-20000:]
        except OSError:
            tail = ""
        if "Traceback (most recent call last)" in tail:
            last = [ln for ln in tail.splitlines() if ln.strip()][-1][:160]
            job["guard"] = f"bot 进程提前崩溃退出（退出码 {rc}，只跑了 {secs:.0f}s）：{last}"
            log(f"道{lane} {job.get('exp')} 进程崩溃：{job['guard']}")
    if g:
        with L:
            g["played"] = g.get("played", 0.0) + secs
            g["last_end"] = time.time()
    return secs


# ---------- 轮间处理 ----------
def q(db, sql, *a):
    c = sqlite3.connect(db)
    try:
        return c.execute(sql, a).fetchall()
    finally:
        c.close()


def dropped(d):
    """这一轮末尾掉线了多久（秒）：最后一次真正在服里的状态，到最后一条请求。"""
    last = end = 0
    for x in gamelog.rows(d / "http_tape.jsonl"):
        end = max(end, x.get("t") or 0)
        if x.get("path") == "status" and x.get("ok") and (x.get("result") or {}).get("ready"):
            last = x["t"]
    return end - last


def env_fault(d, off=None):
    """这一轮无效是不是环境的锅（网关或服务器连不上），而不是代码跑崩：返回原因，空字符串就是不像环境问题。
    观察期只拿代码跑崩的轮判回退，环境坏的轮既不算崩也不算过。"""
    off = dropped(d) if off is None else off
    if 90 < off < 10 * 24 * 3600:  # 进过游戏、末尾掉线（从没进过游戏的 off 是整个时间戳，走下面）
        return f"末尾掉线 {off:.0f}s"
    ready = net = 0
    for x in gamelog.rows(d / "http_tape.jsonl"):
        if x.get("path") == "status" and x.get("ok") and (x.get("result") or {}).get("ready"):
            ready += 1
            break
        if not x.get("ok") and (x.get("error") or {}).get("code") == "network":
            net += 1
    if not ready and net:
        return f"整轮没进到游戏（{net} 次连不上网关）"
    if gw_up() is None:
        return "网关连不上"
    return ""


def finish(lane, job, secs):
    # 12-04 05:55 用户「这次掐断也可以作为判的依据」：S/CUT_KEEP 在时，被掐断的半轮照常入库、交判，不挪走
    if CUT and secs < A.seconds * 0.9 and not job.get("guard") and not (S / "CUT_KEEP").exists():  # 被 ctrl-c 打断的半轮不算数，挪走；实验轮重启后会重跑
        (S / "aborted").mkdir(exist_ok=True)
        job["dir"].rename(S / "aborted" / f"{int(time.time())}-{lane}-{job['dir'].name}")
        log(f"道{lane} 半轮作废 {secs:.0f}s")
        return
    with L:
        rd = str(job["dir"].resolve())
        dbf = EXP_DB if job["kind"] == "exp" else MAIN_DB
        gamelog.build(str(dbf), [rd], quiet=True)
        ok = bool(q(dbf, "select 1 from runs where run=? and hours>0", rd))
        off = dropped(job["dir"])
        if ok and off > 90:  # 断网/服务器没了：不算数，也别让 tracker 拿断线当 bug 查
            ok = False
            log(f"道{lane} 末尾掉线 {off:.0f}s，这一轮作废")
            con = sqlite3.connect(dbf)
            for (t,) in con.execute("select name from sqlite_master where type='table'").fetchall():
                if any(c[1] == "run" for c in con.execute(f"pragma table_info({t})")):
                    con.execute(f"delete from {t} where run=?", (rd,))
            con.commit()
            con.close()
        fault = "" if ok else env_fault(job["dir"], off)
        if job["kind"] == "main":
            last = {}
            for r in gamelog.rows(job["dir"] / "progress_curve.jsonl"):
                last = r
            st["episodes"].append({"ep_id": job["dir"].name, "run_dir": rd, "lane": lane, "commit": job["tip"], "valid": ok,
                                   "server_score": last.get("server_score_v2"), "deaths": last.get("deaths"), "seconds": A.seconds, "strat": STRAT,
                                   "stop_reason": None if ok else "invalid", "env": fault, "at": time.strftime("%F %T")})
            st["episodes"] = st["episodes"][-2000:]
            for f in sorted((job["dir"] / "incidents").glob("INC-*-P0-*.json")):
                key = f.stem.split("-", 2)[2]
                st["incidents"].setdefault(key, {"code": key, "severity": "P0", "status": "pending", "incident_path": str(f)})
        st["env_down"] = 0 if ok else st["env_down"] + 1
        log(f"道{lane}", job.get("exp", "主线"), job.get("arm", job["tip"][:7]), "有效" if ok else ("无效（环境：" + fault + "）" if fault else "无效"), f"{secs:.0f}s")
        if SEG:
            seg_after(lane, job, ok, fault)
        elif job["kind"] == "exp" and ok:
            if job["arm"] == "base":  # 基线轮按版本存，同一基线版本的卡都能用
                st.setdefault("base_runs", {}).setdefault(base_key(job["tip"]), []).append(rd)
            else:
                r = st["exp_runs"].get(job["exp"]) or {}
                if r.get("sha") == job["tip"] and r.get("seconds", 900) == A.seconds:  # 跑的时候卡已经重做了的，不算
                    r.setdefault("card", []).append(rd)
        save()
    poke.set()


def settle():
    """testing 的卡跑满了就判输赢：win → merge，more → 加跑一次，lost → lost。只判一次。分段模式下在每段结束时判（seg_after），这里不用。"""
    if SEG:
        return
    for c in cards.units(cards.load(S), "testing"):
        if not c.get("base"):
            continue
        with L:
            r = runs_of(c)
            if any(f"/exp/{c['id']}/" in str(x) for x in busy):
                continue
            card_runs, base_runs = list(r.get("card", [])), base_pool(c)[-max(need_base(c), 2 * need(c)):]  # 基线取最近的
        if len(card_runs) < need(c) or len(base_runs) < need_base(c):
            continue
        if cards.flow().get("judge_ab", True):  # 不按统计直接判：整理日志对比报告，交审核员逐张卡判
            try:
                md, summ = abdiff.report(S, c["id"], card_runs, base_runs, A.seconds)
            except Exception as x:
                md, summ = f"报告生成出错：{type(x).__name__}: {x}", {"card_runs": card_runs, "base_runs": base_runs, "guards": []}
            rp = S / "reports" / c["id"] / "report.md"
            rp.parent.mkdir(parents=True, exist_ok=True)
            rp.write_text(md, encoding="utf-8")
            note(c["id"], status="judging", result={"outcome": "judging", **summ}, report=str(rp),
                 reason=f"跑完：卡 {len(card_runs)} 轮 vs 基线 {len(base_runs)} 轮，score_t {summ.get('base')}→{summ.get('card')}"
                        + (f"，护栏：{'；'.join(summ['guards'])}" if summ.get("guards") else "") + "，交审核员读日志判")
            log("实验", c["id"], "跑完，交审核员", summ.get("base"), "→", summ.get("card"))
            git(WS, "worktree", "remove", "--force", str(S / "variants" / f"run-{c['id']}"), check=False)
            continue
        res = cards.decide(c, base_runs, card_runs, seconds=A.seconds)
        if res["outcome"] == "more":
            more = need(c) + int(cards.flow().get("exp_extra", 2))
            note(c["id"], rounds=more, extended=True, result=res, reason=f"同方向但不显著（p={res['p']}），加跑到 {more} 轮")
            log("实验", c["id"], "两可，加跑", res["metric"], res["base"], "→", res["card"])
            continue
        win = res["outcome"] == "win"
        note(c["id"], status="merge" if win else "lost", result=res,
             reason=f"{res['metric']} {res['base']}→{res['card']} p={res['p']}" + (f"，护栏变差 {res['worse']}" if res["worse"] else ""))
        log("实验", c["id"], "赢" if win else "输", res["metric"], res["base"], "→", res["card"], "p", res["p"])
        git(WS, "worktree", "remove", "--force", str(S / "variants" / f"run-{c['id']}"), check=False)  # 基线工作区按版本共用，不删


def gate():
    env = {**os.environ, "PYTHONPATH": str(WS / "code"), "PYTHONDONTWRITEBYTECODE": "1"}
    cmds = [A.gate] if A.gate else [shlex.join([*RUNNER, "-m", "compileall", "-q", "mcagent", "tests"]),
                                    shlex.join([*RUNNER, "-m", "unittest", "discover", "-s", "tests"])]
    for c in cmds:
        r = subprocess.run(c, shell=True, cwd=WS / "code", env=env, capture_output=True, encoding="utf-8", timeout=1800)
        if r.returncode:
            return (r.stdout + r.stderr).strip()[-300:] or c
    return ""


def revert(shas, why):
    """逆序 revert，不改历史。失败就中止并留给人。"""
    for s in reversed(shas):
        r = subprocess.run(["git", "-C", str(WS), "revert", "--no-edit", s], capture_output=True, encoding="utf-8")
        if r.returncode:
            git(WS, "revert", "--abort", check=False)
            return f"自动回退失败（{why}）：{r.stderr.strip()[:150]}"
    return ""


def cherry(c):
    """把卡的提交摘到测试分支上，返回新提交列表；冲突就还原并抛错。"""
    commits = git(WS, "rev-list", "--reverse", f"{c['base']}..{c['sha']}").split()
    if not commits:
        raise RuntimeError("卡上没有提交")
    if git(WS, "status", "--porcelain"):
        raise RuntimeError("测试分支工作区不干净")
    ok, how = cards.pick(WS, commits)  # 12-04：冲突先自动试（换差分算法、放宽上下文），不行再退
    if not ok:
        raise RuntimeError(f"和当前测试分支冲突：{how[:200]}")
    if how != "直接摘上":
        log("摘卡", c.get("id"), how)
    return commits


def cherry_members(g):
    """组整体摘不上时按成员摘：组版本里每个提交的说明都以 "card: C-xxx" 开头，按成员顺序逐个摘，冲突的跳过。
    返回 (合上的成员, 退回的成员)；有认不出是谁的提交就返回 None（照旧整组退回）。"""
    rows = git(WS, "log", "--reverse", "--format=%H %s", f"{g['base']}..{g['sha']}").splitlines()
    members = list(g.get("members") or [])
    own = {m: [] for m in members}
    for row in rows:
        h, _, subj = row.partition(" ")
        m = re.match(r"card: (C-\d+)", subj)
        if not m or m.group(1) not in own:
            return None
        own[m.group(1)].append(h)
    if git(WS, "status", "--porcelain"):
        return None
    good, bad = [], []
    for m in members:
        if not own[m]:
            continue
        if not cards.pick(WS, own[m])[0]:
            bad.append(m)
        else:
            good.append(m)
    return good, bad


def hot_merge():
    """等合入的一起合：逐个摘提交（摘不上的退回重做）→ 一次门禁 → 切 hot_tip → 一起观察。
    门禁不过：马上对半拆开各自再跑门禁，几分钟内找出是谁，其余照样合进去。
    观察期变差：整批回退，下次只合一半（st["merge_cap"]），对半找出是哪一个；观察通过就恢复整批。"""
    probing = [h for h in st["hot"] if h["status"] == "probation"]
    db = cards.load(S)
    # 12-03 09:05 用户「等合入的合进去」：观察中的批只等一次——等合入的可以并进这一批一起观察（每批只并一次，免得一直并、永远观察不完）
    fold = bool(probing) and cards.flow().get("merge_during_probation", True) and not any(h.get("folded") for h in probing)
    if probing and not fold and not any(c.get("direct") for c in cards.units(db, "merge")):
        tip0 = st.get("hot_tip")
        lurk_merge(db)  # 12-03 09:40：潜伏卡不等观察期（平时走不到）；主线版本往前走了，观察改看新版本
        if st.get("hot_tip") != tip0:
            for h in probing:
                h["tip"] = st["hot_tip"]
        return
    for h in st["hot"]:  # 用户事后 /decline 的，回退；否掉其中任何一张，整批（整组）回退
        ids = [i for u in (h.get("units") or [h["id"]]) for i in [u, *((db.get(u) or {}).get("members") or [])]]
        if h["status"] in ("kept", "probation") and any((db.get(i) or {}).get("declined") for i in ids):
            undo(h, "用户否决")
            return
    st.pop("merge_single", None)  # 旧版的逐个合标记，不再用
    tip0 = st.get("hot_tip")
    lurk_merge(db)
    if st.get("hot_tip") != tip0:  # 潜伏合入让主线往前走了：观察中的批改看新版本（否则 commit==tip 等不到）
        for h in probing:
            h["tip"] = st["hot_tip"]
    db = cards.load(S)
    pend = cards.units(db, "merge")
    if probing and not fold:  # 12-03 用户「网关有关的改动直接合」：别的批在观察期时，直接上线的加急卡也照合，不排队等
        pend = [c for c in pend if c.get("direct")]
    if not pend:
        st["merge_cap"] = 0
        return
    cap = int(st.get("merge_cap") or 0) or len(pend)
    pend = pend[:cap]
    before = git(WS, "rev-parse", "HEAD")
    ok, shas = [], []

    def attempt(units):
        start = git(WS, "rev-parse", "HEAD")
        merged = []
        for c in units:
            dep = c.get("base_on")  # 12-03：在前置卡版本上写的跟进卡，前置卡没合进去之前不能单独合
            if dep and (db.get(dep) or {}).get("status") not in ("probation", "kept") and dep not in [m["id"] for m in ok + merged]:
                log("热合入", c["id"], "等", dep, "先合入")
                continue
            try:
                cherry(c)
                merged.append(c)
            except RuntimeError as x:
                part = cherry_members(c) if c.get("type") == "group" and len(c.get("members") or []) > 1 else None
                if part and part[0]:  # 12-03 09:25 用户「都改」：组整体摘不上时按成员逐个摘，只退回真冲突的那几张
                    good, bad = part
                    with cards.locked(S):
                        cards.put(S, {"id": c["id"], "members": good, "reason": f"热合入时 {'、'.join(bad)} 和测试分支冲突，退回重做，其余照合"[:300]}, "挂机")
                        for m in bad:
                            cards.put(S, {"id": m, "status": "queued", "redo": True, "keep_redo": True, "group": None, "solo": False,
                                          "reason": f"随组 {c['id']} 热合入失败（这张和测试分支冲突），要在最新版本上重做"[:400]}, "挂机")
                    c = {**c, "members": good}
                    merged.append(c)
                    log("热合入", c["id"], "按成员摘：合上", good, "退回", bad)
                    continue
                note(c["id"], status="queued", redo=True, keep_redo=True, reason=f"热合入失败，要在最新版本上重做：{x}"[:400])
                log("热合入", c["id"], "被拒：", str(x)[:120])
        if not merged:
            return True
        new = git(WS, "rev-list", "--reverse", f"{start}..HEAD").split()
        bad = gate()
        if not bad:
            ok.extend(merged)
            shas.extend(new)
            return True
        err = revert(new, "门禁不过")
        if err:
            log("热合入", [c["id"] for c in merged], "门禁不过，回退失败：", err)
            return False
        if len(merged) == 1:
            note(merged[0]["id"], status="queued", redo=True, keep_redo=True, reason=f"合到最新版本后门禁不过，要重做：{bad}"[:400])
            log("热合入", merged[0]["id"], "门禁不过，已退回")
            return True
        h = len(merged) // 2
        log("热合入", [c["id"] for c in merged], "一起合门禁不过，对半拆开各自再试")
        return attempt(merged[:h]) and attempt(merged[h:])

    attempt(pend)
    st["hot_tip"] = git(WS, "rev-parse", "HEAD")
    if not ok:
        return
    ids = [c["id"] for c in ok]
    hid = ids[0] if len(ids) == 1 else f"批-{time.strftime('%m%d%H%M')}"
    for h in probing:  # 观察中的批：主线版本往前走了，观察改看新版本（否则 commit==tip 永远等不到，12-03 踩过）
        h["tip"] = st["hot_tip"]
    if any(c.get("direct") for c in ok):  # 12-03 用户：网关有关的改动不要观察期，合入即留下
        st["hot"].append({"id": hid, "units": ids, "shas": shas, "tip": st["hot_tip"], "status": "kept", "from": len(st["episodes"]), "prev": before})
        for i in ids:
            note(i, status="kept", merged=st["hot_tip"], reason=f"热合入 {st['hot_tip'][:7]}" + (f"（和 {len(ids) - 1} 个一起）" if len(ids) > 1 else "") + "，直接上线的加急卡不观察，合入即留下")
        log("热合入", ids, "→", st["hot_tip"][:7], "，加急卡合入即留下")
        return
    if probing and fold:  # 并进正在观察的批：一起观察，变差就整批回退（回退时对半找原因）
        h0 = probing[0]
        h0.update(units=list(h0.get("units") or [h0["id"]]) + ids, shas=list(h0.get("shas") or []) + shas, folded=True)
        for i in ids:
            note(i, status="probation", merged=st["hot_tip"], reason=f"热合入 {st['hot_tip'][:7]}，并进正在观察的 {h0['id']} 一起观察 {A.probation} 轮")
        log("热合入", ids, "→", st["hot_tip"][:7], "，并进观察中的", h0["id"], "一起观察")
        return
    st["hot"].append({"id": hid, "units": ids, "shas": shas, "tip": st["hot_tip"], "status": "probation", "from": len(st["episodes"]), "prev": before})
    for i in ids:
        note(i, status="probation", merged=st["hot_tip"], reason=f"热合入 {st['hot_tip'][:7]}" + (f"（和 {len(ids) - 1} 个一起）" if len(ids) > 1 else "") + f"，观察 {A.probation} 轮")
    log("热合入", ids, "→", st["hot_tip"][:7], "，下一轮生效，观察", A.probation, "轮")


def undo(h, why):
    err = revert(h["shas"], why)
    units = h.get("units") or [h["id"]]
    if err:
        h["status"] = "stuck"
        for u in units:
            note(u, revert_error=err)
        log(h["id"], err)
        return
    h["status"], st["hot_tip"] = "reverted", git(WS, "rev-parse", "HEAD")
    st["env_down"] = 0  # 之前的无效轮是坏版本造成的，不算环境问题
    if len(units) > 1 and why != "用户否决":  # 一批里不知道是谁：回到等合入，下次只合一半，对半找出变差的那个
        st["merge_cap"] = max(1, len(units) // 2)
        for u in units:
            note(u, status="merge", reason=f"和别的一起合入后变差（{why}），逐个重合找原因"[:300])
    else:
        for u in units:
            note(u, status="reverted", reason=why)
    log("自动回退", h["id"], units, "：", why)


def merger_loop():
    """热合入线程：跑门禁时各道照常打，通过了才切 hot_tip。只有它会动测试分支。"""
    while True:
        poke.wait(10)
        poke.clear()
        try:
            settle()
            probation()
            lurk_retire()
            lurk_sync()
            hot_merge()
            update_verified()
            with L:
                save()
        except Exception as x:
            log("热合入线程出错：", type(x).__name__, x)
        if (S / "STOP").exists() and not any(t.is_alive() for t in ts):
            return


def probation():
    h = next((h for h in st["hot"] if h["status"] == "probation"), None)
    if not h:
        return
    db_direct = cards.load(S)
    direct_now = [u for u in h.get("units") or [h["id"]] if (db_direct.get(u) or {}).get("direct")]
    if direct_now:  # 12-03 用户「跳过观察段」：批里有直接上线的加急卡就不等主线跑一段，合入即留下，有问题看日志往前修
        h["status"] = "kept"
        st["merge_cap"] = 0
        for u in h.get("units") or [h["id"]]:
            note(u, status="kept", reason=f"直接上线的卡（{'、'.join(direct_now)}）合入即留下，不等观察段（12-03 用户要求）")
        log(h["id"], "含直接上线的卡", direct_now, "，跳过观察段，直接留下")
        return
    n_prob = int(fget("probation", A.probation))  # 12-03 用户「跳过观察期」：实时读 flow，改了不用重启
    if n_prob <= 0:  # flow.json probation=0（12-01 用户要求）：判留下的合入后不观察，直接留下
        h["status"] = "kept"
        st["merge_cap"] = 0
        for u in h.get("units") or [h["id"]]:
            note(u, status="kept", reason="免观察（flow.json probation=0），合入即留下")
        log(h["id"], "免观察，直接留下")
        return
    with L:
        eps = list(st["episodes"])
    after = [e for e in eps if e["commit"] == h["tip"]]
    crash = [e for e in after if not e["valid"] and not e.get("env")]  # 网关/服务器坏了的轮不算代码跑崩
    base_bad = [e for e in eps if e["commit"] != h["tip"]][-6:]
    if len(crash) >= 2 and len(crash) > len(after) / 2 and base_bad and sum(not e["valid"] for e in base_bad) <= len(base_bad) / 3:
        return undo(h, f"热合入后 {len(crash)}/{len(after)} 轮跑不起来")
    good = [e["run_dir"] for e in after if e["valid"]]
    if len(good) < n_prob:
        return
    prev = [e["run_dir"] for e in eps if e["valid"] and e["commit"] == h["prev"]][-max(6, n_prob):]
    db0 = cards.load(S)
    direct = [u for u in h.get("units") or [h["id"]] if (db0.get(u) or {}).get("direct")]
    if direct:  # 12-03 用户：直接上线的卡不按分数自动回退，只和以前比、看自己日志查问题，有问题往前修
        log(h["id"], "直接上线的卡", direct, "观察期只看跑不跑得起来，不按分数回退")
        prev = []
    if len(prev) >= 4:
        con = sqlite3.connect(MAIN_DB)
        for metric, worse in (("goals_per_h", lambda b, x: x <= 0.6 * b), ("death_rate", lambda b, x: x >= 2 * b and x - b >= 2)):
            b, x, p = gamelog.compare(con, metric, list(good), list(prev))  # 反过来比：检验旧版更好
            if worse(x, b) and p < 0.05:
                con.close()
                return undo(h, f"{metric} 变差 {x:.1f}→{b:.1f} (p={p:.3f})")
        con.close()
    h["status"] = "kept"
    st["merge_cap"] = 0  # 观察通过：下次恢复整批合
    for u in h.get("units") or [h["id"]]:
        note(u, status="kept", reason=f"观察期 {len(good)} 轮无明显变差")
    log(h["id"], "观察期通过")


# ---------- 网关看护（12-02 用户要求）：网关 54 小时涨到 8GB 崩过一次，原因还没抓到 ----------
# 每 gw_sample_seconds 秒把网关进程内存记进 <会话>/gateway_mem.jsonl（下次涨起来时能对上当时发生了什么）；
# 超过 gw_restart_mb：各道不再开新段，等正在跑的段都跑完，重启网关再接着跑（bot 自己重连）。等超过 gw_drain_minutes 就不等了。
GW = {"drain": False, "since": 0.0}
IN_PLAY = set()


def gw_pid():
    port = urlsplit(A.base_url).port or 80
    out = subprocess.run(["ss", "-ltnpH", f"sport = :{port}"], capture_output=True, encoding="utf-8").stdout
    m = re.search(r"pid=(\d+)", out)
    return int(m.group(1)) if m else None


def gw_rss(pid):
    try:
        return int(re.search(r"VmRSS:\s+(\d+)", Path(f"/proc/{pid}/status").read_text())[1]) // 1024
    except (OSError, TypeError):
        return None


def gw_up(timeout=3):
    """网关在不在。12-03 换官方网关 1.3.27 后没有 /healthz（回 404 unknown_api），有 HTTP 回应就算在。"""
    u = urlsplit(A.base_url)
    try:
        with urllib.request.urlopen(f"{u.scheme}://{u.netloc}/healthz", timeout=timeout) as r:
            try:
                return json.load(r)
            except ValueError:
                return {}
    except urllib.error.HTTPError:
        return {}
    except Exception:
        return None


def gw_ok():
    return gw_up()


def gw_dir():
    """网关目录：flow.json gw_dir（12-03 起官方网关 aiamc/mc-agent-api-upstream）；没写就用队里的本地网关。"""
    d = str(cards.flow().get("gw_dir") or "").strip()
    return Path(d) if d else REPO / "tools" / "local-api-bridge"


def gw_restart(pid, why):
    """停掉旧网关、照 go.sh 的办法在 tern 后台会话里开新的，等它能用。"""
    log(f"重启网关（{why}）")
    if pid:
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            pass
        for _ in range(30):
            if gw_pid() is None:
                break
            time.sleep(1)
        else:
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass
            time.sleep(2)
    d = gw_dir()
    r = subprocess.run(["tern", "new", "tab", os.environ.get("AIAMC_TERN", "AIAMC") + "-后台", "--cwd", str(d), "--keep-open", "--", "fish", "-lc", "npm start"],
                       capture_output=True, encoding="utf-8")
    if r.returncode:  # tern 不在就直接后台起
        subprocess.Popen(["npm", "start"], cwd=d, stdout=open(S / "gateway.log", "a"), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
    for _ in range(60):
        if gw_ok():
            log("网关重启好了")
            return True
        time.sleep(1)
    log("网关重启后 60 秒还连不上，看 tern 后台会话或", S / "gateway.log")
    return False


def gw_loop():
    last = 0.0
    while not (S / "STOP").exists():
        try:
            f = cards.flow()
            every, lim, wait = float(f.get("gw_sample_seconds", 300)), float(f.get("gw_restart_mb", 3000)), float(f.get("gw_drain_minutes", 45))
            pid = gw_pid()
            rss = gw_rss(pid) if pid else None
            if time.time() - last >= every:
                last = time.time()
                h = gw_ok() or {}
                with open(S / "gateway_mem.jsonl", "a", encoding="utf-8") as fp:
                    fp.write(json.dumps({"t": time.strftime("%F %T"), "pid": pid, "rss_mb": rss, "bots": len(h.get("active_bots") or []),
                                         "ready": sum(1 for b in h.get("active_bots") or [] if b.get("ready")), "in_play": len(IN_PLAY),
                                         "env_down": st.get("env_down"), "tip": st.get("hot_tip", "")[:7], "drain": GW["drain"]}, ensure_ascii=False) + "\n")
            if rss and lim > 0 and rss > lim and not GW["drain"]:
                GW.update(drain=True, since=time.time())
                log(f"网关内存 {rss}MB 超过 {lim:.0f}MB：各道跑完这一段先不开新段，都停下后重启网关")
            if GW["drain"] and (not IN_PLAY or time.time() - GW["since"] > 60 * wait):
                gw_restart(pid, f"内存 {rss}MB" + ("" if not IN_PLAY else f"，等了 {wait:.0f} 分钟还有 {len(IN_PLAY)} 道没跑完，不等了"))
                GW["drain"] = False
        except Exception as x:
            log("网关看护出错：", type(x).__name__, x)
        time.sleep(5)


def lane_loop(lane):
    while not (S / "STOP").exists():
        job = None
        while GW["drain"] and not (S / "STOP").exists():  # 网关等着重启：这条道先不开新段
            time.sleep(5)
        IN_PLAY.add(lane)
        try:
            job = next_job(lane)
            if job is None:  # 分段模式：这条道停着等卡修好（号在线下，局面不动）
                IN_PLAY.discard(lane)
                time.sleep(30)
                continue
            secs = play(lane, job)
            busy.discard(job["dir"])
            JOBS.pop(job["dir"], None)
            finish(lane, job, secs)
        except Exception as x:  # 一条道出错不能拖垮整个挂机
            if job:
                busy.discard(job["dir"])
                JOBS.pop(job["dir"], None)
            log(f"道{lane} 出错：", type(x).__name__, x)
            time.sleep(5)
        finally:
            IN_PLAY.discard(lane)
        # 连续无效多半是环境坏了，退避；但换了版本（比如坏版本刚被回退）或别的道跑通了就立刻醒
        wait, tip = min(300, 20 * max(0, st["env_down"] - 2 * A.lanes)), st["hot_tip"]
        for _ in range(int(wait)):
            if (S / "STOP").exists() or st["hot_tip"] != tip or st["env_down"] == 0:
                break
            time.sleep(1)


def bye(*_):
    raise KeyboardInterrupt


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, bye)  # 关终端、kill 都当 ctrl-c：让 bot 下线再走
    signal.signal(signal.SIGHUP, bye)
    signal.signal(signal.SIGINT, bye)
    (S / "STOP").unlink(missing_ok=True)
    save()
    # 12-04：主线道条数（main_lanes）加了以后，原来是实验道、现在成了主线道的道：它上次测的单位和停等记录放掉，单位回 A/B 队列让实验道接着测
    for _k in [k for k in (st.get("seg_unit") or {}) if int(k) < MAIN or int(k) >= A.lanes]:
        log(f"道{_k} 现在是主线道（或已不在道数内），放回它在测的 {st['seg_unit'][_k].get('id')}")
        st["seg_unit"].pop(_k, None)
    for _k in [k for k in (st.get("parked") or {}) if int(k) < MAIN or int(k) >= A.lanes]:
        st["parked"].pop(_k, None)
    log(f"挂机开始：{A.lanes} 道（主线 {MAIN} 条），主线 {st['hot_tip'][:7]}，停止用 touch {S / 'STOP'}")
    ts = [threading.Thread(target=lane_loop, args=(i,)) for i in range(max(1, A.lanes))]
    for t in ts:
        t.start()
    mt = threading.Thread(target=merger_loop)
    mt.start()
    threading.Thread(target=gw_loop, daemon=True).start()
    poke.set()
    try:
        for t in ts:
            t.join()
    except KeyboardInterrupt:
        CUT.append(1)
        (S / "STOP").write_text("ctrl-c", encoding="utf-8")
        log("等各道收尾…")
        for p in CHILD.values():
            if p.poll() is None:
                stop(p)
        for t in ts:
            t.join()
    poke.set()
    mt.join()
    save()
    log("挂机结束")
