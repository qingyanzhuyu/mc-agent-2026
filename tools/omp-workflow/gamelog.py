#!/usr/bin/env python3
"""把挂机日志变成可查询的游戏数据库，并自动找"哪种处境吃亏"。只读日志，不连游戏，不调模型。

  gamelog.py build  --db g.sqlite <run目录>...     建索引
  gamelog.py report --db g.sqlite                 处境对照表 + 信号
  gamelog.py recur  --db g.sqlite [最近轮数]        同一错误连续几轮的走势
  gamelog.py loss   --db g.sqlite                 损失账本：时间和死亡归因，含"不明"
  gamelog.py const  --db g.sqlite [仓库目录]        从没变过 / 从没试过的因素
  gamelog.py moves  --db g.sqlite                 移动成功率（按起点处境）与死磕目标
  gamelog.py sql    --db g.sqlite "select ..."     只读查询（最多 200 行）

表：runs / state(每次 status) / act(动作) / obs(观察耗时) / ev(受伤、死亡等) / skill / death / mv(移动案例)
注意：http_tape 的 t 是调用结束时间，mv.t0 已换算成起点；move_to 的 network 多为客户端读超时，记作 read_timeout
"""
import argparse
import bisect
import json
import math
import random
import re
import sqlite3
from pathlib import Path

OBSERVE = {"status", "events", "get_block", "get_entities", "find_blocks", "inventory", "advancements", "blocks"}
SURFACE_Y = 58


def rows(p):
    try:
        with open(p, encoding="utf-8") as f:
            for line in f:
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue
    except OSError:
        return


def bucket(dist, dy, water):
    if dist is None:
        return "实体目标"
    d = "<4" if dist < 4 else "4-16" if dist < 16 else "16-32" if dist < 32 else ">=32"
    h = "" if dy is None else "升" if dy >= 2 else "降" if dy <= -2 else "平"
    return d + h + ("/水" if water else "")


def clock_offset(tl, calls):
    """timeline 的 elapsed_s 起点早于 run_start.t，直接相加会晚约 1 秒（个别轮 16 秒）。
    用两份日志里都只出现一次的同坐标 dig/place 配对，取中位数；配不上就用 1.09（56 轮的中位数）。"""
    t0, d = tl[0].get("t") or 0, []
    for r in tl:
        if r["event"] == "step" and r.get("op") in ("dig", "place"):
            ts = calls.get((r["op"], json.dumps((r.get("record") or {}).get("pos"))))
            if ts and len(ts) == 1:
                d.append(t0 + (r.get("elapsed_s") or 0) - ts[0])
    return sorted(d)[len(d) // 2] if len(d) >= 5 else 1.09


def build(db, dirs, quiet=False):
    c = sqlite3.connect(db)
    c.executescript("""
    create table if not exists runs(run primary key, commit_id, source, t0, hours, goals);
    create table if not exists obs(run,path,n,s);
    create table if not exists mv(run,t0,t1,ms,code,msg,x,y,z,tx,ty,tz,dist,dy,water,ground,is_day,bucket,skill);
    create table if not exists state(run,t,dt,dim,is_day,tod,y,x,z,hp,hp_loss,food,armor,biome,hostile,hostile_dist);
    create table if not exists act(run,t,path,ok,code,ms,thread);
    create table if not exists ev(run,t,type,damage,source,entity);
    create table if not exists skill(run,t,skill,outcome,dur,error);
    create table if not exists death(run,t,x,y,z,is_day,dim,killer,last_skill,unique(run,t));""")
    for d in dirs:
        run = str(Path(d).resolve())
        if c.execute("select 1 from runs where run=?", (run,)).fetchone():
            continue
        st, ev, seen, mvs, obs, calls = [], [], set(), [], {}, {}
        for r in rows(Path(d) / "http_tape.jsonl"):
            p, ok, res = r.get("path"), bool(r.get("ok")), r.get("result")
            if p in OBSERVE and r.get("thread") == "main":
                n, s = obs.get(p, (0, 0.0))
                obs[p] = (n + 1, s + (r.get("ms") or 0) / 1000)
            if p in ("dig", "place") and r.get("thread") == "main":
                calls.setdefault((p, json.dumps((r.get("body") or {}).get("pos"))), []).append(r["t"])
            if p == "status" and ok and res and res.get("ready"):
                st.append((r["t"], res))
            elif p == "events" and ok:
                for e in (res or {}).get("events", []):
                    k = (e.get("seq"), e.get("t"))
                    if k in seen or e.get("type") not in ("hurt", "death", "spawn"):
                        continue
                    seen.add(k)
                    ev.append((run, (e.get("t") or 0) / 1000, e["type"], e.get("damage"), e.get("source"),
                               (e.get("source_entity") or {}).get("name")))  # 不用 likely_attacker：只是附近的怪
            elif p and p not in OBSERVE:
                e = None if ok else (r.get("error") or r.get("code") or res)
                msg = str((e or {}).get("message", "")) if isinstance(e, dict) else ""
                code = e.get("code") if isinstance(e, dict) else e and str(e)[:60]
                if code == "network" and "Read timed out" in msg:
                    code = "read_timeout"
                c.execute("insert into act values(?,?,?,?,?,?,?)",
                          (run, r["t"], p, ok, code, r.get("ms"), r.get("thread")))
                if p == "move_to":
                    mvs.append((r, code, msg))
        tl = list(rows(Path(d) / "timeline.jsonl"))
        if len(st) < 10 or not tl:
            c.execute("insert into runs values(?,?,?,?,?,?)", (run, None, "too_short", None, 0, 0))
            continue
        for (t, a), (t2, b) in zip(st, st[1:]):
            dt = t2 - t
            if not 0 < dt <= 30:
                continue  # 断流的空档不计入暴露时间
            h = a.get("nearest_hostile") or {}
            x, y, z = a["pos"]
            c.execute("insert into state values(" + ",".join("?" * 16) + ")",
                      (run, t, dt, a.get("dimension"), a.get("is_day"), a.get("time_of_day"), y, x, z, a.get("health"),
                       max(0, (a.get("health") or 0) - (b.get("health") or 0)), a.get("food"), a.get("armor_points"),
                       a.get("biome"), h.get("name"), h.get("dist")))
        c.executemany("insert into ev values(?,?,?,?,?,?)", ev)
        T, t0, cur, last = [x[0] for x in st], (tl[0].get("t") or st[0][0]) - clock_offset(tl, calls), None, None
        hours = sum(b[0] - a[0] for a, b in zip(st, st[1:]) if 0 < b[0] - a[0] <= 30) / 3600
        g = [len(r.get("goals_reached") or []) for r in rows(Path(d) / "progress_curve.jsonl")]
        c.execute("insert into runs values(?,?,?,?,?,?)", (run, (tl[0].get("git") or {}).get("commit"), tl[0].get("source"),
                                                         t0, hours, max(g) - g[0] if g else 0))
        c.executemany("insert into obs values(?,?,?,?)", [(run, k, n, s) for k, (n, s) in obs.items()])
        for r in tl:
            t = t0 + (r.get("elapsed_s") or 0)
            if r["event"] == "skill_start":
                cur = (r["skill"], t)
            elif r["event"] == "skill_end" and cur:
                c.execute("insert into skill values(?,?,?,?,?,?)",
                          (run, cur[1], cur[0], r.get("outcome"), t - cur[1], r.get("error_msg")))
                last, cur = cur[0], None
            elif r["event"] == "death_recovered":
                # death_recovered 是复活后才记的；真正的死亡时刻取此前 60 秒内最近一次 death 事件
                real = [e[1] for e in ev if e[2] == "death" and t - 60 <= e[1] <= t + 1]
                t = max(real) if real else t
                a = st[max(0, bisect.bisect_right(T, t - 0.5) - 1)][1]
                hit = [e for e in ev if e[2] == "hurt" and t - 20 <= e[1] <= t + 1]
                killer = (hit[-1][5] or hit[-1][4] or "来源未知") if hit else None
                p = r.get("death_pos") or [None] * 3
                c.execute("insert or ignore into death values(?,?,?,?,?,?,?,?,?)",
                          (run, t, *p, a.get("is_day"), a.get("dimension"), killer, cur[0] if cur else last))
        sk = sorted(c.execute("select t,t+dur,skill from skill where run=?", (run,)))
        for r, code, msg in mvs:
            b, t1 = r.get("body") or {}, r["t"]
            ts = t1 - (r.get("ms") or 0) / 1000
            j = bisect.bisect_right(T, ts + 0.01) - 1
            if j < 0:
                continue
            a = st[j][1]
            x, y, z = a["pos"]
            tx, ty, tz = b.get("x"), b.get("y"), b.get("z")
            dist = math.hypot(tx - x, tz - z) if tx is not None and tz is not None else None
            dy = ty - y if ty is not None else None
            c.execute("insert into mv values(" + ",".join("?" * 19) + ")",
                      (run, ts, t1, r.get("ms"), "ok" if r.get("ok") else code, msg[:60], x, y, z, tx, ty, tz, dist, dy,
                       bool(a.get("in_water")), bool(a.get("on_ground")), a.get("is_day"), bucket(dist, dy, a.get("in_water")),
                       next((s for s0, s1, s in reversed(sk) if s0 - 0.2 <= (ts + t1) / 2 <= s1 + 0.2), None)))
    c.execute("create index if not exists i_state on state(run,t)")
    c.commit()
    if quiet:
        return c.close()
    print(c.execute("select count(*),sum(source!='too_short') from runs").fetchone(), "runs 总数/可用")


def poisson_p(d1, h1, d0, h0):
    """暴露时间归一后，d1 偏高的单侧概率。"""
    n, p = d1 + d0, h1 / (h1 + h0)
    return sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(d1, n + 1))


def report(c):
    S = f"case when is_day then '白天' else '夜晚' end||case when y>={SURFACE_Y} then '地表' else '地下' end"
    W = "dim='overworld'"
    exp = {k: (h, hp) for k, h, hp in c.execute(f"select {S},sum(dt)/3600,sum(hp_loss) from state where {W} group by 1")}
    dth = dict(c.execute(f"select {S},count(*) from death where {W} group by 1"))
    print("== 处境（主世界）==\n处境\t小时\t死亡\t死亡/h\t掉血/h")
    for k, (h, hp) in sorted(exp.items()):
        print(f"{k}\t{h:.2f}\t{dth.get(k, 0)}\t{dth.get(k, 0) / h:.1f}\t{hp / h:.0f}")
    print("== 信号（某处境死亡率 vs 其余处境；p 未做多重比较校正）==")
    for k, (h, _) in exp.items():
        d1, h0, d0 = dth.get(k, 0), sum(v[0] for q, v in exp.items() if q != k), sum(v for q, v in dth.items() if q != k)
        if h < 0.5 or h0 < 0.5 or d1 + d0 < 5:
            continue
        rr, p = (d1 / h) / max(d0 / h0, 1e-9), poisson_p(d1, h, d0, h0)
        if rr >= 1.5 and p < 0.05:
            print(f"!! {k}: 死亡率是其余处境的 {rr:.1f} 倍 (p={p:.4f})")
    total = sum(h for h, _ in exp.values()) * 3600
    print("== 接口失败耗时（占总时长）==")
    for path, code, n, s in c.execute("""select path,code,count(*),sum(ms)/1000 from act where not ok
                                         group by 1,2 having sum(ms)/1000>? order by 4 desc limit 8""", (total * 0.01,)):
        print(f"{path}:{code}\t{n} 次\t{s:.0f}s\t{s / total:.1%}")
    print("== 死前最后伤害来源 ==")
    for r in c.execute("""select case when is_day then '白天' else '夜晚' end,coalesce(killer,'(死前20秒无受伤记录)'),count(*)
                          from death group by 1,2 order by 3 desc limit 12"""):
        print(*r, sep="\t")
    print("== 夜晚实际在做什么（技能耗时）==")
    q = """select k.skill,sum(k.dur),count(*),avg(k.outcome!='completed') from skill k where (select is_day from state s
           where s.run=k.run and s.t<=k.t order by s.t desc limit 1)=0 group by 1 order by 2 desc limit 8"""
    R = c.execute(q).fetchall()
    tot = sum(r[1] for r in R) or 1
    for s, d, n, f in R:
        print(f"{s}\t{d / tot:.0%}\t{n} 次\t未完成 {f:.0%}")


def norm(s):
    return re.sub(r"-?\d+(\.\d+)?", "#", s or "")[:60]


def recur(c, window):
    """同一错误签名在连续几轮里的走势。只看有效时长 >=5 分钟的轮次。"""
    R = [r[0] for r in c.execute("select run from runs where hours>=0.083 order by t0")][-window:]
    if len(R) < 3:
        return print("有效轮次不足 3 轮，不下复发结论")
    idx, sig = {r: i for i, r in enumerate(R)}, {}

    def add(key, run, loss):
        if run in idx:
            s = sig.setdefault(key, {})
            n, v = s.get(idx[run], (0, 0.0))
            s[idx[run]] = (n + 1, v + loss)
    for run, code, b, ms in c.execute("select run,code,bucket,ms from mv where code not in('ok','busy','dead')"):
        add(f"移动|{code}|{b}", run, ms / 1000)
    for run, s, o, e, d in c.execute("select run,skill,outcome,error,dur from skill where outcome!='completed'"):
        add(f"技能|{s}|{o}|{norm(e)}", run, d)
    for run, k, d, y in c.execute("select run,killer,is_day,y from death"):
        add(f"死亡|{k or '不明'}|{'白天' if d else '夜晚'}|{'地表' if (y or 0) >= SURFACE_Y else '地下'}", run, 60.0)
    H = dict(c.execute("select run,hours from runs"))
    n, out = len(R), []
    for key, s in sig.items():
        on = [i in s for i in range(n)]
        best = cur = 0
        for v in on:
            cur = cur + 1 if v else 0
            best = max(best, cur)
        gap = any(on[:i].count(True) and not any(on[i:i + 3]) and any(on[i + 3:]) for i in range(1, n - 3))
        half = n // 2
        rate = [sum(s[i][1] for i in rg if i in s) / max(sum(H[R[i]] for i in rg), 1e-9) for rg in (range(half), range(half, n))]
        if sum(on) < 2:
            continue
        kind = ("消退" if not any(on[-3:]) else "复发" if gap and on[-1] else "持续" if best >= 3 and sum(on[-3:]) >= 2 else "零星")
        if kind == "持续" and rate[1] < 0.5 * rate[0]:
            kind = "持续但下降"
        out.append((sum(v for _, v in s.values()), kind, key, sum(on), best, rate))
    out.sort(reverse=True)
    print(f"最近 {n} 轮；损失=耗时秒（死亡每次按 60 秒计，只用于排序）\n类型\t出现轮数\t最长连续\t损失s\t前半s/h→后半s/h\t签名")
    for loss, kind, key, k, b, r in out[:25]:
        print(f"{kind}\t{k}/{n}\t{b}\t{loss:.0f}\t{r[0]:.0f}→{r[1]:.0f}\t{key}")
    cross = {}
    for _, kind, key, *_ in out:
        if key.startswith("技能|") and kind in ("持续", "复发"):
            _, s, o, e = key.split("|", 3)
            cross.setdefault((o, e), set()).add(s)
    mvk = {}
    for run, code, s in c.execute("select run,code,skill from mv where skill is not null and code not in('ok','busy','dead','interrupted')"):
        if run in idx:
            mvk.setdefault(code, set()).add(s)
    for code, k in sorted((x, len(v)) for x, v in mvk.items()):
        if k >= 3:
            print(f"?? 线索：移动 {code} 出现在 {k} 个技能里（同一错误码不等于同一根因，要先证明）")
    for (o, e), ss in cross.items():
        if len(ss) >= 3:
            print(f"?? 线索：{o}|{e} 出现在 {len(ss)} 个技能里（{'、'.join(sorted(ss)[:5])}） （先证明同一根因）")


def loss(c):
    total = c.execute("select sum(hours)*3600 from runs").fetchone()[0] or 1
    print(f"总时长 {total / 3600:.2f}h（主线程串行耗时归因）")
    used = 0
    for name, s in c.execute("""select path||case when ok then ' 成功' else ' 失败:'||coalesce(code,'?') end,sum(ms)/1000 from act
                                where thread='main' group by 1 having sum(ms)/1000>? order by 2 desc""", (total * 0.005,)):
        used += s
        print(f"{name}\t{s:.0f}s\t{s / total:.1%}")
    o = c.execute("select sum(s) from obs").fetchone()[0] or 0
    used += o
    print(f"观察类接口\t{o:.0f}s\t{o / total:.1%}\n不明（等待/思考/未记录/小项）\t{total - used:.0f}s\t{(total - used) / total:.1%}")
    n, u = c.execute("select count(*),sum(killer is null) from death").fetchone()
    print(f"死亡 {n} 次，死因不明 {u or 0} 次")


def const(c, repo):
    for col in ("armor", "dim", "is_day", "food", "biome"):
        v = c.execute(f"select {col},sum(dt)/3600 from state group by 1 order by 2 desc limit 3").fetchall()
        if len(v) == 1:
            print(f"!! {col} 全程只有一个值：{v[0][0]}（{v[0][1]:.1f}h）→ 没有对照，不能从日志判断它的作用")
    api = {"move_to", "dig", "place", "interact", "use_item", "attack", "shoot", "craft", "equip", "posture", "control", "look", "drop"}
    print("从没调用过的动作接口:", sorted(api - {r[0] for r in c.execute("select distinct path from act")}) or "无")
    if repo:
        names = set()
        for f in (Path(repo) / "code/mcagent").rglob("*.py"):
            if "logs" not in f.parts:
                names |= set(re.findall(r'@register\b[\s\S]{0,2500}?\n\s+name\b[^=\n]*=\s*["\'](\w+)["\']', f.read_text(encoding="utf-8")))
        never = sorted(names - {r[0] for r in c.execute("select distinct skill from skill")})
        print(f"注册技能 {len(names)} 个，日志里从没启动过 {len(never)} 个:", "、".join(never[:40]))


def moves(c):
    print("起点处境\t次数\t成功\t无路\t卡住\t读超时\t失败耗时s")
    for r in c.execute("""select bucket,count(*),avg(code='ok'),avg(code='path_not_found'),avg(code='stalled'),avg(code='read_timeout'),
                          sum(case when code='ok' then 0 else ms end)/1000 from mv where code not in('busy','dead','interrupted')
                          group by 1 having count(*)>=25 order by 1"""):
        print(f"{r[0]}\t{r[1]}\t{r[2]:.0%}\t{r[3]:.0%}\t{r[4]:.0%}\t{r[5]:.0%}\t{r[6]:.0f}")
    k, n, s = c.execute("""select count(*),sum(n),sum(s) from (select count(*) n,sum(ms)/1000 s from mv where tx is not null
        and code not in('busy','dead') group by run,tx,ty,tz having count(*)>=3 and sum(code='ok')=0)""").fetchone()
    print(f"死磕目标（>=3 次从没成功）：{k} 个，{n or 0} 次，{s or 0:.0f}s")


METRICS = {  # 名称: (方向, 分子 SQL, 分母 SQL)，都按 run 取值，pooled = Σ分子/Σ分母
    "death_rate": (-1, "select count(*) from death where run=?", "select hours from runs where run=?"),
    "night_death_rate": (-1, "select count(*) from death where run=? and is_day=0", "select sum(dt)/3600 from state where run=? and is_day=0"),
    "hp_rate": (-1, "select sum(hp_loss) from state where run=?", "select hours from runs where run=?"),
    "goals_per_h": (1, "select goals from runs where run=?", "select hours from runs where run=?"),
    "move_ok": (1, "select sum(code='ok') from mv where run=?", "select count(*) from mv where run=? and code not in('busy','dead','interrupted')"),
    "move_fail_share": (-1, "select sum(ms)/3600000 from mv where run=? and code!='ok'", "select hours from runs where run=?"),
}


def compare(c, metric, base, var, perms=4000):
    """整轮打乱标签的置换检验：返回 (基线值, 方案值, 单侧 p)。"""
    sign, qn, qd = METRICS[metric]
    val = {r: ((c.execute(qn, (r,)).fetchone() or [0])[0] or 0, (c.execute(qd, (r,)).fetchone() or [0])[0] or 0) for r in base + var}

    def pooled(rs):
        d = sum(val[r][1] for r in rs)
        return sum(val[r][0] for r in rs) / d if d else 0.0
    b, v = pooled(base), pooled(var)
    allr, rng, hit = base + var, random.Random(0), 0
    for _ in range(perms):
        rng.shuffle(allr)
        hit += sign * (pooled(allr[len(base):]) - pooled(allr[:len(base)])) >= sign * (v - b) - 1e-12
    return b, v, (hit + 1) / (perms + 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("build", "report", "recur", "loss", "const", "moves", "sql"))
    ap.add_argument("--db", required=True)
    ap.add_argument("rest", nargs="*")
    a = ap.parse_args()
    if a.cmd == "build":
        return build(a.db, a.rest)
    con = sqlite3.connect(f"{Path(a.db).resolve().as_uri()}?mode=ro", uri=True)
    if a.cmd == "sql":
        cur = con.execute(a.rest[0])
        print(*[d[0] for d in cur.description], sep="\t")
        for r in cur.fetchmany(200):
            print(*r, sep="\t")
    elif a.cmd == "recur":
        recur(con, int(a.rest[0]) if a.rest else 12)
    elif a.cmd == "const":
        const(con, a.rest[0] if a.rest else None)
    else:
        {"report": report, "loss": loss, "moves": moves}[a.cmd](con)


if __name__ == "__main__":
    main()
