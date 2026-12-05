#!/usr/bin/env python3
"""A/B 日志对比：把卡版本和基线（同版本主线）的几轮日志整理成一份报告，交给审核员逐张卡判。不调模型。
  abdiff.py <会话目录> <卡号或组号> --card <轮目录>... --base <轮目录>... [--out 报告路径]
也由 soak.py 直接调用 report()。报告里有：总分与里程碑时间、多拿/少拿的计分项、每个技能的次数/成败/耗时、
失败原因前几名（标出卡这边新出现的）、异常包、程序护栏、每张成员卡改了哪些文件（完整 diff 另存文件）。
"""
import argparse
import collections
import json
import re
import subprocess
import sys
from pathlib import Path

import cards


def norm(s):
    return re.sub(r"-?\d+(\.\d+)?", "#", str(s or ""))[:90]


def run_stats(d, seconds, win=None):
    d = Path(d)
    sc = cards.run_score(d, seconds, win)
    skills = collections.defaultdict(lambda: {"n": 0, "ok": 0, "fail": 0, "cut": 0, "secs": 0.0})
    fails, objs, goals, start, end = collections.Counter(), collections.Counter(), {}, {}, {}
    for e in cards.rows(d / "timeline.jsonl"):
        ev = e.get("event")
        if win and (e.get("elapsed_s") or 0) < win[0]:
            continue
        if win and (e.get("elapsed_s") or 0) > win[1]:
            break
        if ev == "skill_start":
            start = e
        elif ev == "skill_end":
            k = e.get("skill") or "?"
            s = skills[k]
            s["n"] += 1
            if e.get("outcome") == "completed":
                s["ok"] += 1
            elif e.get("outcome") == "budget_stopped":  # 12-03 用户同意（原 C-265）：段末/预算到点被截断的单列，不算成也不算败
                s["cut"] += 1
            else:
                s["fail"] += 1
                fails[f"{k}|{e.get('outcome')}|{norm(e.get('error_msg'))}"] += 1
            if start.get("skill") == k:
                s["secs"] += max(0.0, (e.get("elapsed_s") or 0) - (start.get("elapsed_s") or 0))
        elif ev == "objective_decision":
            objs[f"{e.get('goal_id')}({e.get('trigger')})"] += 1
        elif ev == "run_end":
            end = e
            goals = {k: v for k, v in (e.get("goals_reached") or {}).items() if isinstance(v, (int, float))}
    inc = collections.Counter(p.stem.split("-", 2)[-1] for p in (d / "incidents").glob("INC-*.json"))
    return {"dir": str(d), "score": sc["score"], "score_t": sc["score_t"], "adv": sc["adv"], "got": sc["got"], "got_new": sc.get("got_new", sc["got"]), "deaths": sc["deaths"],
            "pre": sc.get("pre", 0.0), "gain": sc.get("gain", sc["score"]), "gain_t": sc.get("gain_t", sc["score_t"]),
            "goals": goals, "skills": dict(skills), "fails": fails, "objs": objs, "inc": inc, "stop": end.get("stop_reason")}


def side(runs):
    n = max(1, len(runs))
    sk = collections.defaultdict(lambda: {"n": 0, "ok": 0, "fail": 0, "cut": 0, "secs": 0.0})
    for r in runs:
        for k, v in r["skills"].items():
            for a in v:
                sk[k][a] += v[a]
    goals = collections.defaultdict(list)
    for r in runs:
        for g, t in r["goals"].items():
            goals[g].append(t)
    return {"n": len(runs), "score": sum(r["score"] for r in runs) / n, "score_t": sum(r["score_t"] for r in runs) / n,
            "adv": sum(r["adv"] for r in runs) / n, "deaths": sum(r["deaths"] for r in runs) / n,
            "pre": sum(r["pre"] for r in runs) / n, "gain": sum(r["gain"] for r in runs) / n, "gain_t": sum(r["gain_t"] for r in runs) / n,
            "got": collections.Counter(a for r in runs for a in r["got"]), "goals": goals,
            "skills": {k: {a: v[a] / n for a in v} for k, v in sk.items()},
            "fails": sum((r["fails"] for r in runs), collections.Counter()), "objs": sum((r["objs"] for r in runs), collections.Counter()),
            "inc": sum((r["inc"] for r in runs), collections.Counter())}


def guards(c, b, seg=None):
    """程序护栏：明显更差就标出来。审核员看到护栏没过，只能留下确信不是祸首的卡。
    分段模式比的是本段新拿的分和本段死亡（和同阶段的基线段比）；污染段（上一段的卡出过事）不算护栏。"""
    out = []
    if seg is not None:
        if seg.get("guard"):
            out.append(f"快速护栏停段：{seg['guard']}")
        if seg.get("polluted"):
            return out
        if b["n"] and c["gain"] < b["gain"] - max(5.0, 0.3 * b["gain"]):
            out.append(f"本段新拿分明显低于同阶段基线（{c['gain']:.1f} vs {b['gain']:.1f}）")
        if b["n"] and c["deaths"] >= b["deaths"] + 1:
            out.append(f"本段死亡明显多于同阶段基线（{c['deaths']:.1f} vs {b['deaths']:.1f}）")
        return out
    if b["n"] and c["score"] < b["score"] - max(5.0, 0.3 * b["score"]):
        out.append(f"终局分明显更低（{c['score']:.1f} vs {b['score']:.1f}）")
    if b["n"] and c["deaths"] >= b["deaths"] + 2:
        out.append(f"死亡明显更多（每轮 {c['deaths']:.1f} vs {b['deaths']:.1f}）")
    return out


def git(cwd, *a):
    r = subprocess.run(["git", "-C", str(cwd), *a], capture_output=True, encoding="utf-8", errors="replace")
    return r.stdout.strip() if r.returncode == 0 else ""


def report(S, unit, card_runs, base_runs, seconds=3600, outdir=None, seg=None):
    """返回 (报告 markdown, 摘要 dict)。完整 diff 写到 outdir/<卡号>.diff。
    seg（分段模式）：{"lane", "user", "idx", "elapsed", "polluted", "guard", "hits": {卡号: [{t, what}]}, "marked": [打了标记的卡], "prev": 上一段跑的什么}"""
    S = Path(S)
    db = cards.load(S)
    u = db.get(unit) or {}
    members = u.get("members") or [unit]
    outdir = Path(outdir or S / "reports" / unit)
    outdir.mkdir(parents=True, exist_ok=True)
    # 基线可以是目录，也可以是 (目录, (a, b))：以前整轮的第 a~b 秒这一截（分段模式复用旧基线）
    cs = [run_stats(d, seconds) for d in card_runs]
    bs = [run_stats(x, seconds) if isinstance(x, str) else run_stats(x[0], seconds, tuple(x[1])) for x in base_runs]
    if seg is not None:  # 分段：计分项只算本段新拿的
        for r in cs + bs:
            r["got"] = r["got_new"]
    C, B = side(cs), side(bs)
    gd = guards(C, B, seg)
    ws = S / "worktrees" / "fixer"
    if seg is None:
        L = [f"# A/B 日志对比 {unit}", "",
             f"卡版本 {C['n']} 轮 vs 基线（同版本主线 / 基线轮）{B['n']} 轮，每轮 {seconds // 60} 分钟。数字都是每轮平均。", ""]
    else:
        L = [f"# 分段 A/B 日志对比 {unit}", "",
             f"分段模式：同一个号连续跑，每段 {seconds / 60:.0f} 分钟，段与段之间换代码版本、接着原来的局面（背包、位置）继续。"
             f"这份报告是卡版本 {C['n']} 段（道 {seg.get('lane')}，号 {seg.get('user')}，这个号的第 {seg.get('idx')} 段，开段时已打 {seg.get('elapsed', 0) / 3600:.1f}h、已有 {C['pre']:.0f} 分）"
             f" vs 同阶段（开段时已有分数最接近）的基线段 {B['n']} 段（开段时平均已有 {B['pre']:.0f} 分）。",
             f"基线来源：{seg.get('base_note') or '分段基线'}。",
             "两边不是同一个局面，不要直接比终局分：看本段新拿的分、本段死亡，以及卡要解决的那个事件在两边的次数、成败、耗时。基线只是参考，对不上的地方以机制为准，不要因为基线不理想就卡住。", ""]
        if seg.get("polluted"):
            L += ["**污染段**：上一段的卡在这个号上出过事（快速护栏停段），本段开局局面不正常。本段只看卡的机制有没有走到、走对，不拿分数和死亡判它。", ""]
        if seg.get("guard"):
            L += [f"**快速护栏停段**：{seg['guard']}。出事前 {seg.get('window', 180):.0f} 秒内命中的卡是嫌疑最大的。", ""]
        L += ["## 命中标记（卡在关键代码处调用 card_hit，本段被走到的次数）", ""]
        for m in members:
            hs = (seg.get("hits") or {}).get(m) or []
            mark = m in (seg.get("marked") or [])
            if hs:
                whats = collections.Counter(h.get("what", "") for h in hs).most_common(3)
                L.append(f"- {m}：命中 {len(hs)} 次，第一次在开段后 {hs[0].get('at', 0):.0f}s；" + "、".join(f"「{w}」×{n}" for w, n in whats))
            else:
                L.append(f"- {m}：{'没命中' if mark else '卡里没打标记（老卡），要自己从日志看走没走到'}")
        L.append("")
    L += ["## 成员卡", ""]
    for m in members:
        c = db.get(m) or {}
        stat = git(ws, "diff", "--stat", c.get("base", ""), c.get("sha", "")) if c.get("base") and c.get("sha") else ""
        diff = git(ws, "diff", c.get("base", ""), c.get("sha", "")) if stat else ""
        p = outdir / f"{m}.diff"
        p.write_text(diff, encoding="utf-8")
        L += [f"### {m}「{c.get('title', '')}」", f"- 改成：{str(c.get('change', ''))[:400]}", f"- 预期：{str(c.get('expect', ''))[:300]}",
              f"- 怎么检验：{str(c.get('test', ''))[:300]}", f"- 改动（完整 diff：{p}）：", "```", stat[-1500:] or "（取不到）", "```", ""]
    L += ["## 总体", "", "| | 卡版本 | 基线 |", "|---|---|---|"]
    for k, name in ((("gain", "本段新拿的分"), ("gain_t", "本段按早晚加权分"), ("pre", "开段时已有的分"), ("deaths", "本段死亡")) if seg is not None else
                    (("score", "终局分"), ("score_t", "按早晚加权分 score_t"), ("adv", "计分项数"), ("deaths", "死亡"))):
        L.append(f"| {name} | {C[k]:.1f} | {B[k]:.1f} |")
    L += ["", "## 计分项（括号里是拿到的轮数" + ("；分段模式只算本段新拿的" if seg is not None else "") + "）", "",
          "- 只有卡版本拿到：" + ("、".join(f"{a.split(':')[-1]}({n})" for a, n in C["got"].items() if a not in B["got"]) or "无"),
          "- 只有基线拿到：" + ("、".join(f"{a.split(':')[-1]}({n})" for a, n in B["got"].items() if a not in C["got"]) or "无"), ""]
    gs = sorted(set(C["goals"]) | set(B["goals"]), key=lambda g: min(C["goals"].get(g, [9e9]) + B["goals"].get(g, [9e9])))
    if gs:
        L += ["## 里程碑（达成的平均秒数 / 达成轮数）", "", "| 目标 | 卡版本 | 基线 |", "|---|---|---|"]
        f = lambda v: f"{sum(v) / len(v):.0f}s / {len(v)}" if v else "—"
        L += [f"| {g} | {f(C['goals'].get(g, []))} | {f(B['goals'].get(g, []))} |" for g in gs[:30]]
        L.append("")
    sk = sorted(set(C["skills"]) | set(B["skills"]), key=lambda k: -max(C["skills"].get(k, {}).get("secs", 0), B["skills"].get(k, {}).get("secs", 0)))
    L += ["## 技能（每轮：次数 / 成 / 败 / 预算截断 / 秒）", "", "| 技能 | 卡版本 | 基线 |", "|---|---|---|"]
    g = lambda s: f"{s.get('n', 0):.1f} / {s.get('ok', 0):.1f} / {s.get('fail', 0):.1f} / {s.get('cut', 0):.1f} / {s.get('secs', 0):.0f}" if s else "—"
    L += [f"| {k} | {g(C['skills'].get(k, {}))} | {g(B['skills'].get(k, {}))} |" for k in sk[:25]]
    L += ["", "## 失败原因前 12（技能|结果|报错，次数为几轮合计；★ = 基线里没有）", ""]
    L += [f"- {'★ ' if k not in B['fails'] else ''}卡 {n} / 基线 {B['fails'].get(k, 0)}：{k}" for k, n in C["fails"].most_common(12)]
    gone = [(k, n) for k, n in B["fails"].most_common(30) if k not in C["fails"]][:6]
    if gone:
        L += ["", "基线有、卡版本没再出现的失败："] + [f"- 基线 {n}：{k}" for k, n in gone]
    L += ["", "## 计划器选的目标（几轮合计）", "", "- 卡版本：" + "、".join(f"{k}×{v}" for k, v in C["objs"].most_common(12)),
          "- 基线：" + "、".join(f"{k}×{v}" for k, v in B["objs"].most_common(12)), "",
          "## 异常包", "", "- 卡版本：" + ("、".join(f"{k}×{v}" for k, v in C["inc"].most_common()) or "无"),
          "- 基线：" + ("、".join(f"{k}×{v}" for k, v in B["inc"].most_common()) or "无"), "",
          "## 程序护栏", "", "- " + ("；".join(gd) if gd else "通过（没有明显变差）"), "",
          "## 原始轮次（要细看就读这些目录里的 timeline.jsonl / http_tape.jsonl / incidents/ / out.log；分段模式还有 card_hits.jsonl，t 是墙钟时间）", "",
          *[f"- 卡版本 {d}" for d in card_runs], *[f"- 基线 {d}" if isinstance(d, str) else f"- 基线 {d[0]}（只取开局后第 {d[1][0] / 60:.0f}~{d[1][1] / 60:.0f} 分钟）" for d in base_runs]]
    k = "gain_t" if seg is not None else "score_t"
    summ = {"metric": k, "card": round(C[k], 2), "base": round(B[k], 2), "score": [round(C["score"], 1), round(B["score"], 1)],
            "deaths": [round(C["deaths"], 2), round(B["deaths"], 2)], "n": [B["n"], C["n"]], "guards": gd,
            "new_adv": sorted(a for a in C["got"] if a not in B["got"]), "card_runs": [str(x) for x in card_runs], "base_runs": [str(x) for x in base_runs]}
    return "\n".join(L), summ


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session")
    ap.add_argument("unit")
    ap.add_argument("--card", nargs="+", required=True)
    ap.add_argument("--base", nargs="+", required=True)
    ap.add_argument("--seconds", type=int, default=3600)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    md, summ = report(a.session, a.unit, a.card, a.base, a.seconds)
    if a.out:
        Path(a.out).write_text(md, encoding="utf-8")
    print(md if not a.out else json.dumps(summ, ensure_ascii=False))
    sys.exit(0)
