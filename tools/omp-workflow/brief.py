#!/usr/bin/env python3
"""给 innovator（也给参谋、总控）的全局简报：一份文件看清整盘棋。不调模型，dispatch.py 每次派 innovator 前重写。
  brief.py <会话目录> [--out <会话>/brief.md] [--recent 20]
内容：比赛和测试条件 · 计分表覆盖（哪些分拿到、偶尔拿到、从没拿到）· 主线近况 · 计划器在追哪些目标 · 时间去向 · 反复出现的错误 · 卡片历史和复盘 · 旧台账确认过的问题 · 架构入口。
"""
import argparse
import collections
import json
import subprocess
import sys
from pathlib import Path

import cards

KIT = Path(__file__).resolve().parent


def sh(*a, n=4000):
    try:
        r = subprocess.run([sys.executable, "-B", *map(str, a)], capture_output=True, encoding="utf-8", timeout=120)
        return (r.stdout.strip() or r.stderr.strip())[:n]
    except subprocess.TimeoutExpired:
        return "（超时）"


def objectives(run_dirs):
    """计划器每轮选了哪些目标、选了几次。"""
    c = collections.Counter()
    for d in run_dirs:
        for e in cards.rows(Path(d) / "timeline.jsonl"):
            if e.get("event") == "objective_decision":
                g = e.get("goal_id") or e.get("objective")
                if g:
                    c[f"{g}({e.get('trigger', '')})"] += 1
    return c


def problems(S, eps, seconds):
    """问题清单：最近几个主线轮里所有失败、异常包、技能耗时，全量列出，给 innovator 逐条过；再附最近的 A/B 判卡报告和上一次的问题清单。"""
    import abdiff
    out = []
    runs = [e["run_dir"] for e in eps if Path(e["run_dir"]).exists()]
    if runs:
        sd = abdiff.side([abdiff.run_stats(d, seconds) for d in runs])
        out += [f"## 问题清单（最近 {len(runs)} 个主线有效轮，全量；次数是几轮合计）", "",
                "### 所有失败（技能|结果|报错）"] + [f"- {n} 次：{k}" for k, n in sd["fails"].most_common(60)]
        out += ["", "### 异常包"] + ([f"- {n} 次：{k}" for k, n in sd["inc"].most_common()] or ["- 无"])
        out += ["", "### 技能（每轮：次数 / 成 / 败 / 秒），按耗时排"]
        out += [f"- {k}：{v['n']:.1f} / {v['ok']:.1f} / {v['fail']:.1f} / {v['secs']:.0f}s"
                for k, v in sorted(sd["skills"].items(), key=lambda kv: -kv[1]["secs"])]
        out.append("")
    reps = sorted((S / "reports").glob("*/report.md"), key=lambda p: p.stat().st_mtime, reverse=True)[:6] if (S / "reports").exists() else []
    if reps:
        db = cards.load(S)
        out += ["## 最近的 A/B 判卡（报告可直接读）", ""]
        for p in reps:
            u = db.get(p.parent.name) or {}
            out.append(f"- {p.parent.name}（{u.get('status', '?')}）：{str(u.get('reason', ''))[:200]}｜报告 {p}")
        out.append("")
    iss = sorted((S / "issues").glob("innovator-*.md"), key=lambda p: p.stat().st_mtime) if (S / "issues").exists() else []
    if iss:
        out += [f"## 上一次的问题清单（{iss[-1]}，看哪些已经有卡在管、哪些还没人管）", "", iss[-1].read_text(encoding="utf-8")[:6000], ""]
    js = sorted((S / "issues").glob("judge-*.md"), key=lambda p: p.stat().st_mtime)[-3:] if (S / "issues").exists() else []
    if js:
        out += ["## 审核员判卡时顺手记下的问题（最近 3 份）", ""] + [p.read_text(encoding="utf-8")[:2500] for p in js] + [""]
    return out


def build(S, recent=20):
    st = json.loads((S / "state.json").read_text(encoding="utf-8")) if (S / "state.json").exists() else {}
    eps = [e for e in st.get("episodes") or [] if e.get("valid")][-recent:]
    tab = cards.points()
    out = ["# 全局简报（程序生成，数字都可复查）", ""]
    flow = cards.flow()
    out += ["## 比赛与测试条件",
            f"- 规则与计分表：{KIT.parent / 'rules-v2-draft.md'}（比赛 8 小时；游戏表现 60 分按全场最高原始分归一化；计分表 {len(tab)} 项，其中 {sum(1 for v in tab.values() if v['pts'])} 项计分，合计 {sum(v['pts'] for v in tab.values())} 原始分）",
            f"- 接口规范：{KIT.parent / 'agent-api-spec-dist (1).md'}；赛事事实：仓库 docs/00-赛事事实.md",
            f"- 挂机：每轮 {st.get('seconds', 1200)} 秒（1200 = 一个游戏日，昼夜各占固定比例）、新账号从零开始；{flow.get('main_lanes', 1)} 条主线道 + {flow.get('exp_lanes', 2)} 条实验道。**测试一轮只有二十分钟，比赛是 8 小时**：只在后期才拿得到的分，测试里看不到，要另想检验办法。",
            ""]
    # 计分覆盖
    got = collections.defaultdict(list)
    for e in eps:
        for a in cards.run_score(e["run_dir"]).get("got", []):
            got[a].append(e["ep_id"])
    n = max(1, len(eps))
    rows = sorted(tab.items(), key=lambda kv: (-len(got.get(kv[0], [])), -kv[1]["pts"]))
    have = [f"{k.split(':')[1]}（{v['pts']} 分，{len(got[k])}/{n} 轮）" for k, v in rows if got.get(k) and v["pts"]]
    never = collections.defaultdict(list)
    for k, v in tab.items():
        if v["pts"] and not got.get(k):
            never[v["pts"]].append(k.split(":")[1] + ("（" + v["cond"][:20] + "）" if v["cond"] and v["cond"] != "计分" else ""))
    out += [f"## 计分表覆盖（最近 {len(eps)} 个主线有效轮）",
            f"- 拿到过：{'；'.join(have) or '无'}",
            "- 从没拿到（按分值）："]
    for p in sorted(never, reverse=True):
        out.append(f"  - {p} 分 ×{len(never[p])}：{'、'.join(never[p])}")
    sc = [cards.run_score(e["run_dir"]) for e in eps]
    if sc:
        out += [f"- 每轮平均：终局分 {sum(x['score'] for x in sc) / len(sc):.1f}，加权分 score_t {sum(x['score_t'] for x in sc) / len(sc):.1f}，计分项 {sum(x['adv'] for x in sc) / len(sc):.1f}，死亡 {sum(x['deaths'] for x in sc) / len(sc):.2f}"]
    out.append("")
    # 主线近况
    out += ["## 主线近况（最近 10 轮）", "| 轮 | 版本 | 分 | 死亡 |", "|---|---|---|---|"]
    for e in (st.get("episodes") or [])[-10:]:
        out.append(f"| {e['ep_id']} | {str(e.get('commit'))[:7]} | {e.get('server_score') if e.get('valid') else '无效'} | {e.get('deaths')} |")
    hot = (st.get("hot") or [])[-5:]
    if hot:
        out.append("- 最近热合入：" + "；".join(f"{h['id']} {h['status']}" for h in hot))
    out.append("")
    obj = objectives([e["run_dir"] for e in eps[-6:]])
    out += ["## 计划器在追哪些目标（最近 6 轮 objective_decision：目标(触发原因)×次数）", "、".join(f"{k}×{v}" for k, v in obj.most_common(30)) or "（日志里没有）", ""]
    db = S / "game.sqlite"
    if db.exists():
        out += ["## 时间去向（gamelog loss，全部主线轮）", "```", sh(KIT / "gamelog.py", "loss", "--db", db, n=2500), "```", "",
                "## 反复出现的错误（gamelog recur 12，前 40 条）", "```", "\n".join(sh(KIT / "gamelog.py", "recur", "--db", db, "12", n=16000).splitlines()[:42]), "```", "",
                "## 死因（全部主线轮）", "```", sh(KIT / "gamelog.py", "sql", "--db", db, "select killer, is_day, last_skill, count(*) n from death group by 1,2,3 order by n desc limit 15", n=2000), "```", ""]
    out += problems(S, eps[-6:], st.get("seconds", 1200))
    # 卡片历史
    cdb = cards.load(S)
    cs = sorted((c for c in cdb.values() if c.get("type") == "card"), key=lambda c: c["id"])
    out += ["## 卡片（全部）"]
    for c in cs:
        out.append("- " + cards.line(c))
        r = c.get("result") or {}
        if r.get("new_adv"):
            out.append(f"  - 卡这边多拿到：{'、'.join(r['new_adv'])}")
        for les in (c.get("lessons") or [])[-2:]:
            out.append(f"  - 复盘 {les[:300]}")
        if c.get("status") in ("lost", "dropped", "reverted") and c.get("reason"):
            out.append(f"  - 结局原因：{str(c['reason'])[:200]}")
    if not cs:
        out.append("（还没有）")
    out.append("")
    old = S / "ledger.jsonl"
    if old.exists():
        f = {}
        for x in cards.rows(old):
            f.setdefault(x.get("id"), {}).update(x)
        conf = [v for v in f.values() if v.get("type") == "finding" and v.get("verdict") == "confirmed"]
        if conf:
            out += ["## 旧台账（11-24 那一版流程）确认过的问题，供参考", *[f"- {v['id']} {v.get('title', '')[:110]}" for v in conf[:20]], ""]
    repo = KIT.parent / "mc-agent-2026"
    out += ["## 架构入口（自己去读）",
            f"- 仓库 {repo}：AGENTS.md（红线 §2A §2B）、docs/02-接口与架构.md、docs/08-计分建模与推进顺序.md、docs/13-得分目标脚本与子目标规划.md、docs/15-出生点避难所与仓库架构方案.md",
            f"- 框架树状图：{KIT.parent / '框架树状图-20261122.md'}",
            f"- 技能目录 code/mcagent/skills/、计划器 code/mcagent/planner/、主循环 code/mcagent/loop/；领域说明 {KIT / 'domains'}",
            ""]
    return "\n".join(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session")
    ap.add_argument("--out", default="")
    ap.add_argument("--recent", type=int, default=20)
    a = ap.parse_args()
    S = Path(a.session).resolve()
    txt = build(S, a.recent)
    p = Path(a.out) if a.out else S / "brief.md"
    p.write_text(txt, encoding="utf-8")
    print(p)
