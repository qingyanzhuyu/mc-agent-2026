#!/usr/bin/env python3
"""比赛盯盘（只读）：每隔一段时间读 bot 的运行目录，发现卡死、回环、掉线、分数不涨就在终端报警。

只读：不碰 bot 进程、不连服务器、不往运行目录写任何东西。

用法：
  python3 match_watch.py --root <logs 目录>          # 自动跟最新的运行目录（守护重启后会换新目录，自动跟过去）
  python3 match_watch.py --run <某个运行目录> --once   # 只看一次
  可选：--interval 60  --log 盯盘记录.txt  --quiet（只打报警）

阈值（可用参数改）：
  --no-action 120   技能里这么多秒没有任何动作 → 报「疑似卡死」
  --silent 180      整个 timeline 这么多秒没有新事件（也没心跳）→ 报「程序可能卡住/掉线」
  --loop-laps 4     最近 5 分钟同一组失败绕了这么多圈 → 报「回环」
  --stale-min 45    分数这么多分钟没涨 → 报「分数停滞」
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import re
import sys
import time
from pathlib import Path

WAIT_HINTS = ("night_shelter", "smelt", "sleep")  # 这些技能里慢一点是正常的，阈值放宽一倍


def newest_run(root: Path) -> Path | None:
    best = None
    for p in root.rglob("timeline.jsonl"):
        try:
            m = p.stat().st_mtime
        except OSError:
            continue
        if best is None or m > best[0]:
            best = (m, p.parent)
    return best[1] if best else None


class Run:
    def __init__(self, d: Path):
        self.d = d
        self.off = 0
        self.t0 = None
        self.events: list[dict] = []
        self.cur_skill = None
        self.cur_skill_since = None
        self.last_action = None   # 墙钟
        self.last_event = None    # 墙钟
        self.fails = collections.deque()  # (墙钟, 签名)
        self.ends = collections.deque()   # (墙钟, skill, outcome)
        self.score_hist: list[tuple[float, float]] = []

    def wall(self, r):
        e = r.get("elapsed_s")
        if self.t0 is None or not isinstance(e, (int, float)):
            return None
        return self.t0 + e

    def poll(self):
        p = self.d / "timeline.jsonl"
        try:
            with open(p, "rb") as f:
                f.seek(self.off)
                chunk = f.read()
        except OSError:
            return
        # 只吃完整的行
        cut = chunk.rfind(b"\n")
        if cut < 0:
            return
        self.off += cut + 1
        for line in chunk[:cut].splitlines():
            try:
                r = json.loads(line)
            except Exception:
                continue
            ev = r.get("event")
            if ev == "run_start" and isinstance(r.get("t"), (int, float)):
                self.t0 = r["t"]
                continue
            w = self.wall(r)
            if w is None:
                continue
            self.last_event = w
            if ev == "skill_start":
                self.cur_skill, self.cur_skill_since = r.get("skill"), w
                self.last_action = w
            elif ev == "step":
                self.last_action = w
            elif ev == "skill_end":
                self.ends.append((w, r.get("skill"), r.get("outcome")))
                if r.get("outcome") != "completed":
                    msg = re.sub(r"[-\d.]+", "#", str(r.get("error_msg") or r.get("outcome") or ""))[:40]
                    self.fails.append((w, f"{r.get('skill')}:{msg}"))
                self.cur_skill, self.cur_skill_since = None, None
                self.last_action = w
        cutoff = (self.last_event or time.time()) - 600
        while self.fails and self.fails[0][0] < cutoff:
            self.fails.popleft()
        while self.ends and self.ends[0][0] < cutoff:
            self.ends.popleft()

    def progress(self):
        try:
            with open(self.d / "progress_curve.jsonl", "rb") as f:
                f.seek(max(0, os.path.getsize(self.d / "progress_curve.jsonl") - 4096))
                lines = f.read().splitlines()
            r = json.loads(lines[-1])
        except Exception:
            return None
        return r

    def heartbeat(self):
        try:
            hb = json.loads((self.d / "heartbeat.json").read_text())
            return hb
        except Exception:
            return None

    def disconnects(self, window=300):
        try:
            sz = os.path.getsize(self.d / "out.log")
            with open(self.d / "out.log", "rb") as f:
                f.seek(max(0, sz - 200_000))
                tail = f.read().decode("utf-8", "ignore")
        except OSError:
            return 0
        return tail.count("not_connected") + tail.count("bot disconnected")


def find_loop(sigs: list[str], max_len=6):
    """返回 (圈数, 环)：窗口内连续重复圈数最多的那个短环（长度 1~max_len）。"""
    best = (0, None)
    n = len(sigs)
    for L in range(1, max_len + 1):
        if n < 2 * L:
            break
        run = 0
        for i in range(L, n):
            if sigs[i] == sigs[i - L]:
                run += 1
                laps = 1 + run // L
                if laps > best[0]:
                    best = (laps, sigs[i - L + 1:i + 1])
            else:
                run = 0
    return best


def check(run: Run, a, now):
    alerts, info = [], []
    hb = run.heartbeat()
    prog = run.progress()
    score = prog.get("server_score_v2") if prog else None
    deaths = prog.get("deaths") if prog else None
    if score is not None:
        if not run.score_hist or run.score_hist[-1][1] != score:
            run.score_hist.append((now, score))
    info.append(f"分 {score}  死 {deaths}")
    info.append(f"当前技能 {run.cur_skill or '（技能之间）'}"
                + (f" 已 {int(now - run.cur_skill_since)}s" if run.cur_skill_since else ""))

    # 1) 技能内无动作
    if run.last_action:
        idle = now - run.last_action
        lim = a.no_action * (2 if run.cur_skill and run.cur_skill.startswith(WAIT_HINTS) else 1)
        idle = max(0.0, idle)
        info.append(f"距上个动作 {int(idle)}s")
        if idle > lim:
            alerts.append(f"疑似卡死：{int(idle)}s 没有任何动作（{run.cur_skill or '技能之间'}）")
    # 2) 整体静默
    last = max([x for x in (run.last_event, (hb or {}).get("wall")) if isinstance(x, (int, float))], default=None)
    if last is None:
        try:
            last = (run.d / "timeline.jsonl").stat().st_mtime
        except OSError:
            last = None
    if last and now - last > a.silent:
        alerts.append(f"程序可能卡住或掉线：{int(now - last)}s 没有新记录")
    # 3) 回环
    recent = [s for w, s in run.fails if w > now - 300]
    laps, cyc = find_loop(recent)
    if laps >= a.loop_laps and cyc:
        alerts.append(f"回环：最近 5 分钟同一组失败绕了 {laps} 圈 → {' → '.join(cyc)}")
    nfail = len(recent)
    nend = len([1 for w, *_ in run.ends if w > now - 300])
    info.append(f"5 分钟内技能 {nend} 次 失败 {nfail} 次")
    if nend >= a.spin:
        alerts.append(f"技能空转：5 分钟内技能起停 {nend} 次（失败 {nfail}），原地打转")
    # 4) 分数停滞
    if run.score_hist:
        since = now - run.score_hist[-1][0]
        if since > a.stale_min * 60:
            alerts.append(f"分数停滞：{int(since // 60)} 分钟没涨（停在 {run.score_hist[-1][1]}）")
    # 5) 掉线
    dc = run.disconnects()
    if dc >= 20:
        alerts.append(f"频繁掉线：日志末尾 not_connected/断线 {dc} 次")
    # 6) 死亡
    if deaths and getattr(run, "_last_deaths", 0) < deaths:
        alerts.append(f"死亡 +{deaths - getattr(run, '_last_deaths', 0)}（累计 {deaths}）")
    run._last_deaths = deaths or 0
    return alerts, info


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--root", type=Path)
    g.add_argument("--run", type=Path)
    ap.add_argument("--interval", type=float, default=60)
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--log", type=Path)
    ap.add_argument("--no-action", type=float, default=120)
    ap.add_argument("--silent", type=float, default=180)
    ap.add_argument("--loop-laps", type=int, default=4)
    ap.add_argument("--stale-min", type=float, default=45)
    ap.add_argument("--spin", type=int, default=150, help="5 分钟内技能起停超过这么多次 → 报「技能空转」")
    ap.add_argument("--at-end", action="store_true", help="复盘旧目录：把『现在』当成该目录最后一条记录的时间")
    a = ap.parse_args()

    run = None
    while True:
        d = a.run if a.run else newest_run(a.root)
        if d is None:
            print(time.strftime("%H:%M:%S"), "还没找到运行目录", flush=True)
        else:
            if run is None or run.d != d:
                if run is not None:
                    print(time.strftime("%H:%M:%S"), f"⚠ 运行目录换了（进程重启？）：{d.name}", flush=True)
                run = Run(d)
            run.poll()
            now = (run.last_event or time.time()) if a.at_end else time.time()
            alerts, info = check(run, a, now)
            head = time.strftime("%H:%M:%S") + f" [{d.name}] "
            lines = []
            if not a.quiet or alerts:
                lines.append(head + " | ".join(info))
            for x in alerts:
                lines.append(head + "\a‼ " + x)
            for ln in lines:
                print(ln, flush=True)
            if a.log and lines:
                with open(a.log, "a", encoding="utf-8") as f:
                    f.write("\n".join(l.replace("\a", "") for l in lines) + "\n")
        if a.once:
            break
        time.sleep(a.interval)


if __name__ == "__main__":
    sys.exit(main())
