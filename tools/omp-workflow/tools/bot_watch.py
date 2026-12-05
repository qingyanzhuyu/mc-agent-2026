"""12-05 正式赛：盯比赛 bot 传回来的状态（只读），值得人看的事各打一行：
- 服务器分数变化（progress_curve 的 server_score_v2）、新成就
- 死亡（death_recovered）
- 同一技能+同一失败原因 5 分钟内 ≥4 次（回环），同一种 10 分钟内只报一次
- 超过 180 秒没有任何动作（心跳 last_action_at）
- 新开运行目录（守护重启/换版本）
- 积分榜监视（rank-watch）新的一行
"""
import glob, json, os, re, subprocess, sys, time, collections

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from _root import MATCH  # noqa: E402
M = str(MATCH)
END = 1796479424 + 600


def now():
    return time.strftime("%H:%M")


def latest_run():
    runs = sorted(glob.glob(M + "/run-*"), key=os.path.getmtime)
    return runs[-1] if runs else None


run, pos = None, 0
score, adv_seen = None, set()
fails = collections.defaultdict(collections.deque)
loop_told = {}
idle_told = 0
rank_pos = 0
while time.time() < END:
    r = latest_run()
    if r and r != run:
        if run:
            print(now(), f"新运行目录 {os.path.basename(r)}（守护重启或换版本）", flush=True)
        run, pos = r, 0
    if run and os.path.exists(run + "/timeline.jsonl"):
        with open(run + "/timeline.jsonl", encoding="utf-8") as f:
            f.seek(pos)
            for ln in f:
                try:
                    e = json.loads(ln)
                except ValueError:
                    continue
                ev = e.get("event")
                if ev == "death_recovered":
                    print(now(), "bot 死亡：", e.get("cause") or "原因未知", "位置", e.get("death_pos"), flush=True)
                elif ev == "skill_end" and e.get("outcome") not in ("completed", "success", "budget_stopped"):
                    key = (e.get("skill"), re.sub(r"[-\d.]+", "#", (e.get("error_msg") or ""))[:60])
                    q = fails[key]
                    t = time.time()
                    q.append(t)
                    while q and t - q[0] > 300:
                        q.popleft()
                    if len(q) >= 4 and t - loop_told.get(key, 0) > 600:
                        loop_told[key] = t
                        print(now(), f"回环：{key[0]} 5 分钟内失败 {len(q)} 次：{key[1]}", flush=True)
            pos = f.tell()
    if run and os.path.exists(run + "/progress_curve.jsonl"):
        try:
            last = json.loads(open(run + "/progress_curve.jsonl", encoding="utf-8").read().splitlines()[-1])
            s = last.get("server_score_v2")
            if s is not None and s != score:
                if score is not None:
                    print(now(), f"服务器分数 {score} → {s}（成就 {last.get('server_advancements')} 个）", flush=True)
                score = s
        except (IndexError, ValueError, OSError):
            pass
    if run and os.path.exists(run + "/heartbeat.json"):
        try:
            hb = json.load(open(run + "/heartbeat.json", encoding="utf-8"))
            gap = time.time() - float(hb.get("last_action_at") or time.time())
            if gap > 180 and time.time() - idle_told > 600:
                idle_told = time.time()
                print(now(), f"bot {int(gap)} 秒没有动作（技能 {hb.get('skill')}）", flush=True)
        except (ValueError, OSError):
            pass
    try:
        out = subprocess.run(["journalctl", "--user", "-u", "rank-watch", "-o", "cat", "--no-pager"],
                             capture_output=True, text=True, timeout=10).stdout.splitlines()
        new = [l for l in out if re.match(r"\d\d:\d\d ", l)]
        for l in new[rank_pos:]:
            print("积分榜", l, flush=True)
        rank_pos = len(new)
    except Exception:
        pass
    time.sleep(20)
