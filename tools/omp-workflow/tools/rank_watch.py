"""12-05 正式赛：每 2 分钟拉官方积分榜（只读公开接口），我们分数/排名变了、Harness 前三变了、或我们掉线时打印一行。
同时把每次拉到的结果追加到 logs/match/rank_watch.jsonl，方便赛后复盘。"""
import json, os, sys, time, urllib.request
URL = "https://mc-panel.windywindie.top/api/public/scores"
ME = "survivaltest2:SaQWuraba_eMa_ds"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from _root import MATCH  # noqa: E402
LOG = str(MATCH / "rank_watch.jsonl")
END = 1796479424  # 2026-12-05 22:03:44 +08:00 之后再看 10 分钟就停
prev = None
fails = 0
while time.time() < END + 600:
    try:
        req = urllib.request.Request(URL, headers={"User-Agent": "curl/8.10.1", "Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=20) as r:  # 默认的 Python-urllib 标识会被站点 403
            d = json.load(r)
        fails = 0
    except Exception as e:  # 一次拉失败不退出
        fails += 1
        if fails in (3, 10):
            print(time.strftime("%H:%M"), f"积分榜连续 {fails} 次拉取失败：{type(e).__name__}", flush=True)
        time.sleep(120)
        continue
    rows = [x for x in (d.get("result") or {}).get("players", d.get("result", [])) if isinstance(x, dict)] \
        if isinstance(d.get("result"), (dict, list)) else []
    if isinstance(d.get("result"), dict) and not rows:
        for v in d["result"].values():
            if isinstance(v, list) and v and isinstance(v[0], dict) and "rawScore" in v[0]:
                rows = v
                break
    off = [x for x in rows if x.get("role") == "official_bot"]
    har = sorted([x for x in off if x.get("track") == "harness"], key=lambda x: (-x.get("rawScore", 0), x.get("lastScoredAt") or 9e18))
    me = next((x for x in rows if x.get("key") == ME), None)
    my_rank = next((i + 1 for i, x in enumerate(har) if x.get("key") == ME), None)
    top3 = tuple((x.get("teamName"), x.get("rawScore")) for x in har[:3])
    cur = (me and me.get("rawScore"), my_rank, me and me.get("online"), top3)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps({"t": time.time(), "me": me and {k: me.get(k) for k in ("rawScore", "scoredDone", "online", "tiers")},
                            "rank": my_rank, "n": len(har), "top": top3}, ensure_ascii=False) + "\n")
    if cur != prev:
        if me is None:
            print(time.strftime("%H:%M"), "积分榜上没找到我们的正式 bot", flush=True)
        else:
            print(time.strftime("%H:%M"), f"我们 {me.get('rawScore')} 分（计分 {me.get('scoredDone')}/102）Harness 第 {my_rank}/{len(har)}",
                  "在线" if me.get("online") else "【离线】", "| 前三:", "；".join(f"{n} {s}" for n, s in top3), flush=True)
        prev = cur
    time.sleep(120)
