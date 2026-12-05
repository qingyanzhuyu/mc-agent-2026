#!/usr/bin/env python3
"""等派工程序的通知，有要总控判断或要告诉用户的就退出（退出即唤醒总控）。不调模型。
  watch.py --session-dir <会话>
第一条要紧通知来了以后再等 flow.json 的 wake_batch_seconds 秒，把这段时间的一起报，免得一件小事叫醒一次。
读到哪里存在 <会话>/watch.json：总控忙的时候来的通知下次照样会报。"""
import argparse
import fcntl
import os
import json
import sys
import time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--session-dir", required=True)
ap.add_argument("--poll", type=float, default=5)
ap.add_argument("--max-wait", type=float, default=7200, help="多少秒没有要紧的也汇总报一次")
a = ap.parse_args()
sess = Path(a.session_dir)
LOCK = open(sess / "watch.lock", "w")  # 只留一个：压缩或重启后总控可能忘了已经开过
try:
    fcntl.flock(LOCK, fcntl.LOCK_EX | fcntl.LOCK_NB)
except OSError:
    print(json.dumps({"event": "already_watching"}))
    sys.exit(0)
notes, cur = sess / "dispatch/notices.jsonl", sess / "watch.json"


def lines():
    try:
        return [json.loads(x) for x in notes.read_text(encoding="utf-8").splitlines() if x.strip()]
    except (OSError, ValueError):
        return []


try:
    n = int(json.loads(cur.read_text(encoding="utf-8"))["notices"])
except (OSError, ValueError, KeyError):
    n = 0
t0 = time.monotonic()
while True:
    new = lines()[n:]
    hot = [x for x in new if x["level"] in ("user", "wake", "reply")]
    late = time.monotonic() - t0 > a.max_wait
    if hot and not late:
        try:
            batch = float(json.loads((Path(os.path.dirname(os.path.abspath(__file__))) / "flow.json").read_text(encoding="utf-8")).get("wake_batch_seconds", 90))
        except (OSError, ValueError):
            batch = 90
        if any(x["level"] == "reply" for x in hot):
            batch = min(batch, 5)  # 用户在等插单的答复，别拖
        time.sleep(batch)
        new = lines()[n:]
        hot = [x for x in new if x["level"] in ("user", "wake", "reply")]
    if hot or late:
        cur.write_text(json.dumps({"notices": n + len(new)}), encoding="utf-8")
        st = {}
        try:
            st = json.loads((sess / "state.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
        eps = st.get("episodes") or []
        print(json.dumps({"event": "notice" if hot else "heartbeat", "items": hot[-20:], "info": [x["text"][:160] for x in new if x["level"] == "info"][-8:],
                          "episodes": len(eps), "last_scores": [e.get("server_score") for e in eps[-6:]]}, ensure_ascii=False))
        sys.exit(0)
    time.sleep(a.poll)
