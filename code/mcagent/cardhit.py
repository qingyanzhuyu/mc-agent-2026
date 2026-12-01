"""卡片命中标记：挂机分段 A/B 用它判断一张卡改的代码有没有被走到。

用法（卡的关键代码处，改动真正起作用的那个分支里）：

    from mcagent.cardhit import card_hit
    card_hit("C-123", "夜里改走封闭挖矿")

只有挂机设了环境变量 MCAGENT_CARD_HITS（一个 jsonl 文件路径）时才写，比赛和平时跑都不做任何事。
同一张卡同一个说明 5 秒内只记一次；写失败不报错，不影响游戏。
"""
from __future__ import annotations

import json
import os
import time

_ENV = "MCAGENT_CARD_HITS"
_GAP_S = 5.0
_last: dict[tuple[str, str], float] = {}


def card_hit(card_id: str, what: str = "") -> None:
    path = os.environ.get(_ENV)
    if not path:
        return
    now = time.time()
    key = (str(card_id), str(what)[:60])
    if now - _last.get(key, 0.0) < _GAP_S:
        return
    _last[key] = now
    try:
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"t": round(now, 3), "card": str(card_id), "what": str(what)[:200]}, ensure_ascii=False) + "\n")
    except OSError:
        pass
