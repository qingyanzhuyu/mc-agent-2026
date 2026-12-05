# 12-05 正式赛记录（脱敏）

| 文件 | 内容 | 来源 |
|---|---|---|
| `handoffs.csv` | 28 次赛中换版：北京时刻、版本名（含提交号）、时机（safe 安全时机 / relog 借清怪重连）、下线时长 | 比赛守护写的 `logs/match/handoffs.jsonl` |
| `score_timeline.csv` | 我们的游戏原始分、计分进度数、Harness 组排名随时间的变化（只保留变化点） | 每 2 分钟拉取官方公开积分榜的 `logs/match/rank_watch.jsonl`，只留本队数据 |
| `final.json` | 最终分数、15 个计分进度、运行段数、换版次数、死亡次数 | 最后一段运行的 `progress_curve.jsonl` 与全部 `timeline.jsonl` |

注：赛后官方积分榜接口切回了练习视图，显示的已不是正式赛成绩；正式赛成绩以比赛期间记录的这份为准（终局 220 分）。分数时间线图见 `docs/assets/match-1205-score.svg`。
