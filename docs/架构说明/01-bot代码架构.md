# 01 · bot 代码架构（`code/mcagent/`）

## 一、设计前提

架构由三条硬约束决定（详见 `docs/01-关键判断.md`、`AGENTS.md` §9）：

1. **动作互斥且阻塞**：同一时刻只能有一个动作在跑（挖、走、放、合成……），所以不搞多 Agent 抢身体。
2. **模型慢、并发低**：官方 AIA 代理只给 2 路并发、尾延迟可达几十秒，所以模型只在少数"路口"选大方向，日常动作交给确定性技能。
3. **模型会编坐标和实体 id**：技能参数只收标量，坐标一律由技能当场观察得到。

## 二、分层总图

```mermaid
flowchart TB
  subgraph Strategy["战略层 loop/strategy.py · strategy_async.py · planner/llm.py"]
    LLM["官方 AIA 大模型（2 路信号量）<br/>只在 8 类边界事件异步选 Objective：初始、目标达成、环境挂起、预算耗尽、连败、重生、昼夜切换、地标机会"]
  end
  subgraph Plan["规划层 loop/policy.py · goals.py · planner/objective.py"]
    RP["RulePlanner：把当前 Objective 展开成下一个技能<br/>113 个 GoalSpec（分值、前置目标、前置物资、预算、止损、地标静音）"]
    OPP["机会与闸门：objective_opportunities.py · side_target_gate.py · night_prep.py …"]
  end
  subgraph Skills["技能层 skills/（202 个文件，@register 自动注册 118 个技能）"]
    L3["L3 意图技能：mine_diamond、smelt_iron、night_shelter、build_and_enter_portal …<br/>只收语义参数，verified=live/offline 分级"]
    L2["L2 战术原语：nav · sightline（3D 视线）· mine_shaft · escape · reach …"]
    MEMO["世界记忆 world_memo.py：矿点/地标/矿道网络/钻石营地/岩浆池台账，带状态与冷却，跨重连和换版续用"]
  end
  subgraph Runtime["执行层 runtime.py · client.py"]
    EX["Executor：可抢占单飞锁、非幂等动作快照判重、失败码分类 RETRY/REPLAN/FATAL"]
    SAFE["SafetyMonitor：20 Hz 看护，虚空/残血/苦力怕/远程怪抢占，清怪重连"]
    CL["Client：REST 封装、代理分路（MC 直连 / LLM 走代理）、401 双检锁重登"]
  end
  LLM --> RP --> L3 --> L2 --> EX --> CL --> API[(官方 REST API)]
  L3 <--> MEMO
  SAFE -. 抢占 .-> EX
```

调用只能向下：规划层不碰执行器，技能层不直接发 HTTP，每发一个阻塞动作就 `yield` 一次，安全看护可以在任意两步之间插队（`skills/testing.drive()` 在单测里强制检查这一条）。

## 三、主循环（`loop/engine.py`）

```text
wait_ready → 脚下区块探测 → 刷新状态 → 规划选技能 → 单步执行（每个动作一次 yield）
    → 死亡 / 断线 / 冷却自愈 → 继续
```

- 技能结束后用 `verify_done` 做后置验收，失败记入冷却和目标失败计数，回喂规划器。
- 同一技能同一错误连续亚秒失败三次强制冷却退避；技能 90 秒无动作回执自动结束（C-1317）。
- 每拍写 `heartbeat.json`（最近动作时间、服务端确认分），180 秒没心跳进程退出，由比赛守护重启并加载记忆检查点。
- 连续同因失败、没有新物品/涨分/位移时挂起目标并插入破局作业（C-1321）。

## 四、规划层

| 部件 | 文件 | 作用 |
|---|---|---|
| 目标台账 | `loop/goals.py` | 113 个 `GoalSpec`：分值、前置目标与物资、主技能、预算、止损、需要的地标；阶段 `draft → candidate → graduated → live` |
| 规则规划 | `loop/policy.py`（`RulePlanner`） | 按台账性价比与当前状态挑目标，展开最近的可执行前置技能；生存补给与安全永远优先 |
| 战略编排 | `loop/strategy.py`、`strategy_async.py` | `rule`/`llm`/`legacy` 三种战略；`llm` 只在边界事件异步问模型，当拍由规则继续，永不阻塞等模型 |
| 候选与闸门 | `planner/objective.py`、`loop/objective_opportunities.py`、`loop/side_target_gate.py` | 生成可选目标菜单，处理顺路机会、夜间闸门、地标静音、钻石/下界先后次序 |
| 技能选择 | `planner/skill_choice.py` | 技能菜单、参数校验、验证等级过滤（`min_verified`） |
| 上下文 | `loop/context.py` | 给模型的战略摘要剥离坐标与 id，限 2,000 字 |

## 五、技能层

- **L3 意图技能**（`@register`，模型和规则都能选）：按领域分文件，最大的几个是 `escape.py`（脱困）、`night_shelter.py`（夜间避险与夜里挖矿）、`iron.py`、`diamond.py`、`world_memo.py`、`mine_return.py`、`survival_food.py`。按文件名前缀，下界相关 21 个、岩浆 9 个、夜间 8 个、矿道 7 个、钻石 7 个。
- **L2 战术原语**：`nav.py`、`sightline.py`（眼高 1.62/潜行 1.27，3D 体素视线，全仓测距唯一来源）、`mine_shaft.py`（共享主矿井、鱼骨支巷、台阶下探）、`escape.py`、`reach.py` 等，只给 L3 调。
- **验证等级**：每个技能标 `verified="live"`（真机跑通）或 `"offline"`（只过离线单测）。连官方端点时默认只放行 `live`；比赛守护起的 bot 与挂机一致全部放行（12-05 热修 `009d131`，开赛自检 `preflight.check_gate_parity` 保证比赛与挂机放行同一套）。

## 六、世界记忆（`skills/world_memo.py`）

`WorldResourceMemo` 把看到的东西记成台账：资源点（矿石、木头、岩浆源，带 `untested / depleted / unreachable` 状态和冷却）、地标（群系与结构指纹）、矿道网络与主矿井、钻石营地、岩浆池、营地与箱子、门框半成品。原子落盘为 `memo.json`，断线重连和比赛换版都接着用。

## 七、可观测与可复现

| 产物 | 作用 |
|---|---|
| `timeline.jsonl` | 每个技能开始/结束、每一步动作与结果 |
| `http_tape.jsonl` | 每次 API 调用的请求与返回（脱敏），可离线 `--replay` 确定性重放 |
| `progress_curve.jsonl` | 服务端分数与里程碑随时间的曲线 |
| `incidents/INC-*.json` | 异常包（含运行参数），可直接本地重放 |
| `card_hit` 命中标记 | 每张修复卡在改动处打标记，日志里出现才说明改动在游戏里真被走到（见 02） |

## 八、规模（12-05 赛后 `main`）

| 目录 | 文件数 | 行数 |
|---|---:|---:|
| `loop/` | 49 | 38,440 |
| `planner/` | 7 | 2,698 |
| `skills/` | 202 | 142,802 |
| 顶层（`runtime.py` `client.py` `match_run.py` `preflight.py` 等） | 11 | 7,297 |
| 离线单测 `code/tests/` | 437 个文件 | 8,022 条 |
