# omp-workflow：让 AI 改 bot 的开发流水线（赛后归档进仓库）

> 12-05 赛后从 `aiamc/omp-workflow`（和仓库并列的原地部署）归档进来。路径统一走 `_root.py`：放在仓库里时自动认 `tools/omp-workflow` 的上两级为仓库根，也可以用环境变量 `AIAMC_ROOT` / `AIAMC_REPO` 指定。
> 没带进来的：`agyws/`（由 `agyconf.py` 生成的 agy 工作区和权限日志）、桌面快捷方式、运行日志。卡片队列、挂机会话、比赛运行目录都在 `code/mcagent/logs/` 下（被 .gitignore 忽略）。
>
> 三块东西：
> 1. **卡片流水线**（`cards.py` `dispatch.py` `soak.py` `scope.py` `markcheck.py` + `agents/`）：发现问题写成卡 → 执行者（Codex）在卡片工作区里写 → 门禁（越界检查、命中标记、单测）→ 分段 A/B 挂机对比 → 判卡 → 热合入测试分支。12-02~12-04 三天留下 1287 张卡。
> 2. **比赛热修**（`match_fix.py` + 仓库里的 `code/mcagent/match_run.py`）：卡合进比赛分支 → 全量单测 → 打包进 `staged/` → 守护在 bot 本来就要下线（清怪重连）或 10 分钟内的安全时机换版，记忆续用，新版 180 秒内出问题自动回退。12-05 正式赛换版 28 次，每次掉线约 40 秒。
> 3. **监督**（`match_panel.py` `rank_panel.py` `tools/bot_watch.py` `tools/rank_watch.py` `tools/mem_guard.py`）：比赛页面、积分榜、死亡/回环/停滞提醒、内存保护。
>
> 设计说明见仓库 `docs/16-开发流水线与比赛热修.md`。

---

看 [协作框架.md](协作框架.md)：流程图、5 个角色、卡片怎么流转、流程参数、用法、自检结果、已知边界。旧版 12 角色流程备份在 `../omp-workflow-v1-12角色/`。

| 文件 | 作用 |
|---|---|
| `main.md` / `advisor.md` / `agents/` | 总控 / 参谋 / innovator、builder（执行者）、reviewer（审核员） |
| `config.yml` | omp 的模型（12-01 起只剩执行者 Codex 6.2-sol:xhigh 和它的 helper、smol 在用）；外加命令禁令 |
| **`agy.json`** | **12-01 起走 agy 的角色和模型**：总控、审核员、判卡 hydrogen-high，参谋、innovator neon-high。删掉某个角色就回到 omp |
| `agyconf.py` / `agy_mcp.py` / `agy_guard.py` / `agyws/` | agy 角色：生成自定义 agent（在 agyws/，已在 agy 设置里信任）、专用工具（MCP）、权限钩子（对应 guard.ts） |
| `项目要点.md` | agy 角色提示词里的项目背景（计分、红线、bot 分层、事实与推测），从仓库 AGENTS.md 和 rules-v2-draft.md 压缩来的；那两份改了大的要同步这里。agyconf 还会给每个 agy 角色加「工作守则」（原来 omp 自带系统提示里管主动查证的那部分）和专用工具参数说明 |
| **`chat.py`** | **总控、参谋的对话窗口**（start.sh 调）：后台常驻无头 agy（stream-json 多轮），你打字就是对话；总控窗口还替总控跑 watch，通知作为【派工通知】发给它。agy 自己的交互界面在这里有时不加载专用工具和钩子，所以不用。底部三行固定：状态栏（转圈 + 正在调的工具 + 这一轮用时）、额度栏（`agy -p /usage` 和 `omp usage` 官方命令查，两分钟一次，缓存在 <会话>/.quota.json）、输入行；工具调用 ✓/✗/⛔ 一行一个。接着上次聊：`start.sh <会话> main --resume`。窗口里每一行都追加进 <会话>/chat-<角色>.history（一直留着，`less -R` 看），重开窗口时先放回最近 5000 行。权限钩子的判定记在 agyws/guard.log |
| **`flow.json`** | **流程参数**：并行执行者数、实验道数、审核严格度、实验轮数、innovator 触发频率…… |
| `cards.py` | 卡片队列、每轮成绩、A/B 判定。`edit`（12-02）：innovator/参谋/总控改没开工或输了/丢了的卡，旧内容存 versions，输了丢了的回想法池；innovator 不能改用户提的卡 |
| `brief.py` | 全局简报（计分覆盖、主线近况、计划器目标、时间去向、反复错误、卡片成败） |
| **`dispatch.py`** | **事件触发派工**，要判断的事叫醒总控；`status` `pause` `resume` `ask` `innovate` |
| `soak.py` | 常驻挂机：1 主线道 + 2 实验道，判输赢、热合入、观察期、自动回退。12-02 起少见场景的卡连 2 段没命中就**潜伏**：先合进测试分支、任一道用到再单独判；合 main 用 `<测试分支>-verified`（去掉没判过的潜伏卡）。还看护网关：每 5 分钟把网关内存记进 `<会话>/gateway_mem.jsonl`，超过 flow `gw_restart_mb` 就等各道跑完这段后重启网关。12-03 起网关是**官方网关本身**（flow `gw_dir` = `aiamc/mc-agent-api-upstream`，钉在 1.3.27/703cf97，离线登录连自建服，端口 8787），不再用队里手抄的 `tools/local-api-bridge`；官方网关没有 `/healthz`，有 HTTP 回应就算在线。注意它默认**会跑步、会跑酷跳**（本地网关以前关掉了），挂机里 bot 更快也更饿 |
| `guard.ts` | 角色权限与工具（cards、game_query、py_analyze、remember、/decline） |
| `omprole.py` / `watch.py` | 无界面跑一个角色 / 攒一批通知再叫醒总控 |
| `gamelog.py` / `scope.py` | 日志库与报表 / 越界检查 |
| `markcheck.py` | 门禁里查命中标记打得对不对（12-02）：要在 bot 代码里、挨着这次的改动、不在旧函数开头 |
| `查错因.md` | 怎么从没拿到的分追到能改的那一行（12-02）：日志在哪、怎么翻、怎么问到根。拼进参谋（start.sh）和 innovator（omprole.py）的提示词；用户问「为什么做不到」时参谋直接去查 |
| `<会话>/已查明.md` | 查清过的原因和机制（12-02）：总控、参谋启动时读，omprole 派出的所有角色也带上（最后 8000 字）。总控/参谋/innovator/判卡用 MCP 工具 `finding` 追加 |
| 插队先测 `ab_first` | 卡上打这个标记（12-02）：A/B 队列排最前、单独成组（同批没写完的等最多 group_wait_minutes），卡道到段末让道给它（cards.first / soak.seg_pick / dispatch.first_batch） |
| 统一换新号 `seg_regen_before` | flow.json 里的时间（12-02）：这个时间之前开的号，下一段都换新号从头开。服务器换了地图生成时用，改 flow 就生效 |
| 0 分段不算 `seg_zero_until` | flow.json 里列修开局的卡号（12-02：C-354、C-355），innovator 加急写的「【零分开局】」卡带 zero_fix 也算。这些卡合入或作废前，段末总分为 0 的号退下来、这一段不交判不当基线：实验道停着（号留着当现场），修开局的卡出版本就用原号测它，都有结果后照常跑；0 道主线换新号。测的正是这些卡时照常算。设 [] 且没有 zero_fix 卡就关掉 |
| 大文件不互挡 `build_shared_files` | flow.json（12-02 用户嫌写卡慢）：policy / starter_skills / goals 这几个大文件，执行者写的时候不互相挡，可以几张卡同时改，真撞上了合入时在最新版上重写；`builders` 同时调到 8。设 [] 回到改同一个文件就排队。派工重启时已经写完提交的 building 卡直接过门禁，不从头重写 |
| 换不到最新版只搬不重写 `port_redo` | 12-02：写完、过了门禁的卡只因测试分支又合进别的卡而换不到最新版时，退回的任务改成"把旧 diff 搬到最新版"，用 align_model（快一档），不再按 xhigh 从头写；`max_base_lag` 2→5，少逼重写；12-03 再放宽到 10（等测太久被退回对齐的占写卡四成） |
| 冲突分诊 `triage` | 12-02：①没测过的卡合组冲突 3 次不再退回重写，先在自己的版本上单独测，赢了合入时再对齐；②要搬到最新版的卡先用 git merge-tree 量冲突，≤3 处且 ≤60 行直接交 align_model 对齐；③更大的交分诊员（agents/triage.md，agy hydrogen，不占 Codex）判 PORT 对齐 / REWRITE 正常模型重写（已判留下的要重新 A/B）/ DROP 扣下（innovator 可改卡救回）；分诊没跑成按对齐处理。flow.json `triage`、`triage_small_hunks`、`triage_small_lines`、`triagers` |
| **`go.sh`** | **一键启动**：网关、挂机、派工、前端，tern 里的总控和参谋两个窗口 |
| `start.sh` | `start.sh <会话> main` 起总控，`start.sh <会话> advisor` 起参谋（接着上次聊加 `-c`） |
| `panel.py` / `panel.html` / `前端.sh` / `AIAMC前端.desktop` | 前端 |
| `monitor.py` | 不是这套流程写的，别动 |

agy 角色只用不改动的官方 agy（无头 -p / 交互窗口），合 Antigravity 条款第 6 节；不要把 agy 的登录令牌接到 omp 或别的程序里。

改了 `config.yml` 或 `agy.json` 里的模型，先在 fish 里跑 `python3 -B check_models.py`：每个模型真调一次。模型列表里有，不等于能调通。
