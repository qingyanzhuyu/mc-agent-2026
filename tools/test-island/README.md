# `tools/test-island` — 自建测试服虚空岛、场景布置与快照恢复（物理隔离）

> **赛事合规隔离声明（`AGENTS.md` §2B）**
> - 本目录仅用于赛前队内自建 `1.21.11` 原版测试服的环境准备与多轮快照重置。
> - 比赛运行时代码 `code/mcagent/` **严禁且从未导入**本目录下的任何代码；本脚本完全基于 Python 标准库实现，不污染 `pyproject.toml`。

## 功能与用法

在测试服 `server.properties` 开启 `enable-rcon=true`、`rcon.port=25575`、`rcon.password=<密码>` 后：

```bash
# 1) 干跑预览将下发的 RCON 指令（无需连服务器）
python3 tools/test-island/rcon_ctl.py --dry carve-void --center 0,0 --radius 40
python3 tools/test-island/rcon_ctl.py --dry scene night_combat --player agy_soak1

# 2) 分别测试 keepInventory=true 与 keepInventory=false 两种死亡恢复衔接
RCON_PASS=yourpass python3 tools/test-island/rcon_ctl.py gamerule --keep-inventory false

# 3) 免漫长前戏一键跳入黑夜战斗 / 残血饥饿 / 石器前置场景
RCON_PASS=yourpass python3 tools/test-island/rcon_ctl.py scene night_combat --player agy_soak1 --origin 0,70,0

# 4) 每轮演练前清理掉落物/进度或调用停服快照恢复脚本，并把快照号传给 mcagent.loop
SNAP=$(python3 tools/test-island/rcon_ctl.py reset-episode --player agy_soak1 --restore-hook ./restore_world.sh)
cd code && uv run python -m mcagent.loop --local-target --soak --user agy_soak1 --world-snapshot "$SNAP"
```

## C-241：首夜羊毛 → 造床 → 入睡配对（仅 `local-target`）

| 场景 | 唯一起点差异 |
|---|---|
| `day1_wool_bed` | 起点外 7–11 格共三只成年、未剪白羊 |
| `day1_wool_bed_no_sheep` | 相同地形，无羊 |

41×41 的干燥草地，西侧有露天铁矿、煤矿、工作台和熔炉。第 0 日 8000 tick、晴天、石器进度已解锁；带石剑、石镐、8 原木、12 木板、4 木棍、3 圆石、8 熟牛肉，无羊毛、床、剪刀。关闭自然刷怪，保留正常掉落和单玩家睡过夜；**不以死亡率或整体分数变化记收益**。规则名见 [Java 1.21.11 · Game Rules](https://www.minecraft.net/en-us/article/minecraft-java-edition-1-21-11#game-rules)；成年/未剪/颜色用 [羊实体 NBT](https://minecraft.wiki/w/Sheep#Entity_data) 核验。

### 一次性制作归档

专用 Java 1.21.11 原版回环服（默认英文服务端回执）和专用本地桥；`MC_HOST`、`MC_PORT` 显式指向这个服，不能用联调桥默认共享服。`spawn-protection=0`。两个场景各从**同一份洁净虚空底图**复制，确保无外来羊、无高空遮挡；同一个专用本地角色、同一 `ORIGIN`，确认半径 64 的相关区块已加载，夹具不与任何其它测试并行。

```bash
FIXTURE_REPO=$(pwd -P)             # 包含本脚本的仓库
BOT=c241_fixture
ORIGIN=0,64,0
SCENE=day1_wool_bed                # 另一次换成 day1_wool_bed_no_sheep
# 专用角色已在主世界上线，但未启动任何 campaign。
python3 "$FIXTURE_REPO/tools/test-island/rcon_ctl.py" --host 127.0.0.1 \
  scene "$SCENE" --exclusive --stage --player "$BOT" --origin "$ORIGIN" \
  > "$SNAP_ROOT/$SCENE.setup.log"
# 审核 setup.log；控制台 save-all flush、stop 并停桥后：
tar -C "$(dirname "$WORLD")" -cf "$SNAP_ROOT/$SCENE.tar" "$(basename "$WORLD")"
```

`WORLD`、`SNAP_ROOT` 是绝对路径，`RCON_PASS`/`RCON_PORT` 从环境获取。归档包含完整活动世界（包括 `level.dat`、玩家数据、进度和区块/实体），此后保持只读。`--stage` 暂停日时与羊 AI，防止存档、启服、登录或预检改变起点；runner 在交给普通 campaign 前解除二者，羊可正常逃跑，日时正常推进。不加 `--stage` 则直接布置为流动时钟、正常 AI，不用于归档。

### 运行四轮

准备两个无本地 `code/mcagent/.env` 的干净工作树：C-023 的基线与含 C-023 的版本，固定同一个已安装依赖的 `PROJECT`。`RESTORE_HOOK` 是队内服务管理脚本的绝对可执行路径，接口为 `RESTORE_HOOK ARCHIVE PLAYER`。每次调用必须停旧桥和旧 MC 服、移开上一臂的活动世界、从 `ARCHIVE` 解包到原路径（不覆盖归档），再启动同配置的 **MC 服、RCON 和空会话桥**；等 `/healthz` 与 RCON 可用再返回 0。不要在 hook 登录、发装备、修复进度、放羊、改日时或启动 bot。启动后由 runner 登录专用角色，先读桥的状态/背包/已完成进度/羊群，再用同服 RCON 核验独占、世界规则、日时和羊 NBT；预检不进计时。

```bash
for SCENE in day1_wool_bed day1_wool_bed_no_sheep; do
  PYTHONPATH="$FIXTURE_REPO/code" python3 "$FIXTURE_REPO/tools/test-island/wool_bed_pair.py" \
    --exclusive --scene "$SCENE" --origin 0 64 0 --player "$BOT" \
    --base "$BASE_REPO" --card "$C023_REPO" --project "$PROJECT" \
    --snapshot "$SNAP_ROOT/$SCENE.tar" --restore-hook "$RESTORE_HOOK" \
    --api-base http://127.0.0.1:8787/api/v1 --output "$SNAP_ROOT/c241-runs" || break
done
```

runner 对每臂独立恢复同一个 SHA-256 归档、运行 `--mode campaign --strategy rule`，无 `--goal`、`--skill`、checkpoint 和 Safety 覆盖。首份就绪日时只容许启动后的 100 tick，两臂差最多 40 tick；库存含槽位、耐久，预检也比较状态、进度与羊群。RCON 每 0.25 秒只读日计数，到第 1 日（自然天明或睡过夜）即请求结束；没到黎明、起点不匹配或回执不完整则不出配对报告。使用新 `--output` 复测，保留失败臂原始日志。跑完或失败后关闭专用桥和测试服；报告不写入 `soak.py`/`abdiff.py` 或冷启动基线池。

在 `<output>/<scene>/<sha256>/report.json` 按 `base`/`card` 对比：

- `first_roadside_sheep` 只取 campaign 沿途扫描；预检见羊不算策略看到羊。用 `dedicated_hunt`、`scan_wool`、`wool_hunt_steps`、`wool_pickup` 和 `bed_chain_outcomes` 查漏派、接近受阻或拾取失败。
- `first_same_color_three` 只认真实背包同一颜色达 3；`bed_craft_attempts` 区分请求失败和成功产出。`sleep_progress` 是服务端进度证据；没有时不要把放床或一次交互当作入睡。`night_shelter_s` 累计派发区间并在黎明截断，含未结束的避难技能。所有时间相对 campaign 就绪，不含恢复。
- 无羊场景 `negative_control_pass` 要求两臂专程猎羊与羊毛返表均为 0；用 `iron_dispatches`、`first_iron_in_inventory_s` 和 `iron_progress` 排查是否侵占铁线。两侧的普通觅食、非羊毛返表不算违反负对照。

冷启动仅继续监测遇羊概率与整体副作用；没有遇羊的轮次不能判 C-023 羊毛成床闭环失败。

## 蜂蜡链：满巢／未满巢配对 + 独立涂蜡轮

**只用于独占的队内 Vanilla Java 1.21.11 副本和专用离线角色。** HTTP API、网关的 Minecraft 后端和 RCON 都必须是数字回环地址；不要用共享挂机服或端口转发。布置会覆盖站点周边地形、清除近区实体与角色进度、冻结晴天日时、关闭自然刷怪。选已加载、无出生点保护、周边无其它蜂巢/资源干扰的平坦站点。

1. 让专用角色在线空闲，不启动策略。分别用下列场景布置两份**独立归档**；每次布置后等角色落地，正常停服保存世界及该角色的 `playerdata` 和 `advancements`。不单独保存区块、不复制在线存档。

   ```bash
   python3 tools/test-island/rcon_ctl.py scene honey_full --player honey_bot --origin 128,72,128
   # 存成 $HONEY_ARCHIVE 后，在同几何的副本重新布置：
   python3 tools/test-island/rcon_ctl.py scene honey_wax_full --player honey_bot --origin 128,72,128
   # 存成 $WAX_ARCHIVE
   ```

   两个场景都有平整石质承重、空烟柱、近场沙、空普通熔炉和工作台；起始包有木、煤和食物，没有玻璃、瓶或营火。涂蜡轮额外带剪刀、铜块和斧，未发蜜脾。`honey_unripe` 可用 `--dry scene honey_unripe` 单独预览，但**配对不另存未满归档**：未满臂同样恢复 `$HONEY_ARCHIVE`，只把已核验的蜂巢从 `honey_level=5` 改为 `0`。巢内外均无蜂，不靠活体采蜜填充。

2. 准备队内可信可执行恢复 hook，接收 `<归档绝对路径> <玩家名>`。每次停服并恢复完整归档，启动该 Vanilla 副本和全新空闲的 `tools/local-api-bridge` 后返回；不要登录、改日时、补物资或跑策略。依赖已安装在 `--project` 对应的 UV 环境。`--workspace` 选要测的代码树；验 C-072 须选含其备料/挂起逻辑的版本。

   ```bash
   export MC_API_BASE=http://127.0.0.1:8787/api/v1
   # 从本地秘密配置加载 RCON_PASS；RCON_HOST 默认 127.0.0.1。
   python3 tools/test-island/honey_preflight.py \
     --workspace "$WORKTREE" --project "$REPO" \
     --snapshot "$HONEY_ARCHIVE" --wax-snapshot "$WAX_ARCHIVE" \
     --restore-hook "$RESTORE_WORLD" --player honey_bot --origin 128 72 128 \
     --seconds 180 --output "$NEW_PAIR_DIR"
   ```

3. 每轮启动正常 `campaign --strategy rule --goal …` 前核验：归档 SHA-256、角色、日时、蜂巢、承重/烟柱/工位、精确背包和未完成目标。复用已验收的本地会话，不直接调技能，不载入旧 checkpoint。世界与角色标识来自同一封存归档；两臂起点除蜜量必须一致。运行日志再次核验角色起点和配置。起点失配或运行日志不完整，保留 `rejected.json` 和原日志，不生成正式配对报告。观察口径见 [规范 v1.3.21 §3.1–3.4、§3.7、§4.1、§4.4、§4.9](../../docs/99-原始记录/api-spec-v1.3.21.md)。

`report.json` 逐臂列出命中证据：满巢的砂入炉、玻璃产出、空瓶入包、交互前已点燃且中间净空的烟柱、蜜瓶入包与 `safely_harvest_honey`；独立涂蜡轮的剪巢、蜜脾入包、同一铜块涂蜡再脱蜡与 `wax_on`/`wax_off`。未满臂必须被运行中的程序实际观察且跑完预算，蜂巢相关移动、备料、交互请求（包含失败请求）均为零才通过；没观察到是 `not_observed`，不是通过。`goal_misses`、`outcomes`、`environment_blocked_goals`、HTTP 回执及原始 `out.log` 用于定位未达成的阻塞原文；`null` 表示缺少证据。

输出用独立的新目录，不放在挂机的 `main/`、`exp/` 或分段 A/B 目录内。此入口不登记冷启动基线；正常冷启动触达率和回归仍单独跑。

## 缺粮食物链配对（C-256）

使用独占、可覆写的 Vanilla 1.21.11 靶场。主世界用无结构的虚空超平坦，选出生保护区外的坐标，避免天然食材、未清空的地形和其他玩家干扰。RCON、HTTP 网关及网关的 Minecraft 后端都必须用数字回环地址；不得转发正式端点。布置会清背包、进度与附近实体，覆写地形，固定晴天白昼，停自然刷怪和随机刻；不改运行时 Safety。

| `--scene` | 独立起点（均有石剑） | 观察 |
|---|---|---|
| `food_carrot` | 饱食 12，干地、空口粮，仅近场成熟胡萝卜 | `gather_food` → 挖采/拾取 → 入包 → 进食 |
| `food_kelp` | 同上，仅一格深的带实底海带水槽、可达空炉和 4 煤 | 海带入包 → 装炉 → 后续独立租约回收 → 干海带入包 → 进食 |
| `food_empty_surface` | 饱食 12，干地实底，无食材 | 不凭空增粮；未派发不算通过 |
| `food_empty_mine` | 饱食 12，封顶矿道，无食材；站位比地表低 8 格而非极低 Y | `surface_food_access` 明确挡住且没有地下地表觅食调用 |
| `food_pantry_bread` | 饱食 12，3 小麦和近场工作台 | 原地加工面包并吃到 |
| `food_pantry_stew` | 饱食 12，红棕蘑菇各一和碗一 | 原地加工蘑菇煲并吃到 |
| `food_rotten_flesh` | 饱食 8，唯一食物为一份腐肉 | `use_item` 饱食正差；腐肉不计入常备口粮 |
| `food_leaves`（可选） | 饱食 12，只有一簇常驻橡叶 | 同簇工作量至多 4 格／3 秒；空收后若再次看到同簇才验证 90 秒暂避，随机苹果不影响通过 |

先让靶场专用玩家独自在线且空闲。每个场景从干净世界布置、停服归档一次（包括玩家数据）。布置从满饱食用原版饥饿效果校准目标值并清掉效果，快照前读回验证；`--dry scene` 仅预览，不连服务器。

```bash
export MC_API_BASE=http://127.0.0.1:8787/api/v1
SCENE=food_carrot
python3 tools/test-island/rcon_ctl.py scene "$SCENE" --player forage_bot --origin 128,70,128
# 停服归档为 $SCENE_ARCHIVE；每个场景用自己的归档。
python3 tools/test-island/food_forage_pair.py \
  --scene "$SCENE" --project "$REPO" --base "$BASE_WORKTREE" --card "$CARD_WORKTREE" \
  --snapshot "$SCENE_ARCHIVE" --restore-hook "$RESTORE_WORLD" \
  --player forage_bot --origin 128 70 128 --seconds 180 --output "$PAIR_OUTPUT"
```

可执行恢复 hook 接收 `<归档绝对路径> <玩家名>`；每臂停服，从该归档恢复世界和玩家数据，重启本地服、专用网关并让该玩家在线就绪。不要为任一臂二次发料或载入旧检查点。驱动在每次恢复前后校验归档 SHA-256，通过 RCON 只读核对饱食、背包、时间、地形和附近无生物/掉落物，再核对 campaign 自己最初的状态和背包。两臂用同一正常规则 `campaign`，不传 `--goal`、`--skill`，不占模型额度。测 C-138 时，卡臂用带 C-138 机制的工作区；驱动不向任一臂注入技能。

`$PAIR_OUTPUT/$SCENE/<sha256>/report.json` 和各臂 `prepared.json`、`timeline.jsonl`、`http_tape.jsonl` 独立于冷启动和分段报告。先看起点是否可比，再看两臂 `stages` 及未达理由。采拾回执和就绪租约不是实收入包的替代；胡萝卜及海带均预置足量来源，实测底仓须在同份背包观测中看到至少 8 点本场食物。只对已实际入包、可吃的食物计点，不重复计租约或累加已经吃掉的份量。退出 `0`：卡臂通过；`1`：可比但机制未证实或越过安全门；`2`：无效配对。换 `--output` 复测同档，不覆盖证据。隔离场景不用于外推真实收益或死亡差。回执字段见 [API v1.3.21 §3.1–3.6、§4.2、§4.5、§4.8–4.9](../../docs/99-原始记录/api-spec-v1.3.21.md)。

## C-270：同炉未取铁的跨进程 A/B（仅 `local-target`）

**用下列靶场命令判 C-270，不用公共分段 A/B。** G-1439 的普通 `campaign` 没运行双进程夹具，不能验收本卡。独占试验的两臂各有装炉、续跑日志；C-270 标记来自靶场 bot 核验批次、阻止补料或确认入包的分支，C-260 标记分别证明写盘与恢复。判卡读配对 `report.json` 和这些原始日志。

1. 复用 C-262 的 `iron_vein`；未合入时，用 `bf3a0dc` 工作树的 `rcon_ctl.py scene iron_vein --exclusive --player "$BOT" --origin "$X,$Y,$Z"`（该提交 README「铁线配对夹具」有布置及读回说明）。布置完成后 `save-all flush`、停服，将**未装炉**的完整世界（区块、玩家数据与进度）封成单份只读归档。
2. 使用 Linux、独占队内 Java 1.21.11 服、专用角色和本地桥。HTTP、桥的 `MC_HOST` 和 `RCON_HOST` 均用数字回环，不得代理或转发；桥与 RCON 指向同一服。开始前服和桥已就绪、无人在线、无其它控制器或强加载矿区的设施。设置 `RCON_PASS`、`RCON_PORT`（默认 25575）；`MC_PASS` 默认 `localdev`。
3. 可信可执行 `$RESTORE_WORLD` 接收 `ARCHIVE PLAYER`，每臂开始前停服和桥，从归档替换**完整活动世界**，重启原端点，等待 RCON、`/healthz` 就绪后返回。不得修改归档、登录、补料或预装炉。**同臂两个进程之间不运行 hook，也不停服。**
4. 用 C-260 单卡提交 `6cd4109` 与其直接父提交 `ca6d6c4` 的干净工作树。已含 C-260 的测试分支不能当基线。`$PROJECT` 指向已安装锁定依赖的 UV 项目。

```bash
export MC_API_BASE=http://127.0.0.1:8787/api/v1
python3 tools/test-island/furnace_resume.py --isolated-local-target \
  --project "$PROJECT" --base "$BASE_WORKTREE" --card "$CARD_WORKTREE" \
  --snapshot "$SNAPSHOT_ARCHIVE" --restore-hook "$RESTORE_WORLD" \
  --player "$BOT" --origin "$X" "$Y" "$Z" --output "$PAIR_OUTPUT"
```

- **装炉：** 每臂独立目录及 `--checkpoint`。沿用 C-262 的规则派发 `--goal smelt_iron --no-stop-on-goal`，不覆盖技能参数。出现 `smelt_lease_started` 后在技能边界停机，核对内存租约与同炉未取批量，再断开。已取的首锭不计入重启批量；卡臂须有同批检查点及 C-260 写盘命中，基线须有内存租约而无同批落盘。
- **续跑：** 确认断开后至少等 31 秒，用同一账号、世界和检查点启动不带 `--goal` 的普通规则 campaign。不强派 `collect_only`。如果策略试图给炉加料或燃料，在发送请求前停止并记录 `refill_prevented`。仅在原地可达时打开诊断炉窗，不计入 campaign 首次开炉。连接及炉窗字段见 [API v1.3.21 §2、§4.9、§7](../../docs/99-原始记录/api-spec-v1.3.21.md)。
- **判读：** 先看 `comparable`、逐臂 `comparison_issue`、起点／批次／重启前铁锭是否匹配。`metrics` 记录首次 `collect_only`、实际开炉、同炉铁锭入包时间、铁矿扫描／挖掘、内存销账；对照 C-260 恢复命中和最终检查点。`restored_and_collected` 与未恢复但通过旧炉取回的 `old_furnace_collection` 分列。以实际炉窗输出、燃烧和进度判读；区块不推进时不以墙钟到期代替产出，看不到后续炉窗则不推断最终炉况。
- **产物：** `$PAIR_OUTPUT/furnace-resume/<归档 SHA-256>/` 保留恢复回执、分阶段原始日志、重启前检查点副本及最终检查点。装炉／续跑预算默认 600／180 秒（`--load-seconds`／`--resume-seconds`）。退出 `0`：两臂可比且卡臂恢复、取完、销账均证实，不要求基线失败；`1`：未证实或不可比；`2`：参数或独占锁拒绝。结束后关闭专用桥和服；复跑用新 `--output`，不要将产物放进公共挂机日志池或计入冷启动基线。
