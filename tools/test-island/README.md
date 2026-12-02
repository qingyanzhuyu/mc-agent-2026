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
