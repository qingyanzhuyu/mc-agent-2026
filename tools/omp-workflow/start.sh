#!/usr/bin/env bash
# 用法：start.sh <会话目录> [main|advisor] [omp 其他参数]   main=总控（默认），advisor=参谋。会话目录由 soak.py 建好（go.sh 会自动处理）
set -euo pipefail
kit="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
sess="$(cd "${1:?用法: start.sh <会话目录> [main|advisor]}" && pwd)"; shift
role=main; case "${1:-}" in main|advisor) role="$1"; shift;; esac
ws="$sess/worktrees/fixer"
[ -d "$ws" ] || { echo "找不到 $ws，先启动挂机 soak.py（或直接用 go.sh）" >&2; exit 1; }
repo="$(dirname "$(git -C "$ws" rev-parse --path-format=absolute --git-common-dir)")"
mkdir -p "$sess/variants"
export AIAMC_SESSION="$sess" AIAMC_REPO="$repo"
export OMP_SKIP_SETUP=1   # omp 升级后会弹设置向导，挡住总控；想设置就单独跑一次 omp
cfg=(--config "$kit/config.yml")
[ -n "${AIAMC_FALLBACK:-}" ] && cfg+=(--config "$kit/fallback.yml")
key=default; [ "$role" = advisor ] && key=advisor
mf="$kit/config.yml"; [ -n "${AIAMC_FALLBACK:-}" ] && mf="$kit/fallback.yml" && key=default
model="$(sed -n "s/^   $key:[[:space:]]*\([^[:space:]]*\).*/\1/p" "$mf" | head -1)"
# 12-01 起总控、参谋走 agy（agy.json 里列了就走）：自定义 agent 在 agyws/，专用工具走 MCP，权限由 agy_guard.py 钩子管
agym="$(python3 -B "$kit/agyconf.py" model "$role")"
if [ -z "$agym" ] && [ -z "${AIAMC_SKIP_CHECK:-}" ] && ! python3 -B "$kit/check_models.py" "$key"; then   # 走 agy 的角色不用测 omp 那边的模型
  echo "$role 的模型 $model 调不通，没有启动。修好后再来，或显式用 AIAMC_FALLBACK=1 换成 6.2-sol。" >&2; exit 1
fi
if [ -n "$agym" ]; then
  export AIAMC_ROLE="$role"
  if [ "$role" = advisor ]; then
    { cat "$kit/advisor.md" "$kit/查错因.md"; if [ -s "$sess/已查明.md" ]; then printf '\n'; tail -c 12000 "$sess/已查明.md"; fi; if [ -s "$sess/参谋备忘.md" ]; then printf '\n# 用户的长期要求（参谋备忘）\n'; tail -c 4000 "$sess/参谋备忘.md"; fi; } > "$sess/.参谋提示.md"
    name="$(python3 -B "$kit/agyconf.py" prepare advisor "$sess/.参谋提示.md" read,grep,glob,web_search)"
  else
    { cat "$kit/main.md"; if [ -s "$sess/总控备忘.md" ]; then printf '\n# 用户的长期要求（总控备忘）\n'; tail -c 4000 "$sess/总控备忘.md"; fi; if [ -s "$sess/已查明.md" ]; then printf '\n'; tail -c 12000 "$sess/已查明.md"; fi
      printf '\n# agy 下的用法\n- 专用工具 cards、game_query、py_analyze、remember 在 MCP 服务 aiamc 里。\n- 终端没有工作目录参数，也不能用管道、分号；git 用 git -C <目录>。\n- 等派工通知由对话窗口（chat.py）代办：不要自己跑 watch.py（终端也不让跑）。通知会以【派工通知】开头的消息发给你，照「启动和每次醒来」处理，第 2 步重启 watch 跳过。\n- 你在对话窗口里，不用 ask 工具，有问题直接在回复里问用户。\n'; } > "$sess/.总控提示.md"
    name="$(python3 -B "$kit/agyconf.py" prepare main "$sess/.总控提示.md" read,grep,glob,wait,bash,web_search)"
  fi
  if [ -z "${AIAMC_SKIP_CHECK:-}" ] && ! python3 -B "$kit/check_models.py" "$role"; then
    echo "$role 的模型 agy/$agym 调不通，没有启动。" >&2; exit 1
  fi
  # 12-02：agy 自己的交互界面在这里有时不加载专用工具和钩子，改用 chat.py（后台常驻无头 agy，钩子可靠）；接着上次聊加 --resume
  exec python3 -B "$kit/chat.py" --session "$sess" --role "$role" --agent "$name" --model "$agym" --add-dir "$sess" --add-dir "$kit" "$@"
fi
if [ "$role" = advisor ]; then
  export AIAMC_ROLE=advisor
  { cat "$kit/advisor.md" "$kit/查错因.md"; if [ -s "$sess/已查明.md" ]; then printf '\n'; tail -c 12000 "$sess/已查明.md"; fi; if [ -s "$sess/参谋备忘.md" ]; then printf '\n# 用户的长期要求（参谋备忘）\n'; tail -c 4000 "$sess/参谋备忘.md"; fi; } > "$sess/.参谋提示.md"
  mkdir -p "$sess/advisor-sessions"   # 单独放，前端靠目录认出参谋；接着上次聊用 start.sh <会话> advisor -c
  exec omp --cwd "$ws" "${cfg[@]}" -e "$kit" --model "$model" --session-dir "$sess/advisor-sessions" \
    --append-system-prompt "$sess/.参谋提示.md" \
    --tools read,grep,glob,ask,todo,web_search,game_query,py_analyze,cards,remember "$@"
fi
{ cat "$kit/main.md"; if [ -s "$sess/总控备忘.md" ]; then printf '\n# 用户的长期要求（总控备忘）\n'; tail -c 4000 "$sess/总控备忘.md"; fi; if [ -s "$sess/已查明.md" ]; then printf '\n'; tail -c 12000 "$sess/已查明.md"; fi; } > "$sess/.总控提示.md"
exec omp --cwd "$ws" "${cfg[@]}" -e "$kit" --model "$model" \
  --append-system-prompt "$sess/.总控提示.md" \
  --tools read,grep,glob,wait,ask,todo,bash,game_query,py_analyze,cards,remember "$@"
