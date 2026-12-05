#!/usr/bin/env bash
# 平稳重启派工（dispatch.py）和挂机（soak.py），让改过的 cards.py / dispatch.py / soak.py 生效。
# 用法：bash 重启派工挂机.sh            两个都重启（挂机要等各道跑完当前段，最长约 30 分钟）
#       bash 重启派工挂机.sh --now      两个都重启，挂机立即掐断（等于 ctrl-c：bot 先下线，几十秒内退出；没跑完的半段作废、重启后重跑）
#       bash 重启派工挂机.sh --dispatch 只重启派工（一两分钟）
# 做法：放 STOP 文件让它们自己收尾退出 → 等退出 → 删 STOP → go.sh 把没在跑的补起来（网关、前端、tern 窗口在跑的不动）。
set -euo pipefail
kit="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="${AIAMC_MAIN_REPO:-$(cd "$kit/../mc-agent-2026" && pwd)}"
sess="$repo/code/mcagent/logs/soak-omp"
only_dispatch=0; now=0
[ "${1:-}" = "--dispatch" ] && only_dispatch=1
[ "${1:-}" = "--now" ] && now=1

soak_alive() { python3 - "$sess/state.json" <<'P'
import json,sys
try:
    pid=json.load(open(sys.argv[1]))["pid"]; sys.exit(0 if b"soak.py" in open(f"/proc/{pid}/cmdline","rb").read() else 1)
except Exception: sys.exit(1)
P
}

touch "$sess/dispatch/STOP"
[ "$only_dispatch" = 1 ] || touch "$sess/STOP"

echo "$(date +%T) 等派工退出…"
until flock -n "$sess/dispatch/lock" true 2>/dev/null; do sleep 5; done
echo "$(date +%T) 派工已退出"

if [ "$only_dispatch" = 0 ]; then
  if [ "$now" = 1 ]; then
    pid=$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["pid"])' "$sess/state.json")
    echo "$(date +%T) 掐断挂机（pid $pid），等 bot 下线…"
    kill -TERM "$pid" 2>/dev/null || true
  else
    echo "$(date +%T) 等挂机各道跑完当前段退出（最长约 30 分钟，可以先去干别的）…"
  fi
  while soak_alive; do sleep 15; done
  echo "$(date +%T) 挂机已退出"
fi

rm -f "$sess/STOP" "$sess/dispatch/STOP"
bash "$kit/go.sh"
echo "$(date +%T) 重启完成"
