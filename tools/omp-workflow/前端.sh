#!/usr/bin/env bash
# 在 Chrome 里打开前端：没开就先开（后台跑，关终端不影响）。用法：前端.sh [会话目录] ｜ 前端.sh stop
set -eu
kit="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="${AIAMC_MAIN_REPO:-$(cd "$kit/../mc-agent-2026" && pwd)}"
port="${AIAMC_PORT:-8799}" gw="${AIAMC_GATEWAY:-http://127.0.0.1:8787}" url="http://127.0.0.1:${AIAMC_PORT:-8799}/"
if [ "${1:-}" = stop ]; then  # 按监听端口找进程，不按命令行文字找，免得误杀别的
  pid="$(ss -ltnpH "sport = :$port" | grep -o 'pid=[0-9]*' | head -1 | cut -d= -f2)"
  if [ -n "$pid" ] && grep -qa panel.py "/proc/$pid/cmdline"; then kill "$pid"; echo 已停; else echo 没在跑; fi; exit
fi
sess="$(realpath -m "${1:-$repo/code/mcagent/logs/soak-omp}")"
py="$repo/.venv/bin/python"; [ -x "$py" ] || py=python3
up() { curl -fsS --noproxy '*' -m 3 "$url" >/dev/null 2>&1; }
if ! up; then
  mkdir -p "$sess"
  ( cd "$kit"; setsid nohup "$py" -B panel.py "$sess" --port "$port" --gateway "$gw" >"$sess/panel.log" 2>&1 < /dev/null & )
  for _ in $(seq 40); do up && break; sleep 0.25; done
fi
up || { echo "前端没起来，看 $sess/panel.log" >&2; exit 1; }
echo "前端 $url"
for b in google-chrome-stable google-chrome chromium xdg-open; do
  if command -v $b >/dev/null; then setsid "$b" "$url" >/dev/null 2>&1 < /dev/null & break; fi
done
