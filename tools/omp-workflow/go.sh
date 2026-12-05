#!/usr/bin/env bash
# 一键：网关 → 常驻挂机 → 派工 → 前端 → tern 里两个对话窗口（AIAMC=总控，AIAMC-参谋=讨论点子）+ Chrome 前端。重复运行只补没在跑的，不会重开。
# 用法：go.sh [会话目录] [--branch 分支] [--lanes 总道数，默认 flow.json 的 main_lanes+exp_lanes] [--seconds 3600，三个游戏日]
set -euo pipefail
kit="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="${AIAMC_MAIN_REPO:-$(cd "$kit/../mc-agent-2026" && pwd)}"
sess="$repo/code/mcagent/logs/soak-omp"
[ $# -gt 0 ] && [ "${1#--}" = "$1" ] && { sess="$(realpath -m "$1")"; shift; }
branch=feat/soak-omp-de7 lanes=0 seconds=3600 port="${AIAMC_PORT:-8799}" gw="${AIAMC_GATEWAY:-http://127.0.0.1:8787}" name="${AIAMC_TERN:-AIAMC}"
while [ $# -gt 0 ]; do case "$1" in
  --branch) branch="$2"; shift 2;; --lanes) lanes="$2"; shift 2;; --seconds) seconds="$2"; shift 2;;
  *) echo "不认识 $1" >&2; exit 2;; esac; done
py="$repo/.venv/bin/python"; [ -x "$py" ] || py=python3
mkdir -p "$sess"

# tern 没开就开一个窗口
if ! tern ls >/dev/null 2>&1; then
  setsid tern "$repo" >/dev/null 2>&1 < /dev/null &
  for _ in $(seq 60); do tern ls >/dev/null 2>&1 && break; sleep 0.5; done
  for _ in $(seq 40); do tern inspect 2>/dev/null | grep -q ' window "' && break; sleep 0.5; done; sleep 1   # 等窗口把自己的标签开完，免得落进总控会话
fi
tern ls >/dev/null || { echo "tern 没起来" >&2; exit 1; }
tern inspect 2>/dev/null | grep -q ' window "' || { (cd "$HOME"; setsid tern >/dev/null 2>&1 < /dev/null &); sleep 2; }   # 会话还在、窗口没了就补一个
has() { tern ls --json | python3 -c 'import json,sys
n=sys.argv[1]
def walk(x):
    if isinstance(x,dict): return x.get("name")==n or x.get("title")==n or any(map(walk,x.values()))
    return isinstance(x,list) and any(map(walk,x))
sys.exit(0 if walk(json.load(sys.stdin)) else 1)' "$1"; }
fresh=1; has "$name" && fresh=0
afresh=1; has "$name-参谋" && afresh=0

# 后台件放在单独的 tern 会话里，不占总控窗口
svc() { # 标题 目录 命令...
  local t="$1" d="$2"; shift 2
  if has "$name-后台"; then tern new tab "$name-后台" --cwd "$d" --keep-open -- "$@" >/dev/null
  else tern new session "$name-后台" --cwd "$d" --keep-open -- "$@" >/dev/null; fi
  echo "已启动 $t"; }
# 12-03：网关目录看 flow.json gw_dir（官方网关 1.3.27 没有 /healthz，有 HTTP 回应就算在）
gwdir=$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1])).get("gw_dir") or "")' "$kit/flow.json" 2>/dev/null); gwdir="${gwdir:-$repo/tools/local-api-bridge}"
curl -sS -m 2 -o /dev/null "$gw/healthz" >/dev/null 2>&1 || svc 网关 "$gwdir" fish -lc "npm start"
alive() { python3 - "$sess/state.json" <<'P'
import json,sys
try:
    pid=json.load(open(sys.argv[1]))["pid"]; sys.exit(0 if b"soak.py" in open(f"/proc/{pid}/cmdline","rb").read() else 1)
except Exception: sys.exit(1)
P
}
alive || svc 挂机 "$repo" fish -lc "python3 -B '$kit/soak.py' '$sess' --branch '$branch' --base-ref main --lanes $lanes --seconds $seconds --base-url '$gw/api/v1'"
for _ in $(seq 60); do [ -d "$sess/worktrees/fixer" ] && break; sleep 0.5; done
flock -n "$sess/dispatch/lock" true 2>/dev/null && idle=1 || idle=0; [ -e "$sess/dispatch/lock" ] || idle=1
[ "$idle" = 1 ] && { rm -f "$sess/dispatch/STOP"; svc 派工 "$repo" fish -lc "python3 -B '$kit/dispatch.py' '$sess' run"; }
bash "$kit/前端.sh" "$sess"   # 用 Chrome 看；不用 tern 的内嵌浏览器：缺 WPE WebKit 时会让 tern 窗口崩溃

pick='import json,sys
def f(x):
    if isinstance(x,dict):
        for k in ("block","pane","id"):
            if isinstance(x.get(k),(str,int)): return x[k]
        for v in x.values():
            r=f(v)
            if r is not None: return r
    if isinstance(x,list):
        for v in x:
            r=f(v)
            if r is not None: return r
print(f(json.load(sys.stdin)))'
if [ "$afresh" = 1 ]; then
  tern new session "$name-参谋" --cwd "$sess/worktrees/fixer" --keep-open -- fish -lc "'$kit/start.sh' '$sess' advisor '你好。先读 $sess/brief.md 了解现状，用三四句话告诉用户现在的进度和最值得讨论的地方，然后问他今天想聊什么点子。'" >/dev/null
else
  echo "参谋窗口 $name-参谋 已在 tern 里"
fi
# 12-03：后台角色（判卡、分诊、innovator）实时查看窗口
has "$name-后台角色" || tern new session "$name-后台角色" --cwd "$kit" --keep-open -- fish -lc "python3 -B '$kit/rolewatch.py' '$sess' judge triage innovator" >/dev/null
if [ "$fresh" = 1 ]; then
  id="$(tern new session "$name" --cwd "$sess/worktrees/fixer" --keep-open --json -- fish -lc "'$kit/start.sh' '$sess' main '启动：先看 dispatch.py status 和 cards list，用几句话告诉用户现状，再启动 watch。会话目录 $sess ，套件目录 $kit'" | python3 -c "$pick")"
  tern focus "$id" >/dev/null 2>&1 || true
else
  tern ls --json | python3 -c 'import json,sys
for s in json.load(sys.stdin)["sessions"]:
    if s["name"]==sys.argv[1]: print(s["tabs"][0]["blocks"][0]["id"])' "$name" | xargs -r tern focus >/dev/null 2>&1 || true
  echo "总控窗口 $name 已在 tern 里"
fi
echo "总控：tern 会话 $name ｜ 参谋：tern 会话 $name-参谋 ｜ 前端：http://127.0.0.1:$port/ ｜ 停挂机：touch $sess/STOP"
