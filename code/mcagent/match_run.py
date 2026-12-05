"""Supervise one official campaign until an absolute match deadline."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from importlib.util import find_spec
from tempfile import TemporaryDirectory

from mcagent.cardhit import card_hit

from .client import ApiError, Client, Config, RequestDeadlineExceeded, request_deadline
from .match_handoff import READY, REASONS, REQUEST, checkpoint_loadable, read_record, wall_stamp, write_record
from .preflight import (
    CAMPUS_DIRECT_HOSTS, OFFICIAL_HOSTS, OFFICIAL_LLM_BASE, PLACEHOLDER_PASSES, PLACEHOLDER_USERS,
    TEST_KEY_PREFIX, load_env,
)

PACKAGE = Path(__file__).resolve().parent
DEFAULT_ENV = PACKAGE / '.env.match'
DEFAULT_ROOT = PACKAGE / 'logs' / 'match'
MATCH_SECONDS = 28_800
HEARTBEAT_TIMEOUT = 180
TRIAL_SECONDS = 180
TRIAL_HEARTBEAT_TIMEOUT = 90
STOP_GRACE = 10
RECONNECT_DELAY = 31
FAST_EXIT_WINDOW = 120
FAST_EXIT_LIMIT = 5
CHECKPOINT_INTERVAL = 5


def bot_loop_args(env_file: Path | str, run_dir: Path | str, checkpoint: Path | str, remaining: float) -> list[str]:
    """守护起 bot 用的 `mcagent.loop` 参数；preflight 用同一份参数比对比赛与挂机的门禁，别在别处另抄一份。"""
    return ['--mode', 'campaign', '--live', '--llm',
            '--env-file', str(env_file), '--run-dir', str(run_dir), '--match-supervised',
            '--checkpoint', str(checkpoint), '--max-seconds', str(remaining),
            '--match-seconds', str(MATCH_SECONDS), '--match-elapsed', str(max(0.0, MATCH_SECONDS - remaining))]


LIMITS = {'LLM_MAX_CONCURRENCY': '2', 'LLM_TOKEN_BUDGET': '7500000'}


def load_match_env(path: Path) -> dict[str, str]:
    match = load_env(str(path))
    base = match.get('MC_API_BASE', '').rstrip('/')
    if base not in {f'https://{host}/api/v1' for host in OFFICIAL_HOSTS}:
        raise ValueError('比赛配置 MC_API_BASE 必须是官方 HTTPS 入口')
    if (match.get('MC_USER', '') in PLACEHOLDER_USERS or match.get('MC_PASS', '') in PLACEHOLDER_PASSES):
        raise ValueError('比赛配置缺少正式 MC_USER / MC_PASS')
    key = match.get('LLM_KEY', '')
    if not key or key.startswith(TEST_KEY_PREFIX):
        raise ValueError('比赛配置缺少正式 AIA LLM_KEY')
    if (match.get('LLM_BASE') or OFFICIAL_LLM_BASE).rstrip('/') != OFFICIAL_LLM_BASE:
        raise ValueError('比赛配置 LLM_BASE 必须是官方 AIA 入口')
    # Do not inherit development credentials or endpoint settings. Other environment
    # variables (PATH, card hits, etc.) are still needed by the subprocess.
    env = {k: v for k, v in os.environ.items() if not k.startswith(('MC_', 'LLM_'))}
    env.update(match)
    env.update(LIMITS, MC_API_BASE=base, MCAGENT_TRAIN_ON_OFFICIAL='0',
               LLM_PROFILE='official', LLM_BASE=OFFICIAL_LLM_BASE, LLM_MODEL='default')
    if any(base == f'https://{host}/api/v1' for host in CAMPUS_DIRECT_HOSTS):
        env['MC_PROXY'] = ''
    env['MC_TOKEN_FILE'] = str(Path(match.get('MC_TOKEN_FILE') or PACKAGE / '.token.json').resolve())
    return env


def _staged_version(root: Path, active: Path) -> Path | None:
    """Claim a published release before asking the running bot to go offline."""
    staged = root / 'staged'
    if staged.is_symlink() or not (staged / 'tests_ok').is_file():
        return None
    if not all((staged / 'code' / entry).is_file()
               for entry in ('mcagent/__init__.py', 'mcagent/loop/__main__.py')):
        return None
    try:
        version = (staged / 'VERSION').read_text(encoding='utf-8').strip()
    except (OSError, UnicodeError):
        return None
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,127}', version):
        return None
    try:
        if (active.parent / 'VERSION').read_text(encoding='utf-8').strip() == version:
            return None
    except (OSError, UnicodeError):
        pass
    archive = root / 'versions' / version
    if archive.exists():
        return None  # A release, including a rejected one, is only offered once.
    # skills.combat resolves this runtime data relative to code's parent.
    criteria = Path('docs/99-原始记录/criteria-1.21.11.json')
    target = staged / criteria
    if not target.is_file():
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix('.tmp')
        shutil.copyfile(active.parent / criteria, tmp)
        tmp.replace(target)
    archive.parent.mkdir(exist_ok=True)
    staged.rename(archive)
    return archive / 'code'


class MatchMemo:
    def __init__(self, path: Path):
        self.path = path
        self.good = path.with_name(path.name + '.good')
        self._observed = None

    def observe(self, *, verify: bool = False) -> bool:
        """Keep the last loadable snapshot, independent of the child's atomic writer."""
        try:
            source = self.path.open('rb')
        except (FileNotFoundError, IsADirectoryError, PermissionError):
            return False
        with source:
            st = os.fstat(source.fileno())
            stamp = (st.st_ino, st.st_mtime_ns, st.st_size)
            if self._observed is not None and self._observed[0] == stamp:
                return checkpoint_loadable(self.path) if verify else self._observed[1]
            with TemporaryDirectory(dir=self.path.parent) as tmp:
                snapshot = Path(tmp) / self.path.name
                with snapshot.open('wb') as out:
                    shutil.copyfileobj(source, out)
                valid = checkpoint_loadable(snapshot)
                if valid:
                    snapshot.replace(self.good)
                self._observed = stamp, valid
        return valid

    def prepare(self) -> None:
        if self.observe(verify=True):
            return
        bad = self.path.with_name(f'{self.path.name}.bad-{time.time_ns()}')
        try:
            self.path.replace(bad)
        except FileNotFoundError:
            pass
        else:
            card_hit('C-1318', '隔离整份不可读的比赛检查点')
            print(f'[match] 检查点不可读，原文件保留为 {bad.name}', flush=True)
        if self.good.is_file() and checkpoint_loadable(self.good):
            # Keep the known good copy independent of any future damage to the primary.
            with TemporaryDirectory(dir=self.path.parent) as tmp:
                snapshot = Path(tmp) / self.path.name
                shutil.copyfile(self.good, snapshot)
                snapshot.replace(self.path)
            card_hit('C-1318', '用上一份可载入的比赛检查点恢复记忆')
            print('[match] 已恢复上一份可读检查点', flush=True)


def _disconnect_with_cached_token(env: dict[str, str]) -> None:
    """Close the match session after reaping the child; never log in for cleanup."""
    cfg = Config(env['MC_API_BASE'], env['MC_USER'], '', proxy=env.get('MC_PROXY') or None,
                 token_file=env['MC_TOKEN_FILE'], max_rps=100_000, block_cache_ttl_s=0)
    client = Client(cfg, log=lambda _: None)
    if not client.token:
        print('[match] 无有效缓存会话，无法确认已下线', flush=True)
        return
    try:
        with request_deadline(time.monotonic() + STOP_GRACE):
            result = client.disconnect()
    except ApiError as exc:
        if exc.code != 'not_connected':
            print('[match] /disconnect 未获确认', flush=True)
    except RequestDeadlineExceeded:
        print('[match] /disconnect 超时，未确认已下线', flush=True)
    except (AttributeError, TypeError):
        # Non-object upstream response: do not let its contents escape into a traceback.
        print('[match] /disconnect 未获确认', flush=True)
    else:
        if not isinstance(result, dict) or result.get('ok') is not True:
            print('[match] /disconnect 未获确认', flush=True)
            return
        card_hit('C-1318', '比赛守护用原会话确认下线，不重新登录')


def _run_number(root: Path) -> int:
    if not root.exists():
        return 1
    return 1 + max((int(p.name[4:]) for p in root.glob('run-*') if p.name[4:].isascii() and p.name[4:].isdigit()),
                   default=0)


class MatchRunner:
    def __init__(self, root: Path, ends_at: float, env_file: Path, *, spawn=subprocess.Popen,
                 wall=time.time, clock=time.monotonic, sleep=time.sleep):
        self.root = root
        self.ends_at = ends_at
        self.env_file = env_file
        self.memo = MatchMemo(root / 'memo.json')
        self.usage_file = root / 'llm-tokens'
        self.spawn, self.wall, self.clock, self.sleep = spawn, wall, clock, sleep
        self.stopping = False
        self._pending: Path | None = None
        self._requested_at = 0.0
        self._handoff_log: dict | None = None

    def command(self, run_dir: Path, remaining: float) -> list[str]:
        return [sys.executable, '-m', 'mcagent.loop', *bot_loop_args(self.env_file, run_dir, self.memo.path, remaining)]

    def _remaining(self) -> float:
        return 0.0 if self.stopping else self.ends_at - self.wall()

    def _offer_handoff(self, run_dir: Path, active: Path) -> bool:
        try:
            if self._pending is None:
                self._pending = _staged_version(self.root, active)
                self._requested_at = self.wall()
            if self._pending is None:
                return False
            write_record(run_dir / REQUEST, {'version': self._pending.parent.name, 'requested_at': self._requested_at})
        except OSError:
            return False  # A staging/publish error must not interrupt a running match.
        card_hit('C-1331', '已归档通过单测的待换版本，通知运行中的 bot')
        return True

    def _handoff_receipt(self, run_dir: Path) -> dict | None:
        if self._pending is None:
            return None
        request, ready = read_record(run_dir / REQUEST), read_record(run_dir / READY)
        disconnected_at, requested_at = ready.get('disconnected_at'), request.get('requested_at')
        reason = ready.get('reason')
        if (ready.get('version') == request.get('version') == self._pending.parent.name
                and isinstance(reason, str) and reason in REASONS
                and wall_stamp(requested_at) and wall_stamp(disconnected_at)
                and max(requested_at, disconnected_at) <= self.wall()):
            return ready
        return None

    def _record_handoff(self, heartbeat: Path | None = None, *, final: bool = False) -> None:
        entry = self._handoff_log
        if entry is None:
            return
        online_at = read_record(heartbeat).get('online_at') if heartbeat is not None else None
        if wall_stamp(online_at) and entry['launched_at'] <= online_at <= self.wall():
            entry['offline_seconds'] = round(online_at - entry['disconnected_at'], 3)
        elif not final:
            return
        entry['time'] = self.wall()
        try:
            with (self.root / 'handoffs.jsonl').open('a', encoding='utf-8') as f:
                f.write(json.dumps(entry) + '\n')
        except OSError:
            print('[match] 无法写入交接日志', flush=True)
        finally:
            self._handoff_log = None

    def _watch(self, child: subprocess.Popen, run_dir: Path, started: float, active: Path,
               *, trial: bool) -> tuple[str, int | None]:
        heartbeat = run_dir / 'heartbeat.json'
        offered = False
        last_beat = started
        last_stamp = None
        checkpoint_at = started + CHECKPOINT_INTERVAL
        while (remaining := self._remaining()) > 0:
            if (code := child.poll()) is not None:
                return 'exited', code
            now = self.clock()
            try:
                stamp = heartbeat.stat().st_mtime_ns
            except FileNotFoundError:
                pass  # A new child gets a full heartbeat interval to finish startup.
            else:
                if stamp != last_stamp:
                    # Measure from the write, not from this poll (which may have been delayed).
                    age = max(0.0, self.wall() - stamp / 1e9)
                    last_stamp, last_beat = stamp, max(started, now - age)
                    self._record_handoff(heartbeat)
            # Keep probation until a live beat at/after the three-minute mark.
            trial = trial and last_beat - started < TRIAL_SECONDS
            if trial and now - last_beat >= TRIAL_HEARTBEAT_TIMEOUT:
                return 'trial_heartbeat_stale', None
            if now - last_beat >= HEARTBEAT_TIMEOUT:
                return 'heartbeat_stale', None
            if now >= checkpoint_at:
                self.memo.observe()
                checkpoint_at = now + CHECKPOINT_INTERVAL
            if not trial and not offered:
                offered = self._offer_handoff(run_dir, active)
            self.sleep(min(1.0, remaining))
        return 'finished', None

    @staticmethod
    def _stop(child: subprocess.Popen) -> int:
        if child.poll() is None:
            child.send_signal(signal.SIGINT)
            try:
                return child.wait(timeout=STOP_GRACE)
            except subprocess.TimeoutExpired:
                child.kill()
                card_hit('C-1318', 'SIGINT 等待十秒未退出，强制终止子进程')
        return child.wait()

    def _incident(self, run_dir: Path, reason: str, code: int | None) -> None:
        with (self.root / 'incidents.jsonl').open('a', encoding='utf-8') as f:
            f.write(json.dumps({'time': self.wall(), 'run': run_dir.name, 'reason': reason, 'returncode': code}) + '\n')
        print(f'[match] {run_dir.name} 事故: {reason} (退出码: {code})', flush=True)

    def _wait_until(self, restart_at: float) -> None:
        while (wait := min(1.0, self._remaining(), restart_at - self.clock())) > 0:
            self.sleep(wait)

    def run(self, env: dict[str, str]) -> None:
        child_env = dict(env, LLM_TOKEN_USAGE_FILE=str(self.usage_file))
        child = None
        has_spawned = False
        fast_exits = 0
        number = _run_number(self.root)
        active = PACKAGE.parent
        fallback = None
        known_offline = False
        try:
            while self._remaining() > 0:
                self.memo.prepare()
                if (remaining := self._remaining()) <= 0:
                    break
                run_dir = self.root / f'run-{number:04d}'
                run_dir.mkdir()
                if (remaining := self._remaining()) <= 0:
                    break
                number += 1
                started = self.clock()
                print(f'[match] 启动 {run_dir.name}，距结束 {remaining:.0f}s', flush=True)
                if self._handoff_log is not None:
                    launched_at = self.wall()
                    self._handoff_log.update(
                        launched_at=launched_at,
                        offline_until_launch_seconds=round(launched_at - self._handoff_log['disconnected_at'], 3),
                    )
                    card_hit('C-1331', '交接冷却已满 31 秒，从归档的待换目录启动')
                try:
                    # Child output may contain arbitrary API error text. The operator
                    # gets structured incidents here and the loop's own run records.
                    child = self.spawn(self.command(run_dir, remaining), cwd=active,
                                       env=dict(child_env, PYTHONPATH=str(active)), start_new_session=True,
                                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                except OSError:
                    reason, code = 'spawn_failed', None
                else:
                    has_spawned = True
                    known_offline = False
                    reason, code = self._watch(child, run_dir, started, active, trial=fallback is not None)
                    self._record_handoff(run_dir / 'heartbeat.json', final=True)
                    if reason == 'finished':
                        card_hit('C-1318', '比赛截止或守护收到停止请求，结束子进程且不重启')
                        break
                    if reason == 'exited' and code == 0 and (ready := self._handoff_receipt(run_dir)):
                        self._stop(child)
                        child = None
                        known_offline = True
                        fallback, active, self._pending = active, self._pending, None
                        fast_exits = 0
                        self._handoff_log = {
                            'disconnected_at': ready['disconnected_at'], 'version': ready['version'],
                            'reason': ready['reason'],
                            'launched_at': None, 'offline_until_launch_seconds': None, 'offline_seconds': None,
                        }
                        # Only the remaining part of the cooldown is owed after reaping.
                        wait = max(0.0, ready['disconnected_at'] + RECONNECT_DELAY - self.wall())
                        self._wait_until(self.clock() + wait)
                        continue
                self._record_handoff(final=True)
                if fallback is not None and (reason == 'trial_heartbeat_stale' or self.clock() - started < TRIAL_SECONDS):
                    active = fallback
                    card_hit('C-1331', '试运行退出或心跳停止，回退到前一版本')
                    print(f'[match] 试运行失败，回退到上一版本（{reason}）', flush=True)
                fallback = None
                self._incident(run_dir, reason, code)
                card_hit('C-1318', f'比赛守护处理事故：{reason}')
                fast_exits = fast_exits + 1 if self.clock() - started < FAST_EXIT_WINDOW else 0
                if child is not None:
                    self._stop(child)
                    child = None
                delay = RECONNECT_DELAY
                if fast_exits >= FAST_EXIT_LIMIT:
                    delay = FAST_EXIT_WINDOW
                    card_hit('C-1318', '连续快速退出，重启间隔延长至两分钟')
                    print(f'!!! 比赛进程连续 {fast_exits} 次快速退出 — {delay}s 后继续重试 !!!', flush=True)
                # Start the interval after the old process is reaped, including SIGKILL.
                self._wait_until(self.clock() + delay)
        finally:
            if child is not None:
                self._stop(child)
            self._record_handoff(final=True)
            if has_spawned and not known_offline:
                # Process status doesn't confirm server-side disconnect. Own it here
                # so cleanup also works after a crash, SIGKILL or deadline in backoff.
                _disconnect_with_cached_token(env)
        print('[match] 比赛守护已停止', flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ends-at', required=True, help='比赛结束时刻，ISO 8601（必须带时区）')
    parser.add_argument('--run-root', type=Path, default=DEFAULT_ROOT, help='本场日志及共享检查点目录')
    parser.add_argument('--env-file', type=Path, default=DEFAULT_ENV, help='比赛配置文件（默认 mcagent/.env.match）')
    parser.add_argument('--live', action='store_true', help='确认已获登录授权并在 docs/05 占位')
    parser.add_argument('--dry', action='store_true', help='只打印计划命令，不读凭据、不启动')
    args = parser.parse_args(argv)
    try:
        stamp = args.ends_at
        end = datetime.fromisoformat(stamp[:-1] + '+00:00' if stamp.endswith('Z') else stamp)
        if end.utcoffset() is None:
            raise ValueError
        ends_at = end.timestamp()
    except (ValueError, OverflowError, OSError):
        parser.error('--ends-at 必须是带时区的 ISO 8601 时刻')
    runner = MatchRunner(args.run_root.resolve(), ends_at, args.env_file.resolve())
    if (remaining := runner._remaining()) <= 0:
        parser.error('比赛结束时刻必须在将来')
    if args.dry:
        run_dir = runner.root / f'run-{_run_number(runner.root):04d}'
        assignments = [*(f'{k}={v}' for k, v in LIMITS.items()), f'LLM_TOKEN_USAGE_FILE={runner.usage_file}']
        print(shlex.join([*assignments, *runner.command(run_dir, remaining)]))
        return 0
    if not args.live:
        parser.error('先在 docs/05 占位并加 --live，才允许登录正式账号')
    if find_spec('mcagent.loop.heartbeat') is None:
        parser.error('正式比赛需先部署 C-1317 主循环心跳（heartbeat.json）')
    try:
        env = load_match_env(runner.env_file)
    except (OSError, UnicodeError):
        parser.error('无法读取比赛配置文件')
    except ValueError as exc:
        parser.error(str(exc))

    def stop(_sig, _frame):
        runner.stopping = True

    try:
        runner.root.mkdir(parents=True, exist_ok=True)
        with (runner.root / '.lock').open('a', encoding='utf-8') as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                parser.error('本场目录已有比赛守护进程')
            previous = {sig: signal.signal(sig, stop) for sig in (signal.SIGINT, signal.SIGTERM)}
            try:
                runner.run(env)
            finally:
                for sig, handler in previous.items():
                    signal.signal(sig, handler)
    except (OSError, ValueError):
        print('[match] 无法使用比赛运行目录或启动配置，守护已停止', file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
