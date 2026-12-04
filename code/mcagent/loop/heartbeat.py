"""Publish main-loop progress and diagnose a stalled loop before exiting."""
from __future__ import annotations

import faulthandler
import os
from pathlib import Path
from threading import Event, Lock, Thread
from time import monotonic
from typing import BinaryIO

from ..cardhit import card_hit
from ..match_handoff import write_record


class LoopHeartbeat:
    """One active instance per process owns the faulthandler timer."""

    def __init__(self, run_dir: Path, *, timeout_s: float = 180, dump_interval_s: float = 300):
        self.path = run_dir / 'heartbeat.json'
        self._incidents = run_dir / 'incidents'
        self._timeout_s = timeout_s
        self._dump_interval_s = dump_interval_s
        self._lock = Lock()
        self._stop = Event()
        self._deadline = 0.0
        self._thread: Thread | None = None
        self._dump_file: BinaryIO | None = None
        self.online_at: float | None = None

    def start(self) -> None:
        with self._lock:
            if self._thread is not None or self._stop.is_set():
                return
            self._incidents.mkdir(parents=True, exist_ok=True)
            dump_file = (self._incidents / 'heartbeat-periodic.log').open('ab', buffering=0)
            try:
                faulthandler.dump_traceback_later(self._dump_interval_s, repeat=True, file=dump_file)
                self._deadline = monotonic() + self._timeout_s
                thread = Thread(target=self._watch, name='mcagent-loop-watchdog', daemon=True)
                thread.start()
            except BaseException:
                self._stop.set()
                faulthandler.cancel_dump_traceback_later()
                dump_file.close()
                raise
            self._dump_file = dump_file
            self._thread = thread

    def close(self) -> None:
        with self._lock:
            self._stop.set()
            thread = self._thread
        # Don't hold the lock while joining. If the watchdog already committed
        # to an exit, let it finish the incident rather than racing shutdown.
        if thread is not None:
            thread.join()
        with self._lock:
            if self._dump_file is not None:
                faulthandler.cancel_dump_traceback_later()
                self._dump_file.close()
                self._dump_file = None

    def tick(
        self, now: float, wall: float, skill: str | None, *,
        ready: bool, force: bool = False, last_action_at: float | None = None,
        score: int | float | None = None,
    ) -> None:
        # Keep the former throttling arguments for callers; every tick publishes.
        # The in-process deadline uses the watchdog's clock, not the loop's
        # injectable clock, and is refreshed before touching the filesystem.
        with self._lock:
            self._deadline = monotonic() + self._timeout_s
        if ready and self.online_at is None:
            self.online_at = wall
        write_record(self.path, {
            'time': wall, 'wall': wall, 'skill': skill, 'online_at': self.online_at,
            'last_action_at': last_action_at, 'score': score,
        })

    def _watch(self) -> None:
        while True:
            with self._lock:
                if self._stop.is_set():
                    return
                remaining = self._deadline - monotonic()
                if remaining <= 0:
                    break
            # A tick can only move the deadline later; recheck on this wake.
            if self._stop.wait(remaining):
                return
        try:
            with (self._incidents / 'heartbeat-stale.log').open('wb', buffering=0) as incident:
                faulthandler.dump_traceback(file=incident, all_threads=True)
        except OSError:
            pass  # A storage failure must not keep the stalled bot alive.
        finally:
            try:
                card_hit('C-1342', '主循环心跳超时，转储线程栈后强制退出')
            finally:
                os._exit(3)
