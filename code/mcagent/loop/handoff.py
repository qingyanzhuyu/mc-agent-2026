"""Bot side of a supervised match handoff; never dispatch a skill for it."""
from __future__ import annotations

import time
from pathlib import Path
from typing import TYPE_CHECKING

from ..cardhit import card_hit
from ..client import FATAL, ApiError, RequestDeadlineExceeded, request_deadline
from ..match_handoff import HANDOFF_TIMEOUT, READY, REQUEST, checkpoint_loadable, read_record, wall_stamp, write_record

if TYPE_CHECKING:
    from ..runtime import SafetyMonitor
    from .engine import MainLoop


class HandoffComplete(Exception):
    """Unwind without another action, checkpoint write or reconnect."""


def handoff_request(loop: MainLoop) -> dict:
    run_dir = loop.config.match_run_dir
    if run_dir is not None:
        request = read_record(run_dir / REQUEST)
        version = request.get('version')
        if isinstance(version, str) and version and wall_stamp(request.get('requested_at')):
            return request
    return {}


def checkpoint_for_handoff(loop: MainLoop) -> bool:
    path = loop.config.checkpoint_path
    if path and loop._save_checkpoint_if_configured() and checkpoint_loadable(Path(path)):
        return True
    loop.log('[loop] 交接取消：无法保存并读回本次检查点')
    return False


def complete_handoff(loop: MainLoop, request: dict, reason: str, disconnected_at: float) -> None:
    try:
        write_record(loop.config.match_run_dir / READY, {
            'version': request['version'], 'reason': reason, 'disconnected_at': disconnected_at,
        })
    except OSError:
        loop.log('[loop] 未能写入交接回执，交回常规会话恢复')
        return
    card_hit('C-1331', f'检查点已验证，下线并交接：{reason}')
    raise HandoffComplete


def _safe_to_disconnect(loop: MainLoop) -> bool:
    # The monitor frame may predate the last action or incoming hostile.
    try:
        st = loop.client.status(timeout=1.5)
    except ApiError as exc:
        if exc.kind == FATAL:
            raise
        return False
    if (not st.get('ready') or st.get('busy') or st.get('held_controls') or st.get('on_ground') is not True
            or any(st.get(flag) for flag in ('in_water', 'in_lava', 'submerged', 'on_fire', 'in_vehicle'))):
        return False
    loop.state.set_status(st)
    if loop._is_dead_now() or loop.state.get_in_wall() is not None or loop.state.has_contact_fire(st):
        return False
    hostile = st.get('nearest_hostile')
    if hostile is None or loop.state.is_in_sealed_shelter():
        return True
    dist = hostile.get('dist') if isinstance(hostile, dict) else None
    return wall_stamp(dist) and dist > 16


def handoff_between_skills(loop: MainLoop, monitor: SafetyMonitor | None, *, timeout_only: bool = False) -> None:
    request = handoff_request(loop)
    if not request:
        return
    timed_out = time.time() - request['requested_at'] >= HANDOFF_TIMEOUT
    if timeout_only and not timed_out:
        return
    if _safe_to_disconnect(loop):
        reason = 'safe'
    elif timed_out:
        reason = 'timeout'
    else:
        return
    if not checkpoint_for_handoff(loop):
        return
    if monitor is not None:
        monitor.close()
    try:
        # Connection management uses the same confirmation as mob-clear relog.
        try:
            with request_deadline(loop._clock() + 5.0, loop._clock):
                loop.client.disconnect()
        except ApiError as exc:
            if exc.code != 'not_connected':
                raise
        if loop._confirm_relog_disconnect():
            loop.client._last_disconnect_mono = loop._clock()
            complete_handoff(loop, request, reason, time.time())
    except ApiError as exc:
        if exc.kind == FATAL:
            raise
    except RequestDeadlineExceeded:
        pass
    if monitor is not None:
        monitor.start()
    loop.log('[loop] 交接未完成，继续常规会话处理')
