"""Window observation, single-operation helpers and explicit batch reconciliation."""

from __future__ import annotations

from collections.abc import Callable, Generator, Sequence
from time import sleep

from mcagent.cardhit import card_hit

from ..client import ApiError
from ..runtime import Executor, Replan, State
from .base import failure, rec
from .items import bare

WindowVerifier = Callable[[dict, dict, State], bool]
PendingVerifier = Callable[[tuple[dict, ...], dict, State], bool]

_STORAGE_WINDOWS = frozenset({
    "generic_9x3", "generic_9x6", "generic_3x3", "hopper", "shulker_box",
    "chest", "trapped_chest", "barrel", "ender_chest", "dispenser", "dropper",
    "large_chest", "double_chest",
})


def is_storage_window(view: dict, expected_block: str | None = None) -> bool:
    """§4.9：箱子/木桶/陷阱箱等容器 window 为 generic_9x3 或容器方块名，target 为方块名，分区为 container。"""
    sections = view.get("sections") or {}
    if not isinstance(sections.get("container"), list):
        return False
    win = bare(view.get("window"))
    expected = bare(expected_block) if expected_block else ""
    is_known_storage = win in _STORAGE_WINDOWS or win.endswith("_shulker_box")
    if not win or (not is_known_storage and (not expected or win != expected)):
        return False
    target = view.get("target")
    if expected and isinstance(target, str) and bare(target) != expected:
        return False
    return True


def _receipt_inventory_full(receipt: dict) -> bool:
    if receipt.get("inventory_full") is True:
        return True
    done = receipt.get("done")
    return isinstance(done, list) and any(
        isinstance(step, dict) and step.get("inventory_full") is True for step in done
    )


def _step_matches_op(step: object, req_op: dict) -> bool:
    if step == req_op:
        return True
    if not isinstance(step, dict) or step.get("op") != req_op.get("op"):
        return False
    kind = req_op.get("op")
    if kind == "put":
        placed = bare(step.get("put") or step.get("item"))
        return (placed == bare(req_op.get("item"))
                and step.get("to") == req_op.get("to")
                and (req_op.get("count") is None or step.get("count") == req_op.get("count")))
    if kind == "take":
        if step.get("from") != req_op.get("from"):
            return False
        wanted = req_op.get("item")
        if wanted is None:
            return True
        took = step.get("took")
        if isinstance(took, dict):
            return bare(wanted) in {bare(k) for k in took}
        return bare(step.get("item")) == bare(wanted)
    if kind == "select":
        return step.get("option") == req_op.get("option")
    if kind == "text":
        return step.get("value") == req_op.get("value")
    return False


def window_section(view: dict, section: str) -> list[dict]:
    return (view.get("sections") or {}).get(section) or []


def window_amount(view: dict, section: str, item: str, *, slot: int | None = None) -> int:
    return sum(int(entry.get("count", 0)) for entry in window_section(view, section)
               if bare(entry.get("name")) == bare(item)
               and (slot is None or type(entry.get("slot")) is int and entry["slot"] == slot))


def window_view(ex: Executor, target: dict, *, retries: int | None = None) -> Generator[dict, None, dict]:
    view = ex.window_view(target) if retries is None else ex.window_view(target, retries=retries)
    yield rec("window_view", view, target=target)
    if not isinstance(view.get("sections"), dict):
        raise Replan("窗口观察未提供 sections，无法确认槽位")
    return view


def _completed_prefix(extra: dict, ops: tuple[dict, ...]) -> int | None:
    """Only accept a consistent count and an identified first failed operation."""
    done, failed = extra.get("done"), extra.get("failed_op")
    if isinstance(done, list):
        if len(done) > len(ops) or not all(
            _step_matches_op(step, req_op) for step, req_op in zip(done, ops)
        ):
            return None
        done = len(done)
    if type(done) is not int or not 0 <= done < len(ops):
        return None
    if type(failed) is int and failed == done or isinstance(failed, dict) and failed == ops[done]:
        return done
    return None


def apply_window_ops(
    ex: Executor, state: State, target: dict, ops: Sequence[dict], *,
    verify_pending: PendingVerifier | None = None,
) -> Generator[dict, None, dict]:
    """Apply a batch. Resume a known suffix only if its preconditions and effects can be verified."""
    result: dict = {}
    pending = tuple(ops)
    while pending:
        try:
            result = ex.window_act(target, list(pending))
        except Replan as err:
            cause = err.__cause__
            if not isinstance(cause, ApiError) or str(err) != str(cause):
                # A safety preemption or ambiguous transport error wins over reconciliation.
                raise
            if "done" not in cause.extra or "failed_op" not in cause.extra:
                raise
            completed = _completed_prefix(cause.extra, pending)
            if (completed == 0 and len(pending) == 1 and cause.code == "no_output"
                    and pending[0].get("op") == "take" and pending[0].get("from") == "output"):
                # Nothing committed; the caller can check whether its batch is now empty.
                raise
            yield rec("window_act", target=target, error_code=cause.code, error=cause.extra)
            view = yield from window_view(ex, target)
            state.refresh_inventory(ex.client)
            if completed is None or completed == 0 or verify_pending is None:
                raise
            pending = pending[completed:]
            if not verify_pending(pending, view, state):
                raise
        else:
            yield rec("window_act", result, target=target)
            return result
    return result


def _positive_count(count: int) -> None:
    if type(count) is not int or count < 1:
        raise Replan("窗口物品数量必须是正整数")


def put_window_item(
    ex: Executor, state: State, target: dict, item: str, count: int, to: str, *,
    slot: int | None = None, verify: WindowVerifier | None = None, view: dict | None = None,
    allow_partial: bool = False, potion: str | None = None,
) -> Generator[dict, None, dict]:
    """Put and verify items; opting into partial transfer adds the confirmed count to the result."""
    _positive_count(count)
    item = bare(item)
    before = view if view is not None else (yield from window_view(ex, target))
    op = {"op": "put", "item": item, "count": count, "to": to}
    if slot is not None:
        op["slot"] = slot
    if potion is not None:
        op["potion"] = potion
    receipt, actual = yield from _put_with_count(ex, state, target, op, allow_partial=allow_partial)
    view = yield from window_view(ex, target)
    # A custom verifier can replace the full-put check, but not proof of partial storage.
    confirmed = (verify is not None and actual == count) or (
        window_amount(view, to, item, slot=slot) >= window_amount(before, to, item, slot=slot) + actual
    )
    if not confirmed or (verify is not None and not verify(before, view, state)):
        raise Replan(f"投放 {item} 后窗口 {to} 未确认，请核对槽位")
    if actual < count:
        card_hit("C-568", "部分投放的背包扣除和窗口增量均已确认")
    if allow_partial:
        return {"receipt": receipt, "view": view, "count": actual}
    return {"receipt": receipt, "view": view}


def select_window_option(
    ex: Executor, state: State, target: dict, option: int, *, times: int = 1,
    verify: WindowVerifier,
) -> Generator[dict, None, dict]:
    _positive_count(times)
    before = yield from window_view(ex, target)
    receipt = yield from apply_window_ops(ex, state, target, [
        {"op": "select", "option": option, "times": times},
    ])
    view = yield from window_view(ex, target)
    state.refresh_inventory(ex.client)
    if not verify(before, view, state):
        raise Replan(f"窗口 select {option} 后未确认预期结果")
    return {"receipt": receipt, "view": view}


def _reported_put_count(receipt: dict, op: dict) -> int | None:
    """Read the count only from a matching single-op success (§4.9)."""
    if (receipt.get("ok") is False or "failed_op" in receipt
            or receipt.get("interrupted_by") or receipt.get("dimension_changed")):
        return None
    done = receipt.get("done")
    if (isinstance(done, list) and len(done) == 1 and isinstance(step := done[0], dict)
            and step.get("op") == "put" and step.get("to") == op["to"]
            and bare(step.get("put") or step.get("item")) == op["item"]
            and type(reported := step.get("count")) is int and 0 <= reported <= op["count"]):
        return reported
    return None


def _put(ex: Executor, state: State, target: dict, op: dict) -> Generator[dict, None, dict]:
    receipt, _ = yield from _put_with_count(ex, state, target, op, allow_partial=False)
    return receipt


def _put_with_count(
    ex: Executor, state: State, target: dict, op: dict, *, allow_partial: bool,
) -> Generator[dict, None, tuple[dict, int]]:
    item, count = op["item"], op["count"]
    state.refresh_inventory(ex.client)
    before = state.count(item)
    if before < count:
        raise Replan(f"窗口投放需 {count} 个 {item}，背包只有 {before} 个")
    receipt = yield from apply_window_ops(ex, state, target, [op])
    state.refresh_inventory(ex.client)
    deducted = before - state.count(item)
    actual = count
    if allow_partial and (reported := _reported_put_count(receipt, op)) is not None:
        actual = reported
        window = receipt.get("window")
        if actual == count and 0 < deducted < actual and (
            isinstance(window, dict) and isinstance(window.get("sections"), dict)
        ):
            # The gateway can echo the request count even when the destination fills early.
            # put_window_item still verifies this smaller amount in the target section.
            actual = deducted
            card_hit("C-1277", "投放回执虚报全量，按实际扣包数校准待核对的部分存入")
    if actual == 0 or deducted < actual:
        raise Replan(f"窗口投放后背包未确认扣除 {actual or count} 个 {item}")
    return receipt, actual


def _committed_furnace_output(receipt: dict, item: str, count: int) -> bool:
    if receipt.get("interrupted_by") or receipt.get("dimension_changed") or receipt.get("failed_op") is not None:
        return False
    view = receipt["window"] if isinstance(receipt.get("window"), dict) else receipt
    if bare(view.get("window")) not in ("furnace", "blast_furnace", "smoker"):
        return False
    sections = view.get("sections")
    if not isinstance(sections, dict) or sections.get("output") != []:
        return False
    # §4.9 output is taken as a whole stack. The local bridge returns only the resulting view.
    if "done" not in receipt:
        return view is receipt
    done = receipt["done"]
    if not isinstance(done, list) or len(done) != 1 or not isinstance(step := done[0], dict):
        return False
    took = step.get("took")
    if step.get("op") != "take" or step.get("from") != "output" or not isinstance(took, dict) or len(took) != 1:
        return False
    (name, amount), = took.items()
    return bare(name) == item and type(amount) is int and amount >= count


def _output_take_scope(ex: Executor, state: State) -> tuple | None:
    status = state.st
    if status.get("alive") is False or status.get("ready") is False:
        return None
    # The existing runtime session counter also observes disconnects with an unchanged token.
    return (state.world_scope(), state.connection_epoch, getattr(ex.client, "token", None), ex._preempt_epoch)


def _take(
    ex: Executor, state: State, target: dict, section: str, item: str, count: int, *,
    failure_message: str | None = None, allow_partial_on_full: bool = False,
) -> Generator[dict, None, tuple[dict, int, bool]]:
    state.refresh_inventory(ex.client)
    before = state.count(item)
    scope = _output_take_scope(ex, state) if section == "output" else None
    try:
        receipt = yield from apply_window_ops(ex, state, target, [
            {"op": "take", "from": section, "item": item, "count": count},
        ])
    except Replan as exc:
        code, _ = failure(exc)
        if code == "inventory_full":
            state.refresh_inventory(ex.client)
            raise Replan(
                f"背包已满（inventory_full），无法从窗口 {section} 取出 {item}；物品留在原槽位，请先腾出空位"
            ) from exc
        raise
    state.refresh_inventory(ex.client)
    gained = state.count(item) - before
    inv_full = _receipt_inventory_full(receipt)
    if gained >= count:
        return receipt, gained, inv_full
    if allow_partial_on_full and gained > 0 and inv_full:
        return receipt, gained, True
    if (scope is not None and not inv_full and _committed_furnace_output(receipt, item, count)
            and _output_take_scope(ex, state) == scope):
        for attempt, delay in enumerate((0.15, 0.25, 0.5, 0.8), start=1):
            sleep(delay)
            if _output_take_scope(ex, state) != scope:
                break
            state.invalidate_inventory()
            state.refresh_inventory(ex.client)
            if _output_take_scope(ex, state) != scope:
                break
            gained = state.count(item) - before
            if gained >= count:
                # Fence a late positive against a transition not yet seen by the observer.
                state.refresh_status(ex.client, max_age_s=0)
                if _output_take_scope(ex, state) == scope:
                    if attempt > 2:
                        card_hit("C-1051", "熔炉取物在延长的补读窗口内确认入包")
                    card_hit("C-238", "熔炉取物后补读背包确认迟到产物，未重发取物")
                    return receipt, gained, False
                break
    raise Replan(failure_message or f"窗口取出后背包未确认收到 {count} 个 {item}")


def take_container_item(
    ex: Executor, state: State, target: dict, section: str, item: str, count: int, *,
    view: dict | None = None, view_retries: int | None = None,
) -> Generator[dict, None, dict]:
    _positive_count(count)
    item = bare(item)
    if view is None:
        view = yield from window_view(ex, target, retries=view_retries)
    if window_amount(view, section, item) < count:
        raise Replan(f"窗口 {section} 未观察到足够的 {item}，需 {count} 个")
    # §4.9：output 成品区只能整组取，放不下整组报 inventory_full；普通槽位可部分取出并带 inventory_full: true。
    receipt, gained, inv_full = yield from _take(
        ex, state, target, section, item, count, allow_partial_on_full=(section != "output"),
    )
    after = yield from window_view(ex, target, retries=view_retries)
    return {
        "receipt": receipt,
        "view": after,
        "count": min(gained, count) if inv_full else count,
        "inventory_full": inv_full,
    }
