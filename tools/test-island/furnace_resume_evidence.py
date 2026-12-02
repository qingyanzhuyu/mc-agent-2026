"""Offline evidence for an exclusive, single-batch furnace restart trial."""
from collections import Counter, deque
from collections.abc import Iterable
from math import floor, isfinite


MARKER_FIELDS = ("pos", "station_kind", "count", "returns_empty_bucket")
BATCH_FIELDS = (*MARKER_FIELDS, "dimension", "input_item", "expected_output", "consumer")
STATIONS = {"furnace", "blast_furnace", "smoker"}
_IRON_ORES = {"iron_ore", "deepslate_iron_ore", "raw_iron_block"}
_READ_ONLY = {"status", "inventory", "find_blocks", "get_block", "get_blocks", "get_blocks_batch",
              "get_entities", "events", "advancements", "look"}
_PRE_TAKE_FAILURES = {"window_timeout", "not_loaded", "out_of_reach", "bad_args", "busy", "rate_limited"}
_SCOPE_FAILURES = {"not_connected", "dead", "wrong_server"}


def bare(name: str | None) -> str:
    return (name or "").removeprefix("minecraft:")


def counts(items: list[dict]) -> Counter:
    total = Counter()
    for item in items:
        n = item["count"]
        if type(n) is not int or n <= 0:
            raise ValueError("无效物品数量")
        total[bare(item["name"])] += n
    return total


def same_batch(entry: dict | None, batch: dict) -> bool:
    return entry is not None and all(k in entry and entry[k] == batch[k] for k in BATCH_FIELDS)


def contents(view: dict | None, station: str) -> tuple[int, int] | None:
    if not view or bare(view.get("window")) != station:
        return None
    sections = view.get("sections")
    if not isinstance(sections, dict) or not all(isinstance(sections.get(k), list) for k in ("input", "fuel", "output")):
        return None
    raw, output = counts(sections["input"]), counts(sections["output"])
    if raw.keys() - {"raw_iron"} or output.keys() - {"iron_ingot"}:
        return None
    return raw["raw_iron"], output["iron_ingot"]


def _target(body):
    target = body.get("target")
    return target if isinstance(target, dict) else body


def target_pos(body: dict):
    target = _target(body)
    if target.get("entity_id") is not None or target.get("block"):
        return None  # These selectors take precedence over coordinates in the bridge.
    if target.get("pos") is not None:
        return target["pos"]
    if all(k in target for k in ("x", "y", "z")):
        return [target[k] for k in ("x", "y", "z")]
    return None


def _at_cell(pos, cell):
    return (isinstance(pos, (list, tuple)) and len(pos) == 3
            and all(type(v) in (int, float) and isfinite(v) and floor(v) == c for v, c in zip(pos, cell)))


def _station_selector(body):
    target = _target(body)
    return target.get("entity_id") is None and bare(target.get("block")) in STATIONS


def is_refill(body: dict, batch: dict) -> bool:
    station = _at_cell(target_pos(body), batch["pos"]) or _station_selector(body)
    return any(op.get("op") == "put" and (station or op.get("to") in ("input", "fuel"))
               for op in body.get("ops") or ())


def _iron_output(op):
    return (op.get("op") == "take" and op.get("from", "output") == "output"
            and bare(op.get("item")) in ("", "iron_ingot"))


def _fuel_take(op):
    return op.get("op") == "take" and op.get("from") == "fuel" and bare(op.get("item")) != "iron_ingot"


def iron_take(body: dict) -> bool:
    ops = body.get("ops") or ()
    return len(ops) == 1 and _iron_output(ops[0])


def _completed_iron(ops, result, ok):
    """Validate the §4.9 completed prefix; a failure need not undo a prior take."""
    done = result["done"]
    if not isinstance(done, list) or len(done) > len(ops):
        return None
    if ok and (len(done) != len(ops) or result.get("failed_op") is not None):
        return None
    if not ok and "failed_op" in result:
        failed = result["failed_op"]
        if len(done) == len(ops) or not (type(failed) is int and failed == len(done) or failed == ops[len(done)]):
            return None
    iron = 0
    for step, op in zip(done, ops):
        section = op.get("from", "output")
        if not isinstance(step, dict) or step.get("op") != "take" or step.get("from") != section:
            return None
        took = step.get("took")
        if not isinstance(took, dict):
            return None
        for name, n in took.items():
            if type(n) is not int or n <= 0 or (bare(name) == "iron_ingot") != (section == "output"):
                return None
            if section == "output":
                iron += n
    return iron


class _BatchTrace:
    def __init__(self, batch, starting_ingots):
        self.total = batch["count"]
        self.station = batch["station_kind"]
        self.raw, self.output = self.total, 0
        self.removed = self.collected = 0
        self.before = starting_ingots
        self.pending = deque()
        self.first_gain = None
        self.view = self.source = None
        self.invalid = self.ambiguous_take = self.slots_current = False

    def fence_inventory(self):
        # An acquisition, expenditure or movement between pre/post reads breaks attribution.
        self.invalid |= bool(self.pending)
        self.pending.clear()
        self.before = None

    def inventory(self, current, t):
        if self.pending and current == self.before:
            return  # A bridge mirror read can lag behind a successful take.
        if self.pending and not self.invalid and not self.ambiguous_take:
            gain = current - self.before
            matched = 0
            for quantity in self.pending:
                matched += quantity
                if matched >= gain:
                    break
            if matched == gain:
                while matched:
                    matched -= self.pending.popleft()
                self.collected += gain
                if self.first_gain is None:
                    self.first_gain = t
            else:
                self.fence_inventory()
        elif self.pending:
            self.fence_inventory()
        self.before = current

    def observe(self, view, source, n=0):
        """Apply a window observation and/or a take, using conservation for bridge post-slots."""
        if view is not None:
            self.view, self.source = view, source
            self.slots_current = False
        if self.invalid:
            return
        slots = contents(view, self.station)
        if view is not None and slots is None:
            self.invalid = True
            return
        if slots is not None:
            raw, output = slots
            delta = self.total - self.removed - raw - output
            if n is None and (not self.ambiguous_take or delta == 0):
                n = delta
        # §4.9 and the local bridge take the whole observed output stack.
        if n is None or not 0 <= n <= self.total - self.removed or 0 < n < self.output:
            self.invalid = True
            return
        if slots is not None:
            if n != delta or raw > self.raw or (n == 0 and output < self.output):
                self.invalid = True
                return
            self.raw, self.output = raw, output
            self.ambiguous_take = False
            self.slots_current = True
        if n:
            self.removed += n
            if slots is None:
                # A receipt without slots proves a removal, not the current window contents.
                self.output = 0
                self.slots_current = False
            if self.before is None:
                self.invalid = True
            else:
                self.pending.append(n)

    def act(self, ops, result, ok, error, view, seq):
        iron_ops = sum(_iron_output(op) for op in ops)
        if iron_ops > 1 or not ops or not all(_iron_output(op) or _fuel_take(op) for op in ops):
            self.invalid = True
        elif "done" in result:
            n = _completed_iron(ops, result, ok)
            if n is None:
                self.invalid = True
            else:
                self.observe(view, seq, n)
        elif ok:
            # Bridge success only returns post-operation slots, without a receipt list.
            self.observe(view, seq, None if iron_ops else 0)
        elif view is not None or error in _PRE_TAKE_FAILURES:
            self.observe(view, seq)
        elif iron_ops:
            # A request can fail after committing. A later slot-only take cannot claim that loss.
            self.ambiguous_take = True


def _rows_between(tape, after, through):
    if through is not None and through <= after:
        return
    for row in tape:
        seq = row["seq"]
        if through is not None and seq > through:
            return
        if seq > after:
            yield row
        if seq == through:
            return


def _lost_scope(path, result, ok, error, dimension):
    if (result.get("dimension_changed") or error in _SCOPE_FAILURES or path == "disconnect"
            or path == "connect" and ok and not result.get("already_connected")):
        return True
    if path != "status" or not ok:
        return False
    observed = bare(result.get("dimension"))
    return (result.get("alive") is False or result.get("ready") is False
            or (observed or result.get("ready")) and observed != dimension)


def analyze_resume(timeline: Iterable[dict], tape: Iterable[dict], evidence: dict, batch: dict) -> dict:
    """Combine same-cell furnace evidence with exact, isolated inventory gains."""
    metrics = dict.fromkeys(("first_collect_only", "first_regular_smelt", "first_campaign_furnace_open",
                             "first_same_furnace_open", "first_iron_search", "first_iron_ore_dig",
                             "first_smelt_iron_dig", "first_ingots_in_inventory_after_s"))
    run_start = None
    for row in timeline:
        event = row["event"]
        if event == "run_start" and run_start is None:
            run_start = row["t"]
        if row.get("skill") == "smelt_iron":
            if event == "skill_start":
                key = "first_collect_only" if (row.get("args") or {}).get("collect_only") else "first_regular_smelt"
                metrics[key] = metrics[key] or row
            elif event == "step" and row.get("op") == "dig":
                metrics["first_smelt_iron_dig"] = metrics["first_smelt_iron_dig"] or row

    trace = _BatchTrace(batch, evidence["starting_ingots"])
    startup = evidence.get("startup_window")
    trace.observe(startup, "startup_probe")
    startup_ready = trace.output > 0
    trace.slots_current = False  # Startup slots anchor identity, but are not a later observation.
    dimension = bare(batch["dimension"])
    same_scope = True
    last_seq = evidence["after_seq"]
    for row in _rows_between(tape, last_seq, evidence.get("through_seq")):
        seq, path, ok = row["seq"], row["path"], row["ok"]
        if seq <= last_seq:
            trace.invalid = True
            break
        last_seq = seq
        error = (row.get("error") or {}) if not ok else {}
        result = (row.get("result") if ok else error.get("extra")) or {}
        code = error.get("code")
        if _lost_scope(path, result, ok, code, dimension):
            same_scope = False
            trace.invalid = True
        body = row.get("body") or {}
        if row["thread"] != "main":
            if path not in _READ_ONLY:
                if trace.collected != trace.total and path in ("window/act", "dig", "place") and (
                    _at_cell(target_pos(body), batch["pos"]) or path == "window/act" and _station_selector(body)
                ):
                    trace.invalid = True
                trace.fence_inventory()
            continue
        if path == "inventory" and ok:
            trace.inventory(counts(result["items"])["iron_ingot"], row["t"])
        elif path in ("window/view", "window/act"):
            window = result.get("window")
            view = window if isinstance(window, dict) else result if window else None
            pos = target_pos(body)
            same = same_scope and _at_cell(pos, batch["pos"])
            opens_station = view is not None and bare(view.get("window")) in STATIONS
            if opens_station:
                metrics["first_campaign_furnace_open"] = metrics["first_campaign_furnace_open"] or row
                if same and bare(view["window"]) == trace.station:
                    metrics["first_same_furnace_open"] = metrics["first_same_furnace_open"] or row
            if same and path == "window/view":
                if ok and view is None:
                    trace.invalid = True
                else:
                    trace.observe(view, seq)
            elif same:
                trace.act(body.get("ops") or (), result, ok, code, view, seq)
            else:
                if path == "window/act" and pos is None and (opens_station or _station_selector(body)):
                    trace.invalid = True  # The bridge may have modified the batch using a non-coordinate selector.
                trace.fence_inventory()
        elif path == "find_blocks" and any(bare(n) in _IRON_ORES for n in body.get("types") or ()):
            metrics["first_iron_search"] = metrics["first_iron_search"] or row
        elif path not in _READ_ONLY:
            if path == "dig" and ok and (bare(result.get("dug")) in _IRON_ORES or any(
                bare(name) == "raw_iron" and n > 0 for name, n in (result.get("gained") or {}).items()
            )):
                metrics["first_iron_ore_dig"] = metrics["first_iron_ore_dig"] or row
            if path in ("dig", "place") and _at_cell(target_pos(body), batch["pos"]) and trace.collected != trace.total:
                trace.invalid = True
            trace.fence_inventory()

    final = evidence.get("final_window")
    if final is not None:
        trace.observe(final, "final_probe")
    restored = same_batch(evidence.get("start_lease"), batch)
    end_lease = evidence.get("end_lease")
    cleared = end_lease is None if restored and "end_lease" in evidence else None
    if trace.invalid or trace.ambiguous_take or trace.removed != trace.collected:
        outcome = "batch_not_verified"
    elif trace.collected == trace.total:
        outcome = ("restored_and_collected" if cleared else "collected_lease_open") if restored else "old_furnace_collection"
    elif trace.slots_current and trace.output:
        tracked = restored and same_batch(end_lease, {**batch, "count": trace.total - trace.removed})
        outcome = "ready_output_uncollected" if tracked else "ready_output_untracked"
    elif trace.slots_current:
        info = trace.view.get("info") or {}
        outcome = "still_cooking" if info.get("burning") or info.get("progress", 0) > 0 else "input_present_no_burn_observed"
    else:
        outcome = "ready_at_restart_untracked" if startup_ready and not restored else "no_later_window_observed"
    if same_scope and trace.first_gain is not None and run_start is not None:
        metrics["first_ingots_in_inventory_after_s"] = round(trace.first_gain - run_start, 3)
    view, source = trace.view, trace.source
    if view is None and not trace.invalid:
        source = "startup_probe"
    return {**metrics, "outcome": outcome, "restored": restored, "lease_cleared": cleared,
            "collected": trace.collected if same_scope else 0, "last_observed_window": view, "window_source": source}
