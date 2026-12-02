"""Opt-in local-target bot observer for the two-process furnace restart trial.

Executed by tools/test-island/furnace_resume.py, never imported by campaign.
Each process uses its arm's unmodified planner, skills, and checkpoint code.
"""
from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
import sys

from mcagent.cardhit import card_hit
from mcagent.client import ApiError
from mcagent.loop import __main__ as cli
from mcagent.runtime import Fatal, Replan
from mcagent.skills.furnace_lease import lease_book_for
from mcagent.skills.sightline import STATION_EYE_REACH, block_center, can_reach_block


def run_worker(spec):
    """Observe an ordinary campaign inside the dedicated arm process."""
    # The launcher adds its test-island directory only to this worker's import path.
    from furnace_resume import ERRORS, phase_args, read_json, rows, write_json
    from furnace_resume_evidence import (
        BATCH_FIELDS, MARKER_FIELDS, analyze_resume, bare, contents, counts, iron_take, is_refill, same_batch, target_pos,
    )
    from furnace_resume_target import check_target, rcon_config, verify_fixture, workshop_at

    manifest = read_json(spec)
    api_base = os.environ["MC_API_BASE"]
    cfg = argparse.Namespace(api_base=api_base, **rcon_config(api_base))
    if (api_base != manifest["api_base"]
            or not Path(cli.__file__).resolve().is_relative_to(Path(manifest["worktree"]) / "code")
            or check_target(cfg) != manifest["bridge_target"]):
        raise ValueError("子进程代码或桥端点与本臂不符")
    if hasattr(lease_book_for(cli.State()), "import_leases") != (manifest["role"] == "card"):
        raise ValueError("需要 C-260 与不保存炉租约的基线")

    load, run = manifest["stage"] == "load", spec.parent
    batch = manifest.get("batch")
    workshop = workshop_at(manifest["origin"])
    evidence = {"logins": 0}
    loop = marker = stop = None
    take_requested = False
    checks = (*ERRORS, ApiError, Fatal, Replan)

    def reject(issue, exc):
        nonlocal stop
        evidence.update(issue=issue, detail=str(exc))
        stop = "pair_unverified"

    def world_at(state):
        st = state.refresh_status(loop.client, max_age_s=0)
        world = {"dimension": bare(st.get("dimension")), "username": st.get("username"), "server": st.get("server")}
        expected = evidence.get("world") if load else manifest["world"]
        if (not st.get("ready") or not st.get("alive") or world["dimension"] != "overworld"
                or world["username"] != manifest["player"] or (expected is not None and world != expected)):
            raise ValueError("无法复核同一角色和主世界")
        return st, world

    def lease_at(state, key):
        lease = lease_book_for(state).get_lease(key["pos"], dimension=key["dimension"])
        return {k: list(lease.pos) if k == "pos" else getattr(lease, k) for k in BATCH_FIELDS} if lease else None

    def probe(st, key):
        pos = key["pos"]
        # Do not let the local bridge walk when merely gathering diagnostic evidence.
        if (math.dist(st["pos"], block_center(pos)) < 4.1
                and bare(loop.client.get_block(pos, use_cache=False).get("name")) == key["station_kind"]
                and can_reach_block(loop.executor, st, pos, reach=STATION_EYE_REACH)):
            return loop.executor.window_view({"pos": pos}, retries=0)
        return None

    def untaken(st, key):
        view = probe(st, key)
        slots = contents(view, key["station_kind"])
        if slots is None or sum(slots) != key["count"] or (not load and slots[0] > manifest["loaded_slots"][0]):
            raise ValueError("无法复核同炉未取批次")
        return view

    def ingots_in_pack():
        return counts(loop.client.inventory()["items"])["iron_ingot"]

    def observe_inventory():
        try:
            ingots_in_pack()
        except ApiError:
            pass  # Keep the failed read on tape; it is not evidence of collection.

    class TrialClient(cli.TapeClient):
        def __init__(self, config, *args, **kwargs):
            if config.base != api_base or config.proxy or config.username != manifest["player"] or config.token_file:
                raise ValueError("不是声明的独占靶场账号和端点")
            super().__init__(config, *args, **kwargs)
            self.session.max_redirects = 0

        def _login_unlocked(self):
            evidence["logins"] += 1
            if evidence["logins"] != 1:
                raise ApiError("invalid_credentials", "拒绝同一阶段重复登录")
            super()._login_unlocked()

        def call(self, path, body=None, method="POST", timeout=30):
            nonlocal take_requested
            if not load and path.lstrip("/") == "window/act" and body:
                if is_refill(body, batch):
                    evidence["refill_prevented"] = body
                    card_hit("C-270", "续跑派发试图补料；发送动作前停止本臂")
                    raise KeyboardInterrupt
                if target_pos(body) == batch["pos"] and any(iron_take({"ops": [op]}) for op in body.get("ops", ())):
                    take_requested = True
                    observe_inventory()
                    try:
                        return super().call(path, body, method, timeout)
                    finally:
                        observe_inventory()
            return super().call(path, body, method, timeout)

    class TrialObserver(cli.SoakObserver):
        def seq(self):
            return self.tape.recent(1)[-1]["seq"]

        def on_run_start(self, state):
            try:
                st, evidence["world"] = world_at(state)
                if check_target(cfg, manifest["player"], workshop if load else None) != manifest["bridge_target"]:
                    raise ValueError("桥后端不符")
                if load:
                    evidence["start"] = verify_fixture(loop.client, st, manifest["origin"])
                else:
                    evidence["start_lease"] = lease_at(state, batch)
                    evidence["starting_ingots"] = ingots_in_pack()
                    if evidence["starting_ingots"] != manifest["loaded_ingots"]:
                        raise ValueError("重启前后背包铁锭不一致")
                    evidence["startup_window"] = untaken(st, batch)
                    card_hit("C-270", "续跑进程复核同一角色、炉位及未取铁批次")
            except checks as exc:
                reject(f"{manifest['stage']}_start_unverified", exc)
            evidence["after_seq"] = self.seq()
            super().on_run_start(state)

        def on_step(self, skill, record, state, client=None):
            nonlocal marker
            super().on_step(skill, record, state, client=client)
            if load and skill.name == "smelt_iron" and (record or {}).get("op") == "smelt_lease_started":
                marker = record["result"]

        def on_skill_end(self, skill, outcome, state, **kwargs):
            nonlocal stop, take_requested
            super().on_skill_end(skill, outcome, state, **kwargs)
            if stop is not None:
                return
            if load and skill.name == "smelt_iron" and marker is not None:
                if outcome == "completed":
                    stop = "pair_loaded"
                else:
                    reject("loaded_skill_not_completed", ValueError(outcome))
            elif not load and take_requested:
                take_requested = False
                observe_inventory()
                try:
                    tape = rows(run / "http_tape.jsonl", through_seq=self.seq())
                    metrics = analyze_resume((), tape, evidence, batch)
                    if (metrics["collected"] == batch["count"] and metrics["outcome"] != "batch_not_verified"
                            and (not metrics["restored"] or lease_at(state, batch) is None)):
                        stop = "pair_collected"
                        card_hit("C-270", "同炉未取批次已入包；在技能边界结束续跑")
                except checks as exc:
                    reject("resume_evidence_unverified", exc)

        def on_run_end(self, state, client=None, **kwargs):
            if load and stop == "pair_loaded":
                try:
                    st, world = world_at(state)
                    key = {**{k: marker[k] for k in MARKER_FIELDS}, "dimension": world["dimension"],
                           "input_item": "raw_iron", "expected_output": "iron_ingot", "consumer": "smelt_iron"}
                    if (type(key["count"]) is not int or key["count"] <= 0
                            or key["station_kind"] not in {"furnace", "blast_furnace"}
                            or not same_batch(lease_at(state, key), key)):
                        raise ValueError("时间线与退出时内存租约不符")
                    evidence.update(before_stop_window=untaken(st, key), loaded_ingots=ingots_in_pack(), batch=key)
                    card_hit("C-270", "在装炉进程停机前核实同炉未取铁批次")
                except checks as exc:
                    reject("loaded_batch_unverified", exc)
                evidence["through_seq"] = self.seq()
            elif not load and "startup_window" in evidence:
                if take_requested:
                    observe_inventory()
                try:
                    st, _ = world_at(state)
                    evidence.update(through_seq=self.seq(), end_lease=lease_at(state, batch))
                except checks as exc:
                    reject("resume_end_unverified", exc)
                else:
                    if stop != "pair_collected":
                        try:
                            evidence["final_window"] = probe(st, batch)
                        except checks as exc:
                            evidence["final_probe_error"] = str(exc)
            super().on_run_end(state, client=client, **kwargs)

    class TrialLoop(cli.MainLoop):
        def __init__(self, *args, **kwargs):
            nonlocal loop
            super().__init__(*args, **kwargs)
            loop = self

        def _budget_exceeded(self, *args):
            return stop or super()._budget_exceeded(*args)

    class TrialConfig(cli.Config):
        @classmethod
        def load(cls, env_file=None):
            return super().load(env_file=os.devnull)  # Never load the arm worktree's private .env.

    # This process is dedicated to one phase. Do not install hooks in the ordinary campaign CLI.
    cli.Config, cli.TapeClient, cli.SoakObserver, cli.MainLoop = TrialConfig, TrialClient, TrialObserver, TrialLoop
    try:
        return cli.main(phase_args(manifest, run))
    finally:
        write_json(run / "observation.json", evidence)


if __name__ == "__main__":
    raise SystemExit(run_worker(Path(sys.argv[1])))
