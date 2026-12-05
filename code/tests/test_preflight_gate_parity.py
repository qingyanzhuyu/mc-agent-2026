"""preflight 的「比赛与挂机门禁一致」检查（12-05 赛后补）。不联网、不读真实日志。

锁住四件事：
1. 比赛守护起的 bot 实际用 min_verified=offline（009d131 的行为），显式传参仍照传，非守护的官方运行仍默认 live；
2. 挂机放行、比赛不放行的技能会被 BLOCK，并点名 night_shelter_descent 这类当天被拦的技能；
3. 参数写法不同但放行集合相同不算不一致；
4. 找不到挂机记录时只提醒（WARN），读的是最新一段主线道的 run_start。
"""
from __future__ import annotations

import json
import os
import tempfile
import time
import unittest

from mcagent import preflight as pf
from mcagent.loop.__main__ import build_parser, resolve_min_verified
from mcagent.match_run import bot_loop_args

SOAK_META = {"min_verified": "offline", "include_draft": True,
             "include_stages": ["draft", "candidate", "graduated", "live"]}


class ResolveMinVerifiedTest(unittest.TestCase):
    def _args(self, *extra):
        return build_parser().parse_args(bot_loop_args("m.env", "run", "memo.json", 60.0) + list(extra))

    def test_supervised_official_defaults_to_offline(self):
        self.assertEqual(resolve_min_verified(self._args(), official=True), "offline")

    def test_explicit_flag_wins(self):
        self.assertEqual(resolve_min_verified(self._args("--min-verified", "live"), official=True), "live")

    def test_unsupervised_official_still_live(self):
        args = build_parser().parse_args(["--mode", "campaign", "--live"])
        self.assertEqual(resolve_min_verified(args, official=True), "live")
        self.assertEqual(resolve_min_verified(args, official=False), "offline")

    def test_match_gate_meta_uses_guardian_args(self):
        self.assertEqual(pf.match_gate_meta(official=True)["min_verified"], "offline")


class GateParityTest(unittest.TestCase):
    def test_live_match_against_offline_soak_blocks(self):
        check = pf.check_gate_parity({"min_verified": "live", "include_stages": None}, SOAK_META)
        self.assertFalse(check.ok)
        self.assertEqual(check.level, pf.BLOCK)
        self.assertIn("比赛少", check.detail)
        soak_skills, _ = pf._effective_gates(SOAK_META)
        match_skills, _ = pf._effective_gates({"min_verified": "live"})
        self.assertIn("night_shelter_descent", soak_skills - match_skills)  # 12-05 第一夜就是它没派出去

    def test_same_effective_sets_pass(self):
        check = pf.check_gate_parity(pf.match_gate_meta(official=True), SOAK_META)
        self.assertTrue(check.ok, check.detail)

    def test_identical_meta_passes(self):
        meta = {"min_verified": "live", "include_stages": None}
        self.assertTrue(pf.check_gate_parity(meta, dict(meta)).ok)

    def test_missing_soak_meta_only_warns(self):
        check = pf.check_gate_parity(pf.match_gate_meta(), None)
        self.assertFalse(check.ok)
        self.assertEqual(check.level, pf.WARN)


class LatestSoakMetaTest(unittest.TestCase):
    def test_reads_newest_main_lane_run_start(self):
        with tempfile.TemporaryDirectory() as root:
            for i, mv in enumerate(("live", "offline")):
                d = os.path.join(root, "main", f"ep-00000{i}")
                os.makedirs(d)
                path = os.path.join(d, "timeline.jsonl")
                with open(path, "w", encoding="utf-8") as f:
                    f.write(json.dumps({"event": "run_start", "meta": {"min_verified": mv}}) + "\n")
                    f.write(json.dumps({"event": "step"}) + "\n")
                stamp = time.time() + i * 10
                os.utime(path, (stamp, stamp))
            self.assertEqual(pf.latest_soak_meta(root), {"min_verified": "offline"})

    def test_empty_root_returns_none(self):
        with tempfile.TemporaryDirectory() as root:
            self.assertIsNone(pf.latest_soak_meta(root))


if __name__ == "__main__":
    unittest.main()
