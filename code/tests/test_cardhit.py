import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from mcagent import cardhit


class CardHitTest(unittest.TestCase):
    def setUp(self):
        cardhit._last.clear()

    def test_noop_without_env(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            cardhit.card_hit("C-1", "x")  # 不报错、不写文件

    def test_writes_and_throttles(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "hits.jsonl"
            with mock.patch.dict(os.environ, {"MCAGENT_CARD_HITS": str(p)}):
                cardhit.card_hit("C-1", "夜里封闭挖矿")
                cardhit.card_hit("C-1", "夜里封闭挖矿")  # 5 秒内同一说明只记一次
                cardhit.card_hit("C-2", "别的卡")
            rows = [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()]
            self.assertEqual([r["card"] for r in rows], ["C-1", "C-2"])
            self.assertEqual(rows[0]["what"], "夜里封闭挖矿")

    def test_bad_path_is_silent(self):
        with mock.patch.dict(os.environ, {"MCAGENT_CARD_HITS": "/nonexistent-dir/x/hits.jsonl"}):
            cardhit.card_hit("C-1", "x")


class MatchClockArgsTest(unittest.TestCase):
    def test_segment_args_default_off(self):
        from mcagent.loop.__main__ import build_parser
        a = build_parser().parse_args([])
        self.assertEqual((a.match_seconds, a.match_elapsed), (0.0, 0.0))
        a = build_parser().parse_args(["--max-seconds", "1800", "--match-seconds", "28800", "--match-elapsed", "5400"])
        self.assertEqual((a.max_seconds, a.match_seconds, a.match_elapsed), (1800.0, 28800.0, 5400.0))


if __name__ == "__main__":
    unittest.main()
