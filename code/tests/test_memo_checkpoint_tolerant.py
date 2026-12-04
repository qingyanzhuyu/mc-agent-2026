import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from mcagent.loop.engine import LoopConfig, MainLoop
from mcagent.loop.policy import CampaignPlanner
from mcagent.skills.landmark_nav import _GEODE_INTERRUPTION_COOLDOWN_S
from mcagent.skills.survival_farm import _EMPTY_FLOCK_COOLDOWN_S
from mcagent.skills.testing import GridWorld
from mcagent.skills.world_memo import WorldResourceMemo, memo_for


_FIXTURE = Path(__file__).with_name("fixtures") / "memo_checkpoint_c1253.json"


class TolerantMemoCheckpointTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.path = self.root / "memo-test.json"
        self.logs = []

    def _engine(self):
        world = GridWorld()
        ex, state = world.session()
        return MainLoop(world, state, ex, CampaignPlanner(min_verified="offline"),
                        config=LoopConfig(checkpoint_path=str(self.path)), log=self.logs.append)

    def test_real_lane_cooldowns_keep_all_rows(self):
        fixtures = json.loads(_FIXTURE.read_text(encoding="utf-8"))
        for lane, (seconds, count) in {
            "hs0_20408": (600, 7), "hs2_88833": (600, 6),
            "hs4_2514": (600, 2), "hs7_2772": (180, 2),
        }.items():
            with self.subTest(lane=lane):
                self.path.write_text(json.dumps(fixtures[lane]), encoding="utf-8")
                loop = self._engine()
                loop._load_checkpoint_if_configured()
                rows = memo_for(loop.state).query("landmark", include_unreachable=True)
                self.assertEqual(len(rows), count)
                self.assertEqual({row.stall_cooldown_s for row in rows}, {seconds})
                self.assertTrue(any(f"载入 {count} 条资源" in line for line in self.logs))
                self.logs.clear()

    def test_custom_cooldown_roundtrips_with_original_expiry(self):
        for seconds in (_EMPTY_FLOCK_COOLDOWN_S, _GEODE_INTERRUPTION_COOLDOWN_S, 41.25):
            with self.subTest(seconds=seconds):
                pos = (1, 64, 2)
                memo = WorldResourceMemo(clock=lambda: 1000.0)
                memo.mark_unreachable(pos, category="landmark", error_code="anchor_failed", cooldown_s=seconds)
                memo.save_checkpoint(self.path)
                now = 1000.0 + seconds - 0.01
                restored = WorldResourceMemo(clock=lambda: now)
                self.assertTrue(restored.load_checkpoint(self.path))
                self.assertTrue(restored.is_blocked(pos, category="landmark"))
                now += 0.02
                self.assertFalse(restored.is_blocked(pos, category="landmark"))

    def test_skips_bad_rows_and_loads_valid_siblings(self):
        memo = WorldResourceMemo()
        memo.record_station("furnace", (1, 64, 2))
        memo.record_landmark("village", (2, 64, 3))
        memo.record_seen("wood", "oak_log", (3, 64, 4))
        memo.save_checkpoint(self.path)
        data = json.loads(self.path.read_text(encoding="utf-8"))
        data["stations"]["overworld"]["furnace"].insert(0, [0, True, 1])
        data["landmarks"]["overworld"]["village"].insert(0, {"pos": [0, 64, 1], "meta": []})
        row = data["resources"][0]
        data["resources"][0:0] = [{**row, "stall_cooldown_s": invalid}
                                  for invalid in (-1, True, "600", 1e400, 10**400)]
        data["goal_env_misses"] = [None]
        self.path.write_text(json.dumps(data), encoding="utf-8")

        loop = self._engine()
        loop._load_checkpoint_if_configured()
        loaded = memo_for(loop.state)
        self.assertEqual(loaded.stations("furnace"), [(1, 64, 2)])
        self.assertEqual(loaded.landmarks("village"), [(2, 64, 3)])
        self.assertEqual([entry.pos for entry in loaded.query("wood")], [(3, 64, 4)])
        self.assertTrue(any("检查点跳过 8 条" in line and "resources.stall_cooldown_s" in line for line in self.logs))
        loop._save_checkpoint_if_configured()
        self.assertFalse(list(self.root.glob("*.bad-*")))

    def test_water_metadata_survives_alongside_invalid_water_rows(self):
        valid = {"category": "water", "block": "water", "pos": [3, 64, 4], "dimension": "overworld",
                 "status": "untested", "water_access": "mine", "water_confirmed_at": 123.5}
        self.path.write_text(json.dumps({"schema_version": 1, "landmark_version": 0, "resources": [
            valid,
            {**valid, "pos": [4, 64, 4], "water_access": "unsupported"},
            {**valid, "pos": [5, 64, 4], "water_confirmed_at": -1},
        ]}), encoding="utf-8")

        memo = WorldResourceMemo()
        self.assertTrue(memo.load_checkpoint(self.path, log=self.logs.append))
        water, = memo.query("water")
        self.assertEqual((water.pos, water.water_access, water.water_confirmed_at), ((3, 64, 4), "mine", 123.5))
        self.assertTrue(any("检查点跳过 2 条" in line and "水源访问或确认时间非法" in line for line in self.logs))

    def test_invalid_lava_section_does_not_discard_other_checkpoint_records(self):
        for raw, warning in (
            ([], "lava_pools 不是对象"),
            ({"overworld": [{}]}, "lava_pools 岩浆台账非法"),
            ({"overworld": [{"pos": [1, 2, 3], "seen_at": 10**400}]}, "lava_pools 岩浆台账非法"),
        ):
            with self.subTest(lava_pools=raw):
                self.path.write_text(json.dumps({
                    "schema_version": 1,
                    "lava_pools": raw,
                    "landmarks": {"overworld": {"village": [{"pos": [2, 64, 3]}]}},
                }), encoding="utf-8")
                logs = []
                memo = WorldResourceMemo()
                memo.observe_lava((1, -55, 2), {"name": "lava", "properties": {"level": 0}}, fresh=True)

                self.assertTrue(memo.load_checkpoint(self.path, log=logs.append))
                self.assertEqual(memo.landmarks("village"), [(2, 64, 3)])
                self.assertEqual(memo.lava_pools(include_unavailable=True), [])
                self.assertTrue(any(warning in line for line in logs), logs)

    def test_failed_load_leaves_original_bytes_before_first_save(self):
        original = "{损坏的 JSON"
        self.path.write_text(original, encoding="utf-8")
        loop = self._engine()
        loop._load_checkpoint_if_configured()
        self.assertTrue(any("检查点载入失败" in line and "JSON" in line for line in self.logs))
        self.assertEqual(self.path.read_text(encoding="utf-8"), original)

        with patch("mcagent.loop.engine.os.link", side_effect=PermissionError("backup denied")):
            loop._save_checkpoint_if_configured()
        self.assertEqual(self.path.read_text(encoding="utf-8"), original)
        self.assertTrue(any("backup denied" in line for line in self.logs))

        memo_for(loop.state).record_landmark("village", (2, 64, 3))
        loop._save_checkpoint_if_configured()
        loop._save_checkpoint_if_configured()
        backup, = self.root.glob("memo-test.json.bad-*")
        self.assertEqual(backup.read_text(encoding="utf-8"), original)
        restored = WorldResourceMemo()
        self.assertTrue(restored.load_checkpoint(self.path))
        self.assertEqual(restored.landmarks("village"), [(2, 64, 3)])

    def test_missing_checkpoint_is_a_normal_first_save(self):
        loop = self._engine()
        loop._load_checkpoint_if_configured()
        loop._save_checkpoint_if_configured()
        self.assertTrue(WorldResourceMemo().load_checkpoint(self.path))
        self.assertFalse(list(self.root.glob("*.bad-*")))
