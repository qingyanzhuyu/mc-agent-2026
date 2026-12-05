"""C-1616: level-zero source selection and keeping portal work at the pool."""
import tempfile
import unittest
from pathlib import Path

from mcagent.loop.goals import GOAL_MAP
from mcagent.loop.policy import RulePlanner
from mcagent.skills.iron_lava import _fill_source, try_fill_mine_lava
from mcagent.skills.nether import BuildAndEnterPortal, MineObsidian
from mcagent.skills.nether_mining import _pour_and_recover
from mcagent.skills.testing import GridWorld, drive
from mcagent.skills.world_memo import WorldResourceMemo, memo_for
from tests import test_nether as fixture


class LavaAndObsidianTests(unittest.TestCase):
    def test_static_pool_precedes_a_nearer_flow_only_pool(self):
        memo = WorldResourceMemo()
        flow, source = (1, 63, 0), (26, 63, 0)
        memo.observe_lava(flow, {"name": "lava", "properties": {"level": 1}})
        # /find_blocks can confirm level 0 before any pool has a directly verified bank.
        memo.observe_lava(source, {"name": "lava", "properties": {"level": "0"}})
        self.assertEqual(memo.lava_candidates(origin=(0.5, 64, 0.5)), [source, flow])
        self.assertEqual([p.source_count for p in memo.lava_pools(origin=(0.5, 64, 0.5))], [1, 0])

    def test_stale_flow_is_not_clicked_and_no_gain_cools_only_that_cell(self):
        flow, rejected, no_gain, second = ((x, 63, z) for x, z in ((1, 0), (1, -1), (1, 1), (2, 0)))
        cells = (flow, rejected, no_gain, second)
        world = fixture.NetherWorld(items={"bucket": 1}, extra=dict.fromkeys(cells, "lava"))
        world.properties.update({cell: {"level": 0} for cell in cells})
        world.properties[flow]["level"] = 1
        ex, state = world.session()
        memo = memo_for(state)
        for cell in cells:
            memo.observe_lava(cell, {"name": "lava", "properties": {"level": 0}})

        def scoop(w, *, pos, item, **kwargs):
            self.assertEqual((tuple(pos), item), (second, "bucket"))
            w.blocks.pop(second)
            w.items.update(bucket=0, lava_bucket=1)
            return {"changed": True, "target": pos}

        world.queue("interact", {"changed": False}, {"changed": True}, scoop)
        world.queue("advancements", {"ready": True, "advancements": [
            {"id": "minecraft:story/lava_bucket", "status": "completed"},
        ]})

        def sweep():
            for pos in cells:
                if (yield from _fill_source(ex, state, pos)):
                    return

        steps = drive(sweep(), ex)
        self.assertEqual([tuple(step["pos"]) for step in steps if step["op"] == "interact"],
                         [rejected, no_gain, second])
        self.assertEqual(state.count("lava_bucket"), 1)
        self.assertTrue(any(step.get("advancement_confirmed") for step in steps))
        self.assertTrue(memo.lava_cooling(rejected))
        self.assertTrue(memo.lava_cooling(no_gain))
        self.assertFalse(memo.lava_cooling(second))
        self.assertNotIn(flow, memo.lava_candidates())
        world.assert_exhausted()

    def test_bank_work_keeps_trying_other_static_sources_after_rejection(self):
        first, second = (2, 63, 1), (3, 63, 0)
        world = fixture.NetherWorld(items={"bucket": 1}, extra={first: "lava", second: "lava"})
        world.properties = {pos: {"level": 0} for pos in (first, second)}

        def scoop(w, *, pos, item, **kwargs):
            self.assertEqual((tuple(pos), item), (second, "bucket"))
            w.items.update(bucket=0, lava_bucket=1)
            w.blocks.pop(second)
            return {"changed": True, "target": pos}

        world.queue("interact", {"changed": False}, scoop)
        world.queue("advancements", {"ready": True, "advancements": []})
        ex, state = world.session()
        steps = drive(try_fill_mine_lava(ex, state, state.st, sources=(first, second)), ex)
        self.assertEqual([tuple(step["pos"]) for step in steps if step["op"] == "interact"], [first, second])
        self.assertEqual(state.count("lava_bucket"), 1)
        world.assert_exhausted()

    def test_failed_recovery_checks_static_water_out_to_24_and_records_conversion(self):
        lava, pour, supply = (3, -56, 0), (2, -55, 0), (15, -55, -1)
        world = fixture.ObsidianTests().mine_cast_world(lava)
        for x in range(5, 17):
            for z in (-1, 0, 1):
                for y in (-56, -53):
                    world.blocks[x, y, z] = "stone"
        world.blocks[supply] = "water"
        world.properties[supply] = {"level": 0}
        world.observed += (supply, pour)
        ex, state = world.session()
        world.move_to = lambda x=None, z=None, **kw: fixture._move(world, x=x, z=z, **kw)

        def pour_water(w, *, pos, item, **kwargs):
            self.assertEqual((tuple(pos), item), (pour, "water_bucket"))
            w.items.update(bucket=2, water_bucket=0)
            w.blocks.update({lava: "obsidian", pour: "water"})
            w.properties[pour] = {"level": 1}
            return {"changed": True, "target": pos}

        def scoop(w, *, pos, item, **kwargs):
            self.assertEqual((tuple(pos), item), (supply, "bucket"))
            self.assertIn(lava, [row.pos for row in memo_for(state).query("obsidian")])
            w.blocks.pop(supply)
            w.blocks.pop(pour)
            w.items.update(bucket=1, water_bucket=1)
            return {"changed": True, "target": pos}

        world.queue("interact", pour_water, scoop)
        start = list(state.st["pos"])
        drive(_pour_and_recover(ex, state, lava, pour, state.st), ex)
        self.assertEqual(state.count("water_bucket"), 1)
        self.assertEqual(state.st["pos"], start)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "memo.json"
            memo_for(state).save_checkpoint(path)
            recovered = WorldResourceMemo()
            recovered.load_checkpoint(path)
            self.assertEqual([row.pos for row in recovered.query("obsidian", dimension="overworld")], [lava])
        world.assert_exhausted()

    def test_waterless_diamond_pick_mines_scanned_or_remembered_obsidian_before_water_prep(self):
        for origin in ("scan", "memo", "scan_without_bucket"):
            with self.subTest(origin=origin):
                ore = (3, -56, 0)
                world = fixture.ObsidianTests().mine_cast_world(ore, scanned=origin != "memo")
                world.blocks[ore] = "obsidian"
                world.items.update(bucket=0 if origin == "scan_without_bucket" else 2,
                                   water_bucket=0, iron_ingot=3)
                world.queue("equip", fixture._equip)
                world.queue("dig", fixture._dig)
                ex, state = world.session()
                if origin == "memo":
                    memo_for(state).record_seen("obsidian", "obsidian", ore)
                planner = RulePlanner(ledger=(GOAL_MAP["form_obsidian"],)).for_objective("form_obsidian")
                skill, reason = planner.expand_objective_skill(state)
                self.assertIsInstance(skill, MineObsidian, reason)
                steps = drive(skill, ex, state)
                self.assertEqual([tuple(step["pos"]) for step in steps if step["op"] == "dig"], [ore])
                self.assertEqual(state.count("obsidian"), 1)
                self.assertNotIn("interact", ex.acts)
                self.assertFalse(memo_for(state).query("obsidian"))
                world.assert_exhausted()

    def test_waterless_goal_uses_memo_deposit_beyond_live_scan_before_fetching_water(self):
        ore = (36, 64, 0)
        ground = {(x, 63, z): "stone" for x in range(40) for z in range(-2, 3)}
        world = fixture.NetherWorld(items={"diamond_pickaxe": 1, "bucket": 1},
                                    extra={**ground, ore: "obsidian"})
        world.st.update(is_day=True, time_of_day=6000)
        world.move_to = lambda *args, **kw: GridWorld.move_to(world, *args, **kw)
        world.queue("equip", fixture._equip)
        world.queue("dig", fixture._dig)
        ex, state = world.session()
        memo_for(state).record_seen("obsidian", "obsidian", ore)
        planner = RulePlanner(ledger=(GOAL_MAP["form_obsidian"],)).for_objective("form_obsidian")

        skill, reason = planner.expand_objective_skill(state)
        self.assertIsInstance(skill, MineObsidian, reason)
        steps = drive(skill, ex, state)

        self.assertEqual([tuple(step["pos"]) for step in steps if step["op"] == "dig"], [ore])
        self.assertEqual(state.count("obsidian"), 1)
        self.assertEqual(state.count("bucket"), 1)
        self.assertFalse(any(op == "interact" or op == "find_blocks" and "water" in args["types"]
                             for op, args in world.calls))
        world.assert_exhausted()

    def test_pool_frame_cast_keeps_its_sources_when_no_obsidian_is_in_stock(self):
        for options in (
            {"unmapped_water": True},
            {"unreachable_pool": True},
            {"staged": True},
            {"staged": True, "staged_low_food": True},
        ):
            with self.subTest(options=options):
                fixture.PortalTests()._cast_and_enter(pool=True, **options)

    def test_builds_with_stock_plus_dry_obsidian_and_one_source_on_site(self):
        ore, lava = (2, 63, 1), (3, 63, 0)
        world = fixture.NetherWorld(items={"obsidian": 8, "diamond_pickaxe": 1, "water_bucket": 1,
                                           "cobblestone": 1, "flint_and_steel": 1},
                                    extra={ore: "obsidian", lava: "lava", (2, 62, 1): "stone",
                                           (3, 62, 0): "stone"}, observed=(ore, lava))
        world.properties[lava] = {"level": 0}
        world.st.update(is_day=True, time_of_day=6000)
        fixture.ObsidianTests().script_cast(world, lava)
        world.queue("equip", fixture._equip)
        world.queue("dig", *([fixture._dig] * 5))
        world.queue("place", *([fixture._place] * 13))
        world.queue("interact", fixture._activate(fixture._FRAME))
        world.queue("move_to", fixture._arrive())
        world.queue("advancements", {"advancements": []})
        ex, state = world.session()
        memo_for(state).observe_lava(lava, world.get_block(lava), fresh=True, sky=True)
        steps = drive(BuildAndEnterPortal(), ex, state)
        mined = {tuple(s["pos"]) for s in steps if s["op"] == "dig" and s.get("item") == "obsidian"}
        self.assertEqual(mined, {ore, lava})
        placed = {tuple(s["pos"]) for s in steps if s["op"] == "place" and s.get("item") == "obsidian"}
        self.assertEqual(placed, set(fixture._FRAME.ring))
        self.assertEqual(state.world_scope()[0], "the_nether")
        self.assertEqual(state.count("water_bucket"), 1)
        world.assert_exhausted()
