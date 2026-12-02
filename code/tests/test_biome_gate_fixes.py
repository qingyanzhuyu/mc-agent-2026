"""Regression coverage for C-337 biome gates and archaeology-only pottery."""
from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from mcagent.loop import CampaignPlanner, LoopConfig, MainLoop
from mcagent.loop.goals import GOALS, rank_actionable_goals, resolve_active_goals
from mcagent.runtime import EnvBlocked
from mcagent.skills.t4_quick_exploits import DecoratedPotSherds, JukeboxMeadow
from mcagent.skills.testing import drive
from mcagent.skills.world_memo import memo_for
from test_stage3_base_and_wave_a import WaveAWorld, _flat


def _ready_steps(state, goal_id, completed=()):
    active = resolve_active_goals(GOALS, target_goal=goal_id)
    return {step.step_goal.id for step in rank_actionable_goals(state, active, completed_advs=completed)}


def _roadside_loop(world, state, ex):
    return MainLoop(world, state, ex, CampaignPlanner(),
                    config=LoopConfig(enable_monitor=False, enable_roadside_scan=True), log=lambda *_: None)


class BiomeGateTests(unittest.TestCase):
    def test_goat_sighting_enables_boat_without_making_a_meadow(self):
        world = WaveAWorld(biome="plains", items={"wooden_pickaxe": 1, "oak_boat": 1})
        ex, state = world.session()
        loop = _roadside_loop(world, state, ex)
        goal = "ride_a_boat_with_a_goat"
        self.assertNotIn(goal, _ready_steps(state, goal))

        world.entities.append({"id": 42, "name": "goat", "pos": [8.5, 64.0, 0.5]})
        loop._maybe_roadside_scan(force=True)
        memo = memo_for(state)
        self.assertTrue(memo.has_landmark("goat"))
        self.assertFalse(memo.has_landmark("meadow"))
        self.assertIn(goal, _ready_steps(state, goal))

    def test_allium_and_legacy_landmark_do_not_substitute_for_a_meadow_visit(self):
        world = WaveAWorld(biome="flower_forest", items={"jukebox": 1, "music_disc_cat": 1})
        ex, state = world.session()
        loop = _roadside_loop(world, state, ex)
        memo = memo_for(state)
        goal = "play_jukebox_in_meadows"
        completed = ("minecraft:adventure/minecraft_trials_edition", "minecraft:story/mine_diamond")
        memo.ingest_find_blocks({"blocks": [{"name": "allium", "pos": [1, 64, 0]}]})
        self.assertFalse(memo.has_landmark("meadow"))
        memo.record_landmark("meadow", [1, 64, 0], meta={"block": "allium"})
        self.assertNotIn(goal, _ready_steps(state, goal, completed))

        world.st.update(biome="minecraft:meadow", pos=[40.5, 64.0, 0.5])
        state.set_status(world.status())
        loop._record_current_biome()
        self.assertIn(goal, _ready_steps(state, goal, completed))
        with TemporaryDirectory() as tmp:
            checkpoint = Path(tmp) / "world.json"
            memo.save_checkpoint(checkpoint)
            self.assertTrue(memo.load_checkpoint(checkpoint))
        self.assertEqual(memo.landmarks("meadow"), [(40, 64, 0)])

    def test_jukebox_refuses_disc_if_player_leaves_meadow_after_placing_it(self):
        class BoundaryWorld(WaveAWorld):
            def place(self, item, pos=None, *, stop_on=None):
                result = super().place(item, pos, stop_on=stop_on)
                if item == "jukebox":
                    self.st["biome"] = "flower_forest"
                return result

        world = BoundaryWorld(biome="meadow", blocks=_flat(-4, 4, -4, 4),
                              items={"jukebox": 1, "music_disc_cat": 1})
        ex, state = world.session()
        with self.assertRaises(EnvBlocked) as err:
            drive(JukeboxMeadow(), ex, state)
        self.assertEqual(err.exception.missing_predicate, "meadow_biome")
        self.assertFalse(any(op == "interact" for op, _ in world.calls))

    def test_frog_goal_needs_swamp_but_not_end(self):
        world = WaveAWorld(items={"lead": 1, "tadpole_bucket": 1})
        _, state = world.session()
        goal = "leash_all_frog_variants"
        completed = ("minecraft:husbandry/tadpole_in_a_bucket",)
        self.assertNotIn(goal, _ready_steps(state, goal, completed))
        memo_for(state).record_biome("swamp", pos=[8, 64, 0])
        self.assertIn(goal, _ready_steps(state, goal, completed))

    def test_archaeology_only_island_brushes_more_sherds_after_salvage_advancement(self):
        table = (-2, 64, 0)
        loot = {(1, 64, 0): "archer_pottery_sherd", (1, 64, 1): "prize_pottery_sherd",
                (1, 64, -1): "miner_pottery_sherd"}
        blocks = {**_flat(-4, 4, -4, 4), table: "crafting_table", **dict.fromkeys(loot, "suspicious_sand")}
        completed = "minecraft:adventure/salvage_sherd"
        world = WaveAWorld(blocks=blocks, items={"brush": 1, "skull_pottery_sherd": 1},
                           adv_snapshot={"advancements": [{"id": completed, "status": "completed"}]})

        def brush(w, item, target):
            self.assertEqual(item, "brush")
            pos = tuple(target["pos"])
            self.assertEqual(w.blocks[pos], "suspicious_sand")
            w.blocks[pos] = "sand"
            w.items[loot[pos]] = 1
            return {"used": item}

        world.on_use_item = brush
        ex, state = world.session()
        goal = "craft_decorated_pot_using_only_sherds"
        self.assertNotIn(goal, _ready_steps(state, goal, (completed,)))
        memo_for(state).record_landmark("archaeology", next(iter(loot)))
        self.assertIn(goal, _ready_steps(state, goal, (completed,)))
        drive(DecoratedPotSherds(), ex, state)
        self.assertEqual(state.count("decorated_pot"), 1)
        self.assertEqual({tuple(req["target"]["pos"]) for op, req in world.calls if op == "use_item"}, set(loot))
        self.assertFalse(any(op == "dig" and tuple(req["pos"]) in loot for op, req in world.calls))
