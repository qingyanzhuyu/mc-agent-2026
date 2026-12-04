import unittest
from unittest.mock import patch

from mcagent.runtime import EnvBlocked
from mcagent.skills import lava_expedition, lava_mine_route

from mcagent.skills.nether import MineObsidian
from mcagent.skills.sightline import block_cell
from mcagent.skills.testing import drive
from mcagent.skills.world_memo import memo_for
from tests.test_iron_lava import ExpeditionWorld


class ExpeditionCastingWorld(ExpeditionWorld):
    passive_dig_drops = frozenset({"obsidian"})

    def __init__(self):
        self.sources = [(34 + i * 2, -60, 0) for i in range(10)]
        super().__init__((0, -59, 0), self.sources[0], diamond_pickaxe=1, bucket=1, water_bucket=1)
        for x, y, z in self.sources:
            self.blocks[x, y, z] = "lava"
            self.blocks[x, y + 1, z] = self.blocks[x, y + 2, z] = "air"
        # The bank provides a supported, dry upper lip beside each source.
        for x in range(32, 54):
            self.open_stance((x, -59, 1))
        self.water = None

    def find_blocks(self, types=None, **_):
        if block_cell(self.st["pos"])[0] < 26:
            return {"blocks": []}
        return {"blocks": [{"pos": p, **self.get_block(p)} for p in self.sources
                           if self.blocks[p] in (types or ())]}

    def interact(self, pos=None, entity_id=None, item=None, *, stop_on=None):
        p = tuple(pos)
        self.calls.append(("interact", {"pos": pos, "item": item}))
        if item == "water_bucket":
            assert self.water is None and self.get_block(p)["name"] == "air", p
            self.water = p
            self.items.update(water_bucket=0, bucket=2)
            self.blocks[p] = "water"
            for source in self.sources:
                if self.blocks[source] == "lava" and sum(abs(a - b) for a, b in zip(p, source)) <= 2:
                    self.blocks[source] = "obsidian"
        else:
            assert item == "bucket" and p == self.water, p
            self.water = None
            self.blocks[p] = "air"
            self.items.update(water_bucket=1, bucket=1)
        return {"target": list(p), "changed": True}


class ObsidianExpeditionTests(unittest.TestCase):
    def test_casts_remembered_lava_and_collects_portal_stock(self):
        world = ExpeditionCastingWorld()
        ex, state = world.session()
        memo_for(state).record_seen("lava_source", "lava", world.source)

        records = drive(MineObsidian(count=10), ex, state, max_steps=650)

        self.assertEqual(state.count("obsidian"), 10)
        self.assertEqual(state.count("water_bucket"), 1)
        casts = [q["item"] for op, q in world.calls if op == "interact"]
        self.assertEqual(casts, ["water_bucket", "bucket"] * (len(casts) // 2))
        self.assertGreater(len(casts), 2)
        mined = {tuple(r["pos"]) for r in records if r["op"] == "dig" and r.get("item") == "obsidian"}
        self.assertEqual(mined, set(world.sources))

    def recorded_casting_world(self):
        world = ExpeditionCastingWorld()
        route = [(x, -59, 0) for x in range(30)]
        for cell in route:
            world.open_stance(cell)
        ex, state = world.session()
        memo = memo_for(state)
        memo.set_mine_shaft(route[0], lowest_pos=route[-1], route=route)
        memo.record_seen("lava_source", "lava", world.source)
        return world, ex, state, memo

    def test_two_misses_cut_from_last_reachable_tread_and_cast(self):
        world, ex, state, _ = self.recorded_casting_world()
        misses = []

        def step(ex, state, pos, **_):
            if block_cell(pos) == (2, -59, 0):
                misses.append(block_cell(state.pos))
                yield {"op": "control", "result": {"pos": state.pos}}
            else:
                yield {"op": "move_to", "result": ex.move_to(pos=pos, rng=0)}

        with (patch.object(lava_mine_route.nav_control, "available", return_value=True),
              patch.object(lava_mine_route.nav_control, "control_step_to", step),
              patch.object(lava_mine_route, "sleep")):
            drive(MineObsidian(), ex, state, max_steps=400)
        self.assertEqual(misses, [(1, -59, 0), (1, -59, 0)])
        first_cut = next(q for op, q in world.calls if op == "dig")
        self.assertIn(tuple(first_cut["pos"]), {(1, y, z) for y in (-59, -58) for z in (-1, 1)})
        self.assertEqual(world.blocks[1, -60, 0], "stone")
        self.assertGreaterEqual(state.count("obsidian"), 1)
        self.assertEqual(state.count("water_bucket"), 1)

    def test_third_failure_in_rolling_window_skips_to_other_memo_source(self):
        world, ex, state, memo = self.recorded_casting_world()
        alternate = world.sources[1]
        memo.record_seen("lava_source", "lava", alternate)
        # The only exit from the initial tread is the recorded edge; the
        # recovery cutter cannot use that edge after a two-miss quarantine.
        for x, z in ((-1, 0), (0, -1), (0, 1)):
            for y in (-59, -58):
                world.blocks[x, y, z] = "bedrock"
        attempts = 0

        def step(ex, state, pos, **_):
            nonlocal attempts
            if block_cell(pos) == (1, -59, 0):
                attempts += 1
                if attempts <= 8:
                    yield {"op": "control", "result": {"pos": state.pos}}
                    return
            yield {"op": "move_to", "result": ex.move_to(pos=pos, rng=0)}

        now = 100.0
        with (patch.object(lava_mine_route.nav_control, "available", return_value=True),
              patch.object(lava_mine_route.nav_control, "control_step_to", step),
              patch.object(lava_mine_route, "sleep"),
              patch.object(lava_expedition, "monotonic", side_effect=lambda: now)):
            for now in (100.0, 500.0, 701.0):
                with self.assertRaises(EnvBlocked):
                    drive(MineObsidian(), ex, state)
                self.assertFalse(lava_expedition.expedition_cooling(memo, world.source))
            now = 702.0
            drive(MineObsidian(), ex, state, max_steps=400)
        self.assertEqual(attempts, 9)
        self.assertTrue(lava_expedition.expedition_cooling(memo, world.source))
        self.assertFalse(lava_expedition.expedition_cooling(memo, alternate))
        self.assertGreaterEqual(state.count("obsidian"), 1)
