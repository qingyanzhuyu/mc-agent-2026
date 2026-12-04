import unittest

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
