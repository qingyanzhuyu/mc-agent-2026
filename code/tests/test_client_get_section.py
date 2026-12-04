"""v1.3.27 /get_section：批量查块整段快路只收能原样还原 /get_block 的格，出错退回逐格。"""
from collections import Counter
from math import floor
import unittest

from mcagent.client import ApiError, Client, Config


def rle(names):
    palette, data = [], []
    for n in names:
        if n not in palette:
            palette.append(n)
        i = palette.index(n)
        if data and data[-1][0] == i:
            data[-1][1] += 1
        else:
            data.append([i, 1])
    return palette, data


def bind_sections(world, state, *, unloaded=False):
    from mcagent.skills.terrain_view import TerrainView

    reads = []

    def get_section(*, section):
        reads.append(section)
        if unloaded:
            raise ApiError("not_loaded")
        x, y, z = (i * 16 for i in section)
        palette, data = rle(world.get_block((a, b, c))["name"]
                            for b in range(y, y + 16) for c in range(z, z + 16) for a in range(x, x + 16))
        return dict(origin=[x, y, z], order="yzx", encoding="rle", palette=palette, data=data)

    world.get_section = get_section
    world.supports = lambda _: True
    state.terrain_view = TerrainView(world)
    return reads


class GetSectionBatchTests(unittest.TestCase):
    def setUp(self):
        self.blocks = {}
        self.reads = Counter()
        self.sections = Counter()
        self.section_error = None
        self.supported = True
        self.client = Client(Config("http://example.invalid", "", "", block_cache_ttl_s=5))
        self.addCleanup(self.client.session.close)
        self.client._call = self.gateway

    def name_at(self, cell):
        return self.blocks.get(cell, "air" if cell[1] >= 64 else "stone")

    def gateway(self, path, body=None, method="POST", timeout=30):
        route = path.lstrip("/")
        if route == "get_block":
            cell = tuple(map(floor, body["pos"]))
            self.reads[cell] += 1
            n = self.name_at(cell)
            return {"name": n, "pos": list(cell), "properties": {}, "diggable": n not in ("air", "bedrock"),
                    "hardness": {"air": 0.0, "bedrock": -1.0}.get(n, 1.5), "harvest_tool_ok": n not in ("air", "bedrock")}
        if route == "get_section":
            if not self.supported:
                raise ApiError("unknown_api", "no route", http=404)
            if self.section_error:
                raise self.section_error
            sec = (body["cx"], body["cy"], body["cz"])
            self.sections[sec] += 1
            ox, oy, oz = (v * 16 for v in sec)
            names = []
            for dy in range(16):
                for dz in range(16):
                    for dx in range(16):
                        names.append(self.name_at((ox + dx, oy + dy, oz + dz)))
            palette, data = rle(names)
            return {"section": list(sec), "origin": [ox, oy, oz], "order": "yzx", "encoding": "rle",
                    "palette": palette, "data": data}
        raise AssertionError(route)

    def cells(self):
        # 一段空气、石头和基岩，另一段只有两格空气；没有位置时石头必须逐格。
        air = [(x, 66, z) for x in range(4) for z in range(2)]
        stone = [(x, 64, 3) for x in range(4)]
        for c in stone:
            self.blocks[c] = "stone"
        self.blocks[(5, 66, 5)] = "bedrock"
        return air + stone + [(5, 66, 5), (20, 66, 0), (21, 66, 0)]

    def test_section_fills_exact_cells_and_rest_go_per_cell(self):
        cells = self.cells()
        out = self.client.get_blocks_batch(cells, max_workers=1)
        self.assertEqual(self.sections, Counter({(0, 4, 0): 1, (1, 4, 0): 1}))
        per_cell = {c for c, n in self.reads.items() if n}
        self.assertEqual(per_cell, {(x, 64, 3) for x in range(4)})
        for c in cells:
            self.assertEqual(out[c]["name"], self.name_at(c))
        self.assertEqual(out[(0, 66, 0)], {"name": "air", "pos": [0, 66, 0], "properties": {}, "diggable": False,
                                           "hardness": 0.0, "harvest_tool_ok": False})
        self.assertEqual(out[(5, 66, 5)]["hardness"], -1.0)
        # 第二次全走缓存
        self.client.get_blocks_batch(cells, max_workers=1)
        self.assertEqual(sum(self.sections.values()), 2)
        self.assertEqual(sum(self.reads.values()), 4)

    def test_old_gateway_falls_back_and_stops_probing(self):
        self.supported = False
        cells = self.cells()
        out = self.client.get_blocks_batch(cells, max_workers=1, use_cache=False)
        self.assertEqual(len(out), len(cells))
        self.assertEqual(sum(self.reads.values()), len(cells))
        self.assertIs(self.client._route_support.get("get_section"), False)
        self.client.get_blocks_batch(cells, max_workers=1, use_cache=False)
        self.assertEqual(sum(self.reads.values()), 2 * len(cells))

    def test_errors_fall_back_per_cell(self):
        for err in (ApiError("rate_limited", "slow"), ApiError("out_of_range", "far"), RuntimeError("boom")):
            with self.subTest(err=err.__class__.__name__):
                self.reads.clear()
                self.section_error = err
                cells = self.cells()
                out = self.client.get_blocks_batch(cells, max_workers=1, use_cache=False)
                self.assertEqual({c: out[c]["name"] for c in cells}, {c: self.name_at(c) for c in cells})
                self.assertEqual(sum(self.reads.values()), len(cells))

    def test_edit_during_read_does_not_cache_stale_air(self):
        cells = self.cells()
        real = self.gateway

        def racing(path, body=None, *a, **kw):
            res = real(path, body, *a, **kw)
            if path.lstrip("/") == "get_section" and body["cx"] == 0:
                self.blocks[(0, 66, 0)] = "bedrock"
                self.client.invalidate_block_cache((0, 66, 0), radius=0)
            return res
        self.client._call = racing
        out = self.client.get_blocks_batch(cells, max_workers=1)
        self.assertEqual(out[(0, 66, 0)]["name"], "bedrock")
        self.client._call = real
        self.reads.clear()
        self.assertEqual(self.client.get_blocks_batch([(0, 66, 0)], max_workers=1)[(0, 66, 0)]["name"], "bedrock")
        self.assertFalse(self.reads)

    def test_dig_tool_and_attack_weapon_are_optional(self):
        sent = []
        self.client.action = lambda name, body=None, timeout=None, **kw: sent.append((name, body)) or {}
        self.client._block_action = lambda name, body, pos, **kw: sent.append((name, body)) or {}
        self.client.dig([1, 2, 3])
        self.client.dig([1, 2, 3], tool="shears")
        self.client.attack(7)
        self.client.attack(7, weapon="hand")
        self.assertNotIn("tool", sent[0][1])
        self.assertEqual(sent[1][1]["tool"], "shears")
        self.assertNotIn("weapon", sent[2][1])
        self.assertEqual(sent[3][1]["weapon"], "hand")


if __name__ == "__main__":
    unittest.main()
