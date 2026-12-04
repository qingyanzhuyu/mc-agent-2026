"""Offline wire-contract tests for TerrainView and Client's section fast path."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from itertools import groupby, product
from math import dist, floor
from random import Random
from threading import Event, Lock
import unittest

from mcagent.client import ApiError, Client, Config
from mcagent.loop.tape import ReplayClient
from mcagent.runtime import Executor, SafetyMonitor, State
from mcagent.skills.block_table import BLOCK_TABLE
from mcagent.skills.observations import observe_block
from mcagent.skills.voxel_cache import voxel_cache_for


# Independent fixture from upstream minecraft-data pc/1.21.11 and session.js
# get_block/cropInfo, not the table used to synthesize Client's section results.
_BLOCKS = {
    "stone": (1.5, True, {}),
    "water": (100.0, True, {"level": 7}),
    "oak_log": (2.0, True, {"axis": "x"}),
    "air": (0.0, False, {}),
    "bedrock": (-1.0, False, {}),
    "sand": (0.5, True, {}),
    "lava": (100.0, True, {"level": 3}),
    "wheat": (0.0, True, {"age": 7}),
}


def _section_of(cell):
    return tuple(axis // 16 for axis in cell)


class _Clock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


class _Gateway:
    def __init__(self):
        self.position = [0.5, 64.0, 0.5]
        self.motion = {}
        self.dimension = "overworld"
        self.blocks = {}
        self.properties = {}
        self.section_names = {}
        self.sections = Counter()
        self.reads = Counter()
        self.lock = Lock()
        self.section_errors = {}
        self.mutate_section = None
        self.on_section = None
        self.unloaded = set()
        self.auto_place = None

    def name_at(self, cell):
        return self.blocks.get(cell, "air")

    def block_at(self, cell):
        if cell in self.unloaded:
            raise ApiError("not_loaded", "chunk not loaded")
        name = self.name_at(cell)
        hardness, diggable, default_props = _BLOCKS[name]
        props = dict(self.properties.get(cell, default_props))
        # Mineflayer canDigBlock tests block center against the bot's eye,
        # regardless of the selected tool. The name of the wire field is historical.
        center = tuple(axis + 0.5 for axis in cell)
        x, y, z = self.position
        result = {"name": name, "pos": list(cell), "properties": props,
                  "diggable": diggable, "hardness": hardness,
                  "harvest_tool_ok": diggable and dist(center, (x, y + 1.65, z)) <= 5.1}
        if name == "wheat":
            result.update(growth=[props["age"], 7], mature=props["age"] == 7)
        return result

    def section_at(self, section):
        ox, oy, oz = origin = tuple(axis * 16 for axis in section)
        names = []
        for dy, dz, dx in product(range(16), repeat=3):
            cell = (ox + dx, oy + dy, oz + dz)
            names.append(self.section_names.get(cell, self.name_at(cell)))
        palette = list(dict.fromkeys(names))
        data = [[palette.index(name), sum(1 for _ in run)] for name, run in groupby(names)]
        occluded = names.count("occluded")
        result = {"section": list(section), "origin": list(origin), "size": [16, 16, 16],
                  "order": "yzx", "encoding": "rle", "palette": palette, "data": data,
                  "stats": {"visible": len(names) - occluded, "occluded": occluded, "runs": len(data)}}
        if self.mutate_section is not None:
            self.mutate_section(result)
        return result

    @staticmethod
    def _cell(body):
        pos = body["pos"] if "pos" in body else (body["x"], body["y"], body["z"])
        return tuple(map(floor, pos))

    def __call__(self, path, body=None, method="POST", timeout=30):
        route = path.lstrip("/")
        if route == "status":
            return {"username": "TerrainBot", "server": "test", "dimension": self.dimension,
                    "pos": list(self.position), "health": 20, "food": 20, "ready": True, "alive": True,
                    **self.motion}
        if route == "events":
            return {"events": [], "last_seq": 0}
        if route == "stop":
            return {"stopped": True, "action": None}
        if route == "inventory":
            return {"items": []}
        if route == "get_block":
            cell = self._cell(body)
            with self.lock:
                self.reads[cell] += 1
            return self.block_at(cell)
        if route == "get_section":
            section = (body["cx"], body["cy"], body["cz"])
            if body.get("encoding", "rle") != "rle":
                raise AssertionError("expected yzx/RLE section request")
            with self.lock:
                self.sections[section] += 1
            if self.on_section is not None:
                self.on_section()
            if section in self.section_errors:
                raise self.section_errors[section]
            return self.section_at(section)
        if route == "dig":
            cell = self._cell(body)
            dug = self.name_at(cell)
            self.blocks[cell] = "air"
            return {"dug": dug, "dig_ms": 100, "tool": "stone_pickaxe", "gained": {}}
        if route == "place":
            cell = self._cell(body) if "pos" in body or "x" in body else self.auto_place
            self.blocks[cell] = body["item"]
            return {"placed": body["item"], "pos": list(cell), "sneaked": False}
        raise AssertionError(f"unexpected offline route: {route}")


class TerrainViewTests(unittest.TestCase):
    def make_client(self, *, status=True):
        gateway = _Gateway()
        clock = _Clock()
        client = Client(Config("http://example.invalid", "", "", max_rps=100000,
                               block_cache_ttl_s=15), log=lambda _: None)
        self.addCleanup(client.session.close)
        client._call = gateway
        client.terrain_view = type(client.terrain_view)(client, clock=clock)
        if status:
            client.status()
        return client, client.terrain_view, gateway, clock

    def test_static_block_table_tool_tiers_and_flags(self):
        self.assertEqual([BLOCK_TABLE[name].min_pickaxe for name in ("stone", "iron_ore", "diamond_ore", "obsidian")],
                         ["wooden", "stone", "iron", "diamond"])
        self.assertFalse(BLOCK_TABLE["bedrock"].diggable)
        self.assertTrue(BLOCK_TABLE["water"].has_states)
        self.assertTrue(BLOCK_TABLE["oak_log"].has_states)
        self.assertTrue(BLOCK_TABLE["air"].transparent)
        self.assertTrue(BLOCK_TABLE["sand"].falling)
        self.assertTrue(BLOCK_TABLE["white_concrete_powder"].falling)
        self.assertTrue(BLOCK_TABLE["lava"].danger)

    def test_section_samples_block_table_and_predicates(self):
        _, view, gateway, _ = self.make_client()
        rows = [
            ("stone", True, False, False),
            ("water", False, True, False),
            ("oak_log", True, False, False),
            ("air", False, False, True),
            ("bedrock", True, False, False),
            ("sand", True, False, False),
            ("lava", False, True, False),
        ]
        cells = [(-1 - i, 67 + i, -2 - i) for i in range(len(rows))]
        gateway.blocks.update(zip(cells, (row[0] for row in rows)))
        view.prefetch(cells)
        for cell, (name, solid, fluid, air) in zip(cells, rows):
            with self.subTest(name=name):
                hardness, diggable, _ = _BLOCKS[name]
                block = view.block(cell)
                self.assertEqual(view.name(cell), name)
                self.assertEqual(block["name"], name)
                self.assertEqual(block["pos"], list(cell))
                self.assertEqual(block["hardness"], hardness)
                self.assertIs(block["diggable"], diggable)
                self.assertIs(view.is_solid(cell), solid)
                self.assertIs(view.is_fluid(cell), fluid)
                self.assertIs(view.is_air(cell), air)
                if solid or air:
                    self.assertIs(view.is_passable(cell), air)
        self.assertIs(view.is_danger(cells[-1]), True)  # lava
        self.assertIs(view.is_danger(cells[3]), False)  # air
        self.assertEqual(gateway.sections, {_section_of(cells[0]): 1})
        self.assertFalse(gateway.reads)

    def test_occluded_is_solid_but_neither_hidden_nor_unknown_identity_is_guessed(self):
        client, view, gateway, _ = self.make_client()
        buried, unknown, clear = (2, 65, 0), (3, 65, 0), (4, 65, 0)
        gateway.blocks[buried] = "stone"
        gateway.section_names.update({buried: "occluded", unknown: "unknown"})
        gateway.unloaded.add(unknown)
        view.prefetch((buried, unknown, clear))
        for cell in (buried, unknown):
            with self.subTest(cell=cell):
                self.assertIsNone(view.name(cell))
                self.assertEqual(view.block(cell), {})
                self.assertIs(view.is_air(cell), False)
                self.assertIs(view.is_passable(cell), False)
                self.assertIs(view.is_fluid(cell), False)
        self.assertIs(view.is_solid(buried), True)
        self.assertIsInstance(view.is_solid(unknown), bool)
        self.assertIsInstance(view.is_danger(unknown), bool)
        self.assertFalse(gateway.reads)
        expected = {buried: gateway.block_at(buried), unknown: {}, clear: gateway.block_at(clear)}
        self.assertEqual(client.get_blocks_batch(expected), expected)
        self.assertEqual(gateway.reads, {buried: 1, unknown: 1})
        stats = view.stats()
        self.assertEqual(stats["sections"], 1)
        self.assertGreater(stats["saved_block_reads"], 0)
        self.assertGreaterEqual(stats["fallback_block_reads"], 2)

    def test_stateful_section_blocks_do_not_claim_to_have_properties(self):
        client, view, gateway, _ = self.make_client()
        stateful = {(1, 65, 0): "oak_log", (2, 65, 0): "water", (3, 65, 0): "lava",
                    (4, 65, 0): "wheat"}
        gateway.blocks.update(stateful)
        view.prefetch(stateful)
        for cell, name in stateful.items():
            with self.subTest(name=name):
                block = view.block(cell)
                self.assertEqual(block["name"], name)
                self.assertIs(block["partial"], True)
                self.assertNotIn("properties", block)
                self.assertEqual(view.block(cell, need_props=True), {})
        self.assertFalse(gateway.reads)
        self.assertEqual(client.get_blocks_batch(stateful), {c: gateway.block_at(c) for c in stateful})
        self.assertEqual(gateway.reads, dict.fromkeys(stateful, 1))

    def test_harvest_uses_status_and_falls_back_inside_distance_band_or_after_staleness(self):
        client, view, gateway, clock = self.make_client()
        near, band, far, stale = (1, 65, 0), (5, 65, 0), (9, 65, 0), (2, 65, 0)
        gateway.blocks.update(dict.fromkeys((near, band, far, stale), "stone"))
        self.assertIs(client.get_block(near)["harvest_tool_ok"], True)
        self.assertIs(client.get_block(far)["harvest_tool_ok"], False)
        self.assertEqual(gateway.sections, {_section_of(near): 1})
        self.assertFalse(gateway.reads)

        self.assertIs(view.block(band)["partial"], True)
        self.assertEqual(client.get_block(band), gateway.block_at(band))
        self.assertEqual(gateway.reads, {band: 1})

        clock.advance(2.1)
        gateway.position = [32.5, 64.0, 0.5]  # old status would say in reach
        self.assertIs(view.block(stale)["partial"], True)
        self.assertEqual(client.get_block(stale), gateway.block_at(stale))
        self.assertEqual(gateway.reads, {band: 1, stale: 1})
        self.assertEqual(gateway.sections, {_section_of(near): 1})

    def test_missing_position_falls_back_only_for_diggable_cells(self):
        client, view, gateway, _ = self.make_client(status=False)
        stone, bedrock = (1, 65, 0), (2, 65, 0)
        gateway.blocks.update({stone: "stone", bedrock: "bedrock"})
        view.prefetch((stone, bedrock))
        self.assertIs(view.block(stone)["partial"], True)
        self.assertEqual(client.get_blocks_batch((stone, bedrock)),
                         {c: gateway.block_at(c) for c in (stone, bedrock)})
        self.assertEqual(gateway.reads, {stone: 1})

    def test_status_dimension_change_discards_cached_section(self):
        client, view, gateway, _ = self.make_client()
        cell = (1, 65, 0)
        gateway.blocks[cell] = "stone"
        self.assertEqual(view.name(cell), "stone")
        gateway.dimension = "the_nether"
        gateway.blocks[cell] = "bedrock"
        client.status()
        self.assertEqual(view.name(cell), "bedrock")
        self.assertEqual(gateway.sections, {_section_of(cell): 2})

    def test_successful_dig_and_auto_place_patch_warm_section(self):
        client, view, gateway, _ = self.make_client()
        dug, placed = (1, 65, 0), (2, 65, 0)
        gateway.blocks[dug] = "stone"
        gateway.auto_place = placed
        view.prefetch((dug, placed))
        self.assertEqual(view.name(dug), "stone")
        self.assertTrue(view.is_air(placed))

        self.assertEqual(client.dig(dug)["dug"], "stone")
        self.assertTrue(view.is_air(dug))
        self.assertEqual(client.get_block(dug), gateway.block_at(dug))
        receipt = client.place("stone")
        self.assertEqual((receipt["placed"], receipt["pos"]), ("stone", list(placed)))
        self.assertEqual(view.name(placed), "stone")
        self.assertEqual(client.get_block(placed), gateway.block_at(placed))

        self.assertEqual(gateway.sections, {_section_of(dug): 1})
        self.assertFalse(gateway.reads)

    def test_digging_support_invalidates_observed_falling_column_across_boundary(self):
        client, view, gateway, _ = self.make_client()
        support, base, crown = (2, 63, 0), (2, 64, 0), (2, 70, 0)
        gateway.blocks[support] = "stone"
        gateway.blocks.update({(2, y, 0): "sand" for y in range(base[1], crown[1] + 1)})
        view.prefetch((support, base, crown))
        self.assertEqual(view.name(base), "sand")
        self.assertEqual(view.name(crown), "sand")
        self.assertEqual(gateway.sections[_section_of(crown)], 1)

        client.dig(support)
        gateway.blocks[support], gateway.blocks[crown] = "sand", "air"  # column dropped
        self.assertIs(view.is_air(crown), True)
        self.assertEqual(gateway.sections[_section_of(crown)], 2)

    def test_cell_ttl_expires_from_sample_time_and_resamples_its_section(self):
        for name, ttl in (("sand", 1.5), ("air", 5.0), ("stone", 15.0)):
            with self.subTest(name=name):
                _, view, gateway, clock = self.make_client()
                cell, neighbor = (1, 65, 0), (2, 65, 0)
                gateway.blocks.update({cell: name, neighbor: "bedrock"})
                view.prefetch((cell, neighbor))
                gateway.blocks.update({cell: "bedrock", neighbor: "air"})

                clock.advance(ttl - 0.1)
                self.assertEqual(view.name(cell), name)
                self.assertEqual(view.name(neighbor), "bedrock")
                self.assertEqual(gateway.sections, {_section_of(cell): 1})
                clock.advance(0.2)
                self.assertEqual(view.name(cell), "bedrock")
                self.assertEqual(view.name(neighbor), "air")
                self.assertEqual(gateway.sections, {_section_of(cell): 2})
                self.assertFalse(gateway.reads)

    def test_forced_single_reads_bypass_sections_and_uncached_batch_resamples(self):
        client, view, gateway, _ = self.make_client()
        cells = [(x, 65, 0) for x in range(8)]
        first, second = cells[:2]
        view.prefetch(cells)
        gateway.blocks.update(dict.fromkeys(cells, "bedrock"))
        self.assertEqual(client.get_block(first, use_cache=False), gateway.block_at(first))
        self.assertEqual(view.name(first), "air")
        self.assertEqual(client.get_block(second, max_age_s=0), gateway.block_at(second))
        self.assertEqual(client.get_block(second), gateway.block_at(second))
        self.assertEqual(gateway.reads, {first: 1, second: 1})
        self.assertEqual(gateway.sections, {_section_of(first): 1})

        self.assertEqual(client.get_blocks_batch(cells, use_cache=False),
                         {cell: gateway.block_at(cell) for cell in cells})
        self.assertEqual(gateway.sections, {_section_of(first): 2})
        self.assertEqual(gateway.reads, {first: 1, second: 1})

    def test_section_attempt_budget_falls_back_and_recovers(self):
        client, _, gateway, clock = self.make_client()
        cells = [(16 * cx, 65, 16 * cz) for cx, cz in product(range(-2, 3), range(-2, 2))]
        gateway.section_errors.update({_section_of(cell): ApiError("not_loaded", "no section")
                                       for cell in cells[::3]})
        for cell in cells:
            self.assertEqual(client.get_block(cell), gateway.block_at(cell))
        attempts = sum(gateway.sections.values())
        self.assertEqual(attempts, 15)
        failed_attempts = sum(gateway.sections[sec] for sec in gateway.section_errors)
        self.assertGreater(failed_attempts, 0)
        self.assertEqual(sum(gateway.reads.values()), len(cells) - attempts + failed_attempts)

        clock.advance(1.1)
        new_cell = (48, 65, 0)
        self.assertEqual(client.get_block(new_cell), gateway.block_at(new_cell))
        self.assertEqual(gateway.sections[_section_of(new_cell)], 1)
        self.assertEqual(gateway.reads[new_cell], 0)

    def test_gateway_rate_error_honors_retry_after_and_falls_back_per_cell(self):
        client, _, gateway, clock = self.make_client()
        first, during, resumed = (0, 65, 0), (16, 65, 0), (32, 65, 0)
        gateway.section_errors[_section_of(first)] = ApiError(
            "rate_limited", "slow down", {"retry_after_ms": 2500}, http=429)
        self.assertEqual(client.get_block(first), gateway.block_at(first))

        clock.advance(2.4)
        self.assertEqual(client.get_block(during), gateway.block_at(during))
        self.assertEqual(gateway.sections, {_section_of(first): 1})
        self.assertEqual(gateway.reads, {first: 1, during: 1})

        clock.advance(0.2)
        self.assertEqual(client.get_block(resumed), gateway.block_at(resumed))
        self.assertEqual(gateway.sections[_section_of(resumed)], 1)
        self.assertEqual(gateway.reads[resumed], 0)

    def test_concurrent_reads_of_distinct_cells_share_one_inflight_section(self):
        client, _, gateway, _ = self.make_client()
        first, second = (1, 65, 0), (2, 65, 0)
        gateway.blocks[second] = "bedrock"
        entered, release, second_started = Event(), Event(), Event()

        def hold_section():
            entered.set()
            if not release.wait(5):
                raise AssertionError("timed out releasing fake section response")

        def read_second():
            second_started.set()
            return client.get_block(second)

        gateway.on_section = hold_section
        with ThreadPoolExecutor(max_workers=2) as pool:
            try:
                a = pool.submit(client.get_block, first)
                self.assertTrue(entered.wait(5), "first section request did not arrive")
                b = pool.submit(read_second)
                self.assertTrue(second_started.wait(5), "second reader did not start")
                with self.assertRaises(TimeoutError):
                    b.result(timeout=0.1)
            finally:
                release.set()
            self.assertEqual(a.result(timeout=5), gateway.block_at(first))
            self.assertEqual(b.result(timeout=5), gateway.block_at(second))
        self.assertEqual(gateway.sections, {_section_of(first): 1})
        self.assertFalse(gateway.reads)

    def test_malformed_sections_fall_back_without_accepting_synthetic_cells(self):
        corruptions = {
            "missing origin": lambda res: res.pop("origin"),
            "wrong origin": lambda res: res.update(origin=[0, 0, 0]),
            "wrong order": lambda res: res.update(order="xyz"),
            "short run": lambda res: res.update(data=[[0, 4095]]),
            "overlong run": lambda res: res.update(data=[[0, 4097]]),
            "negative palette index": lambda res: res.update(data=[[-1, 4096]]),
            "zero-length run": lambda res: res.update(data=[[0, 0], [0, 4096]]),
        }
        cells = [(x, 65, 0) for x in range(7)]
        for name, corrupt in corruptions.items():
            with self.subTest(name=name):
                client, _, gateway, _ = self.make_client()
                gateway.mutate_section = corrupt
                expected = {cell: gateway.block_at(cell) for cell in cells}
                self.assertEqual(client.get_blocks_batch(cells), expected)
                self.assertGreater(gateway.sections[_section_of(cells[0])], 0)
                self.assertEqual(gateway.reads, dict.fromkeys(cells, 1))

    def test_failed_section_only_falls_back_for_affected_cells(self):
        client, _, gateway, _ = self.make_client()
        failed = [(x, 65, 0) for x in range(16, 24)]
        healthy = [(x, 65, 0) for x in range(8)]
        gateway.section_errors[_section_of(failed[0])] = ApiError("not_loaded", "no section")
        gateway.unloaded.add(failed[-1])
        expected = {cell: gateway.block_at(cell) for cell in healthy + failed[:-1]}
        expected[failed[-1]] = {}
        self.assertEqual(client.get_blocks_batch(failed + healthy), expected)
        self.assertGreater(gateway.sections[_section_of(failed[0])], 0)
        self.assertEqual(gateway.sections[_section_of(healthy[0])], 1)
        self.assertEqual(gateway.reads, dict.fromkeys(failed, 1))

    def test_name_only_observation_does_not_cache_invented_properties(self):
        client, _, gateway, _ = self.make_client()
        state = State()
        state.set_status(client.status())
        ex = Executor(client, state)
        cell = (1, 65, 0)
        gateway.blocks[cell] = "oak_log"
        partial = observe_block(ex, cell, require_snapshot=False)
        self.assertEqual(partial["name"], "oak_log")
        self.assertIs(partial["partial"], True)
        self.assertFalse(gateway.reads)

        expected = {cell: gateway.block_at(cell)}
        self.assertEqual(voxel_cache_for(state).get_blocks_batch(client, (cell,)), expected)
        self.assertEqual(observe_block(ex, cell), expected[cell])
        self.assertEqual(gateway.reads, {cell: 1})

    def test_fall_probe_reuses_fresh_section_but_preserves_landing_properties(self):
        client, _, gateway, clock = self.make_client(status=False)
        state = State()
        ex = Executor(client, state)
        monitor = SafetyMonitor(client, state, ex)
        gateway.position = [4.9, 63.0, 4.5]
        gateway.motion = {"on_ground": False, "velocity": [0.0, -0.3, 0.0]}
        landing = (5, 59, 4)
        gateway.blocks[landing] = "water"
        state.refresh_status(client, max_age_s=0)
        monitor._check_support()
        self.assertFalse(state.get_support().get("risk"))
        self.assertEqual(gateway.sections, {_section_of(landing): 1})
        self.assertEqual(gateway.reads, {landing: 1})

        clock.advance(0.2)
        gateway.blocks.pop(landing)
        state.refresh_status(client, max_age_s=0)
        monitor._check_support()
        self.assertIn("脚下连续空气", state.get_support()["risk"])
        self.assertEqual(gateway.sections, {_section_of(landing): 2, _section_of((4, 47, 4)): 1})
        self.assertEqual(gateway.reads, {landing: 1})

    def test_monitor_reuses_recent_section_while_moving_then_refreshes(self):
        client, _, gateway, clock = self.make_client(status=False)
        state = State()
        monitor = SafetyMonitor(client, state, Executor(client, state))
        gateway.position = [4.5, 63.0, 4.5]
        gateway.motion = {"on_ground": False, "velocity": [4.0, 0.0, 0.0]}
        gateway.blocks[(4, 62, 4)] = "stone"
        under_next = (5, 62, 4)
        section = _section_of(under_next)

        self.assertIsNone(monitor.tick(force_status=True))
        self.assertEqual(gateway.sections, {section: 1})
        clock.advance(0.25)
        gateway.position = [5.5, 63.0, 4.5]
        self.assertIsNone(monitor.tick(force_status=True))
        self.assertEqual(state.get_support()["block"]["name"], "air")
        self.assertEqual(gateway.sections, {section: 1})

        clock.advance(0.25)
        gateway.blocks[under_next] = "stone"
        self.assertIsNone(monitor.tick(force_status=True))
        self.assertEqual(state.get_support()["block"]["name"], "stone")
        self.assertEqual(gateway.sections, {section: 2})
        self.assertFalse(gateway.reads)

    def test_monitor_refreshes_every_probe_after_switching_to_risky_state(self):
        for risk in ("void_guard", "near_void", "confirmed_fall"):
            with self.subTest(risk=risk):
                client, _, gateway, clock = self.make_client(status=False)
                state = State()
                monitor = SafetyMonitor(client, state, Executor(client, state, log=lambda _: None))
                gateway.position = [4.5, 63.0, 4.5]
                gateway.motion = {"on_ground": False, "velocity": [1.0, 0.0, 0.0]}
                under = (4, 62, 4)
                section = _section_of(under)
                gateway.blocks[under] = "stone"
                self.assertIsNone(monitor.tick(force_status=True))
                self.assertEqual(gateway.sections, {section: 1})

                del gateway.blocks[under]  # External change: no local invalidation.
                if risk == "confirmed_fall":
                    gateway.motion["velocity"] = [0.0, -0.3, 0.0]
                else:
                    state.set_risk_context(**{risk: True})
                for count in (2, 3):
                    clock.advance(0.25)
                    self.assertEqual((monitor.tick(force_status=True) or {}).get("kind"), "void_risk")
                    expected = {section: count}
                    if risk == "confirmed_fall":
                        expected[_section_of((4, 47, 4))] = count - 1
                    self.assertEqual(gateway.sections, expected)

    def test_monitor_sees_local_dig_and_place_inside_the_section_window(self):
        client, _, gateway, clock = self.make_client(status=False)
        state = State()
        ex = Executor(client, state)
        monitor = SafetyMonitor(client, state, ex)
        gateway.position = [4.5, 63.0, 4.5]
        gateway.motion = {"on_ground": False, "velocity": [1.0, 0.0, 0.0]}
        under = (4, 62, 4)
        gateway.blocks[under] = "stone"
        monitor.tick(force_status=True)
        self.assertEqual(state.get_support()["block"]["name"], "stone")

        clock.advance(0.125)
        ex.dig(under, collect=False)
        monitor.tick(force_status=True)
        self.assertEqual(state.get_support()["block"]["name"], "air")

        clock.advance(0.125)
        ex.place("stone", under)
        monitor.tick(force_status=True)
        self.assertEqual(state.get_support()["block"]["name"], "stone")

    def test_replay_with_no_section_does_not_consume_the_per_cell_response(self):
        gateway = _Gateway()
        cell = (1, 65, 0)
        expected = gateway.block_at(cell)
        tape = [
            {"path": "status", "result": gateway("status")},
            {"path": "get_block", "result": expected},
        ]
        client = ReplayClient(tape)
        self.addCleanup(client.session.close)
        client.status()
        self.assertEqual(client.get_block(cell), expected)
        self.assertEqual(client.remaining, 0)

    def test_randomized_section_and_raw_get_block_are_field_for_field_equivalent(self):
        client, _, gateway, _ = self.make_client()
        rng = Random(485)
        names = tuple(_BLOCKS)
        sections = [(-1, 4, -1), (0, 4, 0), (1, -1, -1)]
        cells = []
        forced_reads = set()
        air_or_bedrock = set()
        for section in sections:
            ranges = [range(axis * 16, (axis + 1) * 16) for axis in section]
            sample = rng.sample(list(product(*ranges)), 48)
            cells.extend(sample)
            for index, cell in enumerate(sample):
                name = names[index] if index < len(names) else rng.choice(names)
                gateway.blocks[cell] = name
                if index == 0:
                    gateway.section_names[cell] = "occluded"
                    forced_reads.add(cell)
                elif name in {"water", "lava", "oak_log", "wheat"}:
                    forced_reads.add(cell)
                elif name in {"air", "bedrock"}:
                    air_or_bedrock.add(cell)
                if name in {"water", "lava"}:
                    gateway.properties[cell] = {"level": rng.randrange(16)}
                elif name == "oak_log":
                    gateway.properties[cell] = {"axis": rng.choice("xyz")}
                elif name == "wheat":
                    gateway.properties[cell] = {"age": rng.randrange(8)}
        rng.shuffle(cells)

        raw = {cell: client.get_block(cell, use_cache=False) for cell in cells}
        self.assertFalse(gateway.sections)
        self.assertEqual(gateway.reads, dict.fromkeys(cells, 1))
        batch = client.get_blocks_batch(cells)
        self.assertEqual(set(batch), set(raw))
        for cell in cells:
            with self.subTest(cell=cell, name=raw[cell]["name"]):
                self.assertEqual(batch[cell], raw[cell])
        self.assertEqual(gateway.sections, dict.fromkeys(sections, 1))
        self.assertTrue(all(gateway.reads[cell] == 2 for cell in forced_reads))
        self.assertTrue(all(gateway.reads[cell] == 1 for cell in air_or_bedrock))


if __name__ == "__main__":
    unittest.main()
