"""C-1554: unconfirmed cells must not stop diamond work; real hazards still must."""
import unittest
from unittest.mock import patch

from mcagent.skills.diamond import (
    MineDiamond, _NIGHT_HOSTILE_BLOCK, _diamond_night_work_blocker,
)
from mcagent.skills.diamond_site import _DescentRejection, _observe_excavation
from mcagent.skills.shelter_descent import CoveredMining
from mcagent.skills.testing import GridWorld, drive
from tests.test_client_get_section import bind_sections


class UnreadGridWorld(GridWorld):
    """GridWorld that reports designated cells as unread (empty block payload)."""

    def __init__(self, blocks=None, unread=(), pos=(0.5, 64.0, 0.5)):
        super().__init__(pos=pos, blocks=blocks)
        self.unread = set(unread)

    def get_block(self, pos):
        cell = tuple(pos)
        if cell in self.unread:
            return {}
        return super().get_block(cell)


class NightHostileIsolationTests(unittest.TestCase):
    """C-1554: only a closed observed component may waive the night hostile block."""
    ROOM = {
        (0, 63, 0): "stone", (0, 66, 0): "stone",
        (1, 64, 0): "stone", (1, 65, 0): "stone",
        (-1, 64, 0): "stone", (-1, 65, 0): "stone",
        (0, 64, 1): "stone", (0, 65, 1): "stone",
        (0, 64, -1): "stone", (0, 65, -1): "stone",
    }
    MOB = {"id": 7, "name": "zombie", "dist": 4.0, "pos": [4.5, 64.0, 0.5]}

    def world(self, *, sealed=True, bind=True, entities=None):
        blocks = dict(self.ROOM)
        if not sealed:
            blocks.pop((1, 64, 0))  # A one-block hole lets the mob walk to the shaft.
        world = GridWorld(pos=(0.5, 64.0, 0.5), blocks=blocks)
        mob = dict(self.MOB)
        world.st.update(dimension="overworld", is_day=False, time_of_day=15000, nearest_hostile=mob)
        rows = [mob] if entities is None else entities
        world.get_entities = lambda **_: {"entities": rows}
        ex, state = world.session()
        if bind:
            bind_sections(world, state)
        return world, ex, state

    def test_closed_component_releases_night_shaft(self):
        world, ex, state = self.world()
        with patch("mcagent.skills.diamond.card_hit") as hit:
            self.assertEqual(_diamond_night_work_blocker(ex, state, state.st), "")
        self.assertTrue(any(call.args[0] == "C-1554" for call in hit.call_args_list))

    def test_open_path_around_the_wall_keeps_blocking(self):
        world, ex, state = self.world(sealed=False)
        self.assertEqual(_diamond_night_work_blocker(ex, state, state.st), _NIGHT_HOSTILE_BLOCK)

    def test_unread_sections_keep_blocking(self):
        world, ex, state = self.world(bind=False)
        self.assertEqual(_diamond_night_work_blocker(ex, state, state.st), _NIGHT_HOSTILE_BLOCK)
        world, ex, state = self.world(bind=False)
        bind_sections(world, state, unloaded=True)
        self.assertEqual(_diamond_night_work_blocker(ex, state, state.st), _NIGHT_HOSTILE_BLOCK)

    def test_unread_mob_position_keeps_blocking(self):
        world, ex, state = self.world(entities=[])
        state.st["nearest_hostile"] = {"name": "zombie", "id": 7, "dist": 4.0}
        self.assertEqual(_diamond_night_work_blocker(ex, state, state.st), _NIGHT_HOSTILE_BLOCK)

    def test_hostile_beyond_eight_releases_night_shaft(self):
        for nearest, row in (
            ({"id": 7, "name": "zombie", "dist": 10.0},
             {"id": 7, "name": "zombie", "dist": 10.0, "pos": [10.5, 64.0, 0.5]}),
            ({"id": 7, "name": "zombie", "dist": 4.0, "pos": [10.5, 64.0, 0.5]},
             {"id": 7, "name": "zombie", "dist": 10.0, "pos": [10.5, 64.0, 0.5]}),
        ):
            with self.subTest(nearest=nearest):
                world, ex, state = self.world(sealed=False)
                state.st["nearest_hostile"] = dict(nearest)
                world.get_entities = lambda **_: {"entities": [dict(row)]}
                with patch("mcagent.skills.diamond.card_hit") as hit:
                    self.assertEqual(_diamond_night_work_blocker(ex, state, state.st), "")
                self.assertTrue(any(call.args[0] == "C-1554" for call in hit.call_args_list))


class ObserveExcavationUnreadTests(unittest.TestCase):
    ORIGIN = (0, 64, 0)
    LANDING = (1, 63, 0)
    CUTS = ((1, 63, 0), (1, 64, 0), (1, 65, 0))
    BASE = {
        (0, 63, 0): "stone",
        (1, 62, 0): "stone",
        (1, 63, 0): "stone",
        (1, 64, 0): "stone",
        (1, 65, 0): "stone",
        (1, 66, 0): "stone",
    }

    def test_unknown_ok_allows_unread_cuts_and_keeps_lava_veto(self):
        unread = set(self.CUTS)
        world = UnreadGridWorld(blocks=self.BASE, unread=unread)
        ex, state = world.session()
        self.assertIsNone(_observe_excavation(ex, self.ORIGIN, self.CUTS, (), landing=self.LANDING))
        observed = _observe_excavation(
            ex, self.ORIGIN, self.CUTS, (), landing=self.LANDING, rejected=_DescentRejection(),
            unknown_ok=True,
        )
        self.assertIsNotNone(observed)

        lava = {**self.BASE, (1, 64, 0): "lava"}
        world = UnreadGridWorld(blocks=lava, unread={(1, 63, 0), (1, 65, 0)})
        ex, state = world.session()
        self.assertIsNone(_observe_excavation(
            ex, self.ORIGIN, self.CUTS, (), landing=self.LANDING, rejected=_DescentRejection(),
            unknown_ok=True,
        ))


class DownStepUnconfirmedTests(unittest.TestCase):
    def run_down_step(self, strict_reason):
        world = GridWorld(pos=(0.5, 64.0, 0.5))
        ex, state = world.session()
        state.st.update(dimension="overworld", is_day=False, time_of_day=15000)
        origin = (0, 64, 0)
        seen = []

        def fake_observe(ex, origin, cuts, protected, *, landing=None, force=False, rejected=None,
                         repair=False, known_air=(), unknown_ok=False):
            if unknown_ok:
                return {cell: {"name": "stone"} for cell in cuts}
            if rejected is not None:
                rejected.reason = strict_reason
            return None

        def fake_cut(self, ex, state, origin, path, visited_columns, landing, prospect_lava, **kwargs):
            seen.append((landing, kwargs.get("unknown_ok"), kwargs.get("initial_observed")))
            return list(landing)
            yield

        def empty_fluids(*args, **kwargs):
            return None
            yield

        skill = MineDiamond(count=1)
        with patch("mcagent.skills.diamond._observe_excavation", fake_observe), \
                patch.object(MineDiamond, "_cut_descent", fake_cut), \
                patch("mcagent.skills.diamond.plug_descent_fluids", empty_fluids), \
                patch("mcagent.skills.diamond.card_hit") as hit:
            flow = skill._down_step(
                ex, state, origin, (origin,), set(), (1, 0), lambda *a, **k: None,
                recover_water=False,
            )
            step = None
            try:
                while True:
                    next(flow)
            except StopIteration as done:
                step = done.value
        return step, seen, hit

    def test_four_way_unread_rejection_retries_relaxed_and_cuts(self):
        step, seen, hit = self.run_down_step("unobserved")
        self.assertEqual(tuple(step), (1, 63, 0))
        self.assertEqual(len(seen), 1)
        landing, unknown_ok, observed = seen[0]
        self.assertEqual((landing, unknown_ok), ((1, 63, 0), True))
        self.assertEqual((observed.origin, observed.landing), ((0, 64, 0), (1, 63, 0)))
        self.assertTrue(any(call.args[0] == "C-1554" for call in hit.call_args_list))

    def test_true_fluid_veto_does_not_get_the_relaxed_retry(self):
        step, seen, hit = self.run_down_step("cut_fluid")
        self.assertIsNone(step)
        self.assertEqual(seen, [])
        self.assertFalse(any(call.args[0] == "C-1554" for call in hit.call_args_list))


class CoveredMiningRelaxedTests(unittest.TestCase):
    ORIGIN = (0, 64, 0)
    CUTS = ((1, 63, 0), (1, 64, 0), (1, 65, 0))
    BASE = {
        (0, 63, 0): "stone",
        (1, 62, 0): "stone",
        (1, 63, 0): "stone",
        (1, 64, 0): "stone",
        (1, 65, 0): "stone",
        (1, 66, 0): "stone",
        (2, 63, 0): "stone",
        (2, 65, 0): "stone",
        (1, 63, 1): "stone",
        (1, 64, 1): "stone",
        (1, 65, 1): "stone",
        (1, 63, -1): "stone",
        (1, 64, -1): "stone",
        (1, 65, -1): "stone",
    }

    def covered(self, world, *, reserved=()):
        ex, state = world.session()
        cover = CoveredMining.__new__(CoveredMining)
        cover.ex, cover.state = ex, state
        cover.origin = self.ORIGIN
        cover.from_shelter = False
        cover.info = None
        cover.site = None
        cover.scope = state.world_scope()
        cover.epoch = ex._preempt_epoch
        cover.visited = {(self.ORIGIN[0], self.ORIGIN[2])}
        cover.air = {(0, 64, 0), (0, 65, 0)}
        cover.reserved = set(reserved)
        return cover, ex, state

    def test_relaxed_enclosure_allows_unread_but_rejects_water_and_protected(self):
        world = UnreadGridWorld(blocks=self.BASE, unread={(2, 64, 0)})
        cover, _, _ = self.covered(world)
        self.assertIsNone(cover._enclosure(self.CUTS, self.ORIGIN, stair=True))
        self.assertIsNotNone(cover._enclosure(self.CUTS, self.ORIGIN, stair=True, relaxed=True))

        wet = {**self.BASE, (2, 64, 0): "water"}
        cover, _, _ = self.covered(UnreadGridWorld(blocks=wet))
        self.assertIsNone(cover._enclosure(self.CUTS, self.ORIGIN, stair=True, relaxed=True))

        cover, _, _ = self.covered(UnreadGridWorld(blocks=self.BASE, unread={(2, 64, 0)}),
                                   reserved={(1, 63, 0)})
        self.assertIsNone(cover._enclosure(self.CUTS, self.ORIGIN, stair=True, relaxed=True))

        with patch("mcagent.loop.starter_skills.PROTECTED_ZONES", [(1.0, 0.0)]):
            cover, _, _ = self.covered(UnreadGridWorld(blocks=self.BASE, unread={(2, 64, 0)}))
            self.assertIsNone(cover._enclosure(self.CUTS, self.ORIGIN, stair=True, relaxed=True))

    def test_step_retries_relaxed_only_after_strict_unread_rejection(self):
        world = UnreadGridWorld(blocks=self.BASE, unread={(2, 64, 0)})
        cover, ex, state = self.covered(world)
        st = {"pos": [0.5, 64.0, 0.5]}
        calls = []

        def advance(_st, origin, cuts, *, allowed_picks, level_roof, relaxed=False):
            calls.append((cuts, relaxed))
            return True
            yield

        cover._advance = advance
        picks = frozenset({"stone_pickaxe"})
        self.assertEqual(drive(cover._step(st, allowed_picks=picks), ex, state), [])
        self.assertEqual(calls, [])
        self.assertEqual(drive(cover._step(st, allowed_picks=picks, relaxed=True), ex, state), [])
        self.assertEqual(calls, [(self.CUTS, True)])


if __name__ == "__main__":
    unittest.main()
