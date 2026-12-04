"""Scout fallback against a close hostile must move before doing any survey work."""
import unittest
from unittest.mock import patch

from mcagent.client import Client, Config
from mcagent.loop.policy import RulePlanner
from mcagent.loop.starter_skills import ScoutIsland
from mcagent.runtime import Replan, Safety, State
from mcagent.skills.testing import CountingExecutor, drive
from tests.test_terrain_view import _Gateway


class _EscapeGateway(_Gateway):
    def __init__(self):
        super().__init__()
        self.position = [8.5, 65.0, 8.5]
        self.threat = {"id": 7, "name": "spider", "dist": 3.2}
        self.motion = {"on_ground": True, "is_day": False, "health": 5.6, "nearest_hostile": self.threat}
        self.moves = []
        self.before_move = None

    def __call__(self, path, body=None, method="POST", timeout=30):
        route = path.lstrip("/")
        if route == "get_entities":
            return {"entities": [{**self.threat, "pos": [5.3, 65.0, 8.5]}]}
        if route == "move_to":
            self.position = [body[key] for key in ("x", "y", "z")]
            if self.before_move is not None:
                self.before_move()
            self.moves.append(self.position)
            return {"pos": self.position, "dist": 0}
        return super().__call__(path, body, method, timeout)


class ScoutEscapeTests(unittest.TestCase):
    def session(self, floors):
        gateway = _EscapeGateway()
        gateway.blocks.update({(x, 64, 8): "stone" for x in floors})
        client = Client(Config("http://example.invalid", "", "", block_cache_ttl_s=15), log=lambda _: None)
        self.addCleanup(client.session.close)
        client._call = gateway
        state = State()
        state.set_status(client.status())
        return gateway, CountingExecutor(client, state), state

    def test_flee_fallback_uses_cached_local_ground_and_moves_without_survey(self):
        gateway, ex, state = self.session(range(5, 12))
        ex.client.terrain_view.prefetch(((8, 64, 8),))
        state.set_safety_intent({"kind": "flee"})
        planner = RulePlanner(registry={"scout_island": ScoutIsland})
        decision = planner._choose_safety_escape(state, hostile_isolated=False)
        self.assertTrue(decision.safety_escape)
        safety = Safety(state.config)
        self.assertTrue(any(h["kind"] == "flee" and h["severity"] == "urgent" for h in safety.hazards(state)))

        def no_self_preemption():
            self.assertFalse(any(h["kind"] == "flee" and h["severity"] == "urgent"
                                 for h in safety.hazards(state)))

        gateway.before_move = no_self_preemption
        with patch("mcagent.loop.starter_skills.Waterline", side_effect=AssertionError("flee started a water survey")):
            drive(decision.skill, ex, state)
        # The gateway also rejects /find_blocks, so no large resource or land scan can precede the move.
        self.assertEqual(gateway.moves, [[10.5, 65.0, 8.5]])
        self.assertEqual(sum(gateway.sections.values()), 1)
        self.assertIsNone(state.get_active_escape())
        self.assertFalse(gateway.reads)

    def test_active_flee_at_six_blocks_uses_local_move_without_explicit_flag(self):
        gateway, ex, state = self.session(range(8, 12))
        gateway.threat.update(dist=6.0, pos=[2.5, 65.0, 8.5])
        state.set_status(ex.client.status())
        state.set_active_escape("flee")
        drive(ScoutIsland(radius=24), ex, state)
        self.assertEqual(gateway.moves, [[10.5, 65.0, 8.5]])

    def test_escape_with_no_dry_route_does_not_move_across_gap_or_survey(self):
        gateway, ex, state = self.session((7, 8, 10, 11))
        gateway.blocks[(9, 65, 8)] = "water"
        scout = ScoutIsland(radius=24)
        scout.escape_only = True
        with self.assertRaises(Replan):
            drive(scout, ex, state)
        self.assertFalse(gateway.moves)
