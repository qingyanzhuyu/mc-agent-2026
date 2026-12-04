import unittest
from unittest.mock import patch

from mcagent.client import ApiError
from mcagent.runtime import EnvBlocked, Replan
from mcagent.skills.base import failure
from mcagent.skills.iron import IRON_ORES, SmeltIron, _OreExclusions
from mcagent.skills.mine_return import recorded_mine_waypoints
from mcagent.skills.mining import mine_step
from mcagent.skills.testing import GridWorld, drive
from mcagent.skills.world_memo import memo_for
from tests.test_iron import ProspectingWorld, view


class DriftWorld(GridWorld):
    def __init__(self, *, drift=None):
        super().__init__(blocks={
            (0, 63, 0): "stone", (-1, 64, 0): "stone",
            **{(1, y, 0): "stone" for y in range(62, 66)},
        }, items={"stone_pickaxe": 1})
        self.st.update(dimension="overworld", held={"name": "stone_pickaxe"})
        self.drift = drift or {}
        self.moves = []

    def dig(self, pos, **kwargs):
        result = super().dig(pos, **kwargs)
        self.st.update(self.drift.get(pos[1], {}))
        return result

    def move_to(self, *args, pos=None, rng=1, timeout=None, **kwargs):
        self.moves.append((pos, rng, timeout))
        return super().move_to(*args, pos=pos, rng=rng, timeout=timeout, **kwargs)


class LandingReplayWorld(DriftWorld):
    """Replay post-receipt status changes without sleeping or simulating physics."""

    def __init__(self, *frames):
        super().__init__()
        self.elapsed = 0.0
        self.frames = iter(frames)
        self.next_frame = next(self.frames, None)

    def move_to(self, *args, pos, rng=1, **kwargs):
        result = super().move_to(*args, pos=pos, rng=rng, **kwargs)
        if rng == 1 and pos[1] == 63:
            self.st.update(pos=[1.01, 63.9, 0.5], on_ground=False)
            return {"pos": self.st["pos"]}
        return result

    def advance(self, seconds):
        self.elapsed += seconds
        while self.next_frame is not None and self.next_frame[0] <= self.elapsed:
            _, update = self.next_frame
            update(self)
            self.next_frame = next(self.frames, None)

    def land(self):
        self.st.update(pos=[1.49, 63, 0.5], on_ground=True)


class ReseatedWorld(ProspectingWorld):
    """G-819 seq 40438–40491: successful realign, then the old foot block reappears."""

    def __init__(self):
        super().__init__(exposed_after={(4, 62, 0): (3, 62, 0)})
        self.blocks = {
            (0, 63, 0): "stone",
            **{(1, y, 0): "stone" for y in range(62, 66)},
            **{(2, y, 0): "stone" for y in range(61, 65)},
            **{(3, y, 0): "stone" for y in range(61, 65)},
            (4, 62, 0): "iron_ore",
        }
        self.moves = []
        self.st.update(dimension="overworld", held={"name": "stone_pickaxe"})

    def move_to(self, *args, pos=None, rng=1, timeout=None, **kwargs):
        self.moves.append((pos, rng))
        if len(self.moves) == 1:
            self.st.update(pos=[1.4, 64.0, 0.5], on_ground=False)
            return {"pos": self.st["pos"], "dist": 1.0}
        if len(self.moves) == 2:
            self.st.update(pos=[1.59, 63, 0.5], on_ground=True)
            return {"pos": self.st["pos"], "dist": 0.09}
        return super().move_to(*args, pos=pos, rng=rng, timeout=timeout, **kwargs)

    def dig(self, pos, **kwargs):
        result = super().dig(pos, **kwargs)
        if pos == [2, 64, 0]:
            self.blocks[(1, 63, 0)] = "stone"
            self.st.update(pos=[1.59, 64, 0.5], on_ground=True)
        return result


class WetStartWorld(ProspectingWorld):
    def __init__(self, bank=5, outcome="dry", **status):
        super().__init__(exposed_after={(bank + 2, 63, 0): (bank + 1, 63, 0)},
                         views=[view(), view(output=1), view()])
        self.blocks = {
            (0, 62, 0): "water", (0, 63, 0): "water",
            (2, 63, 0): "grass_block", (2, 65, 0): "stone",  # Blocked headroom.
            (3, 63, 0): "grass_block",  # Isolated ledge.
            (bank, 63, 0): "grass_block", (bank, 63, -1): "grass_block",
            (bank + 1, 63, 0): "grass_block", (bank + 1, 62, 0): "stone",
            (bank + 2, 63, 0): "iron_ore", (bank + 2, 64, 0): "stone", (bank + 2, 62, 0): "stone",
        }
        self.st.update(pos=[0.5, 62.5, 0.5], dimension="overworld", in_water=True,
                       submerged=True, on_ground=False)
        self.st.update(status)
        self.outcome = outcome
        self.shore_moves = []

    def move_to(self, *args, pos=None, rng=1, timeout=None, **kwargs):
        if self.st["in_water"] or self.st["submerged"]:
            self.shore_moves.append((pos, rng, timeout))
            if self.outcome in ("path_not_found", "interrupted"):
                raise ApiError(self.outcome, "injected shore move failure")
            if self.outcome == "still_wet":
                return {"pos": list(pos)}
            self.st.update(in_water=False, submerged=False, on_ground=True)
            if self.outcome == "unsupported_stop":
                pos = [pos[0] - 1, pos[1], pos[2]]
        return super().move_to(*args, pos=pos, rng=rng, timeout=timeout, **kwargs)


class MineStepAndDryStartTests(unittest.TestCase):
    def test_uphill_neighbor_drift_mid_cut_and_before_descent(self):
        for cut_y, n in ((65, 1), (63, 3)):
            with self.subTest(cut_y=cut_y):
                world = DriftWorld(drift={cut_y: {"pos": [-0.01, 65, 0.5]}})
                ex, state = world.session()
                steps = drive(mine_step(ex, state, (1, 63, 0), plug_caves=False), ex)
                self.assertEqual([s["op"] for s in steps],
                                 ["dig"] * n + ["move_to"] + ["dig"] * (3 - n) + ["move_to"])
                self.assertEqual(world.moves[0], ([0.5, 64.0, 0.5], 0, 6))
                self.assertEqual(state.pos, [1.5, 63, 0.5])

    def test_restored_foot_block_reanchors_next_cut_without_digging_support(self):
        world = ReseatedWorld()
        ex, state = world.session()
        with patch("mcagent.skills.mining.time"):
            steps = drive(SmeltIron(count=1)._prospect(ex, state, _OreExclusions(), in_reach_only=True), ex)
        self.assertIn("stair_land_realign", [step.get("reason") for step in steps])
        self.assertIn([2, 63, 0], [step["pos"] for step in steps if step["op"] == "dig"])
        self.assertEqual(state.pos, [3.5, 62, 0.5])
        self.assertEqual(world.blocks[(1, 63, 0)], "stone")
        self.assertEqual(world.blocks[(2, 62, 0)], "stone")
        self.assertEqual(list(recorded_mine_waypoints(state))[-1],
                         [(0.5, 64.0, 0.5), (1.5, 64.0, 0.5), (2.5, 63.0, 0.5), (3.5, 62.0, 0.5)])

    def test_early_dry_landing_finishes_without_recenter(self):
        world = DriftWorld(drift={63: {"pos": [1.49, 63.8, 0.5], "on_ground": False}})
        ex, state = world.session()
        landings = []
        with patch("mcagent.skills.mining.time") as clock:
            clock.sleep.side_effect = lambda _: world.st.update(pos=[1.49, 63, 0.5], on_ground=True)
            steps = drive(mine_step(ex, state, (1, 63, 0), plug_caves=False, after_step=landings.append), ex)
        self.assertEqual([s["op"] for s in steps], ["dig"] * 3)
        self.assertEqual(landings[0]["pos"], [1.49, 63, 0.5])

    def test_landing_requires_fresh_floor_and_clearance(self):
        for changed, block in (((1, 62, 0), "air"), ((1, 65, 0), "gravel")):
            with self.subTest(changed=changed):
                world = DriftWorld()
                ex, state = world.session()
                landings = []

                def flow():
                    for step in mine_step(ex, state, (1, 63, 0), plug_caves=False, after_step=landings.append):
                        if step["op"] == "move_to":
                            world.blocks[changed] = block
                        yield step

                with self.assertRaisesRegex(Replan, r"下阶后.*expected=.*actual=.*on_ground=True.*support=.*clearance="):
                    drive(flow(), ex)
                self.assertFalse(landings)
                self.assertEqual(len(world.moves), 1)

    def test_one_recenter_budget_includes_the_landing_correction(self):
        world = DriftWorld(drift={65: {"pos": [-0.01, 65, 0.5]}})
        move = world.move_to

        def still_above(*args, pos, **kwargs):
            result = move(*args, pos=pos, **kwargs)
            if pos[0] == 1.5:
                world.st.update(pos=[1.5, 64, 0.5], on_ground=False)
            return result

        world.move_to = still_above
        ex, state = world.session()
        with patch("mcagent.skills.mining.time"), self.assertRaisesRegex(Replan, "未确认到达落脚点"):
            drive(mine_step(ex, state, (1, 63, 0), plug_caves=False), ex)
        self.assertEqual(len(world.moves), 2)

    def replay_landing(self, world, landings, *, ex=None, state=None):
        if ex is None:
            ex, state = world.session()
        with (patch("mcagent.skills.mining.monotonic", side_effect=lambda: world.elapsed),
              patch("mcagent.skills.mining.time") as clock):
            clock.sleep.side_effect = world.advance
            return drive(mine_step(ex, state, (1, 63, 0), plug_caves=False, after_step=landings.append), ex)

    def test_post_move_landing_after_old_window_completes_once(self):
        # G-1042 seq 44829–44872, translated up to the fixture's Y=63.
        world = LandingReplayWorld((0.22, lambda w: w.st.update(pos=[1.49, 63.5, 0.5])),
                                   (0.66, LandingReplayWorld.land))
        landings = []
        self.replay_landing(world, landings)
        self.assertEqual([(s["pos"], s["on_ground"]) for s in landings], [([1.49, 63, 0.5], True)])
        self.assertEqual(len(world.moves), 1)
        self.assertLessEqual(world.elapsed, 0.8)

    def test_recenter_waits_for_ground_then_next_stair_can_be_cut(self):
        world = LandingReplayWorld()
        world.blocks.update({(2, 61, 0): "stone", (2, 62, 0): "stone"})
        ex, state = world.session()
        landings = []

        def advance(seconds):
            world.advance(seconds)
            if len(world.moves) == 2:
                world.st["on_ground"] = True

        def descend():
            for cell in ((1, 63, 0), (2, 62, 0)):
                yield from mine_step(ex, state, cell, plug_caves=False, after_step=landings.append)

        with (patch("mcagent.skills.mining.monotonic", side_effect=lambda: world.elapsed),
              patch("mcagent.skills.mining.time") as clock):
            clock.sleep.side_effect = advance
            steps = drive(descend(), ex)

        self.assertEqual([(s["pos"], s["on_ground"]) for s in landings],
                         [([1.5, 63, 0.5], True), ([2.5, 62, 0.5], True)])
        self.assertEqual([rng for _, rng, _ in world.moves], [1, 0.35, 1])
        self.assertEqual(world.moves[1], ([1.5, 63.0, 0.5], 0.35, 4))
        self.assertIn([2, 62, 0], [s["pos"] for s in steps if s["op"] == "dig"])

    def test_recenter_receipt_without_ground_does_not_commit_or_retry(self):
        world = LandingReplayWorld()
        landings = []
        with self.assertRaisesRegex(Replan, r"未确认到达落脚点.*wait_reason=not_grounded"):
            self.replay_landing(world, landings)
        self.assertFalse(landings)
        self.assertEqual([rng for _, rng, _ in world.moves], [1, 0.35])

    def test_airborne_landing_cannot_recenter_if_column_changes(self):
        for cell, block in (((1, 62, 0), "air"), ((1, 64, 0), "stone"), ((1, 63, 1), "water")):
            with self.subTest(cell=cell, block=block):
                world = LandingReplayWorld((0.66, lambda w: w.blocks.update({cell: block})))
                landings = []
                with self.assertRaisesRegex(Replan, r"承重/净空变化"):
                    self.replay_landing(world, landings)
                self.assertFalse(landings)
                self.assertEqual([rng for _, rng, _ in world.moves], [1])

    def test_status_completed_after_deadline_cannot_commit(self):
        for start_wait, request_time in ((0.07, 0.80), (0.60, 0.25)):
            with self.subTest(start_wait=start_wait):
                world = LandingReplayWorld((0.81, LandingReplayWorld.land))
                status = world.status

                def slow_status():
                    if start_wait <= world.elapsed <= 0.8:
                        world.advance(request_time)
                    return status()

                world.status = slow_status
                landings = []
                with self.assertRaisesRegex(Replan, r"on_ground=True.*wait_reason=deadline"):
                    self.replay_landing(world, landings)
                self.assertFalse(landings)
                self.assertEqual(len(world.moves), 1)

    def test_landing_wait_stops_when_observed_column_or_safety_changes(self):
        for reason, changes in (
            ("left_column", {"pos": [2.01, 63.5, 0.5]}),
            ("below_target", {"pos": [1.49, 62.9, 0.5]}),
            ("unsafe_status", {"in_water": True, "on_ground": True}),
            ("unsafe_status", {"ready": False}),
            ("unsafe_status", {"alive": False}),
            ("unsafe_status", {"server": "different"}),
        ):
            with self.subTest(changes=changes):
                landings = []
                world = LandingReplayWorld((0.32, lambda w: w.st.update(changes)),
                                           (0.66, LandingReplayWorld.land))
                ex, state = world.session()
                with self.assertRaisesRegex(Replan, rf"未确认到达落脚点.*wait_reason={reason}"):
                    self.replay_landing(world, landings, ex=ex, state=state)
                self.assertFalse(landings)
                self.assertEqual(ex.acts, ["dig"] * 3 + ["move_to"])
                self.assertLess(world.elapsed, 0.66)

    def test_hurt_during_landing_interrupts_without_recenter_and_records_only_grounded_tread(self):
        attacker = {"id": 1, "name": "skeleton", "dist": 5}
        for grounded in (True, False):
            with self.subTest(grounded=grounded):
                def hurt(world):
                    if grounded:
                        world.land()
                    world.st.update(health=19, nearest_hostile=attacker)

                landings = []
                world = LandingReplayWorld((0.32, hurt), (0.66, LandingReplayWorld.land))
                ex, state = world.session()
                with self.assertRaises(Replan) as caught:
                    self.replay_landing(world, landings, ex=ex, state=state)

                code, detail = failure(caught.exception)
                self.assertEqual((code, detail.get("cause"), detail.get("health")), ("interrupted", "hurt", 19))
                self.assertEqual(detail["nearest_hostile"], attacker)
                self.assertEqual([s["pos"] for s in landings], [[1.49, 63, 0.5]] if grounded else [])
                self.assertEqual(ex.acts, ["dig"] * 3 + ["move_to"])
                self.assertLess(world.elapsed, 0.66)

    def test_preemption_interrupts_without_waiting_for_unobserved_landing(self):
        def preempt_and_land(world):
            ex.emergency("test preemption")
            world.land()

        world = LandingReplayWorld((0.32, preempt_and_land))
        ex, state = world.session()
        landings = []
        with self.assertRaisesRegex(Replan, r"^interrupted:"):
            self.replay_landing(world, landings, ex=ex, state=state)
        self.assertFalse(landings)
        self.assertEqual(ex.acts, ["dig"] * 3 + ["move_to"])

    def test_late_landing_rechecks_side_fluid_before_callback(self):
        def flood_and_land(world):
            world.blocks[(1, 63, 1)] = "water"
            world.land()

        world = LandingReplayWorld((0.66, flood_and_land))
        landings = []
        with self.assertRaisesRegex(Replan, r"承重/净空变化.*fluid_free=False"):
            self.replay_landing(world, landings)
        self.assertFalse(landings)
        self.assertEqual(len(world.moves), 1)

    def test_cut_stance_keeps_short_wait_and_does_not_dig_while_airborne(self):
        world = LandingReplayWorld()
        world.drift[65] = {"pos": [1.49, 63.9, 0.5], "on_ground": False}
        landings = []
        ex, state = world.session()
        with self.assertRaisesRegex(Replan, r"站位变化，停止挖掘"):
            self.replay_landing(world, landings, ex=ex, state=state)
        self.assertLessEqual(world.elapsed, 0.3)
        self.assertEqual(ex.acts, ["dig"])
        self.assertFalse(landings)

    def test_smelt_iron_starts_at_the_nearest_safe_bank_then_smelts(self):
        for bank, status in ((5, {}), (10, {"in_water": False})):
            with self.subTest(bank=bank):
                world = WetStartWorld(bank=bank, **status)
                ex, state = world.session()
                memo = memo_for(state)
                memo.set_mine_shaft((1, 64, 8), dimension="overworld", lowest_y=63,
                                    lowest_pos=(1, 63, 9), heading=(0, 1))
                with patch("mcagent.skills.iron.time.sleep"):
                    steps = drive(SmeltIron(count=1), ex, state)
                self.assertEqual(world.shore_moves, [([bank + 0.5, 64, 0.5], 1, 10)])
                self.assertEqual(steps[0]["op"], "move_to")
                self.assertEqual(next(s["pos"] for s in steps if s["op"] == "dig"), [bank + 1, 63, 0])
                self.assertEqual(tuple(memo.get_mine_shaft(dimension="overworld")["entry"]), (bank, 64, 0))
                self.assertEqual(state.count("iron_ingot"), 1)

    def test_failed_shore_move_does_not_retry_or_dig(self):
        for outcome in ("path_not_found", "still_wet", "unsupported_stop"):
            with self.subTest(outcome=outcome):
                world = WetStartWorld(outcome=outcome)
                ex, state = world.session()
                with self.assertRaises(EnvBlocked) as caught:
                    drive(SmeltIron(count=1), ex, state)
                self.assertEqual((caught.exception.missing_predicate, caught.exception.wake_on),
                                 ("dry_ground", "chunk_moved"))
                self.assertEqual(len(world.shore_moves), 1)
                self.assertEqual(ex.acts, ["move_to"])

    def test_reflood_does_not_send_a_second_shore_move(self):
        world = WetStartWorld()
        world.blocks[(7, 63, 0)] = "stone"
        find = world.find_blocks

        def reflood_at_first_landing(types=None, radius=16, limit=20):
            if tuple(types or ()) == IRON_ORES and radius == 8:
                world.st.update(in_water=True)
            return find(types=types, radius=radius, limit=limit)

        world.find_blocks = reflood_at_first_landing
        ex, state = world.session()
        with self.assertRaises(EnvBlocked) as caught:
            drive(SmeltIron(count=1), ex, state)
        self.assertEqual(caught.exception.missing_predicate, "dry_ground")
        self.assertEqual(len(world.shore_moves), 1)
        self.assertEqual(state.pos, [6.5, 63.0, 0.5])

    def test_no_safe_bank_or_lava_blocks_without_moving(self):
        for status in ({"bank": 13}, {"in_lava": True, "velocity": [0.5, 0, 0]}):
            with self.subTest(status=status):
                world = WetStartWorld(**status)
                ex, state = world.session()
                with self.assertRaises(EnvBlocked) as caught:
                    drive(SmeltIron(count=1), ex, state)
                self.assertEqual(caught.exception.missing_predicate, "dry_ground")
                self.assertFalse(ex.acts)
                if status.get("in_lava"):
                    self.assertNotIn("stop", [op for op, _ in world.calls])
                    self.assertNotIn(12, [args["radius"] for op, args in world.calls if op == "find_blocks"])

    def test_interrupted_shore_move_stays_a_safety_replan(self):
        world = WetStartWorld(outcome="interrupted")
        ex, state = world.session()
        with self.assertRaisesRegex(Replan, "interrupted") as caught:
            drive(SmeltIron(count=1), ex, state)
        self.assertNotIsInstance(caught.exception, EnvBlocked)
        self.assertEqual(ex.acts, ["move_to"])
