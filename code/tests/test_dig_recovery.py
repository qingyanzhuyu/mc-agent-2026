import unittest
from unittest.mock import patch

from mcagent.client import ApiError
from mcagent.runtime import Replan
from mcagent.skills import nav, reach
from mcagent.skills.base import failure, rec
from mcagent.skills.testing import GridWorld, drive
from mcagent.skills.voxel_cache import voxel_cache_for


class DigRecoveryTests(unittest.TestCase):
    def test_late_block_change_uses_fresh_terrain_and_inventory_without_digging_again(self):
        target = (1, 65, 0)
        for replacement in ("air", "bedrock"):
            with self.subTest(replacement=replacement):
                world = GridWorld(blocks={(0, 63, 0): "stone", target: "stone"})
                ex, state = world.session()
                cache = voxel_cache_for(state)
                self.assertEqual(cache.get_block(world, target)["name"], "stone")
                result = {}

                def late_update(*args, **kwargs):
                    world.blocks[target] = replacement
                    world.items["cobblestone"] = 1
                    raise ApiError("dig_unconfirmed")

                def dig():
                    result.update((yield from nav.dig_with_recovery(ex, state, target)))

                with patch.object(world, "dig", side_effect=late_update):
                    drive(dig(), ex)

                self.assertEqual(ex.acts, ["dig"])
                self.assertEqual(result["dug"], "stone")
                self.assertFalse(result.get("gained"))
                self.assertEqual(state.count("cobblestone"), 1)
                self.assertEqual(cache.get_block(world, target)["name"], replacement)

    def test_same_block_is_retried_once_in_place_with_stop_conditions(self):
        target = (1, 65, 0)
        world = GridWorld(blocks={(0, 63, 0): "stone", target: "stone"})
        ex, state = world.session()
        original = world.dig

        def unconfirmed_once(pos, collect, *, stop_on):
            self.assertEqual(stop_on, ("hurt", "death"))
            if ex.acts == ["dig"]:
                raise ApiError("dig_unconfirmed")
            return original(pos, collect, stop_on=stop_on)

        with patch.object(world, "dig", side_effect=unconfirmed_once):
            drive(nav.dig_with_recovery(ex, state, target, stop_on=("hurt", "death")), ex)

        self.assertEqual(ex.acts, ["dig", "dig"])
        self.assertNotIn(target, world.blocks)

    def test_nothing_to_dig_after_recentering_requires_fresh_evidence_of_change(self):
        target = (0, 66, 0)
        for observed in ("air", "bedrock", "stone", ""):
            with self.subTest(observed=observed):
                world = GridWorld(pos=(0.4, 64, 0.5), blocks={(0, 63, 0): "stone", target: "stone"})
                ex, state = world.session()
                result = {}

                def recenter():
                    moved = ex.move_to(pos=[0.5, 64, 0.5], rng=0)
                    world.blocks[target] = observed
                    world.items["cobblestone"] = 1
                    yield rec("move_to", moved)

                def dig():
                    result.update((yield from nav.dig_with_recovery(
                        ex, state, target, allow_step=False, before_retry=recenter,
                    )))

                with patch.object(world, "dig", side_effect=[
                    ApiError("dig_unconfirmed"), ApiError("nothing_to_dig"),
                ]):
                    if observed in ("air", "bedrock"):
                        drive(dig(), ex)
                        self.assertEqual(result, {"dug": "stone", "remaining_block": observed})
                        self.assertEqual(state.count("cobblestone"), 1)
                    else:
                        with self.assertRaises(Replan) as raised:
                            drive(dig(), ex)
                        self.assertEqual(failure(raised.exception)[0], "nothing_to_dig")
                self.assertEqual(ex.acts, ["dig", "move_to", "dig"])

    def test_recovery_does_not_replay_after_hurt_or_unknown_observation(self):
        target = (1, 65, 0)
        for reason in ("hurt", "not_loaded", "unchanged"):
            with self.subTest(reason=reason):
                world = GridWorld(blocks={(0, 63, 0): "stone", target: "stone"})
                ex, state = world.session()
                original = world.get_block

                def unconfirmed(*args, **kwargs):
                    if reason == "hurt":
                        world.st["health"] -= 1
                    raise ApiError("dig_unconfirmed")

                def get_block(pos):
                    if reason == "not_loaded" and ex.acts and tuple(pos) == target:
                        raise ApiError("not_loaded")
                    return original(pos)

                with patch.object(world, "dig", side_effect=unconfirmed), patch.object(world, "get_block", side_effect=get_block):
                    with self.assertRaises(Replan) as raised:
                        drive(nav.dig_with_recovery(ex, state, target, stop_on=("hurt", "death")), ex)
                self.assertEqual(failure(raised.exception)[0], "dig_unconfirmed")
                self.assertEqual(ex.acts, ["dig", "dig"] if reason == "unchanged" else ["dig"])
                self.assertEqual(world.blocks[target], "stone")

    def test_los_clear_continues_after_the_block_breaks_late(self):
        blocker, target = (1, 65, 0), (3, 65, 0)
        world = GridWorld(blocks={(0, 63, 0): "stone", blocker: "oak_leaves", target: "oak_log"})
        ex, state = world.session()
        cleared = []

        def late_break(pos, *args, **kwargs):
            self.assertEqual(tuple(pos), blocker)
            del world.blocks[blocker]
            raise ApiError("dig_unconfirmed")

        def clear():
            cleared.append((yield from reach.clear_line_of_sight(ex, state, target, soft_only=True)))

        with patch.object(world, "dig", side_effect=late_break):
            drive(clear(), ex)

        self.assertEqual(cleared, [True])
        self.assertEqual(ex.acts, ["dig"])
        self.assertEqual(world.blocks[target], "oak_log")
