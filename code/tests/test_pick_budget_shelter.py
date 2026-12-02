"""C-328: keep a usable pick without giving up safe nighttime shelter."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from mcagent.skills.night_shelter import NightShelter
from mcagent.skills.testing import drive
from mcagent.skills.world_memo import reset_all_world_memos
from tests.test_night_productive_and_box import _NightWorld, _rock_floor


class PickBudgetShelterTests(unittest.TestCase):
    def setUp(self):
        reset_all_world_memos()
        self.addCleanup(reset_all_world_memos)
        self.enterContext(patch("mcagent.loop.starter_skills.PROTECTED_ZONES", []))

    def test_rocky_cavity_seals_before_an_available_stone_pit(self):
        # The natural roof and three walls leave a two-block doorway to the east.
        blocks = _rock_floor()
        blocks[0, 66, 0] = "stone"
        for x, z in ((-1, 0), (0, -1), (0, 1)):
            blocks[x, 64, z] = blocks[x, 65, z] = "stone"

        for pick, left, dirt, expected in (
            ("iron_pickaxe", 99, 2, "surface_box"),
            ("stone_pickaxe", 99, 2, "surface_box"),
            ("iron_pickaxe", 100, 2, "dig3_fill1"),
            ("iron_pickaxe", 99, 1, "dig3_fill1"),
        ):
            with self.subTest(pick=pick, left=left, dirt=dirt):
                world = _NightWorld(blocks=blocks, items={pick: 1, "dirt": dirt})
                inventory = world.inventory

                def inventory_with_wear(timeout=10):
                    result = inventory(timeout)
                    for stack in result["items"]:
                        if stack["name"] == pick:
                            stack["durability"] = [left, 250 if pick == "iron_pickaxe" else 131]
                    return result

                clock = SimpleNamespace(monotonic=lambda: world.now, sleep=world.sleep)
                with (
                    patch.object(world, "inventory", inventory_with_wear),
                    patch("mcagent.skills.night_shelter.time", clock),
                    patch("mcagent.skills.night_shelter.card_hit") as hits,
                ):
                    ex, state = world.session()
                    shelter = NightShelter(max_wait_s=5, poll_interval_s=1.0)
                    steps = drive(shelter, ex, state)

                self.assertEqual(shelter.verify_done(state), "")
                self.assertEqual(state.get_sealed_shelter()["kind"], expected)
                mutations = [(step["op"], tuple(step["pos"])) for step in steps if step["op"] in ("dig", "place")]
                pick_hits = [call.args[0] for call in hits.call_args_list if call.args[0] == "C-328"]
                if expected == "surface_box":
                    self.assertEqual(mutations, [("place", (1, 64, 0)), ("place", (1, 65, 0))])
                    self.assertEqual(world.blocks[0, 63, 0], "stone")
                    self.assertEqual(pick_hits, ["C-328"])
                else:
                    self.assertEqual(mutations[0], ("dig", (0, 63, 0)))
                    self.assertEqual(pick_hits, [])
