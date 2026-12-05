"""Camp deposit dispatch must require a surface stand and back off per deferred stand."""
import unittest

from mcagent.runtime import Replan
from mcagent.skills.camp_access import storage_wait_active
from mcagent.skills.camp_base import ManageCampChest
from mcagent.skills.testing import drive
from mcagent.skills.world_memo import memo_for
from tests.test_sprint1_camp_base import CampGridWorld


class _CeilingView:
    """Cache-only ceiling names for the dispatch-time surface check."""

    def __init__(self, name: str):
        self.name = name

    def prefetch_names(self, cells, **_kwargs):
        return {tuple(cell): self.name for cell in cells}


class CampChestDispatchTests(unittest.TestCase):
    def test_home_camp_without_verified_route_does_not_dispatch_nearby_chest_under_roof(self):
        chest = (2, 64, 0)
        world = CampGridWorld(
            pos=(0.5, 64.0, 0.5), items={"diamond": 3},
            blocks={chest: "chest", (0, 66, 0): "stone"},
        )
        ex, state = world.session()
        memo = memo_for(state)
        memo.set_home_room((3, 65, 0), (3, 64, 1), (0, -1))
        memo.set_camp((3, 65, 0), chest=chest, chests={"kit": chest})
        memo.mark_unreachable(
            (3, 65, 0), dimension="overworld", category="home_approach",
            error_code="home_route_blocked", cooldown_s=120,
        )
        state.terrain_view = _CeilingView("stone")

        self.assertFalse(ManageCampChest(mode="deposit").can_start(state))
        with self.assertRaisesRegex(Replan, "地表可开箱机会"):
            drive(ManageCampChest(mode="deposit"), ex, state)
        self.assertEqual(ex.acts, [])

    def test_stash_trip_requires_surface_evidence_under_roof(self):
        chest = (16, 64, 0)
        world = CampGridWorld(
            pos=(0.5, 64.0, 0.5), items={"diamond": 3},
            blocks={chest: "chest", (0, 66, 0): "stone"},
        )
        world.st["time_of_day"] = 12000
        ex, state = world.session()
        memo_for(state).set_camp(chest, chest=chest)
        state.terrain_view = _CeilingView("stone")

        self.assertFalse(ManageCampChest(mode="deposit").can_start(state))
        with self.assertRaisesRegex(Replan, "地表可开箱机会"):
            drive(ManageCampChest(mode="deposit"), ex, state)
        self.assertEqual(ex.acts, [])

    def test_deferred_storage_waits_briefly_at_the_same_stand_only(self):
        chest = (16, 64, 0)
        world = CampGridWorld(
            pos=(0.5, 64.0, 0.5), items={"diamond": 3},
            blocks={chest: "chest", (16, 65, 0): "stone"},
        )
        world.st["time_of_day"] = 12000
        ex, state = world.session()
        memo_for(state).set_camp(chest, chest=chest)
        state.terrain_view = _CeilingView("air")

        skill = ManageCampChest(mode="deposit")
        self.assertTrue(skill.can_start(state))
        with self.assertRaisesRegex(Replan, "地表可开箱机会"):
            drive(skill, ex, state)
        self.assertEqual(ex.acts, [])
        self.assertFalse(storage_wait_active(state))

        skill.mark_failed()

        self.assertTrue(storage_wait_active(state))
        self.assertFalse(ManageCampChest(mode="deposit").can_start(state))
        world.st["pos"] = [0.5, 64.0, 1.5]
        state.set_status(world.status())
        self.assertFalse(storage_wait_active(state))
        self.assertTrue(ManageCampChest(mode="deposit").can_start(state))


if __name__ == "__main__":
    unittest.main()
