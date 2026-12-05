"""Camp wheat must be verified, remembered, and revisited only when due."""
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
import unittest
from unittest.mock import patch

from mcagent.loop.policy import CampaignPlanner
from mcagent.runtime import Replan
from mcagent.skills.survival_farm import farm_food_wheat, food_wheat_camp, food_wheat_due
from mcagent.skills.testing import drive
from mcagent.skills.world_memo import memo_for
from test_food_fallback_sources import ProvisionWorld


_CAMP = (0, 64, 0)
_WATER = tuple((x, 63, 0) for x in range(3, 8))
_PLOTS = tuple((x, 63, z) for x, _, _ in _WATER for z in (-1, 1))


class WheatWorld(ProvisionWorld):
    def __init__(self, *, seeds, hoe=True, fail_on_seed=None, plots=_PLOTS, **kwargs):
        blocks = dict.fromkeys(_WATER, "water") | dict.fromkeys(plots, "dirt")
        blocks.update(kwargs.pop("blocks", {}))
        items = {"wheat_seeds": seeds} | ({"wooden_hoe": 1} if hoe else {})
        items.update(kwargs.pop("items", {}))
        super().__init__(blocks=blocks, items=items, **kwargs)
        self.sown = []
        self.tilled = []
        self.fail_on_seed = fail_on_seed

    def interact(self, pos=None, entity_id=None, item=None, *, stop_on=None):
        if pos is not None and item == "wooden_hoe":
            self._need(item)
            soil = tuple(pos)
            assert self.blocks[soil] in {"dirt", "grass_block"}
            self.tilled.append(soil)
            self.blocks[soil] = "farmland"
            return {"changed": True}
        if pos is not None and item == "wheat_seeds":
            soil = tuple(pos)
            assert self.blocks[soil] == "farmland"
            crop = soil[0], soil[1] + 1, soil[2]
            if len(self.sown) + 1 == self.fail_on_seed:
                return {"changed": True, "used": {item: 1}}
            self.sown.append(crop)
        return super().interact(pos, entity_id, item, stop_on=stop_on)

    def craft(self, item, count=1, *, stop_on=None):
        if item in {"stick", "wooden_hoe"}:
            self._need("oak_planks")
            self.items["oak_planks"] -= 2 * count
            if item == "wooden_hoe":
                self._need("stick")
                self.items["stick"] -= 2 * count
            gained = count * (4 if item == "stick" else 1)
            self.items[item] = self.items.get(item, 0) + gained
            return {"crafted": item, "count": count}
        return super().craft(item, count, stop_on=stop_on)

    def camp_session(self, camp=_CAMP):
        ex, state = self.session()
        memo_for(state).set_camp(pos=camp)
        return ex, state


class CampWheatTests(unittest.TestCase):
    def setUp(self):
        self.now = 10000.0
        clock = patch("mcagent.skills.survival_farm.time", side_effect=lambda: self.now)
        clock.start()
        self.addCleanup(clock.stop)

    def run_wheat(self, ex, state, *, camp=_CAMP):
        def run():
            result.append((yield from farm_food_wheat(ex, state, deadline=monotonic() + 30, camp=camp)))

        result = []
        drive(run(), ex)
        return result[0]

    def test_plant_nine_verified_irrigated_cells_in_one_field(self):
        dry, inner, far = (0, 63, -3), (2, 63, 0), (17, 63, 0)
        world = WheatWorld(seeds=12, blocks={dry: "farmland", inner: "farmland", far: "farmland",
                                             (16, 63, 0): "water"})
        ex, state = world.camp_session()

        self.assertTrue(self.run_wheat(ex, state)[0])
        self.assertEqual(len(world.sown), 9)
        self.assertEqual(len(set(world.sown)), 9)
        self.assertEqual(state.count("wheat_seeds"), 3)
        self.assertEqual(ex.acts.count("interact"), 18)
        self.assertNotIn((0, 64, -3), world.sown)
        self.assertNotIn((2, 64, 0), world.sown)
        self.assertNotIn((17, 64, 0), world.sown)
        (_, meta), = memo_for(state).landmark_entries("food_wheat_field")
        self.assertEqual(set(map(tuple, meta["cells"])), set(world.sown))
        self.assertEqual(meta["revisit_at"], 11200.0)

    def test_wooden_hoe_is_crafted_before_tilling_when_materials_exist(self):
        world = WheatWorld(seeds=4, hoe=False, items={"oak_planks": 4},
                           blocks={(1, 64, 1): "crafting_table"})
        ex, state = world.camp_session()

        self.assertTrue(self.run_wheat(ex, state)[0])
        self.assertEqual(len(world.sown), 4)
        self.assertEqual(state.count("wooden_hoe"), 1)
        self.assertLess(ex.acts.index("craft"), ex.acts.index("interact"))

    def test_bad_seed_receipt_does_not_record_unverified_cell_or_erase_progress(self):
        world = WheatWorld(seeds=4, fail_on_seed=2)
        ex, state = world.camp_session()

        with self.assertRaises(Replan):
            self.run_wheat(ex, state)
        self.assertEqual(len(world.sown), 1)
        (_, meta), = memo_for(state).landmark_entries("food_wheat_field")
        self.assertEqual(tuple(map(tuple, meta["cells"])), tuple(world.sown))
        self.assertEqual(state.count("wheat_seeds"), 3)

    def test_revisit_survives_checkpoint_and_skips_immature_wheat(self):
        world = WheatWorld(seeds=2)
        ex, state = world.camp_session()
        revision = memo_for(state).checkpoint_revision
        self.assertTrue(self.run_wheat(ex, state)[0])
        self.assertGreater(memo_for(state).checkpoint_revision, revision)
        ripe, immature = world.sown
        world.block_props[ripe]["age"] = 7
        with TemporaryDirectory() as temp:
            path = Path(temp) / "memo.json"
            memo_for(state).save_checkpoint(path)
            ex, state = world.session()
            self.assertTrue(memo_for(state).load_checkpoint(path))

        self.now += 1199
        self.assertEqual(food_wheat_camp(state, state.snapshot()), _CAMP)
        self.assertFalse(food_wheat_due(state, state.snapshot()))
        self.assertFalse(self.run_wheat(ex, state, camp=None)[0])
        self.assertNotIn("dig", ex.acts)

        self.now += 1
        status = state.snapshot()
        self.assertTrue(food_wheat_due(state, status))
        for override in ({"dimension": "the_nether"}, {"pos": (25.5, 64, 0.5)},
                         {"pos": (0.5, 53, 0.5)}, {"in_water": True}):
            self.assertFalse(food_wheat_due(state, status | override))
        world.calls.clear()
        self.assertEqual(self.run_wheat(ex, state), (True, True))
        self.assertEqual([tuple(args["pos"]) for name, args in world.calls if name == "dig"], [ripe])
        self.assertFalse(any(name == "find_blocks" and args["types"] == ["wheat"]
                             for name, args in world.calls))
        self.assertEqual(world.block_props[ripe]["age"], 0)
        self.assertEqual(world.block_props[immature]["age"], 0)
        self.assertEqual(state.count("wheat"), 1)
        self.assertFalse(food_wheat_due(state, state.snapshot()))

    def test_planner_returns_to_due_field_and_bakes_harvest(self):
        world = WheatWorld(seeds=4, blocks={
            (-2, 64, 0): "crafting_table",
            **{(x, 63, 0): "stone" for x in range(-25, -12)},
        })
        ex, state = world.camp_session()
        self.assertTrue(self.run_wheat(ex, state)[0])
        for crop in world.sown:
            world.block_props[crop]["age"] = 7
        world.st["pos"] = [-23.5, 64, 0.5]
        state.set_status(world.status())
        self.now += 1200

        decision = CampaignPlanner().select(state, [])
        self.assertEqual(decision.skill.name, "gather_food")
        drive(decision.skill, ex, state)
        self.assertLess(abs(world.st["pos"][0]), 16)
        self.assertEqual(state.count("bread"), 1)
        self.assertFalse(food_wheat_due(state, state.snapshot()))

    def test_before_due_legacy_harvests_only_independent_wheat(self):
        independent = (-2, 64, 0)
        world = WheatWorld(seeds=1, blocks={independent: "wheat", (-2, 63, 0): "farmland"},
                           block_props={independent: {"age": 7}})
        ex, state = world.camp_session()
        self.assertTrue(self.run_wheat(ex, state)[0])
        marked = world.sown[0]
        world.block_props[marked]["age"] = 7
        world.calls.clear()

        self.assertEqual(self.run_wheat(ex, state, camp=None), (True, True))
        self.assertEqual([tuple(args["pos"]) for name, args in world.calls if name == "dig"], [independent])
        self.assertEqual(world.block_props[marked]["age"], 7)

    def test_no_camp_preserves_dry_farmland_planting(self):
        world = ProvisionWorld(items={"wheat_seeds": 1}, blocks={(2, 63, 0): "farmland"})
        ex, state = world.session()
        self.assertIsNone(food_wheat_camp(state, state.snapshot()))
        self.assertTrue(self.run_wheat(ex, state, camp=None)[0])
        self.assertEqual(world.blocks[(2, 64, 0)], "wheat")
        self.assertFalse(memo_for(state).landmark_entries("food_wheat_field"))
