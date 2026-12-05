"""C-1531：浅水站位、岸上垫块、目标游走追一步，以及从矿道出发去水域的离线单测。"""
import math
import unittest

from mcagent.client import ApiError
from mcagent.runtime import EnvBlocked, Replan
from mcagent.skills.sightline import eye_to_point_dist
from mcagent.skills.t2_overworld import CatchAquaticMob, _require_fishing_travel
from mcagent.skills.testing import drive
from mcagent.skills.world_memo import memo_for, reset_all_world_memos

from test_stage2_overworld import OverworldTestWorld


class Waters(OverworldTestWorld):
    """干石岸贴水面的 GridWorld，记录交互并拒绝走进没有支撑的水格。"""

    def __init__(self, *, pos, blocks, fish, mob="cod", items=None, drift_to=None):
        super().__init__(pos=pos, blocks=blocks, items={"water_bucket": 1, **(items or {})},
                         entities=[{"id": 11, "name": mob, "type": "animal", "pos": list(fish)}])
        self.st.update(is_day=True, time_of_day=6000, health=20, food=20, oxygen=20,
                       in_water=False, submerged=False, on_ground=True)
        self.drift_to = drift_to
        self.drifts = 0

    def status(self, timeout=10):
        return {**super().status(timeout), "biome": self.st.get("biome", "")}

    def interact(self, pos=None, entity_id=None, item=None, *, stop_on=None):
        self.calls.append(("interact", {"pos": pos, "entity_id": entity_id, "item": item}))
        ent = next((e for e in self.entities if e["id"] == entity_id), None)
        if ent is None or eye_to_point_dist(self.st, ent["pos"]) > 4.5:
            raise ApiError("out_of_reach", "目标不在水桶眼距内")
        if item == "water_bucket":
            species = ent["name"]
            self.items[f"{species}_bucket"] = self.items.get(f"{species}_bucket", 0) + 1
            self.items["water_bucket"] = self.items.get("water_bucket", 0) - 1
        return {"used": True, "caught": ent["name"], "entity_id": entity_id}

    def move_to(self, x=None, z=None, y=None, entity_id=None, rng=1, pos=None, timeout=None, *, stop_on=None):
        if pos is not None:
            fx, fy, fz = (math.floor(v) for v in pos)
            feet, floor = self.blocks.get((fx, fy, fz)), self.blocks.get((fx, fy - 1, fz))
            if feet in ("water", "flowing_water") or floor in (None, "water", "flowing_water"):
                self.calls.append(("move_to", {"pos": list(pos), "error": "path_not_found"}))
                raise ApiError("path_not_found", "目标格没有干地支撑")
        super().move_to(x=x, z=z, y=y, entity_id=entity_id, rng=rng, pos=pos, timeout=timeout, stop_on=stop_on)
        px, py, pz = self.st["pos"]
        under = self.blocks.get((math.floor(px), math.floor(py) - 1, math.floor(pz)))
        wet = self.blocks.get((math.floor(px), math.floor(py), math.floor(pz)))
        self.st.update(on_ground=under not in (None, "water", "flowing_water"),
                       in_water=wet in ("water", "flowing_water"), submerged=False)
        if self.drift_to is not None and self.drifts < 1:
            self.entities[0]["pos"] = list(self.drift_to)
            self.drifts += 1
        return {"pos": list(self.st["pos"])}


def _water_pool(x0, x1, *, z0=-2, z1=6, surface=63, bottom=60):
    return {(x, y, z): "water" for x in range(x0, x1 + 1)
            for y in range(bottom, surface + 1) for z in range(z0, z1 + 1)}


class ShallowAndBankFishingTests(unittest.TestCase):
    def setUp(self):
        reset_all_world_memos()

    def tearDown(self):
        reset_all_world_memos()

    @staticmethod
    def run_skill(world, *, target="fish"):
        ex, state = world.session()
        drive(CatchAquaticMob(target=target), ex, state)
        return state

    def test_shallow_water_stance_catches_fish_three_blocks_away(self):
        """C-1531 ①：站在一格浅水（头在水面上）且鱼 3 格时直接派桶。"""
        world = Waters(pos=(0.5, 62.6, 0.5), blocks=_water_pool(1, 8), fish=(3.5, 62.0, 0.5))
        world.st.update(on_ground=False, in_water=True, submerged=False)
        state = self.run_skill(world)
        self.assertEqual(state.count("cod_bucket"), 1)
        self.assertFalse(any(name == "move_to" for name, _ in world.calls))
        self.assertIn(("interact", {"pos": None, "entity_id": 11, "item": "water_bucket"}), world.calls)

    def test_no_dry_bank_places_a_cobblestone_step_then_catches(self):
        """C-1531 ②：岸边没有干地时在水面垫一格圆石，站上去把 5 格外的鱼捞进桶。"""
        blocks = {(x, 63, z): "stone" for x in range(-3, 3) for z in range(-2, 7)}
        blocks.update(_water_pool(3, 10))
        world = Waters(pos=(0.5, 64.0, 0.5), blocks=blocks, fish=(6.0, 62.5, 0.5),
                       items={"cobblestone": 8})
        state = self.run_skill(world)
        self.assertEqual(state.count("cod_bucket"), 1)
        actions = [name for name, _ in world.calls]
        self.assertIn("place", actions)
        self.assertLess(actions.index("place"), actions.index("interact"))
        place = next(args for name, args in world.calls if name == "place")
        self.assertEqual(place["item"], "cobblestone")
        self.assertEqual(state.count("cobblestone"), 7)
        self.assertTrue(world.blocks[tuple(place["pos"])] == "cobblestone")
        self.assertAlmostEqual(world.st["pos"][0], place["pos"][0] + 0.5)
        self.assertAlmostEqual(world.st["pos"][1], place["pos"][1] + 1.0)

    def test_drifted_fish_is_chased_one_step_then_caught(self):
        """C-1531 ③：第一段接近后鱼游走 4 格以上，再追一步重新进入交互距离后捞起。"""
        blocks = {(x, 63, z): "stone" for x in range(-3, 13) for z in range(-3, 8)}
        blocks.update(_water_pool(3, 9, z0=0, z1=4))
        world = Waters(pos=(0.5, 64.0, 2.0), blocks=blocks, fish=(6.0, 62.5, 2.5),
                       drift_to=(6.0, 62.5, 3.5))
        state = self.run_skill(world)
        self.assertEqual(state.count("cod_bucket"), 1)
        moves = [args for name, args in world.calls if name == "move_to" and "error" not in args]
        self.assertEqual(len(moves), 2, f"应先接近一次再追一步，实际 {moves}")
        self.assertGreaterEqual(world.drifts, 1)

    def test_lush_cave_axolotl_is_caught_from_shallow_pool_without_surface_route(self):
        """C-1531 ④：繁茂洞穴浅水池边直接捞美西螈，不要求先回地表或干岸。"""
        world = Waters(pos=(0.5, 20.6, 0.5), blocks=_water_pool(1, 6, surface=21, bottom=18),
                       fish=(3.5, 20.0, 0.5), mob="axolotl")
        world.st.update(biome="lush_caves", on_ground=False, in_water=True, submerged=False)
        state = self.run_skill(world, target="axolotl")
        self.assertEqual(state.count("axolotl_bucket"), 1)
        self.assertFalse(any(name == "move_to" for name, _ in world.calls))

    def test_travel_check_allows_a_roofed_mine_bank_and_blocks_night_open_water(self):
        """C-1561：有顶矿道岸位夜里也能钓；没有顶的露天岸位夜里仍等天亮。"""
        roofed = Waters(pos=(0.5, 64.0, 0.5), blocks=_water_pool(3, 10), fish=(6.0, 62.5, 0.5))
        ex, state = roofed.session()
        memo_for(state).set_mine_shaft((0, 66, 0), lowest_pos=(0, 63, 0),
                                       route=[(0, 66, 0), (0, 65, 0), (0, 64, 0), (0, 63, 0)])
        _require_fishing_travel(state, state.st)  # 不抛：矿道里也能出发去水域
        with self.assertRaises(Replan):
            _require_fishing_travel(state, {**state.st, "submerged": True})
        _require_fishing_travel(state, {**state.st, "is_day": False, "time_of_day": 16000})

        open_world = Waters(pos=(0.5, 64.0, 0.5), blocks=_water_pool(3, 10), fish=(6.0, 62.5, 0.5))
        _, night_state = open_world.session()
        with self.assertRaises(EnvBlocked) as night:
            _require_fishing_travel(night_state, {**night_state.st, "is_day": False, "time_of_day": 16000})
        self.assertEqual(night.exception.wake_on, "day")


if __name__ == "__main__":
    unittest.main()
