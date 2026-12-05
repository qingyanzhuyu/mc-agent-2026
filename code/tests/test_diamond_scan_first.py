"""One-action control-flow checks for an exposed ore behind a cave wall."""
from math import dist
import unittest

from mcagent.client import ApiError
from mcagent.runtime import EnvBlocked
from mcagent.skills.diamond import MineDiamond
from mcagent.skills.diamond_wall import mine_wall_ore, wall_plan
from mcagent.skills.testing import GridWorld, drive
from mcagent.skills.world_memo import memo_for


ORE = (4, -56, 0)
ORIGIN = (0, -56, 0)


class WallWorld(GridWorld):
    def __init__(self, *, hp=20, cobble=20, equipped=True, start_y=-56,
                 mobs=(), sculk=False, ore=ORE, second=None):
        self.targets = (ore,) if second is None else (ore, second)
        xs = [0, *(t[0] for t in self.targets)]
        blocks = {(x, y, z): "deepslate" for x in range(min(xs) - 4, max(xs) + 5)
                  for y in range(-59, max(-51, start_y + 4)) for z in range(-3, 4)}
        for cell in ((0, start_y, 0), (0, start_y + 1, 0)):
            del blocks[cell]
        for target in self.targets:
            x, y, z = target
            far = x + (1 if x > 0 else -1)
            blocks[target] = "deepslate_diamond_ore"
            blocks[(far, y, z)] = "cave_air"
            del blocks[(far, y + 1, z)]
        if sculk:
            blocks[(5, -55, 0)] = "sculk_sensor"
        items = {"iron_pickaxe": 1, "cobblestone": cobble, "torch": 1}
        if equipped:
            items["shield"] = 1
        super().__init__(pos=(0.5, start_y, 0.5), blocks=blocks, items=items)
        self.st.update(health=hp, dimension="overworld")
        self.mobs = mobs
        self.equipped = equipped

    def inventory(self, timeout=10):
        snapshot = super().inventory(timeout)
        for entry in snapshot["items"]:
            if entry["name"] == "iron_pickaxe":
                entry["durability"] = [250, 250]
        # C-1621 的近场钻矿路径会先 equip 铁镐再挖，需要 /inventory 回报手上的镐
        held = getattr(self, "held", None)
        snapshot["held"] = next((dict(entry) for entry in snapshot["items"] if entry["name"] == held), None)
        if not self.equipped:
            return snapshot
        return {**snapshot, "offhand": {"name": "shield"},
                "armor": {"chest": {"name": "iron_chestplate"}}}

    def equip(self, item, slot="hand", *, stop_on=None):
        result = super().equip(item, slot, stop_on=stop_on)
        if slot == "hand":
            self.held = item
        return result

    def get_entities(self, radius=32, types=None):
        self.calls.append(("entities", {"radius": radius}))
        return {"entities": [{"name": mob, "pos": [5, -56, 0]} for mob in self.mobs]}

    def find_blocks(self, *, types, radius, limit, properties=None, mature=None):
        for name in types:
            if name.startswith("flowing_"):
                raise ApiError("bad_args", f"unknown block {name}")
        self.calls.append(("find_blocks", {"types": types, "radius": radius}))
        return {"blocks": [{"name": name, "pos": pos} for pos, name in self.blocks.items()
                           if name in types and dist(self.st["pos"], pos) <= radius][:limit]}

    def craft(self, item, count=1, *, stop_on=None):
        assert item == "torch" and count == 1
        for material in ("coal", "stick"):
            self._need(material)
            self.items[material] -= 1
        self.items["torch"] = self.items.get("torch", 0) + 4
        return {"crafted": item, "gained": 4, "used_table": False}

    def dig(self, pos, collect=True, *, tool=None, stop_on=None):
        self.assert_no_pathing_pickup(collect)
        result = super().dig(pos, collect=collect, tool=tool, stop_on=stop_on)
        if tuple(pos) in self.targets:
            self.items["diamond"] = self.items.get("diamond", 0) + 1  # Passive pickup without pathing.
        return result

    @staticmethod
    def assert_no_pathing_pickup(collect):
        if collect:
            raise AssertionError("auto-collect may path into the cave")


class DiamondWallTest(unittest.TestCase):
    def work(self, world):
        ex, state = world.session()
        plan = wall_plan(world.st, ORE)
        steps = drive(mine_wall_ore(ex, state, ORE, plan, known_air={ORIGIN, (0, -55, 0)},
                                   protected=(), pick="iron_pickaxe", guard=lambda: None), ex)
        return steps

    def test_last_cut_is_ore_and_next_action_seals_then_retreats(self):
        # Explicitly drive the action generator to enforce one action per yield.
        world = WallWorld()
        self.work(world)
        actions = [(name, row["pos"]) for name, row in world.calls if name in {"dig", "place", "move_to"}]
        breach = actions.index(("dig", list(ORE)))
        self.assertEqual(actions[breach + 1], ("place", list(ORE)))
        self.assertTrue(all(pos[0] < ORE[0] for name, pos in actions if name == "move_to"))
        self.assertEqual(world.st["pos"], [0.5, -56, 0.5])
        self.assertEqual(world.blocks[ORE], "cobblestone")
        self.assertEqual(world.items["diamond"], 1)

    def test_crafts_torches_in_the_gallery_before_opening_and_sealing(self):
        world = WallWorld()
        del world.items["torch"]
        world.items.update(coal=1, stick=1)

        steps = self.work(world)

        crafted = next(i for i, row in enumerate(steps) if row["op"] == "craft")
        self.assertEqual(steps[crafted]["item"], "torch")
        self.assertEqual([row.get("reason") for row in steps[crafted + 1:crafted + 4]],
                         ["diamond_wall_light", "diamond_wall_opening", "diamond_wall_seal"])
        self.assertEqual(world.items["diamond"], 1)
        self.assertEqual(world.blocks[ORE], "cobblestone")

    def test_minimum_hp_and_cobblestone_open_and_reseal_without_armor_or_shield(self):
        world = WallWorld(hp=14, cobble=8, equipped=False)
        self.work(world)
        self.assertEqual(world.items["diamond"], 1)
        self.assertEqual(world.blocks[ORE], "cobblestone")
        self.assertFalse(any(op == "equip" for op, _ in world.calls))

    def test_low_hp_or_cobblestone_never_opens(self):
        for world in (WallWorld(hp=13), WallWorld(cobble=7)):
            with self.subTest(world=world.items):
                self.work(world)
                self.assertEqual(world.blocks[ORE], "deepslate_diamond_ore")
                self.assertFalse(any(op == "dig" for op, _ in world.calls))

    def test_skeleton_creeper_group_and_sculk_do_not_open(self):
        for world in (WallWorld(mobs=("skeleton",)), WallWorld(mobs=("creeper",)),
                      WallWorld(mobs=("zombie",) * 3), WallWorld(sculk=True)):
            with self.subTest(mobs=world.mobs):
                self.work(world)
                self.assertEqual(world.blocks[ORE], "deepslate_diamond_ore")
                self.assertEqual(world.st["pos"], [0.5, -56, 0.5])

    def test_remote_wall_precedes_fishbone_and_skips_skeleton_at_first_target(self):
        remote = (-36, -56, 0)
        world = WallWorld(mobs=("skeleton",), second=remote)
        ex, state = world.session()
        drive(MineDiamond(count=1), ex, state, max_steps=250)
        self.assertEqual(world.blocks[ORE], "deepslate_diamond_ore")
        self.assertEqual(world.blocks[remote], "cobblestone")
        self.assertEqual(state.count("diamond"), 1)
        self.assertEqual(world.st["pos"], [0.5, -56, 0.5])
        self.assertTrue(any(op == "find_blocks" and row["radius"] == 128 for op, row in world.calls))
        self.assertTrue(all(row["pos"][2] == 0 for op, row in world.calls if op == "dig"))

    def test_radar_folds_descent_toward_dry_ore_forty_cells_away_and_seals(self):
        dry, near_lava = (-40, -24, 0), (20, -24, 0)
        world = WallWorld(start_y=-20, equipped=False, ore=dry, second=near_lava)
        world.blocks[(20, -21, 10)] = "lava"
        world.blocks[(-41, -24, 0)] = "air"  # No section metadata; the wall pass must re-read this face.
        ex, state = world.session()
        steps = drive(MineDiamond(count=1), ex, state, max_steps=250)

        first_move = next(row["pos"] for row in steps if row["op"] == "move_to")
        self.assertEqual(first_move, [-0.5, -21, 0.5])
        opened = next(i for i, row in enumerate(steps) if row.get("reason") == "diamond_wall_opening")
        self.assertEqual(steps[opened]["pos"], list(dry))
        self.assertEqual(steps[opened + 1]["reason"], "diamond_wall_seal")
        self.assertEqual(world.blocks[near_lava], "deepslate_diamond_ore")
        self.assertEqual(world.blocks[dry], "cobblestone")
        self.assertEqual(state.count("diamond"), 1)

    def test_wall_handoff_accepts_verified_stair_headroom_without_cutting_a_flat_tread(self):
        ore = (-2, -56, 0)
        world = WallWorld(start_y=-55, equipped=False, ore=ore)
        ex, state = world.session()
        memo_for(state).record_exposed_ore("diamond_ore", "deepslate_diamond_ore", ore, cave_adjacent=True)
        steps = drive(MineDiamond(count=1), ex, state)

        moves = [row["pos"] for row in steps if row["op"] == "move_to"]
        self.assertEqual(moves, [[-0.5, -56, 0.5]])
        self.assertEqual(world.blocks[ore], "cobblestone")
        self.assertEqual(state.count("diamond"), 1)

    def test_guided_descent_hands_off_when_three_gallery_steps_reach_the_ore_face(self):
        ore = (-5, -56, 0)
        world = WallWorld(start_y=-55, equipped=False, ore=ore)
        ex, state = world.session()
        memo_for(state).record_exposed_ore("diamond_ore", "deepslate_diamond_ore", ore, cave_adjacent=True)
        steps = drive(MineDiamond(count=1), ex, state)

        moves = [row for row in steps if row["op"] == "move_to"]
        self.assertEqual(moves[0]["pos"], [-0.5, -56.0, 0.5])
        # From that tread the ore is four blocks away, but the gallery ends one short.
        self.assertEqual(moves[1].get("reason"), "diamond_wall_gallery")
        opened = next(i for i, row in enumerate(steps) if row.get("reason") == "diamond_wall_opening")
        self.assertEqual(steps[opened]["pos"], list(ore))
        self.assertEqual(steps[opened + 1]["reason"], "diamond_wall_seal")
        self.assertEqual(world.st["pos"], [-0.5, -56.0, 0.5])
        self.assertEqual(world.blocks[ore], "cobblestone")
        self.assertEqual(state.count("diamond"), 1)

    def test_blocked_descent_does_not_retry_for_another_lower_ore(self):
        ores = ((10, -50, 0), (-12, -51, 0))
        world = WallWorld(start_y=-47, ore=ores[0], second=ores[1])
        for x, z in ((0, -1), (1, 0), (0, 1), (-1, 0)):
            for y in range(-49, -44):
                world.blocks[x, y, z] = "bedrock"
        ex, state = world.session()
        for ore in ores:
            memo_for(state).record_exposed_ore("diamond_ore", "deepslate_diamond_ore", ore, cave_adjacent=True)

        def attempt():
            with self.assertRaises(EnvBlocked) as blocked:
                yield from MineDiamond(count=1).run(ex, state)
            # C-1621：钻石层（Y<=16）下探受阻保留井道、短冷却续探，不再锁区块
            self.assertEqual((blocked.exception.wake_on, blocked.exception.retry_after_s), ("cooldown", 15.0))

        steps = drive(attempt(), ex)

        vetoes = [row["result"]["reasons"] for row in steps if row["op"] == "descent_blocked"]
        self.assertEqual(len(vetoes), 1)
        self.assertEqual(set(vetoes[0]), {"north", "east", "south", "west"})
        self.assertEqual(world.st["pos"], [0.5, -47, 0.5])

    def test_unenclosed_north_stance_does_not_hide_ore_from_lower_south_gallery(self):
        ore = (2, -55, 1)
        world = WallWorld(start_y=-55, ore=ore)
        world.blocks[0, -55, -1] = "cave_air"
        for x, z in ((0, -1), (1, 0), (-1, 0)):
            world.blocks[x, -57, z] = "air"  # Only the south stair has footing.
        ex, state = world.session()
        memo_for(state).record_exposed_ore("diamond_ore", "deepslate_diamond_ore", ore, cave_adjacent=True)

        steps = drive(MineDiamond(count=1), ex, state)

        first_move = next(row["pos"] for row in steps if row["op"] == "move_to")
        self.assertEqual(first_move, [0.5, -56, 1.5])
        opened = next(i for i, row in enumerate(steps) if row.get("reason") == "diamond_wall_opening")
        self.assertEqual(steps[opened]["pos"], list(ore))
        self.assertEqual(steps[opened + 1]["reason"], "diamond_wall_seal")
        self.assertEqual(world.blocks[ore], "cobblestone")
        self.assertEqual(state.count("diamond"), 1)

    def test_abort_after_opening_closes_the_wall_before_releasing_skill(self):
        world = WallWorld()
        ex, state = world.session()
        flow = mine_wall_ore(ex, state, ORE, wall_plan(world.st, ORE),
                             known_air={ORIGIN, (0, -55, 0)}, protected=(),
                             pick="iron_pickaxe", guard=lambda: None)
        try:
            for step in flow:
                if step.get("reason") == "diamond_wall_opening":
                    self.assertNotIn(ORE, world.blocks)
                    break
            else:
                self.fail("fixture never opened the wall")
        finally:
            flow.close()
        self.assertEqual(world.blocks[ORE], "cobblestone")

    def test_lava_shelf_under_cave_vetoes_opening(self):
        world = WallWorld()
        world.blocks[(6, -59, 0)] = "lava"
        self.work(world)
        self.assertEqual(world.blocks[ORE], "deepslate_diamond_ore")

    def test_lava_within_sixteen_cells_vetoes_opening(self):
        world = WallWorld()
        world.blocks[(18, -56, 0)] = "lava"
        self.work(world)
        self.assertEqual(world.blocks[ORE], "deepslate_diamond_ore")

    def test_lit_return_tread_can_start_the_next_wall_target(self):
        near, other = (2, -56, 0), (-2, -56, 0)
        world = WallWorld(ore=near, second=other)
        ex, state = world.session()
        drive(MineDiamond(count=2), ex, state)
        self.assertEqual(world.blocks[ORIGIN], "torch")
        self.assertEqual(world.blocks[near], "cobblestone")
        self.assertEqual(world.blocks[other], "cobblestone")
        self.assertEqual(state.count("diamond"), 2)
