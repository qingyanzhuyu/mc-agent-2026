"""Mine-exit regressions for starvation and section-backed riverbed bypasses."""
import unittest

from mcagent.client import ApiError, Client, Config
from mcagent.runtime import Replan, State
from mcagent.skills import mine_exit_steps, surface_return
from mcagent.skills.scripted_world import ScriptedWorld
from mcagent.skills.testing import CountingExecutor, drive
from tests.test_terrain_view import _Clock, _Gateway
from tests.test_underground_surface_return_gate import CutPillarWorld, PillarExitWorld


START = (0.5, 59, 0.5)
ROOFED_START = {(0, 58, 0): "stone", (0, 64, 0): "stone"}


def session(*, control=False, blocks=ROOFED_START):
    world = ScriptedWorld(pos=START, blocks=blocks)
    world.supports = lambda name: control
    world.st.update(food=0, health=12.0, dimension="overworld")
    ex, state = world.session()
    state.drain(world)  # Establish the event cursor before injecting live damage.
    return world, ex, state


def record_hurt(world, state, source, *, damage=1, **extra):
    seq = state.last_seq + 1
    world.queue("events", {"events": [{"type": "hurt", "seq": seq, "source": source,
                                      "health": world.st["health"], "damage": damage, **extra}],
                           "last_seq": seq})
    state.drain(world)


class StarvingMineExitTest(unittest.TestCase):
    def test_starvation_tick_during_movement_does_not_end_the_surface_skill(self):
        for control in (False, True):
            with self.subTest(control=control):
                world, ex, state = session(control=control, blocks={**ROOFED_START, (1, 59, 0): "stone"})
                surface_return.remember_underground(state)
                record_hurt(world, state, "starve")
                self.assertEqual(surface_return.ReturnToSurface.blocked(state), "")

                def climb(w, *, pos, stop_on, **_):
                    w.st["health"] -= 1
                    record_hurt(w, state, "starve")
                    if "hurt" in (stop_on or ("hurt", "death")):
                        raise ApiError("interrupted", "hurt", {"cause": "hurt"})
                    w.st["pos"] = list(pos)
                    return {"pos": list(pos)}

                if control:
                    def jump(w, **keys):
                        return climb(w, pos=(1.5, 60, 0.5), stop_on=keys.get("stop_on"))

                    world.queue("control", jump, {"released": True})
                else:
                    world.queue("move_to", climb)

                records = drive(surface_return.ReturnToSurface(), ex, state)

                self.assertEqual(records[-1]["op"], "surface_confirmed")
                self.assertEqual(surface_return.confirmed_surface(state), (1, 60, 0))
                self.assertEqual(state.hp, 11.0)
                world.assert_exhausted()

    def test_guard_accepts_individual_ticks_before_events_arrive_and_updates_baseline(self):
        world, ex, state = session()
        guard = surface_return._Guard(ex, state)
        self.assertEqual(mine_exit_steps.exit_stop_on(state), ("death",))
        world.st["nearest_hostile"] = {"name": "zombie", "dist": 16.1}
        for hp in (11, 10):
            world.st["health"] = hp
            self.assertEqual(guard.check()["health"], hp)

    def test_limits_keep_hurt_stop_and_abort_at_the_next_check(self):
        for status in ({"health": 4}, {"food": 1}, {"nearest_hostile": {"name": "zombie", "dist": 16}},
                       {"in_water": True}, {"submerged": True}, {"in_lava": True}, {"on_fire": True}):
            with self.subTest(status=status):
                world, ex, state = session()
                guard = surface_return._Guard(ex, state)
                world.st.update(status)
                state.refresh_status(world, max_age_s=0)
                self.assertEqual(mine_exit_steps.exit_stop_on(state), ("hurt", "death"))
                if "food" in status:
                    world.st["health"] -= 1
                with self.assertRaisesRegex(Replan, "返表遇险"):
                    guard.check()

    def test_other_damage_and_large_health_loss_are_not_starvation(self):
        for source, damage, extra in ((None, 2, {}), ("mob_attack", 1, {}), ("fall", 1, {}),
                                      ("lava", 1, {}), ("in_fire", 1, {}), ("drown", 1, {}),
                                      ("in_wall", 1, {}), ("starve", 1, {"source_entity": {"id": 3}}),
                                      ("starve", 2, {})):
            with self.subTest(source=source, damage=damage, extra=extra):
                world, ex, state = session()
                guard = surface_return._Guard(ex, state)
                world.st["health"] -= damage
                if source:
                    record_hurt(world, state, source, damage=damage, **extra)
                    self.assertEqual(mine_exit_steps.exit_stop_on(state), ("hurt", "death"))
                with self.assertRaisesRegex(Replan, "返表遇险"):
                    guard.check()

    def test_partial_movement_receipt_is_checked_against_live_health_and_cause(self):
        dest = (1, 60, 0)
        for cause, source in (("hurt", "starve"), ("hurt", "arrow"), ("hurt", None), ("stop", "starve")):
            with self.subTest(cause=cause, source=source):
                world, ex, state = session(blocks={**ROOFED_START, (1, 59, 0): "stone"})
                record_hurt(world, state, "starve")  # An old starvation tick cannot excuse a new unknown hit.
                guard = surface_return._Guard(ex, state)

                def partial(w, **_):
                    w.st["health"] -= 1
                    if source:
                        record_hurt(w, state, source)
                    return {"pos": list(START), "interrupted_by": cause}

                world.queue("move_to", partial)
                outcome = []

                def attempt():
                    outcome.append((yield from mine_exit_steps.execute_step(
                        guard, (0, 59, 0), mine_exit_steps.Step(dest), set())))

                if cause == "hurt" and source == "starve":
                    drive(attempt(), ex)
                    self.assertEqual(outcome, [((0, 59, 0), "短阶未登上")])
                else:
                    with self.assertRaises(Replan):
                        drive(attempt(), ex)
                world.assert_exhausted()


class PillarSupportTest(unittest.TestCase):
    def test_interactive_support_rejects_open_and_cut_pillar_plans(self):
        for world_type, planner in (
            (PillarExitWorld, lambda ex, cell: mine_exit_steps.pillar_landings(ex, cell, 24, sky_open=True)),
            (CutPillarWorld, lambda ex, cell: mine_exit_steps.cut_pillar_landings(
                ex, cell, 24, [("stone_pickaxe", 30)])),
        ):
            for material in ("minecraft:furnace", "crafting_table", "blast_furnace", "smoker",
                             "chest", "trapped_chest", "barrel", "ender_chest", "anvil"):
                with self.subTest(world=world_type.__name__, material=material):
                    world = world_type()
                    origin = mine_exit_steps.block_cell(world.st["pos"])
                    ex, _ = world.session()
                    self.assertTrue(list(planner(ex, origin)))  # The stone column is otherwise viable.
                    support = mine_exit_steps.above(origin, -1)
                    world.blocks[support] = material
                    world.invalidate_block_cache(support)
                    self.assertEqual(list(planner(ex, origin)), [])

    def test_return_to_surface_steps_off_workstation_and_pillars_from_stone(self):
        for material in ("furnace", "crafting_table"):
            with self.subTest(material=material):
                world = CutPillarWorld()
                start = (-0.5, 40, 0.5)
                world.st["pos"] = list(start)
                world.blocks[-1, 39, 0] = material
                del world.blocks[-1, 40, 0]
                del world.blocks[-1, 41, 0]
                world.edges.add((start, world.bottom))
                ex, state = world.session()
                surface_return.remember_underground(state)

                drive(surface_return.ReturnToSurface(), ex, state)

                self.assertEqual(world.moves, [world.bottom, world.rim])
                self.assertEqual(world.placed, [("cobblestone", (0, y, 0)) for y in range(40, 64)])
                self.assertEqual(world.blocks[-1, 39, 0], material)

    def test_execute_pillar_rejects_workstation_replacing_planned_support(self):
        world = PillarExitWorld()
        ex, state = world.session()
        origin = mine_exit_steps.block_cell(world.st["pos"])
        dest = next(mine_exit_steps.pillar_landings(ex, origin, 24, sky_open=True))
        world.blocks[mine_exit_steps.above(origin, -1)] = "furnace"

        drive(mine_exit_steps.execute_pillar(surface_return._Guard(ex, state), origin, dest), ex, state)

        self.assertEqual(world.placed, [])
        self.assertEqual(tuple(world.st["pos"]), mine_exit_steps.center(origin))

    def test_first_gateway_place_error_blocks_pad_and_releases_jump(self):
        class FailingPlace(CutPillarWorld):
            def place(self, item, pos=None, *, stop_on=None):
                self.attempts.append(tuple(pos))
                if len(self.attempts) == 1:
                    raise ApiError(self.code, "placement rejected")
                return super().place(item, pos, stop_on=stop_on)

        for code in ("use_window_api", "ERR_ASSERTION"):
            with self.subTest(code=code):
                world = FailingPlace()
                world.code, world.attempts = code, []
                ex, state = world.session()
                origin = mine_exit_steps.block_cell(world.bottom)
                dest, cut_top = next(mine_exit_steps.cut_pillar_landings(ex, origin, 24, [("stone_pickaxe", 30)]))

                def run():
                    return drive(mine_exit_steps.execute_pillar(
                        surface_return._Guard(ex, state), origin, dest, cut_top=cut_top), ex, state)

                self.assertEqual(run()[-1]["error_code"], code)
                self.assertFalse(world.st["jumping"])
                self.assertEqual(list(mine_exit_steps.cut_pillar_landings(
                    ex, origin, 24, [("stone_pickaxe", 30)], state=state)), [])
                run()
                self.assertEqual(world.attempts, [origin])


class ShortTreadPlacementTest(unittest.TestCase):
    def test_rejected_pad_is_skipped_and_existing_stair_remains_usable(self):
        origin = (0, 59, 0)
        pad = (1, 59, 0)
        alternate = (-1, 60, 0)
        for code in ("ERR_ASSERTION", "use_window_api"):
            with self.subTest(code=code):
                world = ScriptedWorld(pos=START, items={"cobblestone": 4}, blocks={
                    **ROOFED_START, (1, 58, 0): "stone", (-1, 59, 0): "stone",
                })
                world.supports = lambda name: False
                world.queue("place", ApiError(code, "placement rejected"))
                ex, state = world.session()
                guard = surface_return._Guard(ex, state)
                step = mine_exit_steps.Step((1, 60, 0), pad=pad)
                outcomes = []

                def climb():
                    for candidate in (step, step, mine_exit_steps.Step(alternate)):
                        outcomes.append((yield from mine_exit_steps.execute_step(guard, origin, candidate, set())))

                records = drive(climb(), ex, state)
                self.assertEqual([(r["pos"], r["error_code"]) for r in records if r["op"] == "place"],
                                 [(list(pad), code)])
                self.assertEqual(outcomes, [(origin, "垫脚未确认"), (origin, "短阶需要的挖放或移动格仍在退避"),
                                            (alternate, None)])
                self.assertEqual(tuple(world.st["pos"]), mine_exit_steps.center(alternate))
                world.assert_exhausted()


class _RiverGateway(_Gateway):
    def __init__(self, *, bank=15):
        super().__init__()
        self.position = [0.5, 45, 8.5]
        self.motion['on_ground'] = True
        self.cuts = []
        self.blocks[0, 44, 8] = 'stone'
        self.blocks[0, 47, 8] = 'water'
        for x in range(1, bank + 1):
            for y in range(44, 48):
                self.blocks[x, y, 8] = 'stone'
        for x in range(bank):
            self.blocks[x, 48, 8] = 'water'
        self.blocks[bank, 48, 8] = 'grass_block'
        self.blocks[bank + 1, 45, 8] = 'stone'
        # Masked corridor rock remains geometry-only until it is rechecked next to the bot.
        self.section_names[12, 45, 8] = 'occluded'
        self.section_names[12, 44, 8] = 'occluded'

    def block_at(self, cell):
        if self.name_at(cell) == 'grass_block':
            return {'name': 'grass_block', 'pos': list(cell), 'properties': {'snowy': False},
                    'diggable': True, 'hardness': 0.6}
        return super().block_at(cell)

    def __call__(self, path, body=None, method='POST', timeout=30):
        if path == 'inventory':
            pick = {'name': 'stone_pickaxe', 'count': 1, 'durability': [129 - len(self.cuts), 131]}
            return {'items': [pick], 'held': pick}
        if path == 'move_to':
            self.position = [body['x'], body['y'], body['z']]
            return {'pos': self.position}
        if path == 'dig':
            cell = self._cell(body)
            self.cuts.append(cell)
            self.section_names.pop(cell, None)
        return super().__call__(path, body, method, timeout)


class RiverbedExitTest(unittest.TestCase):
    def session(self, **kwargs):
        gateway = _RiverGateway(**kwargs)
        client = Client(Config('http://example.invalid', '', '', max_rps=100000, block_cache_ttl_s=15),
                        log=lambda _: None)
        self.addCleanup(client.session.close)
        client._call = gateway
        client.terrain_view = type(client.terrain_view)(client, clock=_Clock())
        client._route_support['control'] = False
        state = State()
        state.set_status(client.status())
        state.set_inventory(client.inventory())
        return gateway, CountingExecutor(client, state)

    def plan(self, ex, stock=None, *, entries=()):
        search = mine_exit_steps.StepSearch(ex, set(), set(), {}, set(), 0)
        return search.bypass_for_stairs(
            (0, 45, 8), mine_exit_steps.pick_stock(ex.state) if stock is None else stock, set(), entries=entries)

    def test_fifteen_column_dry_bypass_connects_to_first_stair_without_point_scan(self):
        gateway, ex = self.session()
        route = self.plan(ex)
        self.assertEqual([hop.dest for hop in route], [(x, 45, 8) for x in range(1, 16)] + [(16, 46, 8)])
        self.assertFalse({cell for cell in gateway.reads if cell[0] > 10})
        guard = surface_return._Guard(ex, ex.state)

        def climb():
            origin = (0, 45, 8)
            for hop in route:
                self.assertEqual((yield from mine_exit_steps.execute_step(guard, origin, hop, set())), (hop.dest, None))
                origin = hop.dest

        drive(climb(), ex)
        self.assertEqual(gateway.cuts, [(x, y, 8) for x in range(1, 16) for y in (45, 46)] + [(15, 47, 8)])
        self.assertEqual(gateway.position, [16.5, 46, 8.5])
        self.assertEqual([gateway.blocks[x, 48, 8] for x in range(15)], ['water'] * 15)

    def test_extended_bypass_rejects_wet_corridor_and_a_bank_beyond_cap(self):
        for bank, obstruction in ((15, {(12, 47, 8): 'water'}), (15, {(12, 46, 9): 'lava'}),
                                  (15, {(12, 46, 9): 'seagrass'}), (25, {})):
            with self.subTest(bank=bank, obstruction=obstruction):
                gateway, ex = self.session(bank=bank)
                gateway.blocks.update(obstruction)
                route = self.plan(ex)
                self.assertEqual([hop.dest for hop in route], [(x, 45, 8) for x in range(1, 5)])
                self.assertFalse({cell for cell in gateway.reads if cell[0] > 10})

    def test_equally_dry_banks_prefer_the_direction_of_a_known_mine_entry(self):
        gateway, ex = self.session()
        gateway.blocks.update({(-x, y, z): kind for (x, y, z), kind in gateway.blocks.items() if x > 0})
        route = self.plan(ex, entries=((-16, 8),))
        self.assertEqual([hop.dest for hop in route], [(-x, 45, 8) for x in range(1, 16)] + [(-16, 46, 8)])

    def test_extended_bypass_requires_known_wear_to_cover_tunnel_and_stair(self):
        for left in (36, None):  # 31 cuts plus the existing six-use reserve.
            with self.subTest(left=left):
                _, ex = self.session()
                route = self.plan(ex, (('stone_pickaxe', left),))
                self.assertTrue(all(hop.dest[1] == 45 and hop.dest[0] <= 8 for hop in route))

    def test_water_arriving_after_planning_stops_the_first_cut(self):
        gateway, ex = self.session()
        first, *_ = self.plan(ex)
        wet_roof = (1, 47, 8)
        gateway.blocks[wet_roof] = 'water'
        ex.client.invalidate_block_cache(wet_roof)
        guard = surface_return._Guard(ex, ex.state)

        def attempt():
            self.assertEqual(
                (yield from mine_exit_steps.execute_step(guard, (0, 45, 8), first, set()))[0], (0, 45, 8))

        drive(attempt(), ex)
        self.assertEqual(gateway.cuts, [])
