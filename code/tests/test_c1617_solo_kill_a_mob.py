import math
import unittest
from time import monotonic

from mcagent.loop.draft_scores import ADVANCEMENT_SCORES_V2
from mcagent.loop.goals import GOAL_MAP
from mcagent.loop.objective_opportunities import opening_score_ready
from mcagent.loop.opportunity import choose_open_hunt_priority
from mcagent.loop.policy import RulePlanner
from mcagent.runtime import EnvBlocked
from mcagent.skills.combat import HuntMob, solo_hunt_seen
from mcagent.skills.combat_scene import KILL_MOB
from mcagent.skills.surface_return import remember_underground
from mcagent.skills.testing import drive
from mcagent.skills.world_memo import memo_for
from test_combat import CombatWorld, mob


class SoloFirstKillTests(unittest.TestCase):
    def setup_hunt(self, distance=9, *, hp=14, shield=False, second=None, cave=False,
                   sword="iron_sword", species="zombie"):
        y = 40 if cave else 64
        target = mob(species, pos=(0.5 + distance, y, 0.5))
        other = [] if second is None else [mob("skeleton", identifier=92, pos=(0.5, y, 0.5 + second))]
        items = {sword: 1, "stone_pickaxe": 1, **({"shield": 1} if shield else {})}
        world = CombatWorld(items, held=sword, offhand="shield" if shield else None,
                            entities=[target, *other])
        if cave:
            world.blocks = {(x, y - 1, z): "stone" for x in range(-4, 16) for z in range(-1, 2)}
            world.blocks.update({(x, y + 2, z): "stone" for x in range(-4, 16) for z in range(-1, 2)})
        world.st.update(pos=[0.5, y, 0.5], on_ground=True, is_day=True, health=hp,
                        nearest_hostile=dict(id=target["id"], name=species, dist=distance))
        ex, state = world.session()
        if cave:
            remember_underground(state)
        state.record_entity_observation(state.world_scope(), monotonic(), world.st["pos"], 14,
                                        ("hostile",), world.entities)
        return world, ex, state

    @staticmethod
    def arrive(world, *, pos, rng, **_):
        world.st["pos"] = [pos[0] - rng, pos[1], pos[2]]
        world.st["nearest_hostile"]["dist"] = math.dist(world.st["pos"], pos)
        return {"pos": world.st["pos"]}

    def test_hint_window_health_and_isolation(self):
        for distance, health, shield, second, expected in (
            (3.49, 20, False, None, False), (3.5, 14, False, None, True),
            (12, 14, False, 14, True), (12.1, 20, False, None, False),
            (8, 13, False, None, False), (8, 12, True, None, True),
            (8, 20, True, 10, False),
        ):
            with self.subTest(distance=distance, health=health, shield=shield, second=second):
                _, _, state = self.setup_hunt(distance, hp=health, shield=shield, second=second)
                self.assertEqual(solo_hunt_seen(state, state.snapshot()), expected)

    def test_cave_dispatch_approaches_then_kills_once(self):
        world, ex, state = self.setup_hunt(9, hp=12, shield=True, cave=True, sword="stone_sword")
        rules = RulePlanner()
        plan = rules.choose_urgent_survival_or_safe_mode(state)
        self.assertEqual(plan.goal_work_for, "kill_a_mob")

        world.queue("move_to", self.arrive)
        world.attack_result(progress=(KILL_MOB,))
        drive(plan.skill, ex, state)
        self.assertEqual(ex.acts, ["move_to", "attack"])
        attack = next(request for op, request in world.calls if op == "attack")
        self.assertIs(attack["chase"], False)
        rules.completed_advancements.add(KILL_MOB)
        _, _, next_state = self.setup_hunt(9, hp=12, shield=True, cave=True)
        self.assertIsNone(choose_open_hunt_priority(rules, next_state, next_state.snapshot(), max_distance=10))

    def test_surface_iron_rush_takes_local_hunt_but_respects_urgent_escape(self):
        for distance, should_hunt in ((9, True), (11, False), (4.8, False)):
            with self.subTest(distance=distance):
                _, _, state = self.setup_hunt(distance, hp=20)
                rules = RulePlanner(gate_first_iron=True)
                self.assertTrue(rules.first_iron_rush(state))
                plan = rules.choose_urgent_survival_or_safe_mode(state)
                self.assertEqual(plan is not None and plan.goal_work_for == "kill_a_mob", should_hunt)

    def test_cave_live_scan_keeps_dispatch_distance_limit(self):
        world, ex, state = self.setup_hunt(9, cave=True)
        plan = RulePlanner().choose_urgent_survival_or_safe_mode(state)
        self.assertEqual(plan.goal_work_for, "kill_a_mob")
        world.entities[0]["pos"][0] += 2
        world.st["nearest_hostile"]["dist"] = 11
        with self.assertRaises(EnvBlocked):
            drive(plan.skill, ex, state)
        self.assertEqual(ex.acts, [])

    def test_surface_spider_at_twelve_with_distant_hostile(self):
        world, ex, state = self.setup_hunt(12, species="spider", second=14)
        plan = RulePlanner().choose_urgent_survival_or_safe_mode(state)
        self.assertEqual(plan.goal_work_for, "kill_a_mob")
        world.queue("move_to", self.arrive)
        world.attack_result(progress=(KILL_MOB,))
        drive(plan.skill, ex, state)
        self.assertEqual(ex.acts, ["move_to", "attack"])
        self.assertEqual([row["name"] for row in world.entities], ["skeleton"])

    def test_live_scan_rejects_second_hostile_near_target(self):
        world, ex, state = self.setup_hunt(11)
        world.entities.append(mob("skeleton", identifier=92, pos=(17.5, 64, 0.5)))
        with self.assertRaises(EnvBlocked):
            drive(HuntMob(target="zombie", solo_only=True), ex, state)
        self.assertEqual(ex.acts, [])

    def test_post_diamond_opening_score_and_completed_cutoff(self):
        _, _, state = self.setup_hunt(12)
        goal = GOAL_MAP["kill_a_mob"]
        completed = {"minecraft:story/mine_diamond"}
        # 官方计分表 5 分（12-05 赛后改回）；优先级由 opening_score_ready 的落单首杀分支保证，不靠抬分值
        self.assertEqual(goal.score, 5)
        self.assertEqual(ADVANCEMENT_SCORES_V2[KILL_MOB], 5)
        self.assertTrue(opening_score_ready(goal, goal, state, state.snapshot(), memo_for(state), completed))
        self.assertFalse(opening_score_ready(goal, goal, state, state.snapshot(), memo_for(state), completed | {KILL_MOB}))
