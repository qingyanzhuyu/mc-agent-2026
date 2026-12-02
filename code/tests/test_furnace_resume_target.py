"""Offline checks against the local bridge and vanilla RCON response shapes."""
import importlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch


TOOLS = Path(__file__).resolve().parents[2] / "tools/test-island"
with patch.object(sys, "path", [str(TOOLS), *sys.path]):
    target = importlib.import_module("furnace_resume_target")

PLAYER = "iron_fixture"
BASE = "http://127.0.0.1:8787/api/v1"
ACTIVE = {"username": PLAYER, "ready": True, "busy": None}
STALE = {**ACTIVE, "ready": False}
ORIGIN = (0, 60, 0)
WORKSHOP = (5, 56, -2)


class GuardTests(unittest.TestCase):
    def setUp(self):
        self.args = SimpleNamespace(api_base=BASE, rcon_host="::1", rcon_port=25575, rcon_pass="test-only")
        self.http = self.enterContext(patch.object(target, "HTTPConnection")).return_value
        self.rcon = self.enterContext(patch.object(target, "RconClient"))
        self.command = self.rcon.return_value.__enter__.return_value.command

    def health(self, *bots, backend="::1:25565", status=200):
        reply = self.http.getresponse.return_value
        reply.status = status
        reply.read.return_value = json.dumps({
            "ok": True, "mc_version": "1.21.11", "mc_target": backend, "active_bots": list(bots),
        }).encode()

    def test_rejects_nonlocal_and_ambiguous_api_bases_before_connecting(self):
        for base in ("http://localhost:8787/api/v1", "http://127.0.0.1:8787/healthz",
                     "http://outside.example:8787/api/v1", BASE + "?", BASE + "\n",
                     "http://[::1]outside.example:8787/api/v1", "http://user@127.0.0.1:8787/api/v1"):
            with self.subTest(base=base), self.assertRaises(ValueError):
                target.check_target(SimpleNamespace(**{**vars(self.args), "api_base": base}))
        with self.assertRaises(ValueError):
            target.check_target(SimpleNamespace(**{**vars(self.args), "rcon_host": "localhost"}))
        self.http.request.assert_not_called()
        self.rcon.assert_not_called()

    def test_rcon_config_accepts_explicit_ipv6_and_validates_env_port(self):
        with patch.dict(os.environ, {"RCON_HOST": "::1", "RCON_PASS": "test-only", "RCON_PORT": "25575"}):
            self.assertEqual(target.rcon_config("http://[::1]:8787/api/v1"), {
                "rcon_host": "::1", "rcon_port": 25575, "rcon_pass": "test-only",
            })
            os.environ["RCON_PORT"] = "65536"
            with self.assertRaises(ValueError):
                target.rcon_config(BASE)

    def test_offline_stage_allows_stale_bridge_row_but_not_rcon_players(self):
        self.health(STALE)
        self.command.return_value = "There are 0 of a max of 20 players online: "
        self.assertEqual(target.check_target(self.args), "::1:25565")
        self.http.request.assert_called_once_with("GET", "/healthz")
        self.command.return_value = "There are 1 of a max of 20 players online: another_player"
        with self.assertRaises(ValueError):
            target.check_target(self.args)

    def test_rejects_redirect_invalid_backend_or_other_bridge_active(self):
        for bots, backend, status in (((), "127.0.0.1:25565", 302), ((), "127.0.0.1:65536", 200),
                                      ((ACTIVE, {**ACTIVE, "username": "other"}), "127.0.0.1:25565", 200)):
            self.health(*bots, backend=backend, status=status)
            with self.assertRaises(ValueError):
                target.check_target(self.args, PLAYER)
        self.rcon.assert_not_called()

    def test_online_checks_player_and_uses_read_only_furnace_and_rules_queries(self):
        self.health(ACTIVE)
        commands = {
            "list": f"There are 1 of a max of 20 players online: {PLAYER}",
            "execute in minecraft:overworld if block 5 56 -2 minecraft:furnace[lit=false] "
            "unless data block 5 56 -2 Items[0] run time query daytime": "The time is 1000",
            **{
                f"gamerule minecraft:{rule}": f"Gamerule minecraft:{rule} is currently set to: {value}"
                for rule, value in {
                    "advance_time": "false", "advance_weather": "false", "spawn_mobs": "false",
                    "spawn_patrols": "false", "spawn_wandering_traders": "false", "spawn_phantoms": "false",
                    "block_drops": "true", "keep_inventory": "false", "limited_crafting": "false",
                }.items()
            },
        }
        self.command.side_effect = commands.__getitem__
        self.assertEqual(target.workshop_at(ORIGIN), list(WORKSHOP))
        self.assertEqual(target.check_target(self.args, PLAYER, WORKSHOP), "::1:25565")
        self.assertEqual({call.args[0] for call in self.command.call_args_list}, set(commands))
        commands[next(cmd for cmd in commands if cmd.startswith("execute"))] = "Test failed"
        with self.assertRaises(ValueError):
            target.check_target(self.args, PLAYER, WORKSHOP)


class FixtureTests(unittest.TestCase):
    def setUp(self):
        self.status = {
            "username": PLAYER, "ready": True, "alive": True, "dimension": "overworld", "gamemode": "survival",
            "pos": [0.5, 60, 0.5], "health": 20, "food": 20, "on_ground": True, "time_of_day": 1000,
            "raining": False, "thundering": False, "xp_level": 0, "xp_progress": 0, "effects": [],
            "yaw": 4.7, "pitch": 0, "saturation": 5,
        }
        self.client = Mock(spec=["inventory", "get_blocks_batch", "advancements"])
        kit = [("stone_pickaxe", 1), ("stone_pickaxe", 1), ("stone_sword", 1), ("cobblestone", 3), ("oak_log", 8),
               ("oak_planks", 8), ("stick", 4), ("coal", 4), ("furnace", 1), ("crafting_table", 1), ("cooked_beef", 8)]
        self.items = [{"name": n, "count": c, "slot": 36 + i if i < 9 else i,
                       **({"durability": [131, 131]} if i < 3 else {})} for i, (n, c) in enumerate(kit)]
        self.client.inventory.return_value = {"items": self.items, "held": self.items[0], "offhand": None,
                                              "armor": {key: None for key in ("head", "chest", "legs", "feet")}}
        self.client.get_blocks_batch.side_effect = lambda cells, *, use_cache: {
            pos: {"name": kind} for pos, kind in cells.items()
        }
        self.advancements = self.client.advancements.return_value = {
            "ready": True,
            "advancements": [{"id": f"minecraft:story/{name}", "status": "completed"}
                             for name in ("root", "mine_stone", "upgrade_tools")],
        }

    def test_freshly_given_kit_finishes_three_vanilla_prerequisites(self):
        fixture = target.verify_fixture(self.client, self.status, ORIGIN)
        self.client.advancements.assert_called_once_with(status="completed", include_recipes=False)
        positions = self.client.get_blocks_batch.call_args.args[0]
        self.assertEqual(sum(block == "iron_ore" for block in positions.values()), 12)
        self.assertEqual(positions[WORKSHOP], "furnace")
        self.assertEqual(positions[4, 57, -3], "gold_ore")
        self.assertEqual(fixture["items"], sorted(self.items, key=lambda item: item["slot"]))
        self.assertFalse(self.client.get_blocks_batch.call_args.kwargs["use_cache"])

    def test_non_ready_advancement_data_and_precompleted_iron_are_rejected(self):
        self.advancements["ready"] = False
        with self.assertRaises(ValueError):
            target.verify_fixture(self.client, self.status, ORIGIN)
        self.advancements["ready"] = True
        self.advancements["advancements"].append({"id": "minecraft:story/smelt_iron", "status": "completed"})
        with self.assertRaises(ValueError):
            target.verify_fixture(self.client, self.status, ORIGIN)

    def test_unloaded_ore_witness_and_damaged_pick_are_not_the_same_snapshot(self):
        self.client.get_blocks_batch.side_effect = lambda cells, *, use_cache: {
            pos: {"name": kind} for pos, kind in cells.items() if pos != (4, 59, 2)
        }
        with self.assertRaisesRegex(ValueError, "iron_vein"):
            target.verify_fixture(self.client, self.status, ORIGIN)
        self.items[0]["durability"] = [130, 131]
        with self.assertRaisesRegex(ValueError, "耐久"):
            target.verify_fixture(self.client, self.status, ORIGIN)
