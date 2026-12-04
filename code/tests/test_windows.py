from __future__ import annotations

import unittest

from mcagent.runtime import Replan
from mcagent.skills.scripted_world import ScriptedWorld
from mcagent.skills.testing import drive
from mcagent.skills.windows import put_window_item


_ITEM = "cobblestone"
_TARGET = {"pos": [1, 64, 0]}


def _put_fixture(*, deducted=384, stored=384, receipt_overrides=None):
    world = ScriptedWorld(items={_ITEM: 543})
    # An existing stack is not part of the transfer.
    existing = {"name": _ITEM, "count": 21}
    stacks = [{"name": _ITEM, "count": min(64, stored - offset)} for offset in range(0, stored, 64)]
    before = {"window": "generic_9x3", "sections": {"container": [existing]}}
    after = {"window": "generic_9x3", "sections": {"container": [existing, *stacks]}}
    world.queue("window_view", before, after)

    def put(world, **_):
        world.items[_ITEM] -= deducted
        return {
            "done": [{"op": "put", "put": _ITEM, "count": 415, "to": "container"}],
            "window": after,
            **(receipt_overrides or {}),
        }

    world.queue("window_act", put)
    return world


class PutWindowItemTests(unittest.TestCase):
    def test_overreported_partial_put_returns_verified_count(self):
        world = _put_fixture()
        ex, state = world.session()
        result = {}

        def flow():
            result.update((yield from put_window_item(ex, state, _TARGET, _ITEM, 415,
                                                      "container", allow_partial=True)))

        drive(flow(), ex)
        self.assertEqual(result["count"], 384)
        self.assertEqual(state.count(_ITEM), 159)
        world.assert_exhausted()

    def test_overreported_partial_put_still_needs_destination_growth(self):
        world = _put_fixture(stored=383)
        ex, state = world.session()
        with self.assertRaisesRegex(Replan, "窗口 container 未确认"):
            drive(put_window_item(ex, state, _TARGET, _ITEM, 415, "container", allow_partial=True), ex)

    def test_overreported_partial_put_requires_opt_in_debit_and_clean_receipt(self):
        for partial, deducted, overrides in (
            (False, 384, {}),
            (True, 0, {}),
            (True, 384, {"window": {}}),
            (True, 384, {"failed_op": 0}),
            (True, 384, {"interrupted_by": "stop"}),
            (True, 384, {"dimension_changed": {"to": "the_nether"}}),
            (True, 384, {"done": [{"op": "put", "put": "dirt", "count": 415, "to": "container"}]}),
        ):
            with self.subTest(partial=partial, deducted=deducted, overrides=overrides):
                world = _put_fixture(deducted=deducted, receipt_overrides=overrides)
                ex, state = world.session()
                with self.assertRaisesRegex(Replan, "背包未确认扣除 415"):
                    drive(put_window_item(ex, state, _TARGET, _ITEM, 415, "container", allow_partial=partial), ex)
