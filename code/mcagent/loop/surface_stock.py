"""One timber top-up after a confirmed underground-to-surface transition."""
from ..cardhit import card_hit
from ..skills.night_shelter import is_night_shelter_window, safe_for_night_work
from ..skills.surface_return import surface_confirmation
from .context import is_daytime
from .starter_skills import total_logs


class SurfaceWoodRefill:
    def __init__(self):
        self.last_refill = None

    def take(self, rules, state):
        returned = surface_confirmation(state)
        if returned is None or self.last_refill == returned or state.inventory_dirty:
            return None
        if total_logs(state) >= 16:
            self.last_refill = returned
            return None
        st = state.st
        if (is_daytime(state) is not True or is_night_shelter_window(st) or st.get("on_ground") is not True
                or not safe_for_night_work(state, st, clear_dist=12)):
            return None
        if (wood := rules._try_make("gather_wood", {"count": 16}, state)) is not None:
            self.last_refill = returned
            card_hit("C-1343", "原 C-1316：确认返表后补原木到十六根")
            return wood
        return None
