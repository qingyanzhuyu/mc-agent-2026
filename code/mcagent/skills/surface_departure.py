"""Bounded departure from a dry surface pocket after shelter or a failed first leg."""
from ..cardhit import card_hit
from ..runtime import EnvBlocked
from . import mine_exit_steps as steps
from .items import total_placeable
from .mine_return import is_underground_in_mine
from .sightline import block_cell
from .surface_return import _Guard, _LandingUnavailable, _MissingVoxels, _sky_obstruction, _surface_footing


_MAX_HOPS = 8
_OPEN_DISTANCE = 4
_MAX_ASCENTS = 3
_DAWN_DETOUR_HOPS = 2
_DAWN_RUBBLE = frozenset({"dirt", "grass_block", "coarse_dirt", "rooted_dirt", "cobblestone", "stone"})


def _local_blocked() -> EnvBlocked:
    return EnvBlocked(
        "当前起脚地形受困，未确认安全的近场出坑路线",
        missing_predicate="walkable_surface_departure",
        searched_volume="当前脚格周围八步干地、顶空与承重",
        wake_on="cell_or_inventory_changed",
    )


def _sky(ex, cell, *, force=False):
    try:
        return _sky_obstruction(ex, cell, force=force) is None
    except _MissingVoxels:
        return None


def _flat_exit(ex, search, here):
    x, y, z = here
    for dx, dz in steps.CARDINALS:
        lane = tuple((x + i * dx, y, z + i * dz) for i in range(1, _OPEN_DISTANCE + 1))
        blocks = search.read(p for cell in lane for p in steps.stance_cells(cell))
        if all(_surface_footing(ex, cell, blocks) for cell in lane):
            return True
    return False


def _walk(guard, here, path):
    for step in path:
        try:
            here, problem = yield from steps.execute_step(guard, here, step, ())
        except _LandingUnavailable as err:
            raise _local_blocked() from err
        if problem:
            raise _local_blocked()
    return here


def _departure_footing(ex, st):
    pos = st.get("pos")
    if (not pos or st.get("on_ground") is not True or st.get("alive") is False or st.get("ready") is False
            or st.get("jumping") or st.get("held_controls")):
        return None
    here = block_cell(pos)
    # Feet on short blocks such as mud are reported inside the support voxel.
    if 0.70 <= pos[1] - here[1] < 1.0:
        above = steps.above(here, 1)
        if _surface_footing(ex, above, steps.read(ex, steps.stance_cells(above))):
            return above
    if _surface_footing(ex, here, steps.read(ex, steps.stance_cells(here))):
        return here
    return None


def _dawn_breach(ex, search, here, routes, stock):
    """Find one cut from the threshold or a short dry detour to an open landing."""
    for origin, approach in [(here, ()), *((cell, path) for cell, path in routes if len(path) <= _DAWN_DETOUR_HOPS)]:
        x, y, z = origin
        for dx, dz in steps.CARDINALS:
            step = search._level_step(origin, (x + dx, y, z + dz))
            if step is not None and _dawn_cut_opens_sky(ex, search, stock, step):
                return approach, step
        if approach:  # The usual staircase search has already checked the current stance.
            for step in search.new_stairs(origin, stock):
                if _dawn_cut_opens_sky(ex, search, stock, step):
                    return approach, step
    return None


def _dawn_cut_opens_sky(ex, search, stock, step):
    return (step.pad is None and len(step.cuts) == 1
            and steps.name(search.blocks[step.cuts[0]]) in _DAWN_RUBBLE
            and (not step.hard or steps.capable_picks(stock, step.hard))
            and _sky(ex, step.dest) is True)


def _dawn_breach_ready(guard, here, step, expected):
    # Revalidate both the cut and the landing: the detour may have taken several actions.
    st, actual = guard.landing()
    if actual != here:
        return False
    cut = step.cuts[0]
    transition = steps._transition(here, step.dest)
    blocks = steps.read(guard.ex, (*steps.faces(cut), *transition), force=True)
    if (steps.fingerprint(blocks[cut]) != steps.fingerprint(expected)
            or not steps._stable_roof(blocks[steps.above(cut, 1)])
            or not steps._safe_cut(guard.ex, st, cut, blocks)):
        return False
    blocks[cut] = {"name": "air"}
    return steps._open_transition(here, step.dest, blocks) and _sky(guard.ex, step.dest, force=True) is True


def recover_surface_departure(ex, state, *, shelter_exit=False):
    """Return whether we moved to an open departure, or report a confirmed local block.

    Landmark callers keep their own route diagnosis if there is already a walkable
    departure or if the starting footing is not known. Dawn requires positive evidence.
    """
    guard = _Guard(ex, state)
    st = state.refresh_status(ex.client, max_age_s=0)
    here = None if steps.exit_environment_unsafe(state, st) else _departure_footing(ex, st)
    if here is None:
        if shelter_exit:
            raise _local_blocked()
        return False
    if not shelter_exit and is_underground_in_mine(ex, state):
        # C-1575: a roofed mine tunnel is not a surface pocket.  A portal hall is built in
        # place (C-1553), so the landmark caller keeps its own route diagnosis instead of
        # failing with "当前起脚地形受困".
        card_hit("C-1575", "矿道内已有干站位，建门不再要求近场出坑路线")
        return False

    moved = False
    breached = False
    for built in range(_MAX_ASCENTS + 1):
        search = steps.StepSearch(ex, (), (), {}, (), 0, state=state)
        sky = _sky(ex, here)
        if sky is True and _flat_exit(ex, search, here):
            return moved

        routes = list(search._open_paths(here, max_hops=_MAX_HOPS, min_y=here[1] - 1, new_descents=True))
        outgoing = [(cell, path) for cell, path in routes if
                    abs(cell[0] - here[0]) + abs(cell[2] - here[2]) >= _OPEN_DISTANCE]
        if sky is None and outgoing and not shelter_exit and not moved:
            return False  # No positive evidence of a local obstruction.
        if sky is True and any(all(step.dest[1] <= here[1] for step in path) for _, path in outgoing):
            return moved
        for cell, path in outgoing[:3]:
            if cell[1] >= here[1] and _sky(ex, cell) is True:
                # Step out of the pocket, not all the way to the horizon candidate.
                min_y = here[1] + int(sky is True)
                for i, step in enumerate(path[:-1]):
                    if step.dest[1] >= min_y and _sky(ex, step.dest) is True:
                        path = path[:i + 1]
                        break
                card_hit("C-1139", "沿核验的近场干路走出坑沿或棚檐")
                here = yield from _walk(guard, here, path)
                if _sky(ex, here) is not True:
                    raise _local_blocked()
                return True

        # A narrow island edge with sky overhead is not a pit. Require surrounding
        # side walls before blaming local geometry when no long route was found.
        x, y, z = here
        sides = [(x + dx, y, z + dz) for dx, dz in steps.CARDINALS]
        blocks = search.read(p for side in sides for p in (side, steps.above(side, 1)))
        if sky is True and sum(
            steps.floor(blocks[p]) or steps.floor(blocks[steps.above(p, 1)]) for p in sides
        ) < 3:
            return moved

        if built == _MAX_ASCENTS:
            break
        # Prefer an existing uphill tread before cutting or placing anything.
        path = next((path for cell, path in routes if cell[1] > here[1]), ())
        if not path:
            guard.check()
            state.refresh_inventory(ex.client)
            stock = steps.pick_stock(state)
            search.pad_count = total_placeable(state)
            path = tuple(step for step in search.new_stairs(here, stock)
                         if not step.hard or steps.capable_picks(stock, step.hard))[:1]
        if not path:
            if shelter_exit and not breached and (breach := _dawn_breach(ex, search, here, routes, stock)):
                approach, step = breach
                here = yield from _walk(guard, here, approach)
                try:
                    ready = _dawn_breach_ready(guard, here, step, search.blocks[step.cuts[0]])
                except _LandingUnavailable as err:
                    raise _local_blocked() from err
                if ready:
                    card_hit("C-1325", "破晓撤离改走单格破障的露天踏步，重新核验出路")
                    here = yield from _walk(guard, here, (step,))
                    moved = breached = True
                    continue
            break
        card_hit("C-1139", "出发仍受近场地形限制，沿短阶上行或凿阶垫脚")
        here = yield from _walk(guard, here, path)
        moved = True

    card_hit("C-1139", "近场无安全出坑路线，仅上报起脚地形受困")
    raise _local_blocked()
