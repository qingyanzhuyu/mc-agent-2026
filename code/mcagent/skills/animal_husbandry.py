"""Shared species and parent-preservation rules for livestock skills."""
from math import dist

from ..cardhit import card_hit
from .items import bare

BREED_PROGRESS = "husbandry/breed_an_animal"
ANIMAL_RADIUS = 32
FEEDS = {
    "chicken": ("wheat_seeds", "beetroot_seeds", "pumpkin_seeds", "melon_seeds", "torchflower_seeds", "pitcher_pod"),
    "cow": ("wheat",), "sheep": ("wheat",),
    "pig": ("carrot", "potato", "beetroot"),
    "rabbit": ("carrot", "dandelion", "golden_carrot"),
    "horse": ("golden_carrot", "golden_apple", "enchanted_golden_apple"),
}
FLOCK_TAGS = {name: f"{name}_flock" for name in FEEDS}


def baby(entity):
    # §3.5 does not guarantee an age field; exclude explicitly observed juveniles.
    return entity.get("baby") is True or entity.get("is_baby") is True


def live_parent(entity, allowed):
    health = entity.get("health")
    return (entity.get("type") == "animal" and bare(entity.get("name")) in allowed
            and entity.get("alive") is not False and type(health) in (int, float) and health > 0)


def breedable_parent(entity):
    name = bare(entity.get("name"))
    return (live_parent(entity, FEEDS) and not baby(entity) and entity.get("in_love") is not True
            and not (name == "horse" and (entity.get("tamed") is False or entity.get("is_tamed") is False)))


def protects_parent(state, target, rows):
    """Require two other observed adults in this herd before allowing a kill."""
    name = bare(target.get("name"))
    completed = state.completed_advancements
    if name not in FEEDS or BREED_PROGRESS in completed or f"minecraft:{BREED_PROGRESS}" in completed:
        return False
    x, y, z = target["pos"]
    seen = {target["id"]}
    for row in rows:
        if bare(row.get("name")) != name or row.get("id") in seen or not live_parent(row, FEEDS) or baby(row):
            continue
        pos = row.get("pos")
        if pos and abs(pos[1] - y) <= 6 and dist((x, y, z), pos) <= ANIMAL_RADIUS:
            seen.add(row["id"])
            if len(seen) == 3:
                return False
    card_hit("C-1251", f"繁殖进度未完成，保留最后两只成年 {name}")
    return True
