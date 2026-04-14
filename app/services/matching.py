from typing import Any

from rapidfuzz import fuzz, process


def match_guest(
    name: str,
    guests: list[dict[str, Any]],
    threshold: int,
) -> str | None:
    """Fuzzy-match an extracted name against the guest directory.

    Returns the matched guest's id if score >= threshold, else None.
    """
    if not name or not guests:
        return None

    choices = {g["id"]: g["name"] for g in guests if g.get("name")}
    if not choices:
        return None

    best = process.extractOne(
        name,
        choices,
        scorer=fuzz.WRatio,
        score_cutoff=threshold,
    )
    if best is None:
        return None

    # process.extractOne with a dict returns (value, score, key)
    return best[2]
