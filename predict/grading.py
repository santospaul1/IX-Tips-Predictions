"""Single source of truth for grading tips and slips.

Top Picks, Market Picks and saved combo slips all grade with these helpers, so
a tip can never be "won" on one page and "lost" on another.
"""
from datetime import date

# Settled legs that neither win nor lose. "Refund" is a push on a team-goals
# line; "Void" is a selection that can never be settled from available data.
VOID_TIPS = frozenset({"Refund", "Void"})

# Either-half markets need half-time scores. Some providers never publish them;
# after this many days without them the selection is voided instead of being
# left pending forever (which would block its slip from ever settling).
HALF_TIME_GRACE_DAYS = 3


def _days_since(match_date, today):
    if match_date is None or today is None:
        return None
    if isinstance(match_date, str):
        match_date = date.fromisoformat(match_date[:10])
    return (today - match_date).days


def _either_half(side, home_g, away_g, ht_home_g, ht_away_g):
    """True/False when knowable, None when half-time data is missing."""
    if ht_home_g is not None and ht_away_g is not None:
        first = (ht_home_g, ht_away_g)
        second = (home_g - ht_home_g, away_g - ht_away_g)
        if side == "home":
            return first[0] > first[1] or second[0] > second[1]
        return first[1] > first[0] or second[1] > second[0]
    # Without half-time scores only a full-time win is conclusive: the halves'
    # goal differences sum to the full-time difference, so one half was won.
    if (side == "home" and home_g > away_g) or (side == "away" and away_g > home_g):
        return True
    return None


def grade_tip(tip, home_g, away_g, ht_home_g=None, ht_away_g=None,
              match_date=None, today=None):
    """Return (actual_tip, is_correct) for one selection.

    (None, None) means not gradable yet. Void selections return
    ("Refund" | "Void", None). Otherwise actual_tip is the tip when it won, or
    the full-time result ("1"/"X"/"2") when it lost.
    """
    if home_g is None or away_g is None:
        return None, None

    result_tip = "1" if home_g > away_g else "2" if home_g < away_g else "X"

    if tip in ("Home Win Either Half", "Away Win Either Half"):
        won = _either_half(
            "home" if tip.startswith("Home") else "away",
            home_g, away_g, ht_home_g, ht_away_g,
        )
        if won is None:
            age = _days_since(match_date, today)
            if age is not None and age >= HALF_TIME_GRACE_DAYS:
                return "Void", None
            return None, None
        return (tip, True) if won else (result_tip, False)

    if tip in ("Home Team Over 1.0", "Away Team Over 1.0"):
        goals = home_g if tip.startswith("Home") else away_g
        if goals == 1:
            return "Refund", None
        return (tip, True) if goals >= 2 else (result_tip, False)

    outcomes = {
        "1": home_g > away_g,
        "X": home_g == away_g,
        "2": home_g < away_g,
        "GG": home_g >= 1 and away_g >= 1,
        "NG": not (home_g >= 1 and away_g >= 1),
        "Over 2.5": home_g + away_g > 2.5,
        "Under 2.5": home_g + away_g < 2.5,
        "Any Team Over 1.5": max(home_g, away_g) >= 2,
    }
    if tip in outcomes:
        return (tip, True) if outcomes[tip] else (result_tip, False)
    # Unknown market: compare with the full-time result, as before.
    return result_tip, tip == result_tip


def is_void_leg(actual_tip, is_correct):
    return is_correct is None and actual_tip in VOID_TIPS


def slip_outcome(legs):
    """'won', 'lost', 'pending' or 'void' for legs of (actual_tip, is_correct).

    Any losing leg loses the slip. A slip with every leg settled and no loser
    is won when at least one leg won; void legs just drop out, as they do at
    a bookmaker. A slip made only of void legs is void.
    """
    legs = list(legs)
    if not legs:
        return "pending"
    if any(is_correct is False for _tip, is_correct in legs):
        return "lost"
    if any(actual_tip is None for actual_tip, _ in legs):
        return "pending"
    if any(is_correct is True for _tip, is_correct in legs):
        return "won"
    return "void"
