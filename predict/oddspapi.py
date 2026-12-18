"""OddsPapi (https://oddspapi.io) as a gap-filling odds source.

The free plan allows 250 requests a month, so this module is built around a
budget: one /odds-by-tournaments call prices up to five leagues for one
bookmaker, team names come from one cached /participants call, and the daily
odds job spends at most ODDSPAPI_DAILY_CALLS calls on the leagues with the
most upcoming fixtures still missing prices. Pages never call it.

Prices are converted to the same event shape The Odds API uses, so they go
through the existing matcher and the non-destructive odds upsert: OddsPapi
only fills markets the other sources left empty.
"""
import logging
import os
import time
from datetime import date, timedelta

import requests
from django.conf import settings
from django.core.cache import cache
from django.utils import timezone

logger = logging.getLogger(__name__)

BASE_URL = "https://api.oddspapi.io/v4"
SOCCER_SPORT_ID = 10

# Market and outcome ids from GET /v4/markets (stable across bookmakers).
MARKET_1X2, OUTCOME_HOME, OUTCOME_DRAW, OUTCOME_AWAY = "101", "101", "102", "103"
MARKET_BTTS, OUTCOME_BTTS_YES, OUTCOME_BTTS_NO = "104", "104", "105"
MARKET_TOTAL_25, OUTCOME_OVER_25, OUTCOME_UNDER_25 = "1010", "1010", "1011"

# Our competition code -> OddsPapi tournamentId (from GET /v4/tournaments).
# Hard-coded so the site never spends quota looking them up.
ODDSPAPI_TOURNAMENTS = {
    "PL": 17, "ELC": 18, "ENG2": 24, "ENG3": 25, "ENG5": 173,
    "FACUP": 19, "EFLCUP": 21,
    "PD": 8, "ESP2": 54, "COPAREY": 329,
    "SA": 23, "ITA2": 53, "COPPA": 328,
    "BL1": 35, "GER2": 44, "GER3": 491, "DFB": 217,
    "FL1": 34, "FRA2": 182,
    "DED": 37, "NED2": 131, "KNVB": 330,
    "PPL": 238, "TACAP": 336,
    "CL": 7, "UEL": 679, "UECL": 34480, "CLI": 384,
    "BSA": 325, "BRA2": 390,
    "SAU": 955,
    "BEL": 38, "BELU21": 1117,
    "TUR": 52, "GRE": 185,
    "SCO": 36, "SCO2": 206, "SCO3": 207, "SCO4": 209, "SCOTCUP": 347, "SCOTLC": 332,
    "JPN": 196, "CHN": 649, "RUS": 203,
    "ARG": 155, "ARG2": 703,
    "AUT": 45, "OFBCUP": 445,
    "FIN": 41, "NOR": 20, "SWE": 40, "DEN": 39,
    "MEX": 27464, "MEX2": 697,
    "POL": 202, "POL1": 229, "POL2": 515,
    "ROU": 152, "SWZ": 215, "SWZCUP": 399, "USA": 242,
    "IRE1": 193, "WAL1": 254,
    "CRO": 170, "CZE": 172, "UKR": 218, "CYP": 171, "SVK": 211, "SVN": 212, "KAZ": 682,
    "AUS": 136,
    "KEN": 1644, "NGA": 2112, "ALG": 841, "MAR": 937, "EGY": 808, "ZAF": 358,
    "GHA": 1191, "TZA": 2436, "UGA": 14864, "ANG": 2171, "BDI": 37635,
    "MWI": 19494, "RWA": 20162, "SEN": 1226, "ZMB": 2142, "ZWE": 23479,
    "BFA": 51190, "MTN": 48423,
}

TOURNAMENTS_PER_CALL = 5
PARTICIPANTS_CACHE_SECONDS = 60 * 60 * 24 * 30
REQUEST_GAP_SECONDS = 0.6  # documented minimum is 0.5 s per endpoint


def _api_key():
    return getattr(settings, "ODDSPAPI_API_KEY", "") or os.environ.get("ODDSPAPI_API_KEY", "")


def _bookmaker():
    return getattr(settings, "ODDSPAPI_BOOKMAKER", "") or os.environ.get("ODDSPAPI_BOOKMAKER", "") or "betika"


def _int_setting(name, default):
    try:
        return int(getattr(settings, name, "") or os.environ.get(name, "") or default)
    except (TypeError, ValueError):
        return default


def _month_key(today=None):
    today = today or timezone.now().date()
    return f"oddspapi:requests:{today:%Y-%m}"


def _blocked_key(today=None):
    today = today or timezone.now().date()
    return f"oddspapi:quota_exhausted:{today:%Y-%m}"


def requests_used_this_month():
    return cache.get(_month_key(), 0)


def _budget_left():
    if cache.get(_blocked_key()):
        return 0
    return _int_setting("ODDSPAPI_MONTHLY_BUDGET", 240) - requests_used_this_month()


def _count_request():
    key = _month_key()
    # Kept a little past month end so the count never resets early.
    cache.set(key, cache.get(key, 0) + 1, timeout=60 * 60 * 24 * 35)


class OddsPapiUnavailable(Exception):
    pass


def _get(path, params):
    """One billable call, within the monthly budget. Never from a web request."""
    from .request_context import in_web_request

    if in_web_request():
        raise OddsPapiUnavailable("OddsPapi is only called from scheduled jobs")
    key = _api_key()
    if not key:
        raise OddsPapiUnavailable("ODDSPAPI_API_KEY is not set")
    if _budget_left() <= 0:
        raise OddsPapiUnavailable("monthly OddsPapi budget used")

    for attempt in range(2):
        _count_request()
        try:
            response = requests.get(
                f"{BASE_URL}/{path}", params={**params, "apiKey": key}, timeout=60,
            )
            payload = response.json()
        except (requests.RequestException, ValueError) as exc:
            raise OddsPapiUnavailable(f"OddsPapi request failed: {exc}") from exc

        error = payload.get("error") if isinstance(payload, dict) else None
        if not error:
            return payload
        code = error.get("code")
        if code == "RATE_LIMITED" and attempt == 0:
            time.sleep(min(float(error.get("retryMs") or 1000) / 1000, 5))
            continue
        if code == "REQUEST_LIMIT_EXCEEDED":
            # Free quota resets on the 1st; stop calling until then.
            cache.set(_blocked_key(), True, timeout=60 * 60 * 24 * 32)
        raise OddsPapiUnavailable(f"OddsPapi {path}: {code} {error.get('message', '')}".strip())
    raise OddsPapiUnavailable(f"OddsPapi {path}: rate limited")


def participant_names(refresh=False):
    """participantId -> team name for football, cached for a month (1 request)."""
    cache_key = "oddspapi:participants:10"
    names = None if refresh else cache.get(cache_key)
    if names:
        return names
    payload = _get("participants", {"sportId": SOCCER_SPORT_ID})
    if isinstance(payload, dict):
        names = {str(pid): name for pid, name in payload.items() if isinstance(name, str)}
    else:
        names = {
            str(item.get("participantId")): item.get("participantName")
            for item in payload or [] if item.get("participantName")
        }
    if names:
        cache.set(cache_key, names, timeout=PARTICIPANTS_CACHE_SECONDS)
    return names


def _price(markets, market_id, outcome_id):
    try:
        entry = markets[market_id]["outcomes"][outcome_id]["players"]["0"]
    except (KeyError, TypeError):
        return None
    if entry.get("active") is False:
        return None
    price = entry.get("price")
    try:
        price = float(price)
    except (TypeError, ValueError):
        return None
    return price if price > 1.0 else None


def fixture_to_event(fixture, names, bookmaker):
    """OddsPapi fixture -> The Odds API event shape used by the odds upsert."""
    home = names.get(str(fixture.get("participant1Id"))) or fixture.get("participant1Name")
    away = names.get(str(fixture.get("participant2Id"))) or fixture.get("participant2Name")
    book = ((fixture.get("bookmakerOdds") or {}).get(bookmaker) or {})
    markets = book.get("markets") or {}
    if not home or not away or not markets or book.get("suspended"):
        return None

    title = bookmaker.capitalize()
    event_markets = []
    h2h = [
        {"name": home, "price": _price(markets, MARKET_1X2, OUTCOME_HOME)},
        {"name": "Draw", "price": _price(markets, MARKET_1X2, OUTCOME_DRAW)},
        {"name": away, "price": _price(markets, MARKET_1X2, OUTCOME_AWAY)},
    ]
    if any(outcome["price"] for outcome in h2h):
        event_markets.append({"key": "h2h", "outcomes": [o for o in h2h if o["price"]]})
    totals = [
        {"name": "Over", "point": 2.5, "price": _price(markets, MARKET_TOTAL_25, OUTCOME_OVER_25)},
        {"name": "Under", "point": 2.5, "price": _price(markets, MARKET_TOTAL_25, OUTCOME_UNDER_25)},
    ]
    if any(outcome["price"] for outcome in totals):
        event_markets.append({"key": "totals", "outcomes": [o for o in totals if o["price"]]})
    btts = [
        {"name": "Yes", "price": _price(markets, MARKET_BTTS, OUTCOME_BTTS_YES)},
        {"name": "No", "price": _price(markets, MARKET_BTTS, OUTCOME_BTTS_NO)},
    ]
    if any(outcome["price"] for outcome in btts):
        event_markets.append({"key": "btts", "outcomes": [o for o in btts if o["price"]]})
    if not event_markets:
        return None
    return {
        "home_team": home,
        "away_team": away,
        "commence_time": fixture.get("startTime"),
        "bookmakers": [{"key": bookmaker, "title": title, "markets": event_markets}],
    }


def fetch_tournament_events(tournament_ids, bookmaker=None):
    """Priced events for up to five tournaments in one request."""
    bookmaker = bookmaker or _bookmaker()
    payload = _get("odds-by-tournaments", {
        "tournamentIds": ",".join(str(tid) for tid in tournament_ids[:TOURNAMENTS_PER_CALL]),
        "bookmaker": bookmaker,
    })
    fixtures = payload if isinstance(payload, list) else (payload or {}).get("fixtures") or []
    names = participant_names()
    events = []
    for fixture in fixtures:
        event = fixture_to_event(fixture, names, bookmaker)
        if event:
            event["_tournament_id"] = fixture.get("tournamentId")
            events.append(event)
    return events


def align_event_names(events, predictions):
    """Use our stored names when the feed spells one team more fully.

    "Bayer Leverkusen v Eintracht Frankfurt" should price our
    "Leverkusen v Frankfurt": accepted only when, on the same date, one team
    already matches exactly and the other stored name is a short form of the
    feed's name, and exactly one stored fixture fits.
    """
    from .team_names import short_form_matches
    from .utils import _normalize_team_lookup_value as team_key

    by_date = {}
    for prediction in predictions:
        by_date.setdefault(str(prediction.match_date), []).append(prediction)
    for event in events:
        day = str(event.get("commence_time") or "")[:10]
        home, away = event["home_team"], event["away_team"]
        home_key, away_key = team_key(home), team_key(away)
        if any(
            (team_key(p.home_team), team_key(p.away_team)) == (home_key, away_key)
            for p in by_date.get(day, [])
        ):
            continue
        fits = [
            p for p in by_date.get(day, [])
            if (team_key(p.home_team) == home_key and short_form_matches(p.away_team, away))
            or (team_key(p.away_team) == away_key and short_form_matches(p.home_team, home))
        ]
        if len(fits) == 1:
            old_home, old_away = event["home_team"], event["away_team"]
            event["home_team"], event["away_team"] = fits[0].home_team, fits[0].away_team
            for book in event.get("bookmakers", []):
                for market in book.get("markets", []):
                    if market.get("key") != "h2h":
                        continue
                    for outcome in market.get("outcomes", []):
                        if outcome.get("name") == old_home:
                            outcome["name"] = fits[0].home_team
                        elif outcome.get("name") == old_away:
                            outcome["name"] = fits[0].away_team
    return events


def _missing_odds_by_competition(days_ahead):
    from django.db.models import Q

    from .models import MatchPrediction

    today = timezone.localdate()
    rows = (
        MatchPrediction.objects
        .filter(
            match_date__gte=today,
            match_date__lte=today + timedelta(days=days_ahead),
            competition__in=list(ODDSPAPI_TOURNAMENTS),
        )
        .filter(Q(odds__isnull=True) | Q(odds__home_win__isnull=True) | Q(odds__over_2_5__isnull=True))
        .exclude(status__in=["FINISHED", "AWARDED"])
    )
    missing = {}
    for prediction in rows:
        missing.setdefault(prediction.competition, []).append(prediction)
    return missing


def refresh_oddspapi_odds(days_ahead=3, max_calls=None):
    """Fill missing prices for the leagues that need them most.

    Returns a summary dict; never raises for provider problems.
    """
    from .views import _persist_odds_events

    summary = {"calls": 0, "saved": 0, "competitions": [], "skipped": None}
    if not _api_key():
        summary["skipped"] = "ODDSPAPI_API_KEY is not set"
        return summary
    max_calls = max_calls if max_calls is not None else _int_setting("ODDSPAPI_DAILY_CALLS", 6)

    missing = _missing_odds_by_competition(days_ahead)
    ranked = sorted(missing, key=lambda code: (-len(missing[code]), code))
    batches = [
        ranked[index:index + TOURNAMENTS_PER_CALL]
        for index in range(0, len(ranked), TOURNAMENTS_PER_CALL)
    ]
    for codes in batches[:max_calls]:
        try:
            events = fetch_tournament_events([ODDSPAPI_TOURNAMENTS[code] for code in codes])
        except OddsPapiUnavailable as exc:
            logger.warning("OddsPapi refresh stopped: %s", exc)
            summary["skipped"] = str(exc)
            break
        summary["calls"] += 1
        for code in codes:
            tournament_id = ODDSPAPI_TOURNAMENTS[code]
            league_events = align_event_names(
                [event for event in events if event.get("_tournament_id") == tournament_id],
                missing[code],
            )
            summary["saved"] += _persist_odds_events(missing[code], league_events, fill_only=True)
        summary["competitions"].extend(codes)
        time.sleep(REQUEST_GAP_SECONDS)
    summary["requests_this_month"] = requests_used_this_month()
    return summary
