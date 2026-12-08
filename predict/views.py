# views.py (updated - uses The Odds API fallback for odds)
import csv
import difflib
import hashlib
import os
import re
import json
import logging
import math
import requests
import pandas as pd
from datetime import datetime, date, timedelta
from collections import defaultdict
from urllib.parse import quote, urlencode

from django.conf import settings
from django.core.paginator import Paginator
from django.shortcuts import get_object_or_404, redirect, render
from django.http import Http404, HttpResponse, HttpResponseBadRequest, JsonResponse
from django.contrib import messages
from django.core.cache import cache
from django.templatetags.static import static
from django.contrib.auth.decorators import login_required
from django.template.loader import render_to_string
from django.urls import reverse
from django.views.decorators.http import require_GET, require_POST
from django.utils import timezone

logger = logging.getLogger(__name__)

from celery import current_app
from django_celery_beat.models import PeriodicTask

from .models import ComboSlip, ComboSlipLeg, MatchOdds, MatchPrediction, TopPick, SlipBatch
from .cache_keys import CacheKeys
from .forms import ActualResultForm, PredictionForm, LivePredictionForm
from .constants import (
    API_TOKEN, COMPETITIONS, COMPETITION_DISPLAY_ORDER, NAME_TO_CODE,
    ODDS_API_KEY as SETTINGS_ODDS_API_KEY, country_flag_url, get_team_metadata,
    get_football_team_logo_url, get_football_competition_logo_url,
)
from .utils import (
    _market_odds_value,
    explain_pick_reasons,
    fetch_competition_scorers,
    fetch_matches_by_date,
    get_top_predictions as utils_get_top_predictions,
    get_top_predictions_for_variant,
    get_or_train_model_bundle,
    market_edge,
    predict_match_outcome,
    preprocess_api_data,
    #store_top_pick_for_date,
    score_top_pick_markets,
    train_models,
    get_league_table,
    fetch_training_data,
    fetch_matches_by_season,
    fetch_training_data_all_seasons,
    find_next_available_match_date,
    find_next_match_date,
    _team_name_aliases,
    preprocess_match_data,
    process_match_data,
    scoreline_predictions,
    update_actuals_for_top_picks,
    get_team_recent_form,
    canonical_fixture_match_id,
    _normalize_team_lookup_value,
    fetch_odds_for_date,
    save_predictions,
)

# -------------------------
# CONFIG
# -------------------------
API_KEY = getattr(settings, "FOOTBALL_DATA_API_KEY", API_TOKEN)
BASE_URL = "https://api.football-data.org/v4"

# ODDS provider (the-odds-api)
ODDS_API_KEY = getattr(settings, "ODDS_API_KEY", SETTINGS_ODDS_API_KEY)
ODDS_API_BASE = "https://api.the-odds-api.com/v4/sports/{sport}/odds"
competitions = COMPETITIONS


def resolve_competition_logo(competition_code):
    """Prefer local assets and metadata-job cache before the bundled catalog."""
    local_path = os.path.join(settings.BASE_DIR, "static", "logos", f"{competition_code}.png")
    if os.path.exists(local_path):
        return static(f"logos/{competition_code}.png")
    # Prefer the bundled catalogue over stale cache entries (including old 256px URLs).
    catalogue_logo = get_football_competition_logo_url(competition_code)
    if catalogue_logo:
        return catalogue_logo

    cached_meta = cache.get(f"competition_meta::{competition_code}", {})
    cached_crest = cached_meta.get("crest") or ""
    if cached_crest and not cached_crest.startswith("https://flagcdn.com/") and not (
        "assets.football-logos.cc/logos/" in cached_crest and "/256x256/" in cached_crest
    ):
        return cached_crest
    return country_flag_url(competition_code)


# Map competition codes to The Odds API sport keys (extend as needed)
COMPETITION_SPORT_MAP = {
    "PL": "soccer_epl",
    "PD": "soccer_spain_la_liga",
    "SA": "soccer_italy_serie_a",
    "BL1": "soccer_germany_bundesliga",
    "FL1": "soccer_france_ligue_one",
    "DED": "soccer_netherlands_eredivisie",
    "PPL": "soccer_portugal_primeira_liga",
    "ELC": "soccer_gbr_championship",
    "CL": "soccer_uefa_champs_league",
    "BSA": "soccer_brazil_serie_a",
    "CLI": "soccer_copa_libertadores",  # approximate
    "WC": "soccer_fifa_world_cup",
    # API-Football leagues (shelved — re-enable with the AF leagues in constants)
    # "MLS": "soccer_usa_mls",
    # "LMX": "soccer_mexico_ligamx",
    # add more mappings as needed
}

# Cache timeout for odds (seconds)
ODDS_CACHE_TIMEOUT = 60 * 60 * 36  # 36h keeps 11 two-market sport feeds near 440/500 monthly credits
PREFERRED_BOOKMAKERS = ["1xBet", "Tipico"]

# -------------------------
# Utilities for team normalization / fuzzy matching
# -------------------------
def fetch_odds(sport_key):
    """Fetch and cache The Odds API data within the project's free-tier budget.

    One request uses two market credits (h2h + totals) for one region. Cache
    successful responses, including valid empty lists, for 24 hours so manual
    refreshes and per-competition prediction tasks cannot exhaust the monthly
    free allocation.
    """
    if not sport_key or not ODDS_API_KEY:
        return []

    cache_key = f"the_odds_api:v2:{sport_key}:eu:h2h,totals"
    cached = cache.get(cache_key)
    if cached is not None:
        return cached

    url = f"https://api.the-odds-api.com/v4/sports/{sport_key}/odds/"
    params = {
        "regions": "eu",
        "markets": "h2h,totals",
        "oddsFormat": "decimal",
        "apiKey": ODDS_API_KEY,
    }
    try:
        resp = requests.get(url, params=params, timeout=8)
        remaining = resp.headers.get("x-requests-remaining")
        used = resp.headers.get("x-requests-used")
        if resp.status_code == 200:
            payload = resp.json()
            if isinstance(payload, list):
                cache.set(cache_key, payload, timeout=ODDS_CACHE_TIMEOUT)
                logger.info(
                    "THE_ODDS_API_USAGE sport=%s used=%s remaining=%s events=%s",
                    sport_key, used, remaining, len(payload),
                )
                return payload
            logger.warning(
                "The Odds API returned an unexpected payload for sport=%s",
                sport_key,
            )
        else:
            logger.warning(
                "The Odds API request failed sport=%s status=%s used=%s remaining=%s body=%s",
                sport_key, resp.status_code, used, remaining, getattr(resp, "text", "")[:250],
            )
    except requests.RequestException:
        logger.exception("The Odds API request failed for sport=%s", sport_key)
    except (TypeError, ValueError):
        logger.exception("Could not decode The Odds API response for sport=%s", sport_key)
    return []


def extract_odds_from_bookmaker(bookmaker, game):
    """Extract supported markets from either provider's normalized event shape."""
    odds_out = {
        "home": None,
        "draw": None,
        "away": None,
        "over25": None,
        "under25": None,
        "btts_yes": None,
        "btts_no": None,
    }
    home_name = normalize_team_lookup_key(game.get("home_team"))
    away_name = normalize_team_lookup_key(game.get("away_team"))

    for market in bookmaker.get("markets", []):
        market_key = market.get("key")
        for outcome in market.get("outcomes", []):
            name = str(outcome.get("name") or "").strip()
            normalized_name = normalize_team_lookup_key(name)
            price = outcome.get("price")
            if price is None:
                continue

            if market_key == "h2h":
                if normalized_name == home_name:
                    odds_out["home"] = price
                elif normalized_name == away_name:
                    odds_out["away"] = price
                elif name.lower() in {"draw", "x"}:
                    odds_out["draw"] = price

            elif market_key in {"totals", "over_under", "total_goals"}:
                point = outcome.get("point")
                lowered = name.lower()
                if point == 2.5 or "2.5" in lowered:
                    if lowered.startswith("over"):
                        odds_out["over25"] = price
                    elif lowered.startswith("under"):
                        odds_out["under25"] = price

            elif market_key in {"btts", "both_to_score"}:
                if name.lower() in {"yes", "y", "true"}:
                    odds_out["btts_yes"] = price
                elif name.lower() in {"no", "n", "false"}:
                    odds_out["btts_no"] = price

    return odds_out


def merge_odds_from_bookmakers(game):
    merged_odds = {
        "home": None,
        "draw": None,
        "away": None,
        "over25": None,
        "under25": None,
        "btts_yes": None,
        "btts_no": None,
        "bookmaker": None,
        "market_sources": {},
    }
    if not game.get("bookmakers"):
        return merged_odds

    ordered_bookmakers = sorted(
        game.get("bookmakers", []),
        key=lambda bookmaker: (
            0 if bookmaker.get("title") in PREFERRED_BOOKMAKERS else 1,
            PREFERRED_BOOKMAKERS.index(bookmaker.get("title")) if bookmaker.get("title") in PREFERRED_BOOKMAKERS else 999,
            bookmaker.get("title", ""),
        ),
    )

    for bookmaker in ordered_bookmakers:
        odds = extract_odds_from_bookmaker(bookmaker, game)
        for market_key in ("home", "draw", "away", "over25", "under25", "btts_yes", "btts_no"):
            if merged_odds[market_key] is None and odds.get(market_key) is not None:
                merged_odds[market_key] = odds.get(market_key)
                merged_odds["market_sources"][market_key] = bookmaker.get("title")
        if merged_odds["bookmaker"] is None and any(value is not None for value in odds.values()):
            merged_odds["bookmaker"] = bookmaker.get("title")

    return merged_odds


def normalize_team_name(team, names):
    match = difflib.get_close_matches(team, names, n=1, cutoff=0.7)
    return match[0] if match else team


def fixture_refresh_cache_key(competition_code, match_date):
    return f"fixture_refresh::{competition_code}::{match_date}"


def competition_odds_refresh_cache_key(competition_code):
    return f"competition_odds_refresh::{competition_code}"


def fixture_meta_cache_key(competition_code, match_date, home_team, away_team):
    return CacheKeys.fixture_meta(competition_code, match_date, home_team, away_team)


def format_kickoff_time(utc_date):
    if not utc_date:
        return ""
    try:
        parsed = datetime.fromisoformat(utc_date.replace("Z", "+00:00"))
        return timezone.localtime(parsed).strftime("%H:%M")
    except ValueError:
        return ""


def normalize_team_lookup_key(name):
    return _normalize_team_lookup_value(name)


def fetch_matches_for_status_refresh(competition_code, match_date, target_pairs=None):
    # Some feeds publish no live events but do publish completed scores later.
    from .fixture_sources import fetch_result_matches_by_date
    return fetch_result_matches_by_date(
        competition_code, match_date, target_pairs=target_pairs,
    )


def normalize_api_match_status(api_status):
    if api_status in {"FINISHED", "AWARDED"}:
        return "FINISHED"
    if api_status in {"IN_PLAY", "PAUSED", "LIVE"}:
        return "LIVE"
    if api_status in {"POSTPONED", "SUSPENDED", "CANCELLED"}:
        return api_status
    return "TIMED"


def refresh_prediction_statuses(competition_code, match_date, force=False):
    from .fixture_sources import _team_key

    match_date_str = match_date.isoformat() if isinstance(match_date, date) else str(match_date)
    if not competition_code or not match_date_str:
        return 0

    refresh_key = fixture_refresh_cache_key(competition_code, match_date_str)
    if not force and cache.get(refresh_key):
        return 0

    # A short-lived distributed lock prevents overlapping workers from querying
    # result providers for the same competition/date at the same time. The
    # five-minute refresh cache still throttles sequential runs.
    refresh_lock_key = f"{refresh_key}:lock"
    try:
        lock_acquired = cache.add(refresh_lock_key, True, timeout=120)
    except Exception as exc:
        logger.warning(
            "Result refresh lock unavailable for %s on %s; continuing without lock: %s",
            competition_code, match_date_str, exc,
        )
        lock_acquired = True
    if not lock_acquired:
        logger.info(
            "Skipping overlapping result refresh for %s on %s",
            competition_code, match_date_str,
        )
        return 0

    prediction_rows = list(MatchPrediction.objects.filter(
        competition=competition_code,
        match_date=match_date_str,
    ))
    if not prediction_rows:
        cache.set(refresh_key, True, timeout=300)
        return 0

    predictions = {}
    for prediction_row in prediction_rows:
        pair = (_team_key(prediction_row.home_team), _team_key(prediction_row.away_team))
        predictions.setdefault(pair, []).append(prediction_row)

    # Target only rows that still need status/result reconciliation. Exclude
    # already-complete historical scores so they cannot force needless fallback calls.
    target_pairs = {
        pair
        for pair, rows in predictions.items()
        if len(rows) == 1 and (
            rows[0].status != "FINISHED"
            or rows[0].actual_home_goals is None
            or rows[0].actual_away_goals is None
        )
    }
    matches = fetch_matches_for_status_refresh(
        competition_code, match_date_str, target_pairs=target_pairs,
    )
    if not matches:
        cache.set(refresh_key, True, timeout=300)
        return 0

    updated = 0
    for match in matches:
        home_team = match.get("homeTeam", {}).get("name")
        away_team = match.get("awayTeam", {}).get("name")
        if not home_team or not away_team:
            continue

        cache.set(
            fixture_meta_cache_key(competition_code, match_date_str, home_team, away_team),
            {"kickoff_time": format_kickoff_time(match.get("utcDate"))},
            timeout=60 * 60 * 12,
        )

        candidates = predictions.get((_team_key(home_team), _team_key(away_team)), [])
        # A normalized name pair can still be ambiguous if duplicate fixtures
        # were saved for the same competition/date. Never attach a score to an
        # arbitrary row in that case.
        if len(candidates) != 1:
            continue
        prediction = candidates[0]

        normalized_status = normalize_api_match_status(match.get("status"))
        changed = prediction.status != normalized_status
        prediction.status = normalized_status

        if normalized_status == "FINISHED":
            half_time_score = match.get("score", {}).get("halfTime", {})
            full_time_score = match.get("score", {}).get("fullTime", {})
            actual_ht_home_goals = half_time_score.get("home")
            actual_ht_away_goals = half_time_score.get("away")
            actual_home_goals = full_time_score.get("home")
            actual_away_goals = full_time_score.get("away")
            if prediction.actual_ht_home_goals != actual_ht_home_goals or prediction.actual_ht_away_goals != actual_ht_away_goals:
                changed = True
            prediction.actual_ht_home_goals = actual_ht_home_goals
            prediction.actual_ht_away_goals = actual_ht_away_goals
            if actual_home_goals is not None and actual_away_goals is not None:
                if prediction.actual_home_goals != actual_home_goals or prediction.actual_away_goals != actual_away_goals:
                    changed = True
                prediction.actual_home_goals = actual_home_goals
                prediction.actual_away_goals = actual_away_goals
                predicted_result = (
                    "Home" if (prediction.predicted_home_goals or 0) > (prediction.predicted_away_goals or 0)
                    else "Away" if (prediction.predicted_home_goals or 0) < (prediction.predicted_away_goals or 0)
                    else "Draw"
                )
                actual_result = (
                    "Home" if actual_home_goals > actual_away_goals
                    else "Away" if actual_home_goals < actual_away_goals
                    else "Draw"
                )
                prediction.is_accurate = (predicted_result == actual_result)

        if changed:
            prediction.save()
            updated += 1

    cache.set(refresh_key, True, timeout=300)
    return updated


def get_cached_kickoff_time(competition_code, match_date, home_team, away_team):
    match_date_str = match_date.isoformat() if isinstance(match_date, date) else str(match_date)
    cached = cache.get(fixture_meta_cache_key(competition_code, match_date_str, home_team, away_team), {})
    return cached.get("kickoff_time", "")


def _normalize_player_name(name):
    return re.sub(r"[^a-z0-9]+", " ", (name or "").lower()).strip()


def get_actual_scorer_names(competition_code, match_date, home_team, away_team):
    if not competition_code or not match_date:
        return None

    match_date_str = match_date.isoformat() if isinstance(match_date, date) else str(match_date)
    cache_key = f"actual_scorers::{competition_code}::{match_date_str}::{normalize_team_lookup_key(home_team)}::{normalize_team_lookup_key(away_team)}"
    cached = cache.get(cache_key)
    if cached is not None:
        return cached

    matches = fetch_matches_by_date(API_KEY, competition_code, match_date_str)
    target_home_aliases = _team_name_aliases(home_team)
    target_away_aliases = _team_name_aliases(away_team)

    for match in matches:
        api_home = (match.get("homeTeam") or {}).get("name")
        api_away = (match.get("awayTeam") or {}).get("name")
        if not api_home or not api_away:
            continue
        if not (_team_name_aliases(api_home) & target_home_aliases and _team_name_aliases(api_away) & target_away_aliases):
            continue

        scorer_names = []
        for goal in match.get("goals", []) or []:
            scorer = goal.get("scorer") or {}
            scorer_name = scorer.get("name") or goal.get("scorerName") or goal.get("playerName")
            if scorer_name:
                scorer_names.append(scorer_name)

        normalized_names = {_normalize_player_name(name) for name in scorer_names if name}
        cache.set(cache_key, normalized_names, timeout=300)
        return normalized_names

    cache.set(cache_key, None, timeout=300)
    return None


def upsert_match_odds(prediction, odds, bookmaker=None):
    """Persist only supplied prices so partial feeds never erase valid markets."""
    if not prediction or not odds:
        return None

    odds_obj, created = MatchOdds.objects.get_or_create(
        match=prediction,
        defaults={"market_sources": {}},
    )
    field_map = {
        "home": "home_win",
        "draw": "draw",
        "away": "away_win",
        "over25": "over_2_5",
        "under25": "under_2_5",
        "btts_yes": "btts_yes",
        "btts_no": "btts_no",
    }
    changed_fields = []
    for market_key, model_field in field_map.items():
        value = odds.get(market_key)
        if value is not None and getattr(odds_obj, model_field) != value:
            setattr(odds_obj, model_field, value)
            changed_fields.append(model_field)

    source_updates = odds.get("market_sources") or {}
    if source_updates:
        merged_sources = dict(odds_obj.market_sources or {})
        merged_sources.update(source_updates)
        if merged_sources != (odds_obj.market_sources or {}):
            odds_obj.market_sources = merged_sources
            changed_fields.append("market_sources")

    selected_bookmaker = bookmaker or odds.get("bookmaker")
    if selected_bookmaker and odds_obj.bookmaker != selected_bookmaker:
        odds_obj.bookmaker = selected_bookmaker
        changed_fields.append("bookmaker")

    if created or changed_fields:
        odds_obj.save()
    return odds_obj, created


def resolve_prediction_odds(prediction):
    try:
        return prediction.odds
    except MatchOdds.DoesNotExist:
        return None


def _persist_odds_events(candidate_predictions, odds_data):
    """Match provider events unambiguously and persist their available markets."""
    prediction_map = {}
    for prediction in candidate_predictions:
        key = (
            normalize_team_lookup_key(prediction.home_team),
            normalize_team_lookup_key(prediction.away_team),
        )
        prediction_map.setdefault(key, []).append(prediction)

    saved_count = 0
    for game in odds_data or []:
        home = game.get("home_team") or game.get("home")
        away = game.get("away_team") or game.get("away")
        if not home or not away:
            continue

        home_key = normalize_team_lookup_key(home)
        away_key = normalize_team_lookup_key(away)
        candidates = prediction_map.get((home_key, away_key), [])
        reversed_order = False
        if not candidates:
            candidates = prediction_map.get((away_key, home_key), [])
            reversed_order = bool(candidates)

        # Duplicate team pairs are ambiguous; never attach prices to an arbitrary row.
        if len(candidates) != 1:
            continue

        odds = merge_odds_from_bookmakers(game)
        if reversed_order:
            odds["home"], odds["away"] = odds.get("away"), odds.get("home")
            sources = odds.get("market_sources") or {}
            if "home" in sources or "away" in sources:
                sources = dict(sources)
                sources["home"], sources["away"] = sources.get("away"), sources.get("home")
                odds["market_sources"] = sources

        if not any(
            odds.get(key) is not None
            for key in ("home", "draw", "away", "over25", "under25", "btts_yes", "btts_no")
        ):
            continue

        upsert_match_odds(candidates[0], odds, bookmaker=odds.get("bookmaker"))
        saved_count += 1

    return saved_count


def update_odds_in_db(competition_code, match_dates=None):
    """Refresh odds from The Odds API and the date-scoped API-Football fallback."""
    prediction_filters = {"competition": competition_code}
    if match_dates:
        prediction_filters["match_date__in"] = list(match_dates)
    else:
        prediction_filters["match_date__gte"] = date.today() - timedelta(days=1)

    candidate_predictions = list(
        MatchPrediction.objects.filter(**prediction_filters).order_by("match_date", "id")
    )
    if not candidate_predictions:
        return 0

    sport_key = COMPETITION_SPORT_MAP.get(competition_code)
    odds_data = fetch_odds(sport_key) if sport_key else []
    saved_count = _persist_odds_events(candidate_predictions, odds_data)

    # API-Football's odds endpoint is date-scoped and can return events from
    # multiple competitions. Use it as a secondary source for every league:
    # The Odds API prices are persisted first, then API-Football only fills
    # missing markets/fixtures through the non-destructive odds upsert. The
    # date-level cache in fetch_odds_for_date keeps this to one API request per
    # match date across all competitions, within the 100-request daily quota.
    predictions_by_date = {}
    for prediction in candidate_predictions:
        predictions_by_date.setdefault(prediction.match_date, []).append(prediction)

    for match_date, date_predictions in predictions_by_date.items():
        fallback_events = fetch_odds_for_date(
            odds_api_key="",
            sport_key=None,
            match_date=match_date.isoformat(),
        )
        saved_count += _persist_odds_events(date_predictions, fallback_events)

    return saved_count


def refresh_competition_odds(competition_code, force=False, match_dates=None):
    if not competition_code:
        return 0
    refresh_key = competition_odds_refresh_cache_key(competition_code)
    if not force and cache.get(refresh_key):
        return 0
    updated = update_odds_in_db(competition_code, match_dates=match_dates)
    cache.set(refresh_key, True, timeout=300)
    return updated


def update_all_odds():
    """Refresh primary-feed competitions plus African API-Football odds leagues."""
    total_saved = 0
    competitions = list(COMPETITION_SPORT_MAP) + ["KEN", "NGA"]
    for comp in competitions:
        total_saved += update_odds_in_db(comp)
    return total_saved

def view_odds(request):
    competition = request.GET.get("competition", "EPL")
    sport_key = COMPETITION_SPORT_MAP.get(competition, "soccer_epl")

    # For testing, just grab all odds data for the competition
    odds_data = fetch_odds(sport_key)

    return render(request, "predict/view_odds.html", {
        "competition": competition,
        "sport_key": sport_key,
        "data": odds_data,  # full data for debugging in template
    })

def fetch_odds_for_match(match, competition_code="EPL"):
    sport_key = COMPETITION_SPORT_MAP.get(competition_code, "soccer_epl")
    odds_data = fetch_odds(sport_key)

    if not odds_data or "error" in odds_data:
        return None

    home = match["homeTeam"]["name"]
    away = match["awayTeam"]["name"]

    # Collect available names from API
    api_names = []
    for game in odds_data:
        api_names.extend([game["home_team"], game["away_team"]])

    # Normalize names
    home_norm = normalize_team_name(home, api_names)
    away_norm = normalize_team_name(away, api_names)

    for game in odds_data:
        if (game["home_team"] == home_norm and game["away_team"] == away_norm) or \
           (game["home_team"] == away_norm and game["away_team"] == home_norm):
            return merge_odds_from_bookmakers(game)

    return None

    
def get_top_predictions(limit=10, variant=1):
    return get_top_predictions_for_variant(limit=limit, variant=variant)
# -------------------------
# Helper: fetch actual results (existing)
# -------------------------
def fetch_actual_results(competition_code, match_date):
    matches = fetch_matches_for_status_refresh(competition_code, match_date)
    actual_results = []
    for match in matches:
        if match.get("status") != "FINISHED":
            continue
        home_team = match["homeTeam"]["name"]
        away_team = match["awayTeam"]["name"]
        full_time_score = match.get("score", {}).get("fullTime", {})
        actual_home_goals = full_time_score.get("home")
        actual_away_goals = full_time_score.get("away")
        if actual_home_goals is None or actual_away_goals is None:
            continue
        actual_result = (
            "Home" if actual_home_goals > actual_away_goals
            else "Away" if actual_home_goals < actual_away_goals
            else "Draw"
        )
        actual_results.append({
            "home_team": home_team,
            "away_team": away_team,
            "actual_home_goals": actual_home_goals,
            "actual_away_goals": actual_away_goals,
            "actual_result": actual_result,
        })
    return actual_results


# -------------------------
# LIVE PREDICTIONS (updated to include odds)
# -------------------------
def live_predictions_by_date(request):
    predictions = []
    message = ""
    form = LivePredictionForm(request.POST or None)
    if request.method == "POST" and form.is_valid():
        match_date = form.cleaned_data["match_date"].isoformat()
        competition_code = form.cleaned_data["competition"]

        # Use the configured multi-provider merger and the shared canonical
        # persistence path used by scheduled fixture ingestion.
        from .fixture_sources import fetch_fixture_matches_by_date
        matches = fetch_fixture_matches_by_date(API_KEY, competition_code, match_date)
        if not matches:
            message = "No matches found for the selected competition and date."
        else:
            model_bundle = get_or_train_model_bundle(competition_code)
            if model_bundle is None:
                message = f"No training data or model is available for {competitions.get(competition_code, competition_code)}."
            else:
                model_home, model_away, model_context = model_bundle
                actual_results = fetch_actual_results(competition_code, match_date)
                actual_result_map = {
                    (normalize_team_lookup_key(res["home_team"]), normalize_team_lookup_key(res["away_team"])): res
                    for res in actual_results
                }

                seen_fixtures = set()
                for match in matches:
                    home = (match.get("homeTeam") or {}).get("name")
                    away = (match.get("awayTeam") or {}).get("name")
                    if not home or not away:
                        continue

                    fixture_key = (
                        normalize_team_lookup_key(home),
                        normalize_team_lookup_key(away),
                    )
                    if fixture_key in seen_fixtures:
                        continue
                    seen_fixtures.add(fixture_key)

                    try:
                        # save_predictions handles legacy-name reconciliation,
                        # canonical IDs, immutable completed forecasts and
                        # concurrent imports consistently across all entry points.
                        saved_rows = save_predictions(
                            [match],
                            model_home,
                            model_away,
                            model_context,
                            match_date=match_date,
                            competition_code=competition_code,
                        )
                        if not saved_rows:
                            continue
                        prediction = saved_rows[0]
                        if isinstance(prediction, dict):
                            continue

                        odds = fetch_odds_for_match(match, competition_code)
                        if odds:
                            upsert_match_odds(prediction, odds)

                        result = actual_result_map.get(fixture_key)
                        if result and (
                            prediction.actual_home_goals is None
                            or prediction.actual_away_goals is None
                        ):
                            prediction.actual_home_goals = result["actual_home_goals"]
                            prediction.actual_away_goals = result["actual_away_goals"]
                            prediction.status = "FINISHED"
                            predicted_result = (
                                "Home" if prediction.predicted_home_goals > prediction.predicted_away_goals
                                else "Away" if prediction.predicted_home_goals < prediction.predicted_away_goals
                                else "Draw"
                            )
                            prediction.is_accurate = predicted_result == result["actual_result"]
                            prediction.save(update_fields=[
                                "actual_home_goals",
                                "actual_away_goals",
                                "status",
                                "is_accurate",
                            ])

                        predictions.append(prediction)
                    except Exception:
                        logger.exception(
                            "Live prediction failed for %s vs %s in %s",
                            home, away, competition_code,
                        )
    elif request.method != "POST":
        form = LivePredictionForm()

    return render(request, "predict/live_predictions.html", {
        "form": form,
        "predictions": predictions,
        "message": message,
        "selected_competition": form["competition"].value(),
    })


# -------------------------
# UPDATED get_top_predictions (uses odds + confidence heuristics)
# -------------------------
from datetime import date
from .models import MatchPrediction

# -------------------------
# store_top_pick_for_date (uses picks format above)
# -------------------------
def store_top_pick_for_date(predictions_by_date, specific_date=None, variant="1"):
    """
    Save top picks (from get_top_predictions-like structure) to TopPick DB.
    predictions_by_date: dict date_str -> list of picks
    """
    for date_str, picks in predictions_by_date.items():
        try:
            match_date = datetime.strptime(date_str, "%Y-%m-%d").date()
        except Exception:
            continue

        for p in picks:
            home_name = p["home_team"]
            away_name = p["away_team"]
            tip = p["tip"]
            confidence = p.get("confidence", 0)
            odds_val = p.get("odds", 0.0)

            TopPick.objects.update_or_create(
                match_date=match_date,
                home_team=home_name,
                away_team=away_name,
                variant=variant,
                defaults={
                    "tip": tip,
                    "confidence": confidence,
                    "odds": odds_val,
                    "actual_tip": None,
                    "is_correct": None,
                }
            )
    cache.delete("top_pick_slip_summary_v1")


# -------------------------
# Top picks view (updated to use our store/top logic)
# -------------------------
@require_GET
def top_picks_view(request):
    label_filter = request.GET.get("filter")
    match_date_str = request.GET.get("match_date")
    show_past = request.GET.get("past") == "1"
    variant = request.GET.get("variant", "1")
    variant = variant if variant in {"1", "2", "3", "4", "5", "6", "7"} else "1"

    today = timezone.localdate()

    if variant in {"5", "6", "7"} and not show_past:
        match_date = today
    elif match_date_str:
        try:
            match_date = date.fromisoformat(match_date_str)
        except ValueError:
            match_date = today
    else:
        upcoming_dates = TopPick.objects.filter(variant=variant, match_date__gte=today).order_by("match_date").values_list("match_date", flat=True).distinct()
        match_date = upcoming_dates.first() if upcoming_dates.exists() else today

    # Running Bet/Mshipi display one immutable accumulator batch.
    active_batch = None
    if variant in {"3", "4"} and not show_past:
        active_batch = SlipBatch.objects.filter(variant=variant, status="ACTIVE").order_by("-created_at").first()

    if show_past:
        if variant in {"3", "4"}:
            picks_qs = TopPick.objects.filter(variant=variant, match_date__lt=today).order_by("-confidence", "match_date")
        else:
            picks_qs = TopPick.objects.filter(variant=variant, match_date__lt=today).order_by("-match_date")
    elif variant in {"3", "4"}:
        picks_qs = TopPick.objects.filter(slip_batch=active_batch).order_by("-confidence", "match_date") if active_batch else TopPick.objects.none()
    elif variant in {"5", "6", "7"}:
        picks_qs = TopPick.objects.filter(variant=variant, match_date=today).order_by("-confidence")
    else:
        picks_qs = TopPick.objects.filter(match_date=match_date, variant=variant)

    pick_keys = list(
        picks_qs.values(
            "home_team",
            "away_team",
            "match_date",
        )
    )
    source = "cached"
    prediction_count_for_date = 0
    if not show_past and match_date:
        if variant in {"3", "4", "5", "6", "7"}:
            prediction_count_for_date = MatchPrediction.objects.filter(match_date=today).exclude(status="FINISHED").count()
        else:
            prediction_count_for_date = MatchPrediction.objects.filter(match_date=match_date).count()
    can_generate_top_picks = (
        not show_past
        and prediction_count_for_date > 0
        and not pick_keys
        and (
            (variant in {"3", "4", "5", "6", "7"} and True)
            or match_date >= today
        )
    )

    if not pick_keys and can_generate_top_picks:
        generation_limit = 20 if variant == "4" else (12 if variant in {"5", "6", "7"} else 10)
        predictions_by_date = get_top_predictions_for_variant(limit=generation_limit, variant=variant)
        if variant in {"3", "4", "5", "6", "7"}:
            store_top_pick_for_date(predictions_by_date, variant=variant)
        else:
            target_key = match_date.strftime("%Y-%m-%d")
            if target_key in predictions_by_date:
                store_top_pick_for_date({target_key: predictions_by_date[target_key]}, variant=variant)
        if variant in {"3", "4"}:
            active_batch = SlipBatch.objects.filter(variant=variant, status="ACTIVE").order_by("-created_at").first()
            picks_qs = TopPick.objects.filter(slip_batch=active_batch).order_by("-confidence", "match_date") if active_batch else TopPick.objects.none()
        elif variant in {"5", "6", "7"}:
            picks_qs = TopPick.objects.filter(variant=variant, match_date=today).order_by("-confidence")
        else:
            picks_qs = TopPick.objects.filter(match_date=match_date, variant=variant)
        pick_keys = list(
            picks_qs.values(
                "home_team",
                "away_team",
                "match_date",
            )
        )

    match_key_to_competition = {}
    match_key_to_prediction = {}
    if pick_keys:
        candidate_dates = sorted({p.get("match_date") for p in pick_keys if p.get("match_date")})
        prediction_rows = MatchPrediction.objects.filter(
            match_date__in=candidate_dates,
        ).select_related("odds")
        prediction_rows_by_date = _build_prediction_lookup(prediction_rows)

        for pick in pick_keys:
            competition_code = None
            matched_prediction = _match_prediction_from_lookup(
                prediction_rows_by_date,
                pick["match_date"],
                pick["home_team"],
                pick["away_team"],
            )
            if matched_prediction:
                competition_code = matched_prediction.competition
            key = (pick["match_date"], pick["home_team"], pick["away_team"])
            match_key_to_competition[key] = competition_code
            match_key_to_prediction[key] = matched_prediction

        # Statuses are refreshed by the scheduled live poll; page reads stay DB-only.

    update_actuals_for_top_picks(picks_qs)

    if variant == "3":
        picks_qs = picks_qs[:10]
    elif variant == "4":
        picks_qs = picks_qs[:20]
    elif variant in {"5", "6", "7"}:
        picks_qs = picks_qs[:12]

    picks = list(
        picks_qs.values(
            "home_team",
            "away_team",
            "tip",
            "actual_tip",
            "is_correct",
            "confidence",
            "odds",
            "match_date",
        )
    )

    if label_filter:
        picks = [p for p in picks if p.get("tip") == label_filter]

    enriched_picks = []
    top_pick_model_bundles = {}
    # TopPick's database uniqueness constraint uses raw provider team names.
    # Collapse aliases at the display layer so one real fixture appears once
    # per date, even when providers label the competition differently.
    seen_display_fixture_keys = set()
    for pick in picks:
        raw_home_team = pick.get("home_team")
        raw_away_team = pick.get("away_team")
        pick_key = (pick.get("match_date"), raw_home_team, raw_away_team)
        competition_code = match_key_to_competition.get(pick_key)
        matched_prediction = match_key_to_prediction.get(pick_key)
        competition_name = normalize_display_competition_name(
            competitions.get(competition_code, competition_code),
            code=competition_code,
        )
        metadata_home_name = matched_prediction.home_team if matched_prediction else raw_home_team
        metadata_away_name = matched_prediction.away_team if matched_prediction else raw_away_team
        meta_home = get_team_metadata(metadata_home_name, competition_code)
        meta_away = get_team_metadata(metadata_away_name, competition_code)
        home_name = normalize_display_team_name(
            meta_home.get("shortName"),
            fallback=raw_home_team,
            max_length=24,
        )
        away_name = normalize_display_team_name(
            meta_away.get("shortName"),
            fallback=raw_away_team,
            max_length=24,
        )
        display_fixture_key = (
            pick.get("match_date"),
            normalize_team_lookup_key(home_name),
            normalize_team_lookup_key(away_name),
        )
        if display_fixture_key in seen_display_fixture_keys:
            continue
        seen_display_fixture_keys.add(display_fixture_key)

        odds_value = pick.get("odds")
        if odds_value is None and matched_prediction:
            prediction = matched_prediction
            if prediction:
                try:
                    odds_obj = prediction.odds
                except MatchOdds.DoesNotExist:
                    odds_obj = None
                if odds_obj:
                    if pick.get("tip") == "1":
                        odds_value = odds_obj.home_win
                    elif pick.get("tip") == "2":
                        odds_value = odds_obj.away_win
                    elif pick.get("tip") == "X":
                        odds_value = odds_obj.draw
                    elif pick.get("tip") == "Over 2.5":
                        odds_value = odds_obj.over_2_5
                    elif pick.get("tip") == "Under 2.5":
                        odds_value = odds_obj.under_2_5
                    elif pick.get("tip") == "GG":
                        odds_value = odds_obj.btts_yes
                    elif pick.get("tip") == "NG":
                        odds_value = odds_obj.btts_no
        enriched_pick = dict(pick)
        enriched_pick["home_team"] = home_name
        enriched_pick["away_team"] = away_name
        enriched_pick["fixture"] = f"{home_name} vs {away_name}"
        enriched_pick["home_logo"] = meta_home.get("crest")
        enriched_pick["away_logo"] = meta_away.get("crest")
        enriched_pick["home_initials"] = team_initials(home_name)
        enriched_pick["away_initials"] = team_initials(away_name)
        enriched_pick["competition"] = competition_name
        enriched_pick["competition_code"] = competition_code
        enriched_pick["competition_logo"] = resolve_competition_logo(competition_code)
        enriched_pick["odds"] = odds_value
        enriched_pick["implied_probability"] = None
        enriched_pick["edge"] = None
        enriched_pick["reasons"] = []
        enriched_pick["actual_score"] = None
        if matched_prediction and competition_code:
            if competition_code not in top_pick_model_bundles:
                top_pick_model_bundles[competition_code] = get_or_train_model_bundle(competition_code)
            bundle = top_pick_model_bundles.get(competition_code)
            model_context = bundle[2] if bundle and len(bundle) == 3 else {}
            _, feature_snapshot = score_top_pick_markets(matched_prediction, model_context)
            implied_probability, edge = market_edge(pick.get("confidence"), odds_value)
            enriched_pick["implied_probability"] = implied_probability
            enriched_pick["edge"] = edge
            enriched_pick["reasons"] = explain_pick_reasons(
                pick.get("tip"),
                feature_snapshot,
                matched_prediction,
            )
            if matched_prediction.actual_home_goals is not None and matched_prediction.actual_away_goals is not None:
                enriched_pick["actual_score"] = f"{matched_prediction.actual_home_goals} - {matched_prediction.actual_away_goals}"
        enriched_pick["match_time"] = get_cached_kickoff_time(
            competition_code,
            pick.get("match_date"),
            metadata_home_name,
            metadata_away_name,
        )
        enriched_pick["detail_url"] = build_match_detail_url(matched_prediction, source="top_picks") if matched_prediction else None
        enriched_picks.append(enriched_pick)

    paginator = Paginator(enriched_picks, 10)
    page_number = request.GET.get("page")
    paginated_picks = paginator.get_page(page_number)
    visible_picks = list(paginated_picks.object_list)
    priced_legs = [pick for pick in visible_picks if pick.get("odds")]
    accumulator_summary = None
    if visible_picks:
        combined_odds = 1.0
        for pick in priced_legs:
            combined_odds *= float(pick["odds"])
        accumulator_summary = {
            "legs": len(visible_picks),
            "priced_legs": len(priced_legs),
            "combined_odds": round(combined_odds, 2) if priced_legs else None,
            "average_confidence": round(
                sum(float(pick.get("confidence") or 0) for pick in visible_picks) / len(visible_picks),
                1,
            ),
            "fully_priced": len(priced_legs) == len(visible_picks),
        }

    selected_code = request.GET.get("competition", "PL")
    league_table = get_league_table(selected_code)
    return render(request, "predict/top_picks.html", {
        "prediction": paginated_picks,
        "page_obj": paginated_picks,
        "filter_label": label_filter,
        "source": source,
        "selected_date": match_date,
        "show_past": show_past,
        "prediction_count_for_date": prediction_count_for_date,
        "can_generate_top_picks": can_generate_top_picks,
        "variant": variant,
        "header_label": {"3": "All Upcoming Dates", "4": "Mshipi", "5": "12 — Today", "6": "GG — Today", "7": "Over 2.5 — Today"}.get(variant, match_date.strftime("%B %d, %Y")),
        "slip_batch": active_batch,
        "accumulator_summary": accumulator_summary,
        "slip_summary": build_top_pick_slip_summary(),
    })


@require_GET
def won_slips_view(request):
    selected_variant = request.GET.get("variant")
    selected_variant = selected_variant if selected_variant in {"1", "2", "3", "4", "5", "6", "7"} else ""
    won_slips = build_won_slip_groups(selected_variant or None)

    # Won Slips does not need the live standings sidebar. Avoid triggering a
    # cold external standings-provider request during this page render.
    return render(request, "predict/won_slips.html", {
        "won_slips": won_slips,
        "selected_variant": selected_variant,
        "variant_options": [
            ("", "All Selections"),
            ("1", "Sure 1"),
            ("2", "Sure 2"),
            ("3", "Running Bet"),
            ("4", "Mshipi"),
            ("5", "12"),
            ("6", "GG"),
            ("7", "Over 2.5"),
        ],
    })


@require_GET
def export_won_slips_pdf(request):
    selected_variant = request.GET.get("variant")
    selected_variant = selected_variant if selected_variant in {"1", "2", "3", "4"} else ""
    won_slips = build_won_slip_groups(selected_variant or None)

    response = HttpResponse(content_type="application/pdf")
    suffix = selected_variant or "all"
    response["Content-Disposition"] = f'attachment; filename="won_slips_{suffix}.pdf"'

    import io
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4, landscape
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=landscape(A4),
        leftMargin=12 * mm,
        rightMargin=12 * mm,
        topMargin=12 * mm,
        bottomMargin=12 * mm,
    )
    styles = getSampleStyleSheet()
    story = [Paragraph("Won Slips", styles["Heading2"]), Spacer(1, 5 * mm)]

    if not won_slips:
        story.append(Paragraph("No won slips found for the selected selection yet.", styles["BodyText"]))
    else:
        for slip in won_slips:
            summary = f"{slip['variant_label']} - {slip['match_date']} - {slip['legs_count']} legs"
            if slip.get("combined_odds"):
                summary += f" - {slip['combined_odds']:.2f} combined odds"
            story.append(Paragraph(summary, styles["Heading4"]))
            table_data = [["Fixture", "Tip", "FT", "Odds"]]
            for leg in slip["legs"]:
                table_data.append([
                    f"{leg.home_team} vs {leg.away_team}",
                    leg.tip,
                    leg.actual_score or "-",
                    "-" if leg.odds is None else f"{leg.odds:.2f}",
                ])
            table = Table(table_data, repeatRows=1, colWidths=[100 * mm, 28 * mm, 24 * mm, 22 * mm])
            table.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#EAF0FF")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#1E3A8A")),
                ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#D6DCE8")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]))
            story.extend([table, Spacer(1, 5 * mm)])

    doc.build(story)
    response.write(buffer.getvalue())
    return response


@require_GET
def combo_builder_view(request):
    try:
        size = int(request.GET.get("size", 5))
    except (TypeError, ValueError):
        size = 5
    market_filter = request.GET.get("market", "")
    style = request.GET.get("style", "safe")

    context = build_combo_builder_context(size=size, market_filter=market_filter, style=style)
    context["tracked_slip"] = auto_track_combo_slip(context, size=size, market_filter=market_filter, style=style)
    context["saved_slips"] = recent_saved_combo_slips()
    context["combo_tracking_summary"] = combo_slip_tracking_summary()
    selected_code = request.GET.get("competition", "PL")
    context["league_table"] = get_league_table(selected_code)
    context["competitions"] = competitions
    context["selected_competition"] = selected_code
    return render(request, "predict/combo_builder.html", context)


def get_market_groups():
    return {
        "all": {
            "label": "All Markets",
            "description": "Every supported market in one place.",
            "markets": [
                "1", "2", "X", "GG", "NG", "Over 2.5", "Under 2.5",
                "Any Team Over 1.5", "Home Win Either Half", "Away Win Either Half",
                "Home Team Over 1.0", "Away Team Over 1.0",
            ],
        },
        "results": {
            "label": "1X2",
            "description": "Straight match result picks.",
            "markets": ["1", "X", "2"],
        },
        "goals": {
            "label": "Goals",
            "description": "Totals and high-scoring team angles.",
            "markets": ["Over 2.5", "Under 2.5", "Any Team Over 1.5"],
        },
        "btts": {
            "label": "BTTS",
            "description": "Both teams to score or not to score.",
            "markets": ["GG", "NG"],
        },
        "team_goals": {
            "label": "Team Goals",
            "description": "Home and away team goal lines.",
            "markets": ["Home Team Over 1.0", "Away Team Over 1.0"],
        },
        "halves": {
            "label": "Either Half",
            "description": "Team to win at least one half.",
            "markets": ["Home Win Either Half", "Away Win Either Half"],
        },
    }


def get_market_scopes():
    return {
        "today": {"label": "Today"},
        "tomorrow": {"label": "Tomorrow"},
        "weekend": {"label": "Weekend"},
        "all": {"label": "All Upcoming"},
    }


def get_market_sort_options():
    return {
        "confidence": {"label": "Highest Confidence"},
        "edge": {"label": "Best Edge"},
        "kickoff": {"label": "Earliest Kickoff"},
    }


def _market_pick_time_sort_value(row):
    match_time = row.get("match_time")
    if not match_time:
        return "99:99"
    return str(match_time)


def build_market_pick_rows(group_key=None, market_name=None, scope_key=None, sort_key=None, limit_key=None, priced_only=False):
    market_groups = get_market_groups()
    market_scopes = get_market_scopes()
    market_sort_options = get_market_sort_options()
    all_markets = market_groups["all"]["markets"]
    selected_group = group_key or "goals"
    if selected_group not in market_groups:
        selected_group = "goals"
    selected_scope = scope_key or "all"
    if selected_scope not in market_scopes:
        selected_scope = "all"
    selected_sort = sort_key or "confidence"
    if selected_sort not in market_sort_options:
        selected_sort = "confidence"
    selected_limit = limit_key or "20"
    if selected_limit not in {"20", "50", "all"}:
        selected_limit = "20"
    group_markets = market_groups[selected_group]["markets"]
    selected_market = market_name or group_markets[0]
    if selected_market not in all_markets or selected_market not in group_markets:
        selected_market = group_markets[0]

    today = timezone.localdate()
    tomorrow = today + timedelta(days=1)
    weekend_start = today + timedelta(days=max(0, 5 - today.weekday()))
    weekend_end = weekend_start + timedelta(days=1)

    predictions = MatchPrediction.objects.select_related("odds").filter(match_date__gte=today)
    if selected_scope == "today":
        predictions = predictions.filter(match_date=today)
    elif selected_scope == "tomorrow":
        predictions = predictions.filter(match_date=tomorrow)
    elif selected_scope == "weekend":
        predictions = predictions.filter(match_date__range=(weekend_start, weekend_end))
    predictions = predictions.order_by("match_date", "competition", "home_team")
    model_bundles = {}
    rows = []
    category_summary = {
        key: {"count": 0, "confidence_total": 0.0}
        for key in market_groups
        if key != "all"
    }

    refresh_pairs = list(predictions.values_list("competition", "match_date").distinct())
    for competition_code, refresh_date in refresh_pairs:
        if competition_code and refresh_date:
            refresh_prediction_statuses(competition_code, refresh_date)

    for prediction in predictions:
        competition_code = prediction.competition
        if competition_code not in model_bundles:
            model_bundles[competition_code] = get_or_train_model_bundle(competition_code)
        bundle = model_bundles.get(competition_code)
        model_context = bundle[2] if bundle and len(bundle) == 3 else {}
        ranked_markets, feature_snapshot = score_top_pick_markets(prediction, model_context)
        ranked_map = {market: float(confidence) for market, confidence in ranked_markets}
        for category_key, category in market_groups.items():
            if category_key == "all":
                continue
            available = [
                ranked_map[market_name]
                for market_name in category["markets"]
                if market_name in ranked_map
            ]
            if available:
                category_summary[category_key]["count"] += 1
                category_summary[category_key]["confidence_total"] += max(available)
        target_market = next(((market, confidence) for market, confidence in ranked_markets if market == selected_market), None)
        if not target_market:
            continue

        confidence = float(target_market[1])
        try:
            odds_obj = prediction.odds
        except MatchOdds.DoesNotExist:
            odds_obj = None
        odds_value = _market_odds_value(odds_obj, selected_market)
        implied_probability, edge = market_edge(confidence, odds_value)

        actual_tip = None
        is_correct = None
        actual_score = None
        if prediction.actual_home_goals is not None and prediction.actual_away_goals is not None:
            home_g = prediction.actual_home_goals
            away_g = prediction.actual_away_goals
            ht_home_g = prediction.actual_ht_home_goals
            ht_away_g = prediction.actual_ht_away_goals
            actual_score = f"{home_g} - {away_g}"
            result_tip = "1" if home_g > away_g else "2" if home_g < away_g else "X"
            gg = home_g >= 1 and away_g >= 1
            over_2_5 = (home_g + away_g) > 2.5
            under_2_5 = not over_2_5
            nogg = not gg
            any_team_over_1_5 = max(home_g, away_g) >= 2
            home_team_over_1_0 = home_g >= 2
            away_team_over_1_0 = away_g >= 2
            home_team_over_1_0_push = home_g == 1
            away_team_over_1_0_push = away_g == 1
            home_second_half = (home_g - ht_home_g) if ht_home_g is not None else None
            away_second_half = (away_g - ht_away_g) if ht_away_g is not None else None
            home_win_either_half = (
                (ht_home_g is not None and ht_away_g is not None and ht_home_g > ht_away_g)
                or (home_second_half is not None and away_second_half is not None and home_second_half > away_second_half)
            )
            away_win_either_half = (
                (ht_home_g is not None and ht_away_g is not None and ht_away_g > ht_home_g)
                or (home_second_half is not None and away_second_half is not None and away_second_half > home_second_half)
            )

            if selected_market == "GG" and gg:
                actual_tip = "GG"
            elif selected_market == "NG" and nogg:
                actual_tip = "NG"
            elif selected_market == "Over 2.5" and over_2_5:
                actual_tip = "Over 2.5"
            elif selected_market == "Under 2.5" and under_2_5:
                actual_tip = "Under 2.5"
            elif selected_market == "Any Team Over 1.5" and any_team_over_1_5:
                actual_tip = "Any Team Over 1.5"
            elif selected_market == "Home Win Either Half" and home_win_either_half:
                actual_tip = "Home Win Either Half"
            elif selected_market == "Away Win Either Half" and away_win_either_half:
                actual_tip = "Away Win Either Half"
            elif selected_market == "Home Team Over 1.0" and home_team_over_1_0:
                actual_tip = "Home Team Over 1.0"
            elif selected_market == "Away Team Over 1.0" and away_team_over_1_0:
                actual_tip = "Away Team Over 1.0"
            elif selected_market == "Home Team Over 1.0" and home_team_over_1_0_push:
                actual_tip = "Refund"
            elif selected_market == "Away Team Over 1.0" and away_team_over_1_0_push:
                actual_tip = "Refund"
            else:
                actual_tip = result_tip
            is_correct = None if actual_tip == "Refund" else (selected_market == actual_tip)

        meta_home = get_team_metadata(prediction.home_team, prediction.competition)
        meta_away = get_team_metadata(prediction.away_team, prediction.competition)
        rows.append({
            "match_date": prediction.match_date,
            "match_time": get_cached_kickoff_time(prediction.competition, prediction.match_date, prediction.home_team, prediction.away_team),
            "competition": normalize_display_competition_name(
                competitions.get(prediction.competition, prediction.competition),
                code=prediction.competition,
            ),
            "competition_logo": resolve_competition_logo(prediction.competition),
            "home_team": normalize_display_team_name(meta_home.get("shortName"), fallback=prediction.home_team, max_length=24),
            "away_team": normalize_display_team_name(meta_away.get("shortName"), fallback=prediction.away_team, max_length=24),
            "home_logo": meta_home.get("crest"),
            "away_logo": meta_away.get("crest"),
            "tip": selected_market,
            "confidence": confidence,
            "odds": odds_value,
            "implied_probability": implied_probability,
            "edge": edge,
            "actual_score": actual_score,
            "actual_tip": actual_tip,
            "is_correct": is_correct,
            "reasons": explain_pick_reasons(selected_market, feature_snapshot, prediction),
            "detail_url": build_match_detail_url(prediction, source="predictions"),
        })

    if priced_only:
        rows = [item for item in rows if item.get("odds") is not None]

    if selected_sort == "edge":
        rows.sort(
            key=lambda item: (
                item.get("edge") is None,
                -(item.get("edge") or float("-inf")),
                item["match_date"],
                -item["confidence"],
            )
        )
    elif selected_sort == "kickoff":
        rows.sort(
            key=lambda item: (
                item["match_date"],
                _market_pick_time_sort_value(item),
                -item["confidence"],
            )
        )
    else:
        rows.sort(key=lambda item: (item["match_date"], -item["confidence"]))

    total_count = len(rows)
    if selected_limit != "all":
        rows = rows[:int(selected_limit)]

    return selected_group, selected_market, selected_scope, selected_sort, selected_limit, total_count, [
        {"key": key, "label": data["label"]}
        for key, data in market_groups.items()
        if key != "all"
    ], group_markets, [
        {"key": key, "label": data["label"]}
        for key, data in market_scopes.items()
    ], [
        {"key": key, "label": data["label"]}
        for key, data in market_sort_options.items()
    ], rows, category_summary


def market_picks_view(request):
    priced_only = request.GET.get("priced") == "1"
    selected_group, selected_market, selected_scope, selected_sort, selected_limit, total_count, market_groups, market_options, market_scopes, market_sort_options, rows, category_summary = build_market_pick_rows(
        request.GET.get("group"),
        request.GET.get("market"),
        request.GET.get("scope"),
        request.GET.get("sort"),
        request.GET.get("limit"),
        priced_only,
    )
    selected_view = request.GET.get("view", "card")
    if selected_view not in {"card", "table"}:
        selected_view = "card"
    priced_rows = [row for row in rows if row.get("odds") is not None]
    view_summary = {
        "count": len(rows),
        "total_count": total_count,
        "priced": len(priced_rows),
        "avg_confidence": round(
            sum(float(row.get("confidence") or 0) for row in rows) / len(rows),
            1,
        ) if rows else None,
        "avg_edge": round(
            sum(float(row.get("edge") or 0) for row in rows if row.get("edge") is not None) /
            max(1, sum(1 for row in rows if row.get("edge") is not None)),
            1,
        ) if any(row.get("edge") is not None for row in rows) else None,
    }
    priced_only_count = len(priced_rows)

    selected_code = request.GET.get("competition", "PL")
    league_table = get_league_table(selected_code)
    return render(request, "predict/market_picks.html", {
        "predictions": rows,
        "selected_market": selected_market,
        "selected_group": selected_group,
        "selected_scope": selected_scope,
        "selected_sort": selected_sort,
        "selected_limit": selected_limit,
        "priced_only": priced_only,
        "selected_view": selected_view,
        "market_groups": market_groups,
        "market_scopes": market_scopes,
        "market_sort_options": market_sort_options,
        "market_limit_options": [
            {"key": "20", "label": "Top 20"},
            {"key": "50", "label": "Top 50"},
            {"key": "all", "label": "All"},
        ],
        "active_filter_chips": [
            next((group["label"] for group in market_groups if group["key"] == selected_group), selected_group.title()),
            next((scope["label"] for scope in market_scopes if scope["key"] == selected_scope), selected_scope.title()),
            selected_market,
            next((sort_option["label"] for sort_option in market_sort_options if sort_option["key"] == selected_sort), selected_sort.title()),
            next((limit_option["label"] for limit_option in [
                {"key": "20", "label": "Top 20"},
                {"key": "50", "label": "Top 50"},
                {"key": "all", "label": "All"},
            ] if limit_option["key"] == selected_limit), selected_limit.upper()),
        ] + (["Priced Only"] if priced_only else []),
        "market_options": market_options,
        "view_summary": view_summary,
        "priced_only_count": priced_only_count,
        "market_category_cards": [
            {
                "key": key,
                "label": data["label"],
                "description": data["description"],
                "markets": data["markets"],
                "default_market": data["markets"][0],
                "pick_count": category_summary[key]["count"],
                "avg_confidence": round(category_summary[key]["confidence_total"] / category_summary[key]["count"], 1)
                if category_summary[key]["count"] else None,
            }
            for key, data in get_market_groups().items()
            if key != "all"
        ],
        "league_table": league_table,
        "competitions": competitions,
        "selected_competition": selected_code,
    })


@require_POST
def save_combo_slip_view(request):
    try:
        size = int(request.POST.get("size", 5))
    except (TypeError, ValueError):
        size = 5
    market_filter = request.POST.get("market", "")
    style = request.POST.get("style", "safe")
    context = build_combo_builder_context(size=size, market_filter=market_filter, style=style)
    combo_rows = context.get("combo_rows") or []
    summary = context.get("summary")

    if not combo_rows or not summary:
        messages.error(request, "No combo is available to save for the current selection.")
        return redirect(f"{reverse('combo_builder')}?size={size}&market={quote(market_filter)}&style={style}")

    slip_name = (request.POST.get("name") or "").strip()
    if not slip_name:
        market_label = market_filter or "Mixed"
        slip_name = f"{style.title()} {size}-Leg {market_label}"

    slip = ComboSlip.objects.create(
        name=slip_name,
        size=summary["legs"],
        market_filter=market_filter,
        style=style,
        combined_odds=summary.get("combined_odds"),
        average_confidence=summary.get("average_confidence") or 0,
        priced_legs=summary.get("priced_legs") or 0,
        auto_generated=False,
        signature=None,
    )
    ComboSlipLeg.objects.bulk_create([
        ComboSlipLeg(
            slip=slip,
            match_date=row["match_date"],
            competition=row["competition"],
            home_team=row["home_team"],
            away_team=row["away_team"],
            tip=row["tip"],
            confidence=row["confidence"],
            odds=row.get("odds"),
        )
        for row in combo_rows
    ])

    messages.success(request, f'Saved combo slip "{slip.name}".')
    return redirect(f"{reverse('combo_builder')}?size={size}&market={quote(market_filter)}&style={style}")


@require_POST
def generate_all_combo_slips_view(request):
    stats = generate_all_combo_slips()
    messages.success(
        request,
        f"Tracked combos refreshed. Created {stats['created']}, already tracked {stats['existing']}, skipped {stats['skipped']}.",
    )
    return redirect(reverse("combo_builder"))


@require_POST
def regenerate_top_picks(request):
    match_date_str = request.POST.get("match_date")
    variant = request.POST.get("variant", "1")
    variant = variant if variant in {"1", "2", "3", "4", "5", "6", "7"} else "1"

    if match_date_str:
        try:
            match_date = date.fromisoformat(match_date_str)
        except ValueError:
            match_date = timezone.localdate()
    else:
        match_date = timezone.localdate()

    target_date = match_date.isoformat()
    if match_date < timezone.localdate():
        return redirect(f"{reverse('top_picks')}?match_date={target_date}&variant={variant}")

    if variant in {"3", "4"}:
        prediction_count = MatchPrediction.objects.filter(match_date__gte=timezone.localdate()).count()
    else:
        prediction_count = MatchPrediction.objects.filter(match_date=match_date).exclude(status="FINISHED").count()

    if prediction_count == 0:
        return redirect(f"{reverse('top_picks')}?match_date={target_date}&variant={variant}")

    generation_limit = 20 if variant == "4" else (12 if variant in {"5", "6", "7"} else 10)
    predictions_by_date = get_top_predictions_for_variant(limit=generation_limit, variant=variant)
    if variant in {"3", "4"}:
        store_top_pick_for_date(predictions_by_date, variant=variant)
        return redirect(f"{reverse('top_picks')}?variant={variant}")

    if target_date in predictions_by_date:
        # The store helper updates unsettled picks in place and preserves settled history.
        store_top_pick_for_date({target_date: predictions_by_date[target_date]}, variant=variant)
        return redirect(f"{reverse('top_picks')}?match_date={target_date}&variant={variant}")
    return redirect(f"{reverse('top_picks')}?match_date={target_date}&variant={variant}")


# -------------------------
# Remaining views (mostly unchanged) - results, training, admin dashboard, export, etc.
# -------------------------
@login_required
def admin_task_dashboard(request):
    """Staff dashboard: report training, fixture discovery and prediction output separately."""
    from django.http import HttpResponseForbidden
    from .providers import get_provider
    from .fixture_sources import (
        _provider_order, get_provider_diagnostic, provider_configuration,
        _result_provider_order, get_result_provider_diagnostic,
    )

    if not request.user.is_staff:
        return HttpResponseForbidden("Staff access is required.")

    today = timezone.localdate()
    tasks = PeriodicTask.objects.select_related("interval", "crontab").order_by("name")
    task_info = []
    for task in tasks:
        try: args = json.loads(task.args or "[]")
        except (TypeError, ValueError): args = []
        try: kwargs = json.loads(task.kwargs or "{}")
        except (TypeError, ValueError): kwargs = {}
        task_info.append({"name":task.name,"task":task.task,"task_label":format_task_label(task.task),
            "enabled":task.enabled,"last_run_at":task.last_run_at,"interval":task.interval,
            "crontab":task.crontab,"args":args,"kwargs":kwargs,"last_triggered":task.date_changed})

    competition_rows = []
    totals = {"competitions":len(COMPETITIONS),"training_entries":0,"predictions":0,
        "upcoming_predictions":0,"competitions_with_predictions":0,"competitions_without_upcoming":0,
        "competitions_with_fixtures":0,"competitions_never_checked":0}
    for code,name in COMPETITIONS.items():
        df=cache.get(f"training_data_{code}")
        training_entries=len(df) if df is not None else 0
        qs=MatchPrediction.objects.filter(competition=code)
        prediction_count=qs.count()
        upcoming_count=qs.filter(match_date__gte=today).exclude(status="FINISHED").count()
        latest_match_date=qs.order_by("-match_date").values_list("match_date",flat=True).first()
        provider=get_provider(code); diagnostics=[]
        for p in _provider_order(code):
            configured,credential_name=provider_configuration(p,code)
            state=get_provider_diagnostic(code,p) or {}
            diagnostics.append({"provider":p,"configured":configured,"credential_name":credential_name,
                "status":state.get("status","never_checked"),"fixture_count":state.get("fixture_count",0),
                "last_checked":state.get("last_checked"),"last_success":state.get("last_success"),
                "last_match_date":state.get("last_match_date"),"last_error":state.get("last_error")})
        result_diagnostics=[]
        for result_provider in _result_provider_order(code):
            result_configured,result_credential=provider_configuration(result_provider,code)
            result_state=get_result_provider_diagnostic(code,result_provider) or {}
            result_diagnostics.append({
                "provider":result_provider,
                "configured":result_configured,
                "credential_name":result_credential,
                "status":result_state.get("status","never_checked"),
                "result_count":result_state.get("result_count",0),
                "last_checked":result_state.get("last_checked"),
                "last_result_success":result_state.get("last_result_success"),
                "last_match_date":result_state.get("last_match_date"),
                "last_error":result_state.get("last_error"),
            })
        result_sources_with_scores=[d["provider"] for d in result_diagnostics if d["last_result_success"]]
        result_statuses=[d["status"] for d in result_diagnostics if d["status"]!="never_checked"]
        found=[d for d in diagnostics if d["status"]=="fixtures_found"]
        checked=[d for d in diagnostics if d["status"]!="never_checked"]
        primary=next((d for d in diagnostics if d["provider"]==provider),diagnostics[0] if diagnostics else {})
        fixture_status="fixtures_found" if found else (primary.get("status","never_checked"))
        fixture_providers=[d["provider"] for d in found]
        fixture_count=max((d["fixture_count"] for d in found),default=0)
        if upcoming_count: coverage_status="generated"
        elif found: coverage_status="fixtures_pending"
        elif not checked: coverage_status="never_checked"
        elif all(d["status"] in {"empty_response","not_configured"} for d in checked): coverage_status="no_fixtures"
        elif any(d["status"]=="error" for d in checked): coverage_status="provider_error"
        else: coverage_status="checked"
        task_result=cache.get(f"prediction_coverage_result_{code}") or {}
        totals["training_entries"]+=training_entries; totals["predictions"]+=prediction_count
        totals["upcoming_predictions"]+=upcoming_count
        if prediction_count: totals["competitions_with_predictions"]+=1
        if not upcoming_count: totals["competitions_without_upcoming"]+=1
        if found: totals["competitions_with_fixtures"]+=1
        if not checked: totals["competitions_never_checked"]+=1
        competition_rows.append({"code":code,"name":name,"provider":provider,"provider_diagnostics":diagnostics,
            "result_provider_diagnostics":result_diagnostics,
            "result_sources_with_scores":result_sources_with_scores,
            "result_provider_status":"results_found" if result_sources_with_scores else ("not_checked" if not result_statuses else "no_results"),
            "training_cached":df is not None,"training_entries":training_entries,"prediction_count":prediction_count,
            "upcoming_count":upcoming_count,"latest_match_date":latest_match_date,"coverage_status":coverage_status,
            "fixture_status":fixture_status,"provider_fixture_count":fixture_count,"fixture_providers":fixture_providers,
            "provider_error":primary.get("last_error"),"pipeline_result":task_result})

    recent_predictions=MatchPrediction.objects.order_by("-match_date")[:8]
    return render(request,"predict/admin_dashboard.html",{"tasks":task_info,"competition_rows":competition_rows,
        "totals":totals,"recent_predictions":recent_predictions,"competitions":COMPETITIONS,"today":today})


def elo_rankings(request):
    """ELO rankings page with optional per-league filter."""
    comp_filter = request.GET.get("competition", "")
    elo_all = []
    elo_error = None

    if comp_filter:
        # Filter global ELO by teams in this league's standings table (fast, cached)
        try:
            from predict.utils import _get_global_elo, get_league_table
            global_elo = _get_global_elo()
            table = get_league_table(comp_filter)
            league_teams = {row["team"]["name"] for row in table} if table else set()
            if league_teams:
                elo_all = sorted(
                    ((t, global_elo.get(t, 0)) for t in league_teams),
                    key=lambda x: -x[1]
                )
            else:
                elo_all = []
            if not elo_all:
                elo_error = f"No standings data for {comp_filter}."
        except Exception as e:
            elo_error = str(e)
    else:
        # Global cross-league ELO (cached, fast)
        try:
            from predict.utils import _get_global_elo
            global_elo = _get_global_elo()
            if global_elo:
                elo_all = sorted(global_elo.items(), key=lambda x: -x[1])
        except Exception as e:
            elo_error = str(e)

    if not elo_all and not elo_error:
        elo_error = "ELO not yet computed — run predictions first."

    return render(request, "predict/elo_rankings.html", {
        "elo_all": elo_all,
        "elo_error": elo_error,
        "competitions": COMPETITIONS,
        "selected_comp": comp_filter,
    })


# Maps the legacy Celery task paths (still shown on the dashboard) to the
# synchronous run_task jobs that replaced them.
TASK_PATH_TO_JOB = {
    "predict.tasks.trigger_staggered_scheduling": "predictions",
    "predict.tasks.schedule_predictions_staggered": "predictions",
    "predict.tasks.cache_training_data": "training",
    "predict.tasks.refresh_daily_odds_cache": "odds",
    "predict.tasks.refresh_all_league_tables": "tables",
    "predict.tasks.update_metadata_task": "metadata",
    "predict.tasks.refresh_live_match_data": "live",
}


@login_required
@require_POST
def trigger_task_now(request):
    import threading
    from django.core.management import call_command

    task_path = request.POST.get("task_path", "").strip()
    job = TASK_PATH_TO_JOB.get(task_path)
    if job is None:
        return JsonResponse({"success": False, "message": "Task is not allowed."}, status=400)

    # Run in a background thread so the request returns immediately —
    # jobs like predictions can take several minutes.
    def _run():
        try:
            call_command("run_task", job)
        except Exception as exc:
            logging.getLogger(__name__).error("trigger_task_now %s failed: %s", job, exc)

    threading.Thread(target=_run, daemon=True).start()
    return JsonResponse({"success": True, "message": f"{task_path} triggered (running in background)."})


@login_required
@require_POST
def refresh_cache_now(request):
    comp = request.POST.get("competition")
    if comp not in COMPETITIONS:
        return JsonResponse({"success": False, "message": "Invalid competition."}, status=400)

    df = fetch_training_data_all_seasons(comp)
    if not df.empty:
        cache.set(f"training_data_{comp}", df, timeout=60 * 60 * 24 * 7)
        return JsonResponse({"success": True, "message": f"Cache refreshed for {comp}"})
    return JsonResponse({"success": False, "message": f"No data fetched for {comp}."}, status=502)


@login_required
@require_POST
def clear_cache_now(request):
    comp = request.POST.get("competition")
    if comp not in COMPETITIONS:
        return JsonResponse({"success": False, "message": "Invalid competition."}, status=400)

    cache.delete(f"training_data_{comp}")
    return JsonResponse({"success": True, "message": f"Cache cleared for {comp}"})


def results_view(request):
    matches = MatchPrediction.objects.filter(status="FINISHED").order_by('-match_date')
    for match in matches:
        match.correct = (match.predicted_home_goals is not None and match.predicted_away_goals is not None and
                         ((match.predicted_home_goals > match.predicted_away_goals and match.actual_home_goals > match.actual_away_goals) or
                          (match.predicted_home_goals < match.predicted_away_goals and match.actual_home_goals < match.actual_away_goals) or
                          (match.predicted_home_goals == match.predicted_away_goals and match.actual_home_goals == match.actual_away_goals)))
    return render(request, "predict/results.html", {"matches": matches})


def train_model_view(request):
    message = ""
    if request.method == "POST":
        competition_code = request.POST.get("competition")
        if not competition_code:
            message = "Please select a competition."
        else:
            seasons = list(range(2019, datetime.now().year + 1))
            all_data = []
            for season in seasons:
                data = fetch_matches_by_season(API_KEY, competition_code, season)
                if data:
                    df = pd.DataFrame(data)
                    if not df.empty:
                        df["home_team"] = df["homeTeam"].apply(lambda x: x["name"])
                        df["away_team"] = df["awayTeam"].apply(lambda x: x["name"])
                        df["home_goals"] = df["score"].apply(lambda x: x["fullTime"]["home"])
                        df["away_goals"] = df["score"].apply(lambda x: x["fullTime"]["away"])
                        all_data.append(df[["home_team", "away_team", "home_goals", "away_goals"]])

            if all_data:
                final_df = pd.concat(all_data, ignore_index=True)
                X, y_home, y_away, label_encoder = preprocess_api_data(final_df)
                model_dict = train_models(X, y_home, y_away)
                cache.set(f"{competition_code}_models", (model_dict, label_encoder), timeout=604800)
                message = f"Model trained and cached for {competitions.get(competition_code, competition_code)}."
            else:
                message = "No data available to train the model."

    return render(request, "predict/train_model.html", {
        "competitions": competitions,
        "message": message
    })


def cached_models_status(request):
    status = {}
    for code, name in competitions.items():
        key = f"{code}_models"
        status[name] = cache.get(key) is not None
    return JsonResponse(status)


def suggest_match_date(request):
    comp = request.GET.get("competition")
    date_str = request.GET.get("date")
    api_key = os.getenv("FOOTBALL_DATA_API_KEY", API_KEY)

    if not comp or not date_str:
        return JsonResponse({"error": "Missing parameters"}, status=400)

    next_date, matches = find_next_available_match_date(api_key, comp, date_str)
    return JsonResponse({
        "next_available_date": next_date,
        "match_count": len(matches),
    })


def view_predictions(request):
    competition = request.GET.get("competition")
    date_q = request.GET.get("date")
    predictions = MatchPrediction.objects.all()

    if competition:
        predictions = predictions.filter(competition=competition)

    if date_q:
        predictions = predictions.filter(match_date=date_q)

    return render(request, "predict/view_predictions.html", {
        "predictions": predictions,
        "competition": competition,
        "date": date_q
    })


def view_cache_status(request):
    cache_status = []
    for comp in COMPETITIONS:
        key = f"training_data_{comp}"
        df = cache.get(key)
        if df is not None:
            cache_status.append({
                "competition": comp,
                "cached": True,
                "entries": len(df)
            })
        else:
            cache_status.append({
                "competition": comp,
                "cached": False,
                "entries": 0
            })
    return render(request, "predict/cache_status.html", {"cache_status": cache_status})


def safe_logo_name(team_name):
    return quote(f"{team_name}.png")


def competition_logo(code):
    return resolve_competition_logo(code)


def normalize_display_team_name(name, fallback=None, max_length=14):
    candidate = (name or fallback or "").strip()
    if not candidate:
        return ""

    # Verified English display aliases for teams commonly returned in Arabic.
    # This is presentation-only: stored/source names remain unchanged.
    arabic_team_aliases = {
        "البنك الأهلي": "National Bank of Egypt",
        "الجونة": "El Gouna",
        "طلائع الجيش": "Tala'ea El Gaish",
        "وادي دجلة": "Wadi Degla",
        "الاتحاد السكندري": "Al Ittihad Alexandria",
        "المقاولون العرب": "Arab Contractors",
        "سيراميكا كليوباترا": "Ceramica Cleopatra",
    }
    candidate = arabic_team_aliases.get(candidate, candidate)

    # Do not expose Arabic-script names in UI when no verified alias exists.
    if any(0x0600 <= ord(char) <= 0x06FF for char in candidate):
        candidate = "Team"

    candidate = re.sub(r"\s+", " ", candidate.replace(".", " ")).strip()
    replacements = {
        "United": "Utd",
        "Rovers": "Rov",
        "Wanderers": "Wand",
        "Athletic": "Ath",
        "Atletico": "Atleti",
        "Hotspur": "Spurs",
        "Saint": "St",
        "Sankt": "St",
        "Santa": "Sta",
        "Borussia": "B.",
        "Sporting": "Sport",
        "Deportivo": "Dep.",
        "Internacional": "Inter",
    }
    drop_words = {"FC", "CF", "AC", "SC", "AFC", "CFC", "Club", "de", "da", "del", "the"}
    preserved_tokens = {"PSG", "AEK", "PAOK", "CFR", "HJK", "AIK", "IFK", "BSC", "VfB", "TSG", "PEC"}

    words = []
    for raw_word in candidate.split():
        raw_upper = raw_word.upper()

        # Keep connector words lowercase so long names abbreviate naturally
        # (for example, "Brighton and Hove Albion" -> "B. a. H. Albion").
        if raw_word.lower() == "and":
            words.append("and")
            continue

        if raw_upper in drop_words:
            continue
        if raw_word in preserved_tokens or raw_upper in preserved_tokens:
            words.append(raw_word if raw_word in preserved_tokens else raw_upper)
            continue
        normalized_word = raw_word.capitalize() if raw_word.islower() else raw_word
        words.append(replacements.get(normalized_word, normalized_word))

    compact = " ".join(words) if words else candidate
    if len(compact) <= max_length:
        return compact

    if len(words) >= 2:
        abbreviated = " ".join(
            [f"{word[0]}." for word in words[:-1] if word] + [words[-1]]
        )
        if len(abbreviated) <= max_length:
            return abbreviated

    return compact[: max_length - 1].rstrip() + "…"


def normalize_display_competition_name(name, code=None, max_length=12):
    candidate = (name or code or "").strip()
    if not candidate:
        return "Unknown"

    explicit_names = {
        "PL": "PL",
        "PD": "LL",
        "SA": "SA",
        "BL1": "BL",
        "FL1": "L1",
        "DED": "ERD",
        "PPL": "PPL",
        "ELC": "ELC",
        "CL": "UCL",
        "EC": "EURO",
        "BSA": "BSA",
        "CLI": "LIB",
        "WC": "WC",
    }
    if code in explicit_names:
        return explicit_names[code]

    cleanup_map = {
        "UEFA ": "",
        "FIFA ": "",
        "Champions League": "UCL",
        "Europa League": "UEL",
        "Conference League": "UECL",
        "World Cup": "WC",
        "European Championship": "EURO",
        "Copa Libertadores": "LIB",
        "Premier League": "PL",
        "La Liga": "LL",
        "Bundesliga": "BL",
        "Serie A": "SA",
        "Ligue 1": "L1",
        "Eredivisie": "ERD",
        "Championship": "ELC",
    }
    normalized = re.sub(r"\s+", " ", candidate).strip()
    for source_text, replacement in cleanup_map.items():
        normalized = normalized.replace(source_text, replacement)
    normalized = re.sub(r"\s+", " ", normalized).strip()

    if len(normalized) <= max_length:
        return normalized
    return normalized[: max_length - 1].rstrip() + "…"


def team_initials(name):
    cleaned = re.sub(r"[^A-Za-z0-9 ]+", " ", (name or "").strip())
    tokens = [token for token in cleaned.split() if token]
    if not tokens:
        return "?"
    if len(tokens) == 1:
        return tokens[0][:2].upper()
    return f"{tokens[0][0]}{tokens[1][0]}".upper()


NAME_TO_CODE = {v.lower(): k for k, v in competitions.items()}


def format_task_label(task_path):
    if not task_path:
        return "Unknown Task"
    task_name = task_path.rsplit(".", 1)[-1]
    return re.sub(r"\s+", " ", task_name.replace("_", " ")).strip().title()


def build_match_detail_url(prediction, source=None):
    if not prediction:
        return None
    query = {
        "match_date": prediction.match_date.isoformat(),
        "competition": prediction.competition,
        "home_team": prediction.home_team,
        "away_team": prediction.away_team,
    }
    if source:
        query["from"] = source
    return f"{reverse('match_detail')}?{urlencode(query)}"


def _build_market_rows(prediction, feature_snapshot):
    try:
        odds_obj = prediction.odds
    except MatchOdds.DoesNotExist:
        odds_obj = None

    # A detail-page GET must not train a model. Use the worker-populated
    # in-process/file cache; if unavailable, render the fixture without markets.
    try:
        from django.core.cache import caches
        from .constants import model_cache_key
        from .utils import _MODEL_REGISTRY
        bundle = _MODEL_REGISTRY.get(prediction.competition)
        if bundle is None:
            bundle = caches["model_cache"].get(model_cache_key(prediction.competition))
    except Exception:
        logger.exception(
            "MATCH_DETAIL_MODEL_CACHE_READ_FAILED competition=%s",
            prediction.competition,
        )
        bundle = None
    if not bundle or len(bundle) != 3 or not isinstance(bundle[2], dict):
        logger.info(
            "MATCH_DETAIL_MODEL_UNAVAILABLE competition=%s match=%s",
            prediction.competition, prediction.pk,
        )
        return [], {}
    model_context = bundle[2]
    ranked_markets, feature_snapshot = score_top_pick_markets(prediction, model_context)

    market_rows = []
    for market, confidence in ranked_markets:
        odds_value = None
        market_source = None
        if odds_obj:
            if market == "1":
                odds_value = odds_obj.home_win
                market_source = (odds_obj.market_sources or {}).get("home")
            elif market == "2":
                odds_value = odds_obj.away_win
                market_source = (odds_obj.market_sources or {}).get("away")
            elif market == "X":
                odds_value = odds_obj.draw
                market_source = (odds_obj.market_sources or {}).get("draw")
            elif market == "Over 2.5":
                odds_value = odds_obj.over_2_5
                market_source = (odds_obj.market_sources or {}).get("over25")
            elif market == "Under 2.5":
                odds_value = odds_obj.under_2_5
                market_source = (odds_obj.market_sources or {}).get("under25")
            elif market == "GG":
                odds_value = odds_obj.btts_yes
                market_source = (odds_obj.market_sources or {}).get("btts_yes")
            elif market == "NG":
                odds_value = odds_obj.btts_no
                market_source = (odds_obj.market_sources or {}).get("btts_no")

        implied_probability, edge = market_edge(confidence, odds_value)
        market_rows.append({
            "market": market,
            "confidence": confidence,
            "odds": odds_value,
            "market_source": market_source,
            "implied_probability": implied_probability,
            "edge": edge,
            "reasons": explain_pick_reasons(market, feature_snapshot, prediction),
        })

    return market_rows, feature_snapshot


def _build_match_scorer_angle(prediction, home_name, away_name):
    """Build an optional scorer angle for one fixture without refreshing the whole date."""
    scorers = fetch_competition_scorers(prediction.competition)
    home_aliases = _team_name_aliases(prediction.home_team) | _team_name_aliases(home_name)
    away_aliases = _team_name_aliases(prediction.away_team) | _team_name_aliases(away_name)
    candidates = []
    for scorer in scorers or []:
        team_info = scorer.get("team") or {}
        team_name = team_info.get("name")
        if not team_name:
            continue
        aliases = _team_name_aliases(team_name)
        side = "home" if aliases & home_aliases else "away" if aliases & away_aliases else None
        if not side:
            continue
        player = scorer.get("player") or {}
        goals = int(scorer.get("goals") or 0)
        penalties = int(scorer.get("penalties") or 0)
        assists = int(scorer.get("assists") or 0)
        predicted_goals = (
            prediction.predicted_home_goals if side == "home"
            else prediction.predicted_away_goals
        ) or 0
        candidates.append({
            "name": player.get("name") or "Unknown",
            "team": team_name,
            "goals": goals,
            "assists": assists,
            "penalties": penalties,
            "side": side,
            "score": goals + penalties * 0.35 + assists * 0.1 + max(float(predicted_goals), 0.6) * 1.2,
        })
    candidates.sort(key=lambda item: item["score"], reverse=True)
    if not candidates:
        return None
    return {"top_pick": candidates[0], "alternates": candidates[1:4]}


def build_match_detail_context(prediction, source=None):
    meta_home = get_team_metadata(prediction.home_team, prediction.competition)
    meta_away = get_team_metadata(prediction.away_team, prediction.competition)
    home_name = normalize_display_team_name(meta_home.get("shortName"), fallback=prediction.home_team, max_length=28)
    away_name = normalize_display_team_name(meta_away.get("shortName"), fallback=prediction.away_team, max_length=28)

    try:
        odds_obj = prediction.odds
    except MatchOdds.DoesNotExist:
        odds_obj = None

    # Detail pages must remain available even when a competition's model,
    # feature history, or scorer provider is incomplete.
    try:
        market_rows, feature_snapshot = _build_market_rows(prediction, {})
    except Exception:
        logger.exception(
            "MATCH_DETAIL_MARKET_FEATURES_FAILED competition=%s match=%s",
            prediction.competition, prediction.pk,
        )
        market_rows, feature_snapshot = [], {}

    def safe_goal_rate(value, fallback):
        try:
            parsed = float(value if value is not None else fallback)
        except (TypeError, ValueError, OverflowError):
            parsed = 1.0
        if not math.isfinite(parsed):
            parsed = 1.0
        # Keep malformed/outlier stored rates from crashing Poisson scoreline
        # generation or creating an excessively large score grid on detail GETs.
        return min(max(parsed, 0.15), 8.0)

    rate_h = safe_goal_rate(
        getattr(prediction, "predicted_home_rate", None),
        prediction.predicted_home_goals or 1.0,
    )
    rate_a = safe_goal_rate(
        getattr(prediction, "predicted_away_rate", None),
        prediction.predicted_away_goals or 1.0,
    )
    scorelines = scoreline_predictions(rate_h, rate_a)

    scorer_row = None
    try:
        scorer_row = _build_match_scorer_angle(prediction, home_name, away_name)
    except Exception:
        logger.exception(
            "MATCH_DETAIL_SCORER_ANGLE_FAILED competition=%s match=%s",
            prediction.competition, prediction.pk,
        )

    actual_result = None
    if prediction.actual_home_goals is not None and prediction.actual_away_goals is not None:
        actual_result = f"{prediction.actual_home_goals} - {prediction.actual_away_goals}"

    return {
        "prediction": prediction,
        "source": source,
        "detail_url": build_match_detail_url(prediction, source=source),
        "competition_name": normalize_display_competition_name(
            competitions.get(prediction.competition, prediction.competition),
            code=prediction.competition,
        ),
        "competition_logo": resolve_competition_logo(prediction.competition),
        "home_team": home_name,
        "away_team": away_name,
        "home_logo": meta_home.get("crest"),
        "away_logo": meta_away.get("crest"),
        "match_time": get_cached_kickoff_time(
            prediction.competition,
            prediction.match_date,
            prediction.home_team,
            prediction.away_team,
        ),
        "bookmaker": getattr(odds_obj, "bookmaker", None) if odds_obj else None,
        "predicted_score": f"{prediction.predicted_home_goals} - {prediction.predicted_away_goals}",
        "actual_result": actual_result,
        "market_rows": market_rows[:6],
        "scorelines": scorelines,
        "top_score": scorelines[0] if scorelines else None,
        "scorer_row": scorer_row,
        "feature_snapshot": {
            "form_gap": round(float(feature_snapshot.get("form_gap", 0.0)), 2),
            "elo_gap": round(float(feature_snapshot.get("elo_gap", 0.0)), 1),
            "h2h_total_goals": round(float(feature_snapshot.get("h2h_total_goals", 0.0)), 2),
            "h2h_match_count": int(float(feature_snapshot.get("h2h_match_count", 0.0))),
            "home_matches_seen": int(float(feature_snapshot.get("home_matches_seen", 0.0))),
            "away_matches_seen": int(float(feature_snapshot.get("away_matches_seen", 0.0))),
            "home_recent_scored": round(float(feature_snapshot.get("home_recent_scored", 0.0)), 2),
            "away_recent_scored": round(float(feature_snapshot.get("away_recent_scored", 0.0)), 2),
            "home_recent_conceded": round(float(feature_snapshot.get("home_recent_conceded", 0.0)), 2),
            "away_recent_conceded": round(float(feature_snapshot.get("away_recent_conceded", 0.0)), 2),
            "home_clean_sheet_rate": round(float(feature_snapshot.get("home_clean_sheet_rate", 0.0)) * 100, 1),
            "away_clean_sheet_rate": round(float(feature_snapshot.get("away_clean_sheet_rate", 0.0)) * 100, 1),
            "home_fail_to_score_rate": round(float(feature_snapshot.get("home_fail_to_score_rate", 0.0)) * 100, 1),
            "away_fail_to_score_rate": round(float(feature_snapshot.get("away_fail_to_score_rate", 0.0)) * 100, 1),
        },
    }


def _clear_combo_cache():
    for key in (
        "recent_saved_combo_slips_v2::8",
        "recent_saved_combo_slips_v2::500",
        "combo_slip_tracking_summary_v1",
    ):
        cache.delete(key)


def _build_prediction_lookup(prediction_rows):
    rows_by_date = defaultdict(list)
    for prediction_row in prediction_rows:
        rows_by_date[prediction_row.match_date].append((
            _team_name_aliases(prediction_row.home_team),
            _team_name_aliases(prediction_row.away_team),
            prediction_row,
        ))
    return rows_by_date


def _match_prediction_from_lookup(rows_by_date, match_date, home_team, away_team):
    home_aliases = _team_name_aliases(home_team)
    away_aliases = _team_name_aliases(away_team)
    if not home_aliases or not away_aliases:
        return None

    for row_home_aliases, row_away_aliases, prediction_row in rows_by_date.get(match_date, []):
        if row_home_aliases & home_aliases and row_away_aliases & away_aliases:
            return prediction_row
    return None


def build_top_pick_slip_summary():
    cache_key = "top_pick_slip_summary_v1"
    cached_summary = cache.get(cache_key)
    if cached_summary is not None:
        return cached_summary

    variant_labels = {
        "1": "Sure 1",
        "2": "Sure 2",
        "3": "Running Bet",
        "4": "Mshipi",
        "5": "12",
    }
    grouped_rows = defaultdict(list)
    for row in TopPick.objects.values("variant", "match_date", "actual_tip", "is_correct"):
        grouped_rows[(row["variant"], row["match_date"])].append(row)

    summary = {
        variant: {
            "variant": variant,
            "label": label,
            "won": 0,
            "settled": 0,
            "total": 0,
        }
        for variant, label in variant_labels.items()
    }

    for (variant, _match_date), rows in grouped_rows.items():
        if variant not in summary:
            continue
        summary[variant]["total"] += 1
        if all(row.get("actual_tip") is not None for row in rows):
            summary[variant]["settled"] += 1
            if all(bool(row.get("is_correct")) for row in rows):
                summary[variant]["won"] += 1

    result = [summary[key] for key in ("1", "2", "3", "4")]
    cache.set(cache_key, result, timeout=300)
    return result


def build_won_slip_groups(selected_variant=None):
    cache_key = f"won_slips:groups:v2:{selected_variant or 'all'}"
    cached_groups = cache.get(cache_key)
    if cached_groups is not None:
        return cached_groups

    variant_labels = {
        "1": "Sure 1",
        "2": "Sure 2",
        "3": "Running Bet",
        "4": "Mshipi",
        "5": "12",
    }
    slips = defaultdict(list)
    qs = TopPick.objects.all().order_by("-match_date", "variant", "home_team")
    if selected_variant in variant_labels:
        qs = qs.filter(variant=selected_variant)

    pick_dates = set(qs.values_list("match_date", flat=True))
    prediction_rows = MatchPrediction.objects.filter(match_date__in=pick_dates)
    prediction_rows_by_date = _build_prediction_lookup(prediction_rows)

    for pick in qs:
        matched_prediction = _match_prediction_from_lookup(
            prediction_rows_by_date,
            pick.match_date,
            pick.home_team,
            pick.away_team,
        )
        pick.actual_score = None
        metadata_home_name = matched_prediction.home_team if matched_prediction else pick.home_team
        metadata_away_name = matched_prediction.away_team if matched_prediction else pick.away_team
        meta_home = get_team_metadata(metadata_home_name, matched_prediction.competition if matched_prediction else pick.competition)
        meta_away = get_team_metadata(metadata_away_name, matched_prediction.competition if matched_prediction else pick.competition)
        pick.display_home_team = normalize_display_team_name(
            meta_home.get("shortName"),
            fallback=pick.home_team,
            max_length=24,
        )
        pick.display_away_team = normalize_display_team_name(
            meta_away.get("shortName"),
            fallback=pick.away_team,
            max_length=24,
        )
        pick.home_logo = meta_home.get("crest")
        pick.away_logo = meta_away.get("crest")
        pick.home_initials = team_initials(pick.display_home_team)
        pick.away_initials = team_initials(pick.display_away_team)
        if matched_prediction and matched_prediction.actual_home_goals is not None and matched_prediction.actual_away_goals is not None:
            pick.actual_score = f"{matched_prediction.actual_home_goals} - {matched_prediction.actual_away_goals}"
        slips[(pick.variant, pick.match_date)].append(pick)

    groups = []
    for (variant, match_date), picks in slips.items():
        if not picks:
            continue
        if not all(p.actual_tip is not None for p in picks):
            continue
        if not all(bool(p.is_correct) for p in picks):
            continue

        combined_odds = 1.0
        priced_legs = 0
        for pick in picks:
            if pick.odds:
                combined_odds *= float(pick.odds)
                priced_legs += 1

        groups.append({
            "variant": variant,
            "variant_label": variant_labels.get(variant, variant),
            "match_date": match_date,
            "legs": picks,
            "legs_count": len(picks),
            "priced_legs": priced_legs,
            "combined_odds": round(combined_odds, 2) if priced_legs else None,
        })

    groups = sorted(groups, key=lambda item: (item["match_date"], item["variant"]), reverse=True)
    # Grouping and enriching historical Top Picks is relatively expensive.
    # Cache the completed result briefly so repeat visits and filter changes
    # do not rebuild the entire history on every request.
    cache.set(cache_key, groups, timeout=300)
    return groups


def build_combo_builder_context(size=5, market_filter="", style="safe"):
    today = timezone.localdate()
    size = size if size in {3, 5, 10} else 5
    style = style if style in {"safe", "value"} else "safe"

    predictions = MatchPrediction.objects.select_related("odds").filter(match_date__gte=today).order_by("match_date", "competition", "home_team")
    model_bundles = {}
    candidates = []

    for prediction in predictions:
        competition_code = prediction.competition
        if competition_code not in model_bundles:
            model_bundles[competition_code] = get_or_train_model_bundle(competition_code)
        bundle = model_bundles.get(competition_code)
        model_context = bundle[2] if bundle and len(bundle) == 3 else {}
        ranked_markets, feature_snapshot = score_top_pick_markets(prediction, model_context)
        if not ranked_markets:
            continue

        try:
            odds_obj = prediction.odds
        except MatchOdds.DoesNotExist:
            odds_obj = None

        ranked_slice = ranked_markets[: (4 if style == "value" or market_filter else 2)]
        for rank_index, (market, confidence) in enumerate(ranked_slice):
            if market_filter and market != market_filter:
                continue
            odds_value = _market_odds_value(odds_obj, market)
            implied_probability, edge = market_edge(confidence, odds_value)
            candidates.append({
                "prediction": prediction,
                "market": market,
                "confidence": float(confidence),
                "odds": odds_value,
                "edge": edge if edge is not None else -999.0,
                "rank_index": rank_index,
                "reasons": explain_pick_reasons(market, feature_snapshot, prediction),
            })

    if style == "value":
        candidates.sort(key=lambda item: ((item["edge"] if item["edge"] is not None else -999.0), item["confidence"]), reverse=True)
    else:
        candidates.sort(key=lambda item: (item["confidence"] - (item["rank_index"] * 3), item["prediction"].match_date.toordinal() * -1), reverse=True)

    selected = []
    used_fixtures = set()
    for candidate in candidates:
        fixture_key = (
            candidate["prediction"].match_date,
            candidate["prediction"].home_team,
            candidate["prediction"].away_team,
        )
        if fixture_key in used_fixtures:
            continue
        selected.append(candidate)
        used_fixtures.add(fixture_key)
        if len(selected) >= size:
            break

    combo_rows = []
    combined_odds = 1.0
    priced_legs = 0
    for item in selected:
        prediction = item["prediction"]
        meta_home = get_team_metadata(prediction.home_team, prediction.competition)
        meta_away = get_team_metadata(prediction.away_team, prediction.competition)
        if item["odds"]:
            combined_odds *= float(item["odds"])
            priced_legs += 1
        combo_rows.append({
            "match_date": prediction.match_date,
            "match_time": get_cached_kickoff_time(prediction.competition, prediction.match_date, prediction.home_team, prediction.away_team),
            "competition": normalize_display_competition_name(
                competitions.get(prediction.competition, prediction.competition),
                code=prediction.competition,
            ),
            "home_team": normalize_display_team_name(meta_home.get("shortName"), fallback=prediction.home_team, max_length=24),
            "away_team": normalize_display_team_name(meta_away.get("shortName"), fallback=prediction.away_team, max_length=24),
            "home_logo": meta_home.get("crest"),
            "away_logo": meta_away.get("crest"),
            "tip": item["market"],
            "confidence": item["confidence"],
            "odds": item["odds"],
            "edge": item["edge"] if item["edge"] != -999.0 else None,
            "reasons": item["reasons"],
            "detail_url": build_match_detail_url(prediction, source="combo_builder"),
        })

    summary = None
    if combo_rows:
        summary = {
            "legs": len(combo_rows),
            "priced_legs": priced_legs,
            "combined_odds": round(combined_odds, 2) if priced_legs else None,
            "average_confidence": round(sum(row["confidence"] for row in combo_rows) / len(combo_rows), 1),
            "style": style.title(),
            "market_filter": market_filter or "Mixed Markets",
        }

    return {
        "combo_rows": combo_rows,
        "summary": summary,
        "selected_size": size,
        "selected_market": market_filter,
        "selected_style": style,
        "size_options": [3, 5, 10],
        "market_options": [
            "",
            "1",
            "2",
            "X",
            "GG",
            "NG",
            "Over 2.5",
            "Under 2.5",
            "Any Team Over 1.5",
            "Home Win Either Half",
            "Away Win Either Half",
            "Home Team Over 1.0",
            "Away Team Over 1.0",
        ],
    }


def recent_saved_combo_slips(limit=8):
    cache_key = f"recent_saved_combo_slips_v2::{limit}"
    cached_rows = cache.get(cache_key)
    if cached_rows is not None:
        return cached_rows

    slips = ComboSlip.objects.prefetch_related("legs").all()[:limit]
    combo_dates = sorted({leg.match_date for slip in slips for leg in slip.legs.all()})
    prediction_rows = MatchPrediction.objects.filter(match_date__in=combo_dates)
    prediction_rows_by_date = _build_prediction_lookup(prediction_rows)

    rows = []
    for slip in slips:
        enriched_legs = []
        slip_competitions_to_refresh = set()
        for leg in slip.legs.all():
            matched_prediction = _match_prediction_from_lookup(
                prediction_rows_by_date,
                leg.match_date,
                leg.home_team,
                leg.away_team,
            )

            if matched_prediction and matched_prediction.competition:
                slip_competitions_to_refresh.add((matched_prediction.competition, matched_prediction.match_date))

        for competition_code, refresh_date in sorted(slip_competitions_to_refresh):
            refresh_prediction_statuses(competition_code, refresh_date)

        for leg in slip.legs.all():
            matched_prediction = _match_prediction_from_lookup(
                prediction_rows_by_date,
                leg.match_date,
                leg.home_team,
                leg.away_team,
            )

            leg_state = {
                "record": leg,
                "actual_score": None,
                "actual_tip": None,
                "is_correct": None,
            }
            if matched_prediction and matched_prediction.actual_home_goals is not None and matched_prediction.actual_away_goals is not None:
                home_g = matched_prediction.actual_home_goals
                away_g = matched_prediction.actual_away_goals
                ht_home_g = matched_prediction.actual_ht_home_goals
                ht_away_g = matched_prediction.actual_ht_away_goals
                result_tip = "1" if home_g > away_g else "2" if home_g < away_g else "X"
                gg = home_g >= 1 and away_g >= 1
                over_2_5 = (home_g + away_g) > 2.5
                under_2_5 = not over_2_5
                nogg = not gg
                any_team_over_1_5 = max(home_g, away_g) >= 2
                home_team_over_1_0 = home_g >= 2
                away_team_over_1_0 = away_g >= 2
                home_team_over_1_0_push = home_g == 1
                away_team_over_1_0_push = away_g == 1
                home_second_half = (home_g - ht_home_g) if ht_home_g is not None else None
                away_second_half = (away_g - ht_away_g) if ht_away_g is not None else None
                home_win_either_half = (
                    (ht_home_g is not None and ht_away_g is not None and ht_home_g > ht_away_g)
                    or (
                        home_second_half is not None
                        and away_second_half is not None
                        and home_second_half > away_second_half
                    )
                )
                away_win_either_half = (
                    (ht_home_g is not None and ht_away_g is not None and ht_away_g > ht_home_g)
                    or (
                        home_second_half is not None
                        and away_second_half is not None
                        and away_second_half > home_second_half
                    )
                )

                if leg.tip == "GG" and gg:
                    actual_tip = "GG"
                elif leg.tip == "NG" and nogg:
                    actual_tip = "NG"
                elif leg.tip == "Over 2.5" and over_2_5:
                    actual_tip = "Over 2.5"
                elif leg.tip == "Under 2.5" and under_2_5:
                    actual_tip = "Under 2.5"
                elif leg.tip == "Any Team Over 1.5" and any_team_over_1_5:
                    actual_tip = "Any Team Over 1.5"
                elif leg.tip == "Home Win Either Half" and home_win_either_half:
                    actual_tip = "Home Win Either Half"
                elif leg.tip == "Away Win Either Half" and away_win_either_half:
                    actual_tip = "Away Win Either Half"
                elif leg.tip == "Home Team Over 1.0" and home_team_over_1_0:
                    actual_tip = "Home Team Over 1.0"
                elif leg.tip == "Away Team Over 1.0" and away_team_over_1_0:
                    actual_tip = "Away Team Over 1.0"
                elif leg.tip == "Home Team Over 1.0" and home_team_over_1_0_push:
                    actual_tip = "Refund"
                elif leg.tip == "Away Team Over 1.0" and away_team_over_1_0_push:
                    actual_tip = "Refund"
                else:
                    actual_tip = result_tip

                leg_state["actual_score"] = f"{home_g} - {away_g}"
                leg_state["actual_tip"] = actual_tip
                leg_state["is_correct"] = None if actual_tip == "Refund" else (leg.tip == actual_tip)

            enriched_legs.append(leg_state)

        settled_legs = [leg for leg in enriched_legs if leg["is_correct"] is not None or leg["actual_tip"] == "Refund"]
        has_wrong_leg = any(leg["is_correct"] is False for leg in enriched_legs)
        has_pending_leg = any(
            leg["is_correct"] is None and leg["actual_tip"] != "Refund"
            for leg in enriched_legs
        )
        all_correct = bool(enriched_legs) and all(leg["is_correct"] is True for leg in enriched_legs)
        has_refund_only_gaps = any(leg["actual_tip"] == "Refund" for leg in enriched_legs)

        if all_correct:
            slip_status = "won"
            slip_status_label = "Won Combo"
        elif has_wrong_leg:
            slip_status = "lost"
            slip_status_label = "Lost Combo"
        elif has_pending_leg and not has_wrong_leg:
            slip_status = "active"
            slip_status_label = "Active Combo"
        elif settled_legs and has_refund_only_gaps:
            slip_status = "void"
            slip_status_label = "Refund / Void"
        else:
            slip_status = "pending"
            slip_status_label = "Pending"

        rows.append({
            "id": slip.id,
            "name": slip.name,
            "size": slip.size,
            "market_filter": slip.market_filter or "Mixed Markets",
            "style": slip.get_style_display(),
            "combined_odds": slip.combined_odds,
            "average_confidence": slip.average_confidence,
            "priced_legs": slip.priced_legs,
            "auto_generated": slip.auto_generated,
            "created_at": slip.created_at,
            "slip_status": slip_status,
            "slip_status_label": slip_status_label,
            "legs": enriched_legs,
        })
    cache.set(cache_key, rows, timeout=180)
    return rows


def combo_slip_tracking_summary(all_slips=None):
    if all_slips is None:
        cache_key = "combo_slip_tracking_summary_v1"
        cached_summary = cache.get(cache_key)
        if cached_summary is not None:
            return cached_summary
        all_slips = recent_saved_combo_slips(limit=500)

    summary = {
        "total": len(all_slips),
        "won": sum(1 for slip in all_slips if slip["slip_status"] == "won"),
        "active": sum(1 for slip in all_slips if slip["slip_status"] == "active"),
        "lost": sum(1 for slip in all_slips if slip["slip_status"] == "lost"),
    }
    cache.set("combo_slip_tracking_summary_v1", summary, timeout=180)
    return summary


def generate_all_combo_slips():
    created_count = 0
    existing_count = 0
    skipped_count = 0
    market_options = build_combo_builder_context().get("market_options", [])

    for size in (3, 5, 10):
        for style in ("safe", "value"):
            for market_filter in market_options:
                context = build_combo_builder_context(
                    size=size,
                    market_filter=market_filter,
                    style=style,
                )
                if not context.get("combo_rows") or not context.get("summary"):
                    skipped_count += 1
                    continue

                tracked_slip, created = auto_track_combo_slip(
                    context,
                    size=size,
                    market_filter=market_filter,
                    style=style,
                    return_created=True,
                )
                if tracked_slip is None:
                    skipped_count += 1
                    continue
                if created:
                    created_count += 1
                else:
                    existing_count += 1

    return {
        "created": created_count,
        "existing": existing_count,
        "skipped": skipped_count,
    }


def build_combo_history_payload(status_filter="all"):
    valid_statuses = {"all", "won", "active", "lost", "void", "pending"}
    if status_filter not in valid_statuses:
        status_filter = "all"

    saved_slips = recent_saved_combo_slips(limit=500)
    tracking_summary = combo_slip_tracking_summary(saved_slips)
    if status_filter != "all":
        saved_slips = [slip for slip in saved_slips if slip["slip_status"] == status_filter]

    return {
        "saved_slips": saved_slips,
        "combo_tracking_summary": tracking_summary,
        "status_filter": status_filter,
        "status_options": [
            {"key": "all", "label": "All"},
            {"key": "won", "label": "Won"},
            {"key": "active", "label": "Active"},
            {"key": "lost", "label": "Lost"},
            {"key": "void", "label": "Refund / Void"},
            {"key": "pending", "label": "Pending"},
        ],
    }


@require_GET
def combo_history_view(request):
    context = build_combo_history_payload(request.GET.get("status", "all"))
    selected_code = request.GET.get("competition", "PL")
    context["league_table"] = get_league_table(selected_code)
    context["competitions"] = competitions
    context["selected_competition"] = selected_code
    return render(request, "predict/combo_history.html", context)


def build_combo_signature(combo_rows, size, market_filter, style):
    signature_payload = {
        "size": size,
        "market_filter": market_filter or "",
        "style": style,
        "legs": [
            {
                "match_date": str(row["match_date"]),
                "competition": row["competition"],
                "home_team": row["home_team"],
                "away_team": row["away_team"],
                "tip": row["tip"],
                "confidence": round(float(row["confidence"]), 4),
                "odds": round(float(row["odds"]), 4) if row.get("odds") is not None else None,
            }
            for row in combo_rows
        ],
    }
    return hashlib.sha256(
        json.dumps(signature_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def auto_track_combo_slip(context, size, market_filter="", style="safe", return_created=False):
    combo_rows = context.get("combo_rows") or []
    summary = context.get("summary")
    if not combo_rows or not summary:
        return (None, False) if return_created else None

    signature = build_combo_signature(combo_rows, size=size, market_filter=market_filter, style=style)
    market_label = market_filter or "Mixed Markets"
    slip, created = ComboSlip.objects.get_or_create(
        signature=signature,
        defaults={
            "name": f"Auto {style.title()} {summary['legs']}-Leg {market_label}",
            "size": summary["legs"],
            "market_filter": market_filter,
            "style": style,
            "combined_odds": summary.get("combined_odds"),
            "average_confidence": summary.get("average_confidence") or 0,
            "priced_legs": summary.get("priced_legs") or 0,
            "auto_generated": True,
        },
    )

    if created:
        ComboSlipLeg.objects.bulk_create([
            ComboSlipLeg(
                slip=slip,
                match_date=row["match_date"],
                competition=row["competition"],
                home_team=row["home_team"],
                away_team=row["away_team"],
                tip=row["tip"],
                confidence=row["confidence"],
                odds=row.get("odds"),
            )
            for row in combo_rows
        ])
        _clear_combo_cache()
    else:
        changed = False
        if slip.combined_odds != summary.get("combined_odds"):
            slip.combined_odds = summary.get("combined_odds")
            changed = True
        if slip.average_confidence != (summary.get("average_confidence") or 0):
            slip.average_confidence = summary.get("average_confidence") or 0
            changed = True
        if slip.priced_legs != (summary.get("priced_legs") or 0):
            slip.priced_legs = summary.get("priced_legs") or 0
            changed = True
        if changed:
            slip.save(update_fields=["combined_odds", "average_confidence", "priced_legs"])
            _clear_combo_cache()

    if return_created:
        return slip, created
    return slip


def predictions_view(request):
    today = timezone.localdate()
    prediction_window_end = today + timedelta(days=6)
    # Historical snapshots remain browsable; only future selection is bounded.
    all_predictions = MatchPrediction.objects.all()

    # Include competitions represented in historical and upcoming snapshots.
    stored_competitions = set(
        all_predictions.values_list("competition", flat=True).distinct()
    )
    available_codes = {
        code for code, name in competitions.items()
        if code in stored_competitions or name in stored_competitions
    }
    rank_map = {code: rank for rank, code in enumerate(COMPETITION_DISPLAY_ORDER)}
    ranked_codes = sorted(
        available_codes,
        key=lambda code: (
            rank_map.get(code, len(rank_map)),
            competitions.get(code, code).casefold(),
        ),
    )
    competition_options = [
        {"code": code, "name": competitions[code]}
        for code in ranked_codes
    ]

    requested_competition = (request.GET.get("competition") or "").strip()
    selected_code = (
        requested_competition
        if requested_competition in competitions
        else NAME_TO_CODE.get(requested_competition.lower(), "")
    )
    if selected_code not in available_codes:
        selected_code = ""

    selected_competition_values = (
        (selected_code, competitions.get(selected_code, selected_code))
        if selected_code else ()
    )
    date_queryset = all_predictions
    if selected_code:
        date_queryset = date_queryset.filter(competition__in=selected_competition_values)

    available_dates = list(
        date_queryset.order_by("match_date")
        .values_list("match_date", flat=True)
        .distinct()
    )
    requested_match_date = request.GET.get("match_date")
    selected_day = None
    if requested_match_date:
        try:
            requested_day = date.fromisoformat(requested_match_date)
        except (TypeError, ValueError):
            requested_day = None
        if requested_day and requested_day <= prediction_window_end:
            selected_day = requested_day

    if selected_day is None:
        if today in available_dates:
            selected_day = today
        else:
            upcoming_dates = [day for day in available_dates if day > today]
            if upcoming_dates:
                selected_day = upcoming_dates[0]
            elif available_dates:
                selected_day = available_dates[-1]
            else:
                selected_day = today

    predictions = all_predictions.filter(match_date=selected_day).select_related("odds").order_by("pk")
    if selected_code:
        predictions = predictions.filter(competition__in=selected_competition_values)

    # Collapse rows by the fixture identity actually presented to users.
    # Providers may store different aliases for the same club; metadata can
    # resolve those aliases to identical short display names even when the
    # raw database team strings differ.
    display_data = []
    seen_fixture_keys = set()
    for prediction in predictions:
        meta_home = get_team_metadata(prediction.home_team, prediction.competition)
        meta_away = get_team_metadata(prediction.away_team, prediction.competition)
        home_display_name = normalize_display_team_name(
            meta_home.get("shortName"), fallback=prediction.home_team,
        )
        away_display_name = normalize_display_team_name(
            meta_away.get("shortName"), fallback=prediction.away_team,
        )

        comp_code = (
            prediction.competition
            if prediction.competition in competitions
            else NAME_TO_CODE.get(prediction.competition.lower().strip(), "default")
        )
        # The same real-world fixture can be imported under different
        # competition labels by separate providers. Competition is therefore
        # deliberately excluded from the display identity on a single selected
        # match date; otherwise alias-resolved duplicates survive this pass.
        fixture_key = (
            prediction.match_date,
            normalize_team_lookup_key(home_display_name),
            normalize_team_lookup_key(away_display_name),
        )
        if fixture_key in seen_fixture_keys:
            continue
        seen_fixture_keys.add(fixture_key)

        competition_name = competitions.get(comp_code, prediction.competition)
        competition_logo_path = resolve_competition_logo(comp_code)

        actual_result = "-:-"
        actual_winner = None
        if prediction.status == "FINISHED" and prediction.actual_home_goals is not None:
            actual_result = f"{prediction.actual_home_goals} - {prediction.actual_away_goals}"
            if prediction.actual_home_goals > prediction.actual_away_goals:
                actual_winner = "1"
            elif prediction.actual_home_goals < prediction.actual_away_goals:
                actual_winner = "2"
            else:
                actual_winner = "X"

        if (prediction.predicted_home_goals or 0) > (prediction.predicted_away_goals or 0):
            winner = "1"
        elif (prediction.predicted_home_goals or 0) < (prediction.predicted_away_goals or 0):
            winner = "2"
        else:
            winner = "X"

        odds = resolve_prediction_odds(prediction)
        if winner == "1":
            display_odds = getattr(odds, "home_win", None) if odds else getattr(prediction, "odds_home", None)
        elif winner == "2":
            display_odds = getattr(odds, "away_win", None) if odds else getattr(prediction, "odds_away", None)
        else:
            display_odds = getattr(odds, "draw", None) if odds else getattr(prediction, "odds_draw", None)

        display_data.append({
            "home_team": home_display_name,
            "away_team": away_display_name,
            "home_form": get_team_recent_form(prediction.home_team, comp_code),
            "away_form": get_team_recent_form(prediction.away_team, comp_code),
            "predicted_home_goals": prediction.predicted_home_goals,
            "predicted_away_goals": prediction.predicted_away_goals,
            "match_date": prediction.match_date.strftime("%Y-%m-%d"),
            "match_time": get_cached_kickoff_time(
                comp_code, prediction.match_date, prediction.home_team, prediction.away_team,
            ),
            "competition": normalize_display_competition_name(
                competition_name, code=comp_code,
            ),
            "competition_name": competition_name,
            "competition_code": comp_code,
            "competition_rank": rank_map.get(comp_code, len(rank_map)),
            "status": prediction.status,
            "actual_home_goals": prediction.actual_home_goals,
            "actual_away_goals": prediction.actual_away_goals,
            "actual_result": actual_result,
            "home_logo": meta_home.get("crest") or static("logos/default.png"),
            "away_logo": meta_away.get("crest") or static("logos/default.png"),
            "competition_logo": competition_logo_path,
            "winner": winner,
            "actual_winner": actual_winner if prediction.status == "FINISHED" else None,
            "odds_home": getattr(prediction, "odds_home", None),
            "odds_draw": getattr(prediction, "odds_draw", None),
            "odds_away": getattr(prediction, "odds_away", None),
            "odds_gg": getattr(prediction, "odds_gg", None),
            "odds_over_25": getattr(prediction, "odds_over_25", None),
            "odds": odds,
            "display_odds": display_odds,
            "detail_url": build_match_detail_url(prediction, source="predictions"),
        })

    display_data.sort(
        key=lambda row: (
            row["competition_rank"],
            row["match_time"] or "99:99",
            row["home_team"].casefold(),
        )
    )

    # The sidebar still needs one table when "All leagues" is selected.
    sidebar_competition = selected_code or (ranked_codes[0] if ranked_codes else "PL")
    league_table = get_league_table(sidebar_competition)
    for row in league_table:
        team_name = row["team"]["name"]
        meta = get_team_metadata(team_name, sidebar_competition)
        row["team"]["shortName"] = normalize_display_team_name(
            meta.get("shortName"), fallback=team_name,
        )
        row["team"]["crest"] = (
            meta.get("crest")
            or country_flag_url(sidebar_competition)
            or static("logos/default.png")
        )

    # Top picks are read from storage only. No inference or candidate building
    # is allowed in a normal page request.
    top_predictions = {}
    stored_picks = TopPick.objects.filter(
        variant="1",
        match_date__gte=today,
        match_date__lte=prediction_window_end,
    ).order_by("-confidence", "match_date")[:10]
    for pick in stored_picks:
        day_key = pick.match_date.isoformat()
        top_predictions.setdefault(day_key, []).append({
            "home_team": pick.home_team,
            "away_team": pick.away_team,
            "tip": pick.tip,
            "confidence": f"{pick.confidence:.0f}",
            "match_date": day_key,
            "odds": pick.odds,
        })

    # Build complete league sections before pagination. Django's template
    # regroup only groups adjacent rows and cannot repair split league sections.
    grouped_by_competition = {}
    for row in display_data:
        group = grouped_by_competition.setdefault(row["competition_code"], {
            "competition_code": row["competition_code"],
            "competition_name": row["competition_name"],
            "competition_logo": row["competition_logo"],
            "matches": [],
        })
        group["matches"].append(row)
    league_groups = sorted(
        grouped_by_competition.values(),
        key=lambda group: (
            rank_map.get(group["competition_code"], len(rank_map)),
            group["competition_name"].casefold(),
        ),
    )
    paginator = Paginator(league_groups, 3)
    paginated_groups = paginator.get_page(request.GET.get("page"))
    paginated_predictions = [
        match for group in paginated_groups for match in group["matches"]
    ]
    return render(request, "predict/predictions_view.html", {
        "predictions": paginated_predictions,
        "league_groups": paginated_groups,
        "league_table": league_table,
        "competitions": competitions,
        "competition_options": competition_options,
        "selected_competition": selected_code,
        "selected_date": selected_day.isoformat(),
        "today_date": today.isoformat(),
        "prediction_window_end": prediction_window_end.isoformat(),
        "page_obj": paginated_groups,
        "top_predictions": top_predictions,
    })


def _resolve_prediction_date(match_date_str):
    if match_date_str:
        return match_date_str, MatchPrediction.objects.filter(match_date=match_date_str)

    today = timezone.localdate()
    available_dates = list(
        MatchPrediction.objects.filter(match_date__gte=today)
        .order_by("match_date")
        .values_list("match_date", flat=True)
        .distinct()
    )
    selected_default_date = today if today in available_dates else (available_dates[0] if available_dates else None)
    if not selected_default_date:
        return None, MatchPrediction.objects.none()
    return selected_default_date.isoformat(), MatchPrediction.objects.filter(match_date=selected_default_date)


def build_correct_score_rows(match_date_str=None):
    selected_date, predictions = _resolve_prediction_date(match_date_str)
    predictions = predictions.order_by("match_date", "competition", "home_team")
    rows = []

    def _raw_goal_expectations(prediction):
        """
        Use the expected-goal rates saved with the original prediction.
        Never re-run model inference just because the correct-score page loads.
        Older rows without rates fall back to their stored integer score.
        """
        home_rate = prediction.predicted_home_rate
        away_rate = prediction.predicted_away_rate
        if home_rate is not None and away_rate is not None:
            return float(home_rate), float(away_rate)
        return (
            float(prediction.predicted_home_goals or 0),
            float(prediction.predicted_away_goals or 0),
        )

    for prediction in predictions:
        raw_home, raw_away = _raw_goal_expectations(prediction)

        top_scores = scoreline_predictions(raw_home, raw_away)
        if not top_scores:
            continue

        meta_home = get_team_metadata(prediction.home_team, prediction.competition)
        meta_away = get_team_metadata(prediction.away_team, prediction.competition)

        is_finished = prediction.status == "FINISHED"
        actual_home = prediction.actual_home_goals
        actual_away = prediction.actual_away_goals
        actual_score_str = f"{actual_home}-{actual_away}" if (is_finished and actual_home is not None and actual_away is not None) else None
        top_score_str = top_scores[0]["score"] if top_scores else None
        top_correct = actual_score_str is not None and top_score_str == actual_score_str
        any_correct = actual_score_str is not None and any(s["score"] == actual_score_str for s in top_scores)

        rows.append({
            "match_date": prediction.match_date.strftime("%Y-%m-%d"),
            "match_time": get_cached_kickoff_time(
                prediction.competition,
                prediction.match_date,
                prediction.home_team,
                prediction.away_team,
            ),
            "competition": normalize_display_competition_name(
                competitions.get(prediction.competition, prediction.competition),
                code=prediction.competition,
            ),
            "competition_logo": resolve_competition_logo(prediction.competition),
            "home_team": normalize_display_team_name(meta_home.get("shortName"), fallback=prediction.home_team),
            "away_team": normalize_display_team_name(meta_away.get("shortName"), fallback=prediction.away_team),
            "home_logo": meta_home.get("crest"),
            "away_logo": meta_away.get("crest"),
            "top_score": top_scores[0],
            "other_scores": top_scores[1:],
            "detail_url": build_match_detail_url(prediction, source="correct_score"),
            "is_finished": is_finished,
            "actual_score": actual_score_str,
            "top_correct": top_correct,
            "any_correct": any_correct,
        })

    finished_rows = [r for r in rows if r["is_finished"] and r["actual_score"] is not None]
    stats = {
        "finished": len(finished_rows),
        "top_correct": sum(1 for r in finished_rows if r["top_correct"]),
        "any_correct": sum(1 for r in finished_rows if r["any_correct"]),
    }
    stats["top_accuracy"] = round(stats["top_correct"] / stats["finished"] * 100, 1) if stats["finished"] else None
    stats["any_accuracy"] = round(stats["any_correct"] / stats["finished"] * 100, 1) if stats["finished"] else None

    return selected_date, rows, stats


def build_anytime_scorer_rows(match_date_str=None):
    selected_date, predictions = _resolve_prediction_date(match_date_str)
    predictions = predictions.order_by("match_date", "competition", "home_team")
    scorer_cache = {}
    rows = []

    refresh_pairs = list(predictions.values_list("competition", "match_date").distinct())
    for competition_code, refresh_date in refresh_pairs:
        if competition_code and refresh_date:
            refresh_prediction_statuses(competition_code, refresh_date)

    predictions = predictions.select_related("odds")

    def scorer_candidates_for_team(team_name, competition_code):
        if competition_code not in scorer_cache:
            scorer_cache[competition_code] = fetch_competition_scorers(competition_code)
        team_aliases = _team_name_aliases(team_name)
        candidates = []
        for scorer in scorer_cache.get(competition_code, []):
            team_info = scorer.get("team", {}) or {}
            scorer_team_name = team_info.get("name")
            if not scorer_team_name:
                continue
            if not (_team_name_aliases(scorer_team_name) & team_aliases):
                continue
            player_info = scorer.get("player", {}) or {}
            candidates.append({
                "name": player_info.get("name") or "Unknown",
                "team": scorer_team_name,
                "goals": scorer.get("goals") or 0,
                "assists": scorer.get("assists") or 0,
                "penalties": scorer.get("penalties") or 0,
            })
        return sorted(candidates, key=lambda item: (item["goals"], item["penalties"], item["assists"]), reverse=True)

    for prediction in predictions:
        competition_code = prediction.competition
        home_candidates = scorer_candidates_for_team(prediction.home_team, competition_code)
        away_candidates = scorer_candidates_for_team(prediction.away_team, competition_code)
        if not home_candidates and not away_candidates:
            continue

        home_weight = max(float(prediction.predicted_home_goals or 0), 0.6)
        away_weight = max(float(prediction.predicted_away_goals or 0), 0.6)

        ranked_candidates = []
        for candidate in home_candidates[:3]:
            ranked_candidates.append({
                **candidate,
                "side": "home",
                "score": (candidate["goals"] * 1.0) + (candidate["penalties"] * 0.35) + (candidate["assists"] * 0.1) + (home_weight * 1.2),
            })
        for candidate in away_candidates[:3]:
            ranked_candidates.append({
                **candidate,
                "side": "away",
                "score": (candidate["goals"] * 1.0) + (candidate["penalties"] * 0.35) + (candidate["assists"] * 0.1) + (away_weight * 1.2),
            })

        ranked_candidates.sort(key=lambda item: item["score"], reverse=True)
        top_candidate = ranked_candidates[0]
        alternates = ranked_candidates[1:4]

        actual_scorers = None
        if prediction.status == "FINISHED":
            actual_scorers = get_actual_scorer_names(
                competition_code,
                prediction.match_date,
                prediction.home_team,
                prediction.away_team,
            )
            if actual_scorers is not None:
                top_candidate["did_score"] = _normalize_player_name(top_candidate["name"]) in actual_scorers
                for alternate in alternates:
                    alternate["did_score"] = _normalize_player_name(alternate["name"]) in actual_scorers

        meta_home = get_team_metadata(prediction.home_team, competition_code)
        meta_away = get_team_metadata(prediction.away_team, competition_code)
        rows.append({
            "match_date": prediction.match_date.strftime("%Y-%m-%d"),
            "match_time": get_cached_kickoff_time(
                competition_code,
                prediction.match_date,
                prediction.home_team,
                prediction.away_team,
            ),
            "competition": normalize_display_competition_name(
                competitions.get(competition_code, competition_code),
                code=competition_code,
            ),
            "competition_logo": resolve_competition_logo(competition_code) if competition_code in competitions else None,
            "home_team": normalize_display_team_name(meta_home.get("shortName"), fallback=prediction.home_team),
            "away_team": normalize_display_team_name(meta_away.get("shortName"), fallback=prediction.away_team),
            "home_logo": meta_home.get("crest"),
            "away_logo": meta_away.get("crest"),
            "predicted_score": f"{prediction.predicted_home_goals} - {prediction.predicted_away_goals}",
            "status": prediction.status,
            "actual_score": (
                f"{prediction.actual_home_goals} - {prediction.actual_away_goals}"
                if prediction.actual_home_goals is not None and prediction.actual_away_goals is not None
                else None
            ),
            "top_pick": top_candidate,
            "alternates": alternates,
            "detail_url": build_match_detail_url(prediction, source="anytime_scorer"),
        })

    return selected_date, rows


def correct_score_view(request):
    match_date, rows, score_stats = build_correct_score_rows(request.GET.get("match_date"))
    selected_date = match_date or timezone.localdate().isoformat()
    selected_code = request.GET.get("competition", "PL")
    league_table = get_league_table(selected_code)

    return render(request, "predict/correct_score.html", {
        "predictions": rows,
        "score_stats": score_stats,
        "selected_date": selected_date,
        "league_table": league_table,
        "competitions": competitions,
        "selected_competition": selected_code,
    })


def anytime_scorer_view(request):
    match_date, rows = build_anytime_scorer_rows(request.GET.get("match_date"))
    selected_date = match_date or timezone.localdate().isoformat()
    selected_code = request.GET.get("competition", "PL")
    league_table = get_league_table(selected_code)

    return render(request, "predict/anytime_scorer.html", {
        "predictions": rows,
        "selected_date": selected_date,
        "is_live": bool(rows),
        "league_table": league_table,
        "competitions": competitions,
        "selected_competition": selected_code,
    })


def match_detail_view(request):
    match_date = request.GET.get("match_date")
    competition = request.GET.get("competition")
    home_team = request.GET.get("home_team")
    away_team = request.GET.get("away_team")
    source = request.GET.get("from") or "predictions"

    matching_predictions = MatchPrediction.objects.filter(
        match_date=match_date,
        competition=competition,
        home_team=home_team,
        away_team=away_team,
    ).order_by("-pk")
    prediction = matching_predictions.first()
    if prediction is None:
        raise Http404("Match prediction not found")

    # Some historical imports can contain duplicate fixture rows when the
    # provider did not supply a stable match_id. Select the newest row instead
    # of allowing MultipleObjectsReturned to produce an HTTP 500.
    if matching_predictions.count() > 1:
        logger.warning(
            "MATCH_DETAIL_DUPLICATE_FIXTURE_ROWS competition=%s date=%s home=%s away=%s selected_pk=%s",
            competition, match_date, home_team, away_team, prediction.pk,
        )

    context = build_match_detail_context(prediction, source=source)
    return render(request, "predict/match_detail.html", context)


# AJAX league table view (unchanged)
def ajax_league_table(request):
    comp = request.GET.get("competition", "PL")
    table = get_league_table(comp)
    for row in table:
        team = row.get("team", {})
        name = team.get("name", "")
        meta = get_team_metadata(name, comp, provider_crest=team.get("crest"))
        team["shortName"] = meta.get("shortName") or team.get("shortName") or name
        team["crest"] = meta.get("crest") or team.get("crest") or static("logos/default.png")
    html = render_to_string("partials/league_table.html", {"league_table": table})
    return JsonResponse({"html": html})


def team_logos_preview(request):
    """Show logo metadata for one selected competition to keep requests lightweight."""
    selected_code = request.GET.get("league", "").strip().upper()
    if selected_code not in competitions:
        selected_code = next(iter(competitions), "")

    preview_data = []
    comp_name = competitions.get(selected_code)
    if selected_code and comp_name:
        teams_by_key = {}
        try:
            standings = get_league_table(selected_code) or []
        except Exception:
            logger.exception("TEAM_LOGO_PREVIEW_STANDINGS_FAILED competition=%s", selected_code)
            standings = []

        # Standings can be empty for competitions whose provider has no table feed.
        # Add persisted fixture participants so teams remain visible in this page.
        team_sources = []
        for row in standings:
            team_obj = row.get("team") or {}
            name = team_obj.get("name") or team_obj.get("shortName")
            if name:
                team_sources.append((name, team_obj.get("shortName"), team_obj.get("crest") or ""))

        fixture_names = set(
            MatchPrediction.objects.filter(competition=selected_code).values_list("home_team", flat=True)
        )
        fixture_names.update(
            MatchPrediction.objects.filter(competition=selected_code).values_list("away_team", flat=True)
        )
        known_names = {_normalize_team_lookup_value(item[0]) for item in team_sources}
        for fixture_name in fixture_names:
            if fixture_name and _normalize_team_lookup_value(fixture_name) not in known_names:
                team_sources.append((fixture_name, fixture_name, ""))

        for name, provider_short_name, provider_crest in team_sources:
            normalized = _normalize_team_lookup_value(name)
            meta = get_team_metadata(name, selected_code, provider_crest=provider_crest) or {}
            crest = meta.get("crest") or provider_crest or country_flag_url(selected_code) or static("logos/default.png")
            teams_by_key[normalized] = {
                "name": name,
                "short": meta.get("shortName") or provider_short_name or name,
                "crest": crest,
                "logo_source": meta.get("logo_source") or ("provider" if provider_crest else "catalogue/fallback"),
                "provider_crest": provider_crest,
                "flag_crest": country_flag_url(selected_code) or "",
            }

        preview_data.append({
            "competition": comp_name,
            "competition_code": selected_code,
            "logo": resolve_competition_logo(selected_code),
            "teams": sorted(teams_by_key.values(), key=lambda team: team["name"].casefold()),
        })

    return render(request, "predict/team_logos_preview.html", {
        "preview_data": preview_data,
        "competitions": competitions,
        "selected_competition": selected_code,
    })


def match_team_logo(team_name, competition_code=None, provider_crest=None):
    metadata = get_team_metadata(
        team_name, competition_code, provider_crest=provider_crest
    ) or {}
    return metadata.get("crest") or country_flag_url(competition_code) or static("logos/default.png")


def flatten_competitions(comp_dict):
    return {code: name for region in comp_dict.values() for code, name in region.items()}


def league_table_view(request, competition_code):
    table = get_league_table(competition_code)
    for team in table:
        team_obj = team["team"]
        team_name = team_obj["name"]
        team_obj["logo"] = match_team_logo(
            team_name, competition_code, provider_crest=team_obj.get("crest")
        )

    competition_name = flatten_competitions(COMPETITIONS).get(competition_code, competition_code)

    return render(request, "predict/league_table.html", {
        "table": table,
        "competition_code": competition_code,
        "competition_name": competition_name,
        "competitions_grouped": COMPETITIONS,  # For dropdown with regions
        "competition_logo": resolve_competition_logo(competition_code)
    })


@login_required
@require_POST
def refresh_league_table_cache(request):
    comp = request.POST.get("competition")
    if comp not in COMPETITIONS:
        return JsonResponse({"success": False, "message": "Invalid competition."}, status=400)

    get_league_table(comp)
    return JsonResponse({"success": True, "message": f"Refreshed {comp}"})


def actual_results_view(request):
    form = ActualResultForm(request.GET or None)
    results = []

    if form.is_valid():
        comp = form.cleaned_data['competition']
        match_date_str = form.cleaned_data['match_date'].strftime('%Y-%m-%d')

        results = fetch_actual_results(comp, match_date_str)
        updated_count = 0

        for result in results:
            home = result["home_team"]
            away = result["away_team"]

            prediction = MatchPrediction.objects.filter(
                competition=comp,
                home_team=home,
                away_team=away,
                match_date=form.cleaned_data['match_date']
            ).first()

            if prediction:
                prediction.actual_home_goals = result["actual_home_goals"]
                prediction.actual_away_goals = result["actual_away_goals"]
                prediction.actual_result = result["actual_result"]
                prediction.actual_score = f"{result['actual_home_goals']} - {result['actual_away_goals']}"
                prediction.status = "FINISHED"
                prediction.save()
                updated_count += 1

        if updated_count:
            messages.success(request, f"{updated_count} match result(s) updated successfully.")
        else:
            messages.warning(request, "No matching predictions found to update.")

    return render(request, "predict/actual_results.html", {
        "form": form,
        "results": results,
    })


def refresh_top_picks(request):
    for variant in ("1", "2", "3", "4", "5", "6", "7"):
        limit = 20 if variant == "4" else (12 if variant in {"5", "6", "7"} else 10)
        top_predictions = get_top_predictions_for_variant(limit=limit, variant=variant)
        store_top_pick_for_date(top_predictions, variant=variant)
    return redirect("top-picks_view")


def export_top_picks(request, format):
    match_date_str = request.GET.get("match_date")
    variant = request.GET.get("variant", "1")
    variant = variant if variant in {"1", "2", "3", "4", "5", "6", "7"} else "1"

    if variant in {"3", "4", "5", "6", "7"} and not match_date_str:
        match_date = timezone.localdate()
    else:
        try:
            try:
                match_date = datetime.strptime(match_date_str, "%Y-%m-%d").date()
            except ValueError:
                match_date = datetime.strptime(match_date_str, "%B %d, %Y").date()
        except Exception as e:
            return HttpResponseBadRequest(f"Invalid date format: {e}")

    if variant == "3":
        picks = list(
            TopPick.objects.filter(variant=variant, match_date__gte=timezone.localdate())
            .order_by("-confidence", "match_date")[:10]
        )
    elif variant == "4":
        picks = list(
            TopPick.objects.filter(variant=variant, match_date__gte=timezone.localdate())
            .order_by("-confidence", "match_date")[:20]
        )
    elif variant in {"5", "6", "7"}:
        picks = list(TopPick.objects.filter(variant=variant, match_date=timezone.localdate()).order_by("-confidence")[:12])
    else:
        picks = list(TopPick.objects.filter(match_date=match_date, variant=variant))

    if format == "csv":
        response = HttpResponse(content_type="text/csv")
        response["Content-Disposition"] = f'attachment; filename="top_picks_{match_date}.csv"'
        writer = csv.writer(response)
        writer.writerow(["Match Date", "Home", "Away", "Tip", "Confidence", "Odds", "Actual Tip", "Correct?"])
        for p in picks:
            writer.writerow([p.match_date, p.home_team, p.away_team, p.tip, p.confidence, getattr(p, "odds", ""), p.actual_tip, p.is_correct])
        return response

    elif format == "pdf":
        response = HttpResponse(content_type="application/pdf")
        response["Content-Disposition"] = f'attachment; filename="top_picks_{match_date}.pdf"'
        import io
        from reportlab.lib import colors
        from reportlab.lib.pagesizes import A4, landscape
        from reportlab.lib.styles import getSampleStyleSheet
        from reportlab.lib.units import mm
        from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

        def competition_logo_path(competition_code):
            if not competition_code:
                return None
            return resolve_competition_logo(competition_code)

        def load_team_logo(logo_source):
            if not logo_source:
                return None
            if logo_source.startswith("/static/"):
                local_path = os.path.join(settings.BASE_DIR, logo_source.lstrip("/"))
                if os.path.exists(local_path):
                    return local_path
                return None
            if logo_source.startswith("http://") or logo_source.startswith("https://"):
                try:
                    image_response = requests.get(logo_source, timeout=5)
                    image_response.raise_for_status()
                    return io.BytesIO(image_response.content)
                except requests.RequestException:
                    return None
            if os.path.exists(logo_source):
                return logo_source
            return None

        def logo_cell(source, width=8 * mm, height=8 * mm):
            resolved = load_team_logo(source)
            if not resolved:
                return ""
            image = Image(resolved, width=width, height=height)
            image.hAlign = "CENTER"
            return image

        prediction_rows = MatchPrediction.objects.filter(
            match_date__in=sorted({pick.match_date for pick in picks})
        ).select_related("odds")
        prediction_rows_by_date = defaultdict(list)
        for prediction_row in prediction_rows:
            prediction_rows_by_date[prediction_row.match_date].append(prediction_row)

        resolved_predictions = {}
        for pick in picks:
            matched_prediction = None
            pick_home_aliases = _team_name_aliases(pick.home_team)
            pick_away_aliases = _team_name_aliases(pick.away_team)
            for prediction_row in prediction_rows_by_date.get(pick.match_date, []):
                if (
                    _team_name_aliases(prediction_row.home_team) & pick_home_aliases
                    and _team_name_aliases(prediction_row.away_team) & pick_away_aliases
                ):
                    matched_prediction = prediction_row
                    break
            resolved_predictions[(pick.match_date, pick.home_team, pick.away_team)] = matched_prediction

        styles = getSampleStyleSheet()
        title_style = styles["Heading2"]
        cell_style = styles["BodyText"]
        cell_style.fontName = "Helvetica"
        cell_style.fontSize = 9
        cell_style.leading = 11

        story = [
            Paragraph(f"Top Picks - {match_date}", title_style),
            Spacer(1, 6 * mm),
        ]

        table_data = [[
            Paragraph("<b>Date</b>", cell_style),
            Paragraph("<b>Comp</b>", cell_style),
            "",
            Paragraph("<b>Home</b>", cell_style),
            "",
            Paragraph("<b>Away</b>", cell_style),
            "",
            Paragraph("<b>Tip</b>", cell_style),
            Paragraph("<b>Odds</b>", cell_style),
        ]]

        for pick in picks:
            matched_prediction = resolved_predictions.get((pick.match_date, pick.home_team, pick.away_team))
            competition_code = matched_prediction.competition if matched_prediction else None
            metadata_home_name = matched_prediction.home_team if matched_prediction else pick.home_team
            metadata_away_name = matched_prediction.away_team if matched_prediction else pick.away_team
            home_meta = get_team_metadata(metadata_home_name, competition_code)
            away_meta = get_team_metadata(metadata_away_name, competition_code)
            home_name = normalize_display_team_name(
                home_meta.get("shortName"),
                fallback=pick.home_team,
                max_length=28,
            )
            away_name = normalize_display_team_name(
                away_meta.get("shortName"),
                fallback=pick.away_team,
                max_length=28,
            )
            kickoff_time = get_cached_kickoff_time(
                competition_code,
                pick.match_date,
                metadata_home_name,
                metadata_away_name,
            )
            date_text = pick.match_date.strftime("%Y-%m-%d")
            if kickoff_time:
                date_text = f"{date_text}<br/>{kickoff_time}"

            table_data.append([
                Paragraph(date_text, cell_style),
                logo_cell(competition_logo_path(competition_code)),
                Paragraph(normalize_display_competition_name(competitions.get(competition_code, competition_code), code=competition_code), cell_style),
                logo_cell(home_meta.get("crest")),
                Paragraph(home_name, cell_style),
                logo_cell(away_meta.get("crest")),
                Paragraph(away_name, cell_style),
                Paragraph(f"<b>{pick.tip}</b>", cell_style),
                Paragraph("-" if pick.odds is None else f"{pick.odds:.2f}", cell_style),
            ])

        table = Table(
            table_data,
            colWidths=[28 * mm, 12 * mm, 18 * mm, 12 * mm, 36 * mm, 12 * mm, 36 * mm, 24 * mm, 20 * mm],
            repeatRows=1,
        )
        table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#EAF0FF")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#1E3A8A")),
            ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#D6DCE8")),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("ALIGN", (1, 0), (1, -1), "CENTER"),
            ("ALIGN", (3, 0), (3, -1), "CENTER"),
            ("ALIGN", (5, 0), (5, -1), "CENTER"),
            ("ALIGN", (7, 0), (7, -1), "CENTER"),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
            ("LEFTPADDING", (0, 0), (-1, -1), 6),
            ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ]))
        story.append(table)

        doc = SimpleDocTemplate(
            response,
            pagesize=landscape(A4),
            leftMargin=12 * mm,
            rightMargin=12 * mm,
            topMargin=12 * mm,
            bottomMargin=12 * mm,
        )
        doc.build(story)
        return response

    else:
        return HttpResponse("Invalid format", status=400)


def export_correct_score(request, format):
    match_date, rows, _ = build_correct_score_rows(request.GET.get("match_date"))
    match_date = match_date or timezone.localdate().isoformat()

    if format == "csv":
        response = HttpResponse(content_type="text/csv")
        response["Content-Disposition"] = f'attachment; filename="correct_score_{match_date}.csv"'
        writer = csv.writer(response)
        writer.writerow(["Match Date", "Time", "Competition", "Home", "Away", "Best Score", "Best Probability", "Alternates"])
        for row in rows:
            alternates = ", ".join(f"{item['score']} ({item['percent']}%)" for item in row.get("other_scores", []))
            writer.writerow([
                row["match_date"],
                row.get("match_time", ""),
                row["competition"],
                row["home_team"],
                row["away_team"],
                row["top_score"]["score"],
                row["top_score"]["percent"],
                alternates,
            ])
        return response

    if format == "pdf":
        response = HttpResponse(content_type="application/pdf")
        response["Content-Disposition"] = f'attachment; filename="correct_score_{match_date}.pdf"'
        import io
        from reportlab.lib import colors
        from reportlab.lib.pagesizes import A4, landscape
        from reportlab.lib.styles import getSampleStyleSheet
        from reportlab.lib.units import mm
        from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

        buffer = io.BytesIO()
        doc = SimpleDocTemplate(buffer, pagesize=landscape(A4), leftMargin=12 * mm, rightMargin=12 * mm, topMargin=12 * mm, bottomMargin=12 * mm)
        styles = getSampleStyleSheet()
        story = [Paragraph(f"Correct Score - {match_date}", styles["Heading2"]), Spacer(1, 6 * mm)]
        table_data = [["Date", "Time", "Comp", "Fixture", "Best Score", "Alternates"]]
        for row in rows:
            alternates = ", ".join(f"{item['score']} ({item['percent']}%)" for item in row.get("other_scores", []))
            table_data.append([
                row["match_date"],
                row.get("match_time", ""),
                row["competition"],
                f"{row['home_team']} vs {row['away_team']}",
                f"{row['top_score']['score']} ({row['top_score']['percent']}%)",
                alternates,
            ])
        table = Table(table_data, repeatRows=1, colWidths=[24 * mm, 18 * mm, 20 * mm, 60 * mm, 30 * mm, 90 * mm])
        table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#EAF0FF")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#1E3A8A")),
            ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#D6DCE8")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
            ("FONTSIZE", (0, 0), (-1, -1), 8),
            ("LEFTPADDING", (0, 0), (-1, -1), 6),
            ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ]))
        story.append(table)
        doc.build(story)
        response.write(buffer.getvalue())
        return response

    return HttpResponse("Invalid format", status=400)


def export_anytime_scorer(request, format):
    match_date, rows = build_anytime_scorer_rows(request.GET.get("match_date"))
    match_date = match_date or timezone.localdate().isoformat()

    if format == "csv":
        response = HttpResponse(content_type="text/csv")
        response["Content-Disposition"] = f'attachment; filename="anytime_scorer_{match_date}.csv"'
        writer = csv.writer(response)
        writer.writerow(["Match Date", "Time", "Competition", "Home", "Away", "Projected Score", "Top Pick", "Alternates"])
        for row in rows:
            alternates = ", ".join(player["name"] for player in row.get("alternates", []))
            writer.writerow([
                row["match_date"],
                row.get("match_time", ""),
                row["competition"],
                row["home_team"],
                row["away_team"],
                row["predicted_score"],
                row["top_pick"]["name"],
                alternates,
            ])
        return response

    if format == "pdf":
        response = HttpResponse(content_type="application/pdf")
        response["Content-Disposition"] = f'attachment; filename="anytime_scorer_{match_date}.pdf"'
        import io
        from reportlab.lib import colors
        from reportlab.lib.pagesizes import A4, landscape
        from reportlab.lib.styles import getSampleStyleSheet
        from reportlab.lib.units import mm
        from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

        buffer = io.BytesIO()
        doc = SimpleDocTemplate(buffer, pagesize=landscape(A4), leftMargin=12 * mm, rightMargin=12 * mm, topMargin=12 * mm, bottomMargin=12 * mm)
        styles = getSampleStyleSheet()
        story = [Paragraph(f"Anytime Scorer - {match_date}", styles["Heading2"]), Spacer(1, 6 * mm)]
        table_data = [["Date", "Time", "Comp", "Fixture", "Projected Score", "Top Pick", "Alternates"]]
        for row in rows:
            alternates = ", ".join(player["name"] for player in row.get("alternates", []))
            table_data.append([
                row["match_date"],
                row.get("match_time", ""),
                row["competition"],
                f"{row['home_team']} vs {row['away_team']}",
                row["predicted_score"],
                row["top_pick"]["name"],
                alternates,
            ])
        table = Table(table_data, repeatRows=1, colWidths=[24 * mm, 18 * mm, 20 * mm, 58 * mm, 24 * mm, 40 * mm, 70 * mm])
        table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#EAF0FF")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#1E3A8A")),
            ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#D6DCE8")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
            ("FONTSIZE", (0, 0), (-1, -1), 8),
            ("LEFTPADDING", (0, 0), (-1, -1), 6),
            ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ]))
        story.append(table)
        doc.build(story)
        response.write(buffer.getvalue())
        return response

    return HttpResponse("Invalid format", status=400)


def export_market_picks(request, format):
    priced_only = request.GET.get("priced") == "1"
    selected_group, selected_market, selected_scope, selected_sort, selected_limit, _total_count, _market_groups, _market_options, _market_scopes, _market_sort_options, rows, _category_summary = build_market_pick_rows(
        request.GET.get("group"),
        request.GET.get("market"),
        request.GET.get("scope"),
        request.GET.get("sort"),
        request.GET.get("limit"),
        priced_only,
    )
    priced_suffix = "priced_" if priced_only else ""
    safe_market = f"{selected_scope}_{selected_sort}_{priced_suffix}{selected_limit}_{selected_market}".lower().replace(" ", "_").replace(".", "").replace("/", "_")

    if format == "csv":
        response = HttpResponse(content_type="text/csv")
        response["Content-Disposition"] = f'attachment; filename="market_picks_{safe_market}.csv"'
        writer = csv.writer(response)
        writer.writerow(["Match Date", "Time", "Competition", "Home", "Away", "Market", "Confidence", "Odds", "Edge", "FT", "Result"])
        for row in rows:
            if row["actual_tip"] == "Refund":
                result_state = "Refund"
            elif row["is_correct"] is True:
                result_state = "Won"
            elif row["is_correct"] is False:
                result_state = "Lost"
            else:
                result_state = "Pending"
            writer.writerow([
                row["match_date"],
                row.get("match_time", ""),
                row["competition"],
                row["home_team"],
                row["away_team"],
                row["tip"],
                round(float(row["confidence"]), 1),
                "" if row["odds"] is None else row["odds"],
                "" if row["edge"] is None else round(float(row["edge"]), 1),
                row.get("actual_score") or "",
                result_state,
            ])
        return response

    if format == "pdf":
        response = HttpResponse(content_type="application/pdf")
        response["Content-Disposition"] = f'attachment; filename="market_picks_{safe_market}.pdf"'
        import io
        from reportlab.lib import colors
        from reportlab.lib.pagesizes import A4, landscape
        from reportlab.lib.styles import getSampleStyleSheet
        from reportlab.lib.units import mm
        from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

        buffer = io.BytesIO()
        doc = SimpleDocTemplate(buffer, pagesize=landscape(A4), leftMargin=12 * mm, rightMargin=12 * mm, topMargin=12 * mm, bottomMargin=12 * mm)
        styles = getSampleStyleSheet()
        story = [
            Paragraph(
                f"Market Picks - {selected_market} ({selected_group.title()} / {selected_scope.title()} / {selected_sort.title()} / "
                f"{'Priced Only / ' if priced_only else ''}{selected_limit.upper()})",
                styles["Heading2"],
            ),
            Spacer(1, 6 * mm),
        ]
        table_data = [["Date", "Time", "Comp", "Fixture", "Market", "Conf", "Odds", "FT", "Result"]]
        for row in rows:
            if row["actual_tip"] == "Refund":
                result_state = "Refund"
            elif row["is_correct"] is True:
                result_state = "Won"
            elif row["is_correct"] is False:
                result_state = "Lost"
            else:
                result_state = "Pending"
            table_data.append([
                str(row["match_date"]),
                row.get("match_time", ""),
                row["competition"],
                f"{row['home_team']} vs {row['away_team']}",
                row["tip"],
                f"{float(row['confidence']):.1f}%",
                "-" if row["odds"] is None else f"{float(row['odds']):.2f}",
                row.get("actual_score") or "-",
                result_state,
            ])
        table = Table(table_data, repeatRows=1, colWidths=[24 * mm, 18 * mm, 22 * mm, 62 * mm, 32 * mm, 18 * mm, 18 * mm, 18 * mm, 20 * mm])
        table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#EAF0FF")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#1E3A8A")),
            ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#D6DCE8")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
            ("FONTSIZE", (0, 0), (-1, -1), 8),
            ("LEFTPADDING", (0, 0), (-1, -1), 6),
            ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ]))
        story.append(table)
        doc.build(story)
        response.write(buffer.getvalue())
        return response

    return HttpResponse("Invalid format", status=400)


def export_combo_history(request, format):
    context = build_combo_history_payload(request.GET.get("status", "all"))
    saved_slips = context["saved_slips"]
    status_filter = context["status_filter"]

    if format == "csv":
        response = HttpResponse(content_type="text/csv")
        response["Content-Disposition"] = f'attachment; filename="combo_history_{status_filter}.csv"'
        writer = csv.writer(response)
        writer.writerow(["Name", "Status", "Style", "Legs", "Market", "Avg Confidence", "Priced Legs", "Combined Odds", "Saved At"])
        for slip in saved_slips:
            writer.writerow([
                slip["name"],
                slip["slip_status_label"],
                slip["style"],
                slip["size"],
                slip["market_filter"],
                round(float(slip["average_confidence"] or 0), 1),
                slip["priced_legs"],
                "" if slip["combined_odds"] is None else slip["combined_odds"],
                slip["created_at"].strftime("%Y-%m-%d %H:%M"),
            ])
        return response

    if format == "pdf":
        response = HttpResponse(content_type="application/pdf")
        response["Content-Disposition"] = f'attachment; filename="combo_history_{status_filter}.pdf"'
        import io
        from reportlab.lib import colors
        from reportlab.lib.pagesizes import A4, landscape
        from reportlab.lib.styles import getSampleStyleSheet
        from reportlab.lib.units import mm
        from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

        buffer = io.BytesIO()
        doc = SimpleDocTemplate(buffer, pagesize=landscape(A4), leftMargin=12 * mm, rightMargin=12 * mm, topMargin=12 * mm, bottomMargin=12 * mm)
        styles = getSampleStyleSheet()
        story = [Paragraph(f"Combo History - {status_filter.title()}", styles["Heading2"]), Spacer(1, 6 * mm)]
        table_data = [["Name", "Status", "Style", "Legs", "Market", "Avg Conf", "Priced", "Odds", "Saved"]]
        for slip in saved_slips:
            table_data.append([
                slip["name"],
                slip["slip_status_label"],
                slip["style"],
                str(slip["size"]),
                slip["market_filter"],
                f"{float(slip['average_confidence'] or 0):.1f}%",
                str(slip["priced_legs"]),
                "-" if slip["combined_odds"] is None else f"{float(slip['combined_odds']):.2f}",
                slip["created_at"].strftime("%Y-%m-%d %H:%M"),
            ])
        table = Table(table_data, repeatRows=1, colWidths=[52 * mm, 26 * mm, 20 * mm, 14 * mm, 36 * mm, 20 * mm, 18 * mm, 18 * mm, 30 * mm])
        table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#EAF0FF")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#1E3A8A")),
            ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#D6DCE8")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
            ("FONTSIZE", (0, 0), (-1, -1), 8),
            ("LEFTPADDING", (0, 0), (-1, -1), 6),
            ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ]))
        story.append(table)
        doc.build(story)
        response.write(buffer.getvalue())
        return response

    return HttpResponse("Invalid format", status=400)


def backfill_viewids():
    matches = MatchPrediction.objects.all()
    for match in matches:
        if not getattr(match, "match_id", None):
            composite_id = f"{match.home_team}-{match.away_team}-{match.match_date}"
            # try to save to field name available (match.match_id or match.matchid)
            if hasattr(match, "match_id"):
                match.match_id = composite_id
            elif hasattr(match, "matchid"):
                match.matchid = composite_id
            match.save()
    logger.info("Backfilling complete.")



from django.views.decorators.http import require_GET
from django.http import JsonResponse
from .models import MatchPrediction, TopPick

@require_GET
def api_predictions(request):
    """Delegates to v1 mobile API — no duplicate data pipeline."""
    from .api_views import api_predictions_v1
    if hasattr(request, "_request"):
        request = request._request
    return api_predictions_v1(request)


@require_GET
def api_top_picks(request):
    """Delegates to v1 mobile API — no duplicate data pipeline."""
    from .api_views import api_top_picks_v1
    if hasattr(request, "_request"):
        request = request._request
    return api_top_picks_v1(request)


def league_table_api(request, competition_code):
    """Returns raw standings table — thin wrapper over shared get_league_table."""
    from predict.utils import get_league_table
    return JsonResponse({"table": get_league_table(competition_code)})
