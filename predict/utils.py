# predict/utils.py


import os
import re
import time
import math
import logging
from collections import defaultdict
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd
import requests
from django.core.cache import cache
from django.utils import timezone
from .team_names import canonical_team_key
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import LabelEncoder

from .constants import (
    API_TOKEN,
    APIFOOTBALL_API_KEY,
    FOOTBALL_TEAM_LOGO_ALIASES,
    BASE_URL,
    COMPETITIONS,
    MODEL_CACHE_TIMEOUT,
    ODDS_API_KEY,
    TRAINING_CACHE_TIMEOUT,
    OPEN_MATCHDAY_TRAINING_CACHE_TIMEOUT,
    OPENFOOTBALL_TRAINING_CACHE_TIMEOUT,
    get_team_metadata,
    model_cache_key,
    training_data_cache_key,
)

HEADERS = {"X-Auth-Token": API_TOKEN}
ODDS_PROVIDER = os.getenv("ODDS_PROVIDER", "the-odds-api")
logger = logging.getLogger(__name__)

_EXCLUDED_TOP_PICK_MARKETS = {"Under 2.5", "NG"}


def scoreline_predictions(predicted_home_goals, predicted_away_goals, max_goals=None, top_n=5):
    home_rate = max(float(predicted_home_goals or 0), 0.15)
    away_rate = max(float(predicted_away_goals or 0), 0.15)
    if max_goals is None:
        max_goals = max(5, int(math.ceil(max(home_rate, away_rate) + 3)))

    def poisson_pmf(goals, lam):
        return float(np.exp(-lam) * (lam ** goals) / math.factorial(goals))

    def score_adjustment(home_goals, away_goals):
        # Dixon-Coles low-score correction: football goals are not fully
        # independent at 0/1 goals. A conservative rho avoids overfitting a
        # fixed league-specific parameter while correcting the most common
        # low-score cells. The joint grid is normalized below.
        rho = -0.08
        if home_goals == 0 and away_goals == 0:
            return max(0.05, 1.0 - (home_rate * away_rate * rho))
        if home_goals == 0 and away_goals == 1:
            return max(0.05, 1.0 + (home_rate * rho))
        if home_goals == 1 and away_goals == 0:
            return max(0.05, 1.0 + (away_rate * rho))
        if home_goals == 1 and away_goals == 1:
            return max(0.05, 1.0 - rho)
        return 1.0

    candidates = []
    for home_goals in range(max_goals + 1):
        for away_goals in range(max_goals + 1):
            probability = poisson_pmf(home_goals, home_rate) * poisson_pmf(away_goals, away_rate)
            probability *= score_adjustment(home_goals, away_goals)
            candidates.append({
                "score": f"{home_goals}-{away_goals}",
                "home_goals": home_goals,
                "away_goals": away_goals,
                "probability": probability,
            })

    total_probability = sum(item["probability"] for item in candidates) or 1.0
    for item in candidates:
        item["probability"] = item["probability"] / total_probability

    top_candidates = sorted(candidates, key=lambda item: item["probability"], reverse=True)[:top_n]
    top_probability_total = sum(item["probability"] for item in top_candidates) or 1.0

    return [
        {
            **item,
            "percent": round(item["probability"] * 100, 1),
            "top_share_percent": round((item["probability"] / top_probability_total) * 100, 1),
        }
        for item in top_candidates
    ]


def _clip_score(value, lower=0.0, upper=100.0):
    return float(np.clip(value, lower, upper))


def _market_odds_value(odds_obj, market):
    if not odds_obj:
        return None
    market_map = {
        "1": getattr(odds_obj, "home_win", None),
        "X": getattr(odds_obj, "draw", None),
        "2": getattr(odds_obj, "away_win", None),
        "GG": getattr(odds_obj, "btts_yes", None),
        "NG": getattr(odds_obj, "btts_no", None),
        "Over 2.5": getattr(odds_obj, "over_2_5", None),
        "Under 2.5": getattr(odds_obj, "under_2_5", None),
    }
    return market_map.get(market)


def score_top_pick_markets(match_prediction, model_context):
    total_goals = float((match_prediction.predicted_home_goals or 0) + (match_prediction.predicted_away_goals or 0))
    goal_margin = float((match_prediction.predicted_home_goals or 0) - (match_prediction.predicted_away_goals or 0))
    features = build_fixture_features(
        match_prediction.home_team,
        match_prediction.away_team,
        model_context,
    ).iloc[0]

    elo_home_prob = float(features.get("elo_home_win_prob", 0.5))
    form_gap = float(features.get("form_gap", 0.0))
    goal_balance_gap = float(features.get("goal_balance_gap", 0.0))
    h2h_goal_diff = float(features.get("h2h_goal_diff", 0.0))
    h2h_total_goals = float(features.get("h2h_total_goals", 2.4))
    h2h_btts_rate = float(features.get("h2h_btts_rate", 0.5))
    h2h_over25_rate = float(features.get("h2h_over25_rate", 0.5))
    home_recent_scored = float(features.get("home_recent_scored", 1.2))
    away_recent_scored = float(features.get("away_recent_scored", 1.0))
    home_recent_conceded = float(features.get("home_recent_conceded", 1.0))
    away_recent_conceded = float(features.get("away_recent_conceded", 1.0))
    home_clean_sheet_rate = float(features.get("home_clean_sheet_rate", 0.25))
    away_clean_sheet_rate = float(features.get("away_clean_sheet_rate", 0.25))
    home_fail_to_score_rate = float(features.get("home_fail_to_score_rate", 0.2))
    away_fail_to_score_rate = float(features.get("away_fail_to_score_rate", 0.2))
    rest_gap = float(features.get("rest_gap", 0.0))
    h2h_match_count = float(features.get("h2h_match_count", 0.0))

    goal_environment = (
        0.45 * total_goals
        + 0.30 * h2h_total_goals
        + 0.15 * (home_recent_scored + away_recent_scored)
        + 0.10 * (away_recent_conceded + home_recent_conceded)
    )
    goal_suppression = (
        0.45 * (home_clean_sheet_rate + away_clean_sheet_rate)
        + 0.35 * (home_fail_to_score_rate + away_fail_to_score_rate)
        + 0.20 * max(0.0, 2.4 - h2h_total_goals)
    )
    both_score_signal = (
        0.30 * min(home_recent_scored, away_recent_scored)
        + 0.18 * (2.0 - home_clean_sheet_rate - away_clean_sheet_rate)
        + 0.18 * (2.0 - home_fail_to_score_rate - away_fail_to_score_rate)
        + 0.12 * min(total_goals, 3.5)
        + 0.08 * min(h2h_total_goals, 3.5)
        + 0.14 * (h2h_btts_rate * 2.0 - 1.0)  # 0.5→0, 0.8→+0.084, 1.0→+0.14
    )
    stronger_team_attack = max(
        (match_prediction.predicted_home_goals or 0),
        (match_prediction.predicted_away_goals or 0),
    )
    home_attack_push = (
        0.55 * (match_prediction.predicted_home_goals or 0)
        + 0.20 * home_recent_scored
        + 0.15 * away_recent_conceded
        + 0.10 * max(0.0, elo_home_prob - 0.5) * 2
    )
    away_attack_push = (
        0.55 * (match_prediction.predicted_away_goals or 0)
        + 0.20 * away_recent_scored
        + 0.15 * home_recent_conceded
        + 0.10 * max(0.0, (1.0 - elo_home_prob) - 0.5) * 2
    )

    markets = {
        "1": _clip_score(
            26
            + 18 * max(0.0, goal_margin)
            + 18 * max(0.0, elo_home_prob - 0.5) * 2
            + 4 * max(0.0, form_gap)
            + 3 * max(0.0, goal_balance_gap)
            + 1.5 * max(0.0, h2h_goal_diff)
            + 0.8 * max(0.0, rest_gap)
            + (10 if goal_margin >= 1.5 else 0)
        ),
        "2": _clip_score(
            26
            + 18 * max(0.0, -goal_margin)
            + 18 * max(0.0, (1.0 - elo_home_prob) - 0.5) * 2
            + 4 * max(0.0, -form_gap)
            + 3 * max(0.0, -goal_balance_gap)
            + 1.5 * max(0.0, -h2h_goal_diff)
            + 0.8 * max(0.0, -rest_gap)
            + (10 if goal_margin <= -1.5 else 0)
        ),
        "X": _clip_score(
            24
            + 18 * max(0.0, 0.75 - abs(goal_margin))
            + 10 * max(0.0, 0.12 - abs(elo_home_prob - 0.5))
            + 6 * max(0.0, 0.8 - abs(form_gap))
            + 4 * max(0.0, 0.8 - abs(goal_balance_gap))
            + 4 * max(0.0, 0.8 - abs(total_goals - 2.2))
        ),
        "Over 2.5": _clip_score(
            28
            + 20 * max(0.0, goal_environment - 2.15)
            + 12 * max(0.0, both_score_signal - 1.35)
            - 10 * goal_suppression
            + 12 * (h2h_over25_rate - 0.5) * 2.0  # 0.5→0, 0.8→+7.2, 1.0→+12
            + (14 if total_goals >= 3.0 else 0)
        ),
        "Under 2.5": _clip_score(
            # Keep the under-market score on the same scale as result markets.
            # The previous additive bonuses double-counted low projected goals,
            # low goal environment, and suppression, pushing routine 1-0 games
            # close to 100% and drowning out a strongly supported match winner.
            28
            + 8 * max(0.0, 2.75 - goal_environment)
            + 8 * goal_suppression
            + 6 * max(0.0, 0.9 - abs(goal_margin))
            + (8 if total_goals <= 2.0 else 0)
        ),
        "GG": _clip_score(
            26
            + 18 * max(0.0, both_score_signal - 1.2)
            + 10 * max(0.0, goal_environment - 2.3)
            - 10 * (home_clean_sheet_rate + away_clean_sheet_rate)
            + (10 if (match_prediction.predicted_home_goals or 0) >= 1 and (match_prediction.predicted_away_goals or 0) >= 1 else 0)
        ),
        "NG": _clip_score(
            26
            + 14 * goal_suppression
            + 10 * max(0.0, 2.5 - goal_environment)
            + 10 * max(0.0, 1.0 - both_score_signal)
            + (10 if (match_prediction.predicted_home_goals or 0) == 0 or (match_prediction.predicted_away_goals or 0) == 0 else 0)
        ),
        "Any Team Over 1.5": _clip_score(
            28
            + 18 * max(0.0, stronger_team_attack - 1.35)
            + 10 * max(0.0, goal_environment - 2.25)
            + 8 * max(0.0, max(home_recent_scored, away_recent_scored) - 1.3)
            + (14 if stronger_team_attack >= 2 else 0)
        ),
        "Home Win Either Half": _clip_score(
            26
            + 16 * max(0.0, goal_margin)
            + 14 * max(0.0, elo_home_prob - 0.5) * 2
            + 8 * max(0.0, home_recent_scored - 1.2)
            + 6 * max(0.0, away_recent_conceded - 1.0)
            + (12 if (match_prediction.predicted_home_goals or 0) >= 2 else 0)
        ),
        "Away Win Either Half": _clip_score(
            26
            + 16 * max(0.0, -goal_margin)
            + 14 * max(0.0, (1.0 - elo_home_prob) - 0.5) * 2
            + 8 * max(0.0, away_recent_scored - 1.1)
            + 6 * max(0.0, home_recent_conceded - 1.0)
            + (12 if (match_prediction.predicted_away_goals or 0) >= 2 else 0)
        ),
        "Home Team Over 1.0": _clip_score(
            26
            + 20 * max(0.0, home_attack_push - 1.2)
            + 8 * max(0.0, goal_environment - 2.1)
            + (16 if (match_prediction.predicted_home_goals or 0) >= 2 else 0)
            + (6 if (match_prediction.predicted_home_goals or 0) == 1 else 0)
        ),
        "Away Team Over 1.0": _clip_score(
            26
            + 20 * max(0.0, away_attack_push - 1.15)
            + 8 * max(0.0, goal_environment - 2.1)
            + (16 if (match_prediction.predicted_away_goals or 0) >= 2 else 0)
            + (6 if (match_prediction.predicted_away_goals or 0) == 1 else 0)
        ),
    }

    if h2h_match_count < 2:
        markets["1"] = _clip_score(markets["1"] - 2)
        markets["2"] = _clip_score(markets["2"] - 2)
        markets["X"] = _clip_score(markets["X"] - 1)

    preferred_order = {
        "1": 4,
        "2": 4,
        "Over 2.5": 3,
        "Under 2.5": 3,
        "GG": 2,
        "NG": 2,
        "Any Team Over 1.5": 2,
        "Home Win Either Half": 2,
        "Away Win Either Half": 2,
        "Home Team Over 1.0": 2,
        "Away Team Over 1.0": 2,
        "X": 1,
    }
    ranked = sorted(markets.items(), key=lambda item: (item[1], preferred_order.get(item[0], 0)), reverse=True)
    return ranked, dict(features)


# competition -> (model_context the scores were computed with, {fixture: result}).
# Holding the context itself (not its id) means a retrained model, loaded as a
# new object, always starts a fresh memo.
_MARKET_SCORE_MEMO = {}
_MARKET_SCORE_MEMO_MAX = 5000


def score_top_pick_markets_cached(match_prediction, model_context, competition_code):
    """score_top_pick_markets, reused across requests while the model is unchanged.

    Building the feature frame costs a few milliseconds per fixture, and the
    Markets page scores every upcoming fixture on each render.
    """
    memo_context, scores = _MARKET_SCORE_MEMO.get(competition_code, (None, None))
    same_model = memo_context is model_context or (
        # Without a trained model every call passes a fresh empty dict.
        not memo_context and not model_context and scores is not None
    )
    if scores is None or not same_model:
        scores = {}
        _MARKET_SCORE_MEMO[competition_code] = (model_context, scores)
    key = (
        match_prediction.home_team, match_prediction.away_team,
        match_prediction.predicted_home_goals, match_prediction.predicted_away_goals,
    )
    result = scores.get(key)
    if result is None:
        if len(scores) >= _MARKET_SCORE_MEMO_MAX:
            scores.clear()
        result = score_top_pick_markets(match_prediction, model_context)
        scores[key] = result
    ranked, features = result
    return list(ranked), dict(features)


def implied_probability_from_odds(odds_value):
    try:
        odds_value = float(odds_value)
    except (TypeError, ValueError):
        return None
    if odds_value <= 1:
        return None
    return 100.0 / odds_value


def market_edge(confidence, odds_value):
    implied = implied_probability_from_odds(odds_value)
    try:
        confidence = float(confidence)
    except (TypeError, ValueError):
        return implied, None
    if implied is None:
        return None, None
    return implied, confidence - implied


def explain_pick_reasons(market, features, match_prediction):
    features = features or {}
    reasons = []
    total_goals = float((match_prediction.predicted_home_goals or 0) + (match_prediction.predicted_away_goals or 0))
    goal_margin = float((match_prediction.predicted_home_goals or 0) - (match_prediction.predicted_away_goals or 0))
    elo_gap = float(features.get("elo_gap", 0.0))
    form_gap = float(features.get("form_gap", 0.0))
    h2h_total_goals = float(features.get("h2h_total_goals", 2.4))
    home_clean_sheet_rate = float(features.get("home_clean_sheet_rate", 0.25))
    away_clean_sheet_rate = float(features.get("away_clean_sheet_rate", 0.25))
    home_fail_to_score_rate = float(features.get("home_fail_to_score_rate", 0.2))
    away_fail_to_score_rate = float(features.get("away_fail_to_score_rate", 0.2))

    if market == "1":
        if goal_margin >= 1:
            reasons.append(f"Projected margin {match_prediction.predicted_home_goals}-{match_prediction.predicted_away_goals}")
        if form_gap > 0.4:
            reasons.append("Home side in better recent form")
        if elo_gap > 40:
            reasons.append("Strong Elo advantage at home")
    elif market == "2":
        if goal_margin <= -1:
            reasons.append(f"Projected margin {match_prediction.predicted_home_goals}-{match_prediction.predicted_away_goals}")
        if form_gap < -0.4:
            reasons.append("Away side in better recent form")
        if elo_gap < -40:
            reasons.append("Away team has clear Elo edge")
    elif market == "X":
        if abs(goal_margin) <= 0.5:
            reasons.append("Projected as a very even match")
        if abs(form_gap) <= 0.4:
            reasons.append("Recent form is closely balanced")
        if abs(elo_gap) <= 35:
            reasons.append("Elo gap is minimal")
    elif market == "Over 2.5":
        if total_goals >= 3:
            reasons.append(f"Projected total goals {total_goals:.0f}")
        if h2h_total_goals >= 2.8:
            reasons.append("Head-to-head trend is goal-friendly")
        if home_fail_to_score_rate < 0.25 and away_fail_to_score_rate < 0.25:
            reasons.append("Both teams usually find a goal")
    elif market == "Under 2.5":
        if total_goals <= 2:
            reasons.append(f"Projected total goals {total_goals:.0f}")
        if home_clean_sheet_rate + away_clean_sheet_rate >= 0.65:
            reasons.append("Strong clean-sheet profile")
        if home_fail_to_score_rate + away_fail_to_score_rate >= 0.45:
            reasons.append("One side often fails to score")
    elif market == "GG":
        if (match_prediction.predicted_home_goals or 0) >= 1 and (match_prediction.predicted_away_goals or 0) >= 1:
            reasons.append("Both teams projected to score")
        if home_fail_to_score_rate < 0.25 and away_fail_to_score_rate < 0.25:
            reasons.append("Low fail-to-score rates")
        if h2h_total_goals >= 2.7:
            reasons.append("H2H trend supports goals")
    elif market == "NG":
        if (match_prediction.predicted_home_goals or 0) == 0 or (match_prediction.predicted_away_goals or 0) == 0:
            reasons.append("One side projected to blank")
        if home_clean_sheet_rate + away_clean_sheet_rate >= 0.55:
            reasons.append("Clean-sheet rates are elevated")
        if home_fail_to_score_rate + away_fail_to_score_rate >= 0.45:
            reasons.append("Fail-to-score trend is meaningful")
    elif market == "Any Team Over 1.5":
        if max((match_prediction.predicted_home_goals or 0), (match_prediction.predicted_away_goals or 0)) >= 2:
            reasons.append("One team is projected for 2+ goals")
        if max(
            float(features.get("home_recent_scored", 0)),
            float(features.get("away_recent_scored", 0)),
        ) >= 1.6:
            reasons.append("At least one attack is in strong scoring form")
        if total_goals >= 3:
            reasons.append("Overall goal projection is healthy")
    elif market == "Home Win Either Half":
        if goal_margin >= 1:
            reasons.append("Home side projected to control the match")
        if elo_gap > 40:
            reasons.append("Home team has a clear strength edge")
        if float(features.get("home_recent_scored", 0)) >= 1.5:
            reasons.append("Home attack is producing consistently")
    elif market == "Away Win Either Half":
        if goal_margin <= -1:
            reasons.append("Away side projected to take key spells")
        if elo_gap < -40:
            reasons.append("Away team has a clear strength edge")
        if float(features.get("away_recent_scored", 0)) >= 1.4:
            reasons.append("Away attack is producing consistently")
    elif market == "Home Team Over 1.0":
        if (match_prediction.predicted_home_goals or 0) >= 2:
            reasons.append("Home team projected for 2+ goals")
        elif (match_prediction.predicted_home_goals or 0) == 1:
            reasons.append("One home goal still protects with a refund")
        if float(features.get("away_recent_conceded", 0)) >= 1.2:
            reasons.append("Away defence has been conceding regularly")
    elif market == "Away Team Over 1.0":
        if (match_prediction.predicted_away_goals or 0) >= 2:
            reasons.append("Away team projected for 2+ goals")
        elif (match_prediction.predicted_away_goals or 0) == 1:
            reasons.append("One away goal still protects with a refund")
        if float(features.get("home_recent_conceded", 0)) >= 1.2:
            reasons.append("Home defence has been conceding regularly")

    if not reasons:
        reasons.append("Backed by projected score and recent form")
    return reasons[:3]


def _normalize_team_lookup_value(name):
    # Delegates to the app-wide team identity so training lookups, fixture
    # de-duplication and logo discovery all agree on which names are one club.
    return canonical_team_key(name)


def _team_name_aliases(name):
    aliases = set()
    raw_name = (name or "").strip()
    if raw_name:
        aliases.add(_normalize_team_lookup_value(raw_name))
        meta = get_team_metadata(raw_name)
        short_name = (meta or {}).get("shortName")
        if short_name:
            aliases.add(_normalize_team_lookup_value(short_name))
    aliases.discard("")
    return aliases


def get_current_season_start_year(reference_date=None):
    reference_date = reference_date or datetime.now()
    return reference_date.year if reference_date.month >= 7 else reference_date.year - 1


def get_default_training_seasons(reference_date=None, history_window=10):
    current_season = get_current_season_start_year(reference_date)
    first_season = max(2007, current_season - history_window + 1)
    return list(range(first_season, current_season + 1))


# ---------- API fetching helpers ----------

def _get_json(url, headers=None, params=None, retries=1, delay=2):
    from .request_context import WEB_REQUEST_HTTP_TIMEOUT, in_web_request
    headers = headers or {}
    timeout = 15
    if in_web_request():
        # Serving a page: one quick attempt, no back-off sleeps.
        retries, delay, timeout = 1, 0, WEB_REQUEST_HTTP_TIMEOUT
    for attempt in range(retries):
        try:
            r = requests.get(url, headers=headers, params=params, timeout=timeout)
            if r.status_code == 200:
                return r.json()
            if r.status_code >= 500 or r.status_code == 429:
                logger.warning(
                    "API request failed with retryable status %s for %s params=%s attempt=%s/%s",
                    r.status_code,
                    url,
                    params,
                    attempt + 1,
                    retries,
                )
                time.sleep(delay)
            else:
                logger.error(
                    "API request failed with status %s for %s params=%s response=%s",
                    r.status_code,
                    url,
                    params,
                    r.text[:300],
                )
                break
        except requests.RequestException as e:
            logger.warning(
                "API request exception for %s params=%s attempt=%s/%s error=%s",
                url,
                params,
                attempt + 1,
                retries,
                e,
            )
            time.sleep(delay)
    return None


def fetch_matches_by_date(api_key, competition_code, match_date, retries=2, delay=2):
    """
    Returns API-style match objects for a given date and competition.
    match_date: "YYYY-MM-DD"
    """
    from .providers import dispatch_provider
    return dispatch_provider(competition_code, "fetch_matches_by_date", match_date)


def fetch_matches_by_season(api_key, competition_code, season_year):
    """
    Wrapper to fetch matches for a season year.
    """
    from .providers import dispatch_provider
    return dispatch_provider(competition_code, "fetch_matches_by_season", season_year)


def fetch_season_matches(api_key, competition_code, season):
    # alias for fetch_matches_by_season
    return fetch_matches_by_season(api_key, competition_code, season)


def fetch_competition_matches(competition_id, date_from=None, date_to=None):
    url = f"{BASE_URL}/competitions/{competition_id}/matches"
    params = {}
    if date_from:
        params["dateFrom"] = date_from
    if date_to:
        params["dateTo"] = date_to
    json_data = _get_json(url, headers=HEADERS, params=params, retries=2)
    return json_data.get("matches", []) if json_data else []


# The scorer job refreshes every 6 hours; keep a day so one failed run still
# leaves data for pages.
COMPETITION_SCORERS_TIMEOUT = 60 * 60 * 26


def fetch_competition_scorers(competition_code, force_refresh=False):
    from .request_context import in_web_request

    cache_key = f"competition_scorers::{competition_code}"
    if not force_refresh:
        cached = cache.get(cache_key)
        if cached is not None:
            return cached
        if in_web_request():
            # Each provider call takes about a second and Anytime Scorer needs
            # one per league, which made the page take 15-20s. Pages only read
            # what the "scorers" cron job stored.
            return []

    from .providers import dispatch_provider, is_af, is_lf, is_uk, is_of
    # LF and UK don't have scorer data; AF has its own fetcher.
    if is_lf(competition_code) or is_uk(competition_code) or is_of(competition_code):
        scorers = []
    elif is_af(competition_code):
        from .providers import af_fetch_scorers
        scorers = af_fetch_scorers(competition_code)
    else:
        scorers = dispatch_provider(competition_code, "fetch_scorers")
    scorers = scorers or []
    cache.set(cache_key, scorers, timeout=COMPETITION_SCORERS_TIMEOUT if scorers else 60 * 30)
    return scorers


def fetch_training_data(competition_code, seasons=None):
    """
    Collect finished matches across configured providers and seasons.

    The primary provider is retained first (so its odds and richer metadata win
    on duplicate matches); Open Matchday supplements missing historical rows
    for its current published season. No API token is required for public CSV
    providers.
    """
    from .providers import om_fetch_matches_by_season, supports_open_matchday

    if seasons is None:
        seasons = get_default_training_seasons()

    all_matches = []
    seen_matches = set()

    for season in seasons:
        try:
            primary_matches = fetch_matches_by_season(API_TOKEN, competition_code, season) or []
            supplementary_matches = (
                om_fetch_matches_by_season(competition_code, season)
                if supports_open_matchday(competition_code)
                else []
            )

            if not primary_matches and not supplementary_matches:
                logger.info(
                    "No season data returned for %s season=%s.",
                    competition_code,
                    season,
                )

            # Primary provider first: preserve its odds when both sources carry
            # the same result. OM still contributes every additional result.
            for match in list(primary_matches) + list(supplementary_matches or []):
                if match.get("status") != "FINISHED":
                    continue

                home = ((match.get("homeTeam") or {}).get("name") or "").strip()
                away = ((match.get("awayTeam") or {}).get("name") or "").strip()
                score = (match.get("score") or {}).get("fullTime") or {}
                home_goals, away_goals = score.get("home"), score.get("away")
                match_day = (match.get("utcDate") or "")[:10]
                if not home or not away or not match_day or home_goals is None or away_goals is None:
                    continue

                # Normalize names consistently with the rest of this module so
                # provider spelling differences do not inflate training rows.
                match_key = (
                    match_day,
                    _normalize_team_lookup_value(home),
                    _normalize_team_lookup_value(away),
                )
                if match_key in seen_matches:
                    continue
                seen_matches.add(match_key)

                row = {
                    "home_team": home,
                    "away_team": away,
                    "home_goals": home_goals,
                    "away_goals": away_goals,
                    "utc_date": match.get("utcDate"),
                }
                odds = match.get("odds") or {}
                if odds.get("avgH") is not None:
                    row["avgH"] = odds["avgH"]
                    row["avgD"] = odds.get("avgD")
                    row["avgA"] = odds.get("avgA")
                if odds.get("over25") is not None:
                    row["over25"] = odds["over25"]
                all_matches.append(row)

        except Exception as exc:
            logger.exception(
                "Failed to fetch training data for competition=%s season=%s error=%s",
                competition_code,
                season,
                exc,
            )
            continue

    return pd.DataFrame(all_matches)


def fetch_training_data_all_seasons(competition_code, seasons=None):
    """
    Caches the training data for a competition. Returns DataFrame.
    """
    cache_key = training_data_cache_key(competition_code)
    cached = cache.get(cache_key)
    if cached is not None:
        if getattr(cached, "empty", False):
            logger.warning(
                "Discarding stale empty cached training data for %s and retrying remote fetch.",
                competition_code,
            )
            cache.delete(cache_key)
        else:
            return cached

    df = fetch_training_data(competition_code, seasons=seasons)
    if df is None or df.empty:
        logger.warning(
            "Training data fetch returned no rows for %s. Skipping cache write so a later retry can recover.",
            competition_code,
        )
        return pd.DataFrame(columns=["home_team", "away_team", "home_goals", "away_goals", "utc_date"])
    from .providers import supports_open_matchday, supports_openfootball
    cache_timeout = (
        OPEN_MATCHDAY_TRAINING_CACHE_TIMEOUT
        if supports_open_matchday(competition_code)
        else OPENFOOTBALL_TRAINING_CACHE_TIMEOUT
        if supports_openfootball(competition_code)
        else TRAINING_CACHE_TIMEOUT
    )
    cache.set(cache_key, df, timeout=cache_timeout)
    return df


# ---------- small date helpers (compatibility) ----------

def find_next_match_date(fetch_fn, api_key, competition_codes, past=False, days=30):
    """
    Backward-compatible helper. Accepts the older calling pattern used in your tasks.
    - fetch_fn: function that looks like fetch_matches_by_date(api_key, competition_code, date)
    - api_key: if None, will use global API_TOKEN
    - competition_codes: list or single code
    - past: if True, search backward
    Returns date string "YYYY-MM-DD" or None.
    """
    if not callable(fetch_fn):
        raise ValueError("fetch_fn must be callable")
    if isinstance(competition_codes, str):
        competition_codes = [competition_codes]

    today = datetime.today()
    direction = -1 if past else 1
    for i in range(days):
        check_date = (today + timedelta(days=direction * i)).strftime("%Y-%m-%d")
        for comp in competition_codes:
            try:
                matches = fetch_fn(api_key or API_TOKEN, comp, check_date)
                if matches:
                    return check_date
            except Exception:
                continue
    return None


def find_next_available_match_date(api_key, competition_code, start_date, days_ahead=30):
    """
    New-style helper used by some views:
    - start_date: "YYYY-MM-DD"
    Returns (first_date_with_matches, matches_list) or (None, []).
    """
    for i in range(days_ahead):
        check_date = (datetime.strptime(start_date, "%Y-%m-%d") + timedelta(days=i)).date().isoformat()
        matches = fetch_matches_by_date(api_key or API_TOKEN, competition_code, check_date)
        if matches:
            return check_date, matches
    return None, []


def find_upcoming_match_dates(fetch_fn, api_key, competition_code, start_date=None, days_ahead=7):
    """
    Return every upcoming date within the search window that has fixtures for a competition.
    Useful for predicting a whole gameweek instead of only the first available date.
    """
    if not callable(fetch_fn):
        raise ValueError("fetch_fn must be callable")

    base_date = start_date
    if isinstance(base_date, str):
        base_date = datetime.strptime(base_date, "%Y-%m-%d").date()
    elif base_date is None:
        base_date = datetime.today().date()

    dates = []
    for i in range(days_ahead):
        check_date = (base_date + timedelta(days=i)).isoformat()
        try:
            matches = fetch_fn(api_key or API_TOKEN, competition_code, check_date)
        except Exception:
            continue
        if matches:
            dates.append(check_date)
    return dates


# ---------- process / preprocess helpers ----------

def process_match_data(matches):
    """
    Turn API matches list into a DataFrame of finished matches (home/away/goals cols).
    """
    data = []
    for match in matches:
        try:
            if match.get("status") == "FINISHED":
                data.append({
                    "home_team": match["homeTeam"]["name"],
                    "away_team": match["awayTeam"]["name"],
                    "home_goals": match["score"]["fullTime"]["home"],
                    "away_goals": match["score"]["fullTime"]["away"],
                    "utc_date": match.get("utcDate")
                })
        except Exception:
            continue
    return pd.DataFrame(data)


def preprocess_match_data(matches, return_df=False):
    """
    Convert API match objects into a features matrix and labels for quick experiments.
    If return_df True, also returns the full DataFrame with raw columns.
    """
    rows = []
    for match in matches:
        try:
            rows.append({
                "home_team": match["homeTeam"]["name"],
                "away_team": match["awayTeam"]["name"],
                "utc_date": match.get("utcDate"),
                "home_position": match["homeTeam"].get("position", 10) if isinstance(match["homeTeam"], dict) else 10,
                "away_position": match["awayTeam"].get("position", 10) if isinstance(match["awayTeam"], dict) else 10,
                "home_points": match["homeTeam"].get("points", 30) if isinstance(match["homeTeam"], dict) else 30,
                "away_points": match["awayTeam"].get("points", 30) if isinstance(match["awayTeam"], dict) else 30,
                "home_goals": match["score"]["fullTime"].get("home", 0),
                "away_goals": match["score"]["fullTime"].get("away", 0),
            })
        except Exception:
            continue

    df = pd.DataFrame(rows)
    if df.empty:
        X = pd.DataFrame(columns=["home_position", "away_position", "home_points", "away_points"])
        y_home = pd.Series(dtype=float)
        y_away = pd.Series(dtype=float)
    else:
        X = df[["home_position", "away_position", "home_points", "away_points"]]
        y_home = df["home_goals"]
        y_away = df["away_goals"]

    return (X, y_home, y_away, df) if return_df else (X, y_home, y_away)


def preprocess_api_data(df):
    """
    Backwards compatible: given a finished-matches DataFrame:
      - Drops NA
      - Encodes team names with a LabelEncoder (applies same encoder to both columns)
    Returns: X_encoded (DataFrame), y_home (Series), y_away (Series), label_encoder
    """
    df = df.dropna(subset=["home_team", "away_team", "home_goals", "away_goals"])
    df["home_team"] = df["home_team"].astype(str)
    df["away_team"] = df["away_team"].astype(str)

    team_names = pd.concat([df["home_team"], df["away_team"]]).unique()
    le = LabelEncoder()
    le.fit(team_names)

    X = pd.DataFrame({
        "home_team": le.transform(df["home_team"]),
        "away_team": le.transform(df["away_team"])
    })
    y_home = df["home_goals"]
    y_away = df["away_goals"]
    return X, y_home, y_away, le


# ---------- ML helpers: build features, train, predict ----------

def build_features(df):
    """
    Build rolling average features for matches DataFrame (expects finished matches sorted by date).
    Output columns: home_team, away_team, home_avg_scored, home_avg_conceded, away_avg_scored, away_avg_conceded
    """
    if df.empty:
        return pd.DataFrame(columns=[
            "home_team", "away_team", "home_avg_scored", "home_avg_conceded",
            "away_avg_scored", "away_avg_conceded"
        ])

    df = df.copy().reset_index(drop=True)
    # Ensure chronological order (if utc_date exists)
    if "utc_date" in df.columns:
        df["utc_date_parsed"] = pd.to_datetime(df["utc_date"])
        df = df.sort_values("utc_date_parsed").reset_index(drop=True)

    features = []
    for i, row in df.iterrows():
        home = row["home_team"]
        away = row["away_team"]

        # last 5 matches for this team before this fixture
        home_recent = df[((df["home_team"] == home) | (df["away_team"] == home))].iloc[:i].tail(5)
        away_recent = df[((df["home_team"] == away) | (df["away_team"] == away))].iloc[:i].tail(5)

        # compute scored/conceded depending on home/away roles in the recent matches
        def avg_scored(team, recent):
            if recent.empty:
                return 1.0
            # when team was home -> home_goals else away_goals
            scored = recent.apply(lambda r: r["home_goals"] if r["home_team"] == team else r["away_goals"], axis=1)
            return scored.mean()

        def avg_conceded(team, recent):
            if recent.empty:
                return 1.0
            conceded = recent.apply(lambda r: r["away_goals"] if r["home_team"] == team else r["home_goals"], axis=1)
            return conceded.mean()

        features.append({
            "home_team": home,
            "away_team": away,
            "home_avg_scored": avg_scored(home, home_recent) or 1.0,
            "home_avg_conceded": avg_conceded(home, home_recent) or 1.0,
            "away_avg_scored": avg_scored(away, away_recent) or 1.0,
            "away_avg_conceded": avg_conceded(away, away_recent) or 1.0,
        })
    return pd.DataFrame(features)


def _new_team_profile():
    return {
        "overall_scored": [],
        "overall_conceded": [],
        "overall_points": [],
        "overall_goal_diff": [],
        "overall_clean_sheet": [],
        "overall_failed_to_score": [],
        "home_scored": [],
        "home_conceded": [],
        "home_points": [],
        "home_goal_diff": [],
        "home_clean_sheet": [],
        "home_failed_to_score": [],
        "away_scored": [],
        "away_conceded": [],
        "away_points": [],
        "away_goal_diff": [],
        "away_clean_sheet": [],
        "away_failed_to_score": [],
        "last_match_date": None,
    }


def _weighted_mean(values, default):
    if not values:
        return float(default)
    arr = np.asarray(values, dtype=float)
    weights = np.arange(1, len(arr) + 1, dtype=float)
    return float(np.dot(arr, weights) / weights.sum())


def _weighted_rate(flags, default):
    if not flags:
        return float(default)
    arr = np.asarray(flags, dtype=float)
    weights = np.arange(1, len(arr) + 1, dtype=float)
    return float(np.dot(arr, weights) / weights.sum())


def _get_recent(values, lookback):
    return list(values[-lookback:]) if values else []


def _rest_days(last_match_date, current_date, default=7.0):
    if last_match_date is None or current_date is None or pd.isna(last_match_date) or pd.isna(current_date):
        return float(default)
    delta = (current_date - last_match_date).days
    return float(np.clip(delta, 2, 14))


def _summarize_profile(profile, venue, lookback, scored_default, conceded_default, points_default, current_date):
    venue_scored_key = f"{venue}_scored"
    venue_conceded_key = f"{venue}_conceded"
    venue_points_key = f"{venue}_points"
    venue_goal_diff_key = f"{venue}_goal_diff"
    venue_clean_sheet_key = f"{venue}_clean_sheet"
    venue_failed_to_score_key = f"{venue}_failed_to_score"

    overall_scored = _get_recent(profile["overall_scored"], lookback)
    overall_conceded = _get_recent(profile["overall_conceded"], lookback)
    overall_points = _get_recent(profile["overall_points"], lookback)
    overall_goal_diff = _get_recent(profile["overall_goal_diff"], lookback)
    overall_clean_sheet = _get_recent(profile["overall_clean_sheet"], lookback)
    overall_failed_to_score = _get_recent(profile["overall_failed_to_score"], lookback)

    venue_scored = _get_recent(profile[venue_scored_key], lookback)
    venue_conceded = _get_recent(profile[venue_conceded_key], lookback)
    venue_points = _get_recent(profile[venue_points_key], lookback)
    venue_goal_diff = _get_recent(profile[venue_goal_diff_key], lookback)
    venue_clean_sheet = _get_recent(profile[venue_clean_sheet_key], lookback)
    venue_failed_to_score = _get_recent(profile[venue_failed_to_score_key], lookback)

    venue_weight = min(len(venue_scored), lookback) / float(lookback or 1)
    overall_weight = 1.0 - venue_weight

    recent_scored = (
        venue_weight * _weighted_mean(venue_scored, scored_default)
        + overall_weight * _weighted_mean(overall_scored, scored_default)
    )
    recent_conceded = (
        venue_weight * _weighted_mean(venue_conceded, conceded_default)
        + overall_weight * _weighted_mean(overall_conceded, conceded_default)
    )
    form = (
        venue_weight * _weighted_mean(venue_points, points_default)
        + overall_weight * _weighted_mean(overall_points, points_default)
    )
    goal_diff_form = (
        venue_weight * _weighted_mean(venue_goal_diff, scored_default - conceded_default)
        + overall_weight * _weighted_mean(overall_goal_diff, scored_default - conceded_default)
    )
    clean_sheet_rate = (
        venue_weight * _weighted_rate(venue_clean_sheet, 0.25)
        + overall_weight * _weighted_rate(overall_clean_sheet, 0.25)
    )
    fail_to_score_rate = (
        venue_weight * _weighted_rate(venue_failed_to_score, 0.2)
        + overall_weight * _weighted_rate(overall_failed_to_score, 0.2)
    )

    return {
        "recent_scored": float(recent_scored),
        "recent_conceded": float(recent_conceded),
        "form": float(form),
        "goal_diff_form": float(goal_diff_form),
        "clean_sheet_rate": float(clean_sheet_rate),
        "fail_to_score_rate": float(fail_to_score_rate),
        "rest_days": _rest_days(profile.get("last_match_date"), current_date),
        "matches_seen": len(profile["overall_scored"]),
    }


def _summarize_head_to_head(home_team, away_team, h2h_matches, lookback, default_total_goals):
    recent_matches = h2h_matches[-lookback:]
    if not recent_matches:
        # All zeros = "no H2H data" signal — XGBoost learns to ignore these
        # features when match_count=0. The old defaults (1.35 pts, 2.5 goals)
        # biased predictions toward the home team when H2H was absent.
        return {
            "home_points": 0.0,
            "goal_diff": 0.0,
            "total_goals": 0.0,
            "match_count": 0.0,
            "btts_rate": 0.0,
            "over25_rate": 0.0,
        }

    home_points = []
    home_goal_diff = []
    total_goals = []
    btts_count = 0
    over25_count = 0
    for match in recent_matches:
        if _normalize_team_lookup_value(match["home_team"]) == _normalize_team_lookup_value(home_team):
            home_goals = float(match["home_goals"])
            away_goals = float(match["away_goals"])
        else:
            home_goals = float(match["away_goals"])
            away_goals = float(match["home_goals"])
        home_points.append(3 if home_goals > away_goals else 1 if home_goals == away_goals else 0)
        home_goal_diff.append(home_goals - away_goals)
        total_goals.append(home_goals + away_goals)
        if home_goals > 0 and away_goals > 0:
            btts_count += 1
        if home_goals + away_goals >= 3:
            over25_count += 1

    n = len(recent_matches)
    return {
        "home_points": _weighted_mean(home_points, 1.35),
        "goal_diff": _weighted_mean(home_goal_diff, 0.0),
        "total_goals": _weighted_mean(total_goals, default_total_goals),
        "match_count": float(n),
        "btts_rate": btts_count / n if n > 0 else 0.5,
        "over25_rate": over25_count / n if n > 0 else 0.5,
    }


def _expected_home_result_from_elo(home_elo, away_elo, home_advantage=55.0):
    adjusted_home = float(home_elo) + float(home_advantage)
    adjusted_away = float(away_elo)
    return 1.0 / (1.0 + 10.0 ** ((adjusted_away - adjusted_home) / 400.0))


def _update_elo_ratings(elo_ratings, home_team, away_team, home_goals, away_goals, k_factor=24.0):
    home_rating = float(elo_ratings.get(home_team, 1500.0))
    away_rating = float(elo_ratings.get(away_team, 1500.0))
    expected_home = _expected_home_result_from_elo(home_rating, away_rating)
    actual_home = 1.0 if home_goals > away_goals else 0.5 if home_goals == away_goals else 0.0
    margin_multiplier = 1.0 + min(abs(float(home_goals) - float(away_goals)), 3.0) * 0.15
    delta = k_factor * margin_multiplier * (actual_home - expected_home)
    elo_ratings[home_team] = home_rating + delta
    elo_ratings[away_team] = away_rating - delta


def _safe_implied(odds_val):
    """1/odds → implied probability (overround-removed). Returns 0 if missing."""
    if odds_val is None:
        return 0.0
    try:
        o = float(odds_val)
        return 1.0 / o if o > 1.0 else 0.0
    except (ValueError, TypeError, ZeroDivisionError):
        return 0.0


def _lookup_normalized_team_value(mapping, team_name, default=None):
    """Resolve historical team-profile keys across provider naming variants."""
    target = _normalize_team_lookup_value(team_name)
    if not target:
        return default
    direct = mapping.get(team_name)
    if direct is not None:
        return direct
    # Fast path for maps already indexed by normalized team identity.
    direct = mapping.get(target)
    if direct is not None:
        return direct
    for stored_name, value in mapping.items():
        if _normalize_team_lookup_value(stored_name) == target:
            return value
    return default


def _build_feature_row(home_team, away_team, team_profiles, h2h_profiles, league_defaults,
                       lookback, current_date, elo_ratings=None, odds_row=None,
                       summary_cache=None):
    home_profile = _lookup_normalized_team_value(team_profiles, home_team, _new_team_profile())
    away_profile = _lookup_normalized_team_value(team_profiles, away_team, _new_team_profile())
    elo_ratings = elo_ratings or {}
    home_elo = float(_lookup_normalized_team_value(elo_ratings, home_team, 1500.0))
    away_elo = float(_lookup_normalized_team_value(elo_ratings, away_team, 1500.0))
    def summarize(profile, venue, window, scored_default, conceded_default, points_default):
        if summary_cache is None:
            return _summarize_profile(
                profile, venue, window, scored_default, conceded_default,
                points_default, current_date,
            )
        # Profile objects are immutable while a fixture model context is used
        # for inference. Include their rolling-history shape/date in the key so
        # a refreshed profile cannot reuse a summary from an older snapshot.
        profile_signature = (
            len(profile.get("overall_scored", ())),
            len(profile.get(f"{venue}_scored", ())),
            profile.get("last_match_date"),
        )
        key = (
            id(profile), profile_signature, venue, int(window),
            float(scored_default), float(conceded_default),
            float(points_default), str(current_date),
        )
        cached = summary_cache.get(key)
        if cached is None:
            cached = _summarize_profile(
                profile, venue, window, scored_default, conceded_default,
                points_default, current_date,
            )
            summary_cache[key] = cached
        return cached

    home_summary = summarize(
        home_profile, "home", lookback,
        league_defaults["home_goals"], league_defaults["away_goals"], 1.45,
    )
    away_summary = summarize(
        away_profile, "away", lookback,
        league_defaults["away_goals"], league_defaults["home_goals"], 1.1,
    )
    # Multi-window: sprint (3 matches = momentum) and season (20 matches = baseline)
    home_sprint = summarize(home_profile, "home", 3,
        league_defaults["home_goals"], league_defaults["away_goals"], 1.5)
    away_sprint = summarize(away_profile, "away", 3,
        league_defaults["away_goals"], league_defaults["home_goals"], 1.1)
    home_season = summarize(home_profile, "home", 20,
        league_defaults["home_goals"], league_defaults["away_goals"], 1.5)
    away_season = summarize(away_profile, "away", 20,
        league_defaults["away_goals"], league_defaults["home_goals"], 1.1)

    normalized_pair = tuple(sorted((
        _normalize_team_lookup_value(home_team),
        _normalize_team_lookup_value(away_team),
    )))
    # New model contexts use canonical pair keys (O(1)). Retain a
    # compatibility path for older/externally supplied contexts whose H2H
    # keys were stored with provider display names. Newly built profiles
    # always hit the canonical fast path and never scan the history.
    h2h_matches = h2h_profiles.get(normalized_pair)
    if h2h_matches is None:
        h2h_matches = next(
            (
                matches for pair, matches in h2h_profiles.items()
                if len(pair) == 2
                and tuple(sorted(_normalize_team_lookup_value(name) for name in pair))
                == normalized_pair
            ),
            [],
        )
    h2h_summary = _summarize_head_to_head(
        home_team,
        away_team,
        h2h_matches,
        lookback=max(3, min(lookback, 5)),
        default_total_goals=league_defaults["home_goals"] + league_defaults["away_goals"],
    )

    row = {
        "home_recent_scored": home_summary["recent_scored"],
        "home_recent_conceded": home_summary["recent_conceded"],
        "away_recent_scored": away_summary["recent_scored"],
        "away_recent_conceded": away_summary["recent_conceded"],
        "home_form": home_summary["form"],
        "away_form": away_summary["form"],
        "home_form_sprint": home_sprint["form"],
        "away_form_sprint": away_sprint["form"],
        "home_form_season": home_season["form"],
        "away_form_season": away_season["form"],
        "home_goal_diff_form": home_summary["goal_diff_form"],
        "away_goal_diff_form": away_summary["goal_diff_form"],
        "home_scored_sprint": home_sprint["recent_scored"],
        "away_scored_sprint": away_sprint["recent_scored"],
        "home_clean_sheet_rate": home_summary["clean_sheet_rate"],
        "away_clean_sheet_rate": away_summary["clean_sheet_rate"],
        "home_fail_to_score_rate": home_summary["fail_to_score_rate"],
        "away_fail_to_score_rate": away_summary["fail_to_score_rate"],
        "home_rest_days": home_summary["rest_days"],
        "away_rest_days": away_summary["rest_days"],
        "home_strength": home_summary["recent_scored"] + away_summary["recent_conceded"],
        "away_strength": away_summary["recent_scored"] + home_summary["recent_conceded"],
        "form_gap": home_summary["form"] - away_summary["form"],
        "goal_balance_gap": home_summary["goal_diff_form"] - away_summary["goal_diff_form"],
        "venue_attack_gap": home_summary["recent_scored"] - away_summary["recent_scored"],
        "venue_defense_gap": away_summary["recent_conceded"] - home_summary["recent_conceded"],
        "rest_gap": home_summary["rest_days"] - away_summary["rest_days"],
        "h2h_home_points": h2h_summary["home_points"],
        "h2h_goal_diff": h2h_summary["goal_diff"],
        "h2h_total_goals": h2h_summary["total_goals"],
        "h2h_match_count": h2h_summary["match_count"],
        # Explicit coverage fields distinguish unavailable history from a real
        # zero-goal/zero-form observation in diagnostics and model features.
        "home_matches_seen": float(home_summary["matches_seen"]),
        "away_matches_seen": float(away_summary["matches_seen"]),
        "h2h_btts_rate": h2h_summary["btts_rate"],
        "h2h_over25_rate": h2h_summary["over25_rate"],
        "home_elo": home_elo,
        "away_elo": away_elo,
        "elo_gap": home_elo - away_elo,
        "elo_home_win_prob": _expected_home_result_from_elo(home_elo, away_elo),
        # ELO-derived goal expectations — gives the model a concrete prior based
        # on team strength. ~100 ELO → +0.35 expected goals.
        "elo_goal_exp_home": max(0.3, league_defaults["home_goals"] + (home_elo - away_elo) * 0.0035),
        "elo_goal_exp_away": max(0.3, league_defaults["away_goals"] + (away_elo - home_elo) * 0.0035),
        "home_advantage": league_defaults["home_goals"] - league_defaults["away_goals"],
    }
    # ── League experience (0.0 = promoted, 1.0 = 4+ seasons established) ──
    # Capped and normalized so this feature is on the same 0-1 scale as other
    # features — raw match counts (0-400) would dominate XGBoost otherwise.
    _cap = 152.0  # ≈4 seasons × 38 games
    home_exp = min(max(0, len(home_profile.get("overall_points", []))), _cap) / _cap
    away_exp = min(max(0, len(away_profile.get("overall_points", []))), _cap) / _cap
    row["home_experience"] = home_exp
    row["away_experience"] = away_exp
    row["experience_gap"] = home_exp - away_exp

    # ── Form-momentum modifier ──────────────────────────────────────────
    # Sprint form (last 3) that differs significantly from season form (20)
    # signals momentum — a team on a 5-match losing streak should have their
    # scoring rate pulled down, even if raw stats look ok from the full window.
    _sprint_delta_h = home_sprint["form"] - home_season["form"]
    _sprint_delta_a = away_sprint["form"] - away_season["form"]
    _momentum_h = 1.0 + _sprint_delta_h / 3.0  # +0.33 per extra point in sprint
    _momentum_a = 1.0 + _sprint_delta_a / 3.0
    _momentum_h = max(0.7, min(1.3, _momentum_h))
    _momentum_a = max(0.7, min(1.3, _momentum_a))
    row["home_recent_scored"] *= _momentum_h
    row["away_recent_scored"] *= _momentum_a
    row["home_scored_sprint"] *= _momentum_h
    row["away_scored_sprint"] *= _momentum_a
    row["home_strength"] = row["home_recent_scored"] + row["away_recent_conceded"]
    row["away_strength"] = row["away_recent_scored"] + row["home_recent_conceded"]

    # ── League-transition adjustment ─────────────────────────────────────
    # Teams with 0 matches in this league have stats from a DIFFERENT league
    # (promoted or relegated). Scale them based on the ELO gap between this
    # team and the league average — a promoted Championship side (~120 pt gap)
    # gets a stronger adjustment than a Serie B→Serie A transition (~80 pt gap).
    if home_exp == 0.0:
        gap = (home_elo + away_elo) / 2 - home_elo  # positive = below avg
        if gap > 30:
            factor = 1.0 - gap / 600  # 120 gap → 0.80, 80 gap → 0.87, 40 gap → 0.93
            row["home_recent_scored"] *= factor
            row["home_scored_sprint"] *= factor
            row["home_recent_conceded"] /= factor
            row["home_strength"] = row["home_recent_scored"] + row["away_recent_conceded"]
    if away_exp == 0.0:
        gap = (home_elo + away_elo) / 2 - away_elo
        if gap > 30:
            factor = 1.0 - gap / 600
            row["away_recent_scored"] *= factor
            row["away_scored_sprint"] *= factor
            row["away_recent_conceded"] /= factor
            row["away_strength"] = row["away_recent_scored"] + row["home_recent_conceded"]

    # ── Betting-odds features (closing market odds → implied probabilities) ──
    # Non-zero only for UK leagues where odds CSV columns exist; zero for FD/LF.
    odds = odds_row or {}
    ih = _safe_implied(odds.get("avgH"))
    id_ = _safe_implied(odds.get("avgD"))
    ia = _safe_implied(odds.get("avgA"))
    total = ih + id_ + ia
    row["odds_home_implied"] = ih / total if total > 0 else 0.0
    row["odds_draw_implied"] = id_ / total if total > 0 else 0.0
    row["odds_away_implied"] = ia / total if total > 0 else 0.0
    row["odds_over25_implied"] = _safe_implied(odds.get("over25"))
    return row


def _update_team_profile(profile, goals_for, goals_against, venue, match_date):
    points = 3 if goals_for > goals_against else 1 if goals_for == goals_against else 0
    goal_diff = goals_for - goals_against
    clean_sheet = 1 if goals_against == 0 else 0
    failed_to_score = 1 if goals_for == 0 else 0

    profile["overall_scored"].append(float(goals_for))
    profile["overall_conceded"].append(float(goals_against))
    profile["overall_points"].append(points)
    profile["overall_goal_diff"].append(float(goal_diff))
    profile["overall_clean_sheet"].append(clean_sheet)
    profile["overall_failed_to_score"].append(failed_to_score)

    profile[f"{venue}_scored"].append(float(goals_for))
    profile[f"{venue}_conceded"].append(float(goals_against))
    profile[f"{venue}_points"].append(points)
    profile[f"{venue}_goal_diff"].append(float(goal_diff))
    profile[f"{venue}_clean_sheet"].append(clean_sheet)
    profile[f"{venue}_failed_to_score"].append(failed_to_score)
    profile["last_match_date"] = match_date if match_date is not None else profile.get("last_match_date")


def _build_profiles_from_history(history):
    team_profiles = defaultdict(_new_team_profile)
    h2h_profiles = defaultdict(list)
    for _, row in history.iterrows():
        match_date = row.get("utc_date")
        home_team = row["home_team"]
        away_team = row["away_team"]
        home_goals = float(row["home_goals"])
        away_goals = float(row["away_goals"])

        home_key = _normalize_team_lookup_value(home_team) or home_team
        away_key = _normalize_team_lookup_value(away_team) or away_team
        _update_team_profile(team_profiles[home_key], home_goals, away_goals, "home", match_date)
        _update_team_profile(team_profiles[away_key], away_goals, home_goals, "away", match_date)
        h2h_profiles[tuple(sorted((home_key, away_key)))].append({
            "home_team": home_key,
            "away_team": away_key,
            "home_goals": home_goals,
            "away_goals": away_goals,
        })
    return dict(team_profiles), dict(h2h_profiles)


GLOBAL_ELO_CACHE_KEY = "global_elo_ratings_v2"


def _get_global_elo():
    """
    Returns cached cross-league ELO ratings {team: elo}, computed once daily.
    Teams that have moved leagues carry their rating — a promoted Championship
    team gets ~1530, a relegated EPL team gets ~1680.
    """
    cached = cache.get(GLOBAL_ELO_CACHE_KEY)
    if cached is not None:
        return cached
    from .request_context import in_web_request
    if in_web_request():
        # A cold build reads every competition's history (hundreds of provider
        # calls). The daily predictions job builds it; pages only read it.
        logger.warning("GLOBAL_ELO_NOT_READY: skipped inline build during a web request")
        return {}
    try:
        elo, league_averages = compute_cross_league_elo()
        if elo:
            cache.set(GLOBAL_ELO_CACHE_KEY, elo, timeout=60 * 60 * 25)
            logger.info(
                "Global ELO computed: %d teams across %d leagues",
                len(elo), len(league_averages),
            )
        return elo
    except Exception as e:
        logger.warning("Failed to compute global ELO: %s", e)
        return {}


def compute_cross_league_elo():
    """
    Process ALL matches across ALL competitions in chronological order to
    build global ELO ratings that follow teams when they change leagues.
    Returns {team_name: elo_rating} adjusted for league strength.

    This solves the promotion/relegation cold-start: a promoted Championship
    team gets ~1530 (not 1500), a relegated EPL team gets ~1680 in the
    Championship — matching reality.
    """
    from .constants import COMPETITIONS

    all_matches = []
    for comp_code in COMPETITIONS:
        df = fetch_training_data_all_seasons(comp_code)
        if df is None or df.empty:
            continue
        for _, row in df.iterrows():
            all_matches.append({
                "home_team": row["home_team"],
                "away_team": row["away_team"],
                "home_goals": int(row["home_goals"]),
                "away_goals": int(row["away_goals"]),
                "utc_date": row.get("utc_date"),
                "competition": comp_code,
            })

    # Sort all matches chronologically
    all_matches.sort(key=lambda m: str(m.get("utc_date") or ""))

    elo = defaultdict(lambda: 1500.0)
    league_elos = defaultdict(list)

    for m in all_matches:
        home = _normalize_team_lookup_value(m["home_team"]) or m["home_team"]
        away = _normalize_team_lookup_value(m["away_team"]) or m["away_team"]
        hg, ag = m["home_goals"], m["away_goals"]
        comp = m["competition"]
        _update_elo_ratings(elo, home, away, hg, ag, k_factor=24.0)
        league_elos[comp].append(elo.get(home, 1500.0))
        league_elos[comp].append(elo.get(away, 1500.0))

    # Compute league strength offsets (average ELO per league)
    league_avg = {}
    for comp, ratings in league_elos.items():
        if ratings:
            league_avg[comp] = sum(ratings) / len(ratings)

    # Normalize: adjust each team's ELO relative to league baseline
    adjusted = {}
    for team, rating in elo.items():
        # Find which league this team was last active in, adjust to EPL baseline
        adjusted[team] = rating

    return dict(elo), league_avg


def build_training_features(df, lookback=8):
    """
    Build deterministic rolling features from finished match history.
    This avoids direct team-ID memorization and reduces skew against unseen teams.
    """
    expected_columns = [
        "home_recent_scored",
        "home_recent_conceded",
        "away_recent_scored",
        "away_recent_conceded",
        "home_strength",
        "away_strength",
        "home_form",
        "away_form",
        "home_form_sprint",
        "away_form_sprint",
        "home_form_season",
        "away_form_season",
        "home_goal_diff_form",
        "away_goal_diff_form",
        "home_scored_sprint",
        "away_scored_sprint",
        "home_clean_sheet_rate",
        "away_clean_sheet_rate",
        "home_fail_to_score_rate",
        "away_fail_to_score_rate",
        "home_rest_days",
        "away_rest_days",
        "form_gap",
        "goal_balance_gap",
        "venue_attack_gap",
        "venue_defense_gap",
        "rest_gap",
        "h2h_home_points",
        "h2h_goal_diff",
        "h2h_total_goals",
        "h2h_match_count",
        "h2h_btts_rate",
        "h2h_over25_rate",
        "home_elo",
        "away_elo",
        "elo_gap",
        "elo_home_win_prob",
        "elo_goal_exp_home",
        "elo_goal_exp_away",
        "home_advantage",
        "home_experience",
        "away_experience",
        "home_matches_seen",
        "away_matches_seen",
        "experience_gap",
        "odds_home_implied",
        "odds_draw_implied",
        "odds_away_implied",
        "odds_over25_implied",
    ]
    if df is None or df.empty:
        return pd.DataFrame(columns=expected_columns), pd.Series(dtype=float), pd.Series(dtype=float), {
            "history": pd.DataFrame(columns=["home_team", "away_team", "home_goals", "away_goals", "utc_date"]),
            "league_home_goals": 1.4,
            "league_away_goals": 1.1,
            "lookback": lookback,
            "feature_columns": expected_columns,
            "team_profiles": {},
            "h2h_profiles": {},
            "elo_ratings": {},
        }

    history = df.dropna(subset=["home_team", "away_team", "home_goals", "away_goals"]).copy()
    if "utc_date" in history.columns:
        history["utc_date"] = pd.to_datetime(history["utc_date"], errors="coerce")
        history = history.sort_values("utc_date", na_position="last").reset_index(drop=True)
    else:
        history = history.reset_index(drop=True)

    league_home_goals = float(history["home_goals"].mean()) if not history.empty else 1.4
    league_away_goals = float(history["away_goals"].mean()) if not history.empty else 1.1

    league_defaults = {
        "home_goals": league_home_goals,
        "away_goals": league_away_goals,
    }
    # Build Elo strictly in chronological order from matches available before
    # each training row. Seeding this with a full-history/global Elo snapshot
    # leaks future results into historical features and inflates validation.
    team_profiles = defaultdict(_new_team_profile)
    h2h_profiles = defaultdict(list)
    elo_ratings = defaultdict(lambda: 1500.0)
    feature_rows = []
    prior_home_goals = []
    prior_away_goals = []

    for _, row in history.iterrows():
        home = row["home_team"]
        away = row["away_team"]
        match_date = row.get("utc_date")
        # League goal baselines must also be time-aware. Using full-season
        # averages here leaked future scoring levels into earlier training rows.
        row_defaults = {
            "home_goals": float(np.mean(prior_home_goals)) if prior_home_goals else 1.4,
            "away_goals": float(np.mean(prior_away_goals)) if prior_away_goals else 1.1,
        }
        odds_row = {"avgH": row.get("avgH"), "avgD": row.get("avgD"),
                     "avgA": row.get("avgA"), "over25": row.get("over25")}
        feature_rows.append(
            _build_feature_row(
                home, away, team_profiles, h2h_profiles, row_defaults,
                lookback, match_date, elo_ratings,
                odds_row=odds_row,
            )
        )

        home_goals = float(row["home_goals"])
        away_goals = float(row["away_goals"])

        # Aggregate provider variants into one team identity before updating
        # rolling form, Elo and H2H state. Lookup-only aliases are insufficient:
        # they can still leave duplicate partial profiles in the history store.
        home_key = _normalize_team_lookup_value(home) or home
        away_key = _normalize_team_lookup_value(away) or away
        _update_team_profile(team_profiles[home_key], home_goals, away_goals, "home", match_date)
        _update_team_profile(team_profiles[away_key], away_goals, home_goals, "away", match_date)
        _update_elo_ratings(elo_ratings, home_key, away_key, home_goals, away_goals,
                           k_factor=32.0)
        h2h_profiles[tuple(sorted((home_key, away_key)))].append({
            "home_team": home_key,
            "away_team": away_key,
            "home_goals": home_goals,
            "away_goals": away_goals,
        })
        prior_home_goals.append(home_goals)
        prior_away_goals.append(away_goals)

    X = pd.DataFrame(feature_rows, columns=expected_columns).fillna(0)
    y_home = history["home_goals"].astype(float)
    y_away = history["away_goals"].astype(float)
    # Keep original provider labels available to older consumers that
    # inspect the Elo snapshot directly. Canonical identities remain the
    # source of truth for all feature lookups.
    for team_name in pd.concat([history["home_team"], history["away_team"]]).dropna().unique():
        canonical_name = _normalize_team_lookup_value(team_name) or team_name
        if canonical_name in elo_ratings:
            elo_ratings[team_name] = elo_ratings[canonical_name]

    model_context = {
        "history": history[["home_team", "away_team", "home_goals", "away_goals", "utc_date"]].copy(),
        "league_home_goals": league_home_goals,
        "league_away_goals": league_away_goals,
        "lookback": lookback,
        "feature_columns": expected_columns,
        "team_profiles": dict(team_profiles),
        "h2h_profiles": dict(h2h_profiles),
        "elo_ratings": dict(elo_ratings),
    }
    return X, y_home, y_away, model_context


def summarize_competition_feature_coverage(history, features):
    """
    Summarize pre-match history coverage by competition without fetching data
    or running inference. Rows are positionally aligned with the feature
    matrix returned by build_training_features().
    """
    if history is None or history.empty or features is None or features.empty:
        return []

    row_count = min(len(history), len(features))
    if row_count == 0:
        return []

    history_rows = history.iloc[:row_count].reset_index(drop=True)
    feature_rows = features.iloc[:row_count].reset_index(drop=True)
    competition_column = next(
        (column for column in ("competition", "competition_code") if column in history_rows.columns),
        None,
    )
    if competition_column:
        competitions = history_rows[competition_column].fillna("UNKNOWN").astype(str)
    else:
        competitions = pd.Series(["UNKNOWN"] * row_count)

    coverage = []
    for competition in competitions.drop_duplicates().tolist():
        indexes = competitions[competitions == competition].index
        rows = feature_rows.loc[indexes]
        home_seen = pd.to_numeric(rows.get("home_matches_seen", 0), errors="coerce")
        away_seen = pd.to_numeric(rows.get("away_matches_seen", 0), errors="coerce")
        h2h_seen = pd.to_numeric(rows.get("h2h_match_count", 0), errors="coerce")
        if not isinstance(home_seen, pd.Series):
            home_seen = pd.Series([home_seen] * len(rows), index=rows.index)
        if not isinstance(away_seen, pd.Series):
            away_seen = pd.Series([away_seen] * len(rows), index=rows.index)
        if not isinstance(h2h_seen, pd.Series):
            h2h_seen = pd.Series([h2h_seen] * len(rows), index=rows.index)

        fixture_count = len(rows)
        coverage.append({
            "competition": competition,
            "fixtures": fixture_count,
            "home_history_pct": round(float((home_seen.fillna(0) > 0).mean() * 100), 1),
            "away_history_pct": round(float((away_seen.fillna(0) > 0).mean() * 100), 1),
            "home_three_plus_pct": round(float((home_seen.fillna(0) >= 3).mean() * 100), 1),
            "away_three_plus_pct": round(float((away_seen.fillna(0) >= 3).mean() * 100), 1),
            "h2h_history_pct": round(float((h2h_seen.fillna(0) > 0).mean() * 100), 1),
            "avg_home_matches_seen": round(float(home_seen.fillna(0).mean()), 2),
            "avg_away_matches_seen": round(float(away_seen.fillna(0).mean()), 2),
        })

    return coverage


def build_fixture_features(home_team, away_team, model_context):
    history = (model_context or {}).get("history")
    lookback = (model_context or {}).get("lookback", 8)
    league_home_goals = float((model_context or {}).get("league_home_goals", 1.4))
    league_away_goals = float((model_context or {}).get("league_away_goals", 1.1))
    feature_columns = (model_context or {}).get("feature_columns")

    if history is None or history.empty:
        row = _build_feature_row(
            home_team,
            away_team,
            {},
            {},
            {"home_goals": league_home_goals, "away_goals": league_away_goals},
            lookback,
            None,
        )
        return pd.DataFrame([row], columns=feature_columns)

    context = model_context if isinstance(model_context, dict) else {}
    team_profiles = context.get("team_profiles")
    h2h_profiles = context.get("h2h_profiles")
    elo_ratings = context.get("elo_ratings") or {}
    # Lazily construct fallback profiles once per mutable model context. Avoid
    # rebuilding full history profiles for every fixture in a batch when callers
    # supply legacy contexts without precomputed profile dictionaries.
    if team_profiles is None or h2h_profiles is None:
        team_profiles, h2h_profiles = _build_profiles_from_history(history)
        context["team_profiles"] = team_profiles
        context["h2h_profiles"] = h2h_profiles
    elif not team_profiles or not h2h_profiles:
        # Empty dictionaries are valid (e.g. empty/filtered history); do not
        # repeatedly rebuild them for each prediction.
        team_profiles = team_profiles or {}
        h2h_profiles = h2h_profiles or {}

    # Index team profiles by normalized identity once per reusable context.
    # Older contexts may retain provider display names, which otherwise force
    # a linear scan for both teams on every fixture.
    if isinstance(model_context, dict) and team_profiles:
        normalized_team_profiles = model_context.get("_normalized_team_profiles")
        if normalized_team_profiles is None:
            normalized_team_profiles = {}
            for name, profile in team_profiles.items():
                normalized_name = _normalize_team_lookup_value(name)
                if normalized_name:
                    normalized_team_profiles.setdefault(normalized_name, profile)
            model_context["_normalized_team_profiles"] = normalized_team_profiles
        team_profiles = normalized_team_profiles

    # Convert legacy/provider-display H2H keys to normalized pair keys once
    # per reusable context. This prevents _build_feature_row from scanning
    # the entire legacy H2H mapping for every fixture.
    if isinstance(model_context, dict) and h2h_profiles:
        normalized_h2h = model_context.get("_normalized_h2h_profiles")
        if normalized_h2h is None:
            normalized_h2h = {}
            for pair, matches in h2h_profiles.items():
                if len(pair) != 2:
                    continue
                normalized_pair = tuple(sorted(
                    _normalize_team_lookup_value(name) for name in pair
                ))
                normalized_h2h.setdefault(normalized_pair, []).extend(matches or [])
            model_context["_normalized_h2h_profiles"] = normalized_h2h
        h2h_profiles = normalized_h2h

    current_date = None
    if "utc_date" in history.columns and not history["utc_date"].isna().all():
        current_date = history["utc_date"].max()

    row = _build_feature_row(
        home_team,
        away_team,
        team_profiles,
        h2h_profiles,
        {"home_goals": league_home_goals, "away_goals": league_away_goals},
        lookback,
        current_date,
        elo_ratings,
        summary_cache=context.setdefault("_team_summary_cache", {}),
    )
    return pd.DataFrame([row], columns=feature_columns)


def _estimate_goal_rate_bias(actual, predicted, min_samples=20, shrink=0.65, limit=0.35):
    """Return a conservative residual correction from a chronological holdout."""
    actual = np.asarray(actual, dtype=float).reshape(-1)
    predicted = np.asarray(predicted, dtype=float).reshape(-1)
    if actual.size != predicted.size or actual.size < min_samples:
        return 0.0
    valid = np.isfinite(actual) & np.isfinite(predicted)
    if int(valid.sum()) < min_samples:
        return 0.0
    residual = actual[valid] - predicted[valid]
    return float(np.clip(np.mean(residual) * shrink, -limit, limit))


def train_models(X, y_home, y_away, sample_weight=None):
    """
    Trains two Poisson XGBoost regressors for home and away goals.
    Falls back to RandomForest if xgboost is not installed.

    Goals are count data (0,1,2,...); XGBoost's 'count:poisson' objective
    models the discrete Poisson distribution directly, unlike RandomForest
    which regresses to the mean and destroys the count distribution.
    """
    label_encoder = None
    X_train = X.copy()

    if "home_team" in X_train.columns and X_train["home_team"].dtype == object:
        label_encoder = LabelEncoder()
        unique = pd.concat([X_train["home_team"], X_train["away_team"]]).unique()
        label_encoder.fit(unique)
        X_train["home_team"] = label_encoder.transform(X_train["home_team"])
        X_train["away_team"] = label_encoder.transform(X_train["away_team"])

    X_numeric = X_train.select_dtypes(include=[np.number])
    non_numeric = [c for c in X_train.columns if c not in X_numeric.columns]
    if non_numeric:
        X_numeric = pd.get_dummies(X_train, columns=non_numeric, dummy_na=False)

    X_numeric = X_numeric.fillna(0)
    sample_weight = None if sample_weight is None else np.asarray(sample_weight, dtype=float)
    n = len(X_numeric)

    # ── Expanding-window validation ───────────────────────────────────────
    # Keep each validation block strictly after its training block. The prior
    # fold arithmetic produced zero folds for 100–199 rows and swallowed all
    # failures, making the reported quality opaque.
    try:
        import xgboost as _xgb
        from sklearn.metrics import mean_absolute_error as _mae
        if n >= 120:
            fold_count = min(4, max(1, n // 250))
            initial_train = max(80, int(n * 0.60))
            remaining = n - initial_train
            block_size = max(1, remaining // fold_count)
            wf_metrics = []
            for fold in range(fold_count):
                train_end = initial_train + fold * block_size
                valid_start = train_end
                valid_end = n if fold == fold_count - 1 else min(n, valid_start + block_size)
                if valid_end <= valid_start:
                    continue
                mh = _xgb.XGBRegressor(
                    n_estimators=220, objective="count:poisson", max_depth=4,
                    learning_rate=0.035, min_child_weight=3, subsample=0.85,
                    colsample_bytree=0.85, reg_lambda=2.0, random_state=42, n_jobs=-1,
                )
                ma = _xgb.XGBRegressor(
                    n_estimators=220, objective="count:poisson", max_depth=4,
                    learning_rate=0.035, min_child_weight=3, subsample=0.85,
                    colsample_bytree=0.85, reg_lambda=2.0, random_state=42, n_jobs=-1,
                )
                mh.fit(X_numeric.iloc[:train_end], y_home.iloc[:train_end])
                ma.fit(X_numeric.iloc[:train_end], y_away.iloc[:train_end])
                mae_h = _mae(y_home.iloc[valid_start:valid_end], mh.predict(X_numeric.iloc[valid_start:valid_end]))
                mae_a = _mae(y_away.iloc[valid_start:valid_end], ma.predict(X_numeric.iloc[valid_start:valid_end]))
                baseline_h = _mae(y_home.iloc[valid_start:valid_end], np.repeat(y_home.iloc[:train_end].mean(), valid_end-valid_start))
                baseline_a = _mae(y_away.iloc[valid_start:valid_end], np.repeat(y_away.iloc[:train_end].mean(), valid_end-valid_start))
                wf_metrics.append((mae_h, mae_a, baseline_h, baseline_a))
            if wf_metrics:
                avg_h = float(np.mean([m[0] for m in wf_metrics]))
                avg_a = float(np.mean([m[1] for m in wf_metrics]))
                base_h = float(np.mean([m[2] for m in wf_metrics]))
                base_a = float(np.mean([m[3] for m in wf_metrics]))
                logger.info(
                    "WALK_FORWARD folds=%d model_mae_home=%.3f model_mae_away=%.3f "
                    "baseline_mae_home=%.3f baseline_mae_away=%.3f",
                    len(wf_metrics), avg_h, avg_a, base_h, base_a,
                )
    except Exception as exc:
        logger.warning("Walk-forward validation skipped: %s", exc)

    # Full training on 80/20 split (for calibration + final model)
    split_index = max(1, int(n * 0.8))
    if n < 10:
        X_tr, X_te = X_numeric, X_numeric
        yh_tr, yh_te = y_home, y_home
        ya_tr, ya_te = y_away, y_away
        sw_tr = sample_weight
    else:
        X_tr, X_te = X_numeric.iloc[:split_index], X_numeric.iloc[split_index:]
        yh_tr, yh_te = y_home.iloc[:split_index], y_home.iloc[split_index:]
        ya_tr, ya_te = y_away.iloc[:split_index], y_away.iloc[split_index:]
        sw_tr = sample_weight[:split_index] if sample_weight is not None else None

    # XGBoost with Poisson objective — models discrete count data correctly.
    # Falls back to RandomForest if xgboost isn't available.
    try:
        import xgboost as xgb
        model_home = xgb.XGBRegressor(
            n_estimators=420,
            objective="count:poisson",
            max_depth=4,
            learning_rate=0.035,
            min_child_weight=3,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_lambda=2.0,
            random_state=42,
            n_jobs=-1,
        )
        model_away = xgb.XGBRegressor(
            n_estimators=300,
            objective="count:poisson",
            max_depth=6,
            learning_rate=0.05,
            subsample=1.0,
            colsample_bytree=1.0,
            random_state=42,
            n_jobs=-1,
        )
        model_home.fit(X_tr, yh_tr, sample_weight=sw_tr)
        model_away.fit(X_tr, ya_tr, sample_weight=sw_tr)
        kind = "XGBoost(count:poisson)"
    except ImportError:
        model_home = RandomForestRegressor(
            n_estimators=420, random_state=42, min_samples_leaf=4,
            max_features=0.85, n_jobs=-1,
        )
        model_away = RandomForestRegressor(
            n_estimators=420, random_state=42, min_samples_leaf=4,
            max_features=0.85, n_jobs=-1,
        )
        model_home.fit(X_tr, yh_tr, sample_weight=sw_tr)
        model_away.fit(X_tr, ya_tr, sample_weight=sw_tr)
        kind = "RandomForest(fallback)"

    # quick metrics (best-effort)
    try:
        home_rmse = np.sqrt(mean_squared_error(yh_te, model_home.predict(X_te)))
        away_rmse = np.sqrt(mean_squared_error(ya_te, model_away.predict(X_te)))
    except Exception:
        home_rmse = away_rmse = None

    logger.info(f" Trained models [{kind}]; home_rmse={home_rmse}, away_rmse={away_rmse}")

    # ── Probability calibration ───────────────────────────────────────────
    # Maps Poisson-derived P(home/draw/away) → true probabilities using
    # isotonic regression, so "61%" actually means 61% chance, not just
    # "61 confidence points." Fitted on the validation set.
    calibrator = None
    try:
        from sklearn.isotonic import IsotonicRegression
        from math import exp, factorial as _fac
        ph_val = np.clip(model_home.predict(X_te), 0.1, 6)
        pa_val = np.clip(model_away.predict(X_te), 0.1, 6)
        pred_probs = {"H": [], "D": [], "A": []}
        actuals = {"H": [], "D": [], "A": []}
        for i in range(len(ph_val)):
            rh, ra = float(ph_val[i]), float(pa_val[i])
            p_h = p_d = p_a = 0.0
            for hg in range(0, 7):
                phg = exp(-rh) * (rh ** hg) / _fac(hg)
                for ag in range(0, 7):
                    pag = exp(-ra) * (ra ** ag) / _fac(ag)
                    jp = phg * pag
                    if hg > ag: p_h += jp
                    elif hg == ag: p_d += jp
                    else: p_a += jp
            pred_probs["H"].append(p_h); pred_probs["D"].append(p_d); pred_probs["A"].append(p_a)
            hg_a, ag_a = int(yh_te.iloc[i]), int(ya_te.iloc[i])
            if hg_a > ag_a: actuals["H"].append(1); actuals["D"].append(0); actuals["A"].append(0)
            elif hg_a == ag_a: actuals["H"].append(0); actuals["D"].append(1); actuals["A"].append(0)
            else: actuals["H"].append(0); actuals["D"].append(0); actuals["A"].append(1)
        calibrator = {}
        for mkt in ("H", "D", "A"):
            if len(set(pred_probs[mkt])) > 5:
                iso = IsotonicRegression(out_of_bounds="clip", y_min=0.01, y_max=0.99)
                idx = sorted(range(len(pred_probs[mkt])), key=lambda j: pred_probs[mkt][j])
                iso.fit([pred_probs[mkt][j] for j in idx], [actuals[mkt][j] for j in idx])
                calibrator[mkt] = iso
        logger.info(f" Calibrator fitted: {len(calibrator)}/3 markets")
    except Exception as e:
        logger.warning(f" Calibration skipped: {e}")

    # Estimate systematic goal-rate error on the chronological holdout.
    # This is an empirical residual correction, not a fixed goal bonus. Shrink
    # it and cap it so small/noisy samples cannot materially distort forecasts.
    goal_bias_home = goal_bias_away = 0.0
    try:
        if len(X_te) >= 20:
            predicted_home_holdout = np.asarray(model_home.predict(X_te), dtype=float)
            predicted_away_holdout = np.asarray(model_away.predict(X_te), dtype=float)
            residual_home = np.asarray(yh_te, dtype=float) - predicted_home_holdout
            residual_away = np.asarray(ya_te, dtype=float) - predicted_away_holdout
            goal_bias_home = _estimate_goal_rate_bias(yh_te, predicted_home_holdout)
            goal_bias_away = _estimate_goal_rate_bias(ya_te, predicted_away_holdout)
            logger.info(
                "GOAL_RATE_CALIBRATION holdout=%d home_bias=%.3f away_bias=%.3f "
                "home_residual_sd=%.3f away_residual_sd=%.3f",
                len(X_te), goal_bias_home, goal_bias_away,
                float(np.std(residual_home)), float(np.std(residual_away)),
            )
        else:
            logger.info("GOAL_RATE_CALIBRATION skipped: holdout=%d (need 20)", len(X_te))
    except Exception as exc:
        logger.warning("Goal-rate residual calibration skipped: %s", exc)

    calibrator = calibrator or {}
    calibrator["_goal_bias_home"] = goal_bias_home
    calibrator["_goal_bias_away"] = goal_bias_away

    # ── SHAP feature importance ──────────────────────────────────────────
    try:
        import shap
        explainer = shap.TreeExplainer(model_home)
        shap_values = explainer.shap_values(X_te.iloc[:100])
        importance = np.abs(shap_values).mean(axis=0)
        top = sorted(zip(X_te.columns, importance), key=lambda x: -x[1])[:15]
        logger.info(f" SHAP top features: {' | '.join(f'{name}={value:.3f}' for name,value in top)}")
    except Exception as e:
        logger.info(f" SHAP skipped ({e})")

    # Keep the chronological holdout for evaluation/calibration, then refit
    # the deployed estimators on all available history.
    model_home.fit(X_numeric, y_home, sample_weight=sample_weight)
    model_away.fit(X_numeric, y_away, sample_weight=sample_weight)
    return model_home, model_away, label_encoder, calibrator


def train_competition_models(training_df, lookback=8):
    X, y_home, y_away, model_context = build_training_features(training_df, lookback=lookback)
    sample_weight = np.linspace(0.35, 1.0, num=len(X)) if len(X) else None
    model_home, model_away, _, calibrator = train_models(X, y_home, y_away, sample_weight=sample_weight)
    model_context["calibrator"] = calibrator
    # Identifies this training run, so readers can tell a reload of the same
    # model from a retrained one (unpickling always yields a new object).
    model_context["trained_at"] = time.time()
    model_context["goal_bias_home"] = float(calibrator.get("_goal_bias_home", 0.0))
    model_context["goal_bias_away"] = float(calibrator.get("_goal_bias_away", 0.0))
    return model_home, model_away, model_context


def team_profiles_cache_key(competition_code):
    return f"team_profiles::{competition_code}"


def _store_team_profiles(competition_code, bundle):
    """
    Persist just the lightweight team_profiles dict to the shared (Postgres)
    cache. The full model bundle stays in the machine-local file cache, but
    recent form only needs team_profiles — and on Fly the web machine and the
    cron machine don't share a filesystem, so this shared copy is what lets the
    web machine serve recent form.
    """
    try:
        if not bundle or len(bundle) < 3 or not isinstance(bundle[2], dict):
            return
        profiles = bundle[2].get("team_profiles")
        if profiles:
            # 2-day timeout so a single missed warmform run doesn't blank form;
            # refreshed daily by the warmform job and whenever models are built.
            cache.set(team_profiles_cache_key(competition_code), profiles, timeout=60 * 60 * 48)
    except Exception as e:
        logger.warning(f" Could not store team_profiles for {competition_code}: {e}")


def parse_kickoff_at(utc_date):
    """Aware kick-off datetime from a feed's utcDate, or None for a date only.

    Feeds without a clock send a bare date, and the UK CSV fills a missing
    time with midnight UTC; neither is a real kick-off.
    """
    value = str(utc_date or "").strip()
    if "T" not in value or value.endswith("T00:00:00Z"):
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo is not None else None


def get_team_recent_form(team_name, competition_code, limit=5):
    """Return list of recent result letters oldest→newest, e.g. ['W','D','L','W','W']."""
    team_profiles = None

    # 1) Shared Postgres cache — works across machines (web vs cron on Fly)
    try:
        from .cache_memo import memo_get
        team_profiles = memo_get(team_profiles_cache_key(competition_code))
    except Exception:
        team_profiles = None

    # 2) Fall back to the machine-local bundle (L1 registry, then file cache)
    if not team_profiles:
        bundle = _MODEL_REGISTRY.get(competition_code)
        if bundle is None:
            from django.core.cache import caches
            try:
                bundle = caches["model_cache"].get(model_cache_key(competition_code))
            except Exception:
                bundle = None
        if bundle and len(bundle) >= 3 and isinstance(bundle[2], dict):
            team_profiles = bundle[2].get("team_profiles", {})

    if not team_profiles:
        return []
    # Profiles are keyed by the canonical team key (see _build_profiles_from_history).
    profile = team_profiles.get(_normalize_team_lookup_value(team_name)) or team_profiles.get(team_name)
    if not profile:
        return []
    points = profile.get("overall_points", [])[-limit:]
    return ["W" if p == 3 else "D" if p == 1 else "L" for p in points]


# In-process model registry — survives for the lifetime of the gunicorn worker.
# Avoids file I/O and Redis on every request after the first load.
_MODEL_REGISTRY: dict = {}

# When each in-memory bundle was last confirmed against the shared file cache.
_MODEL_REGISTRY_CHECKED_AT = {}
# The web app re-reads the file cache this often, so models retrained by the
# nightly cron job reach the running site without a restart.
MODEL_REGISTRY_RECHECK_SECONDS = 60 * 60


def get_or_train_model_bundle(competition_code, force_refresh=False):
    from django.core.cache import caches
    from .request_context import in_web_request

    # L1 — in-process memory (instant, zero network)
    in_memory = _MODEL_REGISTRY.get(competition_code)
    if not force_refresh and in_memory is not None:
        # None means "never checked". Not 0: monotonic time counts from boot,
        # so on a machine up for under an hour 0 would look recent.
        checked_at = _MODEL_REGISTRY_CHECKED_AT.get(competition_code)
        if checked_at is not None and time.monotonic() - checked_at < MODEL_REGISTRY_RECHECK_SECONDS:
            return in_memory

    # L2 — file cache on disk (fast, survives request but not restart)
    model_store = caches["model_cache"]
    cache_key = model_cache_key(competition_code)
    if not force_refresh:
        try:
            cached_bundle = model_store.get(cache_key)
            if (
                isinstance(cached_bundle, tuple)
                and len(cached_bundle) == 3
                and isinstance(cached_bundle[2], dict)
                and "feature_columns" in cached_bundle[2]
                and "team_profiles" in cached_bundle[2]
            ):
                in_memory_stamp = (
                    in_memory[2].get("trained_at")
                    if isinstance(in_memory, tuple) and len(in_memory) == 3 and isinstance(in_memory[2], dict)
                    else None
                )
                if in_memory_stamp is not None and cached_bundle[2].get("trained_at") == in_memory_stamp:
                    # Same training run: keep the loaded object so memoised
                    # work keyed on it (market scores) stays valid.
                    cached_bundle = in_memory
                _MODEL_REGISTRY[competition_code] = cached_bundle
                _MODEL_REGISTRY_CHECKED_AT[competition_code] = time.monotonic()
                if cached_bundle is not in_memory:
                    _store_team_profiles(competition_code, cached_bundle)
                return cached_bundle
        except Exception as e:
            logger.warning(f" Could not read model bundle from file cache for {competition_code}: {e}")

    if not force_refresh and in_memory is not None:
        # File cache expired or unreadable: keep serving the loaded model.
        _MODEL_REGISTRY_CHECKED_AT[competition_code] = time.monotonic()
        return in_memory

    if in_web_request():
        # Training downloads several seasons and can take minutes; the single
        # web worker must never do it. The nightly cron job rebuilds models.
        logger.warning(
            "MODEL_NOT_READY competition=%s: no cached model; skipped inline training "
            "during a web request (run `manage.py run_task warmform`).",
            competition_code,
        )
        return None

    # L3 — train from scratch
    training_df = fetch_training_data_all_seasons(competition_code)
    if training_df.empty:
        return None

    bundle = train_competition_models(training_df)
    _MODEL_REGISTRY[competition_code] = bundle
    _MODEL_REGISTRY_CHECKED_AT[competition_code] = time.monotonic()
    try:
        model_store.set(cache_key, bundle, timeout=MODEL_CACHE_TIMEOUT)
    except Exception as e:
        logger.warning(f" Could not store model bundle in file cache for {competition_code}: {e}")
    _store_team_profiles(competition_code, bundle)
    return bundle


def _poisson_best_scoreline(home_rate, away_rate, seed=None):
    """Pick an integer scoreline from Poisson(λh)×Poisson(λa).

    seed='mode': most-likely score (accurate per-fixture, less variety).
    seed=<int>: deterministic weighted random (variety, same fixture = same pick).
    seed=None: pure random (different every run, for non-critical use)."""
    from math import exp, factorial as _fac
    scores, weights = [], []
    total = 0.0
    best, best_w = (0, 0), -1.0
    max_goals = min(12, max(6, int(math.ceil(max(float(home_rate), float(away_rate)) + 4))))
    for h in range(0, max_goals + 1):
        for a in range(0, max_goals + 1):
            p = float(exp(-home_rate) * (home_rate ** h) / _fac(h)) * \
                float(exp(-away_rate) * (away_rate ** a) / _fac(a))
            # Apply the same conservative Dixon-Coles correction used by the
            # correct-score probability endpoint.
            rho = -0.08
            if h == 0 and a == 0:
                p *= max(0.05, 1.0 - home_rate * away_rate * rho)
            elif h == 0 and a == 1:
                p *= max(0.05, 1.0 + home_rate * rho)
            elif h == 1 and a == 0:
                p *= max(0.05, 1.0 + away_rate * rho)
            elif h == 1 and a == 1:
                p *= max(0.05, 1.0 - rho)
            scores.append((h, a))
            weights.append(p)
            total += p
            if p > best_w:
                best_w, best = p, (h, a)

    if seed == "mode":
        return best

    import random as _random
    rng = _random.Random(seed) if seed is not None else _random
    r = rng.random() * total
    cumulative = 0.0
    for (h, a), w in zip(scores, weights):
        cumulative += w
        if r <= cumulative:
            return (h, a)
    return scores[-1]


def _scoreline_grid(home_rate, away_rate, rho=-0.08):
    """Normalised P(home=h, away=a), with the same Dixon-Coles low-score
    correction as _poisson_best_scoreline."""
    from math import exp, factorial as _fac
    home_rate = max(float(home_rate), 0.01)
    away_rate = max(float(away_rate), 0.01)
    max_goals = min(12, max(8, int(math.ceil(max(home_rate, away_rate) + 5))))
    grid = {}
    for h in range(max_goals + 1):
        ph = exp(-home_rate) * home_rate ** h / _fac(h)
        for a in range(max_goals + 1):
            p = ph * exp(-away_rate) * away_rate ** a / _fac(a)
            if h == 0 and a == 0:
                p *= max(0.05, 1.0 - home_rate * away_rate * rho)
            elif h == 0 and a == 1:
                p *= max(0.05, 1.0 + home_rate * rho)
            elif h == 1 and a == 0:
                p *= max(0.05, 1.0 + away_rate * rho)
            elif h == 1 and a == 1:
                p *= max(0.05, 1.0 - rho)
            grid[(h, a)] = p
    total = sum(grid.values()) or 1.0
    return {score: p / total for score, p in grid.items()}


def scoreline_outlook(home_rate, away_rate, calibrated=None):
    """The match prediction derived from expected goals.

    The tip is the outcome (H/D/A) with the highest probability, using the
    calibrated probabilities when the model has them. The displayed score is
    the most likely score *within that outcome*, so the score and the tip
    always agree. Taking the single most likely exact score instead (and
    reading the tip off it) turns most matches into 1-1, 1-0 or 0-0: with
    expected goals of 1-2 per side, each side's most likely tally is 0 or 1,
    so draws were tipped for ~60% of matches although they are the most
    likely outcome for only ~5%.

    Market flags come from probabilities too: Over 2.5 means P(3+ goals) is
    above one half, not that the single most likely score has 3 goals.
    """
    grid = _scoreline_grid(home_rate, away_rate)
    p_home = sum(p for (h, a), p in grid.items() if h > a)
    p_draw = sum(p for (h, a), p in grid.items() if h == a)
    p_away = max(0.0, 1.0 - p_home - p_draw)
    probs = {"H": p_home, "D": p_draw, "A": p_away}
    if calibrated:
        merged = {k: max(0.0, float(calibrated.get(k, probs[k]))) for k in probs}
        total = sum(merged.values())
        if total > 0:
            probs = {k: v / total for k, v in merged.items()}

    tip = max(("H", "D", "A"), key=lambda k: probs[k])
    in_outcome = {
        "H": lambda h, a: h > a,
        "D": lambda h, a: h == a,
        "A": lambda h, a: h < a,
    }[tip]
    score = max(
        (score for score in grid if in_outcome(*score)),
        key=lambda score: grid[score],
    )
    p_over_1_5 = sum(p for (h, a), p in grid.items() if h + a >= 2)
    p_over_2_5 = sum(p for (h, a), p in grid.items() if h + a >= 3)
    p_btts = sum(p for (h, a), p in grid.items() if h > 0 and a > 0)
    return {
        "tip": tip,
        "result": {"H": "Home Win", "D": "Draw", "A": "Away Win"}[tip],
        "home_goals": score[0],
        "away_goals": score[1],
        "probabilities": probs,
        "p_over_1_5": p_over_1_5,
        "p_over_2_5": p_over_2_5,
        "p_btts": p_btts,
    }


def predict_match_outcome(home_team, away_team, models, label_encoder=None):
    """
    Given home/away names, and tuple (model_home, model_away, maybe_features),
    returns (result_label, pred_home_goals, pred_away_goals)
    This version expects models to be (model_home, model_away, label_encoder_or_features)
    but we also accept a simpler (model_home, model_away, label_encoder).
    """
    model_home, model_away, model_extra = models

    # Build minimal input depending on what's expected by model
    # If model_extra is a LabelEncoder -> encode teams as integers
    if isinstance(model_extra, LabelEncoder) or label_encoder is not None:
        le = model_extra if isinstance(model_extra, LabelEncoder) else label_encoder
        try:
            home_enc = le.transform([home_team])[0]
            away_enc = le.transform([away_team])[0]
            X = np.array([[home_enc, away_enc]])
        except Exception:
            # unknown team -> fallback zeros
            X = np.array([[0, 0]])
    elif isinstance(model_extra, dict):
        X = build_fixture_features(home_team, away_team, model_extra).fillna(0)
    else:
        # If model expects numeric features (no encoder), try building row from model_extra (features DF)
        try:
            features_df = model_extra  # expected to be DataFrame with feature schema
            # safe-construct a row with means of team's features
            row = {}
            if isinstance(features_df, pd.DataFrame) and not features_df.empty:
                row["home_avg_scored"] = features_df.loc[features_df["home_team"] == home_team, "home_avg_scored"].mean() or 1.0
                row["home_avg_conceded"] = features_df.loc[features_df["home_team"] == home_team, "home_avg_conceded"].mean() or 1.0
                row["away_avg_scored"] = features_df.loc[features_df["away_team"] == away_team, "away_avg_scored"].mean() or 1.0
                row["away_avg_conceded"] = features_df.loc[features_df["away_team"] == away_team, "away_avg_conceded"].mean() or 1.0
                X = pd.DataFrame([row]).fillna(0)
            else:
                X = pd.DataFrame([[0, 0]], columns=["home_avg_scored", "home_avg_conceded"])
        except Exception:
            X = np.array([[0, 0]])

    # predict
    try:
        # if X is ndarray with 2 columns (home_enc, away_enc)
        if isinstance(X, np.ndarray):
            ph = model_home.predict(X)[0]
            pa = model_away.predict(X)[0]
        else:
            ph = model_home.predict(X)[0]
            pa = model_away.predict(X)[0]
    except Exception:
        # fallback
        ph = 1.0
        pa = 1.0

    # Keep raw float rates (Poisson λ).  Rounding to ints destroys the
    # distribution — real football sees clean sheets in ~30% of matches, but
    # int(round(x)) never produces 0 when the regression always outputs ≥ 0.6.
    raw_h = float(np.clip(ph, 0.1, 6))
    raw_a = float(np.clip(pa, 0.1, 6))

    # Apply only residual bias measured on a chronological holdout. No static
    # league/team bonus is introduced; absent or undersized holdouts mean zero.
    if isinstance(model_extra, dict):
        raw_h += float(np.clip(model_extra.get("goal_bias_home", 0.0), -0.35, 0.35))
        raw_a += float(np.clip(model_extra.get("goal_bias_away", 0.0), -0.35, 0.35))
        raw_h = float(np.clip(raw_h, 0.1, 6))
        raw_a = float(np.clip(raw_a, 0.1, 6))

    # ── Adaptive ELO blend ───────────────────────────────────────────────
    # When XGBoost disagrees strongly with ELO, blend in the ELO-based goal
    # expectation. Blend weight adapts to:
    #   (a) ELO gap magnitude — large gaps trust ELO more
    #   (b) League experience — promoted teams (0 matches) trust ELO more;
    #       established teams (30+ matches) let XGBoost take over
    if isinstance(model_extra, dict):
        elo_h = float(_lookup_normalized_team_value(
            model_extra.get("elo_ratings", {}), home_team, 1500
        ))
        elo_a = float(_lookup_normalized_team_value(
            model_extra.get("elo_ratings", {}), away_team, 1500
        ))
        elo_diff = elo_h - elo_a
        league_hg = float(model_extra.get("league_home_goals", 1.4))
        league_ag = float(model_extra.get("league_away_goals", 1.1))
        elo_exp_h = max(0.3, league_hg + elo_diff * 0.0035)
        elo_exp_a = max(0.3, league_ag - elo_diff * 0.0035)
        # Per-team experience modifier — promoted teams (0 matches) get more
        # ELO weight on THEIR goal prediction. Established teams trust XGBoost.
        home_profile = _lookup_normalized_team_value(
            model_extra.get("team_profiles", {}), home_team, {}
        )
        away_profile = _lookup_normalized_team_value(
            model_extra.get("team_profiles", {}), away_team, {}
        )
        h_exp = len(home_profile.get("overall_points", []))
        a_exp = len(away_profile.get("overall_points", []))
        w_h = min(0.85, abs(elo_diff) / 250) * max(0.4, 1.0 - h_exp / 80)
        w_a = min(0.85, abs(elo_diff) / 250) * max(0.4, 1.0 - a_exp / 80)
        raw_h = raw_h * (1 - w_h) + elo_exp_h * w_h
        raw_a = raw_a * (1 - w_a) + elo_exp_a * w_a

    # ── Apply probability calibrator if available ──────────────────────────
    calibrated = None
    if isinstance(model_extra, dict):
        cal = model_extra.get("calibrator")
        if cal:
            from math import exp, factorial as _fac
            p_h = p_d = p_a = 0.0
            for hg in range(0, 7):
                phg = exp(-raw_h) * (raw_h ** hg) / _fac(hg)
                for ag in range(0, 7):
                    pag = exp(-raw_a) * (raw_a ** ag) / _fac(ag)
                    jp = phg * pag
                    if hg > ag: p_h += jp
                    elif hg == ag: p_d += jp
                    else: p_a += jp
            calibrated = {
                "H": float(cal["H"].predict([p_h])[0]) if "H" in cal else p_h,
                "D": float(cal["D"].predict([p_d])[0]) if "D" in cal else p_d,
                "A": float(cal["A"].predict([p_a])[0]) if "A" in cal else p_a,
            }

    outlook = scoreline_outlook(raw_h, raw_a, calibrated)
    return outlook["result"], outlook["home_goals"], outlook["away_goals"], raw_h, raw_a, calibrated


# ---------- saving predictions (compatibility with tasks.py) ----------

# Import models here to avoid circular import when this module is imported by Django startup code
try:
    from .models import MatchPrediction, TopPick, MatchOdds, SlipBatch
except Exception:
    # If models are not importable (e.g., during unit tests), define placeholders
    MatchPrediction = None
    TopPick = None
    MatchOdds = None
    SlipBatch = None


def canonical_fixture_match_id(competition_code, match_date, home_team, away_team):
    """Stable DB identity for one fixture, independent of provider match IDs."""
    import hashlib

    identity = "|".join((
        str(competition_code or "").strip().casefold(),
        str(match_date or "")[:10],
        _normalize_team_lookup_value(home_team),
        _normalize_team_lookup_value(away_team),
    ))
    return "fx:" + hashlib.sha256(identity.encode("utf-8")).hexdigest()[:46]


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
    from .team_names import KENYA_TEAM_CODES
    candidate = KENYA_TEAM_CODES.get(candidate, candidate)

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


def fixture_identity_key(match_date, home_team, away_team, competition_code=None):
    """Provider-independent identity of one real-world fixture.

    Providers disagree on both team spellings ("Manchester United FC",
    "Man United", "Man Utd") and competition labels for the same match. The
    identity is therefore the match date plus each team resolved through
    cached provider metadata and the display aliases, deliberately without
    the competition: the same two clubs never meet twice on one date.
    """
    def team_key(name):
        meta = get_team_metadata(name, competition_code) or {}
        display = normalize_display_team_name(
            meta.get("shortName"), fallback=name, max_length=100,
        )
        return _normalize_team_lookup_value(display)

    return (str(match_date or "")[:10], team_key(home_team), team_key(away_team))


def _fixture_row_completeness(row):
    has_score = (
        getattr(row, "actual_home_goals", None) is not None
        and getattr(row, "actual_away_goals", None) is not None
    )
    status = str(getattr(row, "status", "") or "").upper()
    return (has_score, status in {"FINISHED", "AWARDED"})


def dedupe_fixture_rows(rows, key=None):
    """Collapse prediction rows that describe the same fixture.

    Order follows each fixture's first appearance. Within a group the row
    carrying a settled result wins (so results/accuracy are never hidden),
    otherwise the first row in the given order is kept.
    """
    if key is None:
        rows = list(rows)
        # One query for every team's metadata instead of one per team.
        from .constants import prefetch_team_metadata
        prefetch_team_metadata(
            name for row in rows for name in (row.home_team, row.away_team)
        )
        key = lambda row: fixture_identity_key(
            row.match_date, row.home_team, row.away_team, row.competition,
        )
    chosen = {}
    order = []
    for row in rows:
        fixture_key = key(row)
        current = chosen.get(fixture_key)
        if current is None:
            chosen[fixture_key] = row
            order.append(fixture_key)
        elif _fixture_row_completeness(row) > _fixture_row_completeness(current):
            chosen[fixture_key] = row
    return [chosen[fixture_key] for fixture_key in order]


def save_predictions(matches, model_home=None, model_away=None, le=None, match_date=None, competition_code=None, actual_result_map=None):
    """
    Backwards-compatible save_predictions used by your tasks.py:
      - matches: list of API match objects (expected keys: homeTeam, awayTeam, id, utcDate)
      - model_home/model_away: models trained on X where X was label-encoded with LabelEncoder le
      - le: LabelEncoder used for team encoding
      - match_date, competition_code: used for DB fields
      - actual_result_map: optional dict keyed by (home, away)
    Returns list of MatchPrediction instances (or dicts if models unavailable)
    """
    saved = []
    # If we don't have Django models available (e.g., during test), return structured dicts
    use_db = MatchPrediction is not None
    # match_date -> {fixture identity: stored row}, loaded once per date.
    same_day_identities = {}

    for match in matches:
        try:
            home = match["homeTeam"]["name"]
            away = match["awayTeam"]["name"]
            utc = match.get("utcDate", None)
            mdate = match_date or (utc[:10] if utc else None)
            competition = competition_code or match.get("competition")
            canonical_id = canonical_fixture_match_id(competition, mdate, home, away)

            # Existing forecasts may be refreshed when newer inputs become available.
            existing_obj = None
            if use_db:
                existing_obj = MatchPrediction.objects.filter(match_id=canonical_id).first()
                if existing_obj is None:
                    rows = MatchPrediction.objects.filter(
                        competition=competition, match_date=mdate,
                    ).order_by("pk")
                    normalized_home = _normalize_team_lookup_value(home)
                    normalized_away = _normalize_team_lookup_value(away)
                    existing_obj = next((
                        row for row in rows
                        if _normalize_team_lookup_value(row.home_team) == normalized_home
                        and _normalize_team_lookup_value(row.away_team) == normalized_away
                    ), None)
                if existing_obj is None:
                    # Another provider may already have stored this fixture
                    # under a different competition label or team alias.
                    # Keep that row untouched instead of inserting a second
                    # prediction for the same real-world match.
                    identity = fixture_identity_key(mdate, home, away, competition)
                    if mdate not in same_day_identities:
                        same_day_identities[mdate] = {}
                        for row in MatchPrediction.objects.filter(match_date=mdate).order_by("pk"):
                            same_day_identities[mdate].setdefault(
                                fixture_identity_key(
                                    row.match_date, row.home_team, row.away_team, row.competition,
                                ),
                                row,
                            )
                    cross_provider_obj = same_day_identities[mdate].get(identity)
                    if cross_provider_obj is not None:
                        saved.append(cross_provider_obj)
                        continue

            # Finished/awarded forecasts are immutable snapshots. Avoid running
            # inference for them and never replace the prediction used for evaluation.
            if existing_obj is not None and str(existing_obj.status or "").upper() in {"FINISHED", "AWARDED"}:
                saved.append(existing_obj)
                continue

            # If models provided: prepare input for prediction
            predicted_home_rate = None
            predicted_away_rate = None
            if (model_home is not None) and (model_away is not None):
                if isinstance(le, dict):
                    _, predicted_home_goals, predicted_away_goals, predicted_home_rate, predicted_away_rate, _calib = \
                        predict_match_outcome(home, away, (model_home, model_away, le))
                elif le is not None:
                    try:
                        input_df = pd.DataFrame({"home_team": [home], "away_team": [away]})
                        input_df["home_team"] = le.transform(input_df["home_team"])
                        input_df["away_team"] = le.transform(input_df["away_team"])
                    except Exception:
                        logger.warning(f" Unknown team(s) {home} / {away} for encoder; skipping")
                        continue

                    try:
                        predicted_home_rate = float(model_home.predict(input_df)[0])
                        predicted_away_rate = float(model_away.predict(input_df)[0])
                    except Exception:
                        predicted_home_rate = 1.0
                        predicted_away_rate = 1.0

                    _outlook = scoreline_outlook(predicted_home_rate, predicted_away_rate)
                    predicted_home_goals = _outlook["home_goals"]
                    predicted_away_goals = _outlook["away_goals"]
                else:
                    _, predicted_home_goals, predicted_away_goals, predicted_home_rate, predicted_away_rate, _calib = \
                        predict_match_outcome(home, away, (model_home, model_away, None))
            else:
                # No models supplied -> try to read existing predictions in match
                predicted_home_goals = int(match.get("predicted_home_goals", 0))
                predicted_away_goals = int(match.get("predicted_away_goals", 0))

            # classify predicted result & markets
            if predicted_home_goals > predicted_away_goals:
                predicted_result = "Home"
            elif predicted_away_goals > predicted_home_goals:
                predicted_result = "Away"
            else:
                predicted_result = "Draw"

            if predicted_home_rate is not None and predicted_away_rate is not None:
                # Markets from probabilities: the single displayed score is
                # nearly always low (1-0, 2-1), so reading Over 2.5 or GG off
                # it flagged Over 2.5 for only ~7% of matches.
                _markets = scoreline_outlook(predicted_home_rate, predicted_away_rate)
                market_over_1_5 = _markets["p_over_1_5"] > 0.5
                market_over_2_5 = _markets["p_over_2_5"] > 0.5
                market_gg = _markets["p_btts"] > 0.5
            else:
                total_goals = predicted_home_goals + predicted_away_goals
                market_over_1_5 = total_goals >= 2
                market_over_2_5 = total_goals >= 3
                market_gg = predicted_home_goals > 0 and predicted_away_goals > 0
            market_under_1_5 = not market_over_1_5
            market_under_2_5 = not market_over_2_5
            market_nogg = not market_gg

            # optional: odds placeholders (left None unless odds fetcher sets them)
            odds_home = None
            odds_draw = None
            odds_away = None

            if use_db:
                incoming_status = match.get("status")
                saved_status = (
                    "FINISHED" if incoming_status in {"FINISHED", "AWARDED"}
                    else incoming_status or "TIMED"
                )

                prediction_fields = {
                    "match_date": mdate, "competition": competition,
                    "home_team": home, "away_team": away,
                    "predicted_home_goals": predicted_home_goals,
                    "predicted_away_goals": predicted_away_goals,
                    "predicted_home_rate": predicted_home_rate,
                    "predicted_away_rate": predicted_away_rate,
                    "predicted_result": predicted_result,
                    "market_over_1_5": market_over_1_5,
                    "market_over_2_5": market_over_2_5,
                    "market_under_1_5": market_under_1_5,
                    "market_under_2_5": market_under_2_5,
                    "market_gg": market_gg, "market_nogg": market_nogg,
                    "status": saved_status,
                }
                if match.get("_source_provider"):
                    prediction_fields["source_provider"] = match["_source_provider"]
                kickoff_at = parse_kickoff_at(utc)
                if kickoff_at:
                    prediction_fields["kickoff_at"] = kickoff_at
                if existing_obj is not None and existing_obj.status not in {"FINISHED", "AWARDED"}:
                    obj = existing_obj
                    for field, value in prediction_fields.items():
                        setattr(obj, field, value)
                    obj.match_id = canonical_id
                    obj.save()
                    created = False
                elif existing_obj is not None:
                    obj, created = existing_obj, False
                else:
                    obj, created = MatchPrediction.objects.get_or_create(
                        match_id=canonical_id, defaults=prediction_fields,
                    )
                    if not created and obj.status not in {"FINISHED", "AWARDED"}:
                        for field, value in prediction_fields.items():
                            setattr(obj, field, value)
                        obj.save()
                if mdate in same_day_identities:
                    same_day_identities[mdate].setdefault(
                        fixture_identity_key(mdate, home, away, competition), obj,
                    )
                # If actual_result_map provided and contains this fixture, update actuals & accuracy
                if actual_result_map:
                    key = (home, away)
                    v = actual_result_map.get(key)
                    if v:
                        obj.actual_home_goals = v.get("actual_home_goals", None)
                        obj.actual_away_goals = v.get("actual_away_goals", None)
                        # compute accuracy if predicted present
                        if obj.actual_home_goals is not None and obj.predicted_home_goals is not None:
                            predicted_res = "Home" if obj.predicted_home_goals > obj.predicted_away_goals else "Away" if obj.predicted_home_goals < obj.predicted_away_goals else "Draw"
                            actual_res = "Home" if obj.actual_home_goals > obj.actual_away_goals else "Away" if obj.actual_home_goals < obj.actual_away_goals else "Draw"
                            obj.is_accurate = (predicted_res == actual_res)
                            obj.status = "FINISHED"
                        obj.save()

                saved.append(obj)
            else:
                # return dict representation (helpful in tests)
                saved.append({
                    "match_id": canonical_id,
                    "match_date": mdate,
                    "competition": competition_code or match.get("competition"),
                    "home_team": home,
                    "away_team": away,
                    "predicted_home_goals": predicted_home_goals,
                    "predicted_away_goals": predicted_away_goals,
                    "predicted_result": predicted_result,
                    "markets": {
                        "over_1_5": market_over_1_5,
                        "over_2_5": market_over_2_5,
                        "gg": market_gg,
                    }
                })

        except Exception as e:
            logger.error(f" save_predictions failed for match {match}: {e}")
            continue

    return saved


# ---------- odds helpers (optional) ----------

def _normalize_apifootball_odds(payload):
    """Convert API-Football's fixture/bet schema to The Odds API's event schema."""
    if not isinstance(payload, dict) or payload.get("errors"):
        return []

    normalized = []
    for fixture in payload.get("response") or []:
        teams = fixture.get("teams") or {}
        home = (teams.get("home") or {}).get("name")
        away = (teams.get("away") or {}).get("name")
        if not home or not away:
            continue

        bookmaker_rows = []
        for bookmaker in fixture.get("bookmakers") or []:
            markets = []
            for bet in bookmaker.get("bets") or []:
                bet_name = str(bet.get("name") or "").strip().lower()
                values = bet.get("values") or []
                outcomes = [
                    {"name": str(value.get("value") or "").strip(), "price": value.get("odd")}
                    for value in values
                    if value.get("value") is not None and value.get("odd") is not None
                ]
                if not outcomes:
                    continue
                if bet_name in {"match winner", "1x2", "fulltime result", "match result"}:
                    for outcome in outcomes:
                        label = outcome["name"].strip().lower()
                        if label in {"home", "1"}:
                            outcome["name"] = home
                        elif label in {"away", "2"}:
                            outcome["name"] = away
                        elif label in {"draw", "x"}:
                            outcome["name"] = "Draw"
                    markets.append({"key": "h2h", "outcomes": outcomes})
                elif bet_name in {"goals over/under", "over/under", "total goals"}:
                    markets.append({"key": "over_under", "outcomes": outcomes})
                elif bet_name in {"both teams score", "both teams to score", "btts"}:
                    markets.append({"key": "btts", "outcomes": outcomes})
            if markets:
                bookmaker_rows.append({
                    "title": bookmaker.get("name") or "API-Football",
                    "markets": markets,
                })

        if bookmaker_rows:
            normalized.append({
                "id": str((fixture.get("fixture") or {}).get("id") or ""),
                "home_team": home,
                "away_team": away,
                "bookmakers": bookmaker_rows,
            })
    return normalized


def fetch_odds_for_date(
    odds_api_key=None,
    sport_key="soccer_epl",
    regions="uk,eu",
    markets="h2h,total",
    odds_format="decimal",
    match_date=None,
):
    """
    Fetch odds from The Odds API first, then API-Football when the primary
    feed is empty/unavailable. The fallback is date-scoped and cached because
    API-Football refreshes pre-match odds only every few hours.
    """
    primary_data = []
    primary_key = odds_api_key or ODDS_API_KEY
    if primary_key and sport_key and ODDS_PROVIDER == "the-odds-api":
        url = f"https://api.the-odds-api.com/v4/sports/{sport_key}/odds"
        params = {
            "apiKey": primary_key,
            "regions": regions,
            "markets": markets,
            "oddsFormat": odds_format,
        }
        data = _get_json(url, headers=None, params=params, retries=2)
        if isinstance(data, list):
            primary_data = data

    if not APIFOOTBALL_API_KEY:
        return primary_data

    target_date = str(match_date or timezone.localdate().isoformat())
    cache_key = f"odds_fallback_apifootball_{target_date}"
    cached = cache.get(cache_key)
    if cached is None:
        fallback_url = "https://v3.football.api-sports.io/odds"
        payload = _get_json(
            fallback_url,
            headers={"x-apisports-key": APIFOOTBALL_API_KEY},
            params={"date": target_date},
            retries=1,
        )
        normalized = _normalize_apifootball_odds(payload)
        # Cache only valid provider responses. Do not turn outages or
        # authentication failures into a three-hour negative cache.
        if isinstance(payload, dict) and not payload.get("errors"):
            cache.set(cache_key, normalized, timeout=60 * 60 * 3)
        cached = normalized

    # Keep primary prices first, but supplement fixtures missing from the
    # primary feed. Canonical team identities prevent duplicate provider rows.
    seen = {
        (
            _normalize_team_lookup_value(item.get("home_team") or item.get("home")) or "",
            _normalize_team_lookup_value(item.get("away_team") or item.get("away")) or "",
        )
        for item in primary_data
    }
    for item in cached or []:
        key = (
            _normalize_team_lookup_value(item.get("home_team")) or "",
            _normalize_team_lookup_value(item.get("away_team")) or "",
        )
        if key[0] and key[1] and key not in seen:
            primary_data.append(item)
            seen.add(key)

    return primary_data


def attach_odds_to_predictions(match_predictions, odds_list):
    """
    Given a queryset/list of MatchPrediction objects and odds_list (raw from provider),
    try to match by team names and attach best odds to MatchOdds model.
    """
    if not match_predictions or not odds_list:
        return 0
    if MatchPrediction is None:
        return 0

    updated = 0
    # basic name normalization helper
    def normalize(name):
        return _normalize_team_lookup_value(name) or str(name or "").lower().replace(".", "").replace("fc", "").strip()

    # Build mapping from normalized names to MatchPrediction(s)
    mp_map = {}
    for mp in match_predictions:
        key = (normalize(mp.home_team), normalize(mp.away_team))
        mp_map.setdefault(key, []).append(mp)

    for game in odds_list:
        # the_odds_api uses "home_team" & "away_team" fields
        home = game.get("home_team") or game.get("home")
        away = game.get("away_team") or game.get("away")
        if not home or not away:
            continue
        key = (normalize(home), normalize(away))
        mps = mp_map.get(key, [])
        if not mps:
            # try reverse key (some providers flip home/away naming)
            key_rev = (normalize(away), normalize(home))
            mps = mp_map.get(key_rev, [])

        if not mps:
            continue

        # get best bookmaker (first) with markets
        bookmakers = game.get("bookmakers", []) or game.get("bookmakers", [])
        bookmaker = bookmakers[0] if bookmakers else None
        if not bookmaker:
            continue

        markets = bookmaker.get("markets", []) if bookmaker else []
        # find h2h and over_under and btts
        for mp in mps:
            # create or update MatchOdds
            if MatchOdds:
                odds_obj, _ = MatchOdds.objects.get_or_create(
                    match=mp,
                    defaults={"market_sources": {}},
                )
            else:
                odds_obj = None

            for market in markets:
                key_m = market.get("key")
                outcomes = market.get("outcomes", [])
                if key_m == "h2h":
                    # outcomes: [{'name':teamname,'price':x}, {'name':'Draw','price':y}, ...]
                    for o in outcomes:
                        n = o.get("name", "").lower()
                        p = o.get("price")
                        if normalize(n) == normalize(mp.home_team) and odds_obj:
                            odds_obj.home_win = p
                        elif n == "draw" and odds_obj:
                            odds_obj.draw = p
                        elif normalize(n) == normalize(mp.away_team) and odds_obj:
                            odds_obj.away_win = p
                elif key_m in ("over_under", "total_goals"):
                    for o in outcomes:
                        nm = o.get("name", "")
                        p = o.get("price")
                        if "Over 2.5" in nm and odds_obj:
                            odds_obj.over_2_5 = p
                        if "Under 2.5" in nm and odds_obj:
                            odds_obj.under_2_5 = p
                elif key_m in ("btts", "both_to_score"):
                    for o in outcomes:
                        nm = o.get("name", "")
                        p = o.get("price")
                        if nm.lower() in ("yes", "y", "true") and odds_obj:
                            odds_obj.btts_yes = p
                        if nm.lower() in ("no", "n", "false") and odds_obj:
                            odds_obj.btts_no = p

            if odds_obj:
                odds_obj.bookmaker = bookmaker.get("title", "") if bookmaker else None
                if odds_obj.market_sources is None:
                    odds_obj.market_sources = {}
                odds_obj.save()
                updated += 1

    return updated


def _collect_top_pick_candidates(rank_limit=4):
    today = timezone.localdate()
    matches = MatchPrediction.objects.select_related("odds").filter(
        match_date__gte=today,
    ).exclude(status__in=["FINISHED", "POSTPONED", "CANCELLED"]).order_by("match_date", "pk")
    # One candidate set per real fixture, however many providers stored it.
    matches = dedupe_fixture_rows(matches)

    picks_by_date_candidates = defaultdict(list)
    model_bundles = {}

    for m in matches:
        competition_code = m.competition
        if competition_code not in model_bundles:
            model_bundles[competition_code] = get_or_train_model_bundle(competition_code)

        bundle = model_bundles.get(competition_code)
        if bundle is None or len(bundle) != 3:
            continue  # no model for this competition — skip, don't generate low-quality picks
        model_context = bundle[2] if isinstance(bundle[2], dict) else {}
        ranked_markets, _ = score_top_pick_markets(m, model_context)
        ranked_markets = [
            (market, confidence)
            for market, confidence in ranked_markets
            if market not in _EXCLUDED_TOP_PICK_MARKETS
        ]
        if not ranked_markets:
            continue

        try:
            odds_obj = m.odds
        except MatchOdds.DoesNotExist:
            odds_obj = None

        match_day = m.match_date.strftime("%Y-%m-%d")
        for rank_index, (market, confidence) in enumerate(ranked_markets[:rank_limit]):
            picks_by_date_candidates[match_day].append({
                "home_team": m.home_team,
                "away_team": m.away_team,
                "tip": market,
                "confidence": f"{confidence:.0f}",
                "confidence_value": float(confidence),
                "match_date": match_day,
                "odds": _market_odds_value(odds_obj, market),
                "rank_index": rank_index,
            })

    return picks_by_date_candidates


# ---------- top picks helpers ----------
def get_top_predictions(limit=10, variant=1, candidates_by_date=None):
    if candidates_by_date is None:
        picks_by_date_candidates = _collect_top_pick_candidates(rank_limit=4)
    else:
        picks_by_date_candidates = candidates_by_date
    market_caps = {
        "1": 3,
        "2": 3,
        "X": 2,
        "Over 2.5": 3,
        "GG": 2,
        "Any Team Over 1.5": 2,
        "Home Win Either Half": 2,
        "Away Win Either Half": 2,
        "Home Team Over 1.0": 2,
        "Away Team Over 1.0": 2,
    }

    picks_by_date = {}
    for date_str, candidates in picks_by_date_candidates.items():
        selected = []
        used_fixtures = set()
        market_counts = defaultdict(int)

        ordered_candidates = sorted(
            candidates,
            key=lambda item: (item["confidence_value"] - (item["rank_index"] * 4), -item["rank_index"]),
            reverse=True,
        )
        preferred_rank_floor = max(0, int(variant) - 1)
        variant_candidates = [item for item in ordered_candidates if item["rank_index"] >= preferred_rank_floor]
        if not variant_candidates:
            variant_candidates = ordered_candidates

        for candidate in variant_candidates:
            fixture_key = (candidate["home_team"], candidate["away_team"])
            market = candidate["tip"]
            if fixture_key in used_fixtures:
                continue
            if market_counts[market] >= market_caps.get(market, limit):
                continue
            selected.append(candidate)
            used_fixtures.add(fixture_key)
            market_counts[market] += 1
            if len(selected) >= limit:
                break

        if len(selected) < min(limit, len({(c["home_team"], c["away_team"]) for c in candidates})):
            for candidate in ordered_candidates:
                fixture_key = (candidate["home_team"], candidate["away_team"])
                if fixture_key in used_fixtures:
                    continue
                selected.append(candidate)
                used_fixtures.add(fixture_key)
                if len(selected) >= limit:
                    break

        picks_by_date[date_str] = [
            {
                "home_team": item["home_team"],
                "away_team": item["away_team"],
                "tip": item["tip"],
                "confidence": f"{item['confidence_value']:.0f}",
                "match_date": item["match_date"],
                "odds": item["odds"],
            }
            for item in sorted(selected, key=lambda x: x["confidence_value"], reverse=True)
        ]

    return picks_by_date


def get_running_bet_predictions(limit=10, candidates_by_date=None):
    base_predictions = get_top_predictions(limit=limit, variant=1, candidates_by_date=candidates_by_date)
    aggregated_candidates = []

    for date_str, picks in base_predictions.items():
        for pick in picks:
            aggregated_candidates.append({
                "home_team": pick["home_team"],
                "away_team": pick["away_team"],
                "tip": pick["tip"],
                "confidence": pick["confidence"],
                "confidence_value": float(pick.get("confidence") or 0),
                "match_date": pick["match_date"],
                "odds": pick.get("odds"),
            })

    aggregated_candidates.sort(
        key=lambda item: (item["confidence_value"], item["match_date"]),
        reverse=True,
    )
    selected = aggregated_candidates[:limit]

    grouped = defaultdict(list)
    for pick in selected:
        grouped[pick["match_date"]].append({
            "home_team": pick["home_team"],
            "away_team": pick["away_team"],
            "tip": pick["tip"],
            "confidence": pick["confidence"],
            "match_date": pick["match_date"],
            "odds": pick.get("odds"),
        })

    return dict(grouped)


def get_mshipi_predictions(limit=20, candidates_by_date=None):
    market_targets = [
        "1",
        "2",
        "X",
        "GG",
        "Over 2.5",
        "Any Team Over 1.5",
        "Home Win Either Half",
        "Away Win Either Half",
        "Home Team Over 1.0",
        "Away Team Over 1.0",
    ]
    market_caps = {
        "1": 3,
        "2": 3,
        "X": 2,
        "GG": 2,
        "Over 2.5": 3,
        "Any Team Over 1.5": 3,
        "Home Win Either Half": 2,
        "Away Win Either Half": 2,
        "Home Team Over 1.0": 2,
        "Away Team Over 1.0": 2,
    }
    if candidates_by_date is None:
        candidates_by_date = _collect_top_pick_candidates(rank_limit=6)
    aggregated_candidates = []

    for date_str, day_candidates in candidates_by_date.items():
        for candidate in day_candidates:
            aggregated_candidates.append({
                **candidate,
                "match_date": date_str,
                "confidence_value": float(candidate.get("confidence_value") or candidate.get("confidence") or 0),
            })

    ordered_candidates = sorted(
        aggregated_candidates,
        key=lambda item: (item["confidence_value"] - (item["rank_index"] * 3), item["match_date"]),
        reverse=True,
    )

    selected = []
    selected_fixture_keys = set()
    market_counts = defaultdict(int)

    # The TopPick database constraint permits one row per fixture/date/variant.
    # Keep market diversity, but never select the same fixture twice.
    for market in market_targets:
        for candidate in ordered_candidates:
            fixture_key = (
                candidate["match_date"],
                candidate["home_team"],
                candidate["away_team"],
            )
            if candidate["tip"] != market or fixture_key in selected_fixture_keys:
                continue
            selected.append(candidate)
            selected_fixture_keys.add(fixture_key)
            market_counts[market] += 1
            break

    for candidate in ordered_candidates:
        if len(selected) >= limit:
            break
        fixture_key = (
            candidate["match_date"],
            candidate["home_team"],
            candidate["away_team"],
        )
        if fixture_key in selected_fixture_keys:
            continue
        market = candidate["tip"]
        if market_counts[market] >= market_caps.get(market, 2):
            continue
        selected.append(candidate)
        selected_fixture_keys.add(fixture_key)
        market_counts[market] += 1

    if len(selected) < 20:
        logger.info("Mshipi not generated: %s/20 selections available", len(selected))
        return {}

    grouped = defaultdict(list)
    for candidate in sorted(selected[:20], key=lambda item: item["confidence_value"], reverse=True):
        grouped[candidate["match_date"]].append({
            "home_team": candidate["home_team"],
            "away_team": candidate["away_team"],
            "tip": candidate["tip"],
            "confidence": f"{candidate['confidence_value']:.0f}",
            "match_date": candidate["match_date"],
            "odds": candidate.get("odds"),
        })

    return dict(grouped)


def get_12_predictions(limit=12, candidates_by_date=None):
    """Build up to twelve unique 1/X2 win selections for today's Nairobi date."""
    today = timezone.localdate()
    today_key = today.strftime("%Y-%m-%d")
    if candidates_by_date is None:
        candidates_by_date = _collect_top_pick_candidates(rank_limit=12)
    candidates = []
    for date_str, day_candidates in candidates_by_date.items():
        if date_str != today_key:
            continue
        for candidate in day_candidates:
            if candidate.get("tip") not in {"1", "2"}:
                continue
            confidence = float(candidate.get("confidence_value") or candidate.get("confidence") or 0)
            candidates.append({**candidate, "match_date": today_key, "confidence_value": confidence})
    candidates.sort(key=lambda item: (item["confidence_value"], -item.get("rank_index", 0)), reverse=True)
    selected, seen = [], set()
    for candidate in candidates:
        key = (candidate["home_team"], candidate["away_team"])
        if key in seen:
            continue
        selected.append(candidate)
        seen.add(key)
        if len(selected) >= min(12, max(1, int(limit))):
            break
    if len(selected) < 12:
        logger.info("12 slip has %s/12 qualifying fixtures for %s", len(selected), today_key)
    if not selected:
        return {}
    return {today_key: [
        {
            "home_team": item["home_team"], "away_team": item["away_team"],
            "tip": item["tip"], "confidence": f"{item['confidence_value']:.0f}",
            "match_date": today_key, "odds": item.get("odds"),
        }
        for item in selected
    ]}


def get_daily_market_predictions(market, limit=12, candidates_by_date=None):
    """Return today's highest-confidence unique fixtures for one goal market."""
    today_key = timezone.localdate().strftime("%Y-%m-%d")
    if candidates_by_date is None:
        candidates_by_date = _collect_top_pick_candidates(rank_limit=12)
    candidates = []
    for date_str, day_candidates in candidates_by_date.items():
        if date_str != today_key:
            continue
        for candidate in day_candidates:
            if candidate.get("tip") != market:
                continue
            candidates.append({
                **candidate,
                "match_date": today_key,
                "confidence_value": float(candidate.get("confidence_value") or candidate.get("confidence") or 0),
            })
    candidates.sort(key=lambda item: item["confidence_value"], reverse=True)
    selected, seen = [], set()
    for item in candidates:
        key = (item["home_team"], item["away_team"])
        if key in seen:
            continue
        selected.append(item)
        seen.add(key)
        if len(selected) >= max(1, int(limit)):
            break
    if not selected:
        return {}
    return {today_key: [{
        "home_team": item["home_team"],
        "away_team": item["away_team"],
        "tip": market,
        "confidence": f"{item['confidence_value']:.0f}",
        "match_date": today_key,
        "odds": item.get("odds"),
    } for item in selected]}


# Top Picks tabs. Running Bet (3) and Mshipi (4) are accumulator batches;
# the rest are stored per match date.
TOP_PICK_VARIANTS = ("1", "2", "3", "4", "5", "6", "7", "8")
PER_DATE_TOP_PICK_VARIANTS = frozenset({"1", "2", "5", "6", "7", "8"})
HIGH_ODDS_TARGET = 30.0
HIGH_ODDS_MAX_LEGS = 15
HIGH_ODDS_MIN_LEG_PRICE = 1.20


def top_pick_generation_limit(variant):
    variant = str(variant)
    if variant == "4":
        return 20
    if variant == "8":
        return HIGH_ODDS_MAX_LEGS
    if variant in {"5", "6", "7"}:
        return 12
    return 10


_HIGH_ODDS_LOCKED_STATUSES = {
    "IN_PLAY", "PAUSED", "LIVE", "HALFTIME", "EXTRA_TIME", "PENALTY_SHOOTOUT", "FINISHED", "AWARDED",
}


def _high_odds_slip_locked(match_date):
    """A published 30+ slip stays as it is once any of its matches starts."""
    published = list(
        TopPick.objects.filter(variant="8", match_date=match_date)
        .values_list("home_team", "away_team", "actual_tip")
    )
    if not published:
        return False
    if any(actual_tip is not None for _home, _away, actual_tip in published):
        return True
    now = timezone.now()
    pairs = {(home, away) for home, away, _tip in published}
    for row in MatchPrediction.objects.filter(match_date=match_date).only(
        "home_team", "away_team", "status", "kickoff_at",
    ):
        if (row.home_team, row.away_team) not in pairs:
            continue
        if str(row.status or "").upper() in _HIGH_ODDS_LOCKED_STATUSES:
            return True
        if row.kickoff_at and row.kickoff_at <= now:
            return True
    return False


def get_high_odds_predictions(
    target=HIGH_ODDS_TARGET, max_legs=HIGH_ODDS_MAX_LEGS,
    min_leg_price=HIGH_ODDS_MIN_LEG_PRICE, candidates_by_date=None,
):
    """One slip per date whose bookmaker prices multiply to at least target.

    Only tips with a stored price qualify, so the total is a real one. The
    most confident tips go in first, one per match, until the product passes
    the target; a date that cannot reach it within max_legs gets no slip.
    """
    if candidates_by_date is None:
        candidates_by_date = _collect_top_pick_candidates(rank_limit=8)

    picks_by_date = {}
    for date_str, day_candidates in candidates_by_date.items():
        try:
            if _high_odds_slip_locked(date.fromisoformat(date_str)):
                continue
        except ValueError:
            continue
        priced = []
        for candidate in day_candidates:
            try:
                price = float(candidate.get("odds") or 0)
            except (TypeError, ValueError):
                continue
            if price < min_leg_price:
                continue
            confidence = float(candidate.get("confidence_value") or candidate.get("confidence") or 0)
            priced.append({**candidate, "odds": price, "confidence_value": confidence})
        priced.sort(key=lambda item: (item["confidence_value"], -item.get("rank_index", 0)), reverse=True)

        selected, seen, total = [], set(), 1.0
        for item in priced:
            key = (item["home_team"], item["away_team"])
            if key in seen:
                continue
            selected.append(item)
            seen.add(key)
            total *= item["odds"]
            if total >= target or len(selected) >= max_legs:
                break
        if total < target:
            logger.info("30+ Odds slip not built for %s: %.2f from %s priced legs", date_str, total, len(selected))
            continue
        picks_by_date[date_str] = [
            {
                "home_team": item["home_team"], "away_team": item["away_team"],
                "tip": item["tip"], "confidence": f"{item['confidence_value']:.0f}",
                "match_date": date_str, "odds": item["odds"],
            }
            for item in selected
        ]
    return picks_by_date


def get_top_predictions_for_variant(limit=10, variant="1", candidates_by_date=None):
    variant = str(variant)
    if variant == "8":
        return get_high_odds_predictions(candidates_by_date=candidates_by_date)
    if variant == "3":
        return get_running_bet_predictions(limit=limit, candidates_by_date=candidates_by_date)
    if variant == "4":
        return get_mshipi_predictions(limit=max(limit, 20), candidates_by_date=candidates_by_date)
    if variant == "5":
        return get_12_predictions(limit=12, candidates_by_date=candidates_by_date)
    if variant == "6":
        return get_daily_market_predictions("GG", limit=limit, candidates_by_date=candidates_by_date)
    if variant == "7":
        return get_daily_market_predictions("Over 2.5", limit=limit, candidates_by_date=candidates_by_date)
    return get_top_predictions(limit=limit, variant=int(variant), candidates_by_date=candidates_by_date)


def store_top_pick_for_date(predictions_by_date, variant="1"):
    """
    Safely refresh TopPicks for each date and variant.

    - Deduplicates input using the database's fixture/date/variant key.
    - Serializes concurrent PostgreSQL refreshes with transaction advisory locks.
    - Updates unsettled picks in place, preserving actual_tip/is_correct.
    - Retains settled historical picks even when they are no longer selected.
    """
    from django.db import connection, transaction

    if TopPick is None:
        return 0

    processed_count = 0
    variant = str(variant)
    batch = None
    with transaction.atomic():
        if variant in {"3", "4"} and SlipBatch is not None:
            if connection.vendor == "postgresql":
                with connection.cursor() as cursor:
                    cursor.execute("SELECT pg_advisory_xact_lock(%s)", [900000 + int(variant)])
            batch = SlipBatch.objects.select_for_update().filter(
                variant=variant, status="ACTIVE"
            ).order_by("-created_at").first()
            if batch:
                return batch.picks.count()
            valid_total = sum(
                1 for day_picks in (predictions_by_date or {}).values()
                for pick in (day_picks or [])
                if pick.get("home_team") and pick.get("away_team") and pick.get("tip")
            )
            if valid_total == 0:
                return 0
            if variant == "4" and valid_total < 20:
                logger.info("Mshipi requires 20 legs; only %s were available", valid_total)
                return 0
            batch = SlipBatch.objects.create(variant=variant, status="ACTIVE")
        for date_str, picks in (predictions_by_date or {}).items():
            try:
                match_date = datetime.strptime(date_str, "%Y-%m-%d").date()
            except (TypeError, ValueError):
                continue

            # Cron runs every five minutes. If two refreshes overlap, this
            # transaction-scoped lock prevents delete/insert races for a
            # particular date and variant on PostgreSQL.
            if connection.vendor == "postgresql":
                lock_id = int(match_date.strftime("%Y%m%d")) * 10 + int(variant)
                with connection.cursor() as cursor:
                    cursor.execute("SELECT pg_advisory_xact_lock(%s)", [lock_id])

            desired = {}
            for pick in picks or []:
                home_team = (pick.get("home_team") or "").strip()
                away_team = (pick.get("away_team") or "").strip()
                tip = pick.get("tip")
                if not home_team or not away_team or not tip:
                    continue

                fixture_key = (home_team, away_team)
                # First occurrence wins; generators order candidates by score.
                desired.setdefault(fixture_key, {
                    "tip": tip,
                    "confidence": pick.get("confidence", 0),
                    "odds": pick.get("odds"),
                })

            existing_filter = {"match_date": match_date, "variant": variant}
            if variant in {"3", "4"}:
                existing_filter["slip_batch"] = batch
            existing_rows = list(
                TopPick.objects.select_for_update().filter(**existing_filter)
            )
            existing_by_fixture = {
                (row.home_team, row.away_team): row
                for row in existing_rows
            }

            to_create = []
            to_update = []
            desired_keys = set(desired)

            for (home_team, away_team), values in desired.items():
                existing = existing_by_fixture.get((home_team, away_team))
                if existing is None:
                    to_create.append(TopPick(
                        match_date=match_date,
                        home_team=home_team,
                        away_team=away_team,
                        variant=variant,
                        tip=values["tip"],
                        confidence=values["confidence"],
                        odds=values["odds"],
                        slip_batch=batch,
                    ))
                    continue

                # Preserve any legacy unsettled accumulator row as part of the
                # newly tracked batch; never replace its original selection.
                if variant in {"3", "4"}:
                    if existing.slip_batch_id is None:
                        existing.slip_batch = batch
                        to_update.append(existing)
                    continue
                if existing.actual_tip is not None or existing.is_correct is not None:
                    continue
                existing.tip = values["tip"]
                existing.confidence = values["confidence"]
                existing.odds = values["odds"]
                to_update.append(existing)

            # Remove obsolete unsettled predictions, but retain historical
            # records that already have an outcome.
            stale_ids = [] if variant in {"3", "4"} else [
                row.pk for row in existing_rows
                if (row.home_team, row.away_team) not in desired_keys
                and row.actual_tip is None
                and row.is_correct is None
            ]
            if stale_ids:
                TopPick.objects.filter(pk__in=stale_ids).delete()

            if to_create:
                TopPick.objects.bulk_create(to_create)
            if to_update:
                TopPick.objects.bulk_update(
                    to_update,
                    fields=["tip", "confidence", "odds", "slip_batch"],
                )

            processed_count += len(desired)
            cache.delete("top_pick_slip_summary_v1")
            cache.delete(f"summary_v1::{date_str}")

    return processed_count


def update_actuals_for_top_picks(picks_qs, today=None):
    """Grade ungraded TopPicks in picks_qs from stored match results.

    Uses predict.grading so every page grades identically. Picks whose result
    is not available yet stay ungraded and are retried later.
    """
    from .grading import grade_tip, slip_outcome

    if TopPick is None:
        return 0
    to_update = list(picks_qs.filter(actual_tip__isnull=True))
    if not to_update:
        return 0
    today = today or timezone.localdate()

    predictions_by_fixture = {}
    for prediction_row in MatchPrediction.objects.filter(
        match_date__in=sorted({pick.match_date for pick in to_update})
    ).order_by("pk"):
        predictions_by_fixture.setdefault((
            prediction_row.match_date,
            _normalize_team_lookup_value(prediction_row.home_team),
            _normalize_team_lookup_value(prediction_row.away_team),
        ), prediction_row)

    updated = 0
    touched_batches = set()
    for pick in to_update:
        found = predictions_by_fixture.get((
            pick.match_date,
            _normalize_team_lookup_value(pick.home_team),
            _normalize_team_lookup_value(pick.away_team),
        ))
        if not found:
            continue
        actual_tip, is_correct = grade_tip(
            pick.tip,
            found.actual_home_goals, found.actual_away_goals,
            found.actual_ht_home_goals, found.actual_ht_away_goals,
            match_date=pick.match_date, today=today,
        )
        if actual_tip is None:
            continue
        pick.actual_tip = actual_tip
        pick.is_correct = is_correct
        pick.save(update_fields=["actual_tip", "is_correct"])
        updated += 1
        if pick.slip_batch_id:
            touched_batches.add(pick.slip_batch_id)

    for batch in SlipBatch.objects.filter(pk__in=touched_batches, status="ACTIVE") if SlipBatch else []:
        outcome = slip_outcome(batch.picks.values_list("actual_tip", "is_correct"))
        if outcome in {"won", "lost", "void"}:
            batch.status = {"won": "WON", "lost": "LOST", "void": "VOID"}[outcome]
            batch.closed_at = timezone.now()
            batch.save(update_fields=["status", "closed_at"])
    if updated:
        cache.delete("top_pick_slip_summary_v1")
        cache.delete_many([f"won_slips:groups:v3:{key}" for key in ("all", *TOP_PICK_VARIANTS)])
    return updated


def grade_pending_top_picks(lookback_days=60, today=None):
    """Grade every ungraded TopPick whose match date has passed or is today.

    Run by the five-minute live job so grading no longer depends on someone
    opening the matching Top Picks page. lookback_days=None grades all history.
    """
    if TopPick is None:
        return 0
    today = today or timezone.localdate()
    picks = TopPick.objects.filter(actual_tip__isnull=True, match_date__lte=today)
    if lookback_days is not None:
        picks = picks.filter(match_date__gte=today - timedelta(days=lookback_days))
    return update_actuals_for_top_picks(picks, today=today)


# ---------- standings & metadata ----------

def get_league_table(competition):
    """
    Returns standings (cached). Uses football-data's /standings endpoint.
    """
    cache_key = f"standings_{competition}"
    cached = cache.get(cache_key)
    # An empty table is a valid cached answer (cups, leagues without standings);
    # treating it as a miss re-queried the provider on every page view.
    if cached is not None:
        return cached

    from .providers import dispatch_provider, is_af
    if is_af(competition):
        from .providers import af_fetch_standings
        table = af_fetch_standings(competition)
    else:
        table = dispatch_provider(competition, "fetch_standings")
    table = table or []
    # Keep an empty answer briefly so a provider outage does not blank the
    # table for six hours, while still sparing the provider on every request.
    cache.set(cache_key, table, timeout=60 * 60 * 6 if table else 60 * 15)
    return table


def fetch_and_cache_team_metadata():
    """
    Populate competition/team metadata and resolve missing crests in this
    scheduled job. Page requests should only read already-cached logo URLs.
    """
    from .providers import dispatch_provider, is_fd
    from .constants import (
        TEAM_METADATA_CACHE_TIMEOUT,
        country_flag_url,
        get_football_competition_logo_url,
        get_football_team_logo_url,
        team_meta_cache_key,
    )

    cached_teams = 0
    for comp_code, comp_name in COMPETITIONS.items():
        if not is_fd(comp_code):
            _, teams = dispatch_provider(comp_code, "fetch_teams")
            if not teams:
                continue
            comp_meta = {"name": comp_name, "crest": ""}
        else:
            url = f"{BASE_URL}/competitions/{comp_code}/teams"
            json_data = _get_json(url, headers={"X-Auth-Token": API_TOKEN}, retries=2)
            if not json_data:
                continue
            teams = json_data.get("teams", [])
            comp_meta = {
                "name": json_data.get("competition", {}).get("name", comp_name),
                "crest": json_data.get("competition", {}).get("emblem", ""),
            }

        if not comp_meta.get("crest"):
            comp_meta["crest"] = get_football_competition_logo_url(comp_code) or ""
        cache.set(
            f"competition_meta::{comp_code}",
            comp_meta,
            timeout=TEAM_METADATA_CACHE_TIMEOUT,
        )

        for team in teams:
            team_name = team.get("name")
            if not team_name:
                continue
            crest = team.get("crest") or ""
            logo_source = "provider" if crest else ""
            if not crest:
                crest = get_football_team_logo_url(team_name, comp_code) or ""
                if crest:
                    logo_source = "football-logos.cc"
            if not crest:
                crest = country_flag_url(comp_code) or ""
                if crest:
                    logo_source = "competition-country-flag"

            cache.set(
                team_meta_cache_key(team_name),
                {
                    "shortName": team.get("shortName", team_name),
                    "crest": crest,
                    "competition": comp_code,
                    "logo_source": logo_source,
                },
                timeout=TEAM_METADATA_CACHE_TIMEOUT,
            )
            cached_teams += 1

    logger.info(
        "TEAM_METADATA_CACHE_SUMMARY competitions=%s teams=%s",
        len(COMPETITIONS), cached_teams,
    )
    return True
