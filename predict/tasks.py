import logging
from datetime import date

from celery import shared_task
from django.core.cache import cache

logger = logging.getLogger(__name__)

from .constants import COMPETITIONS
from .models import MatchPrediction, TopPick
from .fixture_sources import (
    fetch_fixture_matches_by_date, fetch_upcoming_fixture_groups, reconcile_provider_fixtures,
)
from .utils import (
    fetch_and_cache_team_metadata,
    fetch_matches_by_date,
    fetch_training_data_all_seasons,
    find_next_match_date,
    find_upcoming_match_dates,
    get_league_table,
    get_or_train_model_bundle,
    get_top_predictions_for_variant,
    _collect_top_pick_candidates,
    save_predictions,
    canonical_fixture_match_id,
    _normalize_team_lookup_value,
    store_top_pick_for_date
)

@shared_task
def schedule_predictions_staggered(match_date=None):
    """Schedule all competitions immediately except Football-data-backed ones.

    FD calls are spaced to respect its rate limits. Other fixture providers
    do not inherit this delay.
    """
    from .providers import get_provider

    fd_delay = 0
    for comp in COMPETITIONS:
        provider = get_provider(comp)
        countdown = fd_delay if provider == "FD" else 0
        logger.info("Scheduling %s via %s in %s seconds", comp, provider, countdown)
        predict_next_fixtures_for_competition.apply_async(
            args=[comp, match_date], countdown=countdown,
        )
        if provider == "FD":
            fd_delay += 180

@shared_task
def trigger_staggered_scheduling():
    schedule_predictions_staggered.delay()

def _predict_next_fixtures_for_competition_impl(competition_code, match_date=None):
    from .views import refresh_competition_odds

    logger.info("Running prediction for %s on %s", competition_code, match_date or "auto")
    def record(result):
        cache.set(f"prediction_coverage_result_{competition_code}", result, timeout=60*60*24*14)
        logger.info("PREDICTION_COVERAGE %s", result)
        return result
    if not match_date:
        fixtures_by_date = fetch_upcoming_fixture_groups(
            None, competition_code, days_ahead=7,
        )
    else:
        fixtures_by_date = {
            str(match_date)[:10]: fetch_fixture_matches_by_date(None, competition_code, match_date)
        }
    match_dates_to_use = sorted(fixtures_by_date)
    if not match_dates_to_use:
        result = {"competition": competition_code, "status": "no_fixtures", "training_entries": 0, "fixture_count": 0, "saved_predictions": 0, "dates_checked": []}
        return record(result)

    df = cache.get(f"training_data_{competition_code}")
    if df is None:
        # fetch_training_data_all_seasons owns cache writes and applies the
        # provider-specific daily TTL. Do not overwrite it with seven days.
        df = fetch_training_data_all_seasons(competition_code)

    training_entries = len(df) if df is not None else 0
    if df is None or df.empty:
        result = {"competition": competition_code, "status": "no_training_data", "training_entries": training_entries, "fixture_count": 0, "saved_predictions": 0, "dates_checked": match_dates_to_use}
        return record(result)

    model_bundle = get_or_train_model_bundle(competition_code)
    if model_bundle is None:
        result = {"competition": competition_code, "status": "model_unavailable", "training_entries": training_entries, "fixture_count": 0, "saved_predictions": 0, "dates_checked": match_dates_to_use}
        logger.warning("PREDICTION_COVERAGE %s", result)
        return result

    model_home, model_away, model_context = model_bundle
    total_saved = 0
    total_fixtures = 0
    dates_with_fixtures = []
    for match_date_to_use in match_dates_to_use:
        logger.info("Processing %s for %s", competition_code, match_date_to_use)
        matches = fixtures_by_date.get(match_date_to_use) or []
        # One provider per competition and date: drop or replace fixtures a
        # different provider already covered, so aliases never duplicate.
        matches = reconcile_provider_fixtures(competition_code, match_date_to_use, matches)
        if not matches:
            logger.warning("No fixtures for %s on %s", competition_code, match_date_to_use)
            continue

        total_fixtures += len(matches)
        dates_with_fixtures.append(match_date_to_use)
        predictions = save_predictions(
            matches, model_home, model_away, model_context,
            match_date=match_date_to_use, competition_code=competition_code,
        )
        total_saved += len(predictions)

    # Fetch odds once per competition run for all discovered fixture dates.
    # Calling force=True inside the date loop caused repeated provider fetches.
    if dates_with_fixtures:
        refresh_competition_odds(
            competition_code, force=True,
            match_dates=[date.fromisoformat(value) for value in dates_with_fixtures],
        )

    result = {
        "competition": competition_code,
        "status": "generated" if total_saved else ("fixtures_found_no_predictions" if total_fixtures else "no_fixtures"),
        "training_entries": training_entries,
        "fixture_count": total_fixtures,
        "saved_predictions": total_saved,
        "dates_checked": match_dates_to_use,
        "dates_with_fixtures": dates_with_fixtures,
    }
    return record(result)


@shared_task
def predict_next_fixtures_for_competition(competition_code, match_date=None):
    """Serialize prediction runs per competition without suppressing future refreshes."""
    lock_key = f"task_lock::prediction::{competition_code}"
    acquired = False
    try:
        acquired = cache.add(lock_key, True, timeout=45 * 60)
    except Exception:
        logger.exception("Prediction lock unavailable for %s; proceeding unlocked", competition_code)
    if not acquired:
        try:
            if cache.get(lock_key):
                logger.info("Skipping duplicate active prediction run for %s", competition_code)
                return {"competition": competition_code, "status": "skipped", "reason": "already_running"}
        except Exception:
            logger.exception("Could not inspect prediction lock for %s; proceeding unlocked", competition_code)
    try:
        return _predict_next_fixtures_for_competition_impl(competition_code, match_date)
    finally:
        if acquired:
            try:
                cache.delete(lock_key)
            except Exception:
                logger.warning("Could not release prediction lock for %s", competition_code)

@shared_task
def cache_training_data():
    logger.info("Starting training data caching")
    from django.core.cache import caches
    from .constants import model_cache_key
    from .providers import supports_open_matchday, supports_openfootball
    from .utils import _MODEL_REGISTRY

    model_store = caches["model_cache"]
    for comp in COMPETITIONS:
        key = f"training_data_{comp}"

        # Rebuild every competition's training rows daily so the nightly
        # retrain learns from the latest results. Provider season caches
        # (past seasons kept for weeks) keep this to about one request for
        # the current season per competition.
        previous = cache.get(key)
        cache.delete(key)

        df = fetch_training_data_all_seasons(comp)
        previous_rows = 0 if previous is None or getattr(previous, "empty", True) else len(previous)
        new_rows = 0 if df is None or df.empty else len(df)
        if previous_rows and new_rows < previous_rows * 0.5:
            # A provider outage must not shrink the history the model learns
            # from; keep yesterday's rows until the source recovers.
            logger.warning(
                "Training refresh for %s returned %s rows (had %s); keeping the previous data",
                comp, new_rows, previous_rows,
            )
            cache.set(key, previous, timeout=60 * 60 * 24)
            df = previous
        if df is not None and not df.empty:
            # fetch_training_data_all_seasons owns cache writes and applies the
            # provider-specific daily TTL. Do not overwrite it with seven days.
            if supports_open_matchday(comp) or supports_openfootball(comp):
                _MODEL_REGISTRY.pop(comp, None)
                try:
                    model_store.delete(model_cache_key(comp))
                except Exception as exc:
                    logger.warning("Could not invalidate cached model for %s: %s", comp, exc)
            logger.info("Cached %s records for %s", len(df), comp)
        else:
            logger.info("No data fetched for %s. Check provider diagnostics.", comp)


@shared_task
def refresh_all_league_tables():
    for code in COMPETITIONS:
        logger.info(f" Refreshing league table for {code}")
        get_league_table(code)

def refresh_competition_scorers(days_ahead=3):
    """Fetch top-scorer lists for leagues with fixtures in the next few days."""
    from datetime import timedelta

    from django.utils import timezone

    from .models import MatchPrediction
    from .utils import fetch_competition_scorers

    today = timezone.localdate()
    codes = sorted(set(
        MatchPrediction.objects
        .filter(match_date__gte=today, match_date__lte=today + timedelta(days=days_ahead))
        .values_list("competition", flat=True)
    ))
    refreshed = {}
    for code in codes:
        try:
            refreshed[code] = len(fetch_competition_scorers(code, force_refresh=True))
        except Exception as exc:  # one league failing must not stop the rest
            logger.warning("Scorer refresh failed for %s: %s", code, exc)
    return refreshed


@shared_task
def update_metadata_task():
    fetch_and_cache_team_metadata()

@shared_task
def store_daily_top_pick():
    stored = {}
    for variant in ("1", "2", "3", "4", "5", "6", "7"):
        # (delete now handled atomically inside store_top_pick_for_date)
        limit = 20 if variant == "4" else (12 if variant in {"5", "6", "7"} else 10)
        predictions = get_top_predictions_for_variant(limit=limit, variant=variant)
        stored[variant] = store_top_pick_for_date(predictions, variant=variant)
    return stored

@shared_task
def refresh_daily_odds_cache():
    from .views import update_all_odds

    updated = update_all_odds()
    try:
        from .oddspapi import refresh_oddspapi_odds
        oddspapi_summary = refresh_oddspapi_odds()
        logger.info("OddsPapi refresh: %s", oddspapi_summary)
    except Exception as exc:  # a gap-filling source must never stop the job
        logger.warning("OddsPapi refresh failed: %s", exc)
        oddspapi_summary = {"error": str(exc)}
    stored_top_picks = {}
    for variant in ("1", "2", "3", "4", "5", "6", "7"):
        limit = 20 if variant == "4" else (12 if variant in {"5", "6", "7"} else 10)
        top_predictions = get_top_predictions_for_variant(limit=limit, variant=variant)
        stored_top_picks[variant] = store_top_pick_for_date(top_predictions, variant=variant)
    return {
        "odds_updates": updated,
        "oddspapi": oddspapi_summary,
        "stored_top_picks": stored_top_picks,
    }

@shared_task
def refresh_live_match_data():
    """Run one live refresh at a time; stale locks expire after one hour."""
    lock_key = "task_lock::refresh_live_match_data"
    try:
        acquired = cache.add(lock_key, True, timeout=60 * 60)
    except Exception:
        logger.exception("Could not acquire live refresh lock; continuing without lock")
        acquired = False
    if not acquired:
        # Distinguish a cache outage from another active run: the cache.add
        # failure path above also reaches here, but the task should still work.
        try:
            if cache.get(lock_key):
                logger.info("Skipping live refresh because a previous run is still active")
                return {"status": "skipped", "reason": "already_running"}
        except Exception:
            pass
        acquired = True
    try:
        return _refresh_live_match_data_impl()
    finally:
        if acquired:
            try:
                cache.delete(lock_key)
            except Exception:
                logger.warning("Could not release live refresh lock")


def _refresh_live_match_data_impl():
    """
    Reconcile unresolved fixtures from the previous 14 days.

    Some providers publish final scores hours or days after kickoff and do not
    expose live events. Keep revisiting unresolved predictions across this
    delayed-publication window. Provider adapters cache their season/feed
    responses, so this does not force a network request on every five-minute
    scheduler tick. Completed rows with both actual scores are excluded.
    """
    import time
    from datetime import timedelta
    from django.db.models import Q
    from .views import refresh_prediction_statuses

    started = time.monotonic()
    today = date.today()
    reconciliation_start = today - timedelta(days=14)
    refresh_pairs = list(
        MatchPrediction.objects.filter(
            match_date__range=(reconciliation_start, today),
        ).filter(
            Q(status__in=("TIMED", "LIVE", "PAUSED", "SUSPENDED", "POSTPONED"))
            | Q(
                status="FINISHED",
                actual_home_goals__isnull=True,
            )
            | Q(
                status="FINISHED",
                actual_away_goals__isnull=True,
            )
        ).values("match_date", "competition").distinct()
    )

    status_updates = 0
    for entry in refresh_pairs:
        match_date = entry["match_date"]
        competition = entry["competition"]
        if not competition or not match_date:
            continue
        pair_started = time.monotonic()
        try:
            # Normal cache guard is intentional: refresh_prediction_statuses
            # stores a five-minute per-date cache entry after each provider call.
            updated = refresh_prediction_statuses(competition, match_date)
            status_updates += updated
            logger.info(
                "LIVE_REFRESH_PAIR competition=%s date=%s elapsed_seconds=%.3f status_updates=%s",
                competition, match_date, time.monotonic() - pair_started, updated,
            )
        except Exception:
            logger.exception(
                "Live status refresh failed for %s on %s",
                competition, match_date,
            )

    # Grade Top Picks from the freshly stored results. Previously picks were
    # graded only when someone opened that exact Top Picks page and date.
    graded_picks = 0
    try:
        from .utils import grade_pending_top_picks
        graded_picks = grade_pending_top_picks()
    except Exception:
        logger.exception("Top Pick grading failed")

    elapsed = round(time.monotonic() - started, 2)
    result = {
        "status_updates": status_updates,
        "graded_top_picks": graded_picks,
        "date_competition_pairs": len(refresh_pairs),
        "dates_checked": sorted({str(entry["match_date"]) for entry in refresh_pairs}),
        "elapsed_seconds": elapsed,
    }
    logger.info("LIVE_REFRESH_SUMMARY %s", result)
    return result


