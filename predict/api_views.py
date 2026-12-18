"""
IX-Tips REST API — v1
All endpoints consumed by the Flutter mobile app.
"""
from django.utils import timezone
from rest_framework.decorators import api_view, permission_classes, authentication_classes
from rest_framework.permissions import AllowAny, IsAuthenticated
from rest_framework.authentication import SessionAuthentication
from rest_framework.response import Response
from django.utils.dateparse import parse_date
from rest_framework import status
from rest_framework_simplejwt.views import TokenObtainPairView, TokenRefreshView

from .constants import COMPETITIONS, country_flag_url, get_football_team_logo_url
from .models import MatchPrediction, TopPick, ComboSlip
from .views import (
    build_correct_score_rows,
    build_anytime_scorer_rows,
    get_league_table,
    _resolve_prediction_date,
    get_team_metadata,
    normalize_display_team_name,
    normalize_display_competition_name,
    get_cached_kickoff_time,
)
from .team_names import canonical_team_key
from .utils import (
    dedupe_fixture_rows,
    scoreline_predictions,
    get_team_recent_form,
)

competitions = COMPETITIONS


_BAD_DATE = {"detail": "Date must use YYYY-MM-DD format."}


def _date_param(request, default_today=True):
    """Parse ?date=. Returns (date or None, error Response or None)."""
    raw = (request.GET.get("date") or "").strip()
    if not raw:
        return (timezone.localdate() if default_today else None), None
    try:
        parsed = parse_date(raw)
    except ValueError:  # well formed but impossible, e.g. 2026-13-45
        parsed = None
    if parsed is None:
        return None, Response(_BAD_DATE, status=status.HTTP_400_BAD_REQUEST)
    return parsed, None


def _int_param(request, name, default, minimum, maximum):
    """Parse an integer query param, falling back to the default when invalid."""
    try:
        value = int(request.GET.get(name, default))
    except (TypeError, ValueError):
        value = default
    return min(maximum, max(minimum, value))


def _team_logo(team_name, competition_code, metadata=None):
    """Resolve club badge first, provider badge second, country flag last."""
    metadata = metadata or {}

    # Do not let an earlier cached flag prevent a catalogue lookup for this team.
    catalogue_logo = get_football_team_logo_url(team_name, competition_code)
    if not catalogue_logo and metadata.get("shortName"):
        catalogue_logo = get_football_team_logo_url(
            metadata["shortName"], competition_code
        )
    if catalogue_logo:
        return catalogue_logo

    provider_logo = metadata.get("provider_crest") or metadata.get("crest")
    if provider_logo and not str(provider_logo).startswith("https://flagcdn.com/"):
        return provider_logo

    return country_flag_url(competition_code)


# ── helpers ──────────────────────────────────────────────────────────────────

def _prediction_to_dict(p, team_meta_cache=None, form_cache=None, kickoff_cache=None):
    """Serialize a MatchPrediction. Pass pre-fetched dicts to avoid N cache reads."""
    if team_meta_cache is not None:
        meta_home = team_meta_cache.get(p.home_team) or get_team_metadata(p.home_team)
        meta_away = team_meta_cache.get(p.away_team) or get_team_metadata(p.away_team)
    else:
        meta_home = get_team_metadata(p.home_team)
        meta_away = get_team_metadata(p.away_team)
    winner = None
    if p.predicted_home_goals is not None and p.predicted_away_goals is not None:
        if p.predicted_home_goals > p.predicted_away_goals:
            winner = "H"
        elif p.predicted_away_goals > p.predicted_home_goals:
            winner = "A"
        else:
            winner = "D"

    actual_result = None
    actual_winner = None
    if p.actual_home_goals is not None and p.actual_away_goals is not None:
        actual_result = f"{p.actual_home_goals}-{p.actual_away_goals}"
        if p.actual_home_goals > p.actual_away_goals:
            actual_winner = "H"
        elif p.actual_away_goals > p.actual_home_goals:
            actual_winner = "A"
        else:
            actual_winner = "D"

    odds_obj = getattr(p, "odds", None)
    display_odds = None
    if winner and odds_obj:
        odds_map = {"H": odds_obj.home_win, "D": odds_obj.draw, "A": odds_obj.away_win}
        display_odds = odds_map.get(winner)

    return {
        "id": p.id,
        "competition": normalize_display_competition_name(
            competitions.get(p.competition, p.competition), code=p.competition
        ),
        "competition_code": p.competition,
        "competition_logo": f"logos/{p.competition}.png",
        "match_date": str(p.match_date),
        "match_time": (
            (kickoff_cache or {}).get((p.competition, str(p.match_date), p.home_team, p.away_team))
            or get_cached_kickoff_time(p.competition, p.match_date, p.home_team, p.away_team)
        ),
        "home_team": normalize_display_team_name(meta_home.get("shortName"), fallback=p.home_team),
        "away_team": normalize_display_team_name(meta_away.get("shortName"), fallback=p.away_team),
        "home_logo": _team_logo(p.home_team, p.competition, meta_home),
        "away_logo": _team_logo(p.away_team, p.competition, meta_away),
        "home_form": (form_cache or {}).get((p.home_team, p.competition), []),
        "away_form": (form_cache or {}).get((p.away_team, p.competition), []),
        "predicted_home_goals": p.predicted_home_goals,
        "predicted_away_goals": p.predicted_away_goals,
        # Raw rate parameters (Poisson λ) — absent for old pre-migration predictions
        "predicted_home_rate": getattr(p, "predicted_home_rate", None),
        "predicted_away_rate": getattr(p, "predicted_away_rate", None),
        "winner": winner,
        "display_odds": display_odds,
        "status": p.status,
        "actual_result": actual_result,
        "actual_winner": actual_winner,
        "winner_correct": winner is not None and actual_winner is not None and winner == actual_winner,
    }


# ── Auth ──────────────────────────────────────────────────────────────────────

class ApiTokenObtainView(TokenObtainPairView):
    """POST /api/v1/auth/token/ — username + password → access + refresh tokens."""
    permission_classes = [AllowAny]


class ApiTokenRefreshView(TokenRefreshView):
    """POST /api/v1/auth/token/refresh/ — refresh → new access token."""
    permission_classes = [AllowAny]


# ── Competitions ──────────────────────────────────────────────────────────────

@api_view(["GET"])
@permission_classes([AllowAny])
def api_competitions(request):
    """GET /api/v1/competitions/ — list of supported competitions."""
    data = [
        {"code": code, "name": name, "logo": f"logos/{code}.png"}
        for code, name in competitions.items()
    ]
    return Response({"competitions": data})



@api_view(["GET"])
@authentication_classes([SessionAuthentication])
@permission_classes([IsAuthenticated])
def api_competition_teams(request):
    """
    GET /api/v1/competition-teams/?competition=PL[&date=YYYY-MM-DD]

    Discover teams from persisted fixtures/predictions. This deliberately does
    not depend on standings or a provider team-list endpoint: a league can have
    upcoming fixtures even when its standings feed is empty.
    """
    from django.utils.dateparse import parse_date

    competition_code = (request.GET.get("competition") or "").strip().upper()
    if competition_code not in competitions:
        return Response(
            {"detail": "A valid competition code is required.", "teams": []},
            status=status.HTTP_400_BAD_REQUEST,
        )

    date_value = (request.GET.get("date") or "").strip()
    selected_date = None
    if date_value:
        selected_date = parse_date(date_value)
        if selected_date is None:
            return Response(
                {"detail": "Date must use YYYY-MM-DD format.", "teams": []},
                status=status.HTTP_400_BAD_REQUEST,
            )

    fixtures = MatchPrediction.objects.filter(competition=competition_code)
    if selected_date:
        fixtures = fixtures.filter(match_date=selected_date)

    home_teams = fixtures.values_list("home_team", flat=True)
    away_teams = fixtures.values_list("away_team", flat=True)
    teams = sorted(
        {name.strip() for name in list(home_teams) + list(away_teams) if name and name.strip()},
        key=str.casefold,
    )
    return Response({
        "competition": competition_code,
        "date": selected_date.isoformat() if selected_date else None,
        "source": "match_predictions",
        "fixture_count": fixtures.count(),
        "team_count": len(teams),
        "teams": [{"name": name} for name in teams],
    })

# ── Predictions ───────────────────────────────────────────────────────────────

@api_view(["GET"])
@permission_classes([AllowAny])
def api_predictions_v1(request):
    """
    GET /api/v1/predictions/
    Params: date (YYYY-MM-DD), competition (code), page, page_size
    """
    selected_date, error = _date_param(request)
    if error:
        return error
    date_str = selected_date.isoformat()
    competition = request.GET.get("competition")
    page = _int_param(request, "page", 1, 1, 10_000)
    page_size = _int_param(request, "page_size", 20, 5, 50)

    qs = (MatchPrediction.objects
          .filter(match_date=date_str)
          .select_related("odds")       # avoids N queries inside _prediction_to_dict
          .order_by("competition", "home_team"))
    if competition:
        qs = qs.filter(competition=competition)

    # Dedupe before paginating so totals and pages count each fixture once.
    fixtures = dedupe_fixture_rows(qs)
    total = len(fixtures)
    start = (page - 1) * page_size
    predictions = fixtures[start : start + page_size]

    # Batch-resolve all per-row lookups — O(unique_teams) instead of O(2N).
    team_names = {p.home_team for p in predictions} | {p.away_team for p in predictions}
    team_meta = {name: get_team_metadata(name) for name in team_names}

    form_pairs = {(p.home_team, p.competition) for p in predictions} | \
                 {(p.away_team, p.competition) for p in predictions}
    form_cache = {(t, c): get_team_recent_form(t, c) for t, c in form_pairs}

    kickoff_cache = {
        (p.competition, str(p.match_date), p.home_team, p.away_team):
            get_cached_kickoff_time(
                p.competition, p.match_date, p.home_team, p.away_team, kickoff_at=p.kickoff_at,
            )
        for p in predictions
    }

    return Response({
        "date": date_str,
        "total": total,
        "page": page,
        "page_size": page_size,
        "predictions": [_prediction_to_dict(p, team_meta_cache=team_meta,
                                            form_cache=form_cache,
                                            kickoff_cache=kickoff_cache)
                        for p in predictions],
    })


# ── Top Picks ─────────────────────────────────────────────────────────────────

@api_view(["GET"])
@permission_classes([AllowAny])
def api_top_picks_v1(request):
    """
    GET /api/v1/top-picks/
    Params: date (YYYY-MM-DD), variant (1-4)
    """
    selected_date, error = _date_param(request)
    if error:
        return error
    date_str = selected_date.isoformat()
    variant = request.GET.get("variant", "1")

    picks_qs = TopPick.objects.filter(match_date=selected_date, variant=variant).order_by("-confidence")
    picks = list(picks_qs)

    # TopPick stores no competition: take it, and the final score, from the
    # stored prediction for the same fixture (matched across name aliases).
    predictions_by_fixture = {}
    for mp in MatchPrediction.objects.filter(match_date=selected_date).order_by("pk"):
        predictions_by_fixture.setdefault(
            (canonical_team_key(mp.home_team), canonical_team_key(mp.away_team)), mp,
        )

    team_meta = {}
    data = []
    for p in picks:
        prediction = predictions_by_fixture.get(
            (canonical_team_key(p.home_team), canonical_team_key(p.away_team))
        )
        competition_code = prediction.competition if prediction else None
        for name in (p.home_team, p.away_team):
            if (name, competition_code) not in team_meta:
                team_meta[(name, competition_code)] = get_team_metadata(name, competition_code) or {}
        meta_home = team_meta[(p.home_team, competition_code)]
        meta_away = team_meta[(p.away_team, competition_code)]
        actual_score = (
            f"{prediction.actual_home_goals}-{prediction.actual_away_goals}"
            if prediction is not None
            and prediction.actual_home_goals is not None
            and prediction.actual_away_goals is not None
            else None
        )
        data.append({
            "match_date": str(p.match_date),
            "competition_code": competition_code,
            "home_team": normalize_display_team_name(meta_home.get("shortName"), fallback=p.home_team),
            "away_team": normalize_display_team_name(meta_away.get("shortName"), fallback=p.away_team),
            "home_logo": _team_logo(p.home_team, competition_code, meta_home),
            "away_logo": _team_logo(p.away_team, competition_code, meta_away),
            "tip": p.tip,
            "confidence": p.confidence,
            "odds": p.odds,
            "is_correct": p.is_correct,
            "actual_tip": p.actual_tip,
            "actual_score": actual_score,
            "variant": p.variant,
            "variant_label": dict(TopPick.VARIANT_CHOICES).get(p.variant, p.variant),
        })

    # slip-level stats
    total = len(data)
    settled = [d for d in data if d["is_correct"] is not None]
    won = [d for d in settled if d["is_correct"]]

    return Response({
        "date": date_str,
        "variant": variant,
        "picks": data,
        "stats": {
            "total": total,
            "settled": len(settled),
            "won": len(won),
            "accuracy": round(len(won) / len(settled) * 100, 1) if settled else None,
        },
    })


# ── Correct Score ─────────────────────────────────────────────────────────────

@api_view(["GET"])
@permission_classes([AllowAny])
def api_correct_score(request):
    """
    GET /api/v1/correct-score/
    Params: date (YYYY-MM-DD)
    """
    date_str = request.GET.get("date")
    selected_date, rows, stats = build_correct_score_rows(date_str)
    return Response({
        "date": selected_date,
        "predictions": rows,
        "stats": stats,
    })


# ── Anytime Scorer ────────────────────────────────────────────────────────────

@api_view(["GET"])
@permission_classes([AllowAny])
def api_anytime_scorer(request):
    """
    GET /api/v1/anytime-scorer/
    Params: date (YYYY-MM-DD)
    """
    date_str = request.GET.get("date")
    selected_date, rows = build_anytime_scorer_rows(date_str)
    return Response({
        "date": selected_date,
        "matches": rows,
    })


# ── Market Picks ──────────────────────────────────────────────────────────────

@api_view(["GET"])
@permission_classes([AllowAny])
def api_market_picks(request):
    """
    GET /api/v1/market-picks/
    Params: group (goals|cards|corners|combo), market, scope (today|tomorrow|weekend|all),
            sort (confidence|odds), limit (20|50|all), priced_only (true/false)
    """
    from .views import build_market_pick_rows
    group = request.GET.get("group")
    market = request.GET.get("market")
    scope = request.GET.get("scope", "today")
    sort = request.GET.get("sort", "confidence")
    limit = request.GET.get("limit", "20")
    priced_only = request.GET.get("priced_only", "false").lower() == "true"

    result = build_market_pick_rows(
        group_key=group,
        market_name=market,
        scope_key=scope,
        sort_key=sort,
        limit_key=limit,
        priced_only=priced_only,
    )
    # result is (selected_group, selected_market, selected_scope, selected_sort,
    #            selected_limit, total_count, market_groups, group_markets,
    #            market_scopes, market_sort_options, rows, category_summary)
    selected_group, selected_market, selected_scope, selected_sort, selected_limit, total_count, market_groups, group_markets, market_scopes, market_sort_options, rows, category_summary = result
    # make match_date serialisable
    for row in rows:
        if hasattr(row.get("match_date"), "isoformat"):
            row["match_date"] = row["match_date"].isoformat()
    return Response({
        "selected_group": selected_group,
        "selected_market": selected_market,
        "selected_scope": selected_scope,
        "total": total_count,
        "market_groups": market_groups,
        "group_markets": group_markets,
        "picks": rows,
        "category_summary": category_summary,
    })


# ── Combo Slips ───────────────────────────────────────────────────────────────

@api_view(["GET"])
@permission_classes([AllowAny])
def api_combo_slips(request):
    """
    GET /api/v1/combo/
    Params: date (YYYY-MM-DD)
    """
    selected_date, error = _date_param(request)
    if error:
        return error
    date_str = selected_date.isoformat()
    slips = ComboSlip.objects.filter(legs__match_date=date_str).distinct().order_by("-created_at")[:20]

    data = []
    for slip in slips:
        legs = []
        for leg in slip.legs.all().order_by("match_date", "home_team"):
            meta_home = get_team_metadata(leg.home_team)
            meta_away = get_team_metadata(leg.away_team)
            legs.append({
                "match_date": str(leg.match_date),
                "competition": normalize_display_competition_name(
                    competitions.get(leg.competition, leg.competition), code=leg.competition
                ),
                "home_team": normalize_display_team_name(meta_home.get("shortName"), fallback=leg.home_team),
                "away_team": normalize_display_team_name(meta_away.get("shortName"), fallback=leg.away_team),
                "home_logo": _team_logo(leg.home_team, leg.competition, meta_home),
                "away_logo": _team_logo(leg.away_team, leg.competition, meta_away),
                "tip": leg.tip,
                "confidence": leg.confidence,
                "odds": leg.odds,
            })
        data.append({
            "id": slip.id,
            "name": slip.name,
            "size": slip.size,
            "style": slip.style,
            "combined_odds": slip.combined_odds,
            "average_confidence": slip.average_confidence,
            "created_at": slip.created_at.isoformat(),
            "legs": legs,
        })

    return Response({"date": date_str, "slips": data})


# ── Won Slips ─────────────────────────────────────────────────────────────────

@api_view(["GET"])
@permission_classes([AllowAny])
def api_won_slips(request):
    """
    GET /api/v1/won-slips/
    Params: date (YYYY-MM-DD), variant (1-4)
    """
    selected_date, error = _date_param(request)
    if error:
        return error
    date_str = selected_date.isoformat()
    variant = request.GET.get("variant")

    qs = TopPick.objects.filter(match_date=date_str, is_correct=True).order_by("-confidence")
    if variant:
        qs = qs.filter(variant=variant)

    data = []
    for p in qs:
        meta_home = get_team_metadata(p.home_team)
        meta_away = get_team_metadata(p.away_team)
        data.append({
            "match_date": str(p.match_date),
            "home_team": normalize_display_team_name(meta_home.get("shortName"), fallback=p.home_team),
            "away_team": normalize_display_team_name(meta_away.get("shortName"), fallback=p.away_team),
            "home_logo": _team_logo(p.home_team, p.competition, meta_home),
            "away_logo": _team_logo(p.away_team, p.competition, meta_away),
            "tip": p.tip,
            "actual_tip": p.actual_tip,
            "confidence": p.confidence,
            "odds": p.odds,
            "variant": p.variant,
            "variant_label": dict(TopPick.VARIANT_CHOICES).get(p.variant, p.variant),
        })

    return Response({"date": date_str, "won_picks": data, "total": len(data)})


# ── League Table ──────────────────────────────────────────────────────────────

@api_view(["GET"])
@permission_classes([AllowAny])
def api_league_table_v1(request):
    """
    GET /api/v1/league-table/
    Params: competition (code, default PL)
    """
    competition_code = (request.GET.get("competition") or "PL").strip().upper()
    if competition_code not in competitions:
        return Response(
            {"detail": "A valid competition code is required.", "table": []},
            status=status.HTTP_404_NOT_FOUND,
        )
    table = get_league_table(competition_code)
    return Response({
        "competition": competition_code,
        "competition_name": competitions.get(competition_code, competition_code),
        "table": table,
    })


# ── Summary (home screen) ─────────────────────────────────────────────────────

@api_view(["GET"])
@permission_classes([AllowAny])
def api_summary(request):
    """
    GET /api/v1/summary/
    Returns counts for today to populate the home screen dashboard.
    Cached for 5 min — the live-refresh cron runs on the same interval.
    """
    from django.core.cache import cache

    today = timezone.localdate().isoformat()
    ck = f"summary_v1::{today}"
    cached = cache.get(ck)
    if cached is not None:
        return Response(cached)

    # Single aggregation per table instead of 4 separate COUNT queries.
    tp_qs = TopPick.objects.filter(match_date=today)
    top_picks_count = tp_qs.count()
    settled_today = tp_qs.filter(is_correct__isnull=False).count()
    won_today = tp_qs.filter(is_correct=True).count()

    predictions_count = MatchPrediction.objects.filter(match_date=today).count()

    data = {
        "date": today,
        "predictions": predictions_count,
        "top_picks": top_picks_count,
        "won_today": won_today,
        "settled_today": settled_today,
        "accuracy_today": round(won_today / settled_today * 100, 1) if settled_today else None,
    }
    cache.set(ck, data, timeout=300)
    return Response(data)
