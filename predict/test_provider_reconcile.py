"""One provider per competition and date: fallbacks never duplicate the main feed."""
from datetime import timedelta
from unittest.mock import patch

from django.test import TestCase
from django.utils import timezone

from predict import fixture_sources
from predict.fixture_sources import reconcile_provider_fixtures
from predict.models import MatchPrediction, SlipBatch, TopPick
from predict.utils import save_predictions


def fixture(home, away, provider, day, **extra):
    return {
        "homeTeam": {"name": home}, "awayTeam": {"name": away},
        "utcDate": f"{day.isoformat()}T15:00:00Z", "status": "TIMED",
        "_source_provider": provider, **extra,
    }


@patch("predict.fixture_sources._provider_order", return_value=["FD", "AF"])
@patch("predict.fixture_sources.provider_configuration", return_value=(True, ""))
class ReconcileProviderFixturesTests(TestCase):
    def setUp(self):
        self.day = timezone.localdate() + timedelta(days=1)

    def row(self, match_id, home, away, provider=None, **extra):
        return MatchPrediction.objects.create(
            match_id=match_id, competition="BL2", match_date=self.day,
            home_team=home, away_team=away, source_provider=provider, **extra,
        )

    def test_main_provider_replaces_fallback_and_legacy_rows(self, *_):
        kept = self.row("a", "St Pauli", "Hertha BSC", "FD")
        fallback = self.row("b", "St Pauli", "Hertha Berlin", "AF")
        legacy = self.row("c", "Karlsruher", "S. D. Dresden")
        started = self.row("d", "Wolfsburg", "A. Bielefeld", "AF", status="IN_PLAY")
        TopPick.objects.create(match_date=self.day, home_team="St Pauli", away_team="Hertha Berlin",
                               variant="1", tip="X", confidence=60)
        in_slip = TopPick.objects.create(
            match_date=self.day, home_team="Karlsruher", away_team="S. D. Dresden",
            variant="3", tip="X", confidence=60, slip_batch=SlipBatch.objects.create(variant="3"),
        )

        incoming = [
            fixture("St Pauli", "Hertha BSC", "FD", self.day),
            fixture("Karlsruher SC", "Dynamo Dresden", "FD", self.day),
        ]
        result = reconcile_provider_fixtures("BL2", self.day.isoformat(), incoming)

        self.assertEqual(result, incoming)
        remaining = set(MatchPrediction.objects.values_list("pk", flat=True))
        self.assertEqual(remaining, {kept.pk, started.pk})
        self.assertNotIn(fallback.pk, remaining)
        self.assertNotIn(legacy.pk, remaining)
        # Stand-alone ungraded pick removed; a pick inside a slip is history.
        self.assertEqual(list(TopPick.objects.values_list("pk", flat=True)), [in_slip.pk])

    def test_two_stored_copies_of_one_fixture_keep_the_main_providers(self, *_):
        main = self.row("a", "Leeds United FC", "Fulham FC", "FD")
        self.row("b", "Leeds United", "Fulham", "AF")

        reconcile_provider_fixtures(
            "BL2", self.day.isoformat(), [fixture("Leeds United FC", "Fulham FC", "FD", self.day)],
        )

        self.assertEqual(list(MatchPrediction.objects.values_list("pk", flat=True)), [main.pk])

    def test_fallback_adds_nothing_once_main_provider_covered_the_date(self, *_):
        self.row("a", "St Pauli", "Hertha BSC", "FD")

        incoming = [
            fixture("St Pauli", "Hertha BSC", "AF", self.day),
            fixture("St Pauli", "Hertha 1892", "AF", self.day),  # unlinked spelling, would duplicate
        ]
        result = reconcile_provider_fixtures("BL2", self.day.isoformat(), incoming)

        self.assertEqual(result, [incoming[0]])
        self.assertEqual(MatchPrediction.objects.count(), 1)

    def test_fallback_replaces_unrecorded_rows_when_main_never_covered_the_date(self, *_):
        # Production case: two leftover sets from different fallbacks, no
        # provider recorded, and the main feed does not cover the date.
        self.row("a", "FC St. Pauli", "Hertha BSC")
        self.row("b", "St. Pauli", "Hertha 1892")

        result = reconcile_provider_fixtures(
            "BL2", self.day.isoformat(), [fixture("FC St. Pauli", "Hertha BSC", "AF", self.day)],
        )

        self.assertEqual(len(result), 1)
        self.assertEqual(
            list(MatchPrediction.objects.values_list("away_team", flat=True)), ["Hertha BSC"],
        )

    def test_fallback_keeps_rows_of_a_higher_ranked_provider(self, *_):
        main = self.row("a", "Karlsruher", "Dynamo Dresden", "FD")

        reconcile_provider_fixtures(
            "BL2", self.day.isoformat(), [fixture("Bochum", "Magdeburg", "AF", self.day)],
        )

        self.assertTrue(MatchPrediction.objects.filter(pk=main.pk).exists())

    def test_fallback_used_when_main_provider_never_covered_the_date(self, *_):
        incoming = [fixture("Bochum", "Magdeburg", "AF", self.day)]
        self.assertEqual(reconcile_provider_fixtures("BL2", self.day.isoformat(), incoming), incoming)

    def test_past_dates_are_never_touched(self, *_):
        self.day = timezone.localdate() - timedelta(days=1)
        old = self.row("a", "St Pauli", "Hertha Berlin", "AF")

        reconcile_provider_fixtures(
            "BL2", self.day.isoformat(), [fixture("St Pauli", "Hertha BSC", "FD", self.day)],
        )

        self.assertTrue(MatchPrediction.objects.filter(pk=old.pk).exists())


class ProviderTaggingTests(TestCase):
    def test_fetch_tags_each_fixture_with_its_provider(self):
        day = timezone.localdate() + timedelta(days=1)
        raw = {"homeTeam": {"name": "A"}, "awayTeam": {"name": "B"},
               "utcDate": f"{day.isoformat()}T15:00:00Z"}
        with patch.object(fixture_sources, "_provider_order", return_value=["FD", "AF"]), \
                patch.object(fixture_sources, "provider_configuration", return_value=(True, "")), \
                patch.object(fixture_sources, "_dispatch_explicit_provider", return_value=[raw]) as dispatch:
            matches = fixture_sources.fetch_fixture_matches_by_date(None, "BL2", day.isoformat())

        self.assertEqual([m["_source_provider"] for m in matches], ["FD"])
        self.assertNotIn("_source_provider", raw)  # provider data is not mutated
        dispatch.assert_called_once()  # main provider had fixtures: no fallback call

    def test_save_predictions_records_the_provider(self):
        day = timezone.localdate() + timedelta(days=1)
        match = fixture("A", "B", "UK", day, predicted_home_goals=1, predicted_away_goals=0)
        saved = save_predictions([match], match_date=day.isoformat(), competition_code="BL2")
        self.assertEqual(saved[0].source_provider, "UK")


class RateLimitCooldownTests(TestCase):
    def setUp(self):
        from django.core.cache import cache
        cache.delete("provider_cooldown::SE")
        cache.delete("provider_cooldown::FD")

    def test_429_puts_provider_to_rest_and_next_provider_is_used(self):
        import requests

        day = timezone.localdate() + timedelta(days=1)
        response = requests.Response()
        response.status_code = 429
        response.headers["Retry-After"] = "120"
        limited = requests.HTTPError("429 Client Error", response=response)
        raw = {"homeTeam": {"name": "A"}, "awayTeam": {"name": "B"},
               "utcDate": f"{day.isoformat()}T15:00:00Z"}

        def dispatch(provider, *_):
            if provider == "SE":
                raise limited
            return [raw]

        with patch.object(fixture_sources, "_provider_order", return_value=["SE", "FD"]), \
                patch.object(fixture_sources, "provider_configuration", return_value=(True, "")), \
                patch.object(fixture_sources, "_dispatch_explicit_provider", side_effect=dispatch) as calls:
            first = fixture_sources.fetch_fixture_matches_by_date(None, "TZA", day.isoformat())
            second = fixture_sources.fetch_fixture_matches_by_date(None, "TZA", day.isoformat())

        self.assertEqual([m["_source_provider"] for m in first + second], ["FD", "FD"])
        self.assertTrue(fixture_sources.provider_cooling_down("SE"))
        # SE asked once; the second fetch skipped it during the cooldown.
        self.assertEqual([c.args[0] for c in calls.call_args_list], ["SE", "FD", "FD"])


class ApiFootballPlanBlockTests(TestCase):
    def test_plan_error_blocks_that_season_without_more_requests(self):
        from django.core.cache import cache
        from predict import providers

        cache.delete("af_plan_blocked_season::2026")
        reply = type("R", (), {
            "raise_for_status": lambda self: None,
            "json": lambda self: {"errors": {"plan": "Free plans do not have access to this season"}},
        })()
        with patch.object(providers, "AF_KEY", "key"), \
                patch.object(providers.requests, "get", return_value=reply) as get:
            self.assertEqual(providers._af_get("leagues", {"search": "X", "season": 2026}), [])
            self.assertEqual(providers._af_get("fixtures", {"league": 1, "season": 2026}), [])
            self.assertEqual(get.call_count, 1)
            self.assertTrue(providers._af_request_failed("fixtures"))
            providers._af_get("fixtures", {"league": 1, "season": 2023})
            self.assertEqual(get.call_count, 2)  # other seasons still asked
