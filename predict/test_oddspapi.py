from datetime import date
from types import SimpleNamespace
from unittest import mock

from django.core.cache import cache
from django.test import SimpleTestCase, TestCase, override_settings

from predict import oddspapi
from predict.request_context import web_request_scope

LOCMEM = {"default": {"BACKEND": "django.core.cache.backends.locmem.LocMemCache", "LOCATION": "oddspapi-tests"}}


def _outcome(price, active=True):
    return {"players": {"0": {"price": price, "active": active}}}


def _fixture(**overrides):
    fixture = {
        "fixtureId": "id1", "participant1Id": 1, "participant2Id": 2, "tournamentId": 35,
        "startTime": "2026-12-19T14:30:00.000Z",
        "bookmakerOdds": {"betika": {"suspended": False, "markets": {
            "101": {"outcomes": {"101": _outcome(2.1), "102": _outcome(3.8), "103": _outcome(3.4)}},
            "1010": {"outcomes": {"1010": _outcome(1.58), "1011": _outcome(2.3)}},
            "104": {"outcomes": {"104": _outcome(1.52), "105": _outcome(2.4, active=False)}},
        }}},
    }
    fixture.update(overrides)
    return fixture


class FixtureConversionTests(SimpleTestCase):
    names = {"1": "Bayer Leverkusen", "2": "Eintracht Frankfurt"}

    def test_fixture_becomes_an_odds_api_style_event(self):
        event = oddspapi.fixture_to_event(_fixture(), self.names, "betika")
        markets = {m["key"]: m["outcomes"] for m in event["bookmakers"][0]["markets"]}
        self.assertEqual(event["home_team"], "Bayer Leverkusen")
        self.assertEqual([o["price"] for o in markets["h2h"]], [2.1, 3.8, 3.4])
        self.assertEqual(markets["totals"][0], {"name": "Over", "point": 2.5, "price": 1.58})
        # The inactive "No" price is dropped.
        self.assertEqual(markets["btts"], [{"name": "Yes", "price": 1.52}])

    def test_unpriced_or_unnamed_fixtures_are_skipped(self):
        self.assertIsNone(oddspapi.fixture_to_event(_fixture(bookmakerOdds={}), self.names, "betika"))
        self.assertIsNone(oddspapi.fixture_to_event(_fixture(), {}, "betika"))

    def test_fuller_feed_names_align_to_stored_short_names(self):
        event = oddspapi.fixture_to_event(_fixture(), self.names, "betika")
        stored = SimpleNamespace(home_team="Leverkusen", away_team="Frankfurt", match_date=date(2026, 12, 19))
        oddspapi.align_event_names([event], [stored])
        self.assertEqual((event["home_team"], event["away_team"]), ("Leverkusen", "Frankfurt"))
        h2h = event["bookmakers"][0]["markets"][0]["outcomes"]
        self.assertEqual([o["name"] for o in h2h], ["Leverkusen", "Draw", "Frankfurt"])

    def test_alignment_needs_one_exact_team_and_the_same_date(self):
        event = oddspapi.fixture_to_event(_fixture(), self.names, "betika")
        other_day = SimpleNamespace(home_team="Leverkusen", away_team="Frankfurt", match_date=date(2026, 12, 20))
        unrelated = SimpleNamespace(home_team="Mainz", away_team="Frankfurt", match_date=date(2026, 12, 19))
        oddspapi.align_event_names([event], [other_day, unrelated])
        self.assertEqual(event["home_team"], "Bayer Leverkusen")


@override_settings(CACHES=LOCMEM, ODDSPAPI_API_KEY="k", ODDSPAPI_MONTHLY_BUDGET="3")
class RequestBudgetTests(SimpleTestCase):
    def setUp(self):
        cache.clear()

    def _response(self, payload):
        return mock.Mock(json=mock.Mock(return_value=payload))

    def test_pages_never_call_oddspapi(self):
        with web_request_scope(True), mock.patch.object(oddspapi.requests, "get") as get:
            with self.assertRaises(oddspapi.OddsPapiUnavailable):
                oddspapi._get("participants", {})
        get.assert_not_called()

    def test_monthly_budget_stops_calls(self):
        with mock.patch.object(oddspapi.requests, "get", return_value=self._response([])) as get:
            for _ in range(3):
                oddspapi._get("participants", {})
            with self.assertRaises(oddspapi.OddsPapiUnavailable):
                oddspapi._get("participants", {})
        self.assertEqual(get.call_count, 3)

    def test_exhausted_quota_blocks_until_next_month(self):
        exhausted = self._response({"error": {"code": "REQUEST_LIMIT_EXCEEDED", "message": "limit"}})
        with mock.patch.object(oddspapi.requests, "get", return_value=exhausted) as get:
            with self.assertRaises(oddspapi.OddsPapiUnavailable):
                oddspapi._get("participants", {})
            with self.assertRaises(oddspapi.OddsPapiUnavailable):
                oddspapi._get("participants", {})
        self.assertEqual(get.call_count, 1)

    @override_settings(ODDSPAPI_API_KEY="")
    def test_refresh_skips_without_a_key(self):
        self.assertEqual(oddspapi.refresh_oddspapi_odds()["skipped"], "ODDSPAPI_API_KEY is not set")


class FillOnlyUpsertTests(TestCase):
    def test_fill_only_keeps_existing_prices_and_bookmaker(self):
        from predict.models import MatchOdds, MatchPrediction
        from predict.views import upsert_match_odds

        prediction = MatchPrediction.objects.create(
            home_team="A", away_team="B", match_date=date(2026, 12, 19), competition="BL1",
        )
        MatchOdds.objects.create(match=prediction, home_win=2.0, bookmaker="1xBet", market_sources={"home": "1xBet"})
        upsert_match_odds(
            prediction,
            {"home": 2.5, "over25": 1.6, "market_sources": {"home": "Betika", "over25": "Betika"}},
            bookmaker="Betika", fill_only=True,
        )
        odds = MatchOdds.objects.get(match=prediction)
        self.assertEqual((odds.home_win, odds.over_2_5, odds.bookmaker), (2.0, 1.6, "1xBet"))
        self.assertEqual(odds.market_sources, {"home": "1xBet", "over25": "Betika"})
