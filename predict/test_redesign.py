"""The redesigned public pages: shell, day strip, expected goals, side rail."""
from datetime import date, timedelta
from types import SimpleNamespace
from unittest.mock import patch

from django.core.cache import caches
from django.test import TestCase, override_settings

from predict.models import MatchPrediction, TopPick
from predict.views import _expected_goals_display, _prediction_day_strip


class ExpectedGoalsDisplayTests(TestCase):
    def test_share_of_expected_goals_is_a_whole_percentage(self):
        row = _expected_goals_display(SimpleNamespace(predicted_home_rate=1.92, predicted_away_rate=1.4))
        self.assertEqual(row, {"home_xg": 1.92, "away_xg": 1.4, "xg_home_pct": 58})

    def test_missing_or_empty_rates_show_no_bar(self):
        blank = {"home_xg": None, "away_xg": None, "xg_home_pct": None}
        for home, away in ((None, 1.0), (1.0, None), (0.0, 0.0), (-1.0, 2.0)):
            with self.subTest(home=home, away=away):
                row = _expected_goals_display(SimpleNamespace(predicted_home_rate=home, predicted_away_rate=away))
                self.assertEqual(row, blank)


class DayStripTests(TestCase):
    today = date(2026, 12, 18)

    def test_runs_from_two_days_back_to_the_window_end(self):
        strip = _prediction_day_strip(self.today, self.today, self.today + timedelta(days=6))
        self.assertEqual([d["iso"] for d in strip][0], "2026-12-16")
        self.assertEqual([d["iso"] for d in strip][-1], "2026-12-24")
        self.assertEqual([d for d in strip if d["is_selected"]][0]["label"], "Today")
        self.assertEqual(strip[0]["label"], "Wed")

    def test_an_older_selected_day_is_added_at_the_front(self):
        older = date(2026, 11, 1)
        strip = _prediction_day_strip(self.today, older, self.today + timedelta(days=6))
        self.assertEqual(strip[0]["iso"], "2026-11-01")
        self.assertTrue(strip[0]["is_selected"])
        self.assertEqual(sum(d["is_selected"] for d in strip), 1)


@override_settings(MIDDLEWARE=[
    m for m in __import__("django.conf").conf.settings.MIDDLEWARE
    if "cache.UpdateCacheMiddleware" not in m and "cache.FetchFromCacheMiddleware" not in m
])
class RedesignedPagesRenderTests(TestCase):
    today = date(2026, 12, 18)

    def setUp(self):
        caches["pages"].clear()
        self.patches = [
            patch("predict.views.timezone.localdate", return_value=self.today),
            patch("predict.views.get_league_table", return_value=[]),
            patch("predict.views.get_team_recent_form", return_value=["W", "D"]),
            patch("predict.views.get_cached_kickoff_time", return_value="20:30"),
        ]
        for item in self.patches:
            item.start()
            self.addCleanup(item.stop)
        MatchPrediction.objects.create(
            match_id="r-1", home_team="Frosinone", away_team="Lazio", match_date=self.today,
            competition="SA", predicted_home_goals=1, predicted_away_goals=1,
            predicted_home_rate=1.92, predicted_away_rate=1.4,
        )
        TopPick.objects.create(
            match_date=self.today, home_team="Lecce", away_team="Inter",
            variant="1", tip="2", confidence=99.0,
        )

    def test_predictions_page_shows_day_strip_expected_goals_and_rail_pick(self):
        response = self.client.get("/", {"match_date": self.today.isoformat()})
        self.assertEqual(response.status_code, 200)
        html = response.content.decode()
        self.assertIn('class="ix2 dark', html)
        self.assertIn('aria-current="date"', html)
        self.assertIn("Frosinone", html)
        self.assertIn("width: 58%", html)          # expected-goals bar
        self.assertIn("Lecce v Inter", html)        # Sure 1 pick in the rail
        self.assertIn("Away win (2)", html)
        self.assertIn('?match_date=2026-12-16', html)

    def test_every_public_page_uses_the_new_shell(self):
        detail = (
            "/match-detail/?match_date=2026-12-18&competition=SA"
            "&home_team=Frosinone&away_team=Lazio&from=predictions"
        )
        for url in ("/", "/top-picks/", "/top-picks/won-slips/", "/correct-score/",
                    "/anytime-scorer/", "/market-picks/", detail, "/league-table/PL/"):
            with self.subTest(url=url):
                response = self.client.get(url)
                self.assertEqual(response.status_code, 200)
                html = response.content.decode()
                self.assertIn('class="ix2-top"', html)
                self.assertIn("ix-modern.css", html)
                self.assertIn('class="ix2-bottom-nav"', html)

    def test_league_refresh_button_is_staff_only_and_posts_the_field_the_view_reads(self):
        html = self.client.get("/league-table/PL/").content.decode()
        self.assertNotIn("refresh-league-table", html)
        from django.contrib.auth.models import User
        staff = User.objects.create_user("staff", password="x", is_staff=True)
        self.client.force_login(staff)
        html = self.client.get("/league-table/PL/").content.decode()
        self.assertIn('name="competition" value="PL"', html)
