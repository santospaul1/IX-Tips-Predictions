"""Bad query input returns 4xx (never 500); pages/throttles use their own cache."""
from datetime import date
from unittest.mock import patch

from django.conf import settings
from django.contrib.auth.models import User
from django.core.cache import caches
from django.test import TestCase
from django.urls import reverse

from predict.models import MatchPrediction
from predict.throttles import AnonBurstThrottle, UserBurstThrottle


class ApiInputValidationTests(TestCase):
    def setUp(self):
        caches["pages"].clear()

    def test_predictions_bad_page_values_fall_back_to_defaults(self):
        response = self.client.get(
            "/api/v1/predictions/", {"date": "2026-12-18", "page": "abc", "page_size": "x"}
        )
        self.assertEqual(response.status_code, 200)

    def test_predictions_bad_date_is_400(self):
        for bad in ("yesterday", "2026-13-45"):
            response = self.client.get("/api/v1/predictions/", {"date": bad})
            self.assertEqual(response.status_code, 400, bad)

    def test_won_slips_and_combo_bad_date_is_400(self):
        for url in ("/api/v1/won-slips/", "/api/v1/combo/"):
            response = self.client.get(url, {"date": "not-a-date"})
            self.assertEqual(response.status_code, 400, url)

    def test_correct_score_bad_date_falls_back(self):
        response = self.client.get("/api/v1/correct-score/", {"date": "2026-02-31"})
        self.assertEqual(response.status_code, 200)

    @patch("predict.api_views.get_league_table")
    def test_api_league_table_unknown_code_is_404_without_provider_call(self, table):
        response = self.client.get("/api/v1/league-table/", {"competition": "NOPE"})
        self.assertEqual(response.status_code, 404)
        table.assert_not_called()


class WebInputValidationTests(TestCase):
    def setUp(self):
        caches["pages"].clear()

    def test_match_detail_bad_date_is_404(self):
        response = self.client.get(
            reverse("match_detail"),
            {"match_date": "garbage", "competition": "PL", "home_team": "A", "away_team": "B"},
        )
        self.assertEqual(response.status_code, 404)

    def test_correct_score_page_bad_date_falls_back(self):
        response = self.client.get(reverse("correct_score"), {"match_date": "2026-99-01"})
        self.assertEqual(response.status_code, 200)

    @patch("predict.views.get_league_table", return_value=[])
    def test_league_table_page_renders_known_code(self, _table):
        response = self.client.get(reverse("league_table", args=["PL"]))
        self.assertEqual(response.status_code, 200)
        self.assertIn("Competitions", response.context["competitions_grouped"])

    @patch("predict.views.get_league_table")
    def test_league_table_unknown_code_is_404_without_provider_call(self, table):
        response = self.client.get(reverse("league_table", args=["NOPE"]))
        self.assertEqual(response.status_code, 404)
        table.assert_not_called()

    @patch("predict.views.get_league_table", return_value=[])
    def test_refresh_league_table_requires_staff(self, _table):
        User.objects.create_user("plain", password="pw")
        self.client.login(username="plain", password="pw")
        response = self.client.post(reverse("refresh_league_table"), {"competition": "PL"})
        self.assertEqual(response.status_code, 403)


class CacheLayoutTests(TestCase):
    def test_page_cache_is_separate_from_data_cache(self):
        self.assertEqual(settings.CACHE_MIDDLEWARE_ALIAS, "pages")
        self.assertNotEqual(
            settings.CACHES["pages"]["LOCATION"], settings.CACHES["default"]["LOCATION"]
        )

    def test_throttles_use_page_cache(self):
        self.assertIs(AnonBurstThrottle().cache, caches["pages"])
        self.assertIs(UserBurstThrottle().cache, caches["pages"])

    def test_page_cache_writes_do_not_touch_data_cache(self):
        caches["default"].set("training-data", "keep", 60)
        MatchPrediction.objects.create(
            competition="PL", match_date=date(2026, 12, 18), home_team="A", away_team="B",
        )
        self.client.get("/api/v1/predictions/", {"date": "2026-12-18"})
        self.assertEqual(caches["default"].get("training-data"), "keep")


class CacheKeyWarningTests(TestCase):
    def test_readable_team_name_keys_do_not_warn(self):
        import warnings as _warnings
        with _warnings.catch_warnings(record=True) as caught:
            caches["default"].set("team_meta::FC Juárez", {"x": 1}, 60)
            self.assertEqual(caches["default"].get("team_meta::FC Juárez"), {"x": 1})
        self.assertEqual([w for w in caught if w.category.__name__ == "CacheKeyWarning"], [])
