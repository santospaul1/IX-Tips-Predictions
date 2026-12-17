from datetime import date
from unittest.mock import patch

from django.contrib.auth import get_user_model
from django.template import Context, Template
from django.test import SimpleTestCase, TestCase, override_settings
from django.urls import reverse

from predict.models import MatchPrediction, TopPick


def _plain_metadata(name, competition_code=None, provider_crest=None):
    return {"shortName": name, "crest": ""}


class StaticFilesTests(SimpleTestCase):
    @override_settings(DEBUG=False)
    def test_static_tag_never_raises_for_uncollected_or_missing_files(self):
        for path in ("css/ix-design-system.css", "logos/default.png", "logos/missing.png"):
            rendered = Template("{% load static %}{% static '" + path + "' %}").render(Context())
            self.assertTrue(rendered.startswith("/static/"), rendered)


@patch("predict.api_views.get_team_metadata", side_effect=_plain_metadata)
class TopPicksApiTests(TestCase):
    day = date(2026, 12, 17)

    def test_top_picks_api_no_longer_crashes_and_resolves_competition_and_score(self, _meta):
        TopPick.objects.create(match_date=self.day, home_team="Man Utd", away_team="Fulham",
                               variant="1", tip="1", confidence=70)
        MatchPrediction.objects.create(
            match_id="x", competition="PL", match_date=self.day,
            home_team="Manchester United FC", away_team="Fulham FC",
            actual_home_goals=2, actual_away_goals=1, status="FINISHED",
        )
        for url in ("/api/v1/top-picks/", "/api/top-picks/"):
            response = self.client.get(url, {"date": self.day.isoformat()})
            self.assertEqual(response.status_code, 200, url)
            pick = response.json()["picks"][0]
            self.assertEqual(pick["competition_code"], "PL")
            self.assertEqual(pick["actual_score"], "2-1")

    def test_pick_without_stored_prediction_is_still_returned(self, _meta):
        TopPick.objects.create(match_date=self.day, home_team="A", away_team="B",
                               variant="1", tip="1", confidence=70)
        response = self.client.get("/api/v1/top-picks/", {"date": self.day.isoformat()})
        self.assertEqual(response.status_code, 200)

    def test_malformed_and_impossible_dates_are_rejected_with_400(self, _meta):
        for value in ("abc", "2026-13-45"):
            response = self.client.get("/api/v1/top-picks/", {"date": value})
            self.assertEqual(response.status_code, 400, value)


class HeavyEndpointAccessTests(TestCase):
    def setUp(self):
        users = get_user_model()
        self.member = users.objects.create_user("member", password="pw")
        self.staff = users.objects.create_user("staff", password="pw", is_staff=True)

    def test_login_url_points_at_the_real_login_page(self):
        response = self.client.get(reverse("admin-dashboard"))
        self.assertRedirects(response, "/ceologin/?next=/admin-dashboard/")
        self.assertEqual(self.client.get("/ceologin/").status_code, 200)

    def test_anonymous_visitors_cannot_trigger_generation_or_live_predictions(self):
        with patch("predict.views.get_top_predictions_for_variant") as generate:
            response = self.client.post(reverse("regenerate_top_picks"), {"variant": "1"})
            self.assertEqual(response.status_code, 302)
            self.assertTrue(response["Location"].startswith("/ceologin/"))
            generate.assert_not_called()
        for method in (self.client.get, self.client.post):
            response = method(reverse("live_predictions"))
            self.assertEqual(response.status_code, 302)
            self.assertTrue(response["Location"].startswith("/ceologin/"))

    def test_signed_in_non_staff_users_are_forbidden(self):
        self.client.force_login(self.member)
        self.assertEqual(self.client.post(reverse("regenerate_top_picks"), {"variant": "1"}).status_code, 403)
        self.assertEqual(self.client.get(reverse("live_predictions")).status_code, 403)

    def test_staff_can_still_use_both_endpoints(self):
        self.client.force_login(self.staff)
        self.assertEqual(self.client.get(reverse("live_predictions")).status_code, 200)
        response = self.client.post(reverse("regenerate_top_picks"), {"variant": "1", "match_date": "2020-01-01"})
        self.assertEqual(response.status_code, 302)
        self.assertIn(reverse("top_picks"), response["Location"])
