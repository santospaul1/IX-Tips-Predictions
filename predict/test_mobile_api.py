"""API endpoints the mobile app reads match what the website shows."""
from datetime import timedelta

from django.test import TestCase
from django.utils import timezone

from predict.models import MatchOdds, MatchPrediction, SlipBatch, TopPick


class MobileApiTests(TestCase):
    def setUp(self):
        self.today = timezone.localdate()

    def match(self, home, day=None, **odds):
        row = MatchPrediction.objects.create(
            match_id=f"m-{home}", competition="PL", match_date=day or self.today,
            home_team=f"{home} City", away_team=f"{home} Rovers",
        )
        if odds:
            MatchOdds.objects.create(match=row, **odds)
        return row

    def test_won_slips_lists_won_tips_without_crashing(self):
        self.match("Alpha")
        TopPick.objects.create(
            match_date=self.today, home_team="Alpha City", away_team="Alpha Rovers",
            variant="1", tip="1", confidence=80, actual_tip="1", is_correct=True,
        )

        response = self.client.get(f"/api/v1/won-slips/?date={self.today.isoformat()}")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["total"], 1)
        self.assertEqual(response.json()["won_picks"][0]["competition_code"], "PL")

    def test_running_bet_returns_the_current_slip_across_dates(self):
        slip = SlipBatch.objects.create(variant="3", status="ACTIVE")
        old = SlipBatch.objects.create(variant="3", status="LOST")
        for n, home in enumerate(["Alpha", "Bravo"]):
            day = self.today + timedelta(days=n)
            self.match(home, day=day)
            TopPick.objects.create(match_date=day, home_team=f"{home} City", away_team=f"{home} Rovers",
                                   variant="3", tip="1", confidence=80, slip_batch=slip, odds=2.0)
        TopPick.objects.create(match_date=self.today, home_team="Old City", away_team="Old Rovers",
                               variant="3", tip="1", confidence=90, slip_batch=old)

        data = self.client.get(f"/api/v1/top-picks/?variant=3&date={self.today.isoformat()}").json()

        self.assertEqual(len(data["picks"]), 2)
        self.assertTrue(data["spans_dates"])
        self.assertEqual(data["stats"]["combined_odds"], 4.0)

    def test_tip_price_falls_back_to_the_match_odds_like_the_website(self):
        self.match("Alpha", home_win=1.5)
        self.match("Bravo")
        for home in ("Alpha", "Bravo"):
            TopPick.objects.create(match_date=self.today, home_team=f"{home} City",
                                   away_team=f"{home} Rovers", variant="8", tip="1", confidence=80)

        data = self.client.get(f"/api/v1/top-picks/?variant=8&date={self.today.isoformat()}").json()

        self.assertEqual(data["stats"]["combined_odds"], 1.5)
        self.assertEqual(data["stats"]["unpriced"], 1)
        self.assertEqual(data["variant_label"], "30+ Odds")

    def test_predictions_page_size_allows_100(self):
        data = self.client.get("/api/v1/predictions/?page_size=100").json()
        self.assertEqual(data["page_size"], 100)
