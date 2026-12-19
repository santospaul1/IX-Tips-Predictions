"""Opening Running Bet/Mshipi with no active slip builds a new slip safely."""
from unittest.mock import patch

from django.test import TestCase
from django.utils import timezone

from predict.models import MatchPrediction, SlipBatch, TopPick


class BatchPageGenerationTests(TestCase):
    def setUp(self):
        self.today = timezone.localdate()
        MatchPrediction.objects.create(
            match_id="m1", competition="PL", match_date=self.today,
            home_team="Rio Ave", away_team="Benfica",
        )

    def generated(self, n=20):
        towns = [f"{c}ville" for c in "ABCDEFGHIJKLMNOPQRST"][: n - 1]
        picks = [{"home_team": "Rio Ave", "away_team": "Benfica", "tip": "2",
                  "confidence": "90", "match_date": self.today.isoformat(), "odds": 1.4}]
        picks += [{"home_team": t, "away_team": f"{t} Rovers", "tip": "1", "confidence": "80",
                   "match_date": self.today.isoformat(), "odds": None} for t in towns]
        return {self.today.isoformat(): picks}

    def test_mshipi_page_builds_a_new_slip_when_earlier_slips_share_a_match(self):
        # Two finished slips both held Rio Ave v Benfica: the old page code
        # looked the match up without its slip and crashed with a 500.
        for status in ("LOST", "LOST"):
            old = SlipBatch.objects.create(variant="4", status=status)
            TopPick.objects.create(
                match_date=self.today, home_team="Rio Ave", away_team="Benfica",
                variant="4", tip="2", confidence=90, slip_batch=old,
                actual_tip="1", is_correct=False,
            )

        with patch("predict.views.get_top_predictions_for_variant", return_value=self.generated()):
            response = self.client.get("/top-picks/?variant=4")

        self.assertEqual(response.status_code, 200)
        active = SlipBatch.objects.get(variant="4", status="ACTIVE")
        self.assertEqual(active.picks.count(), 20)
        # Earlier slips keep their graded results.
        self.assertEqual(
            TopPick.objects.filter(slip_batch__status="LOST", is_correct=False).count(), 2,
        )
