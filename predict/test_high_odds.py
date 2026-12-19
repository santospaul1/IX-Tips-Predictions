"""The 30+ Odds slip: real prices only, multiplied until the total passes 30."""
from datetime import timedelta

from django.test import TestCase
from django.utils import timezone

from predict.models import MatchPrediction, TopPick
from predict.utils import (
    get_high_odds_predictions,
    get_top_predictions_for_variant,
    store_top_pick_for_date,
    top_pick_generation_limit,
)


def candidate(n, odds, confidence, tip="1", rank_index=0):
    return {
        "home_team": f"Home {n}", "away_team": f"Away {n}", "tip": tip,
        "confidence_value": confidence, "odds": odds, "rank_index": rank_index,
    }


class HighOddsSlipTests(TestCase):
    def setUp(self):
        self.day = (timezone.localdate() + timedelta(days=1)).isoformat()

    def product(self, picks):
        total = 1.0
        for pick in picks:
            total *= pick["odds"]
        return total

    def test_adds_confident_priced_tips_until_total_passes_30(self):
        candidates = {self.day: [
            candidate(1, 2.0, 90), candidate(2, 2.0, 85), candidate(3, 2.0, 80),
            candidate(4, 2.0, 75), candidate(5, 2.0, 70), candidate(6, 2.0, 65),
            candidate(7, 2.0, 60),
        ]}

        picks = get_high_odds_predictions(candidates_by_date=candidates)[self.day]

        # 2^5 = 32 is the first total past 30.
        self.assertEqual([p["home_team"] for p in picks], [f"Home {n}" for n in range(1, 6)])
        self.assertGreaterEqual(self.product(picks), 30)

    def test_unpriced_and_very_short_prices_are_left_out(self):
        candidates = {self.day: [
            candidate(1, None, 99, tip="Home Win Either Half"),
            candidate(2, 1.05, 98),
            *[candidate(n, 2.5, 80 - n) for n in range(3, 8)],
        ]}

        picks = get_high_odds_predictions(candidates_by_date=candidates)[self.day]

        self.assertNotIn("Home 1", [p["home_team"] for p in picks])
        self.assertNotIn("Home 2", [p["home_team"] for p in picks])
        self.assertTrue(all(p["odds"] for p in picks))

    def test_one_tip_per_match(self):
        candidates = {self.day: [
            candidate(1, 6.0, 90), candidate(1, 6.0, 89, tip="Over 2.5", rank_index=1),
            candidate(2, 6.0, 80),
        ]}

        picks = get_high_odds_predictions(candidates_by_date=candidates)[self.day]

        self.assertEqual([p["home_team"] for p in picks], ["Home 1", "Home 2"])

    def test_no_slip_when_the_date_cannot_reach_30(self):
        candidates = {self.day: [candidate(n, 1.3, 90 - n) for n in range(1, 6)]}

        self.assertEqual(get_high_odds_predictions(candidates_by_date=candidates), {})

    def test_never_more_than_15_tips(self):
        candidates = {self.day: [candidate(n, 1.25, 99 - n) for n in range(1, 30)]}

        picks = get_high_odds_predictions(candidates_by_date=candidates)
        # 1.25^15 = 28.4, short of 30: no slip rather than a 16th tip.
        self.assertEqual(picks, {})
        self.assertEqual(top_pick_generation_limit("8"), 15)

    def test_variant_8_routes_to_the_high_odds_slip(self):
        candidates = {self.day: [candidate(n, 3.5, 90 - n) for n in range(1, 5)]}

        result = get_top_predictions_for_variant(variant="8", candidates_by_date=candidates)

        self.assertEqual(len(result[self.day]), 3)  # 3.5^3 = 42.9

    def test_published_slip_stays_once_a_match_has_started(self):
        match_day = timezone.localdate() + timedelta(days=1)
        first = {self.day: [candidate(n, 3.5, 90 - n) for n in range(1, 4)]}
        store_top_pick_for_date(get_high_odds_predictions(candidates_by_date=first), variant="8")
        MatchPrediction.objects.create(
            match_id="m1", competition="PL", match_date=match_day,
            home_team="Home 1", away_team="Away 1", status="IN_PLAY",
        )

        changed = {self.day: [candidate(n, 3.5, 99 - n) for n in range(10, 13)]}
        self.assertEqual(get_high_odds_predictions(candidates_by_date=changed), {})
        self.assertEqual(
            sorted(TopPick.objects.filter(variant="8").values_list("home_team", flat=True)),
            ["Home 1", "Home 2", "Home 3"],
        )

    def test_unstarted_slip_can_still_be_rebuilt(self):
        first = {self.day: [candidate(n, 3.5, 90 - n) for n in range(1, 4)]}
        store_top_pick_for_date(get_high_odds_predictions(candidates_by_date=first), variant="8")

        changed = {self.day: [candidate(n, 3.5, 99 - n) for n in range(10, 13)]}
        self.assertIn(self.day, get_high_odds_predictions(candidates_by_date=changed))


class TopPicksPageTotalTests(TestCase):
    def test_total_multiplies_every_tip_in_the_slip_not_just_the_page(self):
        today = timezone.localdate()
        towns = ["Alpha", "Bravo", "Charlie", "Delta", "Echo", "Foxtrot",
                 "Golf", "Hotel", "India", "Juliet", "Kilo", "Lima"]
        for n, town in enumerate(towns):
            TopPick.objects.create(
                match_date=today, home_team=f"{town} City", away_team=f"{town} Rovers",
                variant="5", tip="1", confidence=80, odds=1.5,
            )
            MatchPrediction.objects.create(
                match_id=f"m{n}", competition="PL", match_date=today,
                home_team=f"{town} City", away_team=f"{town} Rovers",
            )

        response = self.client.get(f"/top-picks/?variant=5&match_date={today.isoformat()}")

        summary = response.context["accumulator_summary"]
        self.assertEqual(summary["legs"], 12)
        self.assertAlmostEqual(summary["combined_odds"], round(1.5 ** 12, 2))
        self.assertTrue(summary["fully_priced"])
        self.assertContains(response, "30+ Odds")
