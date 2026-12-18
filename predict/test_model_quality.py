from datetime import datetime, timezone as dt_timezone
from unittest import TestCase
from unittest.mock import patch

import pandas as pd

from predict.utils import build_training_features, scoreline_predictions, _poisson_best_scoreline


class ChronologicalFeatureTests(TestCase):
    def test_historical_features_do_not_seed_from_full_history_global_elo(self):
        history = pd.DataFrame([{
            "home_team": "Alpha FC",
            "away_team": "Beta FC",
            "home_goals": 2,
            "away_goals": 0,
            "utc_date": datetime(2025, 1, 1, tzinfo=dt_timezone.utc),
        }])

        with patch("predict.utils._get_global_elo", side_effect=AssertionError("future Elo must not be loaded")):
            features, _, _, context = build_training_features(history)

        self.assertEqual(features.iloc[0]["home_elo"], 1500.0)
        self.assertEqual(features.iloc[0]["away_elo"], 1500.0)
        # First-row league baselines must use neutral priors, not the full
        # history average (which already includes this match and later games).
        self.assertAlmostEqual(features.iloc[0]["home_advantage"], 0.3, places=6)
        self.assertGreater(context["elo_ratings"]["Alpha FC"], 1500.0)
        self.assertLess(context["elo_ratings"]["Beta FC"], 1500.0)


class ScorelineDistributionTests(TestCase):
    def test_correct_score_probabilities_are_normalized_after_low_score_adjustment(self):
        rows = scoreline_predictions(1.35, 1.10, max_goals=6, top_n=49)

        self.assertAlmostEqual(sum(row["probability"] for row in rows), 1.0, places=8)
        self.assertTrue(all(row["probability"] >= 0 for row in rows))

    def test_best_scoreline_is_deterministic_and_valid(self):
        first = _poisson_best_scoreline(1.35, 1.10, seed="mode")
        second = _poisson_best_scoreline(1.35, 1.10, seed="mode")

        self.assertEqual(first, second)
        self.assertEqual(len(first), 2)
        self.assertTrue(all(isinstance(goals, int) and goals >= 0 for goals in first))


class ScorelineOutlookTests(TestCase):
    """Tips come from outcome probabilities, not from the modal exact score."""

    def test_favourite_is_tipped_even_when_one_all_is_the_likeliest_score(self):
        from predict.utils import scoreline_outlook, _poisson_best_scoreline
        self.assertEqual(_poisson_best_scoreline(1.45, 1.10, seed="mode"), (1, 1))
        outlook = scoreline_outlook(1.45, 1.10)
        self.assertEqual(outlook["tip"], "H")
        self.assertGreater(outlook["home_goals"], outlook["away_goals"])

    def test_score_always_agrees_with_tip(self):
        from predict.utils import scoreline_outlook
        for home, away in ((0.6, 0.6), (2.6, 0.4), (0.8, 2.5), (1.9, 1.4), (1.1, 1.05)):
            with self.subTest(home=home, away=away):
                o = scoreline_outlook(home, away)
                h, a = o["home_goals"], o["away_goals"]
                expected = "H" if h > a else "A" if h < a else "D"
                self.assertEqual(o["tip"], expected)
                self.assertAlmostEqual(sum(o["probabilities"].values()), 1.0, places=6)

    def test_draw_is_tipped_when_it_is_the_most_likely_outcome(self):
        from predict.utils import scoreline_outlook
        o = scoreline_outlook(0.55, 0.55)
        self.assertEqual(o["tip"], "D")
        self.assertEqual((o["home_goals"], o["away_goals"]), (0, 0))

    def test_calibrated_probabilities_decide_the_tip(self):
        from predict.utils import scoreline_outlook
        o = scoreline_outlook(1.6, 1.0, calibrated={"H": 0.30, "D": 0.20, "A": 0.50})
        self.assertEqual(o["tip"], "A")
        self.assertLess(o["home_goals"], o["away_goals"])

    def test_markets_follow_probabilities(self):
        from predict.utils import scoreline_outlook
        open_game = scoreline_outlook(1.9, 1.5)
        self.assertGreater(open_game["p_over_2_5"], 0.5)
        self.assertGreater(open_game["p_btts"], 0.5)
        tight_game = scoreline_outlook(0.8, 0.7)
        self.assertLess(tight_game["p_over_2_5"], 0.5)
