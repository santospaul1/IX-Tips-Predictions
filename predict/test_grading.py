from datetime import date, timedelta
from unittest.mock import patch

from django.core.cache import cache
from django.test import SimpleTestCase, TestCase

from predict.grading import grade_tip, slip_outcome
from predict.models import MatchPrediction, SlipBatch, TopPick
from predict.utils import grade_pending_top_picks
from predict.views import build_top_pick_slip_summary, build_won_slip_groups

TODAY = date(2026, 12, 18)


class GradeTipTests(SimpleTestCase):
    def test_standard_markets(self):
        self.assertEqual(grade_tip("1", 2, 1), ("1", True))
        self.assertEqual(grade_tip("X", 2, 1), ("1", False))
        self.assertEqual(grade_tip("GG", 1, 1), ("GG", True))
        self.assertEqual(grade_tip("NG", 1, 1), ("X", False))
        self.assertEqual(grade_tip("Over 2.5", 2, 1), ("Over 2.5", True))
        self.assertEqual(grade_tip("Under 2.5", 2, 1), ("1", False))
        self.assertEqual(grade_tip("Any Team Over 1.5", 2, 0), ("Any Team Over 1.5", True))
        self.assertEqual(grade_tip("1", None, 1), (None, None))

    def test_team_over_one_pushes_on_exactly_one_goal(self):
        self.assertEqual(grade_tip("Home Team Over 1.0", 1, 0), ("Refund", None))
        self.assertEqual(grade_tip("Home Team Over 1.0", 2, 0), ("Home Team Over 1.0", True))
        self.assertEqual(grade_tip("Away Team Over 1.0", 3, 0), ("1", False))

    def test_either_half_with_half_time_scores(self):
        # Home loses 1-2 overall but wins the first half 1-0.
        self.assertEqual(grade_tip("Home Win Either Half", 1, 2, 1, 0),
                         ("Home Win Either Half", True))
        self.assertEqual(grade_tip("Away Win Either Half", 2, 0, 1, 0), ("1", False))

    def test_either_half_without_half_time_scores_is_never_wrongly_lost(self):
        # A full-time win means one half was won, even without half-time data.
        self.assertEqual(grade_tip("Home Win Either Half", 2, 1, match_date=TODAY, today=TODAY),
                         ("Home Win Either Half", True))
        # Draw or loss: unknowable, so pending, then void after the grace period.
        self.assertEqual(grade_tip("Home Win Either Half", 1, 1, match_date=TODAY, today=TODAY),
                         (None, None))
        self.assertEqual(
            grade_tip("Away Win Either Half", 2, 1,
                      match_date=TODAY - timedelta(days=3), today=TODAY),
            ("Void", None),
        )


class SlipOutcomeTests(SimpleTestCase):
    def test_rules(self):
        self.assertEqual(slip_outcome([("1", True), ("GG", True)]), "won")
        self.assertEqual(slip_outcome([("1", True), ("Refund", None)]), "won")
        self.assertEqual(slip_outcome([("1", True), ("Void", None)]), "won")
        self.assertEqual(slip_outcome([("1", True), ("X", False)]), "lost")
        self.assertEqual(slip_outcome([("X", False), (None, None)]), "lost")
        self.assertEqual(slip_outcome([("1", True), (None, None)]), "pending")
        self.assertEqual(slip_outcome([("Void", None), ("Refund", None)]), "void")
        self.assertEqual(slip_outcome([]), "pending")


@patch("predict.views.get_team_metadata", side_effect=lambda name, code=None, provider_crest=None: {"shortName": name})
class ScheduledGradingTests(TestCase):
    def setUp(self):
        cache.clear()

    def result(self, home, away, day, hg, ag, ht=(None, None)):
        return MatchPrediction.objects.create(
            match_id=f"{home}-{day}", competition="PL", match_date=day,
            home_team=home, away_team=away, status="FINISHED",
            actual_home_goals=hg, actual_away_goals=ag,
            actual_ht_home_goals=ht[0], actual_ht_away_goals=ht[1],
        )

    def pick(self, home, away, day, tip, variant="1", **extra):
        return TopPick.objects.create(match_date=day, home_team=home, away_team=away,
                                      variant=variant, tip=tip, confidence=70, odds=1.5, **extra)

    def test_cron_grades_picks_nobody_viewed_matching_by_alias(self, _meta):
        day = TODAY - timedelta(days=5)
        self.result("Manchester United FC", "Fulham FC", day, 2, 0)
        pick = self.pick("Man Utd", "Fulham", day, "1")

        self.assertEqual(grade_pending_top_picks(today=TODAY), 1)

        pick.refresh_from_db()
        self.assertEqual((pick.actual_tip, pick.is_correct), ("1", True))

    def test_lookback_limits_cron_but_backlog_job_grades_everything(self, _meta):
        old_day = TODAY - timedelta(days=90)
        self.result("Arsenal", "Chelsea", old_day, 1, 0)
        self.pick("Arsenal", "Chelsea", old_day, "1")

        self.assertEqual(grade_pending_top_picks(today=TODAY), 0)
        self.assertEqual(grade_pending_top_picks(lookback_days=None, today=TODAY), 1)

    def test_slip_with_a_void_leg_counts_as_won_everywhere(self, _meta):
        day = TODAY - timedelta(days=5)
        self.result("Arsenal", "Chelsea", day, 2, 0)
        self.result("Leeds", "Everton", day, 1, 1)  # no half-time score
        self.pick("Arsenal", "Chelsea", day, "1")
        self.pick("Leeds", "Everton", day, "Home Win Either Half")

        grade_pending_top_picks(today=TODAY)

        groups = build_won_slip_groups()
        self.assertEqual([(g["variant"], g["legs_count"]) for g in groups], [("1", 2)])
        self.assertEqual(groups[0]["combined_odds"], 1.5)  # void leg not priced in
        summary = {row["variant"]: row for row in build_top_pick_slip_summary()}
        self.assertEqual((summary["1"]["won"], summary["1"]["settled"]), (1, 1))

    def test_running_bet_batch_closes_as_won_lost_or_void(self, _meta):
        day = TODAY - timedelta(days=5)
        self.result("Arsenal", "Chelsea", day, 2, 0)
        self.result("Leeds", "Everton", day, 1, 1)
        won = SlipBatch.objects.create(variant="3")
        self.pick("Arsenal", "Chelsea", day, "1", variant="3", slip_batch=won)
        self.pick("Leeds", "Everton", day, "Home Win Either Half", variant="3", slip_batch=won)
        void = SlipBatch.objects.create(variant="4")
        self.pick("Leeds", "Everton", day, "Away Win Either Half", variant="4", slip_batch=void)

        grade_pending_top_picks(today=TODAY)

        won.refresh_from_db()
        void.refresh_from_db()
        self.assertEqual(won.status, "WON")
        self.assertEqual(void.status, "VOID")
