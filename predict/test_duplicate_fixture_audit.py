from datetime import date
from io import StringIO

from django.core.management import call_command
from django.test import TestCase

from predict.models import MatchOdds, MatchPrediction, TopPick


class DuplicateFixtureAuditTests(TestCase):
    def create_fixture(self, match_id, **overrides):
        values = {
            "match_id": match_id,
            "competition": "KEN",
            "match_date": date(2026, 12, 10),
            "home_team": "Gor Mahia FC",
            "away_team": "AFC Leopards",
            "predicted_home_goals": 2,
            "predicted_away_goals": 1,
            "predicted_result": "Home",
            "status": "TIMED",
        }
        values.update(overrides)
        return MatchPrediction.objects.create(**values)

    def test_default_audit_is_read_only(self):
        self.create_fixture("provider-a")
        self.create_fixture("provider-b", home_team="Gor Mahia", status="TIMED")

        output = StringIO()
        call_command("audit_duplicate_fixtures", stdout=output)

        self.assertEqual(MatchPrediction.objects.count(), 2)
        self.assertIn("duplicate groups: 1", output.getvalue())
        self.assertIn("No database rows were changed", output.getvalue())

    def test_apply_skips_duplicates_with_conflicting_final_scores(self):
        self.create_fixture(
            "provider-a",
            status="FINISHED",
            actual_home_goals=2,
            actual_away_goals=0,
        )
        self.create_fixture(
            "provider-b",
            status="FINISHED",
            actual_home_goals=1,
            actual_away_goals=0,
        )

        output = StringIO()
        call_command("audit_duplicate_fixtures", "--apply", stdout=output)

        self.assertEqual(MatchPrediction.objects.count(), 2)
        self.assertIn("Skipped conflicting results", output.getvalue())

    def test_apply_merges_scores_and_odds_before_deleting_duplicate(self):
        first = self.create_fixture("provider-a")
        second = self.create_fixture(
            "provider-b",
            home_team="Gor Mahia",
            status="FINISHED",
            actual_home_goals=1,
            actual_away_goals=0,
            predicted_home_goals=None,
            predicted_away_goals=None,
            market_gg=True,
        )
        MatchOdds.objects.create(
            match=first,
            home_win=1.8,
            bookmaker="Book A",
            market_sources={"home": "The Odds API"},
        )
        MatchOdds.objects.create(
            match=second,
            draw=3.2,
            away_win=4.5,
            bookmaker="Book B",
            market_sources={"draw": "API-Football"},
        )

        output = StringIO()
        call_command("audit_duplicate_fixtures", "--apply", stdout=output)

        self.assertEqual(MatchPrediction.objects.count(), 1)
        keeper = MatchPrediction.objects.get()
        self.assertEqual(keeper.actual_home_goals, 1)
        self.assertEqual(keeper.actual_away_goals, 0)
        self.assertEqual(keeper.status, "FINISHED")
        self.assertEqual(keeper.predicted_home_goals, 2)
        self.assertEqual(keeper.predicted_away_goals, 1)
        self.assertTrue(keeper.market_gg)
        self.assertTrue(keeper.is_accurate)
        odds = MatchOdds.objects.get(match=keeper)
        self.assertEqual(odds.home_win, 1.8)
        self.assertEqual(odds.draw, 3.2)
        self.assertEqual(odds.away_win, 4.5)
        self.assertEqual(odds.market_sources["home"], "The Odds API")
        self.assertEqual(odds.market_sources["draw"], "API-Football")


class CrossProviderDuplicateCleanupTests(TestCase):
    day = date(2026, 12, 12)

    def create(self, match_id, competition, home, away, **extra):
        values = {
            "match_id": match_id, "competition": competition, "match_date": self.day,
            "home_team": home, "away_team": away, "status": "TIMED",
            "predicted_home_goals": 1, "predicted_away_goals": 0, "predicted_result": "Home",
        }
        values.update(extra)
        return MatchPrediction.objects.create(**values)

    def test_cross_label_rows_are_reported_but_kept_without_flag(self):
        self.create("a", "PL", "Manchester United FC", "Fulham FC")
        self.create("b", "ENG1", "Man Utd", "Fulham")

        output = StringIO()
        call_command("audit_duplicate_fixtures", "--apply", stdout=output)

        self.assertEqual(MatchPrediction.objects.count(), 2)
        self.assertIn("Cross-competition candidate groups: 1", output.getvalue())

    def test_flag_merges_cross_label_rows_keeping_the_settled_one(self):
        self.create("a", "PL", "Manchester United FC", "Fulham FC")
        settled = self.create(
            "b", "ENG1", "Man Utd", "Fulham",
            status="FINISHED", actual_home_goals=2, actual_away_goals=0,
        )
        self.create("c", "PL", "Arsenal", "Chelsea")

        output = StringIO()
        call_command(
            "audit_duplicate_fixtures", "--apply", "--include-cross-competition", stdout=output,
        )

        self.assertEqual(MatchPrediction.objects.count(), 2)
        keeper = MatchPrediction.objects.get(pk=settled.pk)
        self.assertEqual((keeper.actual_home_goals, keeper.status), (2, "FINISHED"))
        self.assertTrue(keeper.is_accurate)

    def test_flag_is_read_only_without_apply(self):
        self.create("a", "PL", "Manchester United FC", "Fulham FC")
        self.create("b", "ENG1", "Man Utd", "Fulham")
        TopPick.objects.create(match_date=self.day, home_team="Manchester United FC",
                               away_team="Fulham FC", variant="1", tip="1", confidence=70)
        TopPick.objects.create(match_date=self.day, home_team="Man Utd",
                               away_team="Fulham", variant="1", tip="1", confidence=65)

        output = StringIO()
        call_command("audit_duplicate_fixtures", "--include-cross-competition", stdout=output)

        self.assertEqual(MatchPrediction.objects.count(), 2)
        self.assertEqual(TopPick.objects.count(), 2)
        self.assertIn("Duplicate Top Pick groups: 1", output.getvalue())

    def test_flag_removes_duplicate_top_picks_but_keeps_graded_history(self):
        graded = TopPick.objects.create(
            match_date=self.day, home_team="Manchester United FC", away_team="Fulham FC",
            variant="1", tip="1", confidence=60, is_correct=True, actual_tip="1",
        )
        TopPick.objects.create(match_date=self.day, home_team="Man Utd",
                               away_team="Fulham", variant="1", tip="1", confidence=80)
        # Different variant: not a duplicate.
        TopPick.objects.create(match_date=self.day, home_team="Man Utd",
                               away_team="Fulham", variant="6", tip="GG", confidence=55)
        # Two graded picks for one fixture are slip history and are left alone.
        TopPick.objects.create(match_date=self.day, home_team="Arsenal FC", away_team="Chelsea FC",
                               variant="1", tip="1", confidence=70, is_correct=False)
        TopPick.objects.create(match_date=self.day, home_team="Arsenal", away_team="Chelsea",
                               variant="1", tip="1", confidence=70, is_correct=True)

        output = StringIO()
        call_command(
            "audit_duplicate_fixtures", "--apply", "--include-cross-competition", stdout=output,
        )

        remaining = set(TopPick.objects.values_list("pk", flat=True))
        self.assertIn(graded.pk, remaining)
        self.assertEqual(TopPick.objects.count(), 4)
        self.assertIn("Skipped Top Picks whose graded copies disagree", output.getvalue())

    def test_graded_copies_that_agree_are_cleaned(self):
        # The production case: both copies graded the same way after grading ran.
        for home, away, confidence in (("Arsenal FC", "Chelsea FC", 70), ("Arsenal", "Chelsea", 75)):
            TopPick.objects.create(
                match_date=self.day, home_team=home, away_team=away, variant="1", tip="1",
                confidence=confidence, is_correct=True, actual_tip="1",
            )

        preview = StringIO()
        call_command("audit_duplicate_fixtures", "--include-cross-competition", stdout=preview)
        self.assertIn("Top Pick groups --apply will clean: 1; will skip: 0.", preview.getvalue())

        call_command(
            "audit_duplicate_fixtures", "--apply", "--include-cross-competition", stdout=StringIO(),
        )
        self.assertEqual(TopPick.objects.count(), 1)
        self.assertTrue(TopPick.objects.get().is_correct)

    def test_keep_first_published_resolves_conflicting_graded_copies(self):
        first = TopPick.objects.create(
            match_date=self.day, home_team="Arsenal FC", away_team="Chelsea FC",
            variant="1", tip="1", confidence=70, is_correct=False, actual_tip="X",
        )
        TopPick.objects.create(
            match_date=self.day, home_team="Arsenal", away_team="Chelsea",
            variant="1", tip="Home Win Either Half", confidence=80, is_correct=True, actual_tip="X",
        )

        preview = StringIO()
        call_command("audit_duplicate_fixtures", "--include-cross-competition",
                     "--keep-first-published", stdout=preview)
        self.assertIn("Top Pick groups --apply will clean: 1; will skip: 0.", preview.getvalue())
        self.assertEqual(TopPick.objects.count(), 2)

        call_command("audit_duplicate_fixtures", "--apply", "--include-cross-competition",
                     "--keep-first-published", stdout=StringIO())
        self.assertEqual(list(TopPick.objects.values_list("pk", flat=True)), [first.pk])

    def test_preview_names_score_conflicts_it_will_skip(self):
        first = self.create("a", "PL", "Arsenal FC", "Chelsea FC")
        second = self.create("b", "PL", "Arsenal", "Chelsea")
        MatchPrediction.objects.filter(pk=first.pk).update(actual_home_goals=2, actual_away_goals=1)
        MatchPrediction.objects.filter(pk=second.pk).update(actual_home_goals=1, actual_away_goals=1)

        output = StringIO()
        call_command("audit_duplicate_fixtures", "--include-cross-competition", stdout=output)

        self.assertIn("Will skip (providers report different final scores", output.getvalue())
        self.assertIn("will skip: 1.", output.getvalue())
        self.assertIn("score=2-1", output.getvalue())
