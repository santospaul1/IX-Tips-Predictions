from datetime import date
from types import SimpleNamespace
from unittest.mock import patch

from django.test import TestCase

from predict.models import MatchPrediction
from predict.utils import dedupe_fixture_rows, fixture_identity_key, save_predictions


def _plain_metadata(name, competition_code=None, provider_crest=None):
    return {"shortName": name, "crest": ""}


@patch("predict.utils.get_team_metadata", side_effect=_plain_metadata)
class FixtureIdentityTests(TestCase):
    day = date(2026, 12, 19)

    def test_identity_ignores_competition_label_and_team_aliases(self, _meta):
        self.assertEqual(
            fixture_identity_key(self.day, "Manchester United FC", "Fulham FC", "PL"),
            fixture_identity_key(self.day, "Manchester Utd", "Fulham", "EPL"),
        )

    def test_identity_distinguishes_different_dates_and_fixtures(self, _meta):
        base = fixture_identity_key(self.day, "Arsenal", "Chelsea", "PL")
        self.assertNotEqual(base, fixture_identity_key(date(2026, 12, 20), "Arsenal", "Chelsea", "PL"))
        self.assertNotEqual(base, fixture_identity_key(self.day, "Chelsea", "Arsenal", "PL"))

    def test_identity_uses_provider_short_name_from_metadata(self, meta):
        meta.side_effect = lambda name, code=None, provider_crest=None: {
            "shortName": "Man United" if name == "Manchester United FC" else name,
        }
        self.assertEqual(
            fixture_identity_key(self.day, "Manchester United FC", "Fulham", "PL"),
            fixture_identity_key(self.day, "Man Utd", "Fulham", "PL"),
        )

    def test_dedupe_keeps_first_appearance_order_and_prefers_settled_row(self, _meta):
        rows = [
            SimpleNamespace(pk=1, match_date=self.day, home_team="Arsenal FC", away_team="Chelsea FC",
                            competition="PL", actual_home_goals=None, actual_away_goals=None, status="TIMED"),
            SimpleNamespace(pk=2, match_date=self.day, home_team="Leeds", away_team="Everton",
                            competition="PL", actual_home_goals=None, actual_away_goals=None, status="TIMED"),
            SimpleNamespace(pk=3, match_date=self.day, home_team="Arsenal", away_team="Chelsea",
                            competition="ENG1", actual_home_goals=2, actual_away_goals=1, status="FINISHED"),
        ]
        self.assertEqual([row.pk for row in dedupe_fixture_rows(rows)], [3, 2])

    def test_second_provider_with_other_competition_label_does_not_duplicate(self, _meta):
        first = save_predictions(
            [{"id": 1, "homeTeam": {"name": "Arsenal FC"}, "awayTeam": {"name": "Chelsea FC"},
              "predicted_home_goals": 2, "predicted_away_goals": 1}],
            match_date=self.day.isoformat(), competition_code="PL",
        )
        second = save_predictions(
            [{"id": 77, "homeTeam": {"name": "Arsenal"}, "awayTeam": {"name": "Chelsea"},
              "predicted_home_goals": 0, "predicted_away_goals": 0}],
            match_date=self.day.isoformat(), competition_code="ENG-PREMIER",
        )

        self.assertEqual(MatchPrediction.objects.filter(match_date=self.day).count(), 1)
        self.assertEqual(first[0].pk, second[0].pk)
        stored = MatchPrediction.objects.get(match_date=self.day)
        # The first stored forecast is kept, not overwritten by the alias feed.
        self.assertEqual((stored.competition, stored.predicted_home_goals), ("PL", 2))

    def test_distinct_fixtures_on_same_day_are_all_saved(self, _meta):
        save_predictions(
            [
                {"id": 1, "homeTeam": {"name": "Arsenal"}, "awayTeam": {"name": "Chelsea"}},
                {"id": 2, "homeTeam": {"name": "Leeds"}, "awayTeam": {"name": "Everton"}},
            ],
            match_date=self.day.isoformat(), competition_code="PL",
        )
        save_predictions(
            [{"id": 3, "homeTeam": {"name": "Real Madrid"}, "awayTeam": {"name": "Girona"}}],
            match_date=self.day.isoformat(), competition_code="PD",
        )
        self.assertEqual(MatchPrediction.objects.filter(match_date=self.day).count(), 3)
