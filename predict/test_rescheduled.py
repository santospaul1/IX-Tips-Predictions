"""A match stored on two dates is one match; Kenyan team codes are full clubs."""
from datetime import timedelta
from io import StringIO
from unittest.mock import patch

from django.core.management import call_command
from django.test import SimpleTestCase, TestCase
from django.utils import timezone

from predict.fixture_sources import reconcile_provider_fixtures
from predict.models import MatchPrediction, TopPick
from predict.team_names import canonical_team_key
from predict.utils import normalize_display_team_name


def fixture(home, away, provider, day):
    return {
        "homeTeam": {"name": home}, "awayTeam": {"name": away},
        "utcDate": f"{day.isoformat()}T15:00:00Z", "status": "TIMED",
        "_source_provider": provider,
    }


@patch("predict.fixture_sources._provider_order", return_value=["FD", "AF"])
@patch("predict.fixture_sources.provider_configuration", return_value=(True, ""))
class RescheduledReconcileTests(TestCase):
    def setUp(self):
        self.day = timezone.localdate() + timedelta(days=2)
        self.earlier = self.day - timedelta(days=1)

    def row(self, match_id, home, away, day, provider="AF", **extra):
        return MatchPrediction.objects.create(
            match_id=match_id, competition="ESP2", match_date=day,
            home_team=home, away_team=away, source_provider=provider, **extra,
        )

    def test_new_date_replaces_the_unplayed_copy_on_the_old_date(self, *_):
        self.row("old", "Sevilla", "R Racing Club", self.earlier)
        TopPick.objects.create(match_date=self.earlier, home_team="Sevilla",
                               away_team="R Racing Club", variant="1", tip="1", confidence=60)
        incoming = [fixture("Sevilla", "Santander", "AF", self.day)]

        result = reconcile_provider_fixtures("ESP2", self.day.isoformat(), incoming)

        self.assertEqual(result, incoming)
        self.assertFalse(MatchPrediction.objects.filter(match_date=self.earlier).exists())
        self.assertFalse(TopPick.objects.exists())

    def test_better_feeds_date_wins_over_a_fallback_copy(self, *_):
        kept = self.row("fd", "Sevilla", "Racing Santander", self.earlier, provider="FD")

        result = reconcile_provider_fixtures(
            "ESP2", self.day.isoformat(), [fixture("Sevilla", "Racing Santander", "AF", self.day)],
        )

        self.assertEqual(result, [])
        self.assertEqual(list(MatchPrediction.objects.values_list("pk", flat=True)), [kept.pk])

    def test_played_copy_is_kept(self, *_):
        played = self.row("p", "Eibar", "Huesca", self.earlier, actual_home_goals=1, actual_away_goals=0)

        result = reconcile_provider_fixtures(
            "ESP2", self.day.isoformat(), [fixture("Eibar", "Huesca", "AF", self.day)],
        )

        self.assertEqual(result, [])
        self.assertTrue(MatchPrediction.objects.filter(pk=played.pk).exists())

    def test_reverse_fixture_is_a_different_match(self, *_):
        self.row("leg1", "Huesca", "Eibar", self.earlier)

        reconcile_provider_fixtures("ESP2", self.day.isoformat(), [fixture("Eibar", "Huesca", "AF", self.day)])

        self.assertTrue(MatchPrediction.objects.filter(match_id="leg1").exists())


class MergeRescheduledCommandTests(TestCase):
    def setUp(self):
        self.day = timezone.localdate()

    def row(self, match_id, home, away, offset, **extra):
        return MatchPrediction.objects.create(
            match_id=match_id, competition="ROU", match_date=self.day + timedelta(days=offset),
            home_team=home, away_team=away, source_provider="AF", **extra,
        )

    def test_dry_run_changes_nothing_and_apply_keeps_one_copy(self):
        self.row("a", "Rapid", "Petrolul", 0)
        kept = self.row("b", "Rapid", "Petrolul 52", 1, status="IN_PLAY")
        self.row("far", "Rapid", "Petrolul", 40)  # a later meeting, not a copy

        out = StringIO()
        call_command("merge_rescheduled_fixtures", stdout=out)
        self.assertIn("Rescheduled groups: 1", out.getvalue())
        self.assertEqual(MatchPrediction.objects.count(), 3)

        call_command("merge_rescheduled_fixtures", "--apply", stdout=StringIO())
        self.assertEqual(
            set(MatchPrediction.objects.values_list("match_id", flat=True)), {kept.match_id, "far"},
        )

    def test_conflicting_scores_are_left_alone(self):
        self.row("a", "Rapid", "Petrolul", 0, actual_home_goals=1, actual_away_goals=0)
        self.row("b", "Rapid", "Petrolul", 1, actual_home_goals=2, actual_away_goals=2)

        call_command("merge_rescheduled_fixtures", "--apply", stdout=StringIO(), stderr=StringIO())

        self.assertEqual(MatchPrediction.objects.count(), 2)


class TeamCodeTests(SimpleTestCase):
    def test_kenyan_codes_match_full_names(self):
        for code, name in [
            ("GOR", "Gor Mahia FC"), ("AFC", "Leopards SC"), ("TUS", "Tusker Football Club"),
            ("MUR", "Muranga Seal"), ("KPL", "Kenya Police FC"), ("3K", "3K FC"),
            ("KCB", "Kenya Commercial Bank"), ("ULI", "Ulinzi Stars FC"),
        ]:
            self.assertEqual(canonical_team_key(code), canonical_team_key(name), code)
        self.assertNotEqual(canonical_team_key("NAI"), canonical_team_key("Nairobi City Stars"))

    def test_kenyan_codes_display_as_club_names(self):
        self.assertEqual(normalize_display_team_name("GOR", max_length=30), "Gor Mahia")
        self.assertEqual(normalize_display_team_name("KCB", max_length=30), "Kenya Commercial Bank")

    def test_racing_santander_spellings(self):
        key = canonical_team_key("Racing Santander")
        self.assertEqual(canonical_team_key("R Racing Club"), key)
        self.assertEqual(canonical_team_key("Santander"), key)
