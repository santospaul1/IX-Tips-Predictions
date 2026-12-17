from datetime import date, timedelta
from unittest.mock import patch

from django.core.cache import cache
from django.http import HttpResponse
from django.test import RequestFactory, TestCase

from predict.models import MatchPrediction, TopPick
from predict.views import build_won_slip_groups, top_picks_view


def _plain_metadata(name, competition_code=None, provider_crest=None):
    return {"shortName": name, "crest": ""}


class TopPicksDateFilterTests(TestCase):
    def setUp(self):
        cache.clear()
        self.today = date(2026, 12, 17)
        self.factory = RequestFactory()
        for target in (
            patch("predict.views.timezone.localdate", return_value=self.today),
            patch("predict.views.get_team_metadata", side_effect=_plain_metadata),
            patch("predict.views.update_actuals_for_top_picks"),
            patch("predict.views.get_top_predictions_for_variant", return_value={}),
            patch("predict.views.get_or_train_model_bundle", return_value=None),
        ):
            target.start()
            self.addCleanup(target.stop)
        render = patch(
            "predict.views.render",
            side_effect=lambda request, template, context: HttpResponse("ok"),
        )
        self.render = render.start()
        self.addCleanup(render.stop)

    def pick(self, day, variant, home, tip):
        return TopPick.objects.create(
            match_date=day, home_team=home, away_team=f"{home} Opp",
            variant=variant, tip=tip, confidence=70,
        )

    def picks_for(self, params):
        response = top_picks_view(self.factory.get("/top-picks/", params))
        self.assertEqual(response.status_code, 200)
        context = self.render.call_args.args[2]
        return context, {pick["home_team"] for pick in context["page_obj"].object_list}

    def test_gg_over_and_12_tips_follow_the_selected_date(self):
        tomorrow = self.today + timedelta(days=1)
        for variant, tip in (("5", "12"), ("6", "GG"), ("7", "Over 2.5")):
            self.pick(self.today, variant, f"Today{variant}", tip)
            self.pick(tomorrow, variant, f"Tomorrow{variant}", tip)

            context, homes = self.picks_for({"variant": variant, "match_date": tomorrow.isoformat()})

            self.assertEqual(homes, {f"Tomorrow{variant}"})
            self.assertEqual(context["selected_date"], tomorrow)

    def test_past_date_can_be_browsed_for_gg(self):
        yesterday = self.today - timedelta(days=1)
        self.pick(yesterday, "6", "Yesterday", "GG")

        _context, homes = self.picks_for({"variant": "6", "match_date": yesterday.isoformat()})

        self.assertEqual(homes, {"Yesterday"})


@patch("predict.views.get_team_metadata", side_effect=_plain_metadata)
class WonSlipGroupsTests(TestCase):
    day = date(2026, 12, 10)

    def setUp(self):
        cache.clear()

    def pick(self, variant, home, is_correct, day=None):
        return TopPick.objects.create(
            match_date=day or self.day, home_team=home, away_team=f"{home} Opp",
            variant=variant, tip="1", confidence=70, odds=1.5,
            actual_tip="1" if is_correct is not None else None, is_correct=is_correct,
        )

    def test_only_fully_won_slips_are_returned(self, _meta):
        self.pick("1", "A", True)
        self.pick("1", "B", True)
        self.pick("2", "C", True)
        self.pick("2", "D", False)  # lost slip
        self.pick("5", "E", True, day=self.day + timedelta(days=1))
        self.pick("5", "F", None, day=self.day + timedelta(days=1))  # pending slip

        groups = build_won_slip_groups()

        self.assertEqual([(g["variant"], g["legs_count"]) for g in groups], [("1", 2)])
        self.assertEqual(groups[0]["combined_odds"], 2.25)

    def test_gg_and_over_filters_only_return_their_variant(self, _meta):
        self.pick("1", "A", True)
        self.pick("6", "G", True)
        self.pick("7", "O", True)

        self.assertEqual([g["variant"] for g in build_won_slip_groups("6")], ["6"])
        self.assertEqual([g["variant"] for g in build_won_slip_groups("7")], ["7"])

    def test_leg_without_stored_prediction_does_not_crash(self, _meta):
        self.pick("1", "Unknown", True)

        groups = build_won_slip_groups()

        self.assertEqual(groups[0]["legs"][0].actual_score, None)

    def test_leg_shows_score_from_alias_named_prediction(self, _meta):
        TopPick.objects.create(
            match_date=self.day, home_team="Man Utd", away_team="Fulham",
            variant="1", tip="1", confidence=70, actual_tip="1", is_correct=True,
        )
        MatchPrediction.objects.create(
            match_id="x", competition="PL", match_date=self.day,
            home_team="Manchester United FC", away_team="Fulham FC",
            actual_home_goals=2, actual_away_goals=0, status="FINISHED",
        )

        groups = build_won_slip_groups()

        self.assertEqual(groups[0]["legs"][0].actual_score, "2 - 0")
