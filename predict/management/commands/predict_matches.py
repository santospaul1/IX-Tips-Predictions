from datetime import timedelta

from django.core.management.base import BaseCommand
from django.utils.timezone import now

from predict.constants import API_TOKEN, COMPETITIONS
from predict.utils import fetch_matches_by_date, get_or_train_model_bundle, save_predictions


class Command(BaseCommand):
    help = "Predict upcoming fixtures and store them in the database"

    def handle(self, *args, **options):
        date_checked = now().date()
        max_days_ahead = 7

        for day in range(max_days_ahead):
            match_date = (date_checked + timedelta(days=day)).strftime("%Y-%m-%d")
            found_fixtures = False

            for comp_code in COMPETITIONS:
                matches = fetch_matches_by_date(API_TOKEN, comp_code, match_date)
                if not matches:
                    continue

                model_bundle = get_or_train_model_bundle(comp_code)
                if model_bundle is None:
                    self.stdout.write(self.style.WARNING(f"No model bundle available for {comp_code}"))
                    continue

                model_home, model_away, model_context = model_bundle
                saved = save_predictions(
                    matches,
                    model_home,
                    model_away,
                    model_context,
                    match_date=match_date,
                    competition_code=comp_code,
                )
                found_fixtures = found_fixtures or bool(saved)

            if found_fixtures:
                self.stdout.write(self.style.SUCCESS(f"Predictions stored or refreshed for {match_date}"))
                return

        self.stdout.write(self.style.WARNING("No fixtures found in the next 7 days."))
