"""
Run scheduled IX-Tips jobs without Celery/Redis.

Each job is invoked synchronously by supercronic (see /code/crontab).
This replaces the old Celery worker + beat setup, which polled the Redis
broker 24/7 and exhausted the Upstash monthly command limit.

Usage:
    python manage.py run_task <job> [--date YYYY-MM-DD]
"""
import time

from django.core.management.base import BaseCommand

from predict.constants import COMPETITIONS


class Command(BaseCommand):
    help = "Run a scheduled IX-Tips job (no Celery/Redis required)."

    JOBS = (
        "predictions",  # generate predictions for upcoming fixtures
        "training",     # refresh training data, then retrain every model
        "odds",         # refresh odds + rebuild top picks
        "tables",       # refresh league standings
        "metadata",     # refresh team metadata (crests, names)
        "live",         # refresh live status, scores, top picks
        "warmform",     # build model bundles -> populate shared team_profiles (recent form)
        "lfrefresh",    # refresh Live-Football-Data season dumps (once/day, quota-bound)
        "grade",        # grade every ungraded past Top Pick (one-off backlog catch-up)
        "scorers",      # refresh top-scorer lists for leagues playing soon
    )

    def add_arguments(self, parser):
        parser.add_argument("job", choices=self.JOBS)
        parser.add_argument("--date", default=None, help="Optional match date (YYYY-MM-DD)")

    def handle(self, *args, **opts):
        job = opts["job"]
        match_date = opts.get("date")
        started = time.time()
        self.stdout.write(f"[run_task] starting '{job}'")

        # Imported lazily so a failing import in one task doesn't block others
        from predict import tasks

        if job == "predictions":
            self._run_predictions(tasks, match_date)
        elif job == "training":
            tasks.cache_training_data()
            # Retrain on the fresh data so models never age past a day and
            # web pages (which may not train inline) always find one cached.
            self._warm_form(force=True)
        elif job == "odds":
            tasks.refresh_daily_odds_cache()
        elif job == "tables":
            tasks.refresh_all_league_tables()
        elif job == "metadata":
            tasks.update_metadata_task()
        elif job == "live":
            tasks.refresh_live_match_data()
        elif job == "warmform":
            self._warm_form()
        elif job == "scorers":
            refreshed = tasks.refresh_competition_scorers()
            self.stdout.write(f"[run_task] scorers for {len(refreshed)} competitions: {refreshed}")
        elif job == "lfrefresh":
            self._lf_refresh()
        elif job == "grade":
            from predict.utils import grade_pending_top_picks
            graded = grade_pending_top_picks(lookback_days=None)
            self.stdout.write(f"[run_task] graded {graded} Top Picks")

        elapsed = time.time() - started
        self.stdout.write(f"[run_task] finished '{job}' in {elapsed:.1f}s")

    def _warm_form(self, force=False):
        """
        Build each competition's model bundle into the shared file cache (and
        its team_profiles, making recent form available on every machine).

        force=True retrains even when a cached model exists; the web app picks
        up the new files within an hour without a restart.
        """
        from predict.utils import _MODEL_REGISTRY, get_or_train_model_bundle

        for comp in COMPETITIONS:
            self.stdout.write(f"[run_task] {'training' if force else 'warming'} model for {comp}")
            try:
                get_or_train_model_bundle(comp, force_refresh=force)
            except Exception as exc:
                self.stderr.write(f"[run_task] {comp} warmform failed: {exc}")
            finally:
                # The bundle is on disk now; free memory before the next one
                # so a full run stays within the small VM's RAM.
                _MODEL_REGISTRY.pop(comp, None)

    def _lf_refresh(self):
        """
        Force the once-daily season-dump fetch for each Live-Football-Data league
        so all other reads that day hit the cache (respects the 100/month quota).
        """
        from predict.constants import LIVEFOOTBALL_LEAGUE_IDS
        from predict.providers import lf_refresh_season

        for comp in LIVEFOOTBALL_LEAGUE_IDS:
            try:
                n = lf_refresh_season(comp)
                self.stdout.write(f"[run_task] LF refreshed {comp}: {n} matches")
            except Exception as exc:
                self.stderr.write(f"[run_task] LF refresh {comp} failed: {exc}")

    def _run_predictions(self, tasks, match_date):
        """
        Sequential replacement for the old Celery staggered scheduler.
        Runs one competition at a time to keep peak memory low.
        """
        # Pre-compute cross-league ELO once before the competition loop so the
        # first competition doesn't block while computing it (cold training-data
        # caches would cause 30+ min of API fetches inside the first prediction).
        try:
            from predict.utils import _get_global_elo
            gelo = _get_global_elo()
            self.stdout.write(f"[run_task] global ELO ready: {len(gelo)} teams")
        except Exception as e:
            self.stderr.write(f"[run_task] global ELO skipped: {e}")

        summaries = []
        for comp in COMPETITIONS:
            self.stdout.write(f"[run_task] predicting {comp}")
            try:
                summary = tasks.predict_next_fixtures_for_competition(comp, match_date)
                if summary:
                    summaries.append(summary)
                    self.stdout.write(
                        "[run_task] coverage {competition}: status={status}, training={training_entries}, "
                        "fixtures={fixture_count}, saved={saved_predictions}".format(**summary)
                    )
            except Exception as exc:  # one competition failing shouldn't stop the rest
                self.stderr.write(f"[run_task] {comp} failed: {exc}")
        generated = sum(item.get("saved_predictions", 0) for item in summaries)
        without_fixtures = [item["competition"] for item in summaries if item.get("status") == "no_fixtures"]
        self.stdout.write(
            f"[run_task] summary: {len(summaries)} competitions reported, {generated} predictions saved; "
            f"no-fixture leagues: {', '.join(without_fixtures) if without_fixtures else 'none'}"
        )
