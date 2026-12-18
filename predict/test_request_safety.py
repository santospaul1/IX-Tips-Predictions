import os
import subprocess
import sys
import time
from unittest.mock import MagicMock, patch

from django.conf import settings
from django.core.cache import cache
from django.http import HttpResponse
from django.test import SimpleTestCase, TestCase

from predict import utils
from predict.request_context import (
    WebRequestMiddleware, allow_heavy_work, in_web_request, web_request_scope,
)


class RequestScopeTests(SimpleTestCase):
    def test_middleware_marks_web_requests_and_staff_views_can_opt_out(self):
        seen = {}

        @allow_heavy_work
        def heavy_view(request):
            seen["heavy"] = in_web_request()
            return HttpResponse()

        def normal_view(request):
            seen["normal"] = in_web_request()
            return heavy_view(request)

        WebRequestMiddleware(normal_view)(MagicMock())
        self.assertEqual(seen, {"normal": True, "heavy": False})
        self.assertFalse(in_web_request())

    def test_middleware_is_installed(self):
        self.assertIn("predict.request_context.WebRequestMiddleware", settings.MIDDLEWARE)


class ModelLoadingTests(SimpleTestCase):
    def setUp(self):
        utils._MODEL_REGISTRY.pop("TST", None)
        utils._MODEL_REGISTRY_CHECKED_AT.pop("TST", None)
        self.addCleanup(utils._MODEL_REGISTRY.pop, "TST", None)
        self.store = MagicMock()
        self.store.get.return_value = None
        patcher = patch("django.core.cache.caches", {"model_cache": self.store})
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_web_requests_never_train_inline(self):
        with patch("predict.utils.fetch_training_data_all_seasons") as fetch, web_request_scope():
            self.assertIsNone(utils.get_or_train_model_bundle("TST"))
        fetch.assert_not_called()

    def test_jobs_still_train_when_nothing_is_cached(self):
        bundle = ("home", "away", {"feature_columns": [], "team_profiles": {}})
        with patch("predict.utils.fetch_training_data_all_seasons", return_value=MagicMock(empty=False)), \
                patch("predict.utils.train_competition_models", return_value=bundle), \
                patch("predict.utils._store_team_profiles"):
            self.assertIs(utils.get_or_train_model_bundle("TST"), bundle)
        self.store.set.assert_called_once()

    def test_running_app_picks_up_models_retrained_by_cron(self):
        old = ("old", "old", {"feature_columns": [], "team_profiles": {}})
        new = ("new", "new", {"feature_columns": [], "team_profiles": {}})
        utils._MODEL_REGISTRY["TST"] = old
        # Last checked over an hour ago, measured from now so the test holds on
        # a freshly booted machine too.
        utils._MODEL_REGISTRY_CHECKED_AT["TST"] = time.monotonic() - utils.MODEL_REGISTRY_RECHECK_SECONDS - 1
        self.store.get.return_value = new
        with patch("predict.utils._store_team_profiles"), web_request_scope():
            self.assertIs(utils.get_or_train_model_bundle("TST"), new)

    def test_model_never_rechecked_is_checked_even_soon_after_boot(self):
        old = ("old", "old", {"feature_columns": [], "team_profiles": {}})
        new = ("new", "new", {"feature_columns": [], "team_profiles": {}})
        utils._MODEL_REGISTRY["TST"] = old  # loaded, never rechecked
        self.store.get.return_value = new
        # Machine booted 10 minutes ago.
        with patch("predict.utils.time.monotonic", return_value=600.0), \
                patch("predict.utils._store_team_profiles"), web_request_scope():
            self.assertIs(utils.get_or_train_model_bundle("TST"), new)

    def test_loaded_model_is_kept_when_file_cache_expired(self):
        old = ("old", "old", {"feature_columns": [], "team_profiles": {}})
        utils._MODEL_REGISTRY["TST"] = old
        utils._MODEL_REGISTRY_CHECKED_AT["TST"] = time.monotonic() - utils.MODEL_REGISTRY_RECHECK_SECONDS - 1
        with patch("predict.utils.fetch_training_data_all_seasons") as fetch:
            self.assertIs(utils.get_or_train_model_bundle("TST"), old)
        fetch.assert_not_called()


class ProviderFastFailTests(SimpleTestCase):
    def test_football_data_calls_fail_fast_during_web_requests(self):
        from predict import providers
        with patch("predict.providers.requests.get", side_effect=ConnectionError) as get, \
                patch("time.sleep") as sleep, web_request_scope():
            self.assertEqual(providers._fd_get("matches", retries=2), {})
        self.assertEqual(get.call_count, 1)
        self.assertLessEqual(get.call_args.kwargs["timeout"], 6)
        sleep.assert_not_called()

    def test_jobs_keep_retrying(self):
        from predict import providers
        with patch("predict.providers.requests.get", side_effect=ConnectionError) as get, \
                patch("time.sleep"):
            providers._fd_get("matches", retries=2)
        self.assertEqual(get.call_count, 2)


class StandingsCacheTests(TestCase):
    def test_global_elo_is_not_built_inside_a_web_request(self):
        cache.delete(utils.GLOBAL_ELO_CACHE_KEY)
        with patch("predict.utils.compute_cross_league_elo") as compute, web_request_scope():
            self.assertEqual(utils._get_global_elo(), {})
        compute.assert_not_called()

    def test_empty_standings_are_cached_and_reads_do_not_write(self):
        cache.delete("standings_TST")
        with patch("predict.providers.dispatch_provider", return_value=[]) as dispatch, \
                patch("predict.providers.is_af", return_value=False):
            self.assertEqual(utils.get_league_table("TST"), [])
            with patch("predict.utils.cache.set") as cache_set:
                self.assertEqual(utils.get_league_table("TST"), [])
                cache_set.assert_not_called()
        self.assertEqual(dispatch.call_count, 1)


class SettingsSafetyTests(SimpleTestCase):
    def _import_settings(self, **env):
        clean = {k: v for k, v in os.environ.items() if k not in {"SECRET_KEY", "DEBUG"}}
        clean.update(env)
        return subprocess.run(
            [sys.executable, "-c", "import score_predictor.settings as s; print(s.DEBUG)"],
            cwd=settings.BASE_DIR, env=clean, capture_output=True, text=True,
        )

    def test_missing_secret_key_refuses_to_start_unless_debug(self):
        result = self._import_settings(SECRET_KEY="", DEBUG="False")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("SECRET_KEY is not set", result.stderr)
        self.assertEqual(self._import_settings(SECRET_KEY="", DEBUG="True").returncode, 0)

    def test_debug_is_off_unless_explicitly_enabled(self):
        result = self._import_settings(SECRET_KEY="x" * 50)
        if "DEBUG=" not in (settings.BASE_DIR / ".env").read_text() if (settings.BASE_DIR / ".env").exists() else True:
            self.assertEqual(result.stdout.strip(), "False")


class TrainingRefreshTests(TestCase):
    """The nightly retrain must learn from the latest results."""

    def setUp(self):
        cache.clear()

    def _frame(self, rows):
        import pandas as pd
        return pd.DataFrame({
            "home_team": ["A"] * rows, "away_team": ["B"] * rows,
            "home_goals": [1] * rows, "away_goals": [0] * rows,
            "utc_date": ["2026-12-01"] * rows,
        })

    def test_training_rows_are_rebuilt_daily_for_every_provider(self):
        from predict import tasks
        cache.set("training_data_PL", self._frame(100), 60 * 60 * 24 * 7)
        fresh = self._frame(101)  # one new result since yesterday
        with patch.object(tasks, "COMPETITIONS", {"PL": "Premier League"}), \
                patch.object(tasks, "fetch_training_data_all_seasons", return_value=fresh) as fetch:
            tasks.cache_training_data()
        fetch.assert_called_once_with("PL")
        self.assertIsNone(cache.get("training_data_PL"))  # rebuilt, not the 7-day copy

    def test_provider_outage_keeps_previous_rows(self):
        from predict import tasks
        cache.set("training_data_PL", self._frame(100), 60 * 60 * 24 * 7)
        with patch.object(tasks, "COMPETITIONS", {"PL": "Premier League"}), \
                patch.object(tasks, "fetch_training_data_all_seasons", return_value=self._frame(10)):
            tasks.cache_training_data()
        self.assertEqual(len(cache.get("training_data_PL")), 100)

    def test_football_data_past_seasons_are_cached(self):
        from predict import providers
        reply = {"matches": [{"id": 1}]}
        with patch.object(providers, "_fd_get", return_value=reply) as get, \
                patch.object(providers, "_fd_normalize_match", side_effect=lambda m: m):
            providers.fd_fetch_matches_by_season("PL", 2020)
            providers.fd_fetch_matches_by_season("PL", 2020)
        self.assertEqual(get.call_count, 1)
