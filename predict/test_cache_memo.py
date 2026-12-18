from unittest import mock

from django.core.cache import cache
from django.test import SimpleTestCase, override_settings

from predict.cache_memo import memo_get, memo_prefetch, memo_set, request_memo
from predict.request_context import web_request_scope

LOCMEM = {"default": {"BACKEND": "django.core.cache.backends.locmem.LocMemCache", "LOCATION": "memo-tests"}}


@override_settings(CACHES=LOCMEM)
class RequestMemoTests(SimpleTestCase):
    def setUp(self):
        cache.clear()

    def test_reads_inside_a_request_hit_the_cache_once(self):
        cache.set("k", 1)
        with request_memo(), mock.patch.object(cache, "get", wraps=cache.get) as get:
            self.assertEqual([memo_get("k") for _ in range(3)], [1, 1, 1])
        self.assertEqual(get.call_count, 1)

    def test_prefetch_loads_many_keys_with_one_call_and_remembers_misses(self):
        cache.set("a", "A")
        with request_memo():
            with mock.patch.object(cache, "get_many", wraps=cache.get_many) as get_many:
                memo_prefetch(["a", "b", "a"])
            with mock.patch.object(cache, "get") as get:
                self.assertEqual(memo_get("a"), "A")
                self.assertIsNone(memo_get("b"))
            get.assert_not_called()
        self.assertEqual(get_many.call_count, 1)

    def test_memo_does_not_outlive_the_request(self):
        cache.set("k", "old")
        with request_memo():
            memo_get("k")
        cache.set("k", "new")
        self.assertEqual(memo_get("k"), "new")
        with request_memo():
            self.assertEqual(memo_get("k"), "new")

    def test_memo_set_writes_through(self):
        with request_memo():
            memo_set("k", 5)
            self.assertEqual(memo_get("k"), 5)
        self.assertEqual(cache.get("k"), 5)


@override_settings(CACHES=LOCMEM)
class ScorerFetchTests(SimpleTestCase):
    def setUp(self):
        cache.clear()

    def test_pages_never_call_the_scorer_provider(self):
        from predict import utils

        with web_request_scope(True), mock.patch("predict.providers.dispatch_provider") as dispatch:
            self.assertEqual(utils.fetch_competition_scorers("PL"), [])
        dispatch.assert_not_called()

    def test_job_refreshes_even_when_cached(self):
        from predict import utils

        cache.set("competition_scorers::PL", [{"player": {"name": "Old"}}])
        fresh = [{"player": {"name": "New"}}]
        with mock.patch("predict.providers.dispatch_provider", return_value=fresh):
            self.assertEqual(utils.fetch_competition_scorers("PL", force_refresh=True), fresh)
        self.assertEqual(cache.get("competition_scorers::PL"), fresh)


class MarketScoreMemoTests(SimpleTestCase):
    def setUp(self):
        from predict import utils
        utils._MARKET_SCORE_MEMO.clear()

    def _prediction(self, home_goals=2, away_goals=1):
        return mock.Mock(home_team="A", away_team="B", predicted_home_goals=home_goals, predicted_away_goals=away_goals)

    def test_scores_are_reused_while_the_model_is_the_same_object(self):
        from predict import utils

        context = {"trained_at": 1}
        with mock.patch.object(utils, "score_top_pick_markets", return_value=([("1", 70.0)], {"f": 1})) as score:
            first = utils.score_top_pick_markets_cached(self._prediction(), context, "PL")
            second = utils.score_top_pick_markets_cached(self._prediction(), context, "PL")
        self.assertEqual(first, second)
        self.assertEqual(score.call_count, 1)

    def test_a_new_model_or_a_changed_prediction_is_scored_again(self):
        from predict import utils

        with mock.patch.object(utils, "score_top_pick_markets", return_value=([("1", 70.0)], {})) as score:
            utils.score_top_pick_markets_cached(self._prediction(), {"trained_at": 1}, "PL")
            utils.score_top_pick_markets_cached(self._prediction(), {"trained_at": 2}, "PL")
            utils.score_top_pick_markets_cached(self._prediction(3, 1), {"trained_at": 2}, "PL")
        self.assertEqual(score.call_count, 3)

    def test_callers_cannot_change_the_memoised_result(self):
        from predict import utils

        context = {}
        with mock.patch.object(utils, "score_top_pick_markets", return_value=([("1", 70.0)], {"f": 1})):
            ranked, features = utils.score_top_pick_markets_cached(self._prediction(), context, "PL")
            ranked.clear(); features.clear()
            self.assertEqual(utils.score_top_pick_markets_cached(self._prediction(), context, "PL"), ([("1", 70.0)], {"f": 1}))


class ModelRegistryReloadTests(SimpleTestCase):
    def _bundle(self, stamp):
        return ("home", "away", {"feature_columns": [], "team_profiles": {}, "trained_at": stamp})

    def _reload(self, in_memory, on_disk):
        from predict import utils

        store = mock.Mock(); store.get.return_value = on_disk
        utils._MODEL_REGISTRY["ZZ"] = in_memory
        utils._MODEL_REGISTRY_CHECKED_AT.pop("ZZ", None)
        try:
            with mock.patch("django.core.cache.caches", {"model_cache": store}), \
                    mock.patch.object(utils, "_store_team_profiles"):
                return utils.get_or_train_model_bundle("ZZ")
        finally:
            utils._MODEL_REGISTRY.pop("ZZ", None)
            utils._MODEL_REGISTRY_CHECKED_AT.pop("ZZ", None)

    def test_same_training_run_keeps_the_loaded_object(self):
        loaded = self._bundle(5.0)
        self.assertIs(self._reload(loaded, self._bundle(5.0)), loaded)

    def test_retrained_model_replaces_the_loaded_object(self):
        newer = self._bundle(6.0)
        self.assertIs(self._reload(self._bundle(5.0), newer), newer)

    def test_unstamped_models_are_always_replaced(self):
        on_disk = ("h", "a", {"feature_columns": [], "team_profiles": {}})
        self.assertIs(self._reload(("h", "a", {"feature_columns": [], "team_profiles": {}}), on_disk), on_disk)
