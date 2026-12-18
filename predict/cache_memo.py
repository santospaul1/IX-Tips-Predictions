"""Per-request memo in front of the shared (database) cache.

Pages read the same team metadata and team profiles hundreds of times per
render; with the database cache every read is a query. Inside one web
request the first read of a key is kept and reused, and memo_prefetch loads
many keys with one query. Outside a request (cron, tests) every call goes
straight to the cache, so nothing can be served stale across requests.
"""
import contextvars
from contextlib import contextmanager

from django.core.cache import cache

_MISSING = object()
_memo = contextvars.ContextVar("ix_cache_memo", default=None)


@contextmanager
def request_memo():
    token = _memo.set({})
    try:
        yield
    finally:
        _memo.reset(token)


def memo_get(key, default=None):
    """cache.get(key), answered from this request's memo when read before."""
    memo = _memo.get()
    if memo is None:
        return cache.get(key, default)
    if key not in memo:
        memo[key] = cache.get(key, _MISSING)
    value = memo[key]
    return default if value is _MISSING else value


def memo_prefetch(keys):
    """Load every key this request has not read yet with one get_many call."""
    memo = _memo.get()
    if memo is None:
        return
    wanted = [key for key in dict.fromkeys(keys) if key not in memo]
    if not wanted:
        return
    found = cache.get_many(wanted)
    for key in wanted:
        memo[key] = found.get(key, _MISSING)


def memo_set(key, value, timeout=None):
    """cache.set that keeps this request's memo in step."""
    cache.set(key, value, timeout=timeout)
    memo = _memo.get()
    if memo is not None:
        memo[key] = value
