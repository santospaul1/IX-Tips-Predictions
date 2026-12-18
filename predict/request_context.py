"""Know whether code is running inside a web request.

The site runs a single gunicorn worker, so one slow request blocks every
visitor. Expensive work (model training, the cross-league Elo build, provider
retries with back-off) is allowed in cron jobs and management commands, but
web requests only read what those jobs prepared and fail fast otherwise.
"""
import contextvars
import logging
from contextlib import contextmanager
from functools import wraps

logger = logging.getLogger(__name__)

_in_web_request = contextvars.ContextVar("ix_in_web_request", default=False)

# Timeout for a single provider call made while serving a page.
WEB_REQUEST_HTTP_TIMEOUT = 6


def in_web_request():
    return _in_web_request.get()


@contextmanager
def web_request_scope(active=True):
    token = _in_web_request.set(active)
    try:
        yield
    finally:
        _in_web_request.reset(token)


def allow_heavy_work(view_func):
    """Let a (staff-only) view train models and retry providers inline."""
    @wraps(view_func)
    def wrapper(*args, **kwargs):
        with web_request_scope(False):
            return view_func(*args, **kwargs)
    return wrapper


class WebRequestMiddleware:
    def __init__(self, get_response):
        self.get_response = get_response

    def __call__(self, request):
        from .cache_memo import request_memo

        with web_request_scope(True), request_memo():
            return self.get_response(request)
