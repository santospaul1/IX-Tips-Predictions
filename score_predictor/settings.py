import os
import sys
import warnings
import dj_database_url
from pathlib import Path
from datetime import timedelta

BASE_DIR = Path(__file__).resolve().parent.parent


def load_env_file(env_path):
    if not env_path.exists():
        return
    for raw_line in env_path.read_text().splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if value and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        os.environ.setdefault(key, value)


load_env_file(BASE_DIR / ".env")

# ── Security ──────────────────────────────────────────────────────────────────

# Fail closed: debug mode (tracebacks, settings and SQL shown to visitors) must
# be switched on explicitly, e.g. DEBUG=True in a local .env.
DEBUG = os.environ.get("DEBUG", "False").strip().lower() in {"1", "true", "yes", "on"}

SECRET_KEY = os.environ.get("SECRET_KEY", "").strip()
if not SECRET_KEY:
    if not DEBUG:
        from django.core.exceptions import ImproperlyConfigured

        raise ImproperlyConfigured(
            "SECRET_KEY is not set. Add a long random SECRET_KEY to the deployment "
            ".env (python -c \"import secrets; print(secrets.token_urlsafe(50))\"), "
            "or set DEBUG=True for local development."
        )
    # Local development only: a throwaway key, so sessions reset on restart.
    from django.core.management.utils import get_random_secret_key

    SECRET_KEY = get_random_secret_key()

ALLOWED_HOSTS = [
    host.strip()
    for host in os.environ.get("ALLOWED_HOSTS", "127.0.0.1,localhost").split(",")
    if host.strip()
]

# HTTPS is enabled only when the deployment explicitly configures it. The
# Oracle VM currently serves HTTP through Nginx; forcing HTTPS without a TLS
# listener makes the entire site unreachable.
USE_HTTPS = os.environ.get("USE_HTTPS", "True").strip().lower() in {
    "1", "true", "yes", "on"
}

# Respect explicitly configured origins (including the active HTTP IP origin).
configured_csrf_origins = os.environ.get("CSRF_TRUSTED_ORIGINS", "").strip()
if configured_csrf_origins:
    CSRF_TRUSTED_ORIGINS = [
        origin.strip()
        for origin in configured_csrf_origins.split(",")
        if origin.strip()
    ]
else:
    scheme = "https" if USE_HTTPS else "http"
    CSRF_TRUSTED_ORIGINS = [
        f"{scheme}://{host}"
        for host in ALLOWED_HOSTS
        if host not in {"127.0.0.1", "localhost"}
    ] + ["http://127.0.0.1:8000", "http://localhost:8000"]

CORS_ALLOW_ALL_ORIGINS = DEBUG

# Empty entries can occur when the environment variable is unset, blank, or
# contains a trailing comma. django-cors-headers rejects "" as an origin.
# Strip whitespace and discard empty values before Django's system checks.
CORS_ALLOWED_ORIGINS = (
    [
        origin.strip()
        for origin in os.environ.get("CORS_ALLOWED_ORIGINS", "").split(",")
        if origin.strip()
    ]
    if not DEBUG
    else []
)

# ── Apps ──────────────────────────────────────────────────────────────────────

INSTALLED_APPS = [
    "django.contrib.admin",
    "django.contrib.auth",
    "django.contrib.contenttypes",
    "django.contrib.sessions",
    "django.contrib.messages",
    "django.contrib.staticfiles",
    "predict",
    "django_celery_beat",
    "corsheaders",
    "rest_framework",
    "rest_framework_simplejwt",
]

# ── Middleware ────────────────────────────────────────────────────────────────

MIDDLEWARE = [
    "django.middleware.security.SecurityMiddleware",
    "whitenoise.middleware.WhiteNoiseMiddleware",   # static files in production
    "predict.request_context.WebRequestMiddleware",  # pages never train models or retry providers inline
    "django.middleware.cache.UpdateCacheMiddleware",  # page cache (must be first after security)
    "predict.middleware.RequestPerformanceMiddleware",  # opt-in request/SQL timing
    "django.contrib.sessions.middleware.SessionMiddleware",
    "corsheaders.middleware.CorsMiddleware",
    "django.middleware.common.CommonMiddleware",
    "django.middleware.csrf.CsrfViewMiddleware",
    "django.contrib.auth.middleware.AuthenticationMiddleware",
    "django.contrib.messages.middleware.MessageMiddleware",
    "django.middleware.clickjacking.XFrameOptionsMiddleware",
    "django.middleware.cache.FetchFromCacheMiddleware",  # page cache (must be last)
]

CACHE_MIDDLEWARE_SECONDS = 300      # cache pages for 5 minutes
CACHE_MIDDLEWARE_KEY_PREFIX = "ixtips"
CACHE_MIDDLEWARE_ALIAS = "pages"

# Opt-in request telemetry. Enable with IXTIPS_PERF_LOGGING=1; no SQL text is logged.
PERF_LOGGING_ENABLED = os.environ.get("IXTIPS_PERF_LOGGING", "0").strip().lower() in {"1", "true", "yes", "on"}
PERF_LOG_MIN_MS = float(os.environ.get("IXTIPS_PERF_LOG_MIN_MS", "100"))

ROOT_URLCONF = "score_predictor.urls"

TEMPLATES = [
    {
        "BACKEND": "django.template.backends.django.DjangoTemplates",
        "DIRS": [],
        "APP_DIRS": True,
        "OPTIONS": {
            "context_processors": [
                "django.template.context_processors.debug",
                "django.template.context_processors.request",
                "django.contrib.auth.context_processors.auth",
                "django.contrib.messages.context_processors.messages",
            ],
        },
    },
]

WSGI_APPLICATION = "score_predictor.wsgi.application"

# ── Database ──────────────────────────────────────────────────────────────────
# Uses PostgreSQL on Railway (DATABASE_URL env var), falls back to SQLite locally.

DATABASE_URL = os.environ.get("DATABASE_URL")

if DATABASE_URL:
    DATABASES = {"default": dj_database_url.parse(DATABASE_URL, conn_max_age=600)}
else:
    DATABASES = {
        "default": {
            "ENGINE": "django.db.backends.sqlite3",
            "NAME": BASE_DIR / "db.sqlite3",
        }
    }

# ── Password validation ───────────────────────────────────────────────────────

AUTH_PASSWORD_VALIDATORS = [
    {"NAME": "django.contrib.auth.password_validation.UserAttributeSimilarityValidator"},
    {"NAME": "django.contrib.auth.password_validation.MinimumLengthValidator"},
    {"NAME": "django.contrib.auth.password_validation.CommonPasswordValidator"},
    {"NAME": "django.contrib.auth.password_validation.NumericPasswordValidator"},
]

# ── Internationalisation ──────────────────────────────────────────────────────

LANGUAGE_CODE = "en-us"
TIME_ZONE = "Africa/Nairobi"
USE_I18N = True
USE_TZ = True

# ── Static files ──────────────────────────────────────────────────────────────

STATIC_URL = "/static/"
STATICFILES_DIRS = [BASE_DIR / "static"]
STATIC_ROOT = BASE_DIR / "staticfiles"
# Django 5.1+ ignores STATICFILES_STORAGE; STORAGES is the only setting read.
# Hashed, compressed files are produced by `collectstatic` in the Docker build,
# so every deploy serves the current CSS/JS and browsers never keep old copies.
STORAGES = {
    "default": {"BACKEND": "django.core.files.storage.FileSystemStorage"},
    # A missing or uncollected file falls back to its plain URL instead of
    # raising an error that would turn the whole page into a 500.
    "staticfiles": {"BACKEND": "predict.storage.ForgivingManifestStaticFilesStorage"},
}

DEFAULT_AUTO_FIELD = "django.db.models.BigAutoField"

# ── External APIs ─────────────────────────────────────────────────────────────

FOOTBALL_DATA_API_KEY = os.environ.get("FOOTBALL_DATA_API_KEY", "")
ODDS_API_KEY = os.environ.get("ODDS_API_KEY", "")
# OddsPapi (free plan: 250 requests/month) fills prices other feeds miss.
ODDSPAPI_API_KEY = os.environ.get("ODDSPAPI_API_KEY", "")
ODDSPAPI_BOOKMAKER = os.environ.get("ODDSPAPI_BOOKMAKER", "betika")
ODDSPAPI_DAILY_CALLS = os.environ.get("ODDSPAPI_DAILY_CALLS", "6")
ODDSPAPI_MONTHLY_BUDGET = os.environ.get("ODDSPAPI_MONTHLY_BUDGET", "240")
FOOTBALL_DATA_BASE_URL = os.environ.get(
    "FOOTBALL_DATA_BASE_URL", "https://api.football-data.org/v4"
)

# ── Cache ─────────────────────────────────────────────────────────────────────
# Redis/Celery removed: the scheduled jobs now run via supercronic + the
# `run_task` management command (see crontab), and caching is Postgres-backed.
# This eliminates the Upstash dependency whose monthly command limit was being
# exhausted by Celery's 24/7 broker polling.

# Cache keys hold readable team names (spaces, accents). They are only a
# problem for memcached, which this project does not use; the database and
# file caches store them fine. Django's docs suggest silencing the warning then.
from django.core.cache.backends.base import CacheKeyWarning  # noqa: E402
warnings.simplefilter("ignore", CacheKeyWarning)

CACHES = {
    # Postgres-backed cache — odds, standings, metadata, small data.
    # Table created via `manage.py createcachetable` in the release command.
    "default": {
        "BACKEND": "django.core.cache.backends.db.DatabaseCache",
        "LOCATION": "ix_tips_cache",
        # Data only (training data, Elo, standings, metadata). Pages and API
        # throttle counters live in "pages", so their churn can no longer push
        # this table past MAX_ENTRIES and cull expensive entries at random.
        "OPTIONS": {"MAX_ENTRIES": 20000, "CULL_FREQUENCY": 4},
    },
    # Rendered pages and throttle counters: cheap to rebuild, safe to cull.
    # Its table is created by migration 0030, so deploys need no extra step.
    "pages": {
        "BACKEND": "django.core.cache.backends.db.DatabaseCache",
        "LOCATION": "ix_tips_page_cache",
        "OPTIONS": {"MAX_ENTRIES": 5000, "CULL_FREQUENCY": 3},
    },
    # File-based — large ML model bundles (sklearn models are big)
    "model_cache": {
        "BACKEND": "django.core.cache.backends.filebased.FileBasedCache",
        "LOCATION": "/tmp/ix_tips_model_cache",
        "TIMEOUT": 86400,  # 24 hours
    },
}

# ── Django REST Framework ─────────────────────────────────────────────────────

REST_FRAMEWORK = {
    "DEFAULT_AUTHENTICATION_CLASSES": (
        "rest_framework_simplejwt.authentication.JWTAuthentication",
    ),
    "DEFAULT_PERMISSION_CLASSES": (
        "rest_framework.permissions.IsAuthenticatedOrReadOnly",
    ),
    "DEFAULT_RENDERER_CLASSES": (
        "rest_framework.renderers.JSONRenderer",
    ),
    # Generous per-client limits for the public API; counters use the
    # "pages" cache (see predict/throttles.py).
    "DEFAULT_THROTTLE_CLASSES": (
        "predict.throttles.AnonBurstThrottle",
        "predict.throttles.UserBurstThrottle",
    ),
    "DEFAULT_THROTTLE_RATES": {"anon": "120/min", "user": "300/min"},
    # nginx is the one proxy in front of gunicorn and appends the client
    # address to X-Forwarded-For; without this every client shares one IP.
    "NUM_PROXIES": 1,
}

SIMPLE_JWT = {
    "ACCESS_TOKEN_LIFETIME": timedelta(hours=12),
    "REFRESH_TOKEN_LIFETIME": timedelta(days=30),
    "ROTATE_REFRESH_TOKENS": True,
    "AUTH_HEADER_TYPES": ("Bearer",),
}

# ── Auth redirects ────────────────────────────────────────────────────────────

# The staff login page is served at /ceologin/; there is no /login/ route, so
# pointing here at /login/ sent every protected page to a 404.
LOGIN_URL = "ceologin"
LOGIN_REDIRECT_URL = "/admin-dashboard/"
LOGOUT_REDIRECT_URL = "ceologin"

# ── HTTPS security (production only) ─────────────────────────────────────────

# The test client speaks plain HTTP; redirecting it to HTTPS would turn every
# test request into a 301. Production behaviour is unchanged.
RUNNING_TESTS = len(sys.argv) > 1 and sys.argv[1] == "test"

if not DEBUG:
    SECURE_SSL_REDIRECT = USE_HTTPS and not RUNNING_TESTS
    SESSION_COOKIE_SECURE = USE_HTTPS
    CSRF_COOKIE_SECURE = USE_HTTPS
    SECURE_PROXY_SSL_HEADER = ("HTTP_X_FORWARDED_PROTO", "https")

    # Only advertise HSTS when HTTPS is actually enabled and served.
    if USE_HTTPS:
        SECURE_HSTS_SECONDS = 31536000
        SECURE_HSTS_INCLUDE_SUBDOMAINS = True
        SECURE_HSTS_PRELOAD = True
