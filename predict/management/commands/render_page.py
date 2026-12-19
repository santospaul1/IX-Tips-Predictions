"""Render one site page in-process and print the error trace if it fails.

Production runs with DEBUG off, so a 500 shows no detail; this lets a
read-only workflow see why. It makes the same request a visitor would and
changes nothing a normal page view would not.
"""
import traceback

from django.conf import settings
from django.core.management.base import BaseCommand, CommandError
from django.test import Client


class Command(BaseCommand):
    help = "Request a site path in-process and print the status, or the traceback on error."

    def add_arguments(self, parser):
        parser.add_argument("path", help="Site path such as /top-picks/?variant=4")

    def handle(self, *args, path, **options):
        if not path.startswith("/") or path.startswith("//"):
            raise CommandError("Give a site path that starts with a single /.")
        host = next((h.lstrip(".") for h in settings.ALLOWED_HOSTS if h and "*" not in h), "localhost")
        client = Client(raise_request_exception=True)
        try:
            response = client.get(path, HTTP_HOST=host, HTTP_X_FORWARDED_PROTO="https", secure=True)
        except Exception:
            self.stdout.write(f"{path}: exception while rendering")
            self.stdout.write(traceback.format_exc())
            raise CommandError("The page raised an exception (traceback above).")
        self.stdout.write(f"{path}: HTTP {response.status_code}, {len(response.content)} bytes")
        if response.status_code >= 500:
            raise CommandError("The page returned a server error.")
