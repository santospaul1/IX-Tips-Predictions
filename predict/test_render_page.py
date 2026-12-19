from io import StringIO
from unittest.mock import patch

from django.core.management import call_command
from django.core.management.base import CommandError
from django.test import TestCase


class RenderPageCommandTests(TestCase):
    def test_reports_status_of_a_working_page(self):
        out = StringIO()
        call_command("render_page", "/top-picks/?variant=3", stdout=out)
        self.assertIn("HTTP 200", out.getvalue())

    def test_prints_the_traceback_when_a_page_fails(self):
        out = StringIO()
        with patch("predict.views.build_top_pick_slip_summary", side_effect=ZeroDivisionError("boom")):
            with self.assertRaises(CommandError):
                call_command("render_page", "/top-picks/?variant=3", stdout=out)
        self.assertIn("ZeroDivisionError: boom", out.getvalue())

    def test_rejects_full_urls(self):
        with self.assertRaises(CommandError):
            call_command("render_page", "https://example.com/", stdout=StringIO())
