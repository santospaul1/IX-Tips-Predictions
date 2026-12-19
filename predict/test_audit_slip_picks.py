from datetime import timedelta
from io import StringIO

from django.core.management import call_command
from django.test import TestCase
from django.utils import timezone

from predict.models import SlipBatch, TopPick


class AuditSlipPicksTests(TestCase):
    def pick(self, home, batch=None, created=None, variant="4", **extra):
        row = TopPick.objects.create(
            match_date=self.day, home_team=home, away_team=f"{home} Rovers",
            variant=variant, tip="1", confidence=80, slip_batch=batch, **extra,
        )
        if created:
            TopPick.objects.filter(pk=row.pk).update(created_at=created)
        return row

    def test_keeps_history_and_slip_tips_and_removes_copies_and_strays(self):
        self.day = timezone.localdate()
        now = timezone.now()
        old = self.pick("Legacy", created=now - timedelta(days=60), actual_tip="1", is_correct=True)
        slip = SlipBatch.objects.create(variant="4")
        SlipBatch.objects.filter(pk=slip.pk).update(created_at=now - timedelta(days=30))
        in_slip = self.pick("Rio Ave", batch=slip)
        copy = self.pick("Rio Ave", created=now - timedelta(days=1))
        stray = self.pick("Stray", created=now - timedelta(days=1))
        no_slips_yet = self.pick("Running", variant="3", created=now - timedelta(days=1))

        out = StringIO()
        call_command("audit_slip_picks", stdout=out)
        self.assertIn("Copies of slip tips: 1", out.getvalue())
        self.assertIn("Strays in no slip: 1", out.getvalue())
        self.assertEqual(TopPick.objects.count(), 5)

        call_command("audit_slip_picks", "--apply", stdout=StringIO())
        remaining = set(TopPick.objects.values_list("pk", flat=True))
        self.assertEqual(remaining, {old.pk, in_slip.pk, no_slips_yet.pk})
        self.assertNotIn(copy.pk, remaining)
        self.assertNotIn(stray.pk, remaining)
