"""Find Running Bet/Mshipi tips that belong to no slip. Read-only unless --apply.

An old copy of the pick store (removed in 6f48402) saved these tips without
their slip whenever a page built a new one, so the same match piled up and
Won Slips counted tips no slip ever held. Unlinked tips created before the
variant's first slip are history from before slips existed and are kept.
Later ones are removed: "copy" when a slip already holds the same tip,
"stray" otherwise.
"""
from collections import Counter

from django.core.management.base import BaseCommand
from django.db import transaction

from predict.models import SlipBatch, TopPick

BATCH_VARIANTS = ("3", "4")


def classify_unlinked_slip_picks():
    """Returns (history, copies, strays): lists of TopPicks with no slip."""
    history, copies, strays = [], [], []
    for variant in BATCH_VARIANTS:
        first_slip = SlipBatch.objects.filter(variant=variant).order_by("created_at").first()
        in_slips = set(
            TopPick.objects.filter(variant=variant, slip_batch__isnull=False)
            .values_list("match_date", "home_team", "away_team")
        )
        for pick in TopPick.objects.filter(variant=variant, slip_batch__isnull=True).order_by("created_at", "pk"):
            if first_slip is None or pick.created_at < first_slip.created_at:
                history.append(pick)
            elif (pick.match_date, pick.home_team, pick.away_team) in in_slips:
                copies.append(pick)
            else:
                strays.append(pick)
    return history, copies, strays


class Command(BaseCommand):
    help = "Report Running Bet/Mshipi tips with no slip; --apply removes copies and strays."

    def add_arguments(self, parser):
        parser.add_argument("--apply", action="store_true", help="Delete the copies and strays.")

    def handle(self, *args, **options):
        history, copies, strays = classify_unlinked_slip_picks()
        label = dict(TopPick.VARIANT_CHOICES)
        for name, rows in (("History kept", history), ("Copies of slip tips", copies), ("Strays in no slip", strays)):
            by_variant = Counter(label[row.variant] for row in rows)
            graded = sum(1 for row in rows if row.actual_tip is not None)
            detail = ", ".join(f"{v}: {n}" for v, n in sorted(by_variant.items())) or "none"
            self.stdout.write(f"{name}: {len(rows)} ({detail}; {graded} graded)")
        for row in (copies + strays)[:40]:
            self.stdout.write(
                f"  {label[row.variant]} {row.match_date} {row.home_team} vs {row.away_team} "
                f"tip={row.tip} result={row.actual_tip or '-'} created={row.created_at:%Y-%m-%d %H:%M}"
            )
        doomed = [row.pk for row in copies + strays]
        if not options["apply"]:
            self.stdout.write("Read-only: no rows changed. Pass --apply after a backup.")
            return
        with transaction.atomic():
            removed, _ = TopPick.objects.filter(pk__in=doomed, slip_batch__isnull=True).delete()
        from django.core.cache import cache
        cache.delete("top_pick_slip_summary_v1")
        cache.delete_many([f"won_slips:groups:v3:{key}" for key in ("all", *dict(TopPick.VARIANT_CHOICES))])
        self.stdout.write(f"Removed {removed} unlinked slip tips; kept {len(history)} historical ones.")
