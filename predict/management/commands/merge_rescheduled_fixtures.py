"""Merge one match stored on two nearby dates (read-only unless --apply).

A provisional or date-only feed can store a match on 20 December while the
main feed has it on the 19th. The same home and away teams in the same
competition within a week are one match (two-legged ties swap home and away,
so they never group). The best copy is kept; the others are deleted with
their ungraded stand-alone Top Picks. Take a database backup before --apply.
"""
from collections import defaultdict
from datetime import timedelta

from django.core.management.base import BaseCommand
from django.db import transaction

from predict.fixture_sources import RESCHEDULE_WINDOW_DAYS, _STARTED_STATUSES, _provider_order
from predict.models import MatchOdds, MatchPrediction, TopPick
from predict.utils import fixture_identity_key


def _scored(row):
    return row.actual_home_goals is not None and row.actual_away_goals is not None


def _keeper_rank(row, order, has_odds):
    provider = str(row.source_provider or "").strip().upper()
    return (
        0 if _scored(row) else 1,
        0 if str(row.status or "").upper() in _STARTED_STATUSES else 1,
        0 if row.kickoff_at else 1,
        order.index(provider) if provider in order else len(order),
        0 if has_odds else 1,
        -row.pk,
    )


def rescheduled_groups(queryset):
    """Lists of rows that are one match stored on dates within the window."""
    by_pair = defaultdict(list)
    for row in queryset:
        pair = fixture_identity_key(row.match_date, row.home_team, row.away_team, row.competition)[1:]
        if pair[0] and pair[1]:
            by_pair[(row.competition, pair)].append(row)
    groups = []
    for rows in by_pair.values():
        if len({row.match_date for row in rows}) < 2:
            continue
        rows.sort(key=lambda row: (row.match_date, row.pk))
        cluster = [rows[0]]
        for row in rows[1:]:
            if row.match_date - cluster[-1].match_date <= timedelta(days=RESCHEDULE_WINDOW_DAYS):
                cluster.append(row)
            else:
                if len({r.match_date for r in cluster}) > 1:
                    groups.append(cluster)
                cluster = [row]
        if len({r.match_date for r in cluster}) > 1:
            groups.append(cluster)
    return groups


class Command(BaseCommand):
    help = "Merge one match stored on nearby dates. Read-only unless --apply."

    def add_arguments(self, parser):
        parser.add_argument("--apply", action="store_true", help="Delete the redundant copies.")
        parser.add_argument("--competition", default=None, help="Limit to one competition code.")

    def handle(self, *args, **options):
        queryset = MatchPrediction.objects.all().order_by("competition", "match_date", "pk")
        if options.get("competition"):
            queryset = queryset.filter(competition=options["competition"].strip())
        groups = rescheduled_groups(queryset)
        odds_ids = set(
            MatchOdds.objects.filter(match__in=[row for group in groups for row in group])
            .values_list("match_id", flat=True)
        )

        plan = []
        for group in groups:
            if len({(r.actual_home_goals, r.actual_away_goals) for r in group if _scored(r)}) > 1:
                self.stdout.write(self.style.ERROR(
                    f"Skip (copies report different scores): {group[0].home_team} vs "
                    f"{group[0].away_team} ids={[r.pk for r in group]}"
                ))
                continue
            order = _provider_order(group[0].competition)
            keeper = min(group, key=lambda r: _keeper_rank(r, order, r.pk in odds_ids))
            drop = [
                r for r in group
                if r.pk != keeper.pk and not _scored(r)
                and str(r.status or "").upper() not in _STARTED_STATUSES
            ]
            if not drop:
                continue
            plan.append((keeper, drop))
            self.stdout.write(
                f"{keeper.competition} | {keeper.home_team} vs {keeper.away_team}: keep "
                f"{keeper.match_date} id={keeper.pk}"
                f"{' (kick-off known)' if keeper.kickoff_at else ''}; remove "
                + ", ".join(f"{r.match_date} id={r.pk}" for r in drop)
            )

        removed = sum(len(drop) for _, drop in plan)
        self.stdout.write(f"Rescheduled groups: {len(plan)}; redundant rows: {removed}.")
        if not options.get("apply"):
            self.stdout.write("Read-only: no rows changed. Pass --apply after a backup.")
            return

        with transaction.atomic():
            for _, drop in plan:
                for row in drop:
                    TopPick.objects.filter(
                        match_date=row.match_date, home_team=row.home_team, away_team=row.away_team,
                        is_correct__isnull=True, slip_batch__isnull=True,
                    ).delete()
                    row.delete()
        self.stdout.write(f"Removed {removed} rescheduled copies.")
