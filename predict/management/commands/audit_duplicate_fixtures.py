from collections import defaultdict

from django.core.management.base import BaseCommand
from django.db import transaction

from predict.models import MatchOdds, MatchPrediction
from predict.utils import _normalize_team_lookup_value, canonical_fixture_match_id


class Command(BaseCommand):
    help = (
        "Audit duplicate MatchPrediction fixtures. Defaults to a read-only report; "
        "use --apply only after taking a database backup."
    )

    def add_arguments(self, parser):
        parser.add_argument(
            "--apply", action="store_true",
            help="Merge duplicate prediction rows and delete redundant rows.",
        )
        parser.add_argument(
            "--competition", type=str, default=None,
            help="Limit the audit to one competition code.",
        )

    def handle(self, *args, **options):
        queryset = MatchPrediction.objects.all().order_by("competition", "match_date", "pk")
        if options.get("competition"):
            queryset = queryset.filter(competition=options["competition"].strip())

        groups = defaultdict(list)
        for row in queryset.iterator(chunk_size=2000):
            key = (
                row.competition.strip().casefold(),
                row.match_date,
                _normalize_team_lookup_value(row.home_team),
                _normalize_team_lookup_value(row.away_team),
            )
            if key[2] and key[3]:
                groups[key].append(row)

        duplicates = [(key, rows) for key, rows in groups.items() if len(rows) > 1]
        duplicate_rows = sum(len(rows) - 1 for _, rows in duplicates)
        self.stdout.write(
            f"Fixture groups checked: {len(groups)}; duplicate groups: {len(duplicates)}; "
            f"redundant rows: {duplicate_rows}."
        )

        # A second, read-only audit ignores competition labels. This catches
        # one real fixture stored under different provider competition names.
        # These are reported only: cross-competition rows are never auto-merged
        # because a club can legitimately play different competitions.
        cross_competition_groups = defaultdict(list)
        for row in queryset:
            key = (
                row.match_date,
                _normalize_team_lookup_value(row.home_team),
                _normalize_team_lookup_value(row.away_team),
            )
            if key[1] and key[2]:
                cross_competition_groups[key].append(row)

        cross_competition_duplicates = [
            (key, rows) for key, rows in cross_competition_groups.items()
            if len({(row.competition or "").strip().casefold() for row in rows}) > 1
        ]
        self.stdout.write(
            f"Cross-competition candidate groups: {len(cross_competition_duplicates)} "
            "(read-only; requires review)."
        )
        for key, rows in cross_competition_duplicates:
            self.stdout.write(
                f"\\nCROSS-COMPETITION | {key[0]} | {rows[0].home_team} vs {rows[0].away_team}"
            )
            for row in rows:
                has_score = row.actual_home_goals is not None and row.actual_away_goals is not None
                self.stdout.write(
                    f"  id={row.pk} competition={row.competition!r} "
                    f"match_id={row.match_id!r} status={row.status} score={has_score}"
                )

        for key, rows in duplicates:
            self.stdout.write(
                f"\n{key[0]} | {key[1]} | {rows[0].home_team} vs {rows[0].away_team}"
            )
            for row in rows:
                has_score = row.actual_home_goals is not None and row.actual_away_goals is not None
                has_odds = MatchOdds.objects.filter(match=row).exists()
                self.stdout.write(
                    f"  id={row.pk} match_id={row.match_id!r} status={row.status} "
                    f"score={has_score} odds={has_odds}"
                )

        if not options["apply"]:
            self.stdout.write(self.style.WARNING(
                "\nRead-only audit complete. No database rows were changed. "
                "Take a verified backup before rerunning with --apply."
            ))
            return

        merged_groups = 0
        deleted_rows = 0
        with transaction.atomic():
            for key, rows in duplicates:
                # Conflicting completed scores need human review. Do not choose
                # one provider's result and silently discard the other.
                completed_scores = {
                    (row.actual_home_goals, row.actual_away_goals)
                    for row in rows
                    if row.actual_home_goals is not None and row.actual_away_goals is not None
                }
                if len(completed_scores) > 1:
                    self.stdout.write(self.style.ERROR(
                        f"Skipped conflicting results for {key[0]} | {key[1]} | "
                        f"{rows[0].home_team} vs {rows[0].away_team}: "
                        f"{sorted(completed_scores)}"
                    ))
                    continue

                # Prefer a completed record with a real score, then the most
                # complete record, then the oldest row for stable references.
                def completeness(row):
                    score = row.actual_home_goals is not None and row.actual_away_goals is not None
                    return (
                        int(score),
                        int(bool(row.predicted_home_goals is not None and row.predicted_away_goals is not None)),
                        int(bool(row.predicted_result)),
                        -row.pk,
                    )

                rows = sorted(rows, key=completeness, reverse=True)
                keeper = rows[0]
                canonical_id = canonical_fixture_match_id(
                    keeper.competition, keeper.match_date, keeper.home_team, keeper.away_team,
                )

                keeper_odds = MatchOdds.objects.filter(match=keeper).first()
                for duplicate in rows[1:]:
                    duplicate_odds = MatchOdds.objects.filter(match=duplicate).first()
                    if duplicate_odds:
                        if keeper_odds is None:
                            duplicate_odds.match = keeper
                            duplicate_odds.save(update_fields=[
                                "match", "home_win", "draw", "away_win", "over_2_5",
                                "under_2_5", "btts_yes", "btts_no", "bookmaker",
                                "market_sources", "last_updated",
                            ])
                            keeper_odds = duplicate_odds
                        else:
                            for field in (
                                "home_win", "draw", "away_win", "over_2_5",
                                "under_2_5", "btts_yes", "btts_no", "bookmaker",
                            ):
                                if getattr(keeper_odds, field) in (None, ""):
                                    value = getattr(duplicate_odds, field)
                                    if value not in (None, ""):
                                        setattr(keeper_odds, field, value)
                            merged_sources = dict(duplicate_odds.market_sources or {})
                            merged_sources.update(keeper_odds.market_sources or {})
                            keeper_odds.market_sources = merged_sources
                            keeper_odds.save()

                    # Preserve useful prediction data as well as final scores.
                    # The selected keeper may be the most complete row overall,
                    # but another provider row can still contain a missing field.
                    merge_fields = (
                        "predicted_home_goals", "predicted_away_goals",
                        "predicted_home_rate", "predicted_away_rate",
                        "predicted_result", "odds_gg", "odds_over_25",
                        "odds_home", "odds_draw", "odds_away",
                        "actual_home_goals", "actual_away_goals",
                        "actual_ht_home_goals", "actual_ht_away_goals",
                    )
                    for field in merge_fields:
                        if getattr(keeper, field) in (None, "") and getattr(duplicate, field) not in (None, ""):
                            setattr(keeper, field, getattr(duplicate, field))

                    if str(duplicate.status or "").upper() in {"FINISHED", "AWARDED"}:
                        keeper.status = duplicate.status
                    duplicate.delete()
                    deleted_rows += 1

                # Recompute derived markets and accuracy from the retained
                # prediction and result instead of OR-ing flags from conflicting
                # provider predictions.
                if keeper.predicted_home_goals is not None and keeper.predicted_away_goals is not None:
                    total_goals = keeper.predicted_home_goals + keeper.predicted_away_goals
                    keeper.market_over_1_5 = total_goals >= 2
                    keeper.market_over_2_5 = total_goals >= 3
                    keeper.market_under_1_5 = total_goals < 2
                    keeper.market_under_2_5 = total_goals < 3
                    keeper.market_gg = keeper.predicted_home_goals > 0 and keeper.predicted_away_goals > 0
                    keeper.market_nogg = not keeper.market_gg
                    if keeper.actual_home_goals is not None and keeper.actual_away_goals is not None:
                        predicted_result = (
                            "Home" if keeper.predicted_home_goals > keeper.predicted_away_goals
                            else "Away" if keeper.predicted_home_goals < keeper.predicted_away_goals
                            else "Draw"
                        )
                        actual_result = (
                            "Home" if keeper.actual_home_goals > keeper.actual_away_goals
                            else "Away" if keeper.actual_home_goals < keeper.actual_away_goals
                            else "Draw"
                        )
                        keeper.is_accurate = predicted_result == actual_result

                # A canonical ID may already belong to another row outside this
                # normalized group; never violate the unique match_id constraint.
                if not MatchPrediction.objects.exclude(pk=keeper.pk).filter(match_id=canonical_id).exists():
                    keeper.match_id = canonical_id
                keeper.save()
                merged_groups += 1

        self.stdout.write(self.style.SUCCESS(
            f"Cleanup complete: merged {merged_groups} groups and removed {deleted_rows} duplicate rows."
        ))
