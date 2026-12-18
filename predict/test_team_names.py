from django.test import SimpleTestCase

from predict.constants import get_football_team_logo_url
from predict.fixture_sources import _team_key
from predict.team_names import canonical_team_key, team_alias_groups
from predict.utils import _normalize_team_lookup_value


class CanonicalTeamKeyTests(SimpleTestCase):
    def assertSameClub(self, *names):
        keys = {canonical_team_key(name) for name in names}
        self.assertEqual(len(keys), 1, f"{names} -> {keys}")

    def test_provider_prefixes_suffixes_and_years_are_ignored(self):
        self.assertSameClub("SV Werder Bremen", "Werder Bremen")
        self.assertSameClub("TSG 1899 Hoffenheim", "Hoffenheim")
        self.assertSameClub("SSC Napoli", "Napoli")
        self.assertSameClub("FC Twente '65", "Twente")
        self.assertSameClub("Stade Rennais FC 1901", "Rennes")

    def test_accents_and_dotted_abbreviations_are_folded(self):
        self.assertSameClub("FC Bayern München", "Bayern Munich", "Bayern")
        self.assertSameClub("F.C. Copenhagen", "FC København")

    def test_aliases_from_every_former_table_agree(self):
        self.assertSameClub("Man Utd", "Manchester United FC", "Manchester Utd")
        self.assertSameClub("FC Internazionale Milano", "Inter", "Inter Milan")
        self.assertSameClub("Club Atlético de Madrid", "Atleti", "Atletico Madrid")
        self.assertSameClub("Santos", "Santos FC")
        self.assertSameClub("SC Braga", "Braga", "Sporting Clube de Braga")

    def test_short_forms_and_bare_town_names_match_the_club(self):
        self.assertSameClub("Leeds Utd", "Leeds", "Leeds United FC")
        self.assertSameClub("Cottbus", "E. Cottbus", "FC Energie Cottbus")
        self.assertSameClub("Bremen", "SV Werder Bremen")
        self.assertSameClub("HSV", "Hamburger SV")
        self.assertSameClub("Bristol Rov", "Bristol Rovers")
        self.assertSameClub("Wigan Ath", "Wigan Athletic")
        self.assertTrue(get_football_team_logo_url("Leeds Utd", "PL"))
        self.assertTrue(get_football_team_logo_url("Leeds", "PL"))

    def test_different_clubs_stay_different(self):
        self.assertNotEqual(canonical_team_key("Dundee Utd"), canonical_team_key("Dundee"))
        self.assertNotEqual(canonical_team_key("Eintracht Frankfurt"), canonical_team_key("FSV Frankfurt"))
        self.assertNotEqual(canonical_team_key("Atlanta United"), canonical_team_key("Atlanta United 2"))
        self.assertNotEqual(canonical_team_key("Brest"), canonical_team_key("AS Brest"))
        self.assertNotEqual(canonical_team_key("Atletico Madrid"), canonical_team_key("Atletico Mineiro"))
        self.assertNotEqual(canonical_team_key("Inter"), canonical_team_key("Internacional"))

    def test_non_latin_names_are_kept_not_erased(self):
        self.assertTrue(canonical_team_key("البنك الأهلي"))
        self.assertNotEqual(canonical_team_key("البنك الأهلي"), canonical_team_key("الجونة"))

    def test_key_is_idempotent(self):
        for name in ("SV Werder Bremen", "Man Utd", "FC Internazionale Milano", "Santos FC"):
            key = canonical_team_key(name)
            self.assertEqual(canonical_team_key(key), key)

    def test_all_app_normalisers_share_the_same_identity(self):
        for name in ("SV Werder Bremen", "Man Utd", "Club Atlético de Madrid"):
            self.assertEqual(_normalize_team_lookup_value(name), canonical_team_key(name))
            self.assertEqual(_team_key(name), canonical_team_key(name))

    def test_alias_groups_never_merge_two_catalogue_clubs(self):
        for root, members in team_alias_groups().items():
            self.assertLessEqual(len(members), 6, f"suspiciously large alias group {root}: {members}")


class LogoDiscoveryTests(SimpleTestCase):
    def test_provider_long_names_resolve_to_club_badges(self):
        for name, competition in (
            ("SV Werder Bremen", "BL1"),
            ("SSC Napoli", "SA"),
            ("FC Internazionale Milano", "SA"),
            ("Club Atlético de Madrid", "PD"),
            ("Santos FC", "BSA"),
            ("Sporting Clube de Braga", "PPL"),
        ):
            url = get_football_team_logo_url(name, competition)
            self.assertTrue(url and "football-logos.cc" in url, f"{name} -> {url}")

    def test_fuller_name_breaks_catalogue_tie_but_bare_name_does_not(self):
        self.assertIn("racing-club", get_football_team_logo_url("Racing Club", "ARG") or "")
        self.assertIsNone(get_football_team_logo_url("Racing", "ARG"))


class KickoffParsingTests(SimpleTestCase):
    def test_real_kickoffs_parse_and_date_only_feeds_do_not(self):
        from predict.utils import parse_kickoff_at

        self.assertEqual(parse_kickoff_at("2026-12-18T19:30:00Z").hour, 19)
        self.assertEqual(parse_kickoff_at("2026-12-18T20:00:00+01:00").utcoffset().total_seconds(), 3600)
        self.assertIsNone(parse_kickoff_at("2026-12-18"))
        self.assertIsNone(parse_kickoff_at("2026-12-18T00:00:00Z"))  # UK CSV without a time
        self.assertIsNone(parse_kickoff_at(None))
        self.assertIsNone(parse_kickoff_at("not a date"))


class RecentFormLookupTests(SimpleTestCase):
    def test_form_is_found_under_the_canonical_team_key(self):
        from unittest import mock

        from predict import utils

        profiles = {utils._normalize_team_lookup_value("SV Werder Bremen"): {"overall_points": [0, 1, 3, 3, 3, 1]}}
        with mock.patch.object(utils.cache, "get", return_value=profiles):
            self.assertEqual(utils.get_team_recent_form("Bremen", "BL1"), ["D", "W", "W", "W", "D"])


class ShortFormLogoTests(SimpleTestCase):
    def test_initials_truncations_and_bare_towns_find_the_club(self):
        from predict.team_names import short_form_matches

        self.assertTrue(short_form_matches("S. Wednesday", "Sheffield Wednesday"))
        self.assertTrue(short_form_matches("Y. F. Marinos", "Yokohama F. Marinos"))
        self.assertTrue(short_form_matches("S. W. Mannheim", "SV Waldhof Mannheim"))
        self.assertTrue(short_form_matches("SV Wehen Wies…", "SV Wehen Wiesbaden"))
        self.assertTrue(short_form_matches("Kyoto", "Kyoto Sanga"))
        self.assertTrue(short_form_matches("H. &. Richmond", "Hampton &amp; Richmond Borough"))

    def test_loose_or_wrong_forms_are_rejected(self):
        from predict.team_names import short_form_matches

        self.assertFalse(short_form_matches("S. Wednesday", "Sheffield United"))
        self.assertFalse(short_form_matches("Utd", "Leeds United"))  # no distinctive word
        self.assertFalse(short_form_matches("W. Kickers", "Stuttgarter Kickers"))
        self.assertFalse(short_form_matches("Chiba", "Chiba Lotte Marines Baseball Club Tokyo"))

    def test_crests_resolve_for_short_provider_names(self):
        for name, competition in (
            ("S. Wednesday", "ENG2"), ("K. Antlers", "JPN"), ("Chelmsford", "ENG6S"),
            ("Weston-super-…", "ENG6S"), ("TNS", "WAL1"), ("Connahs Q", "WAL1"),
            ("Tokyo", "JPN"), ("Jong Ajax", "NED2"),
        ):
            self.assertTrue(get_football_team_logo_url(name, competition), name)

    def test_ambiguous_short_names_get_no_crest(self):
        self.assertIsNone(get_football_team_logo_url("H. Town", "ENG2"))
        self.assertIsNone(get_football_team_logo_url("Frankfurt", "BL1"))

    def test_html_entities_in_catalogue_names_are_decoded(self):
        self.assertEqual(canonical_team_key("Queen&#39;s Park"), canonical_team_key("Queen's Park"))
