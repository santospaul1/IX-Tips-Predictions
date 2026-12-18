"""Single source of truth for team-name identity.

Every place that asks "are these two names the same club?" (logo lookup,
fixture merging across providers, model/profile lookups and duplicate
detection) must use :func:`canonical_team_key`. Keeping one normaliser and one
alias table means an alias added here fixes logos, de-duplication and
training lookups together.

The key is applied to both sides of a comparison, including the logo
catalogue's own names, so aliases only need to say which spellings belong
together, not match any particular stored spelling.
"""
import html
import re
import unicodedata
from functools import lru_cache

# Generic organisational words and legal prefixes/suffixes that providers add
# or drop freely ("SV Werder Bremen" / "Werder Bremen", "SSC Napoli" /
# "Napoli"). They are removed as whole tokens only.
# "as" is deliberately absent: "Brest" and "AS Brest" are different clubs.
GENERIC_TEAM_TOKENS = frozenset({
    "fc", "cf", "ac", "sc", "afc", "cfc", "club", "football", "soccer", "calcio",
    "ssc", "ss", "us", "fk", "sk", "nk", "sv", "fsv", "vfl", "vfb", "tsg",
    "bv", "kv", "krc", "kaa", "rsc", "ec", "se", "fbc", "fbpa", "af", "sbv",
    "sd", "cd", "ud", "rcd", "rc", "osc", "ogc", "pae", "sfp", "gd",
    "ca", "cr", "car", "cdp", "cs", "csd", "acf", "aj", "sco", "bc", "futebol", "sad",
    "de", "da", "del", "do", "dos", "das",
})

# Short forms some providers use for common words ("Leeds Utd", "Bristol
# Rov", "Wigan Ath"). Expanded whole-token only, before generic tokens drop.
_TOKEN_EXPANSIONS = {
    "utd": "united",
    "rov": "rovers",
    "ath": "athletic",
    "wand": "wanderers",
    "dep": "deportivo",
}

_TRANSLITERATIONS = str.maketrans({
    "ß": "ss", "ø": "o", "æ": "ae", "œ": "oe", "đ": "d", "ł": "l", "ı": "i", "þ": "th",
})

# Provider names and UI short names mapped to the catalogue's canonical
# normalized names. Keep aliases explicit: fuzzy matching can assign the
# wrong crest to clubs with similar names.
FOOTBALL_TEAM_LOGO_ALIASES = {
    # England
    "man city": "manchester city",
    "city": "manchester city",
    "man utd": "manchester united",
    "man united": "manchester united",
    "spurs": "tottenham",
    "tottenham hotspur": "tottenham",
    "wolves": "wolverhampton wanderers",
    "west ham united": "west ham",
    "newcastle united": "newcastle",
    "nottingham forest": "nottingham forest",
    "nottm forest": "nottingham forest",
    "sheffield utd": "sheffield united",
    "sheff utd": "sheffield united",
    "sheffield weds": "sheffield wednesday",
    "qpr": "queens park rangers",
    "west brom": "west bromwich albion",
    "leicester city": "leicester",
    "luton": "luton town",
    "ipswich town": "ipswich",
    "afc bournemouth": "bournemouth",
    "brighton and hove albion": "brighton",
    "cardiff": "cardiff city",
    "wrexham": "wrexham",
    "blackburn": "blackburn rovers",
    "bolton": "bolton wanderers",
    "middlesbrough fc": "middlesbrough",
    "derby": "derby county",
    "portsmouth fc": "portsmouth",
    "preston": "preston north end",
    "stoke": "stoke city",
    "swansea": "swansea city",
    "watford fc": "watford",
    "coventry": "coventry city",
    "plymouth": "plymouth argyle",
    "oxford": "oxford united",
    "bristol rovers fc": "bristol rovers",
    "notts": "notts county",
    "leeds": "leeds united",
    "wolverhampton": "wolverhampton wanderers",
    "birmingham": "birmingham city",
    "charlton": "charlton athletic",
    "norwich": "norwich city",
    "preston ne": "preston north end",
    "mk dons": "milton keynes dons",
    "dag and red": "dagenham and redbridge",
    # Short forms one fixture feed uses (initial + common word, too vague
    # for the short-form rule).
    "p. utd": "peterborough united",
    "s. county": "stockport county",
    "n. town": "northampton town",
    "f. g. rov": "forest green rovers",
    # Spain
    "athletic": "athletic bilbao",
    "athletic club": "athletic bilbao",
    "athletic bilbao": "athletic bilbao",
    "barca": "barcelona",
    "fc barcelona": "barcelona",
    "atleti": "atletico madrid",
    "atletico": "atletico madrid",
    "real sociedad de futbol": "real sociedad",
    "deportivo alaves": "deportivo alaves",
    "alaves": "deportivo alaves",
    "rayo": "rayo vallecano",
    "las palmas ud": "las palmas",
    "sporting gijon": "sporting gijon",
    "real valladolid cf": "real valladolid",
    "racing de santander": "racing santander",
    "r racing club": "racing santander",
    "santander": "racing santander",
    "sport gijon": "sporting gijon",
    # Italy
    "ac milan": "milan",
    "internazionale": "inter",
    "inter milan": "inter",
    "juventus fc": "juventus",
    "roma": "as roma",
    "napoli fc": "napoli",
    "hellas": "hellas verona",
    "verona": "hellas verona",
    "sassuolo calcio": "sassuolo",
    "torino fc": "torino",
    "udinese calcio": "udinese",
    # Germany
    "bayern": "bayern munich",
    "fc bayern munich": "bayern munich",
    "bvb": "borussia dortmund",
    "dortmund": "borussia dortmund",
    "gladbach": "borussia monchengladbach",
    "monchengladbach": "borussia monchengladbach",
    "leverkusen": "bayer leverkusen",
    "rb leipzig": "rb leipzig",
    "koln": "cologne",
    "fc koln": "cologne",
    "st pauli": "st pauli",
    "wolfsburg": "wolfsburg",
    "bremen": "werder bremen",
    "hsv": "hamburger sv",
    "hamburg": "hamburger sv",
    "hertha berlin": "hertha bsc",
    "cottbus": "energie cottbus",
    "e cottbus": "energie cottbus",
    "a bielefeld": "arminia bielefeld",
    "dsc arminia b": "arminia bielefeld",
    "bielefeld": "arminia bielefeld",
    # France
    "psg": "psg",
    "paris saint germain": "psg",
    "paris saint-germain": "psg",
    "olympique marseille": "marseille",
    "om": "marseille",
    "olympique lyon": "olympique lyonnais",
    "ol": "olympique lyonnais",
    "monaco": "as monaco",
    "rc lens": "rc lens",
    "losc": "lille",
    "saint etienne": "as saint etienne",
    # Netherlands
    "psv": "psv eindhoven",
    "psv eindhoven": "psv eindhoven",
    "feyenoord rotterdam": "feyenoord",
    "fc twente": "twente",
    "heerenveen": "sc heerenveen",
    "nec": "n e c nijmegen",
    "sittard": "fortuna sittard",
    "sparta": "sparta rotterdam",
    # Portugal
    "sporting lisbon": "sporting cp",
    "sporting clube de portugal": "sporting cp",
    "sl benfica": "benfica",
    "fc porto": "fc porto",
    "vitoria guimaraes": "vitoria de guimaraes",
    "braga": "sc braga",
    # Belgium / Scotland / Turkey / Greece
    "anderlecht": "rsc anderlecht",
    "royal antwerp": "royal antwerp",
    "antwerp": "royal antwerp",
    "club brugge kv": "club brugge",
    "genk": "krc genk",
    "racing genk": "krc genk",
    "oh leuven": "oud heverlee leuven",
    "r charleroi": "charleroi",
    "sint truidense": "sint truidense vv",
    "waasland beve": "beveren",
    "waasland beveren": "beveren",
    "gent": "kaa gent",
    "union sg": "union saint gilloise",
    "celtic fc": "celtic",
    "rangers fc": "rangers",
    "hearts fc": "hearts",
    "hibs": "hibernian",
    "besiktas": "besiktas",
    "fener": "fenerbahce",
    "fenerbahce istanbul": "fenerbahce",
    "galatasaray istanbul": "galatasaray",
    "trabzonspor": "trabzonspor",
    "goztepe": "goztepe izmir",
    "amedspor": "amed sfk",
    "a tripoli": "asteras tripolis",
    "asteras tripoli": "asteras tripolis",
    "lok zagreb": "lokomotiva zagreb",
    "hamkam": "hamarkameratene",
    # Wales
    "tns": "the new saints",
    "connahs q": "connah s quay nomads",
    "connahs quay": "connah s quay nomads",
    "olympiakos": "olympiacos",
    "aek": "aek athens",
    "paok": "paok",
    "panathinaikos fc": "panathinaikos",
    # Saudi Arabia
    "al hilal saudi": "al hilal",
    "al nassr fc": "al nassr",
    "al ahli saudi": "al ahli",
    "al ittihad jeddah": "al ittihad",
    "al shabab riyadh": "al shabab",
    # Brazil
    "athletico pr": "athletico paranaense",
    "atletico mineiro": "atletico mineiro",
    "galo": "atletico mineiro",
    "corinthians sp": "corinthians",
    "palmeiras sp": "palmeiras",
    "flamengo rj": "flamengo",
    "sao paulo fc": "sao paulo",
    "internacional rs": "internacional",
    "gremio": "gremio",
    "santos": "santos fc",
    "charleroi": "royal charleroi s c",
    "rb bragantino": "rb bragantino",
    # Argentina / Mexico / USA / Japan
    "river": "river plate",
    "boca": "boca juniors",
    "racing club de avellaneda": "racing club",
    "independiente de avellaneda": "independiente",
    "club america": "club america",
    "america": "club america",
    "pumas": "unam pumas",
    "tigres": "tigres uanl",
    "chivas": "cd guadalajara",
    "guadalajara": "cd guadalajara",
    "la galaxy": "los angeles galaxy",
    "lafc": "los angeles football club",
    "nycfc": "new york city football club",
    "new york city fc": "new york city football club",
    "yokohama marinos": "yokohama f marinos",
    "urawa": "urawa reds",
    "ur diamonds": "urawa reds",
    "w. s. wand": "western sydney wanderers",
    "urawa red diamonds": "urawa reds",
    "jef united ichih": "jef united chiba",
}

# The Kenyan Premier League feed sends three-letter codes. Verified against
# OddsPapi's FKF Premier League fixtures (tournament 1644) by date and
# opponent; used for matching (aliases below) and for display.
KENYA_TEAM_CODES = {
    "KHB": "Kakamega Homeboyz",
    "NAI": "Nairobi United",
    "POS": "Posta Rangers",
    "AFC": "AFC Leopards",
    "MAT": "Mathare United",
    "KPL": "Kenya Police",
    "GOR": "Gor Mahia",
    "MAR": "Mara Sugar",
    "MUR": "Murang'a Seal",
    "BAN": "Bandari",
    "SHA": "Shabana",
    "KCB": "Kenya Commercial Bank",
    "TUS": "Tusker",
    "ULI": "Ulinzi Stars",
    "APS": "APS Bomet",
    "3K": "3K FC",
}

# Spellings used by fixture/result providers and model training data.
PROVIDER_TEAM_ALIASES = {
    "manchester utd": "manchester united",
    "brighton hove albion": "brighton",
    "celta vigo": "celta",
    "royal charleroi s c": "charleroi",
    "sporting lisbon": "sporting cp",
    "sporting clube portugal": "sporting cp",
    "sporting portugal": "sporting cp",
    "olympique lyon": "olympique lyonnais",
    "inter": "inter milan",
    "fc internazionale": "inter milan",
    "internazionale milano": "inter milan",
    "paris sg": "paris saint germain",
    "bayern munchen": "bayern munich",
    "real betis": "betis",
    "real betis balompie": "betis",
    "atletico madrid": "atletico madrid",
    "rayo vallecano de madrid": "rayo vallecano",
    "racing club de lens": "lens",
    "olympique de marseille": "marseille",
    "stade rennais": "rennes",
    "stade brestois": "brest",
    "sport lisboa e benfica": "benfica",
    "sporting clube de braga": "braga",
    "estoril praia": "estoril",
    "excelsior": "excelsior rotterdam",
    "kobenhavn": "copenhagen",
    "bodo glimt": "bodo glimt",
    "corinthians paulista": "corinthians",
    "vitoria": "vitoria",
    "genoa cfc": "genoa",
    "lille osc": "lille",
    "ogc nice": "nice",
    "rcd espanyol de barcelona": "espanyol",
    "real oviedo": "oviedo",
    "royale union saint gilloise": "union saint gilloise",
    "paphos": "pafos",
    "az": "az alkmaar",
    "ca mineiro": "atletico mineiro",
    "ca paranaense": "athletico paranaense",
    "sc recife": "sport recife",
    "cd nacional": "nacional da madeira",
    # Kenya: codes and the longer names other feeds use.
    **{code.casefold(): name.casefold() for code, name in KENYA_TEAM_CODES.items()},
    "leopards": "afc leopards",
    "muranga seal": "murang a seal",
}


def _fold(name):
    # Catalogue names can carry HTML entities ("Connah&#39;s Quay").
    value = unicodedata.normalize("NFKD", html.unescape(str(name or ""))).casefold()
    value = "".join(char for char in value if not unicodedata.combining(char))
    return value.translate(_TRANSLITERATIONS).replace("&", " and ")


def _team_tokens(name):
    value = unicodedata.normalize("NFKD", html.unescape(str(name or ""))).casefold()
    value = "".join(char for char in value if not unicodedata.combining(char))
    value = value.translate(_TRANSLITERATIONS).replace("&", " and ")
    # \w keeps non-Latin scripts (e.g. Arabic names) instead of erasing them.
    tokens = re.sub(r"[\W_]+", " ", value).split()
    # Rejoin dotted abbreviations: "F.C." -> "fc", "N.E.C." -> "nec".
    merged = []
    for token in tokens:
        if len(token) == 1 and token.isalpha() and merged and merged[-1][1]:
            merged[-1] = (merged[-1][0] + token, True)
        else:
            merged.append((token, len(token) == 1 and token.isalpha()))
    return [_TOKEN_EXPANSIONS.get(token, token) for token, _ in merged]


def light_team_key(name):
    """Folded name that keeps every token; used to break catalogue ties."""
    return " ".join(_team_tokens(name))


def _is_noise_number(token):
    # Founding years and squad numbers ("1899", "'65", "Brestois 29") and the
    # "1." of "1. FC Köln". Single digits such as reserve sides ("United 2")
    # stay, so first and second teams never share an identity.
    return token.isdigit() and (len(token) >= 2 or token == "1")


def _base_team_key(name):
    """Accent-folded, punctuation-free name without generic club tokens."""
    tokens = _team_tokens(name)
    kept = [
        token for token in tokens
        if token not in GENERIC_TEAM_TOKENS and not _is_noise_number(token)
    ]
    # A name made only of generic words ("FC", "Club 1") keeps its tokens.
    return " ".join(kept or tokens)


@lru_cache(maxsize=1)
def _alias_representatives():
    """Merge every alias pair into groups; map each member to one key."""
    parent = {}

    def find(key):
        parent.setdefault(key, key)
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    for table in (FOOTBALL_TEAM_LOGO_ALIASES, PROVIDER_TEAM_ALIASES):
        for alias, target in table.items():
            alias_key, target_key = _base_team_key(alias), _base_team_key(target)
            if not alias_key or not target_key:
                continue
            alias_root, target_root = find(alias_key), find(target_key)
            if alias_root != target_root:
                parent[alias_root] = target_root
    return {key: find(key) for key in parent}


@lru_cache(maxsize=8192)
def canonical_team_key(name):
    """Stable identity key for a club name, shared by the whole app."""
    base = _base_team_key(name)
    return _alias_representatives().get(base, base) if base else ""


def team_alias_groups():
    """Alias groups with more than one member (for audits and tests)."""
    groups = {}
    for member, root in _alias_representatives().items():
        groups.setdefault(root, set()).add(member)
    return {root: members for root, members in groups.items() if len(members) > 1}


# ---------------------------------------------------------------------------
# Short-form matching (crest lookup only)
#
# Some feeds abbreviate names to fit a column: "A. Bielefeld", "S. Wednesday",
# "Y. F. Marinos", "Waasland-Beve…", or give the bare town ("Kyoto" for
# Kyoto Sanga). These never reach the exact key. The rule below accepts a
# catalogue club only when it is the single club in that league's country
# the short form can describe; anything ambiguous returns no match.

_ELLIPSIS = ("…", "...")

# Words shared by many clubs; matching one of them proves nothing.
_WEAK_TEAM_WORDS = frozenset({
    "united", "city", "town", "athletic", "rovers", "wanderers", "county",
    "borough", "albion", "real", "sporting", "deportivo", "racing", "inter",
    "rangers", "stars", "and", "the", "saint", "st", "jong", "reserves",
})


def _short_form_tokens(name):
    """Tokens of a provider name, initials kept separate; None if unusable."""
    raw = str(name or "").strip()
    truncated = raw.endswith(_ELLIPSIS)
    for mark in _ELLIPSIS:
        raw = raw.rstrip(mark).rstrip(".")
    tokens = re.sub(r"[\W_]+", " ", _fold(raw)).split()
    tokens = [_TOKEN_EXPANSIONS.get(token, token) for token in tokens]
    tokens = [
        token for token in tokens
        if not _is_noise_number(token)
        and (len(token) == 1 or token not in GENERIC_TEAM_TOKENS)
    ]
    return tokens, truncated


def _catalogue_tokens(name):
    tokens = re.sub(r"[\W_]+", " ", _fold(name)).split()
    return [_TOKEN_EXPANSIONS.get(token, token) for token in tokens if not _is_noise_number(token)]


def short_form_matches(provider_name, catalogue_name):
    """True when provider_name is a plausible short form of catalogue_name.

    Every provider token must match a catalogue token, in order: an initial
    matches a word starting with that letter, the last word of a truncated
    name matches as a prefix, any other word must be equal. At least one
    real word must match in full, and at most two distinctive catalogue
    words may be left over ("Kyoto" -> "Kyoto Sanga").
    """
    tokens, truncated = short_form_tokens_cached(provider_name)
    target = _catalogue_tokens(catalogue_name)
    if not tokens or not target:
        return False
    position = 0
    solid_match = False
    used = set()
    for index, token in enumerate(tokens):
        last = index == len(tokens) - 1
        while position < len(target):
            word = target[position]
            position += 1
            if len(token) == 1:
                hit = word.startswith(token)
            elif last and truncated:
                hit = word.startswith(token) and len(token) >= 3
                solid_match = solid_match or (hit and len(token) >= 4 and word not in _WEAK_TEAM_WORDS)
            else:
                hit = word == token
                solid_match = solid_match or (hit and len(token) >= 3 and word not in _WEAK_TEAM_WORDS)
            if hit:
                used.add(position - 1)
                break
        else:
            return False
    leftover = [
        word for index, word in enumerate(target)
        if index not in used and word not in GENERIC_TEAM_TOKENS
    ]
    return solid_match and len(leftover) <= 2


@lru_cache(maxsize=8192)
def short_form_tokens_cached(name):
    return _short_form_tokens(name)
