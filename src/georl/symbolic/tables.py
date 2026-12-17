"""Hand-written lookup tables for the symbolic clue channel (A2): text -> country sets.

Every entry maps a clue to the set of ISO 3166-1 alpha-2 countries (OSV-5M's country codes)
where it is ordinary street-level evidence. Sets are deliberately generous: a clue's
*specificity* (how small its set is) is measured downstream, so an over-broad set only
weakens a clue, while an over-narrow one would make it wrong.

Sources: Unicode script names; national orthographies; ITU-T E.164 calling codes; IANA
ccTLDs. Written from general knowledge for a measurement study, not a production gazetteer.
"""

from __future__ import annotations

# ----------------------------------------------------------------- language areas
SPANISH = frozenset("ES MX GT HN SV NI CR PA CU DO PR CO VE EC PE BO CL AR PY UY GQ".split())
PORTUGUESE = frozenset("PT BR AO MZ CV GW ST TL MO".split())
FRENCH = frozenset(
    "FR BE CH LU MC CA HT SN CI ML BF NE TD CM GA CG CD BJ TG GN MG DJ KM RW BI CF MA DZ TN "
    "PF NC RE YT GP MQ GF PM WF BL MF VU MU SC".split()
)
GERMAN = frozenset("DE AT CH LI LU".split())
ITALIAN = frozenset("IT SM VA CH".split())
DUTCH = frozenset("NL BE SR CW AW SX BQ".split())
AFRIKAANS_DUTCH = DUTCH | {"ZA", "NA"}
SCANDINAVIAN = frozenset("SE NO DK FI AX FO IS GL".split())
SERBO_CROATIAN = frozenset("HR BA RS ME".split())
MALAY = frozenset("ID MY BN SG TL".split())
SWAHILI = frozenset("KE TZ UG CD RW BI".split())
ARABIC_WORLD = frozenset(
    "MA DZ TN LY EG SD SA AE QA BH KW OM YE IQ SY JO LB PS IL IR AF PK MR EH TD".split()
)

# ---------------------------------------------------------------- scripts (Unicode)
# Script name (first word(s) of unicodedata.name, normalised by clues.script_of) -> countries.
SCRIPT_COUNTRIES: dict[str, frozenset[str]] = {
    "CYRILLIC": frozenset("RU UA BY BG RS MK ME BA KZ KG TJ MN UZ".split()),
    "ARABIC": ARABIC_WORLD,
    "DEVANAGARI": frozenset("IN NP".split()),
    "BENGALI": frozenset("BD IN".split()),
    "GURMUKHI": frozenset({"IN"}),
    "GUJARATI": frozenset({"IN"}),
    "ORIYA": frozenset({"IN"}),
    "TAMIL": frozenset("IN LK SG MY".split()),
    "TELUGU": frozenset({"IN"}),
    "KANNADA": frozenset({"IN"}),
    "MALAYALAM": frozenset({"IN"}),
    "SINHALA": frozenset({"LK"}),
    "THAI": frozenset({"TH"}),
    "LAO": frozenset({"LA"}),
    "KHMER": frozenset({"KH"}),
    "MYANMAR": frozenset({"MM"}),
    "TIBETAN": frozenset("CN BT NP IN".split()),
    "HAN": frozenset("CN TW HK MO SG JP MY".split()),
    "KANA": frozenset({"JP"}),
    "HANGUL": frozenset("KR KP".split()),
    "GREEK": frozenset("GR CY".split()),
    "HEBREW": frozenset({"IL"}),
    "GEORGIAN": frozenset({"GE"}),
    "ARMENIAN": frozenset({"AM"}),
    "ETHIOPIC": frozenset("ET ER".split()),
    "THAANA": frozenset({"MV"}),
    "MONGOLIAN": frozenset("CN MN".split()),
}

# Cyrillic letters that are visually identical to Latin ones. A "Cyrillic" read made only of
# these is far more likely a Latin sign read by the Cyrillic recogniser (e.g. "TAXI" -> "ТАХ").
CYRILLIC_HOMOGLYPHS = frozenset("АВЕКМНОРСТХУаеорсухіјѕІЈЅ")

# ------------------------------------------------------- Latin letters (orthographies)
# group -> (characters, countries). Lower-case; text is lower-cased before matching.
VIETNAMESE_ONLY = "ơưạảấầẩẫậắằẳẵặẹẻẽếềểễệỉịọỏốồổỗộớờởỡợụủứừửữựỳỵỷỹ"
LETTER_GROUPS: dict[str, tuple[str, frozenset[str]]] = {
    "polish": ("łśźąęń", frozenset({"PL"})),
    "dot_z": ("ż", frozenset({"PL", "MT"})),
    "hungarian": ("őű", frozenset({"HU"})),
    "czech": ("řůě", frozenset({"CZ"})),
    "slovak": ("ľĺŕ", frozenset({"SK"})),
    "caron": ("čšž", frozenset("CZ SK SI HR BA RS ME LT LV".split())),
    "romanian": ("șț", frozenset({"RO", "MD"})),
    "cedilla_s": ("ş", frozenset("TR AZ RO MD".split())),
    "turkic": ("ğı", frozenset({"TR", "AZ"})),
    "schwa": ("ə", frozenset({"AZ"})),
    "spanish": ("ñ", SPANISH | {"PH"}),
    "a_tilde": ("ã", PORTUGUESE | {"VN"}),
    "o_tilde": ("õ", PORTUGUESE | {"EE", "VN"}),
    "nordic_oe": ("øæ", frozenset("NO DK FO GL".split())),
    "a_ring": ("å", frozenset("SE NO DK FI AX".split())),
    "eszett": ("ß", frozenset("DE AT LI LU".split())),
    "thorn": ("þ", frozenset({"IS"})),
    "eth": ("ð", frozenset({"IS", "FO"})),
    "lithuanian": ("ėųį", frozenset({"LT"})),
    "latvian": ("ņļķģ", frozenset({"LV"})),
    "macron": ("āēīū", frozenset("LV LT NZ".split())),
    "vietnamese": (VIETNAMESE_ONLY, frozenset({"VN"})),
    "d_stroke": ("đ", frozenset({"VN"}) | SERBO_CROATIAN),
    "maltese": ("ħġ", frozenset({"MT"})),
    "welsh": ("ŵŷ", frozenset({"GB"})),
    "umlaut": ("äöü", frozenset("DE AT CH LI LU SE FI EE HU TR AZ IS SK".split())),
    "e_diaeresis": ("ë", frozenset("AL XK LU NL BE FR".split())),
}

# -------------------------------------------------- street-sign words (folded, lower)
# word -> language label; LANGUAGE_COUNTRIES maps the label to countries. Words were picked
# to be common on street-level signage and rare as English words.
LANGUAGE_COUNTRIES: dict[str, frozenset[str]] = {
    "spanish": SPANISH,
    "portuguese": PORTUGUESE,
    "ibero_romance": SPANISH | PORTUGUESE,
    "french": FRENCH,
    "german": GERMAN,
    "dutch": AFRIKAANS_DUTCH,
    "italian": ITALIAN,
    "romanian": frozenset({"RO", "MD"}),
    "polish": frozenset({"PL"}),
    "czech": frozenset({"CZ"}),
    "slovak": frozenset({"SK"}),
    "west_slavic": frozenset({"PL", "CZ", "SK"}),
    "south_slavic": SERBO_CROATIAN | {"SI"},
    "hungarian": frozenset({"HU"}),
    "swedish": frozenset({"SE", "FI", "AX"}),
    "norwegian": frozenset({"NO"}),
    "danish": frozenset({"DK", "FO", "GL"}),
    "scandinavian": SCANDINAVIAN,
    "finnish": frozenset({"FI"}),
    "estonian": frozenset({"EE"}),
    "latvian": frozenset({"LV"}),
    "lithuanian": frozenset({"LT"}),
    "turkish": frozenset({"TR", "CY"}),
    "malay": MALAY,
    "indonesian": frozenset({"ID", "TL"}),
    "vietnamese": frozenset({"VN"}),
    "tagalog": frozenset({"PH"}),
    "albanian": frozenset({"AL", "XK", "MK", "ME"}),
    "swahili": SWAHILI,
    "icelandic": frozenset({"IS"}),
    "welsh": frozenset({"GB"}),
    "greek_latin": frozenset({"GR", "CY"}),
    "maori": frozenset({"NZ"}),
    "apotek": SCANDINAVIAN | {"ID"},
}

SIGN_WORDS: dict[str, str] = {
    # Spanish / Portuguese
    "calle": "spanish", "carretera": "spanish", "salida": "spanish", "tienda": "spanish",
    "farmacia": "ibero_romance", "avenida": "ibero_romance", "panaderia": "spanish",
    "ferreteria": "spanish", "abarrotes": "spanish", "carniceria": "spanish", "estacionamiento": "spanish",
    "prohibido": "spanish", "ceda": "spanish", "despacio": "spanish", "escuela": "spanish",
    "rua": "portuguese", "travessa": "portuguese", "estrada": "portuguese", "rodovia": "portuguese",
    "padaria": "portuguese", "proibido": "portuguese", "saida": "portuguese", "loja": "portuguese",
    "escola": "portuguese", "mercearia": "portuguese", "oficina": "ibero_romance",
    # French
    "rue": "french", "chemin": "french", "impasse": "french", "sortie": "french",
    "pharmacie": "french", "boulangerie": "french", "mairie": "french", "ecole": "french",
    "allee": "french", "epicerie": "french", "interdit": "french",
    # German / Dutch
    "strasse": "german", "gasse": "german", "platz": "german", "ausfahrt": "german",
    "apotheke": "german", "backerei": "german", "baeckerei": "german", "rathaus": "german",
    "einbahnstrasse": "german", "gasthaus": "german", "einfahrt": "german",
    "straat": "dutch", "laan": "dutch", "apotheek": "dutch", "uitrit": "dutch", "plein": "dutch",
    "gracht": "dutch", "winkel": "dutch", "uitgang": "dutch", "ingang": "dutch",
    # Italian
    "viale": "italian", "piazza": "italian", "uscita": "italian", "vicolo": "italian",
    "tabacchi": "italian", "ristorante": "italian", "divieto": "italian",
    # Romanian
    "strada": "romanian", "farmacie": "romanian", "iesire": "romanian", "magazin": "romanian",
    "intrare": "romanian", "soseaua": "romanian",
    # Slavic (Latin script)
    "ulica": "west_slavic", "apteka": "polish", "sklep": "polish", "wyjazd": "polish",
    "wjazd": "polish", "zakaz": "polish", "ulice": "czech", "namesti": "czech", "lekarna": "czech",
    "potraviny": "west_slavic", "namestie": "slovak", "lekaren": "slovak",
    "cesta": "south_slavic", "ljekarna": "south_slavic", "apoteka": "south_slavic",
    "trgovina": "south_slavic", "prodavnica": "south_slavic", "trg": "south_slavic",
    # Hungarian
    "utca": "hungarian", "gyogyszertar": "hungarian", "kijarat": "hungarian", "bejarat": "hungarian",
    "uzlet": "hungarian", "tilos": "hungarian",
    # Nordic
    "gatan": "swedish", "vagen": "swedish", "utfart": "scandinavian",
    "infart": "swedish", "veien": "norwegian", "vegen": "norwegian", "vej": "danish",
    "udkorsel": "danish", "indkorsel": "danish", "butik": "scandinavian", "apotek": "apotek",
    "katu": "finnish", "kauppa": "finnish", "apteekki": "finnish", "uloskaynti": "finnish",
    "tanav": "estonian", "maantee": "estonian", "apteek": "estonian", "kauplus": "estonian",
    "iela": "latvian", "aptieka": "latvian", "veikals": "latvian",
    "gatve": "lithuanian", "prospektas": "lithuanian", "vaistine": "lithuanian", "parduotuve": "lithuanian",
    "vegur": "icelandic", "gata": "scandinavian",
    # Turkish
    "cadde": "turkish", "caddesi": "turkish", "sokak": "turkish", "sokagi": "turkish",
    "eczane": "turkish", "bulvari": "turkish", "mahallesi": "turkish", "cikis": "turkish",
    # Malay / Indonesian / Vietnamese / Tagalog
    "jalan": "malay", "jl": "malay", "kedai": "malay", "simpang": "malay", "lorong": "malay",
    "toko": "indonesian", "warung": "indonesian", "gang": "indonesian",
    "duong": "vietnamese", "nha": "vietnamese", "thuoc": "vietnamese", "cua": "vietnamese",
    "hang": "vietnamese", "phuong": "vietnamese", "quan": "vietnamese", "xa": "vietnamese",
    "kalye": "tagalog", "tindahan": "tagalog", "barangay": "tagalog", "brgy": "tagalog",
    "sari": "tagalog",
    # Others
    "rruga": "albanian", "barabara": "swahili", "duka": "swahili", "hoteli": "swahili",
    "heol": "welsh", "ffordd": "welsh", "araf": "welsh", "odos": "greek_latin",
    "whare": "maori", "kura": "maori",
}

# Short Vietnamese words are only kept when two or more co-occur (they are common
# syllables in other languages too); see clues.extract_clues.
WEAK_SIGN_WORDS = frozenset({"nha", "cua", "hang", "quan", "xa", "gang", "sari", "trg", "jl", "gata"})

# ------------------------------------------------------------- country names
# Folded endonyms / English names that appear on signage (plates, borders, brands of the
# state). Ambiguous names map to every plausible country.
COUNTRY_NAMES: dict[str, frozenset[str]] = {
    **{k: frozenset({v}) for k, v in {
        "brasil": "BR", "brazil": "BR", "portugal": "PT", "espana": "ES", "mexico": "MX",
        "polska": "PL", "deutschland": "DE", "italia": "IT", "norge": "NO", "noreg": "NO",
        "sverige": "SE", "suomi": "FI", "danmark": "DK", "nederland": "NL", "osterreich": "AT",
        "hrvatska": "HR", "srbija": "RS", "romania": "RO", "magyarorszag": "HU", "cesko": "CZ",
        "slovensko": "SK", "slovenija": "SI", "eesti": "EE", "latvija": "LV", "lietuva": "LT",
        "turkiye": "TR", "hellas": "GR", "ellada": "GR", "colombia": "CO", "ecuador": "EC",
        "chile": "CL", "peru": "PE", "argentina": "AR", "paraguay": "PY", "uruguay": "UY",
        "bolivia": "BO", "venezuela": "VE", "panama": "PA", "honduras": "HN", "guatemala": "GT",
        "nicaragua": "NI", "pilipinas": "PH", "philippines": "PH", "indonesia": "ID",
        "malaysia": "MY", "vietnam": "VN", "thailand": "TH", "cambodia": "KH", "kampuchea": "KH",
        "japan": "JP", "nippon": "JP", "taiwan": "TW", "bangladesh": "BD", "nepal": "NP",
        "bhutan": "BT", "pakistan": "PK", "kenya": "KE", "uganda": "UG", "tanzania": "TZ",
        "rwanda": "RW", "maroc": "MA", "morocco": "MA", "palestine": "PS", "israel": "IL",
        "jordan": "JO", "liban": "LB", "lebanon": "LB", "iraq": "IQ", "kazakhstan": "KZ",
        "qazaqstan": "KZ", "kyrgyzstan": "KG", "france": "FR", "belgique": "BE", "belgie": "BE",
        "belgium": "BE", "ireland": "IE", "eire": "IE", "scotland": "GB", "england": "GB",
        "cymru": "GB", "fiji": "FJ", "kiribati": "KI", "palau": "PW", "micronesia": "FM",
        "aotearoa": "NZ", "australia": "AU", "canada": "CA", "cayman": "KY", "aruba": "AW",
        "curacao": "CW", "suriname": "SR", "bahamas": "BS", "gambia": "GM", "libya": "LY",
        "cyprus": "CY", "kibris": "CY", "montenegro": "ME", "bosna": "BA", "bosnia": "BA",
        "bulgaria": "BG", "belarus": "BY", "russia": "RU", "rossiya": "RU", "mayotte": "YT",
        "foroyar": "FO", "faroe": "FO", "sakartvelo": "GE", "srilanka": "LK",
    }.items()},
    "georgia": frozenset({"GE", "US"}),
    "papua": frozenset({"PG", "ID"}),
    "timor": frozenset({"TL", "ID"}),
    "congo": frozenset({"CD", "CG"}),
    "polynesie": frozenset({"PF"}),
    "polynesia": frozenset({"PF"}),
    "schweiz": frozenset({"CH"}),
    "suisse": frozenset({"CH"}),
    "svizzera": frozenset({"CH"}),
}

# ------------------------------------------------------------ calling codes (E.164)
CALLING_CODES: dict[str, frozenset[str]] = {k: frozenset(v.split()) for k, v in {
    "1": "US CA PR BS KY JM TT DO BB AG LC VC GD DM KN BM VI VG AS GU MP SX TC AI MS",
    "7": "RU KZ", "20": "EG", "27": "ZA", "30": "GR", "31": "NL", "32": "BE", "33": "FR",
    "34": "ES", "36": "HU", "39": "IT VA", "40": "RO", "41": "CH", "43": "AT", "44": "GB",
    "45": "DK", "46": "SE", "47": "NO", "48": "PL", "49": "DE", "51": "PE", "52": "MX",
    "53": "CU", "54": "AR", "55": "BR", "56": "CL", "57": "CO", "58": "VE", "60": "MY",
    "61": "AU", "62": "ID", "63": "PH", "64": "NZ", "65": "SG", "66": "TH", "81": "JP",
    "82": "KR", "84": "VN", "86": "CN", "90": "TR", "91": "IN", "92": "PK", "93": "AF",
    "94": "LK", "95": "MM", "98": "IR", "211": "SS", "212": "MA EH", "213": "DZ", "216": "TN",
    "218": "LY", "220": "GM", "221": "SN", "223": "ML", "224": "GN", "225": "CI", "226": "BF",
    "227": "NE", "228": "TG", "229": "BJ", "230": "MU", "231": "LR", "232": "SL", "233": "GH",
    "234": "NG", "235": "TD", "236": "CF", "237": "CM", "238": "CV", "239": "ST", "240": "GQ",
    "241": "GA", "242": "CG", "243": "CD", "244": "AO", "245": "GW", "248": "SC", "249": "SD",
    "250": "RW", "251": "ET", "252": "SO", "253": "DJ", "254": "KE", "255": "TZ", "256": "UG",
    "257": "BI", "258": "MZ", "260": "ZM", "261": "MG", "262": "RE YT", "263": "ZW", "264": "NA",
    "265": "MW", "266": "LS", "267": "BW", "268": "SZ", "269": "KM", "290": "SH", "291": "ER",
    "297": "AW", "298": "FO", "299": "GL", "350": "GI", "351": "PT", "352": "LU", "353": "IE",
    "354": "IS", "355": "AL", "356": "MT", "357": "CY", "358": "FI AX", "359": "BG", "370": "LT",
    "371": "LV", "372": "EE", "373": "MD", "374": "AM", "375": "BY", "376": "AD", "377": "MC",
    "378": "SM", "380": "UA", "381": "RS", "382": "ME", "383": "XK", "385": "HR", "386": "SI",
    "387": "BA", "389": "MK", "420": "CZ", "421": "SK", "423": "LI", "500": "FK", "501": "BZ",
    "502": "GT", "503": "SV", "504": "HN", "505": "NI", "506": "CR", "507": "PA", "508": "PM",
    "509": "HT", "590": "GP BL MF", "591": "BO", "592": "GY", "593": "EC", "594": "GF",
    "595": "PY", "596": "MQ", "597": "SR", "598": "UY", "599": "CW BQ", "670": "TL", "673": "BN",
    "674": "NR", "675": "PG", "676": "TO", "677": "SB", "678": "VU", "679": "FJ", "680": "PW",
    "681": "WF", "682": "CK", "685": "WS", "686": "KI", "687": "NC", "688": "TV", "689": "PF",
    "691": "FM", "692": "MH", "850": "KP", "852": "HK", "853": "MO", "855": "KH", "856": "LA",
    "880": "BD", "886": "TW", "960": "MV", "961": "LB", "962": "JO", "963": "SY", "964": "IQ",
    "965": "KW", "966": "SA", "967": "YE", "968": "OM", "970": "PS", "971": "AE", "972": "IL PS",
    "973": "BH", "974": "QA", "975": "BT", "976": "MN", "977": "NP", "992": "TJ", "993": "TM",
    "994": "AZ", "995": "GE", "996": "KG", "998": "UZ",
}.items()}

# ------------------------------------------------------------------- ccTLDs
# ccTLDs that are widely sold as vanity domains carry no location signal.
VANITY_TLDS = frozenset(
    "co io tv me ai ly fm gg to cc ws nu tk ml ga cf gq ag am bz sh ac is la ms st sc vc mu cx gl im li ".split()
)
TLD_EXCEPTIONS = {"uk": "GB"}  # ccTLDs that are not the ISO code
