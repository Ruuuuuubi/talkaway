"""Language table: one row per language, mapping between Whisper, NLLB-200 and Piper codes.

Key = Whisper language code (what Whisper detects and accepts as "<|xx|>").
Languages with whisper=False can be typed (Type-to-Speak) or chosen manually, but Whisper
cannot detect or transcribe them.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Language:
    code: str  # Whisper-style code, also the app's internal key
    name: str
    nllb: str | None  # NLLB-200 FLORES code, None = NLLB cannot translate it
    piper: tuple[str, ...] = ()  # Piper locales, first one is the default
    whisper: bool = True


_ROWS: list[tuple] = [
    # code, English name, NLLB code, Piper locales
    ("af", "Afrikaans", "afr_Latn", ("af_ZA",)),
    ("am", "Amharic", "amh_Ethi", ()),
    ("ar", "Arabic", "arb_Arab", ("ar_JO",)),
    ("as", "Assamese", "asm_Beng", ()),
    ("az", "Azerbaijani", "azj_Latn", ()),
    ("ba", "Bashkir", "bak_Cyrl", ()),
    ("be", "Belarusian", "bel_Cyrl", ()),
    ("bg", "Bulgarian", "bul_Cyrl", ("bg_BG",)),
    ("bn", "Bengali", "ben_Beng", ("bn_BD",)),
    ("bo", "Tibetan", "bod_Tibt", ()),
    ("br", "Breton", None, ()),
    ("bs", "Bosnian", "bos_Latn", ()),
    ("ca", "Catalan", "cat_Latn", ("ca_ES",)),
    ("cs", "Czech", "ces_Latn", ("cs_CZ",)),
    ("cy", "Welsh", "cym_Latn", ("cy_GB",)),
    ("da", "Danish", "dan_Latn", ("da_DK",)),
    ("de", "German", "deu_Latn", ("de_DE",)),
    ("el", "Greek", "ell_Grek", ("el_GR",)),
    ("en", "English", "eng_Latn", ("en_GB", "en_US")),
    ("es", "Spanish", "spa_Latn", ("es_ES", "es_MX", "es_AR")),
    ("et", "Estonian", "est_Latn", ("et_EE",)),
    ("eu", "Basque", "eus_Latn", ("eu_ES",)),
    ("fa", "Persian", "pes_Arab", ("fa_IR",)),
    ("fi", "Finnish", "fin_Latn", ("fi_FI",)),
    ("fo", "Faroese", "fao_Latn", ()),
    ("fr", "French", "fra_Latn", ("fr_FR",)),
    ("gl", "Galician", "glg_Latn", ()),
    ("gu", "Gujarati", "guj_Gujr", ("gu_IN",)),
    ("ha", "Hausa", "hau_Latn", ()),
    ("haw", "Hawaiian", None, ()),
    ("he", "Hebrew", "heb_Hebr", ("he_IL",)),
    ("hi", "Hindi", "hin_Deva", ("hi_IN",)),
    ("hr", "Croatian", "hrv_Latn", ()),
    ("ht", "Haitian Creole", "hat_Latn", ()),
    ("hu", "Hungarian", "hun_Latn", ("hu_HU",)),
    ("hy", "Armenian", "hye_Armn", ("hy_AM",)),
    ("id", "Indonesian", "ind_Latn", ("id_ID",)),
    ("is", "Icelandic", "isl_Latn", ("is_IS",)),
    ("it", "Italian", "ita_Latn", ("it_IT",)),
    ("ja", "Japanese", "jpn_Jpan", ("ja_JP",)),
    ("jw", "Javanese", "jav_Latn", ()),
    ("ka", "Georgian", "kat_Geor", ("ka_GE",)),
    ("kk", "Kazakh", "kaz_Cyrl", ("kk_KZ",)),
    ("km", "Khmer", "khm_Khmr", ()),
    ("kn", "Kannada", "kan_Knda", ("kn_IN",)),
    ("ko", "Korean", "kor_Hang", ("ko_KR",)),
    ("la", "Latin", None, ()),
    ("lb", "Luxembourgish", "ltz_Latn", ("lb_LU",)),
    ("ln", "Lingala", "lin_Latn", ()),
    ("lo", "Lao", "lao_Laoo", ()),
    ("lt", "Lithuanian", "lit_Latn", ("lt_LT",)),
    ("lv", "Latvian", "lvs_Latn", ("lv_LV",)),
    ("mg", "Malagasy", "plt_Latn", ()),
    ("mi", "Maori", "mri_Latn", ()),
    ("mk", "Macedonian", "mkd_Cyrl", ()),
    ("ml", "Malayalam", "mal_Mlym", ("ml_IN",)),
    ("mn", "Mongolian", "khk_Cyrl", ()),
    ("mr", "Marathi", "mar_Deva", ("mr_IN",)),
    ("ms", "Malay", "zsm_Latn", ()),
    ("mt", "Maltese", "mlt_Latn", ()),
    ("my", "Burmese", "mya_Mymr", ()),
    ("ne", "Nepali", "npi_Deva", ("ne_NP",)),
    ("nl", "Dutch", "nld_Latn", ("nl_NL", "nl_BE")),
    ("nn", "Norwegian Nynorsk", "nno_Latn", ("no_NO",)),
    ("no", "Norwegian", "nob_Latn", ("no_NO",)),
    ("oc", "Occitan", "oci_Latn", ()),
    ("pa", "Punjabi", "pan_Guru", ()),
    ("pl", "Polish", "pol_Latn", ("pl_PL",)),
    ("ps", "Pashto", "pbt_Arab", ()),
    ("pt", "Portuguese", "por_Latn", ("pt_BR", "pt_PT")),
    ("ro", "Romanian", "ron_Latn", ("ro_RO",)),
    ("ru", "Russian", "rus_Cyrl", ("ru_RU",)),
    ("sa", "Sanskrit", "san_Deva", ()),
    ("sd", "Sindhi", "snd_Arab", ()),
    ("si", "Sinhala", "sin_Sinh", ("si_LK",)),
    ("sk", "Slovak", "slk_Latn", ("sk_SK",)),
    ("sl", "Slovenian", "slv_Latn", ("sl_SI",)),
    ("sn", "Shona", "sna_Latn", ()),
    ("so", "Somali", "som_Latn", ()),
    ("sq", "Albanian", "als_Latn", ("sq_AL",)),
    ("sr", "Serbian", "srp_Cyrl", ("sr_RS",)),
    ("su", "Sundanese", "sun_Latn", ()),
    ("sv", "Swedish", "swe_Latn", ("sv_SE",)),
    ("sw", "Swahili", "swh_Latn", ("sw_CD",)),
    ("ta", "Tamil", "tam_Taml", ("ta_IN",)),
    ("te", "Telugu", "tel_Telu", ("te_IN",)),
    ("tg", "Tajik", "tgk_Cyrl", ()),
    ("th", "Thai", "tha_Thai", ("th_TH",)),
    ("tk", "Turkmen", "tuk_Latn", ()),
    ("tl", "Tagalog", "tgl_Latn", ()),
    ("tr", "Turkish", "tur_Latn", ("tr_TR",)),
    ("tt", "Tatar", "tat_Cyrl", ()),
    ("uk", "Ukrainian", "ukr_Cyrl", ("uk_UA",)),
    ("ur", "Urdu", "urd_Arab", ("ur_PK",)),
    ("uz", "Uzbek", "uzn_Latn", ("uz_UZ",)),
    ("vi", "Vietnamese", "vie_Latn", ("vi_VN",)),
    ("yi", "Yiddish", "ydd_Hebr", ()),
    ("yo", "Yoruba", "yor_Latn", ()),
    ("yue", "Cantonese", "yue_Hant", ()),
    ("zh", "Chinese", "zho_Hans", ("zh_CN",)),
]

LANGUAGES: dict[str, Language] = {r[0]: Language(*r) for r in _ROWS}
# Kurdish: Piper and NLLB have it, Whisper does not.
LANGUAGES["ku"] = Language("ku", "Kurdish (Kurmanji)", "kmr_Latn", ("ku_TR",), whisper=False)


def get(code: str) -> Language:
    code = code.strip("<|>").lower()
    if code not in LANGUAGES:
        raise KeyError(f"Unknown language code: {code!r}")
    return LANGUAGES[code]


def whisper_token(code: str) -> str:
    return f"<|{get(code).code}|>"


def name(code: str | None) -> str:
    return "Auto" if code is None else get(code).name


def has_voice(code: str) -> bool:
    return bool(get(code).piper)


# Whisper often labels Norwegian Bokmål as Nynorsk and back; treat them as one speaker language.
_SAME = [{"no", "nn"}]


def same(a: str | None, b: str | None) -> bool:
    if not a or not b:
        return False
    a, b = a.strip("<|>").lower(), b.strip("<|>").lower()
    return a == b or any(a in g and b in g for g in _SAME)


# Languages Whisper confuses with each other. Used only in "Auto" mode before the other
# person's language is known: a Norwegian user heard as Swedish or Danish is still the user.
_CLOSE = [{"no", "nn", "da", "sv"}, {"es", "ca", "gl"}, {"hr", "sr", "bs", "sl"}, {"cs", "sk"},
          {"ru", "uk", "be"}, {"hi", "ur"}, {"ms", "id"}, {"zh", "yue"}]


def aliases(code: str) -> list[str]:
    """`code` plus codes Whisper uses for the same speaker language (no -> no, nn)."""
    code = code.strip("<|>").lower()
    for g in _SAME:
        if code in g:
            return [code] + sorted(g - {code})
    return [code]


def close(a: str | None, b: str | None) -> bool:
    if same(a, b):
        return True
    if not a or not b:
        return False
    return any(a in g and b in g for g in _CLOSE)


# Letters beyond a-z that each Latin-script language uses. A transcript forced into language X
# that contains other accented letters was almost certainly another language
# (Norwegian "Nei." forced to Hungarian came out as "Kom så!"; Hungarian has no "å").
_LATIN_EXTRA = {
    "no": "æøåéèê", "nn": "æøåéèê", "da": "æøåéè", "sv": "åäöé", "fi": "äöå", "is": "áðéíóúýþæö",
    "de": "äöüß", "hu": "áéíóöőúüű", "fr": "àâæçéèêëîïôœùûüÿ", "es": "áéíñóúü", "it": "àèéìíîòóùú",
    "pt": "áâãàçéêíóôõú", "nl": "éëïóöüèáà", "pl": "ąćęłńóśźż", "cs": "áčďéěíňóřšťúůýž",
    "sk": "áäčďéíĺľňóôŕšťúýž", "tr": "çğıöşüâî", "ro": "ăâîșțşţ", "hr": "čćđšž", "bs": "čćđšž",
    "sl": "čšžćđ", "et": "äöõüšž", "lv": "āčēģīķļņšūž", "lt": "ąčęėįšųūž", "ca": "àçèéíïòóúü·",
    "eu": "ñç", "en": "éèçïëáñ", "ga": "áéíóú", "cy": "âêîôûŵŷäëïöüáéíóúàèìòù", "sq": "çë",
}
_SCRIPT_RANGES = {
    "Latn": [(0x0041, 0x024F)], "Cyrl": [(0x0400, 0x052F)], "Grek": [(0x0370, 0x03FF)],
    "Arab": [(0x0600, 0x06FF), (0x0750, 0x077F)], "Hebr": [(0x0590, 0x05FF)], "Deva": [(0x0900, 0x097F)],
    "Thai": [(0x0E00, 0x0E7F)], "Geor": [(0x10A0, 0x10FF)], "Armn": [(0x0530, 0x058F)],
    "Hang": [(0xAC00, 0xD7AF), (0x1100, 0x11FF)], "Hans": [(0x4E00, 0x9FFF)], "Hant": [(0x4E00, 0x9FFF)],
    "Jpan": [(0x3040, 0x30FF), (0x4E00, 0x9FFF)],
}


def plausible(text: str, code: str) -> bool:
    """False if `text` clearly cannot be written in language `code` (wrong script or letters)."""
    lang = LANGUAGES.get(code.strip("<|>").lower())
    letters = [ch for ch in text.lower() if ch.isalpha()]
    if not lang or not lang.nllb or not letters:
        return True
    script = lang.nllb.split("_")[1]
    ranges = _SCRIPT_RANGES.get(script)
    if ranges:
        inside = sum(any(a <= ord(ch) <= b for a, b in ranges) for ch in letters)
        if inside < len(letters) * 0.8:
            return False
    if script == "Latn" and lang.code in _LATIN_EXTRA:
        allowed = set("abcdefghijklmnopqrstuvwxyz") | set(_LATIN_EXTRA[lang.code])
        if any(ch not in allowed for ch in letters if ord(ch) < 0x0250):
            return False
    return True


def missing_accents(text: str, code: str) -> bool:
    """True if `text` (3+ letters) uses none of the accented letters its language normally needs.
    Typed Hungarian without accents translates badly ("nem ertem" -> "I didn't manage")."""
    code = code.strip("<|>").lower()
    # Only languages where almost every sentence has accents (Norwegian often has no æøå).
    if code not in ("hu", "cs", "sk", "pl", "ro", "lv", "lt", "is", "vi"):
        return False
    extra = _LATIN_EXTRA.get(code, "")
    letters = [c for c in text.lower() if c.isalpha()]
    return len(letters) >= 6 and not any(c in extra for c in letters)
