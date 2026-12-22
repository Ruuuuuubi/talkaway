"""Build voice_catalog.json. Every voice key is checked against Piper's voices.json."""
import json, sys
voices = json.load(open(sys.argv[1]))
C, N, D, G = "model_card", "voice_name", "dataset", "guess"
# locale: (female, male, any) ; each entry (voice_key, source[, speaker_id])
T = {
 "af_ZA": (None, None, "af_ZA-google-medium"),
 "ar_JO": (None, ("ar_JO-clartts-medium", C), None),
 "bg_BG": (None, ("bg_BG-dimitar-medium", N), None),
 "bn_BD": (None, None, "bn_BD-google-medium"),
 "ca_ES": (("ca_ES-upc_ona-medium", N), ("ca_ES-upc_pau-x_low", N), None),
 "cs_CZ": (("cs_CZ-kasandra-medium", N), ("cs_CZ-jirka-medium", N), None),
 "cy_GB": (None, ("cy_GB-gwryw_gogleddol-medium", N), "cy_GB-bu_tts-medium"),
 "da_DK": (None, None, "da_DK-talesyntese-medium"),
 "de_DE": (("de_DE-kerstin-medium", N), ("de_DE-thorsten-high", N), None),
 "el_GR": (("el_GR-rapunzelina-medium", N), None, None),
 "en_GB": (("en_GB-cori-high", C), ("en_GB-northern_english_male-medium", N), None),
 "en_US": (("en_US-ljspeech-high", C), ("en_US-bryce-medium", C), None),
 "es_AR": (("es_AR-daniela-high", N), None, None),
 "es_ES": (("es_ES-sharvard-medium", C, 1), ("es_ES-sharvard-medium", C, 0), None),
 "es_MX": (None, ("es_MX-claude-high", G), None),
 "et_EE": (None, None, "et_EE-news-medium"),
 "eu_ES": (("eu_ES-maider-medium", N), ("eu_ES-antton-medium", N), None),
 "fa_IR": (None, ("fa_IR-gyro-medium", C), None),
 "fi_FI": (None, ("fi_FI-harri-medium", N), None),
 "fr_FR": (("fr_FR-siwis-medium", D), ("fr_FR-tom-medium", N), None),
 "gu_IN": (None, None, "gu_IN-google-medium"),
 "he_IL": (None, ("he_IL-saspeech-medium", D), None),
 "hi_IN": (("hi_IN-priyamvada-medium", N), ("hi_IN-rohan-medium", C), None),
 "hu_HU": (("hu_HU-anna-medium", N), ("hu_HU-imre-medium", N), None),
 "hy_AM": (None, ("hy_AM-gor-medium", N), None),
 "id_ID": (None, None, "id_ID-news_tts-medium"),
 "is_IS": (("is_IS-salka-medium", N), ("is_IS-steinn-medium", N), None),
 "it_IT": (("it_IT-paola-medium", N), ("it_IT-riccardo-x_low", N), None),
 "ja_JP": (None, None, "ja_JP-kokoro-medium"),
 "ka_GE": (("ka_GE-natia-medium", N), None, None),
 "kk_KZ": (None, None, "kk_KZ-issai-high"),
 "kn_IN": (None, None, "kn_IN-google-medium"),
 "ko_KR": (("ko_KR-kss-medium", D), None, None),
 "ku_TR": (None, None, "ku_TR-berfin_renas-medium"),
 "lb_LU": (("lb_LU-marylux-medium", N), None, None),
 "lt_LT": (("lt_LT-ingute-medium", N), None, None),
 "lv_LV": (None, ("lv_LV-aivars-medium", N), None),
 "ml_IN": (("ml_IN-meera-medium", N), ("ml_IN-arjun-medium", N), None),
 "mr_IN": (None, None, "mr_IN-google-medium"),
 "ne_NP": (None, None, "ne_NP-google-medium"),
 "nl_BE": (("nl_BE-nathalie-medium", N), ("nl_BE-flemishguy-medium", N), None),
 "nl_NL": (None, ("nl_NL-pim-medium", N), None),
 "no_NO": (None, None, "no_NO-talesyntese-medium"),
 "pl_PL": (("pl_PL-gosia-medium", N), ("pl_PL-darkman-medium", N), None),
 "pt_BR": (None, ("pt_BR-faber-medium", N), None),
 "pt_PT": (None, ("pt_PT-tugão-medium", N), None),
 "ro_RO": (None, ("ro_RO-mihai-medium", N), None),
 "ru_RU": (("ru_RU-irina-medium", N), ("ru_RU-dmitri-medium", N), None),
 "si_LK": (None, None, "si_LK-google-medium"),
 "sk_SK": (("sk_SK-lili-medium", N), None, None),
 "sl_SI": (None, ("sl_SI-artur-medium", N), None),
 "sq_AL": (None, ("sq_AL-edon-medium", N), None),
 "sr_RS": (None, None, "sr_RS-serbski_institut-medium"),
 "sv_SE": (("sv_SE-alma-medium", N), None, "sv_SE-nst-medium"),
 "sw_CD": (None, None, "sw_CD-lanfrica-medium"),
 "ta_IN": (None, None, "ta_IN-google-medium"),
 "te_IN": (("te_IN-maya-medium", N), ("te_IN-venkatesh-medium", N), None),
 "th_TH": (None, None, "th_TH-tsync2-medium"),
 "tr_TR": (None, None, "tr_TR-dfki-medium"),
 "uk_UA": (("uk_UA-tetiana-high", N), ("uk_UA-mykyta-high", N), None),
 "ur_PK": (("ur_PK-aegis_female-medium", C), ("ur_PK-fasih-medium", C), None),
 "uz_UZ": (None, None, "uz_UZ-cv30fd02-medium"),
 "vi_VN": (None, None, "vi_VN-vais1000-medium"),
 "zh_CN": (("zh_CN-huayan-medium", D), None, None),
}
def path(key, ext):
    files = voices[key]["files"]
    return next(f for f in files if f.endswith(ext) and not f.endswith(".onnx.json") or (ext == ".onnx.json" and f.endswith(".onnx.json")))
out = {}
for loc, (fem, mal, anyv) in T.items():
    e = {"name": f'{voices[next(k for k in voices if voices[k]["language"]["code"]==loc)]["language"]["name_english"]} ({voices[next(k for k in voices if voices[k]["language"]["code"]==loc)]["language"]["country_english"]})'}
    for g, v in (("female", fem), ("male", mal)):
        if v:
            assert v[0] in voices, v[0]
            item = {"voice": v[0], "onnx": path(v[0], ".onnx"), "gender_source": v[1]}
            if len(v) > 2: item["speaker"] = v[2]
            e[g] = item
    if anyv:
        assert anyv in voices, anyv
        e["unknown_gender"] = {"voice": anyv, "onnx": path(anyv, ".onnx"), "gender_source": "not_known"}
    out[loc] = e
missing = sorted({v["language"]["code"] for v in voices.values()} - set(out))
assert not missing, missing
cat = {
 "schema": 1,
 "repo": "rhasspy/piper-voices",
 "built_from": "voices.json fetched 2026-12-18",
 "gender_source_legend": {
   "model_card": "The voice's MODEL_CARD states the speaker gender.",
   "dataset": "The training dataset is documented as one speaker of this gender. Not confirmed by listening.",
   "voice_name": "Inferred from the voice name. Not confirmed by listening.",
   "guess": "Weak inference. Preview before relying on it.",
   "not_known": "Gender unknown. Used when no gendered voice exists for the language."
 },
 "languages": out,
}
json.dump(cat, open(sys.argv[2], "w"), ensure_ascii=False, indent=1)
from collections import Counter
print(len(out), "locales;", Counter(i["gender_source"] for e in out.values() for k,i in e.items() if k!="name"))
print("both genders:", sum(1 for e in out.values() if "male" in e and "female" in e))
