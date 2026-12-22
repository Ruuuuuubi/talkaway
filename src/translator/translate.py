"""Bidirectional translation with NLLB-200-distilled-600M on CTranslate2 (CPU, int8).

Licence note: the NLLB-200 weights are CC-BY-NC-4.0 (non-commercial). This code is GPL-3.0.
"""
from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass
from pathlib import Path

from . import languages, paths

# Split long input on sentence ends so no segment hits NLLB's 512-token limit.
_SENTENCE_END = re.compile(r"(?<=[.!?。！？])\s+")


# NLLB does not know these quotation marks and writes "⁇" for them. Whisper sometimes adds them.
_QUOTES = str.maketrans({c: '"' for c in "«»„“”‟"} | {c: "'" for c in "‹›‚‘’‛"})
_QUOTE_GAP = re.compile(r'^"\s+|\s+"(?=\s*$)')  # French puts a space inside the marks

SHORT_WORDS = 3


def _segments(text: str) -> list[str]:
    """Split on sentence ends, but join a short sentence to the next one with a comma.

    NLLB-600M mistranslates isolated one- to three-word sentences ("Bonjour." -> "How are
    you?"), while "Bonjour, pouvez-vous ..." translates correctly. A short phrase on its
    own, with nothing to join, is still a known weak spot of the model.
    """
    parts = [x.strip() for x in _SENTENCE_END.split(text) if x.strip()]
    out: list[str] = []
    carry = ""
    for i, p in enumerate(parts):
        p = f"{carry} {p}" if carry else p
        carry = ""
        is_last = i == len(parts) - 1
        if not is_last and len(p.split()) <= SHORT_WORDS:
            carry = re.sub(r"[.!?。！？]+$", ",", p)  # "Bonjour." -> "Bonjour,"
        elif is_last and out and len(p.split()) <= SHORT_WORDS:
            out[-1] = f"{out[-1]} {p}"  # short closing sentence: keep it with the previous one
        else:
            out.append(p)
    return out


@dataclass
class Translation:
    text: str
    src: str
    tgt: str
    seconds: float
    method: str = "nllb"  # "nllb" | "glossary" | "none"


def _norm(s: str) -> str:
    """Lower case, words only, accents removed (typed text often lacks them: "jo napot")."""
    import unicodedata

    plain = "".join(c for c in unicodedata.normalize("NFKD", s.lower()) if not unicodedata.combining(c))
    plain = plain.replace("ø", "o").replace("æ", "ae").replace("ß", "ss").replace("ł", "l")
    return " ".join(re.findall(r"\w+", plain))


_LANGID = None


def _langid():
    """Character n-gram language identifier (py3langid, BSD-3-Clause, offline, ~0.2 ms)."""
    global _LANGID
    if _LANGID is None:
        import py3langid.langid as L

        _LANGID = L.LanguageIdentifier.from_modelpath(L.MODEL_DIR / L.MODEL_FILE, norm_probs=True)
    return _LANGID


class Glossary:
    """Fixed translations for short stand-alone phrases (data/phrases.json)."""

    def __init__(self, path=None):
        import json

        data = json.loads((path or paths.PACKAGE_DATA / "phrases.json").read_text(encoding="utf-8"))
        self.phrases: dict[str, dict[str, list[str]]] = data["phrases"]
        self._index: dict[tuple[str, str], str] = {}
        for pid, forms in self.phrases.items():
            for lang, variants in forms.items():
                for v in variants:
                    self._index[(lang, _norm(v))] = pid

    def knows(self, text: str, lang: str) -> bool:
        return (lang, _norm(text)) in self._index

    def lookup(self, text: str, src: str, tgt: str) -> str | None:
        pid = self._index.get((src, _norm(text)))
        if pid is None:
            return None
        out = self.phrases[pid].get(tgt)
        return out[0] if out else None


class NLLBTranslator:
    def __init__(self, model_dir: Path, threads: int | None = None, device: str = "cpu"):
        import ctranslate2
        import sentencepiece as spm

        model_dir = Path(model_dir)
        threads = threads or max(1, min(4, (os.cpu_count() or 4) // 2))
        # device "cuda": NVIDIA GPUs only (CTranslate2 has no AMD support on Windows).
        compute = "int8_float16" if device == "cuda" else "int8"
        self._tr = ctranslate2.Translator(str(model_dir), device=device, compute_type=compute, intra_threads=threads)
        self.device = device
        self._sp = spm.SentencePieceProcessor(model_file=str(model_dir / "sentencepiece.bpe.model"))
        self.glossary = Glossary()

    def language_score(self, text: str, code: str) -> float:
        """Mean log-probability of `text` as language `code` (NLLB "copying" it). Higher = more likely."""
        tag = languages.get(code).nllb
        toks = self._sp.encode(text, out_type=str)
        r = self._tr.score_batch([[tag, *toks, "</s>"]], [[tag, *toks]])[0]
        lp = r.log_probs[1:]
        return sum(lp) / max(1, len(lp))

    @staticmethod
    def _langid_pick(text: str, a: str, b: str) -> tuple[str, float]:
        """(a or b, probability) from the n-gram identifier restricted to the two languages."""
        ident = _langid()
        ident.set_languages(None)  # set_languages narrows the identifier: widen it again first
        codes = {c for code in (a, b) for c in languages.aliases(code)}
        supported = [c for c in codes if c in ident.nb_classes]
        if not any(c in supported for c in languages.aliases(a)) or not any(c in supported for c in languages.aliases(b)):
            return a, 0.0
        ident.set_languages(supported)
        lang, p = ident.classify(text)
        return (a if lang in languages.aliases(a) else b), float(p)

    def text_language_margin(self, text: str, a: str, b: str) -> tuple[str, float]:
        """(more likely of a/b for written `text`, confidence 0-1). Letters decide outright (1.0).

        The earlier NLLB "copy score" preferred one language for almost any unaccented text
        (8/9 unaccented phrases wrong, 2026-12-19), so it is no longer used here."""
        pa, pb = languages.plausible(text, a), languages.plausible(text, b)
        if pa != pb:
            return (a if pa else b), 1.0
        return self._langid_pick(text, a, b)

    def which_language(self, text: str, candidates: list[str]) -> str:
        """Which of two languages typed `text` is written in: exact short phrase ("igen", "nei",
        accents optional), then letters the language does not have, then the n-gram identifier."""
        cands = [c for c in candidates if c and languages.get(c).nllb]
        if len(cands) < 2:
            return cands[0] if cands else candidates[0]
        a, b = cands[0], cands[1]
        known = [c for c in (a, b) if self.glossary.knows(text, c)]
        if len(known) == 1:
            return known[0]
        return self.text_language_margin(text, a, b)[0]

    def translate(self, text: str, src: str, tgt: str, beam_size: int = 4) -> Translation:
        """Translate `text` from `src` to `tgt` (app language codes, e.g. "en", "no")."""
        t0 = time.perf_counter()
        text = text.strip()
        s, t = languages.get(src), languages.get(tgt)
        if not text or s.code == t.code:
            return Translation(text, s.code, t.code, 0.0, "none")
        fixed = self.glossary.lookup(text, s.code, t.code)
        if fixed:
            return Translation(fixed, s.code, t.code, time.perf_counter() - t0, "glossary")
        if not s.nllb or not t.nllb:
            missing = s if not s.nllb else t
            raise ValueError(f"NLLB-200 cannot translate {missing.name}")

        text = _QUOTE_GAP.sub('"', text.translate(_QUOTES))
        sentences = _segments(text)
        # NLLB source format: [src_lang] tokens </s>; target starts with [tgt_lang].
        batch = [[s.nllb, *self._sp.encode(x, out_type=str), "</s>"] for x in sentences]
        results = self._tr.translate_batch(
            batch,
            target_prefix=[[t.nllb]] * len(batch),
            beam_size=beam_size,
            max_decoding_length=256,
            # NLLB learned subtitle-style dialogue dashes ("- Oui"); never start with one.
            suppress_sequences=[["▁-"]],
        )
        out = []
        for r in results:
            tokens = r.hypotheses[0]
            if tokens and tokens[0] == t.nllb:
                tokens = tokens[1:]
            out.append(self._sp.decode(tokens))
        return Translation(" ".join(out).strip(), s.code, t.code, time.perf_counter() - t0)
