"""Typed text in the third language (no models needed, runs in seconds).

Between two other languages, a typed English sentence must be recognised as English (the third
language) and not forced into the pair. Short phrases stay in the pair. Also checks that the
language identifier is not left narrowed by an earlier check of a different pair.

Run: uv run python tests/test_typed.py
"""
from __future__ import annotations

import sys
from types import SimpleNamespace

from translator.engine import Engine
from translator.translate import NLLBTranslator

CASES = [  # (user, other, pair decision, text, expected third or None)
    ("de", "fr", "de", "Where is the nearest train station please?", "en"),
    ("es", "it", "es", "Can you help me with my luggage", "en"),
    ("de", "fr", "de", "Wo ist der nächste Bahnhof, bitte?", None),
    ("de", "fr", "fr", "Où est la gare la plus proche ?", None),
    ("de", "fr", "de", "Ich komme morgen um acht Uhr", None),
    ("es", "it", "es", "Puedes ayudarme con mi equipaje", None),
    ("nl", "sv", "nl", "Ik kom morgen om acht uur terug", None),
    ("de", "fr", "de", "Okay", None),  # too short to leave the pair
    ("de", "fr", "de", "Yes please", None),
]


def main() -> int:
    eng = SimpleNamespace(config=SimpleNamespace(third_language="en"),
                          translator=SimpleNamespace(_langid_pick=NLLBTranslator._langid_pick),
                          TYPED_THIRD_MIN_WORDS=Engine.TYPED_THIRD_MIN_WORDS, TYPED_THIRD_MIN_P=Engine.TYPED_THIRD_MIN_P)
    fails = 0
    for user, other, written, text, expected in CASES:
        got = Engine.typed_third_language(eng, text, written, user, other)
        ok = got == expected
        fails += not ok
        print(f"[{'PASS' if ok else 'FAIL'}] {user}/{other}: {text!r} -> {got}")
    # The same sentence checked against two pairs in a row must give the same answer.
    a = NLLBTranslator._langid_pick("Puedes ayudarme con mi equipaje", "es", "en")
    NLLBTranslator._langid_pick("Ich komme morgen", "de", "fr")
    b = NLLBTranslator._langid_pick("Puedes ayudarme con mi equipaje", "es", "en")
    ok = a[0] == b[0] == "es" and b[1] > 0.5
    fails += not ok
    print(f"[{'PASS' if ok else 'FAIL'}] identifier not left narrowed: {a} then {b}")
    print("ALL PASSED" if not fails else f"{fails} FAILED")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
