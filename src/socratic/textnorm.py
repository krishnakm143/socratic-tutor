"""Unicode normalisation for learner answers and hints.

Learners type on phones, paste from PDFs and use math keyboards, so the same answer arrives as
``-3``, ``−3`` (U+2212), ``–3`` (en dash), ``３`` (full width) or ``3`` with a zero-width space in
it. Without normalisation the grader drops the minus sign of ``−3`` (marking it correct when the
answer is ``3``) and the leak guardrail misses ``−3`` in a hint. Everything that compares text goes
through :func:`normalize_text` first.
"""
from __future__ import annotations

import re
import unicodedata

_SUPERSCRIPTS = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻", "0123456789-")
_DASHES = "‐‑‒–—―−➖﹘﹣－"
_TRANSLATE = str.maketrans(
    {
        **{c: "-" for c in _DASHES},
        "⁄": "/",  # fraction slash (NFKC turns ¾ into 3⁄4)
        "∕": "/",  # division slash
        "÷": "/",  # ÷
        "×": "*",  # ×
        "⋅": "*",  # ⋅
        "·": "*",  # ·
        "∗": "*",  # ∗
        "“": '"',
        "”": '"',
        "„": '"',
        "‘": "'",
        "’": "'",
        "‚": "'",
        "«": '"',
        "»": '"',
    }
)
_SUPERSCRIPT_RUN = re.compile(r"[⁰¹²³⁴⁵⁶⁷⁸⁹⁻]+")


def _strip_invisible(text: str) -> str:
    # Cf = format characters (zero-width space/joiners, BOM, bidi controls); Cc = control characters.
    return "".join(
        ch for ch in text
        if ch in "\n\t" or unicodedata.category(ch) not in {"Cf", "Cc", "Cs", "Co", "Cn"}
    )


def normalize_text(text: object) -> str:
    """NFKC + math-symbol folding + invisible-character removal. Safe on any input (non-str -> "")."""
    if not isinstance(text, str):
        return ""
    # Superscripts would fold to plain digits under NFKC (2³ -> "23"), so make the power explicit first.
    text = _SUPERSCRIPT_RUN.sub(lambda m: "^" + m.group(0).translate(_SUPERSCRIPTS), text)
    text = unicodedata.normalize("NFKC", text)
    return _strip_invisible(text).translate(_TRANSLATE)


def storable(text: object) -> str:
    """Drop what SQLite / JSON cannot round-trip (lone surrogates, NUL) but otherwise keep the text as typed."""
    if not isinstance(text, str):
        return ""
    return "".join(ch for ch in text if not 0xD800 <= ord(ch) <= 0xDFFF).replace("\x00", "")
