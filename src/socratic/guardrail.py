"""Answer-leak guardrail for Socratic hints.

Levels 1 and 2 of the hint ladder must *never* reveal the answer. Hints can come
from an LLM, so they are checked here before they reach the learner. The check
is answer-type aware:

* numeric answers - any number in the hint whose value equals the answer
  (so "0.75" is caught for an answer of "3/4");
* short exact answers - whole-word match (or whitespace-insensitive substring
  for symbolic answers such as ``[6, 7]`` or ``2n-5``);
* code - any substantive line of the reference solution;
* free text - any 6-word run copied from the model answer;
* plus explicit give-away phrases ("the answer is ...").
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .items import Item

_NUM = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?(?:\s*/\s*\d+(?:\.\d+)?)?")
_GIVEAWAY = re.compile(r"\b(the (correct )?answer is|answer:|solution is|it equals|the result is)\b", re.I)


@dataclass(frozen=True)
class GuardrailVerdict:
    allowed: bool
    reason: str = ""


def parse_number(text: str) -> float | None:
    text = text.strip().replace(",", "")
    try:
        if "/" in text:
            num, den = text.split("/", 1)
            return float(num) / float(den)
        return float(text)
    except (ValueError, ZeroDivisionError):
        return None


def _numbers_in(text: str) -> list[float]:
    out = []
    for match in _NUM.findall(text):
        val = parse_number(match.replace(" ", ""))
        if val is not None:
            out.append(val)
    return out


def _squash(text: str) -> str:
    return re.sub(r"\s+", "", text).lower()


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", text.lower())


def check_hint(hint: str, item: Item, level: int) -> GuardrailVerdict:
    """Return whether `hint` may be shown at `level` for `item`."""
    if level >= 3:
        return GuardrailVerdict(True, "bottom-out level may reveal")
    if not hint.strip():
        return GuardrailVerdict(False, "empty hint")
    if _GIVEAWAY.search(hint):
        return GuardrailVerdict(False, "give-away phrase")

    answers = [item.answer, *item.accept]
    if item.type in ("numeric", "exact"):
        for ans in answers:
            value = parse_number(ans)
            if value is not None:
                if any(abs(v - value) < 1e-9 for v in _numbers_in(hint)):
                    return GuardrailVerdict(False, "hint contains the numeric answer")
                continue
            norm = ans.strip().strip("'\"").lower()
            if re.fullmatch(r"[a-z0-9_ ]+", norm):
                if re.search(rf"(?<![a-z0-9_]){re.escape(norm)}(?![a-z0-9_])", hint.lower()):
                    return GuardrailVerdict(False, "hint contains the answer text")
            elif _squash(norm) and _squash(norm) in _squash(hint):
                return GuardrailVerdict(False, "hint contains the answer expression")
    elif item.type == "code":
        squashed_hint = _squash(hint)
        for line in item.answer.splitlines():
            line = line.strip()
            if line.startswith("def ") or len(_squash(line)) < 10:
                continue
            if _squash(line) in squashed_hint:
                return GuardrailVerdict(False, "hint contains a line of the reference solution")
    elif item.type == "rubric":
        ref = _words(item.answer)
        hint_text = " " + " ".join(_words(hint)) + " "
        for i in range(len(ref) - 5):
            if " " + " ".join(ref[i : i + 6]) + " " in hint_text:
                return GuardrailVerdict(False, "hint copies the model answer")
    return GuardrailVerdict(True)
