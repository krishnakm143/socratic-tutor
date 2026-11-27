"""Answer grading: exact, numeric, sandboxed code execution, and LLM rubric (with fallback)."""
from __future__ import annotations

import re

from pydantic import BaseModel, ConfigDict, Field

from .guardrail import parse_number
from .items import Item
from .llm import LLMClient
from .sandbox import run_code

_LAST_NUMBER = re.compile(r"-?\d+(?:\.\d+)?(?:\s*/\s*-?\d+(?:\.\d+)?)?")


class GradeResult(BaseModel):
    correct: bool
    score: float = Field(ge=0, le=1)
    feedback: str
    method: str
    details: dict = Field(default_factory=dict)


class RubricVerdict(BaseModel):
    model_config = ConfigDict(extra="forbid")
    score: float = Field(ge=0, le=1, description="0-1 coverage of the rubric concepts")
    correct: bool
    feedback: str = Field(description="One encouraging sentence; must not state the model answer")
    missing_concepts: list[str]


def normalize_exact(text: str) -> str:
    text = text.strip().rstrip(".")
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "'\"":
        text = text[1:-1]
    return re.sub(r"\s+", "", text).lower()


def extract_number(response: str) -> float | None:
    text = response.strip()
    if "=" in text:  # "x = 8"
        text = text.split("=")[-1]
    matches = _LAST_NUMBER.findall(text.replace(",", ""))
    return parse_number(matches[-1].replace(" ", "")) if matches else None


class Grader:
    def __init__(self, llm: LLMClient | None = None, code_timeout: float = 2.0):
        self.llm = llm or LLMClient(offline=True)
        self.code_timeout = code_timeout

    def grade(self, item: Item, response: str) -> GradeResult:
        response = response or ""
        if item.type == "numeric":
            return self._numeric(item, response)
        if item.type == "exact":
            return self._exact(item, response)
        if item.type == "code":
            return self._code(item, response)
        if item.type == "rubric":
            return self._rubric(item, response)
        raise ValueError(f"unsupported item type {item.type}")

    # ---------------------------------------------------------------- numeric
    def _numeric(self, item: Item, response: str) -> GradeResult:
        got = extract_number(response)
        expected = parse_number(item.answer)
        if got is None:
            return GradeResult(correct=False, score=0, feedback="I couldn't find a number in your answer.",
                               method="numeric")
        ok = expected is not None and abs(got - expected) <= max(item.tol, 1e-9)
        return GradeResult(
            correct=ok,
            score=1.0 if ok else 0.0,
            feedback="Correct." if ok else "Not quite.",
            method="numeric",
            details={"parsed": got},
        )

    # ------------------------------------------------------------------ exact
    def _exact(self, item: Item, response: str) -> GradeResult:
        targets = {normalize_exact(a) for a in [item.answer, *item.accept]}
        got = normalize_exact(response)
        ok = got in targets
        if not ok and parse_number(item.answer) is not None:
            val = parse_number(response.strip())
            ok = val is not None and abs(val - parse_number(item.answer)) < 1e-9
        return GradeResult(correct=ok, score=float(ok), feedback="Correct." if ok else "Not quite.",
                           method="exact")

    # ------------------------------------------------------------------- code
    def _code(self, item: Item, response: str) -> GradeResult:
        result = run_code(response, item.tests, timeout=self.code_timeout)
        if not result.ok:
            return GradeResult(correct=False, score=0, method="code-sandbox",
                               feedback=f"Your code did not run: {result.error}",
                               details={"error": result.error, "timed_out": result.timed_out})
        failing = [t for t in result.tests if not t["passed"]]
        score = result.passed / max(result.total, 1)
        if not failing:
            feedback = f"All {result.total} tests passed."
        else:
            first = failing[0]
            why = f" ({first['error']})" if first["error"] else ""
            feedback = f"{result.passed}/{result.total} tests passed. Failing check: {first['test']}{why}"
        return GradeResult(correct=not failing, score=score, method="code-sandbox", feedback=feedback,
                           details={"tests": result.tests})

    # ----------------------------------------------------------------- rubric
    def _rubric(self, item: Item, response: str) -> GradeResult:
        def fallback() -> RubricVerdict:
            return keyword_rubric(item, response)

        system = (
            "You are a strict but kind tutor grading a short free-text answer against a rubric. "
            "Score concept coverage from 0 to 1. Mark correct only if the core idea is right. "
            "Never quote or reveal the model answer in your feedback."
        )
        concepts = "; ".join(" / ".join(group) for group in item.concepts)
        prompt = (
            f"Question: {item.prompt}\nModel answer: {item.answer}\nRubric concepts: {concepts}\n"
            f"Learner answer: {response}\nReturn the verdict."
        )
        verdict = self.llm.structured(system, prompt, RubricVerdict, fallback=fallback, effort="low")
        method = "rubric-heuristic" if self.llm.offline else "rubric-llm"
        return GradeResult(correct=verdict.correct, score=verdict.score, feedback=verdict.feedback,
                           method=method, details={"missing_concepts": verdict.missing_concepts})


def keyword_rubric(item: Item, response: str, threshold: float = 0.66) -> RubricVerdict:
    """Deterministic fallback: fraction of concept groups with at least one synonym present."""
    text = " " + re.sub(r"[^a-z0-9 ]+", " ", response.lower()) + " "
    hits, missing = 0, []
    for group in item.concepts:
        if any(f" {kw.lower()} " in text or (" " in kw and kw.lower() in text) for kw in group):
            hits += 1
        else:
            missing.append(group[0])
    score = hits / max(len(item.concepts), 1)
    ok = score >= threshold and len(response.split()) >= 4
    feedback = (
        "Good explanation - you covered the key ideas."
        if ok
        else "You're on the way. Can you say more about: " + ", ".join(missing) + "?"
        if missing
        else "Can you expand your explanation into a full sentence?"
    )
    return RubricVerdict(score=round(score, 3), correct=ok, feedback=feedback, missing_concepts=missing)
