"""Socratic hint ladder.

Level 1 - a guiding question that points at the relevant concept.
Level 2 - a narrower question that points at the next concrete step.
Level 3 - the bottom-out worked explanation (the only level allowed to reveal).

Levels 1-2 may be LLM-generated (tailored to the learner's wrong answer) but
always pass through the answer-leak guardrail; a blocked hint is replaced by the
authored bank hint, and if that is also blocked, by a generic safe prompt.
"""
from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from .guardrail import check_hint
from .items import Item
from .llm import LLMClient

MAX_LEVEL = 3
GENERIC_HINTS = {
    1: "What exactly is the question asking you to find, and which idea from this topic applies?",
    2: "Try writing out the first step on its own. What does the problem look like after that step?",
}


class HintText(BaseModel):
    model_config = ConfigDict(extra="forbid")
    hint: str = Field(description="One or two sentences, phrased as a guiding question; never the answer")


class Hint(BaseModel):
    level: int
    text: str
    source: str  # llm | bank | generic | explanation
    reveals_answer: bool = False
    guardrail_blocked: list[str] = Field(default_factory=list)


class HintLadder:
    def __init__(self, llm: LLMClient | None = None):
        self.llm = llm or LLMClient(offline=True)
        self.blocked_count = 0

    def hint(self, item: Item, level: int, learner_answer: str | None = None) -> Hint:
        level = max(1, min(level, MAX_LEVEL))
        if level == MAX_LEVEL:
            text = item.explanation or f"Worked solution: the answer is {item.answer}."
            return Hint(level=3, text=text, source="explanation", reveals_answer=True)

        bank_hint = item.hints[level - 1] if len(item.hints) >= level else GENERIC_HINTS[level]
        candidates: list[tuple[str, str]] = []
        if not self.llm.offline:
            candidates.append((self._llm_hint(item, level, learner_answer, bank_hint), "llm"))
        candidates += [(bank_hint, "bank"), (GENERIC_HINTS[level], "generic")]

        blocked: list[str] = []
        for text, source in candidates:
            verdict = check_hint(text, item, level)
            if verdict.allowed:
                return Hint(level=level, text=text, source=source, guardrail_blocked=blocked)
            blocked.append(f"{source}: {verdict.reason}")
            self.blocked_count += 1
        return Hint(level=level, text=GENERIC_HINTS[level], source="generic", guardrail_blocked=blocked)

    def _llm_hint(self, item: Item, level: int, learner_answer: str | None, bank_hint: str) -> str:
        style = (
            "Ask one guiding question about the underlying concept."
            if level == 1
            else "Ask one narrower question that points to the specific next step."
        )
        system = (
            "You are a Socratic tutor. You NEVER state the final answer, any number equal to it, "
            "or any line of the solution code. You respond with a short guiding question."
        )
        prompt = (
            f"Problem: {item.prompt}\nCorrect answer (secret, never reveal): {item.answer}\n"
            f"Learner's last answer: {learner_answer or '(none yet)'}\nHint level {level} of 3. {style}"
        )
        return self.llm.structured(
            system, prompt, HintText, fallback=lambda: HintText(hint=bank_hint), effort="low"
        ).hint
