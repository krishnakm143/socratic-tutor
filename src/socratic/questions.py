"""Question generation: LLM-authored variants, validated, with the item bank as fallback.

LLM questions are only accepted when they can be checked mechanically:
* Python "what does this print?" items carry `code_to_run`; the sandbox executes
  it and the *observed* stdout becomes the answer key (the model's claimed
  answer is discarded), so the key cannot be hallucinated.
* Numeric items must parse as numbers.
* Both hints must pass the answer-leak guardrail.
Anything else falls back to the closest-difficulty bank item.
"""
from __future__ import annotations

import hashlib
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from .guardrail import check_hint, parse_number
from .items import Item, ItemBank
from .llm import LLMClient
from .sandbox import run_code
from .skills import SkillGraph


class GeneratedQuestion(BaseModel):
    model_config = ConfigDict(extra="forbid")
    prompt: str
    answer_type: Literal["numeric", "exact"]
    answer: str
    code_to_run: str = Field(description="For Python output questions: the exact snippet; else empty string")
    hint_1: str
    hint_2: str
    explanation: str


def difficulty_for(p_mastery: float) -> int:
    if p_mastery < 0.4:
        return 1
    if p_mastery < 0.75:
        return 2
    return 3


class QuestionGenerator:
    def __init__(self, bank: ItemBank, graph: SkillGraph, llm: LLMClient | None = None, use_llm: bool = True):
        self.bank = bank
        self.graph = graph
        self.llm = llm or LLMClient(offline=True)
        self.use_llm = use_llm
        self.stats = {"llm": 0, "bank": 0, "rejected": 0}

    def generate(self, skill_id: str, difficulty: int, exclude: set[str] | None = None) -> Item:
        fallback_item = self.bank.pick(skill_id, difficulty, exclude)
        if self.llm.offline or not self.use_llm:
            self.stats["bank"] += 1
            return fallback_item
        item = self._from_llm(skill_id, difficulty, fallback_item)
        if item is None:
            self.stats["bank"] += 1
            return fallback_item
        self.stats["llm"] += 1
        return item

    def _from_llm(self, skill_id: str, difficulty: int, fallback_item: Item) -> Item | None:
        skill = self.graph[skill_id]
        examples = "\n\n".join(
            f"Example (difficulty {it.difficulty}): {it.prompt}\nAnswer: {it.answer}"
            for it in self.bank.for_skill(skill_id)
            if it.type in ("numeric", "exact")
        )
        used_fallback = False

        def fallback() -> GeneratedQuestion:
            nonlocal used_fallback
            used_fallback = True
            return GeneratedQuestion(prompt="", answer_type="exact", answer="", code_to_run="",
                                     hint_1="", hint_2="", explanation="")

        system = (
            "You write short practice questions for an adaptive tutor. Each question has a single "
            "unambiguous answer. For Python skills write 'What does this print?' questions and put the "
            "exact snippet in code_to_run. Hints are Socratic questions and never contain the answer."
        )
        prompt = (
            f"Skill: {skill.name} - {skill.description}\nTarget difficulty: {difficulty} (1 easy - 3 hard)\n"
            f"{examples}\n\nWrite one NEW question that differs from the examples."
        )
        q = self.llm.structured(system, prompt, GeneratedQuestion, fallback=fallback, effort="low")
        if used_fallback:
            return None
        answer = q.answer.strip()
        if q.code_to_run.strip():
            run = run_code(q.code_to_run)
            if not run.ok or not run.stdout.strip():
                self.stats["rejected"] += 1
                return None
            answer = run.stdout.strip()  # ground truth from execution, not from the model
        if q.answer_type == "numeric" and parse_number(answer) is None:
            self.stats["rejected"] += 1
            return None
        digest = hashlib.sha1(q.prompt.encode()).hexdigest()[:8]
        item = Item(
            id=f"gen-{skill_id}-{digest}",
            skill=skill_id,
            difficulty=difficulty,
            type=q.answer_type,
            prompt=q.prompt,
            answer=answer,
            tol=0.001,
            hints=[q.hint_1, q.hint_2],
            explanation=q.explanation,
            source="llm",
        )
        if not all(check_hint(h, item, lvl).allowed for lvl, h in ((1, q.hint_1), (2, q.hint_2))):
            # Keep the validated question but swap in the bank's authored hints.
            item.hints = list(fallback_item.hints)
            if not all(check_hint(h, item, i + 1).allowed for i, h in enumerate(item.hints)):
                item.hints = []
        return item
