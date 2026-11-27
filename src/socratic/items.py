"""Item bank: templated questions with answers, hints and worked explanations."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field

AnswerType = Literal["numeric", "exact", "code", "rubric"]


class Item(BaseModel):
    id: str
    skill: str
    difficulty: int = Field(ge=1, le=3)
    type: AnswerType
    prompt: str
    answer: str
    accept: list[str] = Field(default_factory=list)
    tol: float = 1e-6
    tests: list[str] = Field(default_factory=list)
    entrypoint: str | None = None
    concepts: list[list[str]] = Field(default_factory=list)
    hints: list[str] = Field(default_factory=list)
    explanation: str = ""
    source: str = "bank"

    def public(self) -> dict:
        """The learner-facing view: never includes the answer, tests or hints."""
        return {
            "item_id": self.id,
            "skill_id": self.skill,
            "difficulty": self.difficulty,
            "answer_type": self.type,
            "prompt": self.prompt,
            "source": self.source,
        }


class ItemBank:
    def __init__(self, items: list[Item]):
        self.items = {it.id: it for it in items}
        self.by_skill: dict[str, list[Item]] = defaultdict(list)
        for it in items:
            self.by_skill[it.skill].append(it)

    @classmethod
    def from_yaml(cls, path: str | Path) -> ItemBank:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        return cls([Item(**it) for it in raw["items"]])

    def __len__(self) -> int:
        return len(self.items)

    def get(self, item_id: str) -> Item:
        return self.items[item_id]

    def for_skill(self, skill_id: str) -> list[Item]:
        return list(self.by_skill.get(skill_id, []))

    def pick(self, skill_id: str, difficulty: int, exclude: set[str] | None = None) -> Item:
        """Closest-difficulty item for a skill, preferring ones the learner has not seen."""
        pool = self.for_skill(skill_id)
        if not pool:
            raise KeyError(f"no items for skill {skill_id!r}")
        exclude = exclude or set()
        fresh = [it for it in pool if it.id not in exclude] or pool
        return min(fresh, key=lambda it: (abs(it.difficulty - difficulty), it.id in exclude, it.id))
