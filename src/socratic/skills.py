"""Skill graph: a prerequisite DAG loaded from YAML.

The graph is the curriculum's backbone. It is validated on load (unknown
prerequisites, duplicate ids and cycles are rejected) and exposes the
topological helpers the selection policies need.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

import yaml


class SkillGraphError(ValueError):
    """Raised when a skill graph definition is invalid."""


@dataclass(frozen=True)
class Skill:
    id: str
    name: str
    domain: str
    description: str
    prerequisites: tuple[str, ...] = field(default_factory=tuple)


class SkillGraph:
    def __init__(self, skills: list[Skill], subject: str = "custom"):
        self.subject = subject
        self.skills: dict[str, Skill] = {}
        for skill in skills:
            if skill.id in self.skills:
                raise SkillGraphError(f"duplicate skill id: {skill.id}")
            self.skills[skill.id] = skill
        for skill in skills:
            for pre in skill.prerequisites:
                if pre not in self.skills:
                    raise SkillGraphError(f"{skill.id} has unknown prerequisite {pre!r}")
                if pre == skill.id:
                    raise SkillGraphError(f"{skill.id} lists itself as a prerequisite")
        _ = self.topological_order  # raises on cycles

    # ------------------------------------------------------------------ loading
    @classmethod
    def from_yaml(cls, path: str | Path) -> SkillGraph:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        skills = [
            Skill(
                id=s["id"],
                name=s.get("name", s["id"]),
                domain=s.get("domain", "general"),
                description=s.get("description", ""),
                prerequisites=tuple(s.get("prerequisites") or ()),
            )
            for s in raw["skills"]
        ]
        return cls(skills, subject=raw.get("subject", "custom"))

    # ---------------------------------------------------------------- structure
    def __len__(self) -> int:
        return len(self.skills)

    def __contains__(self, skill_id: object) -> bool:
        return skill_id in self.skills

    def __getitem__(self, skill_id: str) -> Skill:
        return self.skills[skill_id]

    @property
    def ids(self) -> list[str]:
        return list(self.skills)

    def prerequisites(self, skill_id: str) -> tuple[str, ...]:
        return self.skills[skill_id].prerequisites

    @cached_property
    def dependents(self) -> dict[str, tuple[str, ...]]:
        out: dict[str, list[str]] = {s: [] for s in self.skills}
        for skill in self.skills.values():
            for pre in skill.prerequisites:
                out[pre].append(skill.id)
        return {k: tuple(v) for k, v in out.items()}

    @cached_property
    def topological_order(self) -> list[str]:
        """Kahn's algorithm; ties broken by declaration order for determinism."""
        indegree = {s: len(self.skills[s].prerequisites) for s in self.skills}
        order: list[str] = []
        ready = [s for s in self.skills if indegree[s] == 0]
        while ready:
            node = ready.pop(0)
            order.append(node)
            for child in self.dependents_unsafe(node):
                indegree[child] -= 1
                if indegree[child] == 0:
                    ready.append(child)
        if len(order) != len(self.skills):
            cyclic = sorted(s for s, d in indegree.items() if d > 0)
            raise SkillGraphError(f"skill graph has a cycle involving: {cyclic}")
        return order

    def dependents_unsafe(self, skill_id: str) -> list[str]:
        # Used during validation, before `dependents` can be trusted.
        return [s.id for s in self.skills.values() if skill_id in s.prerequisites]

    def ancestors(self, skill_id: str) -> set[str]:
        seen: set[str] = set()
        stack = list(self.prerequisites(skill_id))
        while stack:
            node = stack.pop()
            if node not in seen:
                seen.add(node)
                stack.extend(self.prerequisites(node))
        return seen

    def descendants(self, skill_id: str) -> set[str]:
        seen: set[str] = set()
        stack = list(self.dependents[skill_id])
        while stack:
            node = stack.pop()
            if node not in seen:
                seen.add(node)
                stack.extend(self.dependents[node])
        return seen

    def depth(self, skill_id: str) -> int:
        pres = self.prerequisites(skill_id)
        return 0 if not pres else 1 + max(self.depth(p) for p in pres)

    def to_dict(self) -> dict:
        return {
            "subject": self.subject,
            "skills": [
                {
                    "id": s.id,
                    "name": s.name,
                    "domain": s.domain,
                    "description": s.description,
                    "prerequisites": list(s.prerequisites),
                }
                for s in self.skills.values()
            ],
        }

    def to_mermaid(self) -> str:
        lines = ["graph LR"]
        for skill in self.skills.values():
            for pre in skill.prerequisites:
                lines.append(f"    {pre} --> {skill.id}")
        return "\n".join(lines)
