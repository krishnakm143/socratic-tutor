"""Next-skill selection policies.

All policies share one interface: given the learner's current mastery estimates
(BKT posteriors) and their attempt history, return the skill to practise next, or
``None`` when every skill is estimated as mastered. Policies are stateless so the
same objects serve the live API (history loaded from SQLite) and the simulator.

* ``AdaptivePolicy``  - zone of proximal development over the prerequisite DAG
* ``MasteryLinearPolicy`` - fixed topological order, advance on mastery (classic mastery learning)
* ``LinearPolicy`` - fixed topological order, fixed block of questions per skill
* ``RandomPolicy`` - uniform over skills not yet mastered
"""
from __future__ import annotations

import random
from collections.abc import Sequence
from typing import Protocol

from .bkt import BKTParams, predict_correct
from .skills import SkillGraph

MASTERY_THRESHOLD = 0.95
History = Sequence[tuple[str, bool]]  # (skill_id, correct) in chronological order


class Policy(Protocol):
    name: str

    def select(self, mastery: dict[str, float], history: History) -> str | None: ...


def _unmastered(graph: SkillGraph, mastery: dict[str, float], threshold: float) -> list[str]:
    return [s for s in graph.topological_order if mastery.get(s, 0.0) < threshold]


class AdaptivePolicy:
    """Zone-of-proximal-development selection on the skill DAG.

    1. Frontier: skills not yet mastered whose prerequisites are all mastered.
    2. Wheel-spinning guard: if the learner has had ``stuck_after`` attempts on a
       frontier skill since any of its prerequisites was last checked and still
       sits below ``stuck_mastery``, re-probe the weakest prerequisite. If that
       prerequisite was a false positive, the probe drops its estimate and the
       DAG gate closes until it is repaired.
    3. Score frontier skills by closeness of predicted success to a target
       difficulty (desirable difficulty, ~70% success) plus a bonus for skills
       that unlock many downstream skills.
    """

    name = "adaptive"

    def __init__(
        self,
        graph: SkillGraph,
        params: dict[str, BKTParams],
        threshold: float = MASTERY_THRESHOLD,
        target_success: float = 0.7,
        unlock_weight: float = 0.15,
        stuck_after: int = 6,
        stuck_mastery: float = 0.5,
    ):
        self.graph = graph
        self.params = params
        self.threshold = threshold
        self.target_success = target_success
        self.unlock_weight = unlock_weight
        self.stuck_after = stuck_after
        self.stuck_mastery = stuck_mastery
        n = max(len(graph) - 1, 1)
        self._unlock = {s: len(graph.descendants(s)) / n for s in graph.ids}

    def frontier(self, mastery: dict[str, float]) -> list[str]:
        return [
            s
            for s in _unmastered(self.graph, mastery, self.threshold)
            if all(mastery.get(p, 0.0) >= self.threshold for p in self.graph.prerequisites(s))
        ]

    def _attempts_since_prereq_check(self, skill: str, history: History) -> int:
        prereqs = set(self.graph.prerequisites(skill))
        count = 0
        for s, _ in reversed(history):
            if s in prereqs:
                break
            if s == skill:
                count += 1
        return count

    def select(self, mastery: dict[str, float], history: History) -> str | None:
        frontier = self.frontier(mastery)
        if not frontier:
            remaining = _unmastered(self.graph, mastery, self.threshold)
            return remaining[0] if remaining else None

        for skill in frontier:
            prereqs = self.graph.prerequisites(skill)
            if (
                prereqs
                and mastery.get(skill, 0.0) < self.stuck_mastery
                and self._attempts_since_prereq_check(skill, history) >= self.stuck_after
            ):
                return min(prereqs, key=lambda p: mastery.get(p, 0.0))

        def score(skill: str) -> float:
            p_correct = predict_correct(mastery.get(skill, 0.0), self.params[skill])
            return -abs(p_correct - self.target_success) + self.unlock_weight * self._unlock[skill]

        return max(frontier, key=score)


class MasteryLinearPolicy:
    name = "mastery_linear"

    def __init__(self, graph: SkillGraph, threshold: float = MASTERY_THRESHOLD):
        self.graph = graph
        self.threshold = threshold

    def select(self, mastery: dict[str, float], history: History) -> str | None:
        remaining = _unmastered(self.graph, mastery, self.threshold)
        return remaining[0] if remaining else None


class LinearPolicy:
    """Non-adaptive textbook sequence: `block` questions per skill in topological order.

    Uses mastery only to skip skills on later passes through the syllabus.
    """

    name = "linear"

    def __init__(self, graph: SkillGraph, block: int = 5, threshold: float = MASTERY_THRESHOLD):
        self.graph = graph
        self.block = block
        self.threshold = threshold

    def select(self, mastery: dict[str, float], history: History) -> str | None:
        remaining = _unmastered(self.graph, mastery, self.threshold)
        if not remaining:
            return None
        if history:
            last = history[-1][0]
            run = 0
            for s, _ in reversed(history):
                if s != last:
                    break
                run += 1
            if run < self.block and last in remaining:
                return last
            order = self.graph.topological_order
            start = order.index(last) + 1
            for s in order[start:] + order[:start]:
                if s in remaining:
                    return s
        return remaining[0]


class RandomPolicy:
    name = "random"

    def __init__(self, graph: SkillGraph, threshold: float = MASTERY_THRESHOLD, seed: int | None = None):
        self.graph = graph
        self.threshold = threshold
        self.rng = random.Random(seed)

    def select(self, mastery: dict[str, float], history: History) -> str | None:
        remaining = _unmastered(self.graph, mastery, self.threshold)
        return self.rng.choice(remaining) if remaining else None


def make_policy(name: str, graph: SkillGraph, params: dict[str, BKTParams], seed: int | None = None) -> Policy:
    if name == "adaptive":
        return AdaptivePolicy(graph, params)
    if name == "mastery_linear":
        return MasteryLinearPolicy(graph)
    if name == "linear":
        return LinearPolicy(graph)
    if name == "random":
        return RandomPolicy(graph, seed=seed)
    raise ValueError(f"unknown policy {name!r}")


POLICY_NAMES = ("adaptive", "mastery_linear", "linear", "random")
