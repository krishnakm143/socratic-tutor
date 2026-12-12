"""Prerequisite-aware evidence propagation over the skill DAG.

Plain BKT treats every skill as independent, so answering ``alg_systems`` correctly
says nothing about ``alg_linear_functions`` even though you cannot solve a system of
equations without it. This module spreads the evidence from one observation to the
rest of the graph with Jeffrey's rule (probability kinematics) on a soft
prerequisite link between each pair (ancestor ``a``, skill ``s``):

    P(K_a | K_s) = r + (1 - r) * P(K_a),   r = rho ** d,   d = shortest path from a to s

i.e. with probability ``r`` the prerequisite is genuinely required (so knowing s
implies knowing a), otherwise a is independent of s. ``rho`` is the link strength
for a direct prerequisite. The mixture keeps P(K_a | K_s) >= P(K_a): knowing a
skill can never make its prerequisites *less* likely (a plain ``rho ** d`` does
exactly that once P(K_a) > rho, and in simulation it knocked mastered
prerequisites back under the threshold). Together with the two current marginals it fixes a 2x2 joint
distribution, and an observation that moves P(K_x) from ``before`` to ``after``
updates a linked skill y by

    P(K_y)' = P(K_y | K_x) * after + P(K_y | ~K_x) * (1 - after)

with the conditionals read off that joint (held fixed, i.e. Jeffrey's rigidity
assumption). Only the *observation* part of the BKT step is propagated, not the
learning transition: practising ``s`` is evidence about ``a`` but does not teach it.

Two directions x two signs, switchable for ablation (``python -m socratic.evaluate``
section 5 measures each one):

* up, positive   - a correct answer on s raises its prerequisites (success on a hard
  skill implies the basics; the roadmap example).
* up, negative   - a wrong answer on s lowers its prerequisites.
* down, negative - a wrong answer on a prerequisite lowers the skills built on it.
* down, positive - a correct answer on a prerequisite raises the skills built on it.

The default (``mode="both"``) is up (both signs) + down-negative: the inferences that
follow from "a prerequisite is *necessary*". Two variants lose in simulation:
up-positive *without* up-negative is a ratchet (lucky guesses on a hard skill keep
pushing its prerequisites up and nothing pushes them down, so false "mastered"
labels pile up), and down-positive treats a prerequisite as *sufficient* evidence
for what is built on it, which also inflates mastery.

Each skill is updated once per observation, from the observed skill only, so
evidence never echoes back and forth.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from .skills import SkillGraph

_EPS = 1e-9


def _clip(p: float) -> float:
    return min(max(p, 0.0), 1.0)


def jeffrey_update(p_x_before: float, p_x_after: float, p_y: float, p_y_given_x: float) -> float:
    """New P(K_y) after P(K_x) moves from `p_x_before` to `p_x_after`, keeping P(K_y | K_x) and
    P(K_y | ~K_x) fixed. `p_y_given_x` is the link conditional; it is clipped so the implied joint is a
    valid distribution for the current marginals."""
    px = min(max(p_x_before, _EPS), 1 - _EPS)
    # joint P(x, y) must satisfy max(0, px + py - 1) <= P(x, y) <= min(px, py)
    joint = min(max(p_y_given_x * px, max(0.0, px + p_y - 1)), min(px, p_y))
    y_given_x = joint / px
    y_given_not_x = (p_y - joint) / (1 - px)
    return _clip(y_given_x * p_x_after + y_given_not_x * (1 - p_x_after))


def _distances(start: str, neighbours) -> dict[str, int]:
    dist: dict[str, int] = {}
    queue = deque([(start, 0)])
    while queue:
        node, d = queue.popleft()
        for nxt in neighbours(node):
            if nxt not in dist and nxt != start:
                dist[nxt] = d + 1
                queue.append((nxt, d + 1))
    return dist


@dataclass(frozen=True)
class EvidencePropagator:
    """Spread the evidence of one answer to linked skills. Stateless; cheap enough for every answer
    (one BFS per direction over a 20-node graph)."""

    graph: SkillGraph
    strength: float = 0.9  # rho: P(know direct prerequisite | know skill)
    up_positive: bool = True
    up_negative: bool = True
    down_negative: bool = True
    down_positive: bool = False
    max_distance: int = 3
    min_change: float = 1e-4

    def __post_init__(self) -> None:
        if not 0.0 < self.strength <= 1.0:
            raise ValueError("strength must be in (0, 1]")
        if self.max_distance < 1:
            raise ValueError("max_distance must be >= 1")
        g = self.graph
        # precomputed once: shortest distances to ancestors / descendants within max_distance
        object.__setattr__(self, "_up", {
            s: {a: d for a, d in _distances(s, g.prerequisites).items() if d <= self.max_distance} for s in g.ids})
        object.__setattr__(self, "_down", {
            s: {c: d for c, d in _distances(s, lambda x: g.dependents[x]).items() if d <= self.max_distance}
            for s in g.ids})

    def propagate(self, mastery: dict[str, float], skill: str, p_before: float, p_posterior: float) -> dict[str, float]:
        """Return {linked_skill: new_p} for skills whose belief changes by at least `min_change`.

        `p_before` is P(K_skill) before the answer and `p_posterior` the BKT posterior after
        conditioning on it (before the learning transition): see :func:`socratic.bkt.posterior`.
        """
        changes: dict[str, float] = {}
        if abs(p_posterior - p_before) < _EPS:
            return changes
        negative = p_posterior < p_before
        if (self.up_negative if negative else self.up_positive):
            for anc, d in self._up[skill].items():
                # a is a prerequisite of s: P(K_a | K_s) = r + (1 - r) P(K_a)
                r = self.strength ** d
                new = jeffrey_update(p_before, p_posterior, mastery[anc], r + (1 - r) * mastery[anc])
                if abs(new - mastery[anc]) >= self.min_change:
                    changes[anc] = new
        if (self.down_negative if negative else self.down_positive):
            for dep, d in self._down[skill].items():
                # skill is a prerequisite of dep: P(K_skill | K_dep) = r + (1 - r) P(K_skill) fixes the
                # joint, and Bayes gives P(K_dep | K_skill) = P(K_skill | K_dep) P(K_dep) / P(K_skill).
                p_dep = mastery[dep]
                r = self.strength ** d
                link = (r + (1 - r) * p_before) * p_dep / max(p_before, _EPS)
                new = jeffrey_update(p_before, p_posterior, p_dep, min(link, 1.0))
                if abs(new - p_dep) >= self.min_change:
                    changes[dep] = new
        return changes


def make_propagator(graph: SkillGraph, mode: str | None, strength: float = 0.9) -> EvidencePropagator | None:
    """`mode`: "off" / None; "up" (answers on a skill move its prerequisites, both signs); "down" (wrong
    answers lower dependents); "both" = up + down (default); "full" = also let correct answers raise
    dependents."""
    if mode in (None, "", "off", "none"):
        return None
    modes = {
        "up": dict(down_negative=False),
        "down": dict(up_positive=False, up_negative=False),
        "both": dict(),
        "full": dict(down_positive=True),
    }
    if mode not in modes:
        raise ValueError(f"unknown propagation mode {mode!r}; choose from off, {', '.join(modes)}")
    return EvidencePropagator(graph, strength=strength, **modes[mode])
