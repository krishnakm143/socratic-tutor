"""Synthetic learners: ground-truth BKT parameters, log generation and policy simulation.

Everything is seeded so `python -m socratic.simulate` regenerates byte-identical
data files:

* ``data/ground_truth_params.json`` - the hidden per-skill BKT parameters
* ``data/learner_logs.csv``          - practice logs sampled from those parameters
* ``data/bkt_params.json``           - parameters *fitted* from the logs (used by the tutor)

The policy simulator goes beyond plain BKT: a simulated learner can only learn a
skill efficiently once its prerequisites are truly known (``prereq_penalty``),
and learners differ in ability. That is exactly the structure a DAG-aware policy
should exploit and a random / fixed curriculum cannot.
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import bkt
from .config import Settings, load_graph
from .policy import MASTERY_THRESHOLD, Policy
from .propagation import EvidencePropagator
from .skills import SkillGraph

DEFAULT_SEED = 7


def ground_truth_params(graph: SkillGraph, seed: int = DEFAULT_SEED) -> dict[str, bkt.BKTParams]:
    """Deterministic 'true' parameters; deeper skills are less often pre-known and slower to learn."""
    rng = np.random.default_rng(seed)
    out = {}
    for skill in graph.topological_order:
        depth = graph.depth(skill)
        out[skill] = bkt.BKTParams(
            p_init=round(float(np.clip(rng.uniform(0.25, 0.55) - 0.05 * depth, 0.05, 0.9)), 3),
            p_learn=round(float(np.clip(rng.uniform(0.12, 0.32) - 0.015 * depth, 0.05, 0.5)), 3),
            p_slip=round(float(rng.uniform(0.05, 0.18)), 3),
            p_guess=round(float(rng.uniform(0.08, 0.3)), 3),
        )
    return out


def generate_logs(
    graph: SkillGraph,
    truth: dict[str, bkt.BKTParams],
    n_learners: int = 200,
    min_len: int = 5,
    max_len: int = 14,
    seed: int = DEFAULT_SEED,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed + 1)
    rows = []
    for learner in range(n_learners):
        lid = f"L{learner:04d}"
        for skill in graph.ids:
            length = int(rng.integers(min_len, max_len + 1))
            for step, obs in enumerate(bkt.sample_sequence(truth[skill], length, rng)):
                rows.append((lid, skill, step, obs))
    return pd.DataFrame(rows, columns=["learner_id", "skill_id", "opportunity", "correct"])


def sequences_by_skill(logs: pd.DataFrame) -> dict[str, list[list[int]]]:
    out: dict[str, list[list[int]]] = {}
    ordered = logs.sort_values(["skill_id", "learner_id", "opportunity"])
    for (skill, _), grp in ordered.groupby(["skill_id", "learner_id"], sort=False):
        out.setdefault(skill, []).append(grp["correct"].astype(int).tolist())
    return out


def fit_all(logs: pd.DataFrame, method: str = "grid+em") -> dict[str, bkt.BKTParams]:
    return {skill: bkt.fit(seqs, method) for skill, seqs in sequences_by_skill(logs).items()}


# -------------------------------------------------------------- policy simulation
def _sigmoid(x: float) -> float:
    return 1 / (1 + math.exp(-x))


def _logit(p: float) -> float:
    return math.log(p / (1 - p))


class SimulatedLearner:
    def __init__(self, graph: SkillGraph, truth: dict[str, bkt.BKTParams], seed: int,
                 prereq_penalty: float = 0.1, ability_sd: float = 0.5):
        rng = np.random.default_rng(seed)
        self.graph = graph
        self.truth = truth
        self.prereq_penalty = prereq_penalty
        self.ability = float(rng.normal(0, ability_sd))
        self.known: dict[str, bool] = {}
        for s in graph.topological_order:  # prior knowledge respects the DAG
            ready = all(self.known[p] for p in graph.prerequisites(s))
            self.known[s] = ready and bool(rng.random() < truth[s].p_init)
        self.learn_rate = {s: _sigmoid(_logit(truth[s].p_learn) + self.ability) for s in graph.ids}
        self.rng = np.random.default_rng(seed + 10_000)  # separate stream for answers

    def all_known(self) -> bool:
        return all(self.known.values())

    def n_known(self) -> int:
        return sum(self.known.values())

    def practice(self, skill: str) -> bool:
        p = self.truth[skill]
        correct = bool(self.rng.random() < ((1 - p.p_slip) if self.known[skill] else p.p_guess))
        if not self.known[skill]:
            rate = self.learn_rate[skill]
            if not all(self.known[q] for q in self.graph.prerequisites(skill)):
                rate *= self.prereq_penalty
            if self.rng.random() < rate:
                self.known[skill] = True
        return correct


@dataclass
class Episode:
    questions_to_mastery: int | None
    known_at: dict[int, int] = field(default_factory=dict)
    predictions: list[float] = field(default_factory=list)
    outcomes: list[int] = field(default_factory=list)
    declared_done_at: int | None = None
    true_mastery_at_declared: float | None = None
    brier_at: dict[int, float] = field(default_factory=dict)  # mean (P(mastery) - truly known)^2 over skills
    false_mastery_at: dict[int, int] = field(default_factory=dict)  # skills believed mastered but not known


def _belief_quality(mastery: dict[str, float], learner: SimulatedLearner) -> tuple[float, int]:
    brier = sum((p - learner.known[s]) ** 2 for s, p in mastery.items()) / len(mastery)
    false_mastery = sum(p >= MASTERY_THRESHOLD and not learner.known[s] for s, p in mastery.items())
    return brier, false_mastery


def run_episode(policy: Policy, learner: SimulatedLearner, params: dict[str, bkt.BKTParams],
                budget: int = 1000, checkpoints: tuple[int, ...] = (50, 100, 200),
                propagator: EvidencePropagator | None = None) -> Episode:
    graph = learner.graph
    mastery = {s: params[s].p_init for s in graph.ids}
    history: list[tuple[str, bool]] = []
    ep = Episode(questions_to_mastery=0 if learner.all_known() else None)
    for step in range(1, budget + 1):
        if ep.questions_to_mastery is not None:
            break
        skill = policy.select(mastery, history[-60:])
        if skill is None:
            # Policy believes everything is mastered; record and keep reviewing the weakest skill.
            if ep.declared_done_at is None:
                ep.declared_done_at = step - 1
                ep.true_mastery_at_declared = learner.n_known() / len(graph)
            skill = min(mastery, key=mastery.get)
        ep.predictions.append(bkt.predict_correct(mastery[skill], params[skill]))
        correct = learner.practice(skill)
        ep.outcomes.append(int(correct))
        p_before = mastery[skill]
        post = bkt.posterior(p_before, correct, params[skill])
        mastery[skill] = post + (1 - post) * params[skill].p_learn  # == bkt.update
        if propagator is not None:
            mastery.update(propagator.propagate(mastery, skill, p_before, post))
        history.append((skill, correct))
        if step in checkpoints:
            ep.known_at[step] = learner.n_known()
            ep.brier_at[step], ep.false_mastery_at[step] = _belief_quality(mastery, learner)
        if learner.all_known():
            ep.questions_to_mastery = step
    for c in checkpoints:
        ep.known_at.setdefault(c, learner.n_known())
        if c not in ep.brier_at:  # finished early: beliefs frozen at the end of the episode
            ep.brier_at[c], ep.false_mastery_at[c] = _belief_quality(mastery, learner)
    return ep


def mastered_fraction(mastery: dict[str, float]) -> float:
    return sum(p >= MASTERY_THRESHOLD for p in mastery.values()) / max(len(mastery), 1)


# --------------------------------------------------------------------------- CLI
def build_data(settings: Settings, n_learners: int = 200, seed: int = DEFAULT_SEED) -> dict:
    graph = load_graph(settings)
    truth = ground_truth_params(graph, seed)
    logs = generate_logs(graph, truth, n_learners=n_learners, seed=seed)
    data_dir = Path(settings.data_dir)
    (data_dir / "ground_truth_params.json").write_text(
        json.dumps({"seed": seed, "skills": {k: v.as_dict() for k, v in truth.items()}}, indent=2) + "\n"
    )
    logs.to_csv(data_dir / "learner_logs.csv", index=False)
    fitted = fit_all(logs)
    (data_dir / "bkt_params.json").write_text(
        json.dumps({"method": "grid+em", "source": "learner_logs.csv",
                    "skills": {k: fitted[k].as_dict() for k in graph.ids}}, indent=2) + "\n"
    )
    return {"rows": len(logs), "learners": n_learners, "skills": len(graph)}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Regenerate synthetic learner data and fitted BKT params")
    ap.add_argument("--learners", type=int, default=200)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = ap.parse_args(argv)
    print(build_data(Settings(), args.learners, args.seed))


if __name__ == "__main__":
    main()
