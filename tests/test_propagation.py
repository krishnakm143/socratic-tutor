"""Prerequisite-aware evidence propagation (roadmap item): unit, property and integration tests."""
import numpy as np
import pytest

from socratic import bkt
from socratic.policy import MASTERY_THRESHOLD, make_policy
from socratic.propagation import EvidencePropagator, jeffrey_update, make_propagator
from socratic.simulate import SimulatedLearner, ground_truth_params, run_episode


def _observe(prop, mastery, skill, correct, params):
    before = mastery[skill]
    post = bkt.posterior(before, correct, params[skill])
    return prop.propagate(mastery, skill, before, post)


def test_jeffrey_update_is_identity_without_new_evidence():
    for py in (0.0, 0.2, 0.7, 1.0):
        assert jeffrey_update(0.4, 0.4, py, 0.9) == pytest.approx(py, abs=1e-12)


def test_jeffrey_update_stays_a_probability_for_any_input():
    rng = np.random.default_rng(0)
    for px0, px1, py, link in rng.random((2000, 4)):
        assert 0.0 <= jeffrey_update(px0, px1, py, link) <= 1.0
    assert 0.0 <= jeffrey_update(0.0, 1.0, 0.5, 1.0) <= 1.0  # degenerate prior
    assert 0.0 <= jeffrey_update(1.0, 0.0, 0.5, 0.0) <= 1.0


def test_success_on_systems_raises_linear_functions(graph, params):
    """The roadmap example: mastering alg_systems should raise belief in alg_linear_functions."""
    prop = EvidencePropagator(graph)
    mastery = {s: 0.4 for s in graph.ids}
    changes = _observe(prop, mastery, "alg_systems", True, params)
    assert changes["alg_linear_functions"] > 0.4
    # weaker the further away (linear_functions -> two_step_equations is one more hop)
    assert changes["alg_linear_functions"] - 0.4 > changes["alg_two_step_equations"] - 0.4 > 0
    assert not any(s.startswith("py_") for s in changes)  # unrelated branch untouched


def test_failure_lowers_prerequisites_and_dependents(graph, params):
    prop = EvidencePropagator(graph)
    mastery = {s: 0.6 for s in graph.ids}
    up = _observe(prop, mastery, "alg_linear_functions", False, params)
    assert up["alg_fractions"] < 0.6 and up["alg_two_step_equations"] < 0.6
    down = _observe(prop, mastery, "alg_expressions", False, params)
    assert down["alg_distributive"] < 0.6 and down["alg_two_step_equations"] < 0.6
    assert "alg_systems" not in down  # 4 hops away: beyond max_distance=3


def test_success_on_prerequisite_does_not_inflate_dependents_by_default(graph, params):
    mastery = {s: 0.3 for s in graph.ids}
    changes = _observe(EvidencePropagator(graph), mastery, "alg_expressions", True, params)
    assert not set(changes) & graph.descendants("alg_expressions")
    full = _observe(make_propagator(graph, "full"), mastery, "alg_expressions", True, params)
    assert full["alg_distributive"] > 0.3  # the "full" ablation does propagate it


def test_correct_answer_never_lowers_a_mastered_prerequisite(graph, params):
    # regression: a plain P(K_a | K_s) = rho link pulled 0.97 prerequisites under the 0.95 threshold
    prop = EvidencePropagator(graph)
    mastery = {s: 0.97 for s in graph.ids}
    mastery["alg_systems"] = 0.3
    for _ in range(5):
        changes = _observe(prop, mastery, "alg_systems", True, params)
        assert all(changes[a] >= mastery[a] for a in changes if a in graph.ancestors("alg_systems"))
        mastery.update(changes)
        mastery["alg_systems"] = bkt.update(mastery["alg_systems"], True, params["alg_systems"])
    assert all(mastery[a] >= MASTERY_THRESHOLD for a in graph.ancestors("alg_systems"))


def test_propagation_keeps_every_belief_in_range(graph, params):
    rng = np.random.default_rng(1)
    prop = make_propagator(graph, "full")
    for _ in range(300):
        mastery = {s: float(p) for s, p in zip(graph.ids, rng.random(len(graph)), strict=True)}
        skill = graph.ids[int(rng.integers(len(graph)))]
        for v in _observe(prop, mastery, skill, bool(rng.integers(2)), params).values():
            assert 0.0 <= v <= 1.0


def test_no_change_without_evidence_and_bad_config(graph):
    prop = EvidencePropagator(graph)
    assert prop.propagate({s: 0.5 for s in graph.ids}, "alg_systems", 0.5, 0.5) == {}
    assert make_propagator(graph, "off") is None and make_propagator(graph, None) is None
    with pytest.raises(ValueError):
        make_propagator(graph, "sideways")
    with pytest.raises(ValueError):
        EvidencePropagator(graph, strength=0)
    with pytest.raises(ValueError):
        EvidencePropagator(graph, max_distance=0)


def test_propagation_improves_belief_calibration_in_simulation(graph, params):
    truth = ground_truth_params(graph)
    brier = {}
    for mode in ("off", "both"):
        prop = make_propagator(graph, mode)
        scores = []
        for i in range(30):
            ep = run_episode(make_policy("adaptive", graph, params), SimulatedLearner(graph, truth, seed=10_000 + i),
                             params, budget=400, propagator=prop)
            scores.append(ep.brier_at[100])
        brier[mode] = float(np.mean(scores))
    assert brier["both"] < 0.6 * brier["off"]


def test_live_tutor_propagates_without_counting_attempts(tutor):
    sid = tutor.start_session("prop-1", max_questions=3)
    item = tutor.app.get_state(tutor._config(sid)).values["item"]
    r = tutor.answer(sid, "definitely wrong 99999")
    assert r["counted_for_bkt"] and r["propagated"]
    linked = tutor.graph.ancestors(item["skill"]) | tutor.graph.descendants(item["skill"])
    assert set(r["propagated"]) <= linked
    stored = tutor.store.get_mastery("prop-1")
    for skill, change in r["propagated"].items():
        assert change["after"] < change["before"]
        assert stored[skill]["attempts"] == 0 and stored[skill]["p_mastery"] == pytest.approx(change["after"], abs=1e-4)
    assert stored[item["skill"]]["attempts"] == 1
