import numpy as np
import pytest

from socratic import bkt
from socratic.skills import Skill, SkillGraph, SkillGraphError


def test_skill_graph_is_valid_dag(graph, bank):
    assert len(graph) == 20
    order = graph.topological_order
    pos = {s: i for i, s in enumerate(order)}
    for s in graph.ids:
        for p in graph.prerequisites(s):
            assert pos[p] < pos[s]
    # every skill has exactly 4 bank items and the bank has 80
    assert len(bank) == 80
    assert all(len(bank.for_skill(s)) == 4 for s in graph.ids)


def test_cycle_and_unknown_prereq_rejected():
    with pytest.raises(SkillGraphError, match="cycle"):
        SkillGraph([Skill("a", "A", "x", "", ("b",)), Skill("b", "B", "x", "", ("a",))])
    with pytest.raises(SkillGraphError, match="unknown"):
        SkillGraph([Skill("a", "A", "x", "", ("missing",))])


def test_bkt_update_direction():
    p = bkt.BKTParams(0.3, 0.1, 0.1, 0.2)
    assert bkt.update(0.3, True, p) > 0.3
    assert bkt.posterior(0.3, False, p) < 0.3
    assert 0.2 <= bkt.predict_correct(0.0, p) <= bkt.predict_correct(1.0, p) <= 0.9 + 1e-9


@pytest.mark.parametrize("method", ["em", "grid+em"])
def test_bkt_parameter_recovery(method):
    rng = np.random.default_rng(3)
    true = bkt.BKTParams(p_init=0.25, p_learn=0.2, p_slip=0.08, p_guess=0.22)
    seqs = [bkt.sample_sequence(true, int(rng.integers(6, 15)), rng) for _ in range(300)]
    fitted = bkt.fit(seqs, method)
    for name in ("p_init", "p_learn", "p_slip", "p_guess"):
        assert abs(getattr(fitted, name) - getattr(true, name)) < 0.06, (name, fitted)
    assert bkt.log_likelihood(seqs, fitted) >= bkt.log_likelihood(seqs, true) - 1.0
