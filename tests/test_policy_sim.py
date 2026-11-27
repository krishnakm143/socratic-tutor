from socratic.policy import AdaptivePolicy, LinearPolicy, RandomPolicy, make_policy
from socratic.simulate import SimulatedLearner, ground_truth_params, run_episode


def test_adaptive_respects_prerequisites(graph, params):
    policy = AdaptivePolicy(graph, params)
    mastery = {s: 0.1 for s in graph.ids}
    for _ in range(5):
        skill = policy.select(mastery, [])
        assert all(mastery[p] >= 0.95 for p in graph.prerequisites(skill))
        mastery[skill] = 0.99
    assert policy.select({s: 0.99 for s in graph.ids}, []) is None


def test_adaptive_probes_prerequisite_when_wheel_spinning(graph, params):
    policy = AdaptivePolicy(graph, params)
    mastery = {s: 0.99 for s in graph.ids}
    mastery["alg_fractions"] = 0.2
    history = [("alg_fractions", False)] * 6
    probe = policy.select(mastery, history)
    assert probe in graph.prerequisites("alg_fractions")


def test_linear_and_random_baselines(graph):
    mastery = {s: 0.1 for s in graph.ids}
    lin = LinearPolicy(graph, block=3)
    first = graph.topological_order[0]
    assert lin.select(mastery, [(first, True)] * 2) == first
    assert lin.select(mastery, [(first, True)] * 3) == graph.topological_order[1]
    rnd = RandomPolicy(graph, seed=1)
    mastery[first] = 0.99
    assert all(rnd.select(mastery, []) != first for _ in range(50))


def test_adaptive_beats_random_in_simulation(graph, params):
    truth = ground_truth_params(graph)
    totals = {}
    for name in ("adaptive", "random"):
        qs = []
        for i in range(25):
            ep = run_episode(make_policy(name, graph, params, seed=i), SimulatedLearner(graph, truth, seed=i),
                             params, budget=1000)
            qs.append(ep.questions_to_mastery or 1000)
        totals[name] = sum(qs) / len(qs)
    assert totals["adaptive"] < totals["random"]
