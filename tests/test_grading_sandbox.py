from socratic.grading import Grader, extract_number
from socratic.sandbox import run_code


def test_reference_answers_grade_correct_for_all_items(bank):
    grader = Grader()
    failures = [it.id for it in bank.items.values() if not grader.grade(it, it.answer).correct]
    assert failures == []


def test_numeric_and_exact_normalisation(bank):
    g = Grader()
    assert g.grade(bank.get("one-1"), "x = 8").correct
    assert g.grade(bank.get("frac-1"), "0.75").correct
    assert g.grade(bank.get("frac-3"), "5/6").correct
    assert not g.grade(bank.get("frac-3"), "1/2").correct
    assert g.grade(bank.get("list-3"), "[6,7]").correct
    assert g.grade(bank.get("expr-4"), "2*n - 5").correct
    assert extract_number("I think it's -15") == -15


def test_code_grading_partial_credit(bank):
    item = bank.get("ari-4")
    res = Grader().grade(item, "def is_even(n):\n    return n > 0")
    assert not res.correct and 0 < res.score < 1 and "tests passed" in res.feedback


def test_sandbox_blocks_dangerous_code_and_times_out():
    assert "rejected" in run_code("import os\nos.system('ls')").error
    assert "rejected" in run_code("open('/etc/passwd').read()").error
    assert "rejected" in run_code("().__class__.__bases__").error
    assert "rejected" in run_code("getattr(1, 'real')").error
    slow = run_code("while True:\n    pass", timeout=1.0)
    assert not slow.ok and slow.timed_out
    ok = run_code("def f(x):\n    return x + 1\nprint(f(2))", ["f(1) == 2"])
    assert ok.ok and ok.passed == 1 and ok.stdout.strip() == "3"


def test_rubric_fallback_keywords(bank):
    item = bank.get("comp-4")
    g = Grader()
    good = g.grade(item, "When you build a new list by filtering or transforming items, it is concise and readable.")
    bad = g.grade(item, "Always use loops.")
    assert good.correct and good.method == "rubric-heuristic"
    assert not bad.correct and bad.details["missing_concepts"]
