from socratic.guardrail import check_hint
from socratic.hints import HintLadder
from socratic.questions import QuestionGenerator


def test_all_authored_hints_pass_guardrail(bank):
    for item in bank.items.values():
        assert len(item.hints) == 2, item.id
        for level, hint in enumerate(item.hints, start=1):
            assert check_hint(hint, item, level).allowed, (item.id, hint)


def test_guardrail_blocks_leaks_by_type(bank):
    assert not check_hint("Is it 0.75?", bank.get("frac-1"), 1).allowed  # value-equal to 3/4
    assert not check_hint("The answer is twelve", bank.get("dist-1"), 2).allowed
    assert not check_hint("Maybe the output is rotut", bank.get("str-3"), 1).allowed
    assert not check_hint("Write return n % 2 == 0", bank.get("ari-4"), 2).allowed
    assert check_hint("anything", bank.get("frac-1"), 3).allowed  # bottom-out level may reveal


def test_leaky_llm_hint_is_replaced_with_bank_hint(bank, fake_llm):
    item = bank.get("ooo-1")
    ladder = HintLadder(fake_llm({"hint": "Close! It's 11 because multiplication goes first."}))
    h = ladder.hint(item, 1, learner_answer="14")
    assert h.source == "bank" and "11" not in h.text and h.guardrail_blocked
    assert ladder.hint(item, 3).reveals_answer


def test_llm_question_answer_key_comes_from_execution(bank, graph, fake_llm):
    llm = fake_llm({
        "prompt": "What does this print?\nprint(3 * 'ab')",
        "answer_type": "exact",
        "answer": "WRONG-CLAIMED-ANSWER",
        "code_to_run": "print(3 * 'ab')",
        "hint_1": "What does multiplying a string by an integer do?",
        "hint_2": "How many copies of the string end up joined together?",
        "explanation": "String repetition.",
    })
    gen = QuestionGenerator(bank, graph, llm)
    item = gen.generate("py_strings", 2)
    assert item.source == "llm" and item.answer == "ababab"


def test_generator_falls_back_to_bank_when_llm_fails(bank, graph, fake_llm):
    gen = QuestionGenerator(bank, graph, fake_llm(None))
    item = gen.generate("alg_fractions", 3)
    assert item.source == "bank" and item.skill == "alg_fractions" and item.difficulty == 3
