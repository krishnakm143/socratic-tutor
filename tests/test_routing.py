"""Routing of the LangGraph tutoring loop: pure edge functions and end-to-end transitions."""
from socratic.tutor import goal_reached, route_after_select, route_after_update


def test_route_after_select():
    assert route_after_select({"current_skill": "py_lists"}) == "generate_question"
    assert route_after_select({"current_skill": None}) == "summary"


def test_route_after_update_wrong_goes_to_hint_until_ladder_exhausted():
    base = {"mastery": {"a": 0.2}, "questions_answered": 1, "max_questions": 10}
    wrong = {**base, "last_grade": {"correct": False}}
    assert route_after_update({**wrong, "hint_level": 0}) == "hint"
    assert route_after_update({**wrong, "hint_level": 2}) == "hint"
    assert route_after_update({**wrong, "hint_level": 3}) == "select_skill"


def test_route_after_update_right_and_goal():
    right = {"last_grade": {"correct": True}, "hint_level": 0, "max_questions": 10}
    assert route_after_update({**right, "mastery": {"a": 0.5}, "questions_answered": 3}) == "select_skill"
    assert route_after_update({**right, "mastery": {"a": 0.5}, "questions_answered": 10}) == "summary"
    assert route_after_update({**right, "mastery": {"a": 0.99}, "questions_answered": 1}) == "summary"
    assert goal_reached({"mastery": {"a": 0.96, "b": 0.97}})


def test_graph_wrong_answer_loops_through_hint_to_await(tutor):
    sid = tutor.start_session("routing-1", max_questions=5)
    q = tutor.current(sid)["question"]
    r = tutor.answer(sid, "definitely wrong 99999")
    assert not r["correct"] and r["next_action"] == "retry"
    assert r["hint"]["level"] == 1 and r["question"]["item_id"] == q["item_id"]
    r2 = tutor.answer(sid, "still wrong 99999")
    assert r2["hint"]["level"] == 2 and not r2["counted_for_bkt"]  # only first attempts update BKT
    r3 = tutor.answer(sid, "still wrong 99999")
    assert r3["hint"]["level"] == 3 and r3["hint"]["reveals_answer"]
    r4 = tutor.answer(sid, "wrong again 99999")
    assert r4["next_action"] == "next_question" and r4["revealed"]["answer"]


def test_graph_right_answer_moves_on_and_budget_ends_in_summary(tutor):
    sid = tutor.start_session("routing-2", max_questions=2)
    for _ in range(2):
        state = tutor.current(sid)
        item = tutor.app.get_state(tutor._config(sid)).values["item"]
        r = tutor.answer(sid, item["answer"])
        assert r["correct"] and r["mastery_after"] > r["mastery_before"]
    assert r["next_action"] == "summary"
    final = tutor.current(sid)
    assert final["done"] and final["summary"]["questions_answered"] == 2
    assert state["question"]["item_id"]
