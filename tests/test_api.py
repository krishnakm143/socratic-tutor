import pytest
from fastapi.testclient import TestClient

from socratic.api import create_app


@pytest.fixture()
def client(tutor):
    return TestClient(create_app(tutor))


def test_health_skills_and_graph(client):
    h = client.get("/health").json()
    assert h["status"] == "ok" and h["skills"] == 20 and h["items"] == 80
    assert h["llm_mode"] == "offline-heuristic"
    mermaid = client.get("/graph").text
    for node in ("select_skill", "generate_question", "await_answer", "grade", "update_mastery", "hint", "summary"):
        assert node in mermaid
    assert len(client.get("/skills").json()["skills"]) == 20


def test_session_flow_never_leaks_answer(client, tutor):
    r = client.post("/sessions", json={"learner_id": "api-ana", "max_questions": 3})
    assert r.status_code == 201
    sid = r.json()["session_id"]
    nxt = client.get(f"/sessions/{sid}/next").json()
    assert not nxt["done"] and "answer" not in nxt["question"] and "hints" not in nxt["question"]

    hint = client.post(f"/sessions/{sid}/hint").json()
    assert hint["hint"]["level"] == 1 and hint["counted_for_bkt"]  # hint before answering counts as a miss

    item = tutor.app.get_state(tutor._config(sid)).values["item"]
    ans = client.post(f"/sessions/{sid}/answer", json={"answer": item["answer"]}).json()
    assert ans["correct"] and ans["next_action"] in {"next_question", "summary"}

    mastery = client.get("/learners/api-ana/mastery").json()
    assert mastery["n_skills"] == 20
    row = next(s for s in mastery["skills"] if s["skill_id"] == item["skill"])
    assert row["attempts"] == 1


def test_errors(client):
    assert client.get("/sessions/nope/next").status_code == 404
    assert client.post("/sessions/nope/answer", json={"answer": "1"}).status_code == 404
    assert client.get("/learners/ghost/mastery").status_code == 404
    assert client.post("/sessions", json={"learner_id": "bad id!"}).status_code == 422
    assert client.post("/sessions", json={"learner_id": "x", "policy": "magic"}).status_code == 422


def test_completed_session_returns_409(client, tutor):
    sid = client.post("/sessions", json={"learner_id": "api-ben", "max_questions": 1}).json()["session_id"]
    item = tutor.app.get_state(tutor._config(sid)).values["item"]
    done = client.post(f"/sessions/{sid}/answer", json={"answer": item["answer"]}).json()
    assert done["next_action"] == "summary"
    assert client.post(f"/sessions/{sid}/answer", json={"answer": "1"}).status_code == 409
