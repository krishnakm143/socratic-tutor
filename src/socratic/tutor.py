"""The tutoring session as a LangGraph ``StateGraph``.

    START -> select_skill -> generate_question -> await_answer  (interrupt: human-in-the-loop)
                 ^                                  |      ^
                 |                                grade    |
                 |                                  |      |
                 |                           update_mastery (BKT)
                 |     right / hints exhausted /    |   wrong
                 +---------------------------------+|---------> hint (ladder + guardrail)
                                                    |
                          goal reached ------------> summary -> END

The graph is checkpointed per session (``thread_id = session_id``) with
``SqliteSaver`` when ``langgraph-checkpoint-sqlite`` is installed, otherwise
``MemorySaver``. ``await_answer`` calls ``interrupt()``; the API resumes it with
``Command(resume={"answer": ...})`` (or ``{"hint": True}``).
"""
from __future__ import annotations

import logging
import threading
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from . import bkt
from .config import Settings, load_bank, load_graph, load_params
from .grading import Grader
from .hints import MAX_LEVEL, HintLadder
from .items import Item, ItemBank
from .llm import LLMClient
from .policy import MASTERY_THRESHOLD, POLICY_NAMES, make_policy
from .propagation import EvidencePropagator, make_propagator
from .questions import QuestionGenerator, difficulty_for
from .skills import SkillGraph
from .store import Store
from .textnorm import storable

log = logging.getLogger(__name__)
HISTORY_WINDOW = 200  # policies only look at recent history; keeps the checkpointed state O(1) per step


class SessionState(TypedDict, total=False):
    session_id: str
    learner_id: str
    policy: str
    max_questions: int
    mastery: dict[str, float]
    history: list[tuple[str, bool]]
    seen_items: list[str]
    questions_answered: int
    correct_answers: int
    current_skill: str | None
    item: dict | None  # server-side only (contains the answer key)
    attempts: int  # attempts on the current item
    hint_level: int
    last_answer: str | None
    hint_requested: bool
    last_grade: dict | None
    last_hint: dict | None
    last_update: dict | None
    done: bool
    summary: dict | None


# ------------------------------------------------------------------ routing
def route_after_select(state: SessionState) -> str:
    return "summary" if state.get("current_skill") is None else "generate_question"


def route_after_update(state: SessionState) -> str:
    """wrong -> hint (until the ladder is exhausted); right / exhausted -> next skill or summary."""
    grade = state.get("last_grade") or {}
    if not grade.get("correct") and state.get("hint_level", 0) < MAX_LEVEL:
        return "hint"
    if goal_reached(state):
        return "summary"
    return "select_skill"


def goal_reached(state: SessionState) -> bool:
    mastery = state.get("mastery", {})
    all_mastered = bool(mastery) and all(p >= MASTERY_THRESHOLD for p in mastery.values())
    return all_mastered or state.get("questions_answered", 0) >= state.get("max_questions", 10**9)


@dataclass
class TutorDeps:
    graph: SkillGraph
    bank: ItemBank
    params: dict[str, bkt.BKTParams]
    store: Store
    generator: QuestionGenerator
    grader: Grader
    hints: HintLadder
    propagator: EvidencePropagator | None = None


def build_session_graph(deps: TutorDeps, checkpointer: Any | None = None):
    g = deps.graph

    def select_skill(state: SessionState) -> dict:
        if goal_reached(state):
            return {"current_skill": None}
        policy = make_policy(state["policy"], g, deps.params, seed=len(state.get("history", [])))
        skill = policy.select(state["mastery"], state.get("history", []))
        return {"current_skill": skill}

    def generate_question(state: SessionState) -> dict:
        skill = state["current_skill"]
        difficulty = difficulty_for(state["mastery"][skill])
        item = deps.generator.generate(skill, difficulty, exclude=set(state.get("seen_items", [])))
        return {
            "item": item.model_dump(),
            "attempts": 0,
            "hint_level": 0,
            "last_hint": None,
            "seen_items": [*state.get("seen_items", []), item.id],
        }

    def await_answer(state: SessionState) -> dict:
        item = Item(**state["item"])
        payload = {
            "type": "question",
            **item.public(),
            "skill_name": g[item.skill].name,
            "p_mastery": round(state["mastery"][item.skill], 4),
            "attempt": state.get("attempts", 0) + 1,
            "hint_level": state.get("hint_level", 0),
            "hint": (state.get("last_hint") or {}).get("text"),
        }
        resume = interrupt(payload)
        resume = resume if isinstance(resume, dict) else {"answer": str(resume)}
        return {"last_answer": str(resume.get("answer", "")), "hint_requested": bool(resume.get("hint"))}

    def grade(state: SessionState) -> dict:
        item = Item(**state["item"])
        if state.get("hint_requested"):
            result = {"correct": False, "score": 0.0, "feedback": "Hint requested.", "method": "hint-request",
                      "details": {}}
        else:
            result = deps.grader.grade(item, state.get("last_answer") or "").model_dump()
        return {"last_grade": result, "attempts": state.get("attempts", 0) + 1}

    def update_mastery(state: SessionState) -> dict:
        item = Item(**state["item"])
        correct = bool(state["last_grade"]["correct"])
        skill = item.skill
        p_before = state["mastery"][skill]
        if state["attempts"] != 1:
            # BKT convention: only the first response to an item is evidence of knowledge.
            return {"last_update": {"skill_id": skill, "p_before": p_before, "p_after": p_before,
                                    "counted": False}}
        posterior = bkt.posterior(p_before, correct, deps.params[skill])
        p_after = posterior + (1 - posterior) * deps.params[skill].p_learn  # == bkt.update
        mastery = {**state["mastery"], skill: p_after}
        propagated: dict[str, float] = {}
        if deps.propagator is not None:
            propagated = deps.propagator.propagate(mastery, skill, p_before, posterior)
            mastery.update(propagated)
        deps.store.set_mastery(state["learner_id"], skill, p_after, correct)
        deps.store.set_beliefs(state["learner_id"], propagated)
        deps.store.log_attempt(
            session_id=state["session_id"], learner_id=state["learner_id"], skill_id=skill, item_id=item.id,
            answer=state.get("last_answer") or "", correct=correct, hints_used=state.get("hint_level", 0),
            p_before=p_before, p_after=p_after,
        )
        return {
            "mastery": mastery,
            "history": [*state.get("history", []), (skill, correct)][-HISTORY_WINDOW:],
            "questions_answered": state.get("questions_answered", 0) + 1,
            "correct_answers": state.get("correct_answers", 0) + int(correct),
            "last_update": {"skill_id": skill, "p_before": round(p_before, 4), "p_after": round(p_after, 4),
                            "counted": True, "mastered": p_after >= MASTERY_THRESHOLD,
                            "propagated": {k: {"before": round(state["mastery"][k], 4), "after": round(v, 4)}
                                           for k, v in sorted(propagated.items())}},
        }

    def hint(state: SessionState) -> dict:
        item = Item(**state["item"])
        level = state.get("hint_level", 0) + 1
        h = deps.hints.hint(item, level, state.get("last_answer"))
        return {"hint_level": level, "last_hint": h.model_dump()}

    def summary(state: SessionState) -> dict:
        mastery = state.get("mastery", {})
        answered = state.get("questions_answered", 0)
        mastered = sorted(s for s, p in mastery.items() if p >= MASTERY_THRESHOLD)
        deps.store.set_session_status(state["session_id"], "completed")
        return {
            "done": True,
            "summary": {
                "questions_answered": answered,
                # this session only (history also carries earlier sessions for the policy)
                "accuracy": round(state.get("correct_answers", 0) / answered, 3) if answered else None,
                "skills_mastered": mastered,
                "n_mastered": len(mastered),
                "n_skills": len(mastery),
                "reason": "all skills mastered" if len(mastered) == len(mastery) else "question budget reached",
            },
        }

    sg = StateGraph(SessionState)
    sg.add_node("select_skill", select_skill)
    sg.add_node("generate_question", generate_question)
    sg.add_node("await_answer", await_answer)
    sg.add_node("grade", grade)
    sg.add_node("update_mastery", update_mastery)
    sg.add_node("hint", hint)
    sg.add_node("summary", summary)
    sg.add_edge(START, "select_skill")
    sg.add_conditional_edges("select_skill", route_after_select, ["generate_question", "summary"])
    sg.add_edge("generate_question", "await_answer")
    sg.add_edge("await_answer", "grade")
    sg.add_edge("grade", "update_mastery")
    sg.add_conditional_edges("update_mastery", route_after_update, ["hint", "select_skill", "summary"])
    sg.add_edge("hint", "await_answer")
    sg.add_edge("summary", END)
    return sg.compile(checkpointer=checkpointer)


def make_checkpointer(path: str | None):
    """SqliteSaver when the optional package is installed, else in-process MemorySaver."""
    if path and path != ":memory:":
        try:
            import sqlite3

            from langgraph.checkpoint.sqlite import SqliteSaver  # optional dependency

            Path(path).parent.mkdir(parents=True, exist_ok=True)
            return SqliteSaver(sqlite3.connect(path, check_same_thread=False)), "sqlite"
        except ImportError:
            pass
    return MemorySaver(), "memory"


class SessionNotFound(KeyError):
    pass


class SessionFinished(RuntimeError):
    pass


class Tutor:
    """Facade used by the API and CLI: owns the compiled graph and the learner store."""

    def __init__(self, settings: Settings | None = None, llm: LLMClient | None = None):
        self.settings = settings or Settings()
        self.llm = llm or LLMClient()
        graph = load_graph(self.settings)
        bank = load_bank(self.settings)
        self.deps = TutorDeps(
            graph=graph,
            bank=bank,
            params=load_params(self.settings, graph),
            store=Store(self.settings.db_path),
            generator=QuestionGenerator(bank, graph, self.llm, use_llm=self.settings.use_llm_questions),
            grader=Grader(self.llm),
            hints=HintLadder(self.llm),
            propagator=make_propagator(graph, self.settings.propagation),
        )
        self.checkpointer, self.checkpointer_kind = make_checkpointer(self.settings.checkpoint_path)
        self.app = build_session_graph(self.deps, self.checkpointer)
        # One graph run per session at a time: a double-clicked "submit" must not resume the same
        # interrupt twice (that would grade and update BKT twice). Per process; multi-worker deployments
        # need the same guarantee from the checkpointer / a database lock. Striped, so memory stays bounded.
        self._locks = [threading.Lock() for _ in range(64)]

    def _session_lock(self, session_id: str) -> threading.Lock:
        return self._locks[hash(session_id) % len(self._locks)]

    @property
    def graph(self) -> SkillGraph:
        return self.deps.graph

    @property
    def store(self) -> Store:
        return self.deps.store

    def mermaid(self) -> str:
        return self.app.get_graph().draw_mermaid()

    @staticmethod
    def _config(session_id: str) -> dict:
        return {"configurable": {"thread_id": session_id}}

    # ----------------------------------------------------------------- mastery
    def learner_mastery(self, learner_id: str) -> dict[str, float]:
        stored = self.store.get_mastery(learner_id)
        return {
            s: float(stored[s]["p_mastery"]) if s in stored else self.deps.params[s].p_init
            for s in self.graph.ids
        }

    def mastery_report(self, learner_id: str) -> dict:
        stored = self.store.get_mastery(learner_id)
        mastery = self.learner_mastery(learner_id)
        skills = []
        for s in self.graph.topological_order:
            p = mastery[s]
            prereqs_ok = all(mastery[q] >= MASTERY_THRESHOLD for q in self.graph.prerequisites(s))
            status = "mastered" if p >= MASTERY_THRESHOLD else "ready" if prereqs_ok else "locked"
            row = stored.get(s, {})
            skills.append({
                "skill_id": s, "name": self.graph[s].name, "domain": self.graph[s].domain,
                "p_mastery": round(p, 4), "status": status,
                "attempts": row.get("attempts", 0), "correct": row.get("correct", 0),
            })
        n_mastered = sum(1 for r in skills if r["status"] == "mastered")
        return {"learner_id": learner_id, "n_mastered": n_mastered, "n_skills": len(skills), "skills": skills}

    # ---------------------------------------------------------------- sessions
    def start_session(self, learner_id: str, policy: str | None = None, max_questions: int | None = None) -> str:
        policy = policy or self.settings.default_policy
        if policy not in POLICY_NAMES:
            raise ValueError(f"unknown policy {policy!r}; choose from {POLICY_NAMES}")
        max_q = self.settings.max_questions if max_questions is None else int(max_questions)
        if max_q < 1:
            raise ValueError("max_questions must be at least 1")
        self.store.ensure_learner(learner_id)
        session_id = uuid.uuid4().hex[:12]
        self.store.create_session(session_id, learner_id, policy, max_q)
        initial: SessionState = {
            "session_id": session_id,
            "learner_id": learner_id,
            "policy": policy,
            "max_questions": max_q,
            "mastery": self.learner_mastery(learner_id),
            "history": self.store.history(learner_id)[-HISTORY_WINDOW:],
            "seen_items": sorted(self.store.seen_items(learner_id)),
            "questions_answered": 0,
            "correct_answers": 0,
            "done": False,
        }
        self.app.invoke(initial, self._config(session_id))
        return session_id

    def _snapshot(self, session_id: str):
        if self.store.get_session(session_id) is None:
            raise SessionNotFound(session_id)
        snap = self.app.get_state(self._config(session_id))
        if not snap.values:
            raise SessionNotFound(session_id)
        return snap

    @staticmethod
    def _pending(snap) -> dict | None:
        for task in snap.tasks:
            for intr in task.interrupts:
                return intr.value
        return None

    def current(self, session_id: str) -> dict:
        """The pending question (learner-safe view), or the summary when the session is over."""
        snap = self._snapshot(session_id)
        pending = self._pending(snap)
        if pending is None:
            return {"session_id": session_id, "done": True, "summary": snap.values.get("summary")}
        return {"session_id": session_id, "done": False, "question": pending}

    def answer(self, session_id: str, answer: str | None = None, request_hint: bool = False) -> dict:
        self._snapshot(session_id)  # 404 before taking a lock for an unknown id
        with self._session_lock(session_id):
            return self._answer_locked(session_id, answer, request_hint)

    def _answer_locked(self, session_id: str, answer: str | None, request_hint: bool) -> dict:
        snap = self._snapshot(session_id)
        if self._pending(snap) is None:
            raise SessionFinished(session_id)
        item = snap.values["item"]
        resume = {"hint": True} if request_hint else {"answer": storable(answer)}
        values = self.app.invoke(Command(resume=resume), self._config(session_id))
        grade = values.get("last_grade") or {}
        update = values.get("last_update") or {}
        same_item = not values.get("done") and values.get("attempts", 0) > 0
        hint = values.get("last_hint") if same_item else None
        revealed = None
        if not grade.get("correct") and not same_item:
            revealed = {"answer": item["answer"], "explanation": item.get("explanation", "")}
        after = self.current(session_id)
        return {
            "session_id": session_id,
            "item_id": item["id"],
            "skill_id": item["skill"],
            "correct": bool(grade.get("correct")),
            "score": grade.get("score", 0.0),
            "feedback": grade.get("feedback", ""),
            "grading_method": grade.get("method"),
            "mastery_before": update.get("p_before"),
            "mastery_after": update.get("p_after"),
            "counted_for_bkt": update.get("counted", False),
            "propagated": update.get("propagated", {}) if update.get("counted") else {},
            "hint": hint,
            "revealed": revealed,
            "next_action": "summary" if after["done"] else ("retry" if same_item else "next_question"),
            **({"question": after["question"]} if not after["done"] else {"summary": after["summary"]}),
        }
