"""FastAPI service exposing the tutoring graph."""
from __future__ import annotations

from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, PlainTextResponse
from pydantic import BaseModel, Field

from . import __version__
from .tutor import SessionFinished, SessionNotFound, Tutor


class CreateSession(BaseModel):
    learner_id: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_.-]+$")
    policy: Literal["adaptive", "mastery_linear", "linear", "random"] = "adaptive"
    max_questions: int = Field(default=40, ge=1, le=500)


class AnswerIn(BaseModel):
    answer: str = Field(default="", max_length=4000)
    request_hint: bool = False


def create_app(tutor: Tutor | None = None) -> FastAPI:
    app = FastAPI(
        title="Socratic Tutor",
        version=__version__,
        description="Adaptive tutor with Bayesian Knowledge Tracing that teaches by asking, not telling.",
    )
    app.state.tutor = tutor

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        # FastAPI's default handler echoes the offending input back; a lone surrogate in that input
        # cannot be encoded as UTF-8 and turned a 422 into a 500. Echo only location, message and type.
        detail = [{"loc": list(e.get("loc", ())), "msg": str(e.get("msg", "")), "type": str(e.get("type", ""))}
                  for e in exc.errors()]
        return JSONResponse(status_code=422, content={"detail": detail})

    def get_tutor() -> Tutor:
        if app.state.tutor is None:
            app.state.tutor = Tutor()
        return app.state.tutor

    def _session_or_404(session_id: str, fn):
        try:
            return fn()
        except SessionNotFound as exc:
            raise HTTPException(404, f"session {session_id} not found") from exc
        except SessionFinished as exc:
            raise HTTPException(409, f"session {session_id} is already complete") from exc

    @app.get("/health")
    def health() -> dict:
        t = get_tutor()
        return {
            "status": "ok",
            "version": __version__,
            "llm_mode": t.llm.mode,
            "checkpointer": t.checkpointer_kind,
            "propagation": t.settings.propagation,
            "skills": len(t.graph),
            "items": len(t.deps.bank),
        }

    @app.get("/skills")
    def skills() -> dict:
        return get_tutor().graph.to_dict()

    @app.get("/graph", response_class=PlainTextResponse)
    def graph() -> str:
        """Mermaid diagram of the LangGraph tutoring loop."""
        return get_tutor().mermaid()

    @app.post("/sessions", status_code=201)
    def create_session(body: CreateSession) -> dict:
        t = get_tutor()
        sid = t.start_session(body.learner_id, body.policy, body.max_questions)
        return {"session_id": sid, "learner_id": body.learner_id, "policy": body.policy,
                "max_questions": body.max_questions, **t.current(sid)}

    @app.get("/sessions/{session_id}/next")
    def next_question(session_id: str) -> dict:
        return _session_or_404(session_id, lambda: get_tutor().current(session_id))

    @app.post("/sessions/{session_id}/answer")
    def answer(session_id: str, body: AnswerIn) -> dict:
        return _session_or_404(
            session_id, lambda: get_tutor().answer(session_id, body.answer, request_hint=body.request_hint)
        )

    @app.post("/sessions/{session_id}/hint")
    def hint(session_id: str) -> dict:
        return _session_or_404(session_id, lambda: get_tutor().answer(session_id, request_hint=True))

    @app.get("/learners/{learner_id}/mastery")
    def mastery(learner_id: str) -> dict:
        t = get_tutor()
        if not t.store.learner_exists(learner_id):
            raise HTTPException(404, f"learner {learner_id} not found")
        return t.mastery_report(learner_id)

    return app


app = create_app()
