"""Command line: `socratic chat | serve | evaluate | simulate | graph | mastery`."""
from __future__ import annotations

import argparse
import sys

from .config import Settings

BAR_WIDTH = 20


def _bar(p: float) -> str:
    filled = int(round(p * BAR_WIDTH))
    return "#" * filled + "." * (BAR_WIDTH - filled)


def _print_mastery(report: dict) -> None:
    print(f"\nMastery for {report['learner_id']}: {report['n_mastered']}/{report['n_skills']} skills")
    for row in report["skills"]:
        print(f"  {row['name'][:30]:30s} [{_bar(row['p_mastery'])}] {row['p_mastery']:.2f}  {row['status']}")
    print()


def _print_question(q: dict) -> None:
    print(f"\n[{q['skill_name']} | difficulty {q['difficulty']} | mastery {q['p_mastery']:.2f}]")
    print(q["prompt"].rstrip())
    if q["answer_type"] == "code":
        print("(Type your code; finish with a line containing only END)")


def _read_answer(q: dict, input_fn=input) -> str:
    if q["answer_type"] != "code":
        return input_fn("> ").strip()
    lines: list[str] = []
    while True:
        line = input_fn("... ")
        if not lines and line.strip() in {":hint", ":quit", ":mastery"}:
            return line.strip()
        if line.strip() == "END":
            return "\n".join(lines)
        lines.append(line)


def chat(args: argparse.Namespace, input_fn=input) -> int:
    from .tutor import Tutor

    settings = Settings()
    if args.db:
        settings.db_path = args.db
    tutor = Tutor(settings)
    learner = args.learner or input_fn("Your name (learner id): ").strip() or "guest"
    sid = tutor.start_session(learner, args.policy, args.max_questions)
    print(f"\nSocratic Tutor - session {sid} ({tutor.llm.mode}).")
    print("Commands: :hint  :mastery  :quit\n")
    state = tutor.current(sid)
    while not state["done"]:
        q = state["question"]
        _print_question(q)
        if q.get("hint"):
            print(f"  hint (level {q['hint_level']}): {q['hint']}")
        try:
            raw = _read_answer(q, input_fn)
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            return 0
        if raw == ":quit":
            print("Progress saved. Bye!")
            return 0
        if raw == ":mastery":
            _print_mastery(tutor.mastery_report(learner))
            continue
        result = tutor.answer(sid, request_hint=True) if raw == ":hint" else tutor.answer(sid, raw)
        if raw != ":hint":
            print(("  Correct! " if result["correct"] else "  ") + result["feedback"])
        if result["counted_for_bkt"]:
            print(f"  mastery {result['mastery_before']:.2f} -> {result['mastery_after']:.2f}")
        if result["revealed"]:
            print(f"  Let's look at it together: {result['revealed']['explanation']}")
        state = tutor.current(sid)
    summary = state["summary"] or {}
    print(f"\nSession complete ({summary.get('reason')}). Answered {summary.get('questions_answered')} "
          f"questions; {summary.get('n_mastered')}/{summary.get('n_skills')} skills mastered.")
    _print_mastery(tutor.mastery_report(learner))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="socratic", description="Adaptive Socratic tutor with knowledge tracing")
    sub = ap.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("chat", help="interactive tutoring session in the terminal")
    c.add_argument("--learner")
    c.add_argument("--policy", default="adaptive", choices=["adaptive", "mastery_linear", "linear", "random"])
    c.add_argument("--max-questions", type=int, default=30)
    c.add_argument("--db", help="SQLite path for learner state (default var/socratic.db)")

    s = sub.add_parser("serve", help="run the FastAPI server")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)

    e = sub.add_parser("evaluate", help="run the evaluation suite")
    e.add_argument("--learners", type=int, default=200)

    sub.add_parser("simulate", help="regenerate synthetic logs and fitted BKT params")
    sub.add_parser("graph", help="print the skill DAG and tutoring graph as mermaid")

    m = sub.add_parser("mastery", help="show a learner's mastery")
    m.add_argument("learner")

    args = ap.parse_args(argv)
    if args.cmd == "chat":
        return chat(args)
    if args.cmd == "serve":
        import uvicorn

        uvicorn.run("socratic.api:app", host=args.host, port=args.port)
        return 0
    if args.cmd == "evaluate":
        from .evaluate import render, run

        print(render(run(args.learners)))
        return 0
    if args.cmd == "simulate":
        from .simulate import build_data

        print(build_data(Settings()))
        return 0
    if args.cmd == "graph":
        from .config import load_graph
        from .tutor import Tutor

        print("%% skill prerequisite DAG\n" + load_graph(Settings()).to_mermaid())
        print("\n%% tutoring session graph\n" + Tutor(Settings(checkpoint_path=":memory:")).mermaid())
        return 0
    if args.cmd == "mastery":
        from .tutor import Tutor

        _print_mastery(Tutor().mastery_report(args.learner))
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
