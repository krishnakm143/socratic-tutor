from argparse import Namespace

from socratic import cli


def test_chat_loop_runs_to_summary(tmp_path, capsys):
    answers = iter([":hint", "nonsense", ":mastery", "x", "x", "x", "x", "x", "x", "x", ":quit"])
    args = Namespace(learner="cli-user", policy="adaptive", max_questions=2, db=str(tmp_path / "c.db"))
    assert cli.chat(args, input_fn=lambda prompt="": next(answers, ":quit")) == 0
    out = capsys.readouterr().out
    assert "Socratic Tutor - session" in out and "hint (level 1)" in out and "Mastery for cli-user" in out
