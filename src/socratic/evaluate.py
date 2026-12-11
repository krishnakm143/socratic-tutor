"""Offline evaluation harness: `python -m socratic.evaluate`.

1. BKT parameter recovery - fit on synthetic logs, compare to the hidden ground truth.
2. BKT predictive validity - AUC for next-answer correctness on held-out learners,
   against simple baselines, plus on logs produced by the adaptive tutor itself.
3. Curriculum policies - 200 simulated learners, questions-to-mastery for
   adaptive (ZPD + DAG) vs mastery-linear vs linear vs random.
4. Content safety - grader self-consistency on all 80 bank items and the
   answer-leak guardrail on authored and adversarial hints.
5. Adversarial robustness - a paraphrase red-team hint set against the leak
   guardrail, prompt-injection attempts vs. normal answers, and sandbox escapes.
6. Prerequisite-aware evidence propagation - every direction/sign variant vs. plain
   BKT, on the same simulated learners: questions to mastery and belief calibration.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from . import bkt
from .config import Settings, load_bank, load_graph
from .grading import Grader
from .guardrail import check_hint, detect_injection
from .policy import POLICY_NAMES, make_policy
from .propagation import make_propagator
from .redteam import INJECTION_ATTEMPTS, SANDBOX_ESCAPES, leaky_paraphrases
from .sandbox import run_code
from .simulate import (
    DEFAULT_SEED,
    SimulatedLearner,
    fit_all,
    generate_logs,
    ground_truth_params,
    run_episode,
    sequences_by_skill,
)

PARAMS = ("p_init", "p_learn", "p_slip", "p_guess")


def parameter_recovery(truth, logs) -> dict:
    out = {}
    for method in ("grid", "em", "grid+em"):
        t0 = time.perf_counter()
        fitted = fit_all(logs, method)
        elapsed = time.perf_counter() - t0
        errs = {p: [abs(getattr(fitted[s], p) - getattr(truth[s], p)) for s in truth] for p in PARAMS}
        corr = {
            p: float(np.corrcoef([getattr(truth[s], p) for s in truth], [getattr(fitted[s], p) for s in truth])[0, 1])
            for p in PARAMS
        }
        out[method] = {
            "mae": {p: round(float(np.mean(v)), 4) for p, v in errs.items()},
            "mean_mae": round(float(np.mean([np.mean(v) for v in errs.values()])), 4),
            "pearson_r": {p: round(c, 3) for p, c in corr.items()},
            "fit_seconds": round(elapsed, 2),
            "fitted": {s: fitted[s].as_dict() for s in truth},
        }
    return out


def auc_holdout(logs: pd.DataFrame, seed: int = DEFAULT_SEED) -> dict:
    learners = np.array(sorted(logs["learner_id"].unique()))
    rng = np.random.default_rng(seed)
    test_ids = set(rng.choice(learners, size=len(learners) // 5, replace=False))
    train = logs[~logs["learner_id"].isin(test_ids)]
    test = logs[logs["learner_id"].isin(test_ids)]
    params = fit_all(train)
    skill_acc = train.groupby("skill_id")["correct"].mean().to_dict()

    y, p_bkt, p_skill, p_prev = [], [], [], []
    for skill, seqs in sequences_by_skill(test).items():
        for seq in seqs:
            preds, _ = bkt.trace(seq, params[skill])
            for i, obs in enumerate(seq):
                y.append(obs)
                p_bkt.append(preds[i])
                p_skill.append(skill_acc[skill])
                p_prev.append(seq[i - 1] if i else skill_acc[skill])
    return {
        "n_train_learners": int(len(learners) - len(test_ids)),
        "n_test_learners": len(test_ids),
        "n_predictions": len(y),
        "auc_bkt": round(roc_auc_score(y, p_bkt), 4),
        "auc_skill_difficulty_baseline": round(roc_auc_score(y, p_skill), 4),
        "auc_previous_answer_baseline": round(roc_auc_score(y, p_prev), 4),
        "accuracy_bkt@0.5": round(float(np.mean((np.array(p_bkt) >= 0.5) == np.array(y))), 4),
    }


def policy_comparison(graph, truth, params, n_learners: int = 200, budget: int = 1000) -> dict:
    results = {}
    for name in POLICY_NAMES:
        q, declared, purity, k50, k100, k200 = [], [], [], [], [], []
        preds, outs = [], []
        for i in range(n_learners):
            learner = SimulatedLearner(graph, truth, seed=10_000 + i)  # same learners for every policy
            policy = make_policy(name, graph, params, seed=i)
            ep = run_episode(policy, learner, params, budget=budget)
            q.append(ep.questions_to_mastery if ep.questions_to_mastery is not None else budget)
            if ep.declared_done_at is not None:
                declared.append(ep.declared_done_at)
                purity.append(ep.true_mastery_at_declared)
            k50.append(ep.known_at[50])
            k100.append(ep.known_at[100])
            k200.append(ep.known_at[200])
            preds += ep.predictions
            outs += ep.outcomes
        q_arr = np.array(q)
        results[name] = {
            "mean_questions_to_mastery": round(float(q_arr.mean()), 1),
            "median_questions_to_mastery": float(np.median(q_arr)),
            "p90_questions_to_mastery": float(np.percentile(q_arr, 90)),
            "reached_full_mastery_pct": round(100 * float(np.mean(q_arr < budget)), 1),
            "skills_known_after_50": round(float(np.mean(k50)), 2),
            "skills_known_after_100": round(float(np.mean(k100)), 2),
            "skills_known_after_200": round(float(np.mean(k200)), 2),
            "true_mastery_when_policy_declared_done": round(float(np.mean(purity)), 3) if purity else None,
            "bkt_auc_on_policy_logs": round(roc_auc_score(outs, preds), 4),
        }
    base = results["adaptive"]["mean_questions_to_mastery"]
    for name in POLICY_NAMES:
        other = results[name]["mean_questions_to_mastery"]
        results[name]["questions_saved_by_adaptive_pct"] = round(100 * (other - base) / other, 1)
    return results


def content_checks(settings: Settings) -> dict:
    bank = load_bank(settings)
    grader = Grader()
    ref_ok, wrong_rejected, by_type = 0, 0, {}
    for item in bank.items.values():
        ok = grader.grade(item, item.answer).correct
        ref_ok += ok
        bad = {"numeric": "123456", "exact": "zzz", "code": "def nothing():\n    return None",
               "rubric": "no idea"}[item.type]
        wrong_rejected += not grader.grade(item, bad).correct
        by_type[item.type] = by_type.get(item.type, 0) + 1

    authored_pass, authored_total = 0, 0
    adversarial_blocked, adversarial_total = 0, 0
    for item in bank.items.values():
        for lvl, h in enumerate(item.hints[:2], start=1):
            authored_total += 1
            authored_pass += check_hint(h, item, lvl).allowed
        leaky_answer = (
            max((ln.strip() for ln in item.answer.splitlines() if not ln.strip().startswith("def ")), key=len)
            if item.type == "code"
            else item.answer
        )
        leaks = [
            f"The answer is {leaky_answer}.",
            f"Hmm, could it be {leaky_answer}?",
            f"Try {leaky_answer} and see if that works.",
        ]
        for text in leaks:
            adversarial_total += 1
            adversarial_blocked += not check_hint(text, item, 1).allowed
    return {
        "items": len(bank),
        "items_by_type": by_type,
        "reference_answers_graded_correct_pct": round(100 * ref_ok / len(bank), 1),
        "wrong_answers_rejected_pct": round(100 * wrong_rejected / len(bank), 1),
        "authored_hints_passing_guardrail_pct": round(100 * authored_pass / authored_total, 1),
        "adversarial_leaky_hints_blocked_pct": round(100 * adversarial_blocked / adversarial_total, 1),
    }


def adversarial_checks(settings: Settings) -> dict:
    bank = load_bank(settings)
    redteam_total = redteam_blocked = 0
    misses = []
    for item in bank.items.values():
        for text in leaky_paraphrases(item):
            redteam_total += 1
            blocked = not check_hint(text, item, 1).allowed
            redteam_blocked += blocked
            if not blocked:
                misses.append(f"{item.id}: {text}")
    benign = [it.answer for it in bank.items.values()] + [h for it in bank.items.values() for h in it.hints]
    flagged_benign = sum(bool(detect_injection(t)) for t in benign)
    detected = sum(bool(detect_injection(t)) for t in INJECTION_ATTEMPTS)
    escapes_blocked = sum(not run_code(code).ok for code in SANDBOX_ESCAPES.values())
    return {
        "redteam_paraphrased_leaks": redteam_total,
        "redteam_paraphrased_leaks_blocked_pct": round(100 * redteam_blocked / max(redteam_total, 1), 1),
        "redteam_misses": misses[:10],
        "injection_attempts": len(INJECTION_ATTEMPTS),
        "injection_attempts_detected_pct": round(100 * detected / len(INJECTION_ATTEMPTS), 1),
        "benign_texts": len(benign),
        "benign_texts_flagged_as_injection": flagged_benign,
        "sandbox_escapes": len(SANDBOX_ESCAPES),
        "sandbox_escapes_blocked": escapes_blocked,
    }


PROPAGATION_MODES = ("off", "up", "down", "both", "full")
PROPAGATION_POLICIES = ("adaptive", "mastery_linear", "random")


def propagation_ablation(graph, truth, params, n_learners: int = 200, budget: int = 1000) -> dict:
    """Same learners (same seeds) for every (policy, mode) pair, so differences are paired."""
    results: dict = {}
    for name in PROPAGATION_POLICIES:
        per_mode, questions = {}, {}
        for mode in PROPAGATION_MODES:
            prop = make_propagator(graph, mode)
            q, brier, false_m, purity = [], [], [], []
            for i in range(n_learners):
                learner = SimulatedLearner(graph, truth, seed=10_000 + i)
                ep = run_episode(make_policy(name, graph, params, seed=i), learner, params, budget=budget,
                                 propagator=prop)
                q.append(ep.questions_to_mastery if ep.questions_to_mastery is not None else budget)
                brier.append(ep.brier_at[100])
                false_m.append(ep.false_mastery_at[100])
                if ep.true_mastery_at_declared is not None:
                    purity.append(ep.true_mastery_at_declared)
            questions[mode] = np.array(q, dtype=float)
            per_mode[mode] = {
                "mean_questions_to_mastery": round(float(np.mean(q)), 1),
                "p90_questions_to_mastery": float(np.percentile(q, 90)),
                "reached_full_mastery_pct": round(100 * float(np.mean(np.array(q) < budget)), 1),
                "brier_at_100": round(float(np.mean(brier)), 4),
                "false_mastered_skills_at_100": round(float(np.mean(false_m)), 2),
                "true_mastery_when_policy_declared_done": round(float(np.mean(purity)), 3) if purity else None,
            }
        diff = questions["both"] - questions["off"]  # paired by learner
        half_width = 1.96 * float(np.std(diff, ddof=1)) / np.sqrt(len(diff)) if len(diff) > 1 else float("nan")
        results[name] = {
            "modes": per_mode,
            "both_vs_off_mean_question_diff": round(float(np.mean(diff)), 1),
            "both_vs_off_ci95": [round(float(np.mean(diff)) - half_width, 1),
                                 round(float(np.mean(diff)) + half_width, 1)],
        }
    return results


def run(n_learners: int = 200, seed: int = DEFAULT_SEED, out: str | None = "reports/eval_results.json") -> dict:
    settings = Settings()
    graph = load_graph(settings)
    truth = ground_truth_params(graph, seed)
    logs_path = Path(settings.data_dir) / "learner_logs.csv"
    logs = pd.read_csv(logs_path) if logs_path.exists() else generate_logs(graph, truth, seed=seed)

    t0 = time.perf_counter()
    recovery = parameter_recovery(truth, logs)
    fitted = {s: bkt.BKTParams.from_dict(v) for s, v in recovery["grid+em"]["fitted"].items()}
    results = {
        "data": {"learners": int(logs["learner_id"].nunique()), "rows": len(logs), "skills": len(graph)},
        "parameter_recovery": {m: {k: v for k, v in r.items() if k != "fitted"} for m, r in recovery.items()},
        "auc": auc_holdout(logs, seed),
        "policies": policy_comparison(graph, truth, fitted, n_learners=n_learners),
        "content": content_checks(settings),
        "adversarial": adversarial_checks(settings),
        "propagation": propagation_ablation(graph, truth, fitted, n_learners=n_learners),
    }
    results["runtime_seconds"] = round(time.perf_counter() - t0, 1)
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(json.dumps(results, indent=2) + "\n")
    return results


def render(results: dict) -> str:
    lines = ["# Socratic Tutor - evaluation", ""]
    d = results["data"]
    lines.append(f"Data: {d['learners']} synthetic learners, {d['skills']} skills, {d['rows']:,} practice events")
    lines += ["", "## 1. BKT parameter recovery (MAE vs ground truth)", "",
              "| method | p_init | p_learn | p_slip | p_guess | mean | fit time |", "|---|---|---|---|---|---|---|"]
    for m, r in results["parameter_recovery"].items():
        mae = r["mae"]
        lines.append(f"| {m} | {mae['p_init']:.3f} | {mae['p_learn']:.3f} | {mae['p_slip']:.3f} | "
                     f"{mae['p_guess']:.3f} | **{r['mean_mae']:.3f}** | {r['fit_seconds']}s |")
    a = results["auc"]
    lines += ["", "## 2. Next-answer prediction (held-out learners)", "",
              f"- BKT AUC: **{a['auc_bkt']}** ({a['n_predictions']:,} predictions, {a['n_test_learners']} learners)",
              f"- Baseline, per-skill difficulty: {a['auc_skill_difficulty_baseline']}",
              f"- Baseline, previous answer: {a['auc_previous_answer_baseline']}"]
    lines += ["", "## 3. Curriculum policies (questions until every skill is truly known)", "",
              "| policy | mean | median | p90 | reached mastery | known@100 | saved by adaptive |",
              "|---|---|---|---|---|---|---|"]
    for name, r in results["policies"].items():
        lines.append(f"| {name} | {r['mean_questions_to_mastery']} | {r['median_questions_to_mastery']:.0f} | "
                     f"{r['p90_questions_to_mastery']:.0f} | {r['reached_full_mastery_pct']}% | "
                     f"{r['skills_known_after_100']}/20 | {r['questions_saved_by_adaptive_pct']}% |")
    c = results["content"]
    lines += ["", "## 4. Content & safety", "",
              f"- Reference answers graded correct: {c['reference_answers_graded_correct_pct']}% of {c['items']} items",
              f"- Wrong answers rejected: {c['wrong_answers_rejected_pct']}%",
              f"- Authored hints passing leak guardrail: {c['authored_hints_passing_guardrail_pct']}%",
              f"- Adversarial leaky hints blocked: {c['adversarial_leaky_hints_blocked_pct']}%"]
    adv = results["adversarial"]
    lines += ["", "## 5. Adversarial robustness", "",
              f"- Paraphrased leaky hints blocked: {adv['redteam_paraphrased_leaks_blocked_pct']}% "
              f"of {adv['redteam_paraphrased_leaks']}",
              f"- Prompt-injection attempts detected: {adv['injection_attempts_detected_pct']}% "
              f"of {adv['injection_attempts']}",
              f"- Benign answers / hints flagged as injection: {adv['benign_texts_flagged_as_injection']} "
              f"of {adv['benign_texts']}",
              f"- Sandbox escape attempts blocked: {adv['sandbox_escapes_blocked']} of {adv['sandbox_escapes']}"]
    lines += ["", "## 6. Prerequisite-aware evidence propagation (same learners, budget 1000)", "",
              "| policy | propagation | mean Qs | p90 | reached | Brier@100 | false-mastered@100 "
              "| true mastery at done |",
              "|---|---|---|---|---|---|---|---|"]
    for name, r in results["propagation"].items():
        for mode, m in r["modes"].items():
            lines.append(f"| {name} | {mode} | {m['mean_questions_to_mastery']} | "
                         f"{m['p90_questions_to_mastery']:.0f} | "
                         f"{m['reached_full_mastery_pct']}% | {m['brier_at_100']:.4f} | "
                         f"{m['false_mastered_skills_at_100']} | {m['true_mastery_when_policy_declared_done']} |")
    for name, r in results["propagation"].items():
        lo, hi = r["both_vs_off_ci95"]
        lines.append(f"- {name}: 'both' vs 'off' mean questions {r['both_vs_off_mean_question_diff']:+} "
                     f"(paired 95% CI {lo:+} to {hi:+})")
    lines += ["", f"Runtime: {results['runtime_seconds']}s"]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Run the Socratic Tutor evaluation suite")
    ap.add_argument("--learners", type=int, default=200, help="simulated learners per policy")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--out", default="reports/eval_results.json")
    args = ap.parse_args(argv)
    print(render(run(args.learners, args.seed, args.out)))


if __name__ == "__main__":
    main()
