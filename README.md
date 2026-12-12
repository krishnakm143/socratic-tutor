# Socratic Tutor

**An adaptive AI tutor with Bayesian Knowledge Tracing that teaches by asking, not telling.**

[![CI](https://github.com/krishnakm143/socratic-tutor/actions/workflows/ci.yml/badge.svg)](https://github.com/krishnakm143/socratic-tutor/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![LangGraph](https://img.shields.io/badge/orchestration-LangGraph-7c3aed.svg)](https://github.com/langchain-ai/langgraph)

Socratic Tutor models what each learner knows, one skill at a time, and decides what to ask next. It runs
the tutoring loop as a checkpointed **LangGraph** state machine: pick a skill, generate a question, wait
for the learner, grade the answer, update mastery, then either give a Socratic hint or move on. Hints are
guiding questions, and a guardrail stops the first two hint levels from ever giving away the answer.
Everything, the evaluation included, runs **offline with no API key**. Add `ANTHROPIC_API_KEY` and Claude
starts writing new question variants, hints tailored to the learner's mistake, and rubric grades for
free-text answers.

---

> **LLM providers:** set `GROQ_API_KEY` (free tier, `openai/gpt-oss-120b`, used first) or `ANTHROPIC_API_KEY` (Claude). `LLM_PROVIDER` picks one, `LLM_OFFLINE=1` forces offline. The Claude instructions below apply to either key.

## Why this matters

Most "AI tutors" are chatbots that hand out answers. Learning research points the other way:

* **Mastery learning works.** Bloom's "2 sigma" result showed that one-to-one tutoring plus mastery
  checks beats classroom teaching by a wide margin. To scale that, a system has to *know* when a skill is
  mastered, which takes a calibrated learner model (here, BKT). LLM vibes are not enough.
* **Order matters.** You can't solve `3(x - 2) = 2x + 5` before you can distribute. A prerequisite DAG
  stops learners from spinning their wheels on material they aren't ready for.
* **Giving away answers kills learning.** The tutor has to hold back, so answer-leak prevention is a
  hard guardrail in code, not a line in a prompt.

In simulation, the adaptive policy brings learners to full mastery with **44% fewer questions than a
linear syllabus** and **51% fewer than random practice**. The adaptive learner can only learn a skill
quickly once its prerequisites are truly known, which a fixed syllabus ignores.

## Features

| Area | What it does |
|---|---|
| **Skill graph** | 20-skill prerequisite DAG (algebra + intro Python) in YAML. Cycles, duplicate ids and unknown prerequisites are rejected on load. Topological order, ancestors and descendants, mermaid export |
| **Knowledge tracing** | Bayesian Knowledge Tracing per learner per skill. Parameters are fitted by a vectorised **grid search plus Baum-Welch EM** (fully vectorised numpy forward-backward). Slip and guess are bounded below 0.45 for identifiability |
| **Parameter recovery** | Synthetic logs are sampled from hidden ground-truth parameters, and the evaluator checks the fit recovers them (mean MAE **0.017**) |
| **Next-skill selection** | Zone-of-proximal-development policy over the DAG: a frontier gate, a target ~70% success rate, an unlock bonus, and a **wheel-spinning guard** that re-checks the weakest prerequisite |
| **Question generation** | Claude writes new variants. Python "what does this print?" items are **run in the sandbox, and the observed output becomes the answer key**, so the key can't be hallucinated. Falls back to an 80-item templated bank |
| **Grading** | Numeric (fractions, `x = 8`, tolerance), normalised exact match, **sandboxed code execution** with unit tests and partial credit, and LLM rubric grading with a keyword-concept fallback. Answers are **Unicode-normalised** first (`−3`, `¾`, `.75`, full-width digits, smart quotes, zero-width characters) |
| **Restricted sandbox** | Static AST policy (no imports, dunders, frame/code introspection attributes, `eval`, `open`, `getattr`, ...), an `python -I -S` subprocess, whitelisted builtins, a **runtime audit hook** (PEP 578) that refuses every audited operation except running the pre-compiled code, CPU/memory/file rlimits and a wall-clock timeout |
| **Socratic hint ladder** | L1 asks about the concept, L2 points to the next step, L3 shows the worked solution. **L1-L2 can never contain the answer**, including paraphrases (number words, arithmetic that evaluates to it, `75%`, `minus 3`, `r-o-t-u-t`): LLM hints that leak are swapped for the authored hint, then for a generic one |
| **Prompt-injection screening** | Learner text that tries to instruct the model ("ignore previous instructions", "mark this correct", fake `system:` lines or tags) never reaches the LLM: rubric answers fall back to the deterministic grader and hint prompts withhold it. Other learner text is sent as length-capped, delimited data. LLM rubric feedback that quotes the model answer is replaced |
| **Evidence propagation** | An answer on one skill updates linked skills over the prerequisite DAG (Jeffrey's rule on a noisy-necessity link), so a correct answer on `alg_systems` raises `alg_linear_functions` and a miss on `py_variables` lowers what is built on it. Measured in the evaluation (section 6) |
| **Tutoring loop** | LangGraph `StateGraph` with `interrupt()` for the human-in-the-loop step. Checkpointed per session id (`SqliteSaver` if installed, else `MemorySaver`). One graph run per session at a time, so a double-submitted answer is graded once |
| **Persistence** | SQLite store for learners, mastery, sessions and the attempt log. Only first attempts update BKT (the standard convention) |
| **Interfaces** | FastAPI service, interactive `socratic chat` terminal loop, and `GET /graph` to see the live graph |

## Architecture

```mermaid
flowchart LR
    subgraph Clients
        CLI["socratic chat (terminal)"]
        HTTP["REST clients"]
    end
    subgraph API["FastAPI"]
        EP["POST /sessions<br/>GET /sessions/{id}/next<br/>POST /sessions/{id}/answer<br/>GET /learners/{id}/mastery<br/>GET /graph"]
    end
    subgraph Loop["LangGraph tutoring loop (checkpointed per session)"]
        SEL[select_skill] --> GEN[generate_question] --> AWAIT["await_answer<br/>(interrupt)"] --> GR[grade] --> UPD[update_mastery]
        UPD -- wrong --> HINT[hint] --> AWAIT
        UPD -- right / ladder exhausted --> SEL
        UPD -- goal reached --> SUM[summary]
        SEL -- nothing left --> SUM
    end
    subgraph Core
        DAG[(skill_graph.yaml<br/>prerequisite DAG)]
        BKT["BKT<br/>grid search + EM"]
        POL["ZPD policy"]
        QG["Question generator"]
        BANK[(item_bank.yaml<br/>80 items)]
        SBX["Restricted sandbox"]
        GRD["Grader"]
        GUARD["Answer-leak guardrail"]
        LLM["LLMClient<br/>Claude or offline fallback"]
    end
    DB[(SQLite<br/>learners / mastery / attempts)]
    CLI --> Loop
    HTTP --> EP --> Loop
    SEL --> POL --> DAG
    POL --> BKT
    GEN --> QG --> BANK
    QG --> LLM
    QG --> SBX
    GR --> GRD --> SBX
    GRD --> LLM
    HINT --> GUARD
    HINT --> LLM
    UPD --> BKT
    UPD --> PROP["Evidence propagation<br/>(Jeffrey's rule over the DAG)"]
    PROP --> DAG
    UPD --> DB
```

### The tutoring graph (`GET /graph`)

Generated by `graph.get_graph().draw_mermaid()` on the compiled LangGraph:

```mermaid
graph TD;
	__start__([<p>__start__</p>]):::first
	select_skill(select_skill)
	generate_question(generate_question)
	await_answer(await_answer)
	grade(grade)
	update_mastery(update_mastery)
	hint(hint)
	summary(summary)
	__end__([<p>__end__</p>]):::last
	__start__ --> select_skill;
	await_answer --> grade;
	generate_question --> await_answer;
	grade --> update_mastery;
	hint --> await_answer;
	select_skill -.-> generate_question;
	select_skill -.-> summary;
	update_mastery -.-> hint;
	update_mastery -.-> select_skill;
	update_mastery -.-> summary;
	summary --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```

Routing rules (`socratic/tutor.py`, covered by `tests/test_routing.py`):

* `select_skill` goes to `summary` when the policy returns no skill or the goal is reached. Otherwise it goes to `generate_question`.
* `update_mastery` goes to `hint` when the answer is wrong and the ladder isn't exhausted (`hint_level < 3`).
  A correct answer, or a wrong answer after the worked solution, goes to `select_skill`. When every skill
  is mastered or the question budget is spent, it goes to `summary`.
* `await_answer` calls `interrupt(question)`. `POST /sessions/{id}/answer` resumes it with
  `Command(resume={"answer": ...})`, and `/hint` resumes it with `{"hint": true}`. Asking for a hint before
  answering counts as a miss for BKT.

## Quickstart

### Offline (no API key)

```bash
git clone https://github.com/krishnakm143/socratic-tutor.git
cd socratic-tutor
pip install -e ".[dev]"

python -m pytest -q              # 183 tests, fully offline (LLM_OFFLINE=1 is set by the test suite)
LLM_OFFLINE=1 python -m socratic.evaluate   # reproduces every number in this README (~20 s)
socratic chat                    # interactive tutoring in the terminal
uvicorn socratic.api:app --port 8000
```

### With Claude

```bash
cp .env.example .env             # set ANTHROPIC_API_KEY=...
export $(grep -v '^#' .env | xargs)
socratic chat --learner ana
```

With a key set, `LLMClient` uses `claude-opus-5-5` for question variants, mistake-aware hints and rubric
grading. Every call site passes a deterministic fallback, so network errors, refusals or schema drift
degrade gracefully and never crash the session.

### Durable sessions and Docker

```bash
pip install -e ".[persist]"      # adds langgraph-checkpoint-sqlite -> SqliteSaver checkpointer
docker compose up --build        # API on :8000, state in a named volume, non-root container
```

## API

```bash
# start a session (runs the graph until the first interrupt)
curl -s -X POST localhost:8000/sessions -H 'content-type: application/json' \
     -d '{"learner_id": "ana", "policy": "adaptive", "max_questions": 20}'

# the pending question (never includes the answer key)
curl -s localhost:8000/sessions/$SID/next

# answer it (resumes the graph)
curl -s -X POST localhost:8000/sessions/$SID/answer -H 'content-type: application/json' -d '{"answer": "3"}'

# ask for the next hint level without answering
curl -s -X POST localhost:8000/sessions/$SID/hint

# per-skill mastery with mastered / ready / locked status
curl -s localhost:8000/learners/ana/mastery

# the tutoring graph as mermaid, plus the skill DAG
curl -s localhost:8000/graph
curl -s localhost:8000/skills
```

### Sample output

A wrong first answer lowers the BKT estimate and sends the graph through `hint` back to `await_answer`:

```json
{
  "item_id": "var-3",
  "skill_id": "py_variables",
  "correct": false,
  "feedback": "Not quite.",
  "grading_method": "exact",
  "mastery_before": 0.4157,
  "mastery_after": 0.2515,
  "counted_for_bkt": true,
  "hint": {
    "level": 1,
    "text": "In tuple assignment, is the right-hand side fully evaluated before anything is assigned?",
    "source": "bank",
    "reveals_answer": false,
    "guardrail_blocked": []
  },
  "next_action": "retry",
  "question": { "item_id": "var-3", "attempt": 2, "hint_level": 1, "p_mastery": 0.2515, "...": "..." }
}
```

Terminal (`socratic chat`):

```
[Variables and assignment | difficulty 2 | mastery 0.42]
What does this print?
x, y = 3, 9
x, y = y, x
print(x)
> 3
  Not quite.
  mastery 0.42 -> 0.25
  hint (level 1): In tuple assignment, is the right-hand side fully evaluated before anything is assigned?
> :hint
  hint (level 2): The right side builds the tuple (y, x) using the old values. Which old value lands in x?
```

With evidence propagation on (the default), the same response also carries `propagated`: the linked
skills whose belief moved. For this miss on `py_variables` (a root of the Python branch), every skill
within three prerequisite hops of it went down, for example (excerpt of a real offline run):

```json
"propagated": {
  "py_arithmetic": {"before": 0.2008, "after": 0.048},
  "py_strings":    {"before": 0.3843, "after": 0.0919},
  "py_lists":      {"before": 0.327,  "after": 0.1031}
}
```

## Evaluation

`python -m socratic.evaluate` (seeded and deterministic; results are written to `reports/eval_results.json`).
Data: 200 synthetic learners × 20 skills = 38,126 practice events sampled from hidden ground-truth BKT
parameters (`data/ground_truth_params.json`).

### 1. BKT parameter recovery (MAE vs ground truth, 20 skills)

| method | p_init | p_learn | p_slip | p_guess | mean MAE | fit time |
|---|---|---|---|---|---|---|
| grid search | 0.037 | 0.019 | 0.019 | 0.021 | 0.024 | 7.0 s |
| EM (Baum-Welch) | 0.035 | 0.015 | 0.007 | 0.011 | **0.017** | 0.5 s |
| grid + EM | 0.035 | 0.015 | 0.007 | 0.011 | **0.017** | 2.0 s |

Pearson r between true and fitted values across skills: p_init 0.89, p_learn 0.96, p_slip 0.97,
p_guess 0.97. `p_init` is the hardest to pin down, as expected: it only shows up in the first one or two
observations of each sequence.

### 2. Predicting next-answer correctness (40 held-out learners, 7,775 predictions)

| model | AUC |
|---|---|
| **BKT (fitted on the other 160 learners)** | **0.812** |
| previous answer on the same skill | 0.737 |
| per-skill difficulty (constant per skill) | 0.599 |

On logs produced *by the tutoring policies themselves* (a harder test, because the simulator adds
prerequisite effects and ability differences that BKT doesn't model), BKT's AUC is 0.71-0.75.

### 3. Curriculum policies: questions until every skill is truly known

200 simulated learners per policy, with the same learners (same seeds) under every policy and a budget of
1,000 questions. A simulated learner learns a skill 10× more slowly while its prerequisites are unknown,
and learners vary in ability (logit-normal learning rate).

| policy | mean | median | p90 | reached full mastery | skills known after 100 Qs | adaptive saves |
|---|---|---|---|---|---|---|
| **adaptive (ZPD + DAG)** | **194.6** | 174 | **286** | **100%** | **12.8 / 20** | - |
| mastery-linear (topological order, advance on mastery) | 236.8 | 174 | 428 | 98.5% | 12.4 / 20 | 17.8% |
| linear (5 questions per skill, textbook order) | 347.3 | 284 | 641 | 96.5% | 10.0 / 20 | 44.0% |
| random (among unmastered skills) | 393.8 | 324 | 714 | 95.0% | 7.5 / 20 | 50.6% |

When a policy declared "all mastered", the share of skills the learner actually knew was 93.3% for
adaptive, 89.1% for mastery-linear, 86.6% for linear and 85.7% for random. The adaptive and mastery-linear
medians are identical. The gap is in the **tail** (p90 286 vs 428): the wheel-spinning guard catches
prerequisites that BKT wrongly marked as mastered, which mastery-linear never revisits.

### 4. Content and safety checks

| check | result |
|---|---|
| reference answers graded correct (80 items, 37 numeric, 29 exact, 12 code run in the sandbox, 2 rubric) | 100% |
| obviously wrong answers rejected | 100% |
| authored L1/L2 hints passing the leak guardrail | 100% (160/160) |
| synthetic leaky hints blocked ("The answer is X", "Try X", ...) | 100% (240/240) |

While the bank was being written, the guardrail caught a real leak: a hint for `5x - 7 = 18` mentioned
"the 5x term" when the answer is 5. The hint was rewritten. The leaky-hint set is template-generated, so
read the 100% as a regression test, not as robustness to a determined paraphrasing adversary (section 5
adds a paraphrase red-team set).

### 5. Adversarial robustness

| check | before this change | now |
|---|---|---|
| paraphrased leaky hints blocked (287 generated by `socratic/redteam.py`: number words, `6 + 6`, `75%`, `−3`, `1 2`, `r-o-t-u-t`, smart quotes, full width) | 24 / 287 (8.4%) | 287 / 287 |
| authored L1/L2 hints still allowed (false-positive check) | 160 / 160 | 160 / 160 (one hint rewritten, see below) |
| prompt-injection attempts detected (12 in `redteam.py`) | no screening | 12 / 12 |
| benign texts flagged as injection (80 reference answers + 160 hints) | - | 0 / 240 |
| sandbox escape catalogue blocked (12 in `redteam.py`) | 9 / 12 | 12 / 12 |

Read the 100% rows as regression tests, not as robustness to an open-ended adversary: the red-team and
injection sets were written alongside the fixes. The three sandbox escapes that got through before all
walk a generator's frame (`g.gi_frame.f_back.f_globals`) up into the harness: one read
`/etc/hostname`, one ran `import os` through the real `exec`, one printed the grader's hidden tests. The
new guardrail flagged one authored hint, "What is 36 divided by 4?" for `4x = 36`: it evaluates to the
answer (the old guardrail already blocked the same hint written as `36/4`), so it was rewritten to
"What number times 4 gives 36?".

### 6. Prerequisite-aware evidence propagation

Same 200 simulated learners (same seeds) for every row, budget 1,000 questions. *Brier@100* is the mean
squared error between the tutor's P(mastered) and the learner's true state over all 20 skills after 100
questions (lower is better). *False-mastered@100* counts skills the tutor believes mastered (>= 0.95)
that the learner does not know. Section 3 above is plain BKT (`off`); the live tutor defaults to `both`.

| policy | propagation | mean Qs to mastery | p90 | reached | Brier@100 | false-mastered@100 | true mastery when "done" |
|---|---|---|---|---|---|---|---|
| adaptive | off | 194.6 | 286 | 100% | 0.0456 | 0.26 | 0.933 |
| adaptive | up | 197.2 | 305 | 100% | 0.0436 | 0.18 | 0.942 |
| adaptive | down | 194.4 | 282 | 100% | 0.0179 | 0.17 | 0.939 |
| adaptive | **both** | **190.1** | 284 | 100% | **0.0139** | **0.13** | 0.939 |
| adaptive | full | 234.8 | 327 | 100% | 0.0675 | 1.08 | 0.909 |
| mastery-linear | off | 236.8 | 428 | 98.5% | 0.0532 | 0.41 | 0.891 |
| mastery-linear | **both** | **191.1** | **273** | **100%** | **0.0176** | **0.15** | 0.934 |
| random | off | 393.8 | 714 | 95.0% | 0.1396 | 0.68 | 0.857 |
| random | **both** | **377.0** | **576** | **99.5%** | 0.1128 | **0.18** | 0.919 |

(`reports/eval_results.json` has every mode for every policy.) Paired differences in mean questions,
`both` minus `off`, with 95% confidence intervals: adaptive **-4.5** (-10.9 to +1.9, not significant),
mastery-linear **-45.8** (-63.1 to -28.4), random **-16.8** (-38.1 to +4.5, not significant).

What this shows:

* The clear win is **calibration**: the tutor's beliefs about skills it has not drilled yet get much
  closer to the truth (Brier@100 down 70% for adaptive, 67% for mastery-linear, 19% for random) and it
  labels fewer unknown skills as mastered.
* The question savings are real for mastery-linear (a miss on a later skill now pulls a falsely
  mastered prerequisite back under the threshold, which is what adaptive's wheel-spinning guard does by
  hand) and within noise for adaptive.
* Two variants lose. `full` (a correct answer on a prerequisite also raises what is built on it)
  treats a prerequisite as *sufficient* evidence and inflates mastery. Up-propagation of correct
  answers *without* the matching negative update was a ratchet (lucky guesses kept raising
  prerequisites); that variant is not offered.
* The link is `P(know prerequisite | know skill) = r + (1 - r) * P(know prerequisite)` with
  `r = 0.9^distance`, up to 3 hops. A first version used a plain `0.9^distance`, which *lowered* a
  0.97 prerequisite whenever its dependent was answered correctly (in the up-only variant the adaptive
  policy then needed 39% more questions); that is
  now a regression test.
* Trade-off: with `both`, a correct answer on a prerequisite does not raise its dependents, so a skill
  pulled down by an early miss only recovers through its own evidence (or that of skills built on it).
  The simulator assumes prerequisite-gated learning (see the last design note below); on real logs the
  link strength should be fitted, not assumed.

### 7. Hardening pass: bugs found by the adversarial tests

| area | bug | fix |
|---|---|---|
| sandbox | a generator frame walk reached real builtins: read files, ran `import os`, printed hidden tests | banned frame/code attributes + runtime audit hook in the child |
| sandbox | `None` / bytes / a lone surrogate as code raised instead of returning a result | rejected with a reason |
| grading | `−8` (U+2212 minus) was graded **correct** for 8; `−3`, `.75`, `¾`, `3⁄4` were graded wrong | Unicode normalisation before parsing |
| grading | rubric answers could instruct the LLM grader; leaky LLM feedback was shown as is; a failed LLM call was reported as `rubric-llm` | injection screening, delimited prompts, feedback re-checked, honest method label |
| hints | a failed LLM hint call was labelled `source: "llm"` | labelled by where the text really came from |
| API | a lone surrogate in the JSON body turned FastAPI's 422 into a 500 | validation errors no longer echo the raw input |
| tutor | two concurrent submits were both graded and both written to the attempt log | per-session lock |
| tutor | the session summary's accuracy included earlier sessions' answers | per-session counter |
| tutor | `max_questions=0` silently fell back to the default budget | rejected |

Optimisation: the checkpointed `history` is now the last 200 answers instead of the learner's whole
log (policies only look back that far). For a learner with 5,000 past attempts, the checkpoint data
written over 30 answers went from 2.87 MB to 0.15 MB and the state snapshot from 116 KB to 6.7 KB
(one offline run with `MemorySaver`; per-answer time went from 14.5 ms to 9.2 ms in that run).

## Design decisions and trade-offs

* **BKT over Deep Knowledge Tracing.** BKT has four interpretable parameters per skill, closed-form
  updates and good calibration, and it can be fitted on small data. DKT-style models need far more
  interaction data and give up the per-skill "probability mastered" that teachers and the policy need.
  The price is no forgetting and no transfer between skills, which shows in the lower AUC on policy logs.
* **Grid search, then EM.** EM is fast but can land in local optima, and BKT is famously non-identifiable
  (a "knowledgeable guesser" vs "slipping expert"). A coarse vectorised grid gives EM a good starting
  point, and the slip/guess bounds rule out the degenerate solutions. On this data, plain EM from the
  default start already converges to the same optimum, so the evaluator reports both.
* **Stateless policies.** A policy is a pure function of (mastery, history), so the same code runs in the
  FastAPI service (history loaded from SQLite) and in the 800-episode simulator.
* **LangGraph for the loop, SQLite for the learner model.** The checkpointer owns conversation state
  (pending question, hint level, attempts). The SQLite store owns the durable learner model shared across
  sessions. The answer key lives only in the checkpointed state and never reaches the API payload.
* **Trust, but verify the LLM.** A generated question is accepted only when it can be checked
  mechanically: code questions get their answer key from execution, numeric answers must parse, and hints
  must pass the guardrail. Anything else falls back to the authored bank.
* **Guardrail in code, not in the prompt.** The prompt also tells the model not to reveal the answer, but
  enforcement is a deterministic, answer-type-aware check (numeric value equality, so `0.75` is caught for
  `3/4`; whole-word matching; solution-line matching for code; 6-gram overlap for free text).
* **Sandbox scope.** AST policy, isolated interpreter, a runtime audit hook, rlimits and a timeout are
  enough for grading short exercises in a tutoring product. **It is still not a security boundary for
  hostile multi-tenant code** (the frame-walk escape fixed in this version shows how thin a
  Python-level sandbox is). In production, run the grader worker under gVisor, nsjail or Firecracker.
* **Learner text is data.** Anything the learner types reaches an LLM only inside `<learner_answer>`
  tags, Unicode-normalised and length-capped; text that matches the injection patterns does not reach
  it at all. The patterns are a cheap first filter, not a guarantee, so the output-side guardrail
  (hints and rubric feedback re-checked for leaks) stays the real line of defence.
* **Per-session lock.** Concurrent submits for the same session are serialised in-process (a striped
  lock). With several uvicorn workers you would need the same guarantee from the database or the
  checkpointer.
* **The simulator encodes an assumption.** The policy gains depend on prerequisite-gated learning, which
  is the premise of curriculum sequencing. With `prereq_penalty=1.0` (no prerequisite effect),
  mastery-linear and adaptive should perform about the same.

## Project structure

```
socratic-tutor/
├── data/
│   ├── skill_graph.yaml          # 20-skill prerequisite DAG
│   ├── item_bank.yaml            # 80 items: numeric / exact / code / rubric, hints, worked solutions
│   ├── ground_truth_params.json  # hidden BKT params used to synthesise logs
│   ├── learner_logs.csv          # 38k synthetic practice events (200 learners)
│   └── bkt_params.json           # params fitted from the logs (used by the live tutor)
├── src/socratic/
│   ├── tutor.py        # LangGraph StateGraph, routing, checkpointer, Tutor facade
│   ├── bkt.py          # BKT inference, vectorised grid search, Baum-Welch EM, sampling
│   ├── policy.py       # adaptive ZPD, mastery-linear, linear, random
│   ├── skills.py       # DAG loading and validation, topological helpers
│   ├── questions.py    # LLM question generation with execution-verified keys
│   ├── grading.py      # numeric / exact / code / rubric graders
│   ├── sandbox.py      # restricted execution of learner code
│   ├── hints.py        # 3-level Socratic hint ladder
│   ├── guardrail.py    # answer-leak detection (paraphrase-aware) and prompt-injection screening
│   ├── propagation.py  # prerequisite-aware evidence propagation over the DAG
│   ├── redteam.py      # red-team hint set, injection attempts, sandbox escape catalogue
│   ├── textnorm.py     # Unicode normalisation for answers and hints
│   ├── store.py        # SQLite persistence
│   ├── simulate.py     # synthetic learners and data generation
│   ├── evaluate.py     # evaluation harness
│   ├── api.py          # FastAPI app
│   ├── cli.py          # `socratic` CLI (chat, serve, evaluate, simulate, graph, mastery)
│   ├── config.py       # settings and asset loading
│   └── llm.py          # Claude client with deterministic offline fallback
├── tests/              # 183 tests: routing, API, BKT recovery, sandbox, guardrail, policies, CLI,
│                       #   adversarial (escapes, unicode, paraphrase leaks, injection, LLM failures), propagation
├── reports/eval_results.json
├── Dockerfile · docker-compose.yml · Makefile · pyproject.toml
└── .github/workflows/ci.yml
```

## Roadmap

- [x] Prerequisite-aware evidence propagation (mastering `alg_systems` should raise belief in `alg_linear_functions`)
- [ ] Fit the propagation link strength from real learner logs instead of assuming 0.9
- [ ] BKT extensions: forgetting, item-difficulty slip/guess, per-learner learning-rate priors
- [ ] Spaced review of mastered skills, scheduled by predicted decay
- [x] Deterministic paraphrase-robust leak detection (number words, arithmetic, percentages, spelled-out answers) evaluated on a red-team hint set
- [ ] LLM judge plus symbolic equivalence via SymPy for leaks that need algebra (`4 + 4` is caught; an equation whose solution is the answer is not)
- [ ] gVisor/nsjail grading worker behind a queue
- [ ] Teacher dashboard: class-level mastery heatmap over the DAG
- [ ] Postgres store and `PostgresSaver` checkpointer for horizontal scaling

## License

MIT © 2026 Udit Mishra
