"""Bayesian Knowledge Tracing (Corbett & Anderson, 1995).

A two-state hidden Markov model per skill: the learner either knows the skill
(state 1) or not (state 0). Four parameters:

    p_init   P(L0)  prior probability the skill is already known
    p_learn  P(T)   probability of transitioning unknown -> known after a practice opportunity
    p_slip   P(S)   P(incorrect | known)
    p_guess  P(G)   P(correct | unknown)

Fitting is done with a vectorised grid search over the log-likelihood (robust
to local optima) followed by Baum-Welch EM refinement. Slip and guess are
bounded below 0.5 to rule out the degenerate "knowing makes you worse"
solutions BKT is known for.
"""
from __future__ import annotations

import itertools
from dataclasses import asdict, dataclass

import numpy as np

EPS = 1e-6
MAX_SG = 0.45  # identifiability bound on slip / guess


@dataclass(frozen=True)
class BKTParams:
    p_init: float = 0.2
    p_learn: float = 0.15
    p_slip: float = 0.1
    p_guess: float = 0.2

    def as_dict(self) -> dict[str, float]:
        return {k: round(v, 4) for k, v in asdict(self).items()}

    @classmethod
    def from_dict(cls, d: dict) -> BKTParams:
        return cls(**{k: float(d[k]) for k in ("p_init", "p_learn", "p_slip", "p_guess")})


# --------------------------------------------------------------------- inference
def predict_correct(p_known: float, params: BKTParams) -> float:
    """P(next answer correct | current mastery estimate)."""
    return p_known * (1 - params.p_slip) + (1 - p_known) * params.p_guess


def posterior(p_known: float, correct: bool, params: BKTParams) -> float:
    """P(known | observation), before the learning transition."""
    if correct:
        num = p_known * (1 - params.p_slip)
        den = num + (1 - p_known) * params.p_guess
    else:
        num = p_known * params.p_slip
        den = num + (1 - p_known) * (1 - params.p_guess)
    return num / max(den, EPS)


def update(p_known: float, correct: bool, params: BKTParams) -> float:
    """Full BKT step: condition on the observation, then apply the learning transition."""
    post = posterior(p_known, correct, params)
    return post + (1 - post) * params.p_learn


def trace(observations: list[int], params: BKTParams) -> tuple[list[float], list[float]]:
    """Return (predicted P(correct) before each step, mastery after each step)."""
    p = params.p_init
    preds, masteries = [], []
    for obs in observations:
        preds.append(predict_correct(p, params))
        p = update(p, bool(obs), params)
        masteries.append(p)
    return preds, masteries


# ---------------------------------------------------------------------- fitting
def _pad(sequences: list[list[int]]) -> tuple[np.ndarray, np.ndarray]:
    sequences = [s for s in sequences if len(s) > 0]
    if not sequences:
        raise ValueError("need at least one non-empty sequence")
    t_max = max(len(s) for s in sequences)
    obs = np.zeros((len(sequences), t_max), dtype=float)
    mask = np.zeros_like(obs, dtype=bool)
    for i, seq in enumerate(sequences):
        obs[i, : len(seq)] = seq
        mask[i, : len(seq)] = True
    return obs, mask


def _loglik_grid(obs: np.ndarray, mask: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Vectorised forward algorithm. grid: (P, 4) -> log-likelihood (P,)."""
    l0, t, s, g = (grid[:, i : i + 1] for i in range(4))  # each (P, 1)
    p = np.repeat(l0, obs.shape[0], axis=1)  # (P, N)
    ll = np.zeros(grid.shape[0])
    for step in range(obs.shape[1]):
        o = obs[:, step][None, :]
        m = mask[:, step][None, :]
        p_correct = p * (1 - s) + (1 - p) * g
        lik = np.where(o == 1, p_correct, 1 - p_correct)
        ll += np.where(m, np.log(np.clip(lik, EPS, 1)), 0).sum(axis=1)
        post = np.where(
            o == 1, p * (1 - s) / np.clip(p_correct, EPS, 1), p * s / np.clip(1 - p_correct, EPS, 1)
        )
        p = np.where(m, post + (1 - post) * t, p)
    return ll


def log_likelihood(sequences: list[list[int]], params: BKTParams) -> float:
    obs, mask = _pad(sequences)
    grid = np.array([[params.p_init, params.p_learn, params.p_slip, params.p_guess]])
    return float(_loglik_grid(obs, mask, grid)[0])


def fit_grid(sequences: list[list[int]], resolution: int = 9) -> tuple[BKTParams, float]:
    obs, mask = _pad(sequences)
    l0 = np.linspace(0.05, 0.9, resolution)
    t = np.linspace(0.02, 0.5, resolution)
    s = np.linspace(0.02, MAX_SG - 0.05, max(resolution - 2, 3))
    g = np.linspace(0.02, MAX_SG - 0.05, max(resolution - 2, 3))
    grid = np.array(list(itertools.product(l0, t, s, g)))
    best_ll, best = -np.inf, grid[0]
    for chunk in np.array_split(grid, max(1, len(grid) // 2000)):
        ll = _loglik_grid(obs, mask, chunk)
        idx = int(np.argmax(ll))
        if ll[idx] > best_ll:
            best_ll, best = float(ll[idx]), chunk[idx]
    return BKTParams(*map(float, best)), best_ll


def fit_em(
    sequences: list[list[int]],
    init: BKTParams | None = None,
    max_iter: int = 200,
    tol: float = 1e-5,
) -> tuple[BKTParams, float, int]:
    """Baum-Welch EM for the 2-state BKT HMM (no forgetting). Returns (params, loglik, iterations)."""
    obs, mask = _pad(sequences)
    n, t_max = obs.shape
    params = init or BKTParams()
    prev_ll = -np.inf
    it = 0
    for it in range(1, max_iter + 1):  # noqa: B007 - returned after the loop
        l0, tr, sl, gu = params.p_init, params.p_learn, params.p_slip, params.p_guess
        emit1 = np.where(obs == 1, 1 - sl, sl)  # P(obs | known)
        emit0 = np.where(obs == 1, gu, 1 - gu)  # P(obs | unknown)
        # forward (scaled)
        alpha = np.zeros((n, t_max, 2))
        scale = np.ones((n, t_max))
        a = np.stack([(1 - l0) * emit0[:, 0], l0 * emit1[:, 0]], axis=1)
        scale[:, 0] = a.sum(axis=1)
        alpha[:, 0] = a / scale[:, 0:1]
        for k in range(1, t_max):
            prev = alpha[:, k - 1]
            pred0 = prev[:, 0] * (1 - tr)
            pred1 = prev[:, 0] * tr + prev[:, 1]
            a = np.stack([pred0 * emit0[:, k], pred1 * emit1[:, k]], axis=1)
            c = a.sum(axis=1)
            live = mask[:, k]
            scale[:, k] = np.where(live, c, 1.0)
            alpha[:, k] = np.where(live[:, None], a / np.clip(c, EPS, None)[:, None], prev)
        ll = float(np.log(np.clip(scale, EPS, None))[mask].sum())
        # backward (scaled with the same constants)
        beta = np.ones((n, t_max, 2))
        for k in range(t_max - 2, -1, -1):
            live = mask[:, k + 1]
            nb = beta[:, k + 1]
            e0, e1 = emit0[:, k + 1], emit1[:, k + 1]
            b0 = (1 - tr) * e0 * nb[:, 0] + tr * e1 * nb[:, 1]
            b1 = e1 * nb[:, 1]
            b = np.stack([b0, b1], axis=1) / scale[:, k + 1 : k + 2]
            beta[:, k] = np.where(live[:, None], b, 1.0)
        gamma = alpha * beta
        gamma /= np.clip(gamma.sum(axis=2, keepdims=True), EPS, None)
        gamma *= mask[:, :, None]
        # expected 0 -> 1 transitions
        xi01 = np.zeros((n, t_max - 1))
        for k in range(t_max - 1):
            live = mask[:, k + 1]
            num = alpha[:, k, 0] * tr * emit1[:, k + 1] * beta[:, k + 1, 1] / scale[:, k + 1]
            xi01[:, k] = np.where(live, num, 0.0)
        from_unknown = (gamma[:, :-1, 0] * mask[:, 1:]).sum()
        new = BKTParams(
            p_init=float(np.clip(gamma[:, 0, 1].mean(), 0.01, 0.99)),
            p_learn=float(np.clip(xi01.sum() / max(from_unknown, EPS), 0.005, 0.99)),
            p_slip=float(
                np.clip((gamma[:, :, 1] * (1 - obs)).sum() / max(gamma[:, :, 1].sum(), EPS), 0.001, MAX_SG)
            ),
            p_guess=float(
                np.clip((gamma[:, :, 0] * obs).sum() / max(gamma[:, :, 0].sum(), EPS), 0.001, MAX_SG)
            ),
        )
        params = new
        if abs(ll - prev_ll) < tol:
            break
        prev_ll = ll
    return params, log_likelihood(sequences, params), it


def fit(sequences: list[list[int]], method: str = "grid+em") -> BKTParams:
    """Fit BKT parameters for one skill. method in {"grid", "em", "grid+em"}."""
    if method == "grid":
        return fit_grid(sequences)[0]
    if method == "em":
        return fit_em(sequences)[0]
    if method == "grid+em":
        start, _ = fit_grid(sequences, resolution=7)
        return fit_em(sequences, init=start)[0]
    raise ValueError(f"unknown method {method!r}")


# -------------------------------------------------------------------- synthesis
def sample_sequence(params: BKTParams, length: int, rng: np.random.Generator) -> list[int]:
    """Generate one learner's observation sequence from the true generative model."""
    known = rng.random() < params.p_init
    out = []
    for _ in range(length):
        p_correct = (1 - params.p_slip) if known else params.p_guess
        out.append(int(rng.random() < p_correct))
        if not known and rng.random() < params.p_learn:
            known = True
    return out
