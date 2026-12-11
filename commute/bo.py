"""One Bayesian optimization run on the toy commute simulator (NumPy and SciPy only).

Surrogate model: a Gaussian process on the departure time (minutes).
  prior       mean PRIOR_MEAN, SD PRIOR_SD (weighted minutes) for every departure time: a stated starting belief
  kernel      squared exponential (RBF); its length scale is learned by maximum likelihood after every test,
              within LS_BOUNDS minutes
  noise       known for each test: the squared standard error of its 100-scenario average
Initial design: 3 departure times, one in each third of 7:30-8:50 (a one-dimensional Latin hypercube, seed INIT_SEED).
Acquisition function: expected improvement (the cost is minimised). Selection: the highest score; a tested departure time
is not tested again. Stopping: the evaluation budget, BUDGET tests.
Every test is evaluated on the same N_PLAN planning scenarios (seed PLAN_SEED, common random numbers).
"""
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import norm

from .simulator import DEPART, evaluate, mornings

PRIOR_MEAN, PRIOR_SD = 100.0, 25.0
LS_BOUNDS = (4.0, 80.0)
N_PLAN, PLAN_SEED = 100, 42           # planning scenarios: every evaluation of the search
N_NEW, NEW_SEED = 5000, 1000          # reference scenarios: the answer key and the final check
INIT_SEED, N_INIT, BUDGET = 11, 3, 8
X = DEPART.astype(float)              # the 81 candidates


def kernel(a, b, ls):
    return PRIOR_SD ** 2 * np.exp(-0.5 * ((np.asarray(a)[:, None] - np.asarray(b)[None, :]) / ls) ** 2)


def neg_log_likelihood(ls, xt, yt, se):
    K = kernel(xt, xt, ls) + np.diag(np.asarray(se) ** 2 + 1e-6)
    r = np.asarray(yt) - PRIOR_MEAN
    L = np.linalg.cholesky(K)
    a = np.linalg.solve(L.T, np.linalg.solve(L, r))
    return 0.5 * r @ a + np.log(np.diag(L)).sum()


def learn_length_scale(xt, yt, se):
    o = minimize_scalar(lambda q: neg_log_likelihood(np.exp(q), xt, yt, se), bounds=np.log(LS_BOUNDS), method="bounded")
    return float(np.exp(o.x))


def posterior(xt, yt, se, ls, x=X):
    """estimate (mean) and uncertainty (SD) of the expected cost at every x, given the tests so far"""
    xt, yt = np.asarray(xt, float), np.asarray(yt, float)
    if len(xt) == 0:
        return np.full(len(x), PRIOR_MEAN), np.full(len(x), PRIOR_SD)
    K = kernel(xt, xt, ls) + np.diag(np.asarray(se) ** 2 + 1e-6)
    Ks = kernel(x, xt, ls)
    m = PRIOR_MEAN + Ks @ np.linalg.solve(K, yt - PRIOR_MEAN)
    v = PRIOR_SD ** 2 - np.einsum("ij,ji->i", Ks, np.linalg.solve(K, Ks.T))
    return m, np.sqrt(np.maximum(v, 1e-9))


def expected_improvement(m, s, best):
    """E[max(best - Y, 0)] for Y ~ Normal(m, s): chance to beat the best x average gain when it does"""
    u = (best - m) / s
    return (best - m) * norm.cdf(u) + s * norm.pdf(u)


def initial_design():
    g = np.random.default_rng(INIT_SEED)
    lo, w = X[0], (X[-1] - X[0]) / N_INIT
    return [float(np.rint(lo + (i + g.random()) * w)) for i in g.permutation(N_INIT)]


def run():
    """The search. Returns the planning scenarios, the tests in order, their evaluations {time: (mean, SE)} and one
    record per round (tests so far, learned length scale, best so far, next test and its score)."""
    M = mornings(N_PLAN, PLAN_SEED)
    tests = initial_design()
    ev = {d: evaluate(d, M)[:2] for d in tests}
    rounds = []
    while True:
        yt = [ev[d][0] for d in tests]
        se = [ev[d][1] for d in tests]
        ls = learn_length_scale(tests, yt, se)
        m, s = posterior(tests, yt, se, ls)
        best = min(yt)
        a = expected_improvement(m, s, best)
        a[np.isin(X, tests)] = -1                      # a tested departure time is not tested again
        j = int(np.argmax(a))
        rounds.append({"n": len(tests), "ls": ls, "best": best, "best_at": tests[int(np.argmin(yt))],
                       "next": float(X[j]), "next_score": float(a[j])})
        if len(tests) == BUDGET:
            break
        tests.append(float(X[j]))
        ev[float(X[j])] = evaluate(float(X[j]), M)[:2]
    return M, tests, ev, rounds


def surrogate_after(n, tests, ev, ls=None):
    """the Gaussian process fitted to the first n tests (length scale learned from them, at least the first 3)"""
    k = max(n, N_INIT)
    yt = [ev[d][0] for d in tests]
    se = [ev[d][1] for d in tests]
    ls = ls or learn_length_scale(tests[:k], yt[:k], se[:k])
    m, s = posterior(tests[:n], yt[:n], se[:n], ls)
    return m, s, ls
