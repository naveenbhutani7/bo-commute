"""Recompute every number that the video "Bayesian Optimization: The Key Concepts, on One Commute" states, from the
simulator and one Bayesian optimization run.

    python reproduce.py              print all numbers, grouped as in the video, and write results/numbers.json
    python -m pytest                 check them against the values stated in the video (tests/test_video_numbers.py)

Everything is deterministic: fixed seeds, common random numbers. Only the grid-time numbers use a measured speed
(RUN_NS, measured on the author's machine); this script also measures your machine's speed and prints it.
"""
import json
import time
from pathlib import Path

import numpy as np
from scipy.stats import norm

from commute import bo
from commute.simulator import (DEPART, LATE_WEIGHT, WORK, cost, evaluate, hhmm, mornings, rush, simulate,
                               typical_conditions)

RUN_NS = 73.1          # toy-model speed used in the video: ns per run (81 x 100 runs in 0.59 ms, median of 200 repeats)


def one(M, j):
    """scenario j of M on its own"""
    return {k: v[j:j + 1] for k, v in M.items()}


def kinds_at(depart, Mn):
    """split scenarios by kind for one departure time: dry with light / typical / heavy rush (terciles of the rush
    strength among dry days without an accident), rain (no accident met), accident met on the highway"""
    t, ev = simulate(depart, Mn, log=True)
    hit = Mn["acc"] & (ev["highway"] >= Mn["acc_start"]) & (ev["highway"] < Mn["acc_start"] + Mn["acc_len"])
    rain = Mn["rain"] & ~hit
    dry = ~Mn["rain"] & ~hit
    q = np.quantile(Mn["strength"][dry], [1 / 3, 2 / 3])
    S = Mn["strength"]
    five = [dry & (S < q[0]), dry & (S >= q[0]) & (S < q[1]), dry & (S >= q[1]), rain, hit]
    return t, hit, rain, dry, five


def compute():
    N = {}
    Mp = mornings(bo.N_PLAN, bo.PLAN_SEED)            # 100 planning scenarios
    Mn = mornings(bo.N_NEW, bo.NEW_SEED)              # 5,000 reference scenarios

    # ── the commute problem ──────────────────────────────────────────────────────────────────────────────────────
    N["candidates"] = len(DEPART)
    N["late_weight"] = LATE_WEIGHT
    # two trips that both leave at 8:20 (planning scenarios 8 and 6), arrival in whole minutes
    for name, j in (("trip_A", 7), ("trip_B", 5)):
        arr = float(np.rint(simulate(500.0, one(Mp, j))[0]))
        N[f"{name}_arrive"] = hhmm(arr)
        N[f"{name}_trip"] = arr - 500
        N[f"{name}_late"] = max(0.0, arr - WORK)
        N[f"{name}_cost"] = float(cost(500.0, arr))
    # the trade-off on 5,000 scenarios: expected cost of every departure time (this is also the answer key)
    key = np.array([cost(d, simulate(float(d), Mn)).mean() for d in DEPART])
    a730 = simulate(450.0, Mn)
    N["leave_730_trip_mean"] = float((a730 - 450).mean())
    N["leave_730_arrive"] = hhmm(450 + (a730 - 450).mean())
    N["leave_730_wait_before_9"] = float(WORK - (450 + (a730 - 450).mean()))
    N["leave_730_late_share_pct"] = float(100 * (a730 > WORK).mean())
    N["valley_bottom"] = hhmm(DEPART[int(np.argmin(key))])

    # ── the simulator ─────────────────────────────────────────────────────────────────────────────────────────────
    N["rain_share_sample_pct"] = float(100 * Mn["rain"].mean())
    N["accident_share_sample_pct"] = float(100 * Mn["acc"].mean())
    # one run: leave 8:10 in planning scenario 1
    t, ev = simulate(490.0, one(Mp, 0), log=True)
    red = float(max(0.0, 1.5 - Mp["phase"][0]))
    N["run1_rain"] = bool(Mp["rain"][0])
    N["run1_street"] = float(ev["junction"][0] - 490)
    N["run1_red_wait"] = red
    N["run1_queue"] = float(ev["highway"][0] - ev["junction"][0] - red)
    N["run1_enter_highway"] = hhmm(np.floor(ev["highway"][0]))
    N["run1_leave_highway"] = hhmm(np.floor(ev["exit"][0]))
    N["run1_arrive"] = hhmm(np.floor(t[0]))
    N["run1_late"] = float(t[0] - WORK)
    N["run1_cost"] = float(cost(490.0, t[0]))
    # one evaluation of 8:10 on the 100 planning scenarios
    m, se, c = evaluate(490.0, Mp)
    N["eval_810_mean"] = m
    N["eval_810_sd"] = float(c.std(ddof=1))
    N["eval_810_se"] = se
    N["eval_810_min"] = float(c.min())
    N["eval_810_max"] = float(c.max())
    N["eval_810_late_of_100"] = int((simulate(490.0, Mp) > WORK).sum())
    N["se_with_5000"] = float(c.std(ddof=1) / np.sqrt(5000))
    N["precision_gain_50x"] = float(np.sqrt(50))
    # running average of 8:10 over the reference scenarios, and another set of 100 scenarios (seed 7)
    cn = cost(490.0, simulate(490.0, Mn))
    ra = np.cumsum(cn) / np.arange(1, len(cn) + 1)
    for n in (1, 10, 100, 1000, 5000):
        N[f"running_avg_810_{n}"] = float(ra[n - 1])
    N["eval_810_other_100"] = evaluate(490.0, mornings(100, 7))[0]
    # runs, evaluations, search
    N["runs_search"] = bo.BUDGET * bo.N_PLAN
    N["runs_grid"] = len(DEPART) * bo.N_PLAN
    N["runs_answer_key"] = len(DEPART) * bo.N_NEW

    # ── classical vs. Bayesian ────────────────────────────────────────────────────────────────────────────────────
    A = typical_conditions()
    det = float(next(d for d in DEPART if simulate(float(d), A)[0] > WORK) - 1)   # latest departure on time on a typical day
    N["typical_street"] = float(A["street"][0])
    N["typical_rush_peak"] = hhmm(A["peak"][0])
    N["typical_plan"] = hhmm(det)
    N["typical_trip"] = float(simulate(det, A)[0] - det)
    N["typical_cost"] = float(cost(det, simulate(det, A))[0])
    t, hit, rain, dry, five = kinds_at(det, Mn)
    c = cost(det, t)
    idx = []
    for k, msk in enumerate(five):
        w = np.where(msk)[0]
        idx.append(int(w[np.argsort((t - det)[w])[len(w) // 2]]))   # the median trip of each kind
    N["five_days_trip_809"] = [float(t[j] - det) for j in idx]
    N["five_days_arrival_809"] = [float(t[j] - WORK) for j in idx]
    N["five_days_cost_809"] = [float(c[j]) for j in idx]
    N["five_days_late_count"] = int(sum(t[j] > WORK for j in idx))
    N["five_days_trip_750"] = [float(simulate(470.0, one(Mn, j))[0] - 470) for j in idx]
    j5 = idx[4]
    N["day5_accident"] = f"{hhmm(round(Mn['acc_start'][j5]))}-{hhmm(round(Mn['acc_start'][j5] + Mn['acc_len'][j5]))}"
    N["day5_at_750_before_accident"] = bool(simulate(470.0, one(Mn, j5), log=True)[1]["highway"][0] < Mn["acc_start"][j5])
    N["plan_809_expected_cost"] = float(c.mean())
    N["plan_809_late_share_pct"] = float(100 * (t > WORK).mean())
    N["plan_809_late_minutes_when_late"] = float((t - WORK)[t > WORK].mean())
    cloud = np.random.default_rng(0).choice(len(t), 1500, replace=False)
    N["cloud_1500_late_share_pct"] = float(100 * (t[cloud] > WORK).mean())
    for name, msk in (("dry", dry), ("rain", rain), ("accident", hit)):
        N[f"stack_{name}_share_pct"] = float(100 * msk.mean())
        N[f"stack_{name}_avg"] = float(c[msk].mean())
        N[f"stack_{name}_adds"] = float(msk.mean() * c[msk].mean())
    trip = t - det
    N["trip_809_mean"] = float(trip.mean())
    N["trip_809_over_80_pct"] = float(100 * (trip > 80).mean())
    N["trip_809_over_80_bell_pct"] = float(100 * (1 - norm.cdf((80 - trip.mean()) / trip.std())))
    # noisy slopes: 11 departure times 7:50-8:00, slopes between neighbours vs the answer key
    gx = np.arange(470, 481)
    true_sign = np.sign(np.diff(key[gx - DEPART[0]]))
    ev_ind = np.array([evaluate(float(x), mornings(100, 200 + k))[0] for k, x in enumerate(gx)])
    N["slopes_wrong_of_10"] = int((np.sign(np.diff(ev_ind)) != true_sign).sum())
    ind, crn = [], []
    for rep in range(300):
        e1 = np.array([evaluate(float(x), mornings(100, 10000 + rep * 20 + k))[0] for k, x in enumerate(gx)])
        Mc = mornings(100, 50000 + rep)
        e2 = np.array([evaluate(float(x), Mc)[0] for x in gx])
        ind.append((np.sign(np.diff(e1)) != true_sign).mean())
        crn.append((np.sign(np.diff(e2)) != true_sign).mean())
    N["slopes_wrong_pct_independent_300"] = float(100 * np.mean(ind))
    N["slopes_wrong_pct_common_random_numbers_300"] = float(100 * np.mean(crn))
    # highway time on a typical day is a curve, not a line
    x = np.arange(450, 561, 1.0)
    hw = 16 * (1 + 1.2 * rush(x, A["peak"][0], A["strength"][0]))
    N["highway_typical_max_over_min"] = float(hw.max() / hw.min())
    # grid search cost: 81 values per setting, 100 scenarios per test, at RUN_NS per run
    yr = 365.25 * 86400
    for k in (1, 2, 3, 4, 5, 10):
        N[f"grid_runs_{k}_settings"] = 100 * 81 ** k
    N["grid_1_setting_ms"] = 100 * 81 * RUN_NS * 1e-6
    N["grid_5_settings_hours"] = 100 * 81 ** 5 * RUN_NS * 1e-9 / 3600
    N["grid_10_settings_million_years"] = 100 * 81 ** 10 * RUN_NS * 1e-9 / yr / 1e6
    reps = []
    for _ in range(50):
        t0 = time.perf_counter()
        [simulate(float(d), Mp) for d in DEPART]
        reps.append(time.perf_counter() - t0)
    print(f"this machine: {np.median(reps) / (81 * 100) * 1e9:.0f} ns per run (the video uses {RUN_NS} ns)")
    # variability, noise, uncertainty: 20 planning scenarios; two averages of 5 at 8:10 (scenarios 11-15, 16-20)
    a = simulate(490.0, {k: v[:20] for k, v in Mp.items()}) - WORK
    N["noise_810_scen_11_15_late"] = float(a[10:15].mean())
    N["noise_810_scen_16_20_late"] = float(a[15:20].mean())

    # ── the workflow: one Bayesian optimization run ───────────────────────────────────────────────────────────────
    M, tests, ev, rounds = bo.run()
    N["prior_mean"] = bo.PRIOR_MEAN
    N["prior_band_2sd"] = 2 * bo.PRIOR_SD
    N["lhs_slice_minutes"] = (bo.X[-1] - bo.X[0]) / bo.N_INIT
    N["lhs_one_per_third"] = sorted(int((t - 450) // (80 / 3)) for t in tests[:3]) == [0, 1, 2]
    N["tests"] = [hhmm(t) for t in tests]
    N["test_costs"] = [ev[t][0] for t in tests]
    N["ls_after_3"] = rounds[0]["ls"]
    N["next_after_3"] = hhmm(rounds[0]["next"])
    m3, s3, _ = bo.surrogate_after(3, tests, ev)
    N["band_2sd_at_730_after_3"] = float(2 * s3[0])
    N["estimate_at_730_after_3"] = float(m3[0])
    N["band_2sd_at_850_after_3"] = float(2 * s3[-1])
    m5, s5, ls5 = bo.surrogate_after(5, tests, ev)
    N["ls_after_5"] = ls5
    best = min(ev[t][0] for t in tests[:5])
    N["best_so_far_after_5"] = best
    e = bo.expected_improvement(m5, s5, best)
    e[np.isin(bo.X, tests[:5])] = 0
    for name, c_ in (("A", 473.0), ("B", float(bo.X[int(np.argmax(e))])), ("C", 530.0)):
        i = int(np.argmin(abs(bo.X - c_)))
        p = float(norm.cdf((best - m5[i]) / s5[i]))
        N[f"cand_{name}"] = hhmm(c_)
        N[f"cand_{name}_estimate"] = float(m5[i])
        N[f"cand_{name}_sd"] = float(s5[i])
        N[f"cand_{name}_chance_pct"] = 100 * p
        N[f"cand_{name}_gain_if_wins"] = float(e[i]) / p
        N[f"cand_{name}_score"] = float(e[i])
    N["next_after_5"] = hhmm(rounds[2]["next"])
    N["next_after_5_score"] = rounds[2]["next_score"]

    # ── key findings ─────────────────────────────────────────────────────────────────────────────────────────────
    bt = min(tests, key=lambda d: ev[d][0])
    ab = float(DEPART[int(np.argmin(key))])
    cb = cost(bt, simulate(bt, Mn))
    ca = cost(ab, simulate(ab, Mn))
    N["best_tested"] = hhmm(bt)
    N["best_tested_planning"] = ev[bt][0]
    N["best_tested_reference"] = float(cb.mean())
    N["best_tested_late_share_pct"] = float(100 * (simulate(bt, Mn) > WORK).mean())
    N["answer_key_best"] = hhmm(ab)
    N["answer_key_best_cost"] = float(ca.mean())
    N["gap_to_answer_key"] = float(cb.mean() - ca.mean())
    N["gap_standard_error"] = float((cb - ca).std(ddof=1) / np.sqrt(len(cb)))
    N["typical_plan_extra_per_day"] = N["plan_809_expected_cost"] - N["best_tested_reference"]
    return N


def main():
    N = compute()
    out = Path(__file__).parent / "results" / "numbers.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(N, indent=1))
    w = max(len(k) for k in N)
    for k, v in N.items():
        if isinstance(v, float):
            v = round(v, 3)
        elif isinstance(v, list):
            v = [round(x, 2) if isinstance(x, float) else x for x in v]
        print(f"{k:<{w}}  {v}")
    print(f"\nwritten {out}")


if __name__ == "__main__":
    main()
