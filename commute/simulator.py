"""A toy commute simulator: when should you leave home to be at work by 9:00, when every morning is different?

One trip is a small discrete-event simulation:

    leave home -> street -> junction (traffic light, queue) -> highway (rush hour, maybe an accident) -> park and walk -> at work

The clock jumps from one event to the next, and a delay at one event pushes back every later one. One trip per run, no
warm-up (a terminating simulation).

Words used throughout
---------------------
decision variable   the departure time, 7:30-8:50 in 1-minute steps (81 candidates). Work starts at 9:00.
scenario            one draw of every random input (one possible morning). The departure time is not part of it.
run                 one departure time played in one scenario: one trip.
commute cost        of one run, in weighted minutes:
                        commute time reserved (leaving home -> 9:00, paid on every morning)
                      + LATE_WEIGHT x minutes late after 9:00
evaluation          the average commute cost of one departure time over a set of scenarios (Monte Carlo).
expected cost       the average over all possible scenarios: the objective to minimise.

All parameters are assumptions of a toy example. They are not fitted to traffic data (see PARAMS).
Clock times are minutes after midnight (8:10 -> 490).
"""
import numpy as np

WORK = 9 * 60                                           # work starts at 9:00
DEPART = np.arange(7 * 60 + 30, 8 * 60 + 51)           # 7:30 ... 8:50: the 81 candidate departure times
LATE_WEIGHT = 6                                         # one late minute costs as much as 6 minutes of commute time reserved

PARAMS = {
    "street": "8 min x log-normal (median 1, sigma 0.15)",
    "traffic light": "cycle 3 min, red 1.5 min; you arrive at a random point of the cycle",
    "junction queue": "extra wait = rush level x exponential (mean 2 min)",
    "rush hour": "peak at 8:15 +/- 8 min (normal), width 25 min, strength log-normal (median 1, sigma 0.4)",
    "highway": "16 min x (1 + 1.2 x strength x rush shape at the time you enter)",
    "rain": "on 25 % of mornings: street and highway x 1.3",
    "accident": "on 15 % of mornings: starts 7:30-8:50 (uniform), lasts 20-50 min (uniform); entering the highway while it "
                "lasts adds 5 min + its remaining time",
    "park and walk": "3-6 min (uniform)",
    "commute cost": f"minutes from leaving to 9:00 + {LATE_WEIGHT} x minutes late",
}


def mornings(n, seed):
    """Draw the random inputs of n scenarios (one entry per scenario).

    The same scenarios are reused for every departure time (common random numbers), so two departure times are
    always compared on the same mornings. The draw order is fixed: the same seed always gives the same scenarios.
    """
    g = np.random.default_rng(seed)
    return {"street": 8 * g.lognormal(0, 0.15, n), "phase": g.uniform(0, 3, n), "q": g.exponential(2.0, n),
            "peak": g.normal(8 * 60 + 15, 8, n), "strength": g.lognormal(0, 0.4, n),
            "rain": g.random(n) < 0.25, "acc": g.random(n) < 0.15, "acc_start": g.uniform(7 * 60 + 30, 8 * 60 + 50, n),
            "acc_len": g.uniform(20, 50, n), "walk": g.uniform(3, 6, n)}


def rush(t, peak, strength):
    """rush-hour level at clock time t: a bell around the peak, 25 min wide, scaled by the morning's strength"""
    return strength * np.exp(-((t - peak) / 25.0) ** 2)


def simulate(depart, M, log=False):
    """Play one departure time (minutes after midnight) in every scenario of M.

    Returns the arrival times at work. With log=True, also the event times:
    leave, junction, highway (entry), exit (of the highway) and work.
    """
    rain = np.where(M["rain"], 1.3, 1.0)
    t_junction = depart + M["street"] * rain                                   # event: reach the junction
    red_wait = np.maximum(0.0, 1.5 - M["phase"])                               # wait for green
    q_wait = rush(t_junction, M["peak"], M["strength"]) * M["q"]               # queue at the junction
    t_highway = t_junction + red_wait + q_wait                                 # event: enter the highway
    hw = 16 * (1 + 1.2 * rush(t_highway, M["peak"], M["strength"])) * rain
    acc_end = M["acc_start"] + M["acc_len"]
    hit = M["acc"] & (t_highway >= M["acc_start"]) & (t_highway < acc_end)     # you meet the accident only while it lasts
    hw = hw + np.where(hit, 5 + (acc_end - t_highway), 0.0)
    t_exit = t_highway + hw                                                    # event: leave the highway
    t_work = t_exit + M["walk"]                                                # event: at work
    if log:
        return t_work, {"leave": depart, "junction": t_junction, "highway": t_highway, "exit": t_exit, "work": t_work}
    return t_work


def cost(depart, arrive):
    """commute cost in weighted minutes: commute time reserved + LATE_WEIGHT x minutes late"""
    return (WORK - depart) + LATE_WEIGHT * np.maximum(0.0, arrive - WORK)


def evaluate(depart, M):
    """One evaluation (Monte Carlo): the average cost over the scenarios in M, its standard error, and every single cost."""
    c = cost(depart, simulate(depart, M))
    return float(c.mean()), float(c.std(ddof=1) / np.sqrt(len(c))), c


def typical_conditions():
    """The deterministic version: every continuous input at its mean, the light just turning green, no rain, no accident."""
    return {"street": np.array([8 * np.exp(0.15 ** 2 / 2)]), "phase": np.array([1.5]), "q": np.array([2.0]),
            "peak": np.array([8 * 60 + 15.0]), "strength": np.array([np.exp(0.4 ** 2 / 2)]), "rain": np.array([False]),
            "acc": np.array([False]), "acc_start": np.array([0.0]), "acc_len": np.array([0.0]), "walk": np.array([4.5])}


def hhmm(t):
    """minutes after midnight -> 'h:mm'"""
    t = int(round(float(t)))
    return f"{t // 60}:{t % 60:02d}"
