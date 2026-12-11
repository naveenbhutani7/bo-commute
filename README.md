# Bayesian Optimization on One Commute

This is the code behind the video **Bayesian Optimization: The Key Concepts, on One Commute** (YouTube; the link follows once it is published).

The question: **when should you leave home to be at work by 9:00, when every morning is different?**

A small simulator plays the trip on thousands of possible mornings. Bayesian optimization then searches for a good
departure time with only 8 tests. A full search of all 81 departure times on 5,000 mornings gives an answer key to
check the result against.

Every number the video states is recomputed by `reproduce.py`, and checked by the tests.

## Quick start

```bash
pip install -r requirements.txt
python reproduce.py        # prints every number, writes results/numbers.json (about 1 s)
python -m pytest           # checks each number against the value stated in the video
```

Tested with Python 3.12, NumPy 2.5 and SciPy 1.18. Results are deterministic: every random draw uses a fixed seed.

## What is in this repo

| Path | What it is |
|---|---|
| [`commute/simulator.py`](commute/simulator.py) | The toy commute simulator: the input model (random inputs of one morning) and the trip model (a small discrete-event simulation), the commute cost, and one evaluation (Monte Carlo average) |
| [`commute/bo.py`](commute/bo.py) | One Bayesian optimization run: Gaussian process, expected improvement, initial design, evaluation budget |
| [`reproduce.py`](reproduce.py) | Recomputes every number stated in the video, grouped as in the video |
| [`tests/test_video_numbers.py`](tests/test_video_numbers.py) | Each number, as the video states it, checked against the code (122 tests) |
| `results/numbers.json` | Written by `reproduce.py` |

## The model

One trip, as a chain of events. The clock jumps from one event to the next, and a delay pushes back every later event:

```
leave home → street → junction (traffic light, queue) → highway (rush hour, maybe an accident) → park and walk → at work
```

| Random input | Assumption |
|---|---|
| Street | 8 min × log-normal (σ 0.15) |
| Traffic light | cycle of 3 min, red for 1.5 min; you arrive at a random moment |
| Queue at the junction | rush level × exponential (mean 2 min) |
| Rush hour | peak at 8:15 ± 8 min, 25 min wide, strength log-normal (σ 0.4) |
| Highway | 16 min × (1 + 1.2 × rush level when you enter) |
| Rain | on 25 % of mornings: street and highway 30 % slower |
| Accident | on 15 % of mornings, 20–50 min long, starting between 7:30 and 8:50; entering the highway while it lasts adds 5 min plus its remaining time |
| Park and walk | 3–6 min |

**All parameters are assumptions of a toy example. None of them is fitted to traffic data.**

**Commute cost of one trip**, in weighted minutes:

> commute time reserved (every minute from leaving home until 9:00) + 6 × minutes late

The objective is the **expected commute cost**: the average over all possible mornings. You choose one thing, the
departure time, between 7:30 and 8:50 in 1-minute steps (81 candidates).

## Words used

| Word | Meaning here |
|---|---|
| Scenario | One possible morning: one draw of every random input. The departure time is not part of it. |
| Run | One departure time played in one scenario: one trip |
| Evaluation | The average cost of one departure time over 100 planning scenarios (seed 42). This is one test of the search. |
| Common random numbers | Every departure time meets the same 100 scenarios, so differences come from the decision, not from luck |
| Answer key | All 81 departure times on 5,000 new reference scenarios (seed 1000): 405,000 runs, affordable only because the toy model is fast |
| Evaluation budget | 8 tests (800 runs), then the search stops |

## The Bayesian optimization run

| Setting | Value |
|---|---|
| Surrogate model | Gaussian process. Prior: 100 ± 25 (SD) weighted minutes for every departure time. Squared-exponential kernel, length scale learned by maximum likelihood after every test (4–80 min). Known noise per test: the squared standard error of its evaluation. |
| Initial design | 3 tests, one in each third of 7:30–8:50 (a Latin hypercube, seed 11) |
| Acquisition function | Expected improvement: chance to beat the best so far × average gain if it does |
| Selection | The highest score. A tested departure time is not tested again. |

## Main results

| | Departure | Expected commute cost (5,000 scenarios) |
|---|---|---|
| Plan for typical conditions (every input at its average, no rain, no accident) | 8:09 | 87.4, late on 50 % of mornings |
| Bayesian optimization, best tested after 8 tests (800 runs) | 7:54 | 75.3, late on 13 % |
| Answer key, all 81 departure times (405,000 runs) | 7:52 | 75.05 |

The gap between 7:54 and 7:52 is 0.25 weighted minutes. Its standard error is 0.17, so the gap is within the noise.

The 8 tests, in order: 8:10, 7:46, 8:24 (initial design), then 7:30, 7:54, 7:56, 7:55 and 7:57.

## Notes

- The grid-time numbers (for example, "with five settings, about seven hours") use the toy model's speed measured on
  the author's machine: 73 ns per run. `reproduce.py` also prints the speed on your machine.
- The code uses only NumPy and SciPy. The Gaussian process is written out in full, so you can read every step.

## License

MIT. See [LICENSE](LICENSE).
