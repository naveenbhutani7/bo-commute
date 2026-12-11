"""Every number stated in the video, checked against the code.

Each entry: key in reproduce.compute() -> (value as stated in the video, rounding used). Strings and lists are compared
exactly (lists after rounding). If you change the simulator or the run, these tests tell you which statements of the
video no longer hold.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from reproduce import compute  # noqa: E402

VIDEO = {
    # the commute problem
    "candidates": (81, 0), "late_weight": (6, 0),
    "trip_A_arrive": ("8:56", None), "trip_A_trip": (36, 0), "trip_A_late": (0, 0), "trip_A_cost": (40, 0),
    "trip_B_arrive": ("9:10", None), "trip_B_trip": (50, 0), "trip_B_late": (10, 0), "trip_B_cost": (100, 0),
    "leave_730_trip_mean": (35.5, 1), "leave_730_arrive": ("8:06", None), "leave_730_late_share_pct": (0.1, 1),
    "valley_bottom": ("7:52", None),
    # the simulator
    "accident_share_sample_pct": (15, 0),
    "run1_rain": (True, None), "run1_street": (10.9, 1), "run1_red_wait": (0.7, 1), "run1_queue": (2.1, 1),
    "run1_enter_highway": ("8:23", None), "run1_leave_highway": ("9:07", None), "run1_arrive": ("9:13", None),
    "run1_late": (13.5, 1), "run1_cost": (131.3, 1),
    "eval_810_mean": (83.2, 1), "eval_810_sd": (52.5, 1), "eval_810_se": (5.25, 2),
    "eval_810_min": (50, 0), "eval_810_max": (308, 0), "eval_810_late_of_100": (49, 0),
    "se_with_5000": (0.7, 1), "precision_gain_50x": (7, 0),
    "running_avg_810_1": (59.5, 1), "running_avg_810_10": (73.9, 1), "running_avg_810_100": (85.1, 1),
    "running_avg_810_1000": (89.2, 1), "running_avg_810_5000": (88.3, 1), "eval_810_other_100": (79.9, 1),
    "runs_search": (800, 0), "runs_grid": (8100, 0), "runs_answer_key": (405000, 0),
    # classical vs. Bayesian
    "typical_street": (8, 0), "typical_rush_peak": ("8:15", None), "typical_plan": ("8:09", None),
    "typical_trip": (51, 0), "typical_cost": (51, 0),
    "five_days_trip_809": ([41.5, 47.7, 56.8, 59.7, 74.0], 1), "five_days_arrival_809": ([-9.5, -3.3, 5.8, 8.7, 23.0], 1),
    "five_days_cost_809": ([51.0, 51.0, 85.6, 103.5, 189.2], 1), "five_days_late_count": (3, 0),
    "five_days_trip_750": ([36.5, 47.2, 52.8, 54.6, 58.3], 1),
    "day5_accident": ("8:15-8:41", None), "day5_at_750_before_accident": (True, None),
    "plan_809_expected_cost": (87.4, 1), "plan_809_late_share_pct": (50, 0), "plan_809_late_minutes_when_late": (12.1, 1),
    "cloud_1500_late_share_pct": (51, 0),
    "stack_dry_share_pct": (70, 0), "stack_dry_avg": (66.9, 1), "stack_dry_adds": (46.8, 1),
    "stack_rain_share_pct": (23, 0), "stack_rain_avg": (115.7, 1), "stack_rain_adds": (26.4, 1),
    "stack_accident_share_pct": (7, 0), "stack_accident_avg": (196.2, 1), "stack_accident_adds": (14.2, 1),
    "trip_809_over_80_pct": (4.4, 1), "trip_809_over_80_bell_pct": (1.9, 1),
    "slopes_wrong_of_10": (5, 0), "slopes_wrong_pct_independent_300": (46, 0),
    "slopes_wrong_pct_common_random_numbers_300": (33, 0),
    "grid_runs_1_settings": (8100, 0), "grid_runs_2_settings": (656100, 0), "grid_runs_3_settings": (53144100, 0),
    "grid_1_setting_ms": (0.6, 1), "grid_5_settings_hours": (7.1, 1), "grid_10_settings_million_years": (2.8, 1),
    "noise_810_scen_11_15_late": (3, 0), "noise_810_scen_16_20_late": (-6, 0),
    # the workflow: the Bayesian optimization run
    "prior_mean": (100, 0), "prior_band_2sd": (50, 0), "lhs_slice_minutes": (27, 0), "lhs_one_per_third": (True, None),
    "tests": (["8:10", "7:46", "8:24", "7:30", "7:54", "7:56", "7:55", "7:57"], None),
    "test_costs": ([83.2, 75.9, 93.9, 90.0, 73.9, 76.9, 74.2, 77.4], 1),
    "ls_after_3": (58, 0), "next_after_3": ("7:30", None),
    "estimate_at_730_after_3": (73.4, 1), "band_2sd_at_730_after_3": (8.3, 1), "band_2sd_at_850_after_3": (19.9, 1),
    "ls_after_5": (30, 0), "best_so_far_after_5": (73.9, 1),
    "cand_A": ("7:53", None), "cand_A_estimate": (74.1, 1), "cand_A_sd": (1.3, 1), "cand_A_chance_pct": (43.5, 1),
    "cand_A_gain_if_wins": (1.0, 2), "cand_A_score": (0.44, 2),
    "cand_B": ("7:56", None), "cand_B_estimate": (74.3, 1), "cand_B_sd": (1.8, 1), "cand_B_chance_pct": (41.5, 1),
    "cand_B_gain_if_wins": (1.28, 2), "cand_B_score": (0.53, 2),
    "cand_C": ("8:50", None), "cand_C_estimate": (104.7, 1), "cand_C_sd": (16.2, 1), "cand_C_chance_pct": (2.9, 1),
    "cand_C_gain_if_wins": (6.26, 2), "cand_C_score": (0.18, 2),
    "next_after_5": ("7:56", None), "next_after_5_score": (0.53, 2),
    # key findings
    "best_tested": ("7:54", None), "best_tested_planning": (73.9, 1), "best_tested_reference": (75.3, 1),
    "best_tested_late_share_pct": (13, 0), "answer_key_best": ("7:52", None), "answer_key_best_cost": (75.05, 2),
    "gap_to_answer_key": (0.25, 2), "typical_plan_extra_per_day": (12, 0),
}


@pytest.fixture(scope="module")
def numbers():
    return compute()


def _round(v, nd):
    if isinstance(v, list):
        return [_round(x, nd) for x in v]
    if isinstance(v, (bool, str)) or nd is None:
        return v
    return round(v + 1e-9, nd) if nd else int(round(v))      # + 1e-9: 0.435 rounds to 0.44, as shown


@pytest.mark.parametrize("key", list(VIDEO))
def test_number_as_in_video(numbers, key):
    stated, nd = VIDEO[key]
    assert _round(numbers[key], nd) == stated


def test_gap_within_noise(numbers):
    """'Even with five thousand scenarios, that gap is within the noise.'"""
    assert numbers["gap_to_answer_key"] < 2 * numbers["gap_standard_error"]


def test_expected_improvement_is_chance_times_gain(numbers):
    for c in "ABC":
        assert abs(numbers[f"cand_{c}_chance_pct"] / 100 * numbers[f"cand_{c}_gain_if_wins"] - numbers[f"cand_{c}_score"]) < 1e-9
