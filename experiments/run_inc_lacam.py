"""
run_inc_lacam.py
=================
Standalone runner for the IncrementalLaCAM* algorithm defined in
src/pycam/inc_lacam.py (run from the repo root: python experiments/run_inc_lacam.py), applied to the Moving Target Search (MTS) problem.

Reuses the environment loading / SoC bookkeeping helpers from
naive_moving_target.py so results are directly comparable with the
naive baselines, but runs completely on its own (no dependency on
run_comparison()).
"""

import pickle
import time
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]  # repo root (this file lives in experiments/)
sys.path.insert(0, str(ROOT / "naive"))  # naive_moving_target

from pycam import get_grid, get_scenario
from pycam.inc_lacam import IncrementalLaCAM

from naive_moving_target import (
    MTSResult,
    _compute_soc_and_achieved,
    _count_colocation_steps,
    _config_to_tuples,
    _tuples_to_config,
)

# ===========================================================================
# EXPERIMENT SETTINGS
# ===========================================================================
MAP_NAME = "random-32-32-10"
NUM_AGENTS = 20
MAX_STEPS = 500
TIME_LIMIT_MS_PER_STEP = 5000
TOTAL_TASK_LIMIT_MS = 300000
SEED = 0
FLG_STAR = True
VERBOSE = 0
# ===========================================================================


def run_incremental_lacam(
    grid,
    starts,
    trajectory: list,
    *,
    time_limit_ms: int,
    total_limit_ms: int,
    seed: int = 0,
    flg_star: bool = True,
    verbose: int = 0,
) -> MTSResult:
    """Runs IncrementalLaCAM* step-by-step against a moving-target trajectory."""
    total_start = time.perf_counter()
    segment_solutions = []
    segment_times_ms = []
    failed_steps = []
    full_path = [_config_to_tuples(starts)]

    planner = IncrementalLaCAM()
    current_starts = starts
    num_steps = len(trajectory)
    timeout_reached = False

    last_processed_t = 0
    for t in range(num_steps):
        current_elapsed = (time.perf_counter() - total_start) * 1000
        if current_elapsed > total_limit_ms:
            timeout_reached = True
            break

        last_processed_t = t
        goals_t = _tuples_to_config(trajectory[t])

        t0 = time.perf_counter()
        solution = planner.step(
            grid=grid,
            starts=current_starts,
            goals=goals_t,
            time_limit_ms=time_limit_ms,
            seed=seed,
            flg_star=flg_star,
            verbose=verbose,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000
        segment_times_ms.append(elapsed_ms)

        if not solution:
            failed_steps.append(t)
            segment_solutions.append(None)
            full_path.append(_config_to_tuples(current_starts))
            if verbose >= 1:
                print(f"[inc_lacam] Step {t:>5}/{num_steps}: FAILED ({elapsed_ms:.0f}ms).")
            continue

        segment_solutions.append(solution)

        # Physical agents take only one step toward the plan.
        next_positions = solution[1] if len(solution) > 1 else solution[0]
        current_starts = next_positions
        full_path.append(_config_to_tuples(current_starts))

        if verbose >= 1 and t % 50 == 0:
            print(f"[inc_lacam] Step {t:>5}/{num_steps}: Pursuit in progress... ({elapsed_ms:.1f}ms)")

    total_time_ms = (time.perf_counter() - total_start) * 1000

    soc, achieved = _compute_soc_and_achieved(full_path, trajectory)
    colocation = _count_colocation_steps(full_path, trajectory)

    return MTSResult(
        algorithm="inc_lacam",
        solution=full_path,
        segment_solutions=segment_solutions,
        segment_times_ms=segment_times_ms,
        total_time_ms=total_time_ms,
        num_target_steps=last_processed_t + 1,
        num_lacam_calls=len(segment_solutions),
        failed_steps=failed_steps,
        total_agents=len(starts.positions),
        sum_of_costs=soc,
        agents_achieved=achieved,
        total_task_timeout=timeout_reached,
        colocation_steps=colocation,
    )


if __name__ == "__main__":
    ASSETS = ROOT / "assets"

    grid = get_grid(ASSETS / f"{MAP_NAME}.map")
    starts, initial_goals = get_scenario(ASSETS / f"{MAP_NAME}.scen", NUM_AGENTS)

    with open(ASSETS / f"{MAP_NAME}_trajectory.pkl", "rb") as f:
        trajectory = pickle.load(f)

    print(f"Loaded trajectory with {len(trajectory)} configs.")
    print(f"Number of agents: {len(starts.positions)}")

    print("\n--- Sanity Check ---")
    traj_start = set(trajectory[0])
    scen_goals = set(tuple(p) for p in initial_goals.positions)
    if traj_start == scen_goals:
        print("OK — trajectory and scenario are consistent.\n")
    else:
        print("WARNING: trajectory mismatch detected!\n")

    result = run_incremental_lacam(
        grid,
        starts,
        trajectory[:MAX_STEPS],
        time_limit_ms=TIME_LIMIT_MS_PER_STEP,
        total_limit_ms=TOTAL_TASK_LIMIT_MS,
        seed=SEED,
        flg_star=FLG_STAR,
        verbose=VERBOSE,
    )

    print("=" * 65)
    print(result.summary())
    print("=" * 65)
