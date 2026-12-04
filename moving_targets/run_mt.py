"""Run LaCAM for moving targets on a MovingAI instance (.map + .scen).

Targets start at the scenario's goal cells. Their trajectory is either loaded
from a pickle (--traj, e.g. from generate_moving_targets.py) or generated here.

Examples (from the py-lacam repo root):
    python moving_targets/run_mt.py -N 20
    python moving_targets/run_mt.py -m assets/my.map -i assets/my.scen -N 10 --gif out.gif
    python moving_targets/run_mt.py -N 20 --traj assets/random-32-32-10_trajectory.pkl
    python moving_targets/run_mt.py -N 20 --inc-ms 200        # 200 ms improvement per step
    python moving_targets/run_mt.py -N 20 --refine-iters 200  # deterministic budget
    python moving_targets/run_mt.py -N 20 --scratch           # re-plan from scratch
"""

from __future__ import annotations

import argparse
import csv
import os
import pickle
import random
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from pycam import get_grid, get_scenario  # noqa: E402

from generate_moving_targets import check_collisions, generate_moving_targets  # noqa: E402
from lacam_mt import LaCAMMovingTargets, MTResult, is_valid_mt_result  # noqa: E402


def make_instance(map_file, scen_file, num_agents, steps, seed, traj_file=None):
    """Grid, agent starts and target trajectory (reproducible for a given seed)."""
    grid = get_grid(map_file)
    starts, initial_goals = get_scenario(scen_file, num_agents)
    if traj_file:
        with open(traj_file, "rb") as f:
            traj = pickle.load(f)
        traj = [tuple(c)[:num_agents] for c in traj]  # first N targets
    else:
        random.seed(seed)  # the generator uses python's random
        traj = [tuple(c) for c in generate_moving_targets(grid, initial_goals, steps=steps)]
    return grid, list(starts.positions), traj


def save_gif(grid, res: MTResult, filename, fps=6):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    n = len(res.agent_traj[0])
    cmap = plt.get_cmap("tab20", max(n, 1))
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(~grid, cmap="Greys", origin="upper")
    ax.set_xticks([]), ax.set_yticks([])
    ag = ax.scatter([], [], s=55, marker="o", edgecolors="k", linewidths=0.5)  # agents
    tg = ax.scatter([], [], s=110, marker="*", edgecolors="k", linewidths=0.5)  # targets
    title = ax.set_title("")

    def frame(t):
        on = [i for i in range(n) if res.active[max(t - 1, 0)][i]]
        A, T = res.agent_traj[t], res.target_traj[t]
        ag.set_offsets([(A[i][1], A[i][0]) for i in on] or np.empty((0, 2)))
        ag.set_color([cmap(i) for i in on])
        tg.set_offsets([(T[i][1], T[i][0]) for i in on] or np.empty((0, 2)))
        tg.set_color([cmap(i) for i in on])
        title.set_text(f"t={t}   agents left: {sum(res.active[t])}/{n}")
        return ag, tg, title

    FuncAnimation(fig, frame, frames=len(res.agent_traj)).save(filename, writer=PillowWriter(fps=fps))
    plt.close(fig)


def main():
    root = HERE.parent
    p = argparse.ArgumentParser()
    p.add_argument("-m", "--map-file", default=root / "assets" / "random-32-32-10.map")
    scen = root / "assets" / "random-32-32-10-random-1.scen"
    if not scen.exists():
        scen = root / "assets" / "random-32-32-10.scen"  # alternative name
    p.add_argument("-i", "--scen-file", default=scen)
    p.add_argument("-N", "--num-agents", type=int, default=20)
    p.add_argument("--traj", default=None, help="pickled target trajectory [t][i]")
    p.add_argument("--max-steps", type=int, default=1000)
    p.add_argument("--inc-ms", "--step-ms", dest="step_ms", type=float, default=50.0,
                   help="time [ms] LaCAM* keeps improving the plan in every step after the "
                        "first plan (= step_time_ms in lacam_mt.py; 0 = first plan only)")
    p.add_argument("--refine-iters", type=int, default=None,
                   help="budget in iterations instead of time (deterministic; sets --step-ms off)")
    p.add_argument("--scratch", action="store_true", help="re-plan from scratch every step (baseline)")
    p.add_argument("--max-expansions", type=int, default=100_000)
    p.add_argument("-s", "--seed", type=int, default=0)
    p.add_argument("--save-traj", default=None, help="pickle the target trajectory used")
    p.add_argument("--gif", default=None)
    p.add_argument("--csv", default=str(root / "results" / "mt_benchmark_results.csv"),
                   help="results file (appended; default: results/ in the repo root)")
    p.add_argument("-v", "--verbose", type=int, default=0)
    a = p.parse_args()

    grid, starts, traj = make_instance(a.map_file, a.scen_file, a.num_agents,
                                       a.max_steps, a.seed, a.traj)
    ok, msg = check_collisions(traj)
    assert ok, f"target trajectory: {msg}"
    if a.save_traj:
        with open(a.save_traj, "wb") as f:
            pickle.dump(traj, f)

    solver = LaCAMMovingTargets(
        grid, starts, traj,
        step_time_ms=None if a.refine_iters is not None else a.step_ms,
        step_refine_iters=a.refine_iters,
        reuse_search=not a.scratch,
        max_expansions_per_step=a.max_expansions,
        seed=a.seed, verbose=a.verbose,
    )
    res = solver.run(max_steps=a.max_steps)

    print(f"status      : {res.status}")  # SOLVED / NO_SOLUTION / SEARCH_LIMIT / MAX_STEPS
    print(f"captured    : {res.num_captured}/{len(starts)}")
    print(f"makespan    : {res.makespan}   sum of capture times: {res.sum_of_costs}")
    print(f"nodes       : {res.nodes_generated}   inner-loop iterations: {sum(res.expansions)}")
    is_valid = is_valid_mt_result(grid, starts, res)  # independent check
    print(f"valid       : {is_valid}")
    if a.gif:
        save_gif(grid, res, a.gif)
        print(f"gif         : {a.gif}")

    # append this run to the CSV (header written once)
    row = {
        "map": Path(a.map_file).name,
        "scenario": Path(a.scen_file).name,
        "N": a.num_agents,
        "seed": a.seed,
        "inc_ms": "" if a.refine_iters is not None else a.step_ms,
        "status": res.status,
        "captured": res.num_captured,
        "makespan": res.makespan,
        "sum_of_capture_times": res.sum_of_costs,
        "nodes": res.nodes_generated,
        "inner_loop_iterations": sum(res.expansions),
        "valid": is_valid,
        "version": "scratch" if a.scratch else "lacam_star_incremental",
    }
    os.makedirs(os.path.dirname(os.path.abspath(a.csv)), exist_ok=True)
    new_file = not os.path.isfile(a.csv)
    with open(a.csv, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=row.keys())
        if new_file:
            w.writeheader()
        w.writerow(row)


if __name__ == "__main__":
    main()
