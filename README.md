# py-lacam-pibt — Moving Target Search with LaCAM\*

Multi-agent pathfinding where every agent chases its own **moving target**.
The core is an incremental LaCAM\* (based on lacam3) that keeps its search between
timesteps, compared against two naive baselines that re-use a classic LaCAM planner.

Built on [kei18/py-lacam](https://github.com/kei18/py-lacam), branch `pibt`
(a simple LaCAM\* with vanilla [PIBT](https://kei18.github.io/pibt2/), as in the
[AAAI-23](https://kei18.github.io/lacam) paper; see also
[IJCAI-23](https://kei18.github.io/lacam2) and [AAMAS-24](https://kei18.github.io/lacam3/)).

![](./moving_targets/demo_mt.gif)

## Problem

- N agents, each paired 1-to-1 with a target; targets move along a collision-free trajectory.
- **Capture:** after the agents' k-th move, agent i has caught its target if it stands where
  the target was (it stepped onto it) or where the target moves to (the target stepped onto it).
  The agent and its target then **vanish**: the agent no longer moves and blocks no one.
- A run ends when every agent has caught its target.
  **SOC** = sum of capture times, **makespan** = time of the last capture.

## Setup

This repository uses [uv](https://github.com/astral-sh/uv):

```sh
uv sync --all-extras
```

### Maps and scenarios (not in git)

`.map`, `.scen` and `.pkl` files under `assets/` are git-ignored. To get them:

1. Download the maps and the random scenarios from the
   [MovingAI MAPF benchmarks](https://movingai.com/benchmarks/mapf/index.html)
   (`mapf-map.zip`, `mapf-scen-random.zip`).
2. Put each `<map>.map` in `assets/`, and its scenarios in `assets/<map>.map-scen-random/`.
   The experiments use `empty-32-32`, `maze-32-32-2`, `maze-32-32-4`, `random-32-32-10`,
   `room-64-64-8`, `room-64-64-16`, `warehouse-10-20-10-2-1`, `warehouse-10-20-10-2-2`.
3. Small test instances: `uv run python tools/generate_small_instances.py` (→ `assets/small/`).
4. Target trajectories are generated on the fly (seeded). A fixed one can be saved with
   `run_mt.py --save-traj <file>.pkl` and replayed with `--traj`.

## Project structure

| Folder | Content |
|---|---|
| `src/pycam/` | The `pycam` package: classic LaCAM / LaCAM\* (`lacam.py`), PIBT, distance tables, map/scen utilities; plus an earlier incremental version (`inc_lacam.py`, `lacam_inc_core.py`) |
| `moving_targets/` | **The main algorithm** and its tools and tests (below) |
| `naive/` | The naive baselines (`naive_moving_target.py`) |
| `experiments/` | Benchmarks comparing the algorithms |
| `gui/` | Interactive web visualiser (`gui.py`) and the classic-MAPF runner (`app.py`) |
| `tools/` | Helpers: small-instance generator, trajectory collision check |
| `assets/` | Maps, scenarios, trajectories (local only), GIFs |
| `notebooks/` | Demo notebook |
| `results/` | Benchmark outputs (default output folder of all scripts) |

### `moving_targets/` — incremental LaCAM\* for moving targets

| File | Content |
|---|---|
| `lacam_mt.py` | The algorithm (`LaCAMMovingTargets`), the result (`MTResult`), and an independent checker (`validate_mt_result`) |
| `generate_moving_targets.py` | Collision-free random-walk target trajectories (PIBT) |
| `run_mt.py` | Command line: `.map` + `.scen` (+ optional trajectory pickle) → run → check → GIF |
| `benchmark_maps.py` | Every `.map` in `assets/` with several N and seeds, table + CSV |
| `opt_check.py` | Does the solver converge to the optimum? Small instances against an exact search (`--objective makespan` / `soc`) |
| `large_opt_check.py` | Larger maps (no exact optimum): solved, valid, and does the makespan drop with more budget? Compared with a lower bound |
| `show_case.py` | Print one test board step by step in the terminal (optionally as GIF) |
| `example_custom.py` | A minimal hand-made instance |
| `example_run.py` | 2 agents on a 3x4 map, the search printed step by step |
| `test_small.py` | Edge cases + 1000 random small maps checked by an exact BFS oracle (no map files needed) |
| `test_large.py` | The 32x32 map `random-32-32-10` (skipped if the files are missing) |

The algorithm uses its own copy of the original PIBT, so changes to `pycam/pibt.py` do not affect it.

### `naive/` — baselines

| Function | Name | Idea |
|---|---|---|
| `naive1_repair_chase` | Repair | Plan once with LaCAM to the targets' start, then follow each target's footprints (breadcrumbs) with a fixed lag |
| `naive2_replan` | Replan | A fresh LaCAM from scratch at every step; execute only its first move |

Both run `pycam.LaCAM`; `flg_star=True` turns it into LaCAM\* (anytime, keeps improving until the time limit).

## Run

All commands are run from the repository root.

### Main algorithm

```bash
uv run python moving_targets/run_mt.py -N 20
uv run python moving_targets/run_mt.py -m assets/my.map -i assets/my.scen -N 10 --gif out.gif
uv run python moving_targets/run_mt.py -N 20 --traj assets/random-32-32-10_trajectory.pkl
uv run python moving_targets/run_mt.py -N 20 --step-ms 50        # time budget per step (default)
uv run python moving_targets/run_mt.py -N 20 --refine-iters 200  # iteration budget (deterministic)
uv run python moving_targets/run_mt.py -N 20 --scratch           # re-plan from scratch every step
```

`--traj`: a pickle with `trajectory[t][i]`, as produced by `generate_moving_targets`; only the
first `N` targets are used. Without it, a trajectory is generated with seed `-s`.
The targets start at the scenario's goal cells.

### Comparison benchmark (incremental vs. naive)

```bash
uv run python experiments/compare_mt.py                                   # all maps, N = 10 20 30
uv run python experiments/compare_mt.py --maps maze-32-32-2 empty-32-32 -N 10 20 --seeds 3
uv run python experiments/compare_mt.py --replan-star-ms 50 200 --no-replan-first
uv run python experiments/compare_mt.py --assets assets/small --maps all -N 2 3 --seeds 1
```

Every algorithm gets the same instance and is scored by one evaluator (SOC, makespan, time,
validity). Algorithms:

| Name | Meaning |
|---|---|
| `incremental` | `LaCAMMovingTargets`; improves the plan for `--inc-ms` ms per step, minimising `--inc-objective` (`soc` / `makespan`) |
| `repair` | naive1 with classic LaCAM (`--repair-star` for LaCAM\*) |
| `replan` | naive2 with classic LaCAM, first solution |
| `replan*@<B>ms` | naive2 with LaCAM\*, B ms per step (optional: `--replan-star-ms B ...`) |

Output: per-run and summary Excel files and plots in `results/` (`--results-dir` to change).

Other runners:

```bash
uv run python naive/naive_moving_target.py    # Repair vs. Replan on one fixed instance (settings at the top of the file)
uv run python experiments/run_inc_lacam.py    # the earlier IncrementalLaCAM (src/pycam/inc_lacam.py) on the same instance
bash experiments/benchmark.sh                 # main algorithm on every instance in assets/small/ → results/
uv run python moving_targets/benchmark_maps.py -N 10 20 40 --seeds 3
```

### GUI

```bash
uv run python gui/gui.py            # then open http://localhost:5000
```

Runs Repair, Replan and the incremental algorithm on `random-32-32-10` and shows them side by side.

### Classic MAPF (original LaCAM)

```bash
uv run python gui/app.py -m assets/random-32-32-10.map -i assets/random-32-32-10-random-1.scen -N 400 --no-flg_star -t 5000
```

### Tests

```bash
uv run pytest moving_targets
```

## Using the algorithm from Python

```python
from lacam_mt import LaCAMMovingTargets, validate_mt_result
res = LaCAMMovingTargets(grid, starts, trajectory).run(max_steps=2000)
validate_mt_result(grid, starts, res)
res.status, res.capture_time, res.agent_traj, res.target_traj, res.makespan
```

`grid`: a boolean numpy array (`True` = free). Cells are `(row, col)`.

`status` values:
- `SOLVED`: every agent captured its target.
- `NO_SOLUTION`: no plan for the current targets and the targets no longer move.
- `SEARCH_LIMIT`: `max_expansions_per_step` was hit.
- `MAX_STEPS`: the run reached `max_steps`.

### LaCAM\* (lacam3) per step

Every step: targets move, `reroot` (Dijkstra from the agents' node over the kept edges `neigh`:
g, parent, done, h, alive), then the lacam3 loop (lower bound, goal check until the first plan,
rewrite, random inserts) until the budget is used up.
Kept from the earlier version: reinsert (with `rewrite` and `random_insert_prob1`) and `refilled_at`.
Main options: `step_time_ms`, `step_refine_iters`, `reuse_search`, `reroot_max_nodes`, `pibt_num`.
