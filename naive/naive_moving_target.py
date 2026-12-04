"""
naive_moving_target.py
======================
Two naive baselines for the Moving Target Search (MTS) problem
using pylacam (pycam) as the underlying MAPF planner.

Problem definition:
 - N agents, each paired 1-to-1 with a target.
 - Targets move step-by-step along a pre-generated trajectory
 (list of Config tuples of length T+1).
 - Goal: route all agents to their current targets, updating as
 targets move, without agent-agent collisions.

Key behavior (both algorithms):
 At each step t:
 1. Targets are at trajectory[t].
 2. LaCAM computes a FULL path from current agent positions → trajectory[t].
 3. Agents execute ONLY THE FIRST STEP of that path.
 4. Targets move to trajectory[t+1].
 5. Repeat.

Capture (naive1 / naive2, same rule as moving_targets/lacam_mt.py):
 after the agents' k-th move, agent i has caught its target if it stands
 where the target was (trajectory[k-1][i]: the agent stepped onto it) or
 where the target moves to (trajectory[k][i]: the target stepped onto the
 agent). The agent and its target then vanish from the map: the agent no
 longer moves, is not planned for and blocks no one. The run ends when every
 agent has caught its target. SoC = sum of capture times.
"""

import time
import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from pycam import LaCAM, get_grid, get_scenario
from pycam.mapf_utils import Config

from pycam.inc_lacam import IncrementalLaCAM
#from pycam.repair_lacam import RepairLaCAM, RepairNode

# ===========================================================================
# GLOBAL EXPERIMENT SETTINGS (Change values here to affect all algorithms)
# ===========================================================================
# Maximum time (ms) allowed for a single LaCAM planner call in each timestep.
TIME_LIMIT_MS_PER_STEP = 5000

# Maximum total time (ms) allowed for the entire algorithm execution.
TOTAL_TASK_LIMIT_MS = 300000 

# Number of agents to load from the scenario
NUM_AGENTS = 20

# Maximum steps to process from the trajectory
MAX_STEPS = 500
# ===========================================================================

# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class MTSResult:
    """Holds the full output of a moving-target search run."""
    algorithm: str
    solution: list  # Full path: one position-tuple per timestep
    segment_solutions: list  # Raw LaCAM solution per step
    segment_times_ms: list[float]  # Wall-clock time (ms) per LaCAM call
    total_time_ms: float
    num_target_steps: int  # How many trajectory steps were processed
    num_lacam_calls: int  # Total number of LaCAM invocations
    failed_steps: list[int]  # Step indices where LaCAM found no solution
    
    # --- NEW FIELDS ---
    total_agents: int = 0
    total_task_timeout: bool = False
    sum_of_costs: int = 0          # steps spent by active agents (stops when agent catches target)
    agents_achieved: int = 0       # agents that caught their target at least once
    colocation_steps: int = 0      # total (agent, step) co-location events (for reference)
    # naive1 / naive2: time k at which agent i caught its target and vanished
    # together with it (None = never). solution[k] = positions after k moves.
    capture_time: list = field(default_factory=list)

    @property
    def total_path_length(self) -> int:
        return len(self.solution)

    def summary(self) -> str:
        achieved_pct = (self.agents_achieved / self.total_agents * 100) if self.total_agents > 0 else 0
        max_soc = self.total_agents * self.num_target_steps
        lines = [
            f"=== {self.algorithm.upper()} Result ===",
            f" Target steps processed : {self.num_target_steps}",
            f" Agents achieved goal   : {self.agents_achieved}/{self.total_agents} ({achieved_pct:.1f}%)",
            f" Sum of Costs (SoC)     : {self.sum_of_costs} steps  (max possible = {max_soc})",
            f" LaCAM calls            : {self.num_lacam_calls}",
            f" Total path length      : {self.total_path_length} timesteps",
            f" Total time             : {self.total_time_ms:.1f} ms",
            f" Avg time / call        : {self.total_time_ms / max(self.num_lacam_calls, 1):.1f} ms",
        ]
        status = "COMPLETED" if not self.total_task_timeout else "TIMEOUT REACHED"
        lines.append(f" Status                  : {status}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _config_to_tuples(config: Config) -> tuple:
    """Convert a pycam Config to a plain tuple of (y, x) pairs."""
    return tuple(config.positions)


def _tuples_to_config(positions) -> Config:
    """Wrap a list/tuple of (y, x) positions back into a Config."""
    return Config(list(positions))


def _solution_to_position_list(solution) -> list:
    """Convert a LaCAM solution (list of Config) to a list of position-tuples."""
    if solution is None:
        return []
    return [_config_to_tuples(cfg) for cfg in solution]


def _run_lacam(planner, grid, starts, goals, time_limit_ms, seed, flg_star, verbose,
               vanish_at_goal=True):
    """Single LaCAM call, returns (solution, elapsed_ms).

    vanish_at_goal=True : an agent that reaches its goal vanishes in the plan.
        Correct only if reaching the goal is a real capture (naive2: the goal is
        the target's current position and only the first step is executed).
    vanish_at_goal=False: classic MAPF, agents keep occupying their goals.
    """
    t0 = time.perf_counter()
    solution = planner.solve(
        grid=grid,
        starts=starts,
        goals=goals,
        seed=seed,
        time_limit_ms=time_limit_ms,
        flg_star=flg_star,
        verbose=verbose,
        vanish_at_goal=vanish_at_goal,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000
    return solution, elapsed_ms


def _take_one_step(full_path, seg_positions):
    """
    From the computed path, agents execute ONLY ONE STEP.
    seg_positions[0] = current agent positions
    seg_positions[1] = one step toward the goal
    Returns the new agent positions after taking one step.
    """
    if len(seg_positions) > 1:
        next_positions = seg_positions[1]  # one step forward
    else:
        next_positions = seg_positions[0]  # already at goal, stay put
    
    full_path.append(next_positions)
    return next_positions


def _count_reached_agents(final_agent_positions, final_target_positions):
    """Counts how many agents are exactly on their corresponding target position."""
    reached = 0
    # Both are tuples of (y, x) positions
    for a_pos, t_pos in zip(final_agent_positions, final_target_positions):
        if a_pos == t_pos:
            reached += 1
    return reached


def _count_colocation_steps(full_path: list, trajectory: list) -> int:
    """
    Count total (agent, timestep) pairs where the agent was at its target's
    position at that same timestep.  Meaningful for continuously-moving targets.
    """
    total = 0
    for t, agent_cfg in enumerate(full_path):
        if t >= len(trajectory):
            break
        target_cfg = trajectory[t]
        for i, a_pos in enumerate(agent_cfg):
            if a_pos == target_cfg[i]:
                total += 1
    return total


def _compute_soc_and_achieved(full_path: list, trajectory: list) -> tuple[int, int]:
    """
    Correct Sum-of-Costs for MTS:
      - Each active agent contributes 1 to SoC per timestep.
      - When agent i reaches trajectory[t][i] (its current target), it becomes
        inactive: stops contributing to SoC and increments the achieved counter.
      - Returns (soc, agents_achieved).
    """
    if not full_path:
        return 0, 0
    num_agents = len(full_path[0])
    active = [True] * num_agents
    soc = 0
    agents_achieved = 0

    for t, agent_cfg in enumerate(full_path):
        if t >= len(trajectory):
            break
        target_cfg = trajectory[t]
        for i in range(num_agents):
            if not active[i]:
                continue
            soc += 1                            # this agent is still pursuing
            if agent_cfg[i] == target_cfg[i]:  # caught the target!
                active[i] = False
                agents_achieved += 1

    return soc, agents_achieved

# ---------------------------------------------------------------------------
# Capture & vanish (shared by naive1 / naive2, same rule as lacam_mt.py)
# ---------------------------------------------------------------------------

def _target_at(trajectory: list, k: int) -> tuple:
    """Target positions at time k (targets stay put after the trajectory ends)."""
    return tuple(trajectory[min(k, len(trajectory) - 1)])


def _new_captures(positions, trajectory: list, k: int, active: list[int]) -> list[int]:
    """Agents captured at time k (= after k agent moves).

    Agent i catches its target if it stands where the target was before the
    targets moved (k-1: the agent stepped onto it) or where it is after they
    moved (k: the target stepped onto the agent). k = 0: agent starts on it.
    A captured agent vanishes together with its target.
    """
    before = _target_at(trajectory, max(k - 1, 0))
    after = _target_at(trajectory, k)
    return [i for i in active
            if tuple(positions[i]) == tuple(before[i]) or tuple(positions[i]) == tuple(after[i])]


def _soc_from_captures(capture_time: list, num_moves: int) -> tuple[int, int]:
    """SoC = sum of capture times (never captured = number of executed moves)."""
    soc = sum(num_moves if c is None else c for c in capture_time)
    return soc, sum(c is not None for c in capture_time)


def _initial_captures(starts_pos: list, trajectory: list):
    """capture_time list and the agents still active at t=0."""
    capture_time = [None] * len(starts_pos)
    for i in _new_captures(starts_pos, trajectory, 0, list(range(len(starts_pos)))):
        capture_time[i] = 0
    active = [i for i, c in enumerate(capture_time) if c is None]
    return capture_time, active


# ---------------------------------------------------------------------------
# Naive Algorithm 1 – Repair/Chase (Breadcrumb Following)
# ---------------------------------------------------------------------------

def naive1_repair_chase(
    grid,
    starts: Config,
    trajectory: list,
    *,
    time_limit_ms: int, # Maximum time (ms) allowed for a single LaCAM planner call in each timestep.
    total_limit_ms: int, # Maximum total time (ms) allowed for the entire algorithm execution.
    seed: int = 0,
    flg_star: bool = True,
    verbose: int = 1,
) -> MTSResult:
    """
    Naive 1: Plan once, then follow the target's exact footprint (Breadcrumb).

    Captured agents vanish together with their targets: from then on they do
    not move and are ignored. The run ends when every agent has captured.
    solution[k] = positions after k moves (solution[0] = starts).
    """
    total_start = time.perf_counter()
    segment_solutions = []
    segment_times_ms = []
    failed_steps = []
    timeout_reached = False

    num_steps = len(trajectory) # T
    num_agents = len(starts.positions)
    current_positions = [tuple(p) for p in starts.positions]
    full_path = [tuple(current_positions)]
    capture_time, active = _initial_captures(current_positions, trajectory)

    # 1. Initial Plan (active agents only): from starts to the targets' initial position (trajectory[0])
    planned_paths = [[] for _ in range(num_agents)]
    if active:
        planner = LaCAM()
        solution, elapsed_ms = _run_lacam(
            planner, grid,
            Config([current_positions[i] for i in active]),
            Config([tuple(trajectory[0][i]) for i in active]),
            time_limit_ms, seed, flg_star, verbose,
            # trajectory[0] is where the target WAS; by the time the agent gets
            # there the target has moved on, so reaching it is not a capture and
            # the agent must keep occupying its cell in the plan. It vanishes only
            # on a real capture during execution (below), possibly in phase B.
            vanish_at_goal=False,
        )
        segment_times_ms.append(elapsed_ms)
        segment_solutions.append(solution)

        if solution is None or len(solution) == 0:
            soc, achieved = _soc_from_captures(capture_time, 0)
            return MTSResult("naive1", full_path, segment_solutions, segment_times_ms,
                             (time.perf_counter() - total_start) * 1000, 1, 1, [0],
                             total_agents=num_agents, sum_of_costs=soc,
                             agents_achieved=achieved, capture_time=capture_time)

        # Convert LaCAM solution to individual agent queues
        for cfg in solution[1:]:
            for k, i in enumerate(active):
                planned_paths[i].append(tuple(cfg.positions[k]))

    # We need to keep track of which "breadcrumb" step each agent is on
    # Once the initial plan is done, the agent will start following trajectory[1], trajectory[2]...
    target_breadcrumb_index = [1 for _ in range(num_agents)]

    # 2. Execution & Trail Following Loop
    last_processed_t = 0
    # loop over the execution timesteps t of the movement (t = number of moves made)
    for t in range(1, num_steps):
        if not active:  # every agent captured its target
            break
        current_elapsed = (time.perf_counter() - total_start) * 1000
        if current_elapsed > total_limit_ms:
            timeout_reached = True
            break

        last_processed_t = t
        next_step_positions = list(current_positions)  # vanished agents stay frozen

        # Each active agent moves to its next planned location at time t (if it exists)
        for i in active:
            # PHASE A: Follow the initial LaCAM plan to reach trajectory[0]
            if planned_paths[i]:
                next_pos = planned_paths[i].pop(0)

            # PHASE B: Breadcrumb Following
            else:
                # The agent has reached the previous location of the target.
                # Now it simply moves to the location where the target was
                # in the next step of its own historical path.
                idx = target_breadcrumb_index[i]

                if idx < num_steps:
                    # Move to the exact position the target occupied at index 'idx'
                    next_pos = tuple(trajectory[idx][i])
                    target_breadcrumb_index[i] += 1
                else:
                    # If we've exhausted the target's trajectory, stay at its last known position
                    next_pos = current_positions[i]

            next_step_positions[i] = next_pos

        current_positions = next_step_positions
        full_path.append(tuple(current_positions))

        # capture: agent and target vanish
        for i in _new_captures(current_positions, trajectory, t, active):
            capture_time[i] = t
        active = [i for i in active if capture_time[i] is None]

        segment_times_ms.append(0.0)
        segment_solutions.append(None)

    total_time_ms = (time.perf_counter() - total_start) * 1000

    soc, achieved = _soc_from_captures(capture_time, len(full_path) - 1)
    colocation = _count_colocation_steps(full_path, trajectory)

    return MTSResult(
        algorithm="naive1",
        solution=full_path,
        segment_solutions=segment_solutions,
        segment_times_ms=segment_times_ms,
        total_time_ms=total_time_ms,
        num_target_steps=last_processed_t + 1,
        num_lacam_calls=1,
        failed_steps=failed_steps,
        total_agents=num_agents,
        sum_of_costs=soc,
        agents_achieved=achieved,
        total_task_timeout=timeout_reached,
        colocation_steps=colocation,
        capture_time=capture_time,
    )


# ---------------------------------------------------------------------------
# Naive Algorithm 2 – Full Re-plan from scratch each step
# ---------------------------------------------------------------------------

def naive2_replan(
    grid,
    starts: Config,
    trajectory: list,
    *,
    time_limit_ms: int, # Maximum time (ms) allowed for a single LaCAM planner call in each timestep.
    total_limit_ms: int, # Maximum total time (ms) allowed for the entire algorithm execution.
    seed: int = 0,
    flg_star: bool = True,
    verbose: int = 1,
    should_stop=None,
) -> MTSResult:
    """
    Naive 2: fresh planner for every step.

    Every step LaCAM plans only for the agents that are still active; captured
    agents vanish together with their targets (they no longer move or block).
    The run ends when every agent has captured.
    solution[k] = positions after k moves (solution[0] = starts).
    should_stop: optional callback f(full_path) -> bool, called after every
        executed step; returning True ends the run early.
    """
    total_start = time.perf_counter()
    segment_solutions = []
    segment_times_ms = []
    failed_steps = []
    num_steps = len(trajectory)
    num_agents = len(starts.positions)
    timeout_reached = False

    current_positions = [tuple(p) for p in starts.positions]
    full_path = [tuple(current_positions)]
    capture_time, active = _initial_captures(current_positions, trajectory)

    last_processed_t = 0
    for t in range(num_steps):
        if not active:  # every agent captured its target
            break
        current_elapsed = (time.perf_counter() - total_start) * 1000
        if current_elapsed > total_limit_ms:
            timeout_reached = True
            break

        last_processed_t = t

        # stored: Distance tables, Explored Nodes, Search Tree
        # creating the board from scratch and has to rewrite everything on it (recalculate distances, rescan nodes)
        planner = LaCAM()

        # run LaCAM (active agents only) from their locations to their targets' current locations -
        # return path to goals, and move one step on this path to goal
        solution, elapsed_ms = _run_lacam(
            planner, grid,
            Config([current_positions[i] for i in active]),
            Config([tuple(trajectory[t][i]) for i in active]),
            time_limit_ms, seed, flg_star, verbose
        )
        segment_times_ms.append(elapsed_ms)

        if solution is None or len(solution) == 0:
            failed_steps.append(t)
            segment_solutions.append(None)
            if verbose >= 1:
                print(f"[naive2] Step {t:>5}/{num_steps}: FAILED ({elapsed_ms:.0f}ms).")
            # agents wait in place this step
        else:
            segment_solutions.append(solution)
            step = solution[1] if len(solution) > 1 else solution[0]  # one step forward
            current_positions = list(current_positions)
            for k, i in enumerate(active):
                current_positions[i] = tuple(step.positions[k])
        full_path.append(tuple(current_positions))

        # capture after move t+1: agent and target vanish
        for i in _new_captures(current_positions, trajectory, t + 1, active):
            capture_time[i] = t + 1
        active = [i for i in active if capture_time[i] is None]

        if should_stop is not None and should_stop(full_path):
            break

        if verbose >= 1 and t % 50 == 0:
            print(f"[naive2] Step {t:>5}/{num_steps}: Pursuit in progress... ({elapsed_ms:.1f}ms)")

    total_time_ms = (time.perf_counter() - total_start) * 1000

    soc, achieved = _soc_from_captures(capture_time, len(full_path) - 1)
    colocation = _count_colocation_steps(full_path, trajectory)

    return MTSResult(
        algorithm="naive2",
        solution=full_path,
        segment_solutions=segment_solutions,
        segment_times_ms=segment_times_ms,
        total_time_ms=total_time_ms,
        num_target_steps=last_processed_t + 1,
        num_lacam_calls=len(segment_solutions),
        failed_steps=failed_steps,
        total_agents=num_agents,
        sum_of_costs=soc,
        agents_achieved=achieved,
        total_task_timeout=timeout_reached,
        colocation_steps=colocation,
        capture_time=capture_time,
    )

# ---------------------------------------------------------------------------
# Comparison runner
# ---------------------------------------------------------------------------

def run_comparison(
    grid,
    starts: Config,
    trajectory: list,
    *,
    max_steps: int,
    time_limit_ms: int,
    total_limit_ms: int,
    seed: int = 0,
    flg_star: bool = True,
    verbose: int = 1,
) -> tuple[MTSResult, MTSResult]:
    
    traj = trajectory[:max_steps]
    num_agents = len(starts.positions)
    
    # --- EXPERIMENT CONFIGURATION DISPLAY ---
    print("\n" + "=" * 65)
    print(f"{'MTS EXPERIMENT CONFIGURATION':^65}")
    print("=" * 65)
    print(f" Map Name           : {MAP_NAME}")
    print(f" Number of Agents   : {num_agents}")
    print(f" Max Steps (T)      : {len(traj)}")
    print(f" Global Task Limit  : {total_limit_ms} ms")
    print(f" LaCAM Step Limit   : {time_limit_ms} ms")
    print("=" * 65)

    # map names to algorithms for display
    custom_names = {
        "naive1": "Repair",
        "naive2": "Re-plan",
    }

    # --- Execution in order: 1 -> 2 ---

    # 1. NAIVE 1: REPAIR / CHASE
    print(f"\n[1/2] Running ALGORITHM 1: {custom_names['naive1']}...")
    r1 = naive1_repair_chase(
        grid, starts, traj,
        time_limit_ms=time_limit_ms, total_limit_ms=total_limit_ms,
        seed=seed, flg_star=flg_star, verbose=0
    )

    # 2. NAIVE 2: RE-PLAN
    print(f"[2/2] Running ALGORITHM 2: {custom_names['naive2']}...")
    r2 = naive2_replan(
        grid, starts, traj,
        time_limit_ms=time_limit_ms, total_limit_ms=total_limit_ms,
        seed=seed, flg_star=flg_star, verbose=0
    )

    # --- SUMMARY DISPLAY ---
    print("\n" + "=" * 65)
    print(f"{'DETAILED COMPARISON SUMMARY':^65}")
    print("=" * 65)
    
    for i, r in enumerate([r1, r2], 1): 
        friendly_name = custom_names.get(r.algorithm, "Unknown")
        print(f"ALGORITHM {i}: {friendly_name} ({r.algorithm.upper()})")
        print(r.summary())
        print("-" * 45)
    
    # --- SPEED-UP ANALYSIS ---
    # Compare Repair (r1) to Re-plan (r2)
    if r1.total_time_ms > 0 and r2.total_time_ms > 0:
        repair_speedup = r2.total_time_ms / r1.total_time_ms
        print(f"\nSpeed-up: {custom_names['naive1']} is {repair_speedup:.2f}x faster than {custom_names['naive2']}")


    print("=" * 65)
    return r1, r2


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    ASSETS = Path(__file__).resolve().parent.parent / "assets"
    MAP_NAME = "random-32-32-10"

    # Setup Environment
    grid = get_grid(ASSETS / f"{MAP_NAME}.map")
    starts, initial_goals = get_scenario(ASSETS / f"{MAP_NAME}.scen", NUM_AGENTS)

    # Load Trajectory
    with open(ASSETS / f"{MAP_NAME}_trajectory.pkl", "rb") as f:
        trajectory = pickle.load(f)

    print(f"Loaded trajectory with {len(trajectory)} configs.")
    print(f"Number of agents: {len(starts.positions)}")

    # Consistency Check
    print("\n--- Sanity Check ---")
    traj_start = set(trajectory[0])
    scen_goals = set(tuple(p) for p in initial_goals.positions)
    if traj_start == scen_goals:
        print("OK — trajectory and scenario are consistent.\n")
    else:
        print("WARNING: trajectory mismatch detected!\n")

    # Run the comparison using GLOBAL constants
    run_comparison(
        grid,
        starts,
        trajectory,
        max_steps=MAX_STEPS,
        time_limit_ms=TIME_LIMIT_MS_PER_STEP,
        total_limit_ms=TOTAL_TASK_LIMIT_MS,
        verbose=1
    )