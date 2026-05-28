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
"""

import time
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from pycam import LaCAM, get_grid, get_scenario
from pycam.mapf_utils import Config

from pycam.inc_lacam import IncrementalLaCAM

# ===========================================================================
# GLOBAL EXPERIMENT SETTINGS (Change values here to affect all algorithms)
# ===========================================================================
# Maximum time (ms) allowed for a single LaCAM planner call in each timestep.
TIME_LIMIT_MS_PER_STEP = 1000

# Maximum total time (ms) allowed for the entire algorithm execution.
TOTAL_TASK_LIMIT_MS = 60000 

# Number of agents to load from the scenario
NUM_AGENTS = 100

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
    agents_reached: int = 0  # Number of agents at their target's final position
    total_agents: int = 0    # Total number of agents in the scenario
    total_task_timeout: bool = False # Total time of solving the problem
    sum_of_costs: int = 0

    @property
    def total_path_length(self) -> int:
        return len(self.solution)

    def summary(self) -> str:
        success_rate = (self.agents_reached / self.total_agents * 100) if self.total_agents > 0 else 0
        lines = [
            f"=== {self.algorithm.upper()} Result ===",
            f" Target steps processed : {self.num_target_steps}",
            f" Agents reached target  : {self.agents_reached}/{self.total_agents} ({success_rate:.1f}%)",
            f" Sum of Costs (SoC)     : {self.sum_of_costs} steps", # <--- Printing the newly added metric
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


def _run_lacam(planner, grid, starts, goals, time_limit_ms, seed, flg_star, verbose):
    """Single LaCAM call, returns (solution, elapsed_ms)."""
    t0 = time.perf_counter()
    solution = planner.solve(
        grid=grid,
        starts=starts,
        goals=goals,
        seed=seed,
        time_limit_ms=time_limit_ms,
        flg_star=flg_star,
        verbose=verbose,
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
    """
    total_start = time.perf_counter()
    segment_solutions = []
    segment_times_ms = []
    failed_steps = []
    full_path = []
    timeout_reached = False
    
    num_steps = len(trajectory) # T
    num_agents = len(starts.positions)

    # 1. Initial Plan: From starts to the targets' initial position (trajectory[0])
    planner = LaCAM()
    initial_goals = _tuples_to_config(trajectory[0])
    
    solution, elapsed_ms = _run_lacam(
        planner, grid, starts, initial_goals,
        time_limit_ms, seed, flg_star, verbose
    )
    
    segment_times_ms.append(elapsed_ms)
    segment_solutions.append(solution)
    
    if solution is None or len(solution) == 0:
        return MTSResult("naive1", [], [], [elapsed_ms], 0, num_steps, 1, [0], 0, num_agents)

    # Convert LaCAM solution to individual agent queues
    planned_paths = [[] for _ in range(num_agents)]
    for cfg in solution[1:]:
        for i, pos in enumerate(cfg.positions):
            planned_paths[i].append(pos)

    current_positions = list(starts.positions)
    full_path.append(tuple(current_positions))

    # We need to keep track of which "breadcrumb" step each agent is on
    # Once the initial plan is done, the agent will start following trajectory[1], trajectory[2]...
    target_breadcrumb_index = [1 for _ in range(num_agents)]

    # 2. Execution & Trail Following Loop
    last_processed_t = 0
    # loop over the execution timesteps t of the movement
    for t in range(1, num_steps):
        current_elapsed = (time.perf_counter() - total_start) * 1000
        if current_elapsed > total_limit_ms:
            timeout_reached = True
            break
        
        last_processed_t = t
        next_step_positions = []
        
        # Each agent moves to its next planned location at time t (if it exists)
        for i in range(num_agents):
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
                    next_pos = trajectory[idx][i]
                    target_breadcrumb_index[i] += 1
                else:
                    # If we've exhausted the target's trajectory, stay at its last known position
                    next_pos = current_positions[i]
            
            next_step_positions.append(next_pos)
        
        current_positions = next_step_positions
        full_path.append(tuple(current_positions))
        
        segment_times_ms.append(0.0)
        segment_solutions.append(None)

    # Calculate final success
    reached_count = _count_reached_agents(current_positions, trajectory[-1])
    total_time_ms = (time.perf_counter() - total_start) * 1000

    # Calculate Sum of Costs (SoC)
    soc = 0
    final_target_pos = trajectory[-1]

    for i in range(num_agents):
        agent_cost = 0
        for t in range(1, len(full_path)):
            agent_cost += 1
            # If the agent has reached its target's final destination, it stops accumulating cost
            if full_path[t][i] == final_target_pos[i]:
                break
        soc += agent_cost
    
    return MTSResult(
        algorithm="naive1", 
        solution=full_path,
        segment_solutions=segment_solutions,
        segment_times_ms=segment_times_ms,
        total_time_ms=total_time_ms,
        num_target_steps=last_processed_t + 1,
        num_lacam_calls=1,
        failed_steps=failed_steps,
        agents_reached=reached_count,
        total_agents=num_agents,
        sum_of_costs=soc,
        total_task_timeout=timeout_reached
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
) -> MTSResult:
    """
    Naive 2: fresh planner for every step.
    """
    total_start = time.perf_counter()
    segment_solutions = []
    segment_times_ms = []
    failed_steps = []
    full_path = []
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

        # stored: Distance tables, Explored Nodes, Search Tree
        # creating the board from scratch and has to rewrite everything on it (recalculate distances, rescan nodes)
        planner = LaCAM()
        
        # run Lacam from current agents locations to current goals locations - 
        # return path to goals, and move one step on this path to goal
        solution, elapsed_ms = _run_lacam(
            planner, grid, current_starts, goals_t,
            time_limit_ms, seed, flg_star, verbose
        )
        segment_times_ms.append(elapsed_ms)

        if solution is None or len(solution) == 0:
            failed_steps.append(t)
            segment_solutions.append(None)
            full_path.append(_config_to_tuples(current_starts))
            if verbose >= 1:
                print(f"[naive2] Step {t:>5}/{num_steps}: FAILED ({elapsed_ms:.0f}ms).")
            continue

        seg_positions = _solution_to_position_list(solution)
        segment_solutions.append(solution)
        
        next_positions = _take_one_step(full_path, seg_positions)
        current_starts = _tuples_to_config(next_positions)

        if verbose >= 1 and t % 50 == 0:
            print(f"[naive2] Step {t:>5}/{num_steps}: Pursuit in progress... ({elapsed_ms:.1f}ms)")

    # Calculate final success count
    final_targets = trajectory[-1]
    reached_count = _count_reached_agents(current_starts.positions, final_targets)

    total_time_ms = (time.perf_counter() - total_start) * 1000

    # Calculate Sum of Costs (SoC)
    soc = 0
    # Iterate over each agent
    for i in range(len(starts.positions)):
        agent_cost = 0
        for t in range(1, len(full_path)):
            # Check if the agent has already reached its final goal at step t
            # Note: trajectory[t-1] represents the target location at the step the agent moved
            if full_path[t][i] == trajectory[t-1][i]:
                # If it reached the final target location for that timestamp, 
                # under the "disappearance" model it will not perform any more steps for this goal
                agent_cost += 1
                break 
            agent_cost += 1
        soc += agent_cost

    return MTSResult(
        algorithm="naive2",
        solution=full_path,
        segment_solutions=segment_solutions,
        segment_times_ms=segment_times_ms,
        total_time_ms=total_time_ms,
        num_target_steps=last_processed_t + 1,
        num_lacam_calls=len(segment_solutions),
        failed_steps=failed_steps,
        agents_reached=reached_count,
        total_agents=len(starts.positions),
        sum_of_costs=soc,
        total_task_timeout=timeout_reached
    )


# ---------------------------------------------------------------------------
# Naive Algorithm 3 – Add Targets Movement (reuse planner)
# ---------------------------------------------------------------------------

def naive3_add_targets_movement(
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
    Naive 3: one planner instance for the entire run.
    """
    total_start = time.perf_counter()
    segment_solutions = []
    segment_times_ms = []
    failed_steps = []
    full_path = []
    
    # stored: Distance tables, Explored Nodes, Search Tree
    planner = LaCAM()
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
        # update targets location on current time t
        goals_t = _tuples_to_config(trajectory[t]) 
        
        # run Lacam from current agents locations to current goals locations - 
        # return path to goals, and move one step on this path to goal
        # the planner uses his knowledge of the map and distances to keep himself informed.
        solution, elapsed_ms = _run_lacam(
            planner, grid, current_starts, goals_t,
            time_limit_ms, seed, flg_star, verbose
        )
        segment_times_ms.append(elapsed_ms)

        if solution is None or len(solution) == 0:
            failed_steps.append(t)
            segment_solutions.append(None)
            full_path.append(_config_to_tuples(current_starts))
            if verbose >= 1:
                print(f"[naive3] Step {t:>5}/{num_steps}: FAILED ({elapsed_ms:.0f}ms).")
            continue

        seg_positions = _solution_to_position_list(solution)
        segment_solutions.append(solution)
        
        next_positions = _take_one_step(full_path, seg_positions)
        current_starts = _tuples_to_config(next_positions)

        if verbose >= 1 and t % 50 == 0:
            print(f"[naive3] Step {t:>5}/{num_steps}: Pursuit in progress... ({elapsed_ms:.1f}ms)")

    # Calculate final success count
    final_targets = trajectory[-1]
    reached_count = _count_reached_agents(current_starts.positions, final_targets)

    total_time_ms = (time.perf_counter() - total_start) * 1000

    # Calculate Sum of Costs (SoC)
    soc = 0
    # Iterate over each agent
    for i in range(len(starts.positions)):
        agent_cost = 0
        for t in range(1, len(full_path)):
            # Check if the agent has already reached its final goal at step t
            # Note: trajectory[t-1] represents the target location at the step the agent moved
            if full_path[t][i] == trajectory[t-1][i]:
                # If it reached the final target location for that timestamp, 
                # under the "disappearance" model it will not perform any more steps for this goal
                agent_cost += 1
                break 
            agent_cost += 1
        soc += agent_cost

    return MTSResult(
        algorithm="naive3",
        solution=full_path,
        segment_solutions=segment_solutions,
        segment_times_ms=segment_times_ms,
        total_time_ms=total_time_ms,
        num_target_steps=last_processed_t + 1,
        num_lacam_calls=len(segment_solutions),
        failed_steps=failed_steps,
        agents_reached=reached_count,
        total_agents=len(starts.positions),
        sum_of_costs=soc,
        total_task_timeout=timeout_reached
    )

# ---------------------------------------------------------------------------
# Algorithm 4 – Incremental LaCAM* (Search Tree Recycling + Timestamps)
# ---------------------------------------------------------------------------

def incremental_lacam_search(
    grid,
    starts: Config,
    trajectory: list,
    *,
    time_limit_ms: int, 
    total_limit_ms: int, 
    seed: int = 0,
    flg_star: bool = True,
    verbose: int = 1,
) -> MTSResult:
    """
    Incremental LaCAM*: Reuses the search tree and updates heuristics based on target movement.
    Utilizes timestamps to efficiently manage the CLOSED list (EXPLORED).
    """
    total_start = time.perf_counter()
    segment_solutions = []
    segment_times_ms = []
    failed_steps = []
    full_path = []
    
    # Initialize the incremental planner which preserves the search tree in its state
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
        
        # --- Incremental execution occurs here ---
        # Passing 't' as a temporal tracking flag (timestep) to prevent redundant node re-expansions
        t0 = time.perf_counter()
        solution = planner.solve(
            grid=grid, 
            starts=current_starts, 
            goals=goals_t, 
            timestep=t,  # <--- Temporal timestamp flag
            time_limit_ms=time_limit_ms, 
            seed=seed, 
            flg_star=flg_star, 
            verbose=verbose
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000
        segment_times_ms.append(elapsed_ms)

        if solution is None or len(solution) == 0:
            failed_steps.append(t)
            segment_solutions.append(None)
            full_path.append(_config_to_tuples(current_starts))
            if verbose >= 1:
                print(f"[inc_lacam] Step {t:>5}/{num_steps}: FAILED ({elapsed_ms:.0f}ms).")
            continue

        seg_positions = _solution_to_position_list(solution)
        segment_solutions.append(solution)
        
        next_positions = _take_one_step(full_path, seg_positions)
        current_starts = _tuples_to_config(next_positions)

        if verbose >= 1 and t % 50 == 0:
            print(f"[inc_lacam] Step {t:>5}/{num_steps}: Pursuit in progress... ({elapsed_ms:.1f}ms)")

    # Compute execution success
    final_targets = trajectory[-1]
    reached_count = _count_reached_agents(current_starts.positions, final_targets)
    total_time_ms = (time.perf_counter() - total_start) * 1000

    # Calculate Sum of Costs (SoC) - Consistent with the target-disappearance framework
    soc = 0
    for i in range(len(starts.positions)):
        agent_cost = 0
        for step_idx in range(1, len(full_path)):
            if full_path[step_idx][i] == trajectory[step_idx-1][i]:
                agent_cost += 1
                break 
            agent_cost += 1
        soc += agent_cost

    return MTSResult(
        algorithm="incremental",
        solution=full_path,
        segment_solutions=segment_solutions,
        segment_times_ms=segment_times_ms,
        total_time_ms=total_time_ms,
        num_target_steps=last_processed_t + 1,
        num_lacam_calls=len(segment_solutions),
        failed_steps=failed_steps,
        agents_reached=reached_count,
        total_agents=len(starts.positions),
        sum_of_costs=soc,
        total_task_timeout=timeout_reached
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
) -> tuple[MTSResult, MTSResult, MTSResult, MTSResult]:
    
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
        "naive3": "Add targets move",
        "incremental": "Incremental LaCAM*"
    }

    # --- Execution in order: 1 -> 2 -> 3 -> 4 ---

    # 1. NAIVE 1: REPAIR / CHASE
    print(f"\n[1/4] Running ALGORITHM 1: {custom_names['naive1']}...")
    r1 = naive1_repair_chase(
        grid, starts, traj,
        time_limit_ms=time_limit_ms, total_limit_ms=total_limit_ms,
        seed=seed, flg_star=flg_star, verbose=0
    )

    # 2. NAIVE 2: RE-PLAN
    print(f"[2/4] Running ALGORITHM 2: {custom_names['naive2']}...")
    r2 = naive2_replan(
        grid, starts, traj,
        time_limit_ms=time_limit_ms, total_limit_ms=total_limit_ms,
        seed=seed, flg_star=flg_star, verbose=0
    )

    # 3. NAIVE 3: ADD TARGETS MOVEMENT
    print(f"[3/4] Running ALGORITHM 3: {custom_names['naive3']}...")
    r3 = naive3_add_targets_movement(
        grid, starts, traj,
        time_limit_ms=time_limit_ms, total_limit_ms=total_limit_ms,
        seed=seed, flg_star=flg_star, verbose=0
    )

    # 4. INCREMENTAL LACAM*
    print(f"[4/4] Running ALGORITHM 4: {custom_names['incremental']}...")
    r4 = incremental_lacam_search(
        grid, starts, traj,
        time_limit_ms=time_limit_ms, total_limit_ms=total_limit_ms,
        seed=seed, flg_star=flg_star, verbose=0
    )

    # --- SUMMARY DISPLAY ---
    print("\n" + "=" * 65)
    print(f"{'DETAILED COMPARISON SUMMARY':^65}")
    print("=" * 65)
    
    for i, r in enumerate([r1, r2, r3, r4], 1): 
        friendly_name = custom_names.get(r.algorithm, "Unknown")
        print(f"ALGORITHM {i}: {friendly_name} ({r.algorithm.upper()})")
        print(r.summary())
        print("-" * 45)
    
    # --- SPEED-UP ANALYSIS ---
    # Compare Repair (r1) to Re-plan (r2)
    if r1.total_time_ms > 0 and r2.total_time_ms > 0:
        repair_speedup = r2.total_time_ms / r1.total_time_ms
        print(f"\nSpeed-up: {custom_names['naive1']} is {repair_speedup:.2f}x faster than {custom_names['naive2']}")

    # Compute step-wise Speed-up using mean duration per call between Incremental and Re-plan
    if r4.total_time_ms > 0 and r2.total_time_ms > 0:
        avg_r2 = r2.total_time_ms / max(r2.num_lacam_calls, 1)
        avg_r4 = r4.total_time_ms / max(r4.num_lacam_calls, 1)
        inc_speedup = avg_r2 / avg_r4
        print(f"Speed-up: {custom_names['incremental']} is {inc_speedup:.2f}x faster per step than {custom_names['naive2']}")

    # --- Structural Trade-off Evaluation: Incremental vs Repair ---
    if r4.total_time_ms > 0 and r1.total_time_ms > 0:
        # Repair invokes LaCAM exactly once (r1.num_lacam_calls = 1) but spans 500 runtime evaluation steps.
        # Evaluate the factual normalized computational time required to yield a single simulated path transition.
        avg_step_time_r1 = r1.total_time_ms / max(r1.num_target_steps, 1)
        avg_step_time_r4 = r4.total_time_ms / max(r4.num_target_steps, 1)
        
        # Typically Repair exhibits less computational friction due to state blindness; map this scaling factor.
        repair_vs_inc = avg_step_time_r4 / max(avg_step_time_r1, 0.001)
        print(f"Computational Trade-off: {custom_names['naive1']} is {repair_vs_inc:.2f}x faster per step than {custom_names['incremental']}, BUT paid a higher SoC cost.")
        
    print("=" * 65)
    return r1, r2, r3, r4


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    ASSETS = Path("assets")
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