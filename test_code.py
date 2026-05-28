import numpy as np
import random
import pickle
import re
from pathlib import Path
from pycam import LaCAM, get_grid, get_scenario
from pycam.mapf_utils import Config

# --- PART 1: GRID UTILITIES ---

def get_neighbors(grid, pos):
    """
    Finds valid neighbors in the 2D boolean numpy array.
    grid[y, x] -> True: available, False: obstacle.
    Includes the option to stay in place (0, 0).
    """
    y, x = pos
    height, width = grid.shape
    neighbors = []
    
    # 4-connected movement (Up, Down, Left, Right) + Staying in place
    for dy, dx in [(0, 1), (0, -1), (1, 0), (-1, 0), (0, 0)]:
        ny, nx = y + dy, x + dx
        
        # Check boundaries and if cell is passable
        if 0 <= ny < height and 0 <= nx < width:
            if grid[ny, nx]:
                neighbors.append((ny, nx))
    return neighbors

# --- PART 2: TARGET TRAJECTORY GENERATOR (Mini-PIBT Logic) ---

def generate_moving_targets(grid, initial_goals, steps=10000):
    num_agents = len(initial_goals.positions)
    current_positions = list(initial_goals.positions)
    trajectory = [tuple(current_positions)]

    for t in range(steps):
        # אתחול לכל צעד זמן
        next_positions = [None] * num_agents
        occupied_now = set() # משבצות שכבר שוריינו לצעד הבא

        # קביעת סדר עדיפויות רנדומלי לצעד הנוכחי
        priorities = list(range(num_agents))
        random.shuffle(priorities)

        # פונקציה רקורסיבית פנימית לפי אלגוריתם PIBT
        def pibt(i):
            curr_pos = current_positions[i]
            neighbors = get_neighbors(grid, curr_pos)
            random.shuffle(neighbors) # רנדומליות בתנועת המטרות

            for n in neighbors:
                if n in occupied_now:
                    continue
                
                # מניעת Edge Collision (החלפה)
                # אם מישהו כבר בחר לנוע למיקום הנוכחי שלי מהמיקום שאני רוצה (n)
                skip = False
                for j in range(num_agents):
                    if next_positions[j] == curr_pos and current_positions[j] == n:
                        skip = True
                        break
                if skip: continue

                # שריון זמני של המקום
                next_positions[i] = n
                occupied_now.add(n)

                # בדיקה אם יש שם סוכן אחר שצריך "לדחוף"
                # מחפשים סוכן j שעומד ב-n ועוד לא קיבל החלטה
                target_agent = None
                for j in range(num_agents):
                    if current_positions[j] == n and next_positions[j] is None:
                        target_agent = j
                        break
                
                # אם יש שם מישהו, ננסה להזיז אותו (רקורסיה)
                if target_agent is not None:
                    if not pibt(target_agent):
                        # אם הוא לא הצליח לזוז, אני לא יכול להיכנס לשם
                        next_positions[i] = None
                        occupied_now.remove(n)
                        continue
                
                return True
            return False

        # הרצת ה-PIBT לכל הסוכנים לפי סדר העדיפויות
        for agent_idx in priorities:
            if next_positions[agent_idx] is None:
                pibt(agent_idx)
        
        # עדכון המיקומים לסוף הצעד
        current_positions = next_positions
        trajectory.append(tuple(current_positions))

    return trajectory

# --- PART 3: FILE GENERATORS (MovingAI Format) ---

def save_custom_instance(grid, starts_pos, goals_pos, map_name="custom_map"):
    """
    Saves the grid and scenario into .map and .scen files.
    """
    assets_dir = Path("assets")
    assets_dir.mkdir(exist_ok=True)
    
    map_file = assets_dir / f"{map_name}.map"
    scen_file = assets_dir / f"{map_name}.scen"
    
    height, width = grid.shape
    with open(map_file, "w") as f:
        f.write("type octile\n")
        f.write(f"height {height}\n")
        f.write(f"width {width}\n")
        f.write("map\n")
        for y in range(height):
            row = "".join(["." if cell else "T" for cell in grid[y]])
            f.write(f"{row}\n")
            
    with open(scen_file, "w") as f:
        f.write("version 1\n")
        for i in range(len(starts_pos)):
            sy, sx = starts_pos[i]
            gy, gx = goals_pos[i]
            line = f"0\t{map_name}.map\t{width}\t{height}\t{sx}\t{sy}\t{gx}\t{gy}\t0.0\n"
            f.write(line)
            
    print(f"Files saved: {map_file} and {scen_file}")
    return map_file, scen_file

# --- PART 4: FULL AUTOMATED PIPELINE ---

def generate_full_experiment_instance(num_agents=400, steps=10000, map_name="random-32-32-10"):
    """
    Main pipeline: Manages map reuse, agent count constraints, and trajectory generation.
    """
    assets_dir = Path("assets")
    assets_dir.mkdir(exist_ok=True)
    
    map_path = assets_dir / f"{map_name}.map"
    scen_path = assets_dir / f"{map_name}.scen"
    
    # Decision logic for existing files
    if map_path.exists() and scen_path.exists():
        print(f"\n[!] Instance files for '{map_name}' already exist.")
        choice = input("Enter '1' to generate NEW map, or '2' to keep map and generate ONLY new trajectory: ")
    else:
        choice = '1'

    if choice == '1':
        # Logic for creating a brand new random world
        print(f"Generating new random map and scenario...")
        h, w = 32, 32
        grid = np.ones((h, w), dtype=bool)
        for y in range(h):
            for x in range(w):
                if random.random() < 0.10: # 10% obstacle density
                    grid[y, x] = False
        
        passable_indices = np.argwhere(grid == True)
        passable_tuples = [tuple(p) for p in passable_indices]
        
        if len(passable_tuples) < num_agents * 2:
            return generate_full_experiment_instance(num_agents, steps, map_name)

        points = random.sample(passable_tuples, num_agents * 2)
        starts_pos = points[:num_agents]
        goals_pos = points[num_agents:]
        
        save_custom_instance(grid, starts_pos, goals_pos, map_name)
    
    # Reload files using the specified num_agents limit
    grid_loaded = get_grid(map_path)
    
    # Crucial Change: We no longer count all lines in the file. 
    # get_scenario will naturally take only the first 'num_agents' lines.
    print(f"Loading scenario for the first {num_agents} agents from the file.")
    
    try:
        starts, initial_goals = get_scenario(scen_path, num_agents)
    except Exception as e:
        print(f"Error loading scenario: {e}")
        print("Check if the .scen file has enough agents for your N request.")
        return None
    
    # Generate the target movement trajectory
    print(f"Generating {steps} steps for {num_agents} moving targets...")
    trajectory = generate_moving_targets(grid_loaded, initial_goals, steps=steps)
    
    # Save the result to a pickle file
    traj_path = assets_dir / f"{map_name}_trajectory.pkl"
    with open(traj_path, "wb") as f:
        pickle.dump(trajectory, f)
        
    print(f"Trajectory saved successfully to {traj_path}")
    return grid_loaded, starts, trajectory

# --- EXECUTION ---

if __name__ == "__main__":
    # Standard benchmark: using N=400 agents
    grid, starts, trajectory = generate_full_experiment_instance(num_agents=400, map_name="random-32-32-10")
    
    print("\n--- Generation Success ---")
    print(f"Grid Size: {grid.shape[0]}x{grid.shape[1]}")
    print(f"Number of agents: {len(starts.positions)}")



###################### naive_moving_target.py 5/5/26 ######################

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

Naive Solution 1 – "Add Targets Movement" (fast, lower quality):
    Step 0: Run LaCAM normally from scen_starts → trajectory[0].   (same as regular LaCAM)
    Then for each target step G=trajectory[t] → G'=trajectory[t+1]:
        - Targets moved. Run LaCAM from current agent positions to G'.
        - Reuse the SAME planner object (search state carries over).
        - Concatenate the new path segment.
    Cheap because the planner reuses its internal search tree.

Naive Solution 2 – "Re-plan" (slow, higher quality):
    Step 0: Run LaCAM normally from scen_starts → trajectory[0].   (same as regular LaCAM)
    Then for each target step G=trajectory[t] → G'=trajectory[t+1]:
        - Targets moved. Create a FRESH LaCAM planner and solve from scratch.
        - No search state is reused.
    Expensive but produces the best solution quality each step.
"""

import time
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from pycam import LaCAM, get_grid, get_scenario
from pycam.mapf_utils import Config


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class MTSResult:
    """Holds the full output of a moving-target search run."""

    algorithm: str
    solution: list                  # Full concatenated path: list of position-tuples per timestep
    segment_solutions: list         # Raw LaCAM solution per segment
    segment_times_ms: list[float]   # Wall-clock time (ms) per LaCAM call
    total_time_ms: float
    num_target_steps: int           # How many G→G' transitions were solved
    num_lacam_calls: int            # Total number of LaCAM invocations
    failed_steps: list[int]         # Step indices where LaCAM found no solution

    @property
    def total_path_length(self) -> int:
        return len(self.solution)

    def summary(self) -> str:
        lines = [
            f"=== {self.algorithm.upper()} Result ===",
            f"  Target steps solved : {self.num_target_steps}",
            f"  LaCAM calls         : {self.num_lacam_calls}",
            f"  Failed steps        : {len(self.failed_steps)} {self.failed_steps}",
            f"  Total path length   : {self.total_path_length} timesteps",
            f"  Total time          : {self.total_time_ms:.1f} ms",
            f"  Avg time / call     : {self.total_time_ms / max(self.num_lacam_calls, 1):.1f} ms",
        ]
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


def _append_segment(full_path, seg_positions):
    """
    Append a new segment to the full path.
    Skips the first config of the segment if full_path is non-empty,
    because it duplicates the last config already in full_path.
    """
    if full_path:
        seg_positions = seg_positions[1:]
    full_path.extend(seg_positions)


# ---------------------------------------------------------------------------
# Shared initial solve (Step 0) — identical for both naive algorithms
# ---------------------------------------------------------------------------

def _initial_solve(planner, grid, starts, trajectory, time_limit_ms, seed, flg_star, verbose):
    """
    Step 0: plain LaCAM from scen_starts → trajectory[0].
    This is exactly regular LaCAM — no modification at all.
    Returns (full_path, current_starts, success).
    """
    initial_goals = _tuples_to_config(trajectory[0])

    if verbose >= 1:
        print("[step 0] Initial solve: agent starts → trajectory[0] (regular LaCAM)")

    solution, elapsed_ms = _run_lacam(
        planner, grid, starts, initial_goals,
        time_limit_ms, seed, flg_star, verbose
    )

    if solution is None or len(solution) == 0:
        if verbose >= 1:
            print(f"[step 0] FAILED — LaCAM could not reach initial target positions. ({elapsed_ms:.0f}ms)")
        return [], starts, False

    seg_positions = _solution_to_position_list(solution)
    full_path = []
    _append_segment(full_path, seg_positions)
    current_starts = _tuples_to_config(seg_positions[-1])

    if verbose >= 1:
        print(f"[step 0] OK — agents reached trajectory[0] in {len(seg_positions)} steps ({elapsed_ms:.0f}ms)\n")

    return full_path, current_starts, True


# ---------------------------------------------------------------------------
# Naive Algorithm 1 – Add Targets Movement (reuse planner)
# ---------------------------------------------------------------------------

def naive1_add_targets_movement(
    grid,
    starts: Config,
    trajectory: list,
    *,
    time_limit_ms: int = 5000,
    seed: int = 0,
    flg_star: bool = True,
    verbose: int = 1,
) -> MTSResult:
    """
    Naive 1: one planner instance for the entire run.

    Step 0 (outside loop): scen_starts → trajectory[0]   — plain LaCAM
    Loop t=0..N-1:         current_pos → trajectory[t+1] — same planner reused
    """
    total_start = time.perf_counter()
    segment_solutions = []
    segment_times_ms = []
    failed_steps = []

    # One planner for the entire run
    planner = LaCAM()

    # ----------------------------------------------------------------
    # Step 0: initial solve — identical to regular LaCAM
    # ----------------------------------------------------------------
    full_path, current_starts, ok = _initial_solve(
        planner, grid, starts, trajectory,
        time_limit_ms, seed, flg_star, verbose
    )
    if not ok:
        total_time_ms = (time.perf_counter() - total_start) * 1000
        return MTSResult(
            algorithm="naive1", solution=[], segment_solutions=[],
            segment_times_ms=[], total_time_ms=total_time_ms,
            num_target_steps=0, num_lacam_calls=1, failed_steps=[-1],
        )

    num_steps = len(trajectory) - 1   # number of G→G' transitions

    # ----------------------------------------------------------------
    # Loop: targets move G → G', agents chase with SAME planner
    # ----------------------------------------------------------------
    for t in range(num_steps):
        goals_t = _tuples_to_config(trajectory[t + 1])

        # Same planner object — internal search tree carries over
        solution, elapsed_ms = _run_lacam(
            planner, grid, current_starts, goals_t,
            time_limit_ms, seed, flg_star, verbose
        )
        segment_times_ms.append(elapsed_ms)

        if solution is None or len(solution) == 0:
            failed_steps.append(t)
            segment_solutions.append(None)
            if verbose >= 1:
                print(f"[naive1] Step {t:>5}/{num_steps}: FAILED ({elapsed_ms:.0f}ms). Agents stay put.")
            continue

        seg_positions = _solution_to_position_list(solution)
        segment_solutions.append(solution)
        _append_segment(full_path, seg_positions)
        current_starts = _tuples_to_config(seg_positions[-1])

        if verbose >= 1:
            print(
                f"[naive1] Step {t:>5}/{num_steps}: "
                f"seg_len={len(seg_positions):>4}  "
                f"time={elapsed_ms:>7.1f}ms"
            )

    total_time_ms = (time.perf_counter() - total_start) * 1000
    return MTSResult(
        algorithm="naive1",
        solution=full_path,
        segment_solutions=segment_solutions,
        segment_times_ms=segment_times_ms,
        total_time_ms=total_time_ms,
        num_target_steps=num_steps,
        num_lacam_calls=1 + len(segment_solutions),   # +1 for step 0
        failed_steps=failed_steps,
    )


# ---------------------------------------------------------------------------
# Naive Algorithm 2 – Full Re-plan from scratch each step
# ---------------------------------------------------------------------------

def naive2_replan(
    grid,
    starts: Config,
    trajectory: list,
    *,
    time_limit_ms: int = 5000,
    seed: int = 0,
    flg_star: bool = True,
    verbose: int = 1,
) -> MTSResult:
    """
    Naive 2: fresh planner for every step.

    Step 0 (outside loop): scen_starts → trajectory[0]   — plain LaCAM
    Loop t=0..N-1:         current_pos → trajectory[t+1] — NEW planner each time
    """
    total_start = time.perf_counter()
    segment_solutions = []
    segment_times_ms = []
    failed_steps = []

    # Step 0 uses a fresh planner
    planner = LaCAM()

    # ----------------------------------------------------------------
    # Step 0: initial solve — identical to regular LaCAM
    # ----------------------------------------------------------------
    full_path, current_starts, ok = _initial_solve(
        planner, grid, starts, trajectory,
        time_limit_ms, seed, flg_star, verbose
    )
    if not ok:
        total_time_ms = (time.perf_counter() - total_start) * 1000
        return MTSResult(
            algorithm="naive2", solution=[], segment_solutions=[],
            segment_times_ms=[], total_time_ms=total_time_ms,
            num_target_steps=0, num_lacam_calls=1, failed_steps=[-1],
        )

    num_steps = len(trajectory) - 1

    # ----------------------------------------------------------------
    # Loop: targets move G → G', agents re-plan with FRESH planner
    # ----------------------------------------------------------------
    for t in range(num_steps):
        goals_t = _tuples_to_config(trajectory[t + 1])

        # Fresh planner every step — zero search state reused
        planner = LaCAM()

        solution, elapsed_ms = _run_lacam(
            planner, grid, current_starts, goals_t,
            time_limit_ms, seed, flg_star, verbose
        )
        segment_times_ms.append(elapsed_ms)

        if solution is None or len(solution) == 0:
            failed_steps.append(t)
            segment_solutions.append(None)
            if verbose >= 1:
                print(f"[naive2] Step {t:>5}/{num_steps}: FAILED ({elapsed_ms:.0f}ms). Agents stay put.")
            continue

        seg_positions = _solution_to_position_list(solution)
        segment_solutions.append(solution)
        _append_segment(full_path, seg_positions)
        current_starts = _tuples_to_config(seg_positions[-1])

        if verbose >= 1:
            print(
                f"[naive2] Step {t:>5}/{num_steps}: "
                f"seg_len={len(seg_positions):>4}  "
                f"time={elapsed_ms:>7.1f}ms"
            )

    total_time_ms = (time.perf_counter() - total_start) * 1000
    return MTSResult(
        algorithm="naive2",
        solution=full_path,
        segment_solutions=segment_solutions,
        segment_times_ms=segment_times_ms,
        total_time_ms=total_time_ms,
        num_target_steps=num_steps,
        num_lacam_calls=1 + len(segment_solutions),   # +1 for step 0
        failed_steps=failed_steps,
    )


# ---------------------------------------------------------------------------
# Comparison runner
# ---------------------------------------------------------------------------

def run_comparison(
    grid,
    starts: Config,
    trajectory: list,
    *,
    max_steps: Optional[int] = None,
    time_limit_ms: int = 5000,
    seed: int = 0,
    flg_star: bool = True,
    verbose: int = 1,
) -> tuple[MTSResult, MTSResult]:

    traj = trajectory[:max_steps + 1] if max_steps else trajectory

    print(f"\nRunning Naive 1 (add targets movement) for {len(traj)-1} steps...")
    r1 = naive1_add_targets_movement(
        grid, starts, traj,
        time_limit_ms=time_limit_ms, seed=seed,
        flg_star=flg_star, verbose=verbose,
    )

    print(f"\nRunning Naive 2 (re-plan) for {len(traj)-1} steps...")
    r2 = naive2_replan(
        grid, starts, traj,
        time_limit_ms=time_limit_ms, seed=seed,
        flg_star=flg_star, verbose=verbose,
    )

    print("\n" + "=" * 50)
    print(r1.summary())
    print()
    print(r2.summary())
    print("=" * 50)
    if r1.total_path_length > 0 and r2.total_path_length > 0:
        print(f"\nSpeed-up  (naive1 vs naive2): {r2.total_time_ms / max(r1.total_time_ms, 1e-9):.2f}x faster")
        print(f"Path-len  (naive1 vs naive2): {r1.total_path_length / max(r2.total_path_length, 1):.2f}x longer")

    return r1, r2


# ---------------------------------------------------------------------------
# Persistence helpers
# ---------------------------------------------------------------------------

def save_result(result: MTSResult, path: Path) -> None:
    with open(path, "wb") as f:
        pickle.dump(result, f)
    print(f"Result saved to {path}")


def load_result(path: Path) -> MTSResult:
    with open(path, "rb") as f:
        return pickle.load(f)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    ASSETS = Path("assets")
    MAP_NAME = "random-32-32-10"

    grid = get_grid(ASSETS / f"{MAP_NAME}.map")
    starts, initial_goals = get_scenario(ASSETS / f"{MAP_NAME}.scen", 400)

    with open(ASSETS / f"{MAP_NAME}_trajectory.pkl", "rb") as f:
        trajectory = pickle.load(f)

    print(f"Loaded trajectory with {len(trajectory)} configs ({len(trajectory)-1} steps).")
    print(f"Number of agents : {len(starts.positions)}")

    # Sanity check
    print("\n--- Sanity Check ---")
    print(f"trajectory[0]  : {trajectory[0]}")
    print(f"initial_goals  : {tuple(initial_goals.positions)}")
    assert set(trajectory[0]) == set(tuple(p) for p in initial_goals.positions), \
        "MISMATCH: trajectory was generated with different goals than current .scen file!"
    print("OK — trajectory and scenario are consistent.\n")

    r1, r2 = run_comparison(
        grid,
        starts,          # real agent starting positions from .scen
        trajectory,      # pre-generated target trajectory
        max_steps=20,
        time_limit_ms=5000,
        verbose=1,
    )