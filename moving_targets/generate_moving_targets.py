import pickle
import random
import sys
from pathlib import Path

import numpy as np

from pycam import get_grid, get_scenario

# --- PART 1: GRID UTILITIES ---


def get_moves(grid, pos):
    """Cells a target can be in at the next step: stay or a free 4-neighbour.
    grid[y, x] -> True: available, False: obstacle."""
    y, x = pos
    height, width = grid.shape
    moves = []
    for dy, dx in [(0, 0), (0, 1), (0, -1), (1, 0), (-1, 0)]:
        ny, nx = y + dy, x + dx
        if 0 <= ny < height and 0 <= nx < width and grid[ny, nx]:
            moves.append((ny, nx))
    return moves


# --- PART 2: TARGET TRAJECTORY GENERATOR (PIBT with random preferences) ---


def pibt_random_step(grid, current):
    """One collision-free step for all targets, using PIBT.

    Every target prefers its possible moves (stay + free neighbours) in a
    random order, so it performs a random walk. PIBT guarantees:
      - no vertex collision: two targets never share a cell,
      - no swap collision: two targets never exchange cells.
    The PIBT is implemented here (not imported from pycam.pibt), so it has no
    notion of goals and targets never freeze.
    """
    n = len(current)
    occ_now = {v: i for i, v in enumerate(current)}  # cell -> target now
    occ_nxt = {}  # cell -> target at the next step
    nxt = [None] * n

    def func_pibt(i):
        cands = get_moves(grid, current[i])
        random.shuffle(cands)  # random preference = random walk
        for v in cands:
            if v in occ_nxt:  # vertex collision
                continue
            j = occ_now.get(v)
            if j is not None and j != i and nxt[j] == current[i]:  # swap
                continue
            nxt[i] = v
            occ_nxt[v] = i
            # priority inheritance: the target standing on v must move away
            if j is not None and j != i and nxt[j] is None and not func_pibt(j):
                continue
            return True
        nxt[i] = current[i]  # no valid move: stay
        occ_nxt[current[i]] = i
        return False

    order = list(range(n))
    random.shuffle(order)  # no fixed priority between targets
    for i in order:
        if nxt[i] is None:
            func_pibt(i)
    return nxt


def generate_moving_targets(grid, initial_goals, steps=10000):
    """Random-walk trajectories for the targets, without collisions.

    trajectory[t][i] = cell of target i at time t (t = 0..steps).
    Uses python's `random`; call random.seed(...) before for reproducibility.
    """
    positions = getattr(initial_goals, "positions", initial_goals)
    current = list(positions)
    num_targets = len(current)
    assert len(set(current)) == num_targets, "two targets start on the same cell"
    sys.setrecursionlimit(max(sys.getrecursionlimit(), 2 * num_targets + 100))

    trajectory = [tuple(current)]
    print(f"Starting random-walk trajectory generation for {num_targets} targets...")
    for t in range(steps):
        current = pibt_random_step(grid, current)
        trajectory.append(tuple(current))
        if (t + 1) % 1000 == 0:
            print(f"Progress: {t + 1}/{steps} steps completed.")
    return trajectory


def check_collisions(trajectory):
    """Return (True, "") if collision-free, else (False, description).
    Checks vertex collisions and swaps (edge collisions)."""
    for t, now in enumerate(trajectory):
        if len(set(now)) < len(now):
            return False, f"vertex collision at step {t}"
        if t > 0:
            prev = trajectory[t - 1]
            where_prev = {v: i for i, v in enumerate(prev)}
            for i, v in enumerate(now):
                j = where_prev.get(v)
                if j is not None and j != i and now[j] == prev[i]:
                    return False, f"swap between targets {i} and {j} at step {t}"
    return True, ""


# --- PART 3: FILE GENERATORS (MovingAI Format) ---


def save_custom_instance(grid, starts_pos, goals_pos, map_name="custom_map"):
    """Saves the grid and scenario into .map and .scen files."""
    assets_dir = Path(__file__).resolve().parents[1] / "assets"  # repo-root assets/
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
            row = "".join(["." if cell else "@" for cell in grid[y]])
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


def generate_full_experiment_instance(
    num_agents=400, steps=10000, map_name="random-32-32-10", scen_name=None
):
    """
    Main pipeline: manages map reuse, agent count constraints, and trajectory
    generation.

    scen_name: scenario file name without ".scen" (default: map_name).
        For the benchmark in assets/ use scen_name="random-32-32-10-random-1".
    A new random map is created only if the map file does NOT exist; an
    existing map is never overwritten.
    """
    assets_dir = Path(__file__).resolve().parents[1] / "assets"  # repo-root assets/
    assets_dir.mkdir(exist_ok=True)

    scen_name = scen_name or map_name
    map_path = assets_dir / f"{map_name}.map"
    scen_path = assets_dir / f"{scen_name}.scen"

    if map_path.exists() and scen_path.exists():
        print(f"\n[+] Instance files for '{map_name}' found. Keeping existing map and generating new trajectory.")
    elif map_path.exists():
        raise FileNotFoundError(
            f"{map_path} exists but {scen_path} does not. Pass scen_name= "
            f"(e.g. 'random-32-32-10-random-1'); the existing map is not overwritten."
        )
    else:
        print(f"\n[-] Instance files for '{map_name}' not found. Generating a new map.")
        h, w = 32, 32
        grid = np.ones((h, w), dtype=bool)
        for y in range(h):
            for x in range(w):
                if random.random() < 0.10:  # 10% obstacle density
                    grid[y, x] = False

        passable_tuples = [tuple(p) for p in np.argwhere(grid)]
        if len(passable_tuples) < num_agents * 2:
            return generate_full_experiment_instance(num_agents, steps, map_name, scen_name)

        points = random.sample(passable_tuples, num_agents * 2)
        save_custom_instance(grid, points[:num_agents], points[num_agents:], map_name)
        scen_path = assets_dir / f"{map_name}.scen"

    grid_loaded = get_grid(map_path)

    print(f"Loading scenario for the first {num_agents} agents from the file.")
    starts, initial_goals = get_scenario(scen_path, num_agents)
    if len(starts) < num_agents:
        raise ValueError(f"{scen_path} has only {len(starts)} agents, {num_agents} requested")

    print(f"Generating {steps} steps for {num_agents} moving targets...")
    trajectory = generate_moving_targets(grid_loaded, initial_goals, steps=steps)

    ok, msg = check_collisions(trajectory)
    assert ok, f"target trajectory has a collision: {msg}"
    print("Target trajectory is collision-free.")

    traj_path = assets_dir / f"{map_name}_trajectory.pkl"
    with open(traj_path, "wb") as f:
        pickle.dump(trajectory, f)

    print(f"Trajectory saved successfully to {traj_path}")
    return grid_loaded, starts, trajectory


# --- EXECUTION ---

if __name__ == "__main__":
    grid, starts, trajectory = generate_full_experiment_instance(
        num_agents=20, map_name="random-32-32-10", scen_name="random-32-32-10-random-1"
    )

    print("\n--- Generation Success ---")
    print(f"Grid Size: {grid.shape[0]}x{grid.shape[1]}")
    print(f"Number of agents: {len(starts.positions)}")
