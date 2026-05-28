import numpy as np
import random
import pickle
import re
from pathlib import Path
from pycam import LaCAM, get_grid, get_scenario
from pycam.mapf_utils import Config, Coord
from pycam.pibt import PIBT

class RandomDistTable:
    def __init__(self, grid):
        self.grid = grid
    def get(self, pos):
        # Returns a random value so that PIBT selects a random direction
        return random.random()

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
    # Convert initial positions to a LIST so the library can modify them
    current_config = Config(list(initial_goals.positions))
    
    trajectory = [tuple(current_config.positions)]
    
    # Create random distance tables for each target
    dist_tables = [RandomDistTable(grid) for _ in range(num_agents)]
    pibt_solver = PIBT(dist_tables, initial_goals)
    
    print(f"Starting PIBT trajectory generation for {num_agents} targets...")

    for t in range(steps):
        # Initialize next_config with a LIST of NIL_COORDs- empty values
        # Using a list allows 'Q_to[i] = v' to work inside the library
        next_positions = [pibt_solver.NIL_COORD] * num_agents
        next_config = Config(next_positions)
        
        # Random priority order for this step
        order = list(range(num_agents))
        random.shuffle(order)
        
        # Run the library PIBT step
        success = pibt_solver.step(current_config, next_config, order)
        
        if not success:
            # This is very rare with random targets, but good to catch
            print(f"Warning: PIBT failed to find a valid move for all agents at step {t}")

        # Store result and update current for next iteration
        trajectory.append(tuple(next_config.positions))
        current_config = next_config
        
        if (t + 1) % 1000 == 0:
            print(f"Progress: {t + 1}/{steps} steps completed.")
            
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

def generate_full_experiment_instance(num_agents=400, steps=10000, map_name="random-32-32-10"):
    """
    Main pipeline: Manages map reuse, agent count constraints, and trajectory generation.
    """
    assets_dir = Path("assets")
    assets_dir.mkdir(exist_ok=True)
    
    map_path = assets_dir / f"{map_name}.map"
    scen_path = assets_dir / f"{map_name}.scen"
    
    # Automated decision logic: Reuse if files exist, otherwise create a new map
    if map_path.exists() and scen_path.exists():
        print(f"\n[+] Instance files for '{map_name}' found. Automatically keeping existing map and generating new trajectory.")
        choice = '2'
    else:
        print(f"\n[-] Instance files for '{map_name}' not found. Generating a new map.")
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
    # Standard benchmark: using N agents
    grid, starts, trajectory = generate_full_experiment_instance(num_agents=100, map_name="random-32-32-10")
    
    print("\n--- Generation Success ---")
    print(f"Grid Size: {grid.shape[0]}x{grid.shape[1]}")
    print(f"Number of agents: {len(starts.positions)}")