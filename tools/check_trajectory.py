import pickle
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]  # repo root (this file lives in tools/)

def check_collisions(sequence):
    for t in range(len(sequence)):
        # Check for Vertex Collision (two agents in the same cell at the same time)
        if len(set(sequence[t])) < len(sequence[t]):
            print(f"Vertex Collision at step {t}!")
            return False
        
        # Check for Edge Collision (two agents swapping positions)
        if t > 0:
            for i in range(len(sequence[t])):
                for j in range(len(sequence[t])):
                    if i != j:
                        if sequence[t-1][i] == sequence[t][j] and \
                           sequence[t][i] == sequence[t-1][j]:
                            print(f"Edge Collision between agent {i} and {j} at step {t}!")
                            return False
    return True

# 1. First, load the file
with open(ROOT / "assets" / "random-32-32-10_trajectory.pkl", "rb") as f:
    loaded_sequence = pickle.load(f)

# 2. Now the check can be executed
print(f"Total steps in sequence: {len(loaded_sequence)}")
print(f"Number of targets: {len(loaded_sequence[0])}")

if check_collisions(loaded_sequence):
    print("The trajectory is 100% collision-free!")
else:
    print("Collisions detected!")

# 3. Print the first 10 steps to visualize movement
print("\nFirst 2 steps:")
for t in range(min(2, len(loaded_sequence))):
    print(f"Step {t}: {loaded_sequence[t]}")