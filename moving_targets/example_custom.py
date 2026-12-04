"""Minimal example: run the algorithm on a hand-made instance.

    python moving_targets/example_custom.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lacam_mt import LaCAMMovingTargets, validate_mt_result  # noqa: E402

# 5x5 grid, True = free, False = obstacle
grid = np.ones((5, 5), dtype=bool)
grid[2, 1:4] = False

starts = [(0, 0), (4, 4)]  # agent i starts here, cells are (row, col)

# trajectory[t][i] = cell of target i at time t (targets stay after the last entry)
trajectory = [
    ((4, 0), (0, 4)),
    ((4, 1), (0, 3)),
    ((4, 2), (0, 2)),
    ((3, 2), (1, 2)),
]

res = LaCAMMovingTargets(grid, starts, trajectory).run(max_steps=100)
validate_mt_result(grid, starts, res)  # raises if the run is invalid

print("status       :", res.status)
print("capture times:", res.capture_time)
for t, (A, T) in enumerate(zip(res.agent_traj, res.target_traj)):
    print(f"t={t}  agents={A}  targets={T}")
