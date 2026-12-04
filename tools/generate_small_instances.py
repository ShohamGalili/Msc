"""Generate 100 small test instances (map + scen) in assets/small/.

Sizes 2x2 and 3x3, 2 or 3 agents. Each instance gets its own .map and .scen:
    assets/small/small-<H>x<W>-a<N>-<difficulty>-<idx>.map / .scen

Rules for every instance:
  * the free cells are 4-connected (no target is unreachable),
  * free cells >= agents + 1 (at least one empty cell, so the agents can move),
  * starts are distinct, goals are distinct, no agent starts on its own goal,
  * no two instances are identical (same grid + same starts + same goals).

Difficulty (heuristic, used only for labelling / analysis):
  slack     = free cells - agents       (how much room there is to manoeuvre)
  conflicts = head-on swaps (s_i == g_j and s_j == g_i)
              + agents whose goal cell is another agent's start
  hard   : slack <= 1, or slack == 2 with conflicts >= 1
  easy   : slack >= 4 and conflicts == 0
  medium : everything else

Deterministic (seeded): re-running produces the same 100 files.
Usage:  python tools/generate_small_instances.py
"""

import random
from collections import deque
from itertools import product
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parents[1] / "assets" / "small"  # repo-root assets/small (this file lives in tools/)
SEED = 2026

# (height, width, difficulty) -> how many instances; total = 100
# (2x2 has at most 4 free cells, so it can never be "easy")
QUOTAS = {
    (2, 2, "medium"): 15,
    (2, 2, "hard"): 15,
    (3, 3, "easy"): 33,
    (3, 3, "medium"): 19,
    (3, 3, "hard"): 18,
}
MAX_OBSTACLES = {(2, 2): 1, (3, 3): 5}


def neighbors(free, cell):
    y, x = cell
    for dy, dx in [(0, 1), (1, 0), (0, -1), (-1, 0)]:
        c = (y + dy, x + dx)
        if c in free:
            yield c


def bfs_dist(free, src):
    dist = {src: 0}
    q = deque([src])
    while q:
        v = q.popleft()
        for u in neighbors(free, v):
            if u not in dist:
                dist[u] = dist[v] + 1
                q.append(u)
    return dist


def difficulty(free_count, starts, goals):
    n = len(starts)
    slack = free_count - n
    swaps = sum(
        1
        for i in range(n)
        for j in range(i + 1, n)
        if starts[i] == goals[j] and starts[j] == goals[i]
    )
    blocked = sum(1 for i in range(n) if goals[i] in starts)  # goal = someone's start
    conflicts = swaps + blocked
    if slack <= 1 or (slack == 2 and conflicts >= 1):
        return "hard"
    if slack >= 4 and conflicts == 0:
        return "easy"
    return "medium"


def random_instance(h, w):
    cells = list(product(range(h), range(w)))
    k = random.randint(0, MAX_OBSTACLES[(h, w)])
    obstacles = set(random.sample(cells, k))
    free = [c for c in cells if c not in obstacles]
    n = random.choice([2, 3])
    if len(free) < n + 1:
        return None
    if len(bfs_dist(set(free), free[0])) != len(free):  # not connected
        return None
    starts = random.sample(free, n)
    goals = random.sample(free, n)
    if any(s == g for s, g in zip(starts, goals)):
        return None
    return obstacles, free, starts, goals


def write_instance(name, h, w, obstacles, free, starts, goals):
    map_name = f"{name}.map"
    rows = [
        "".join("@" if (y, x) in obstacles else "." for x in range(w))
        for y in range(h)
    ]
    (OUT_DIR / map_name).write_text(
        f"type octile\nheight {h}\nwidth {w}\nmap\n" + "\n".join(rows) + "\n"
    )
    free_set = set(free)
    lines = ["version 1"]
    for (sy, sx), (gy, gx) in zip(starts, goals):
        d = bfs_dist(free_set, (sy, sx))[(gy, gx)]
        # MovingAI format: bucket map W H start_x start_y goal_x goal_y length
        lines.append(f"0\t{map_name}\t{w}\t{h}\t{sx}\t{sy}\t{gx}\t{gy}\t{d:.8f}")
    (OUT_DIR / f"{name}.scen").write_text("\n".join(lines) + "\n")


def main():
    random.seed(SEED)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    seen = set()
    idx = 0
    for (h, w, level), quota in QUOTAS.items():
        made = 0
        while made < quota:
            inst = random_instance(h, w)
            if inst is None:
                continue
            obstacles, free, starts, goals = inst
            if difficulty(len(free), starts, goals) != level:
                continue
            key = (h, w, frozenset(obstacles), tuple(starts), tuple(goals))
            if key in seen:
                continue
            seen.add(key)
            idx += 1
            made += 1
            name = f"small-{h}x{w}-a{len(starts)}-{level}-{idx:03d}"
            write_instance(name, h, w, obstacles, free, starts, goals)
    print(f"wrote {idx} instances to {OUT_DIR}")


if __name__ == "__main__":
    main()
