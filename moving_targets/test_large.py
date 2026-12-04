"""Stage 2: the 32x32 map random-32-32-10 (needs assets/random-32-32-10.map + .scen).

    pytest moving_targets/test_large.py -v
"""

import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from lacam_mt import LaCAMMovingTargets, validate_mt_result  # noqa: E402
from run_mt import make_instance  # noqa: E402

ASSETS = HERE.parent / "assets"
MAP = ASSETS / "random-32-32-10.map"
# accept both scenario names
SCEN = next((p for p in [ASSETS / "random-32-32-10-random-1.scen",
                         ASSETS / "random-32-32-10.scen"] if p.exists()), None)
pytestmark = pytest.mark.skipif(SCEN is None or not MAP.exists(),
                                reason="random-32-32-10 map / scen not found in assets/")


def test_static_targets_is_classic_lacam():
    grid, starts, traj = make_instance(MAP, SCEN, 30, 0, seed=0)
    res = LaCAMMovingTargets(grid, starts, traj[:1]).run()
    validate_mt_result(grid, starts, res)
    assert res.status == "SOLVED"


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("n", [5, 15, 30])
def test_random_moving_targets(n, seed):
    grid, starts, traj = make_instance(MAP, SCEN, n, 1500, seed)
    res = LaCAMMovingTargets(grid, starts, traj, seed=seed).run(max_steps=1500)
    validate_mt_result(grid, starts, res)
    assert res.status == "SOLVED"


@pytest.mark.parametrize("seed", range(3))
def test_scratch_never_collides(seed):
    grid, starts, traj = make_instance(MAP, SCEN, 15, 600, seed)
    res = LaCAMMovingTargets(grid, starts, traj, reuse_search=False,
                             max_expansions_per_step=20_000, seed=seed).run(max_steps=600)
    validate_mt_result(grid, starts, res)


def test_reproducible():
    runs = [LaCAMMovingTargets(*make_instance(MAP, SCEN, 10, 500, 7), seed=7,
                               step_time_ms=None, step_refine_iters=100).run(500).agent_traj
            for _ in range(2)]
    assert runs[0] == runs[1]
