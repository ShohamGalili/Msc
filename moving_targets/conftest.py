"""Show the solver's result next to PASSED/FAILED in `pytest -v`.

A test module that defines a list RESULTS of (actual status, expected status
or None) gets, for each test, e.g.
    PASSED  [got NO_SOLUTION, expected NO_SOLUTION]
    PASSED  [SOLVED x87, NO_SOLUTION x9]       (many runs in one test)
"""

from collections import Counter

import pytest


def _results(item):
    return getattr(getattr(item, "module", None), "RESULTS", None)


def pytest_runtest_setup(item):
    res = _results(item)
    if res is not None:
        res.clear()


def _summary(results):
    if len(results) == 1:
        got, exp = results[0]
        return f"got {got}, expected {exp}" if exp else f"got {got}"
    counts = Counter(got for got, _ in results)
    return ", ".join(f"{s} x{n}" for s, n in sorted(counts.items(), key=lambda c: c[0] != "SOLVED"))


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    rep = (yield).get_result()
    res = _results(item)
    if rep.when == "call" and res:
        rep.mt_summary = _summary(res)


def pytest_report_teststatus(report, config):
    summary = getattr(report, "mt_summary", None)
    if summary is None or report.when != "call":
        return None
    if hasattr(report, "wasxfail"):  # known failure: XFAIL = still fails, XPASS = now fixed
        if report.skipped:
            return "xfailed", "x", (f"XFAIL  [{summary}]", {"yellow": True})
        return "xpassed", "X", (f"XPASS  [{summary}]", {"yellow": True})
    if report.passed:
        return "passed", ".", (f"PASSED  [{summary}]", {"green": True})
    if report.failed:
        return "failed", "F", (f"FAILED  [{summary}]", {"red": True})
    return None
