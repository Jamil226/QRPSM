"""Sanity tests: run with `python3 -m pytest tests/` or plain python3."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qrpsm import basis, problems, replication as rep  # noqa: E402


def test_table1_published_convention_exact():
    comp = rep.compare_table(rep.TABLE1, rep.table1_term,
                             convention="published", kmax=9)
    assert comp["n_match_rounding"] == comp["n_entries"] == 96


def test_tables_3_4_exact():
    for table, fn in [(rep.TABLE3, rep.table3_term),
                      (rep.TABLE4, rep.table4_term)]:
        comp = rep.compare_table(table, fn)
        assert comp["n_match_rounding"] == comp["n_entries"]


def test_manufactured_source_integer_order():
    xs = np.linspace(0.05, 1.0, 9)
    X, T = np.meshgrid(xs, xs)
    f = basis.series_manufactured_source(X.ravel(), T.ravel(), 1.0, 2.0)
    assert np.max(np.abs(f + np.exp(2 * (X + T)).ravel())) < 1e-10
    f_exact = basis.nonlinear_source(X.ravel(), T.ravel(), 1.0, 2.0)
    assert np.max(np.abs(f_exact + np.exp(2 * (X + T)).ravel())) < 1e-12


def test_ex2_integer_exact_limit():
    # Truncated terms sum to Taylor polynomial of e^{xt} to order 3
    u = float(basis.ex2_u(0.2, 0.8, 1.0, 2.0))
    taylor = 1 + 0.16 + 0.16 ** 2 / 2 + 0.16 ** 3 / 6
    assert abs(u - taylor) < 1e-12


def test_cost_gradient_matches_finite_difference():
    for prob in [problems.Ex1Problem(0.5, 1.5, M=5),
                 problems.Ex2Problem(1.0, 2.0),
                 problems.NonlinearProblem(0.5, 1.5, M=5)]:
        c = np.linspace(0.8, 1.2, prob.Phi.shape[0])
        _, grad = prob.cost_and_grad(c)
        fd = np.zeros_like(c)
        for i in range(len(c)):
            step = np.zeros_like(c)
            step[i] = 1e-6
            fd[i] = (prob.cost(c + step) - prob.cost(c - step)) / 2e-6
        assert np.max(np.abs(grad - fd)) < 1e-5, prob.name


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
