"""Tests of the residual estimator and of the adaptive loop."""

import numpy as np
import pytest
from meshmanager.generators import lshaped_domain_mesh, quad_mesh, voronoi_mesh
from meshmanager.refine import refine_polygonal

from vemkit.estimators import (
    EstimatorRecord,
    adaptive_solve,
    dorfler_mark,
    max_collinear_run,
    residual_estimator,
)
from vemkit.problems import (
    PoissonProblem,
    lshape_solution,
    polynomial_solution,
    solution,
)
from vemkit.solve import solve_poisson


@pytest.fixture(scope="module")
def voronoi():
    return voronoi_mesh(30, seed=1, lloyd=10)


# ---------------------------------------------------------------------------
# the estimator vanishes on polynomial solutions of degree k
@pytest.mark.parametrize("k", [1, 2, 3])
@pytest.mark.parametrize("neumann", [False, True])
def test_estimator_zero_on_polynomials(voronoi, k, neumann):
    u = polynomial_solution(k, seed=3)
    dirichlet = (lambda c: c[:, 0] < 1e-12) if neumann else None
    pb = PoissonProblem(u, dirichlet=dirichlet)
    est = residual_estimator(solve_poisson(voronoi, k, pb), pb)
    scale = np.abs(u.gradient(voronoi.coords)).max()
    assert est.eta < 1e-9 * scale
    assert est.eta_r.max() < 1e-18 * scale ** 2
    assert est.eta_j.max() < 1e-18 * scale ** 2


def test_record_totals():
    rec = EstimatorRecord(np.array([1.0, 4.0]), np.array([0.0, 2.0]),
                          np.array([2.0, 0.0]))
    np.testing.assert_allclose(rec.eta2, [3.0, 6.0])
    assert rec.eta == pytest.approx(3.0)
    assert rec.total("r") == pytest.approx(np.sqrt(5.0))


def test_stabilization_term_scales_with_tau():
    m = quad_mesh(4)
    pb = PoissonProblem(solution(3))
    e1 = residual_estimator(solve_poisson(m, 2, pb, tau=1.0), pb)
    sol = solve_poisson(m, 2, pb, tau=1.0)
    sol.options["tau"] = 3.0          # same u_h, form with tau = 3
    e3 = residual_estimator(sol, pb)
    np.testing.assert_allclose(e3.eta_s, 3.0 * e1.eta_s)
    np.testing.assert_allclose(e3.eta_r, e1.eta_r)


# ---------------------------------------------------------------------------
# reliability and efficiency on uniform refinement (smooth solution)
@pytest.mark.parametrize("k", [1, 2])
def test_effectivity_bounded(k):
    u = solution(3)
    pb = PoissonProblem(u)
    from vemkit.errors import compute_errors
    ratios = []
    for n in (4, 8, 16):
        sol = solve_poisson(quad_mesh(n), k, pb)
        eta = residual_estimator(sol, pb).eta
        ratios.append(eta / compute_errors(sol, u).h1_abs)
    assert min(ratios) > 0.5
    assert max(ratios) < 10.0
    assert max(ratios) / min(ratios) < 1.5


# ---------------------------------------------------------------------------
# Dorfler marking
def test_dorfler_minimal_set():
    np.testing.assert_array_equal(dorfler_mark([1.0, 4.0, 2.0, 3.0], 0.5),
                                  [1, 3])
    np.testing.assert_array_equal(dorfler_mark([1.0, 4.0, 2.0, 3.0], 0.71),
                                  [1, 3, 2])
    assert dorfler_mark([5.0, 1.0], 0.5).tolist() == [0]
    assert sorted(dorfler_mark([1.0, 1.0, 1.0], 1.0)) == [0, 1, 2]


def test_dorfler_rejects_bad_theta():
    with pytest.raises(ValueError):
        dorfler_mark([1.0, 2.0], 0.0)
    with pytest.raises(ValueError):
        dorfler_mark([1.0, 2.0], 1.5)


# ---------------------------------------------------------------------------
# hanging nodes
def test_collinear_run():
    m = quad_mesh(2)
    assert max_collinear_run(m) == 0
    m1, rl, vl, _ = refine_polygonal(m, [0])
    assert max_collinear_run(m1) == 1
    # the child of the refined cell that touches the unrefined cell on
    # its right: refining it puts a second hanging node on that side
    centroids = np.array([m1.coords_R(r) for r in range(m1.n_region())])
    child = int(np.argmin(np.linalg.norm(centroids - [0.375, 0.125],
                                         axis=1)))
    m2, _, _, _ = refine_polygonal(m1, [child], rl, vl)
    assert max_collinear_run(m2) == 2


# ---------------------------------------------------------------------------
# the L-shaped domain
def test_lshape_solution_matches_meshmanager():
    u = lshape_solution()
    m = lshaped_domain_mesh(quad_mesh(4))
    corner_edges = np.array([[0.5, 0.0], [0.0, -0.5], [0.9, 0.0],
                             [0.0, -0.9]])
    np.testing.assert_allclose(u.value(corner_edges), 0.0, atol=1e-12)
    x = m.coords[np.linalg.norm(m.coords, axis=1) > 0.2]
    # drop the boundary edge y = 0, x > 0, where theta jumps from 0 to 2 pi
    x = x[~((x[:, 0] > 0.0) & (np.abs(x[:, 1]) < 1e-12))]
    np.testing.assert_allclose(u.laplacian(x), 0.0, atol=1e-10)
    h = 1e-6
    for i in range(2):
        e = np.zeros(2)
        e[i] = h
        fd = (u.value(x + e) - u.value(x - e)) / (2 * h)
        np.testing.assert_allclose(fd, u.gradient(x)[:, i], atol=1e-7)


def test_adaptive_lshape_rate():
    u = lshape_solution()
    steps, sol = adaptive_solve(lshaped_domain_mesh(quad_mesh(4)), 1,
                                PoissonProblem(u), theta=0.5,
                                max_dofs=1500, exact=u)
    n = np.array([s.n_dofs for s in steps], dtype=float)
    e = np.array([s.h1_abs for s in steps])
    eff = np.array([s.effectivity for s in steps])
    i = len(steps) // 2
    rate = np.log(e[-1] / e[i]) / np.log(n[-1] / n[i])
    assert rate < -0.4                    # uniform refinement: about -1/3
    assert eff.min() > 1.0 and eff.max() < 5.0
    assert max(s.max_hanging for s in steps) <= 4
    assert sol.n_dofs == steps[-1].n_dofs >= 1500
