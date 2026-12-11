import csv

import numpy as np
import pytest
from meshmanager import build_mesh2d
from meshmanager.generators import quad_mesh, tria_mesh, voronoi_mesh
from meshmanager.refine import refine_by_quads

from vemkit.errors import compute_errors, convergence_rates, write_csv
from vemkit.local2d import LocalElement
from vemkit.polynomials import n_poly
from vemkit.problems import PoissonProblem, polynomial_solution, solution
from vemkit.serendipity import (
    SerendipityDofs,
    SerendipityElement,
    count_lines,
    serendipity_counts,
    solve_serendipity,
)

MESHES = {
    "triangles": lambda: tria_mesh(2, topology=2),
    "quads": lambda: quad_mesh(3),
    "distorted": lambda: quad_mesh(3, cmap=1, wx=0.1, wy=0.1),
    "voronoi": lambda: voronoi_mesh(12, seed=1, lloyd=2),
    "hanging": lambda: refine_by_quads(quad_mesh(2), [0])[0],
}
TOL = {1: 1e-12, 2: 1e-12, 3: 1e-11, 4: 1e-10}


def single(points):
    return build_mesh2d(points, [list(range(len(points)))])


def pentagon(delta):
    """Unit square with the top side broken at its midpoint."""
    return single([(0, 0), (1, 0), (1, 1), (0.5, 1 + delta), (0, 1)])


HEXAGON = [(np.cos(t), np.sin(t)) for t in np.arange(6) * np.pi / 3]
U_SHAPE = [(0, 0), (3, 0), (3, 1), (2, 1), (2, 0.5), (1, 0.5), (1, 1),
           (0, 1)]


# ----------------------------------------------------------------------
# number of lines
# ----------------------------------------------------------------------
@pytest.mark.parametrize("points, eta", [
    ([(0, 0), (1, 0), (0, 1)], 3),
    ([(0, 0), (1, 0), (1, 1), (0, 1)], 4),
    ([(0, 0), (1, 0), (1, 1), (0.5, 1), (0, 1)], 4),
    (HEXAGON, 6),
    (U_SHAPE, 7),
])
def test_count_lines(points, eta):
    assert count_lines(single(points), 0) == eta


def test_count_lines_voronoi_equals_n():
    mesh = voronoi_mesh(20, seed=3, lloyd=5)
    for r in range(mesh.n_region()):
        assert count_lines(mesh, r) == len(mesh.get_regn_vrtx(r))


def test_stingy_count_merges_nearly_collinear_edges():
    mesh = pentagon(0.01)
    assert count_lines(mesh, 0) == 5
    assert count_lines(mesh, 0, theta0=0.1) == 4
    assert count_lines(mesh, 0, theta0=0.001) == 5
    # parallel opposite sides are not adjacent: they stay distinct
    assert count_lines(single([(0, 0), (1, 0), (1, 1), (0, 1)]), 0,
                       theta0=0.1) == 4
    assert count_lines(single(U_SHAPE), 0, theta0=0.1) == 7


# ----------------------------------------------------------------------
# dimensions
# ----------------------------------------------------------------------
@pytest.mark.parametrize("k", [1, 2, 3, 4, 5])
def test_dimension_count(k):
    mesh = voronoi_mesh(16, seed=2, lloyd=5)
    g = SerendipityDofs(mesh, k)
    total = 0
    for r in range(mesh.n_region()):
        el = SerendipityElement(mesh, r, k)
        nv = len(mesh.get_regn_vrtx(r))
        dq = n_poly(k - el.eta) if k >= el.eta else 0
        assert el.n_dofs == k * nv + dq
        assert len(g.local_to_global(r)) == el.n_dofs
        total += dq
    assert g.n_dofs == mesh.n_vertex() + (k - 1) * mesh.n_face() + total
    assert g.n_skeleton == mesh.n_vertex() + (k - 1) * mesh.n_face()


def test_global_numbering_is_a_bijection():
    mesh = quad_mesh(3, cmap=1, wx=0.1, wy=0.1)
    g = SerendipityDofs(mesh, 5)
    seen = np.concatenate([g.local_to_global(r)
                           for r in range(mesh.n_region())])
    assert set(seen) == set(range(g.n_dofs))
    assert g.interior(4, 2) == g.local_to_global(4)[-1]
    with pytest.raises(IndexError):
        g.interior(0, 3)


def test_counts_on_squares():
    n = 6
    mesh = quad_mesh(n)
    c = serendipity_counts(mesh, 4)
    assert c["eta_min"] == c["eta_max"] == 4
    assert c["moments_enhanced"] == 6 * n * n       # dim P_2
    assert c["moments_serendipity"] == n * n        # dim P_0
    assert c["n_enhanced"] - c["n_serendipity"] == 5 * n * n
    assert c["local_enhanced"] == n * n * 22 ** 2
    assert c["local_serendipity"] == n * n * 17 ** 2
    c2 = serendipity_counts(mesh, 3)
    assert c2["moments_serendipity"] == 0
    assert c2["n_serendipity"] == c2["n_skeleton"]


# ----------------------------------------------------------------------
# property (S) and sigma_D
# ----------------------------------------------------------------------
@pytest.mark.parametrize("name", list(MESHES))
def test_sigma_positive(name):
    mesh = MESHES[name]()
    for k in (1, 2, 3, 4):
        for r in range(mesh.n_region()):
            assert SerendipityElement(mesh, r, k).sigma_D > 1e-6


def test_sigma_tends_to_zero_near_collinear_edges():
    sig = [SerendipityElement(pentagon(d), 0, 4, sigma_min=0).sigma_D
           for d in (1e-1, 1e-2, 1e-3, 1e-4)]
    assert all(a > 5 * b for a, b in zip(sig, sig[1:], strict=False))
    with pytest.raises(ValueError, match="property \\(S\\)"):
        SerendipityElement(pentagon(1e-9), 0, 4)
    # the stingy count removes the near failure
    el = SerendipityElement(pentagon(1e-9), 0, 4, theta0=0.1)
    assert el.eta == 4 and el.sigma_D > 1e-3


# ----------------------------------------------------------------------
# projections and local forms
# ----------------------------------------------------------------------
def elements():
    mesh = voronoi_mesh(10, seed=4, lloyd=3)
    hang = MESHES["hanging"]()
    for k in (1, 2, 3, 4, 5):
        yield SerendipityElement(mesh, 3, k)
        yield SerendipityElement(hang, 1, k)
        yield SerendipityElement(single(HEXAGON), 0, k)


@pytest.mark.parametrize("el", list(elements()),
                         ids=lambda e: f"k{e.k}-eta{e.eta}-S{e.n_dofs}")
def test_polynomial_reproduction(el):
    rng = np.random.default_rng(el.k)
    c = rng.normal(size=(el.n_poly, 3))
    xi = el.D @ c
    tol = 1e-9
    assert np.allclose(el.pi_s_star @ xi, c, atol=tol)
    assert np.allclose(el.pi_nabla_star @ xi, c, atol=tol)
    assert np.allclose(el.pi_zero_star @ xi, c, atol=tol)
    assert np.allclose(el.lift @ xi, el.base.D @ c, atol=tol)


@pytest.mark.parametrize("el", list(elements()),
                         ids=lambda e: f"k{e.k}-eta{e.eta}-S{e.n_dofs}")
def test_local_forms_on_polynomials(el):
    rng = np.random.default_rng(10 + el.k)
    c = rng.normal(size=(el.n_poly, 2))
    g = el.base.G_exact.copy()
    g[0] = 0.0
    xi = el.D @ c
    k_exact = c.T @ g @ c
    assert np.allclose(xi.T @ el.stiffness() @ xi, k_exact,
                       atol=1e-9 * abs(k_exact).max())
    assert np.allclose(el.stabilization() @ el.D, 0.0, atol=1e-9)
    k = el.stiffness()
    assert np.allclose(k, k.T, atol=1e-12 * abs(k).max())


def test_dof_values_of_a_polynomial():
    mesh = quad_mesh(2)
    el = SerendipityElement(mesh, 0, 5)
    assert el.n_moments == 3
    rng = np.random.default_rng(1)
    c = rng.normal(size=el.n_poly)

    def p(x):
        return el.basis.values(x) @ c

    assert np.allclose(el.dof_values(p), el.D @ c, atol=1e-12)


def test_k1_stiffness_equals_local_element():
    mesh = voronoi_mesh(10, seed=5, lloyd=3)
    for r in range(mesh.n_region()):
        el = SerendipityElement(mesh, r, 1)
        base = LocalElement(mesh, r, 1)
        assert np.allclose(el.stiffness(), base.stiffness(), atol=1e-13)


# ----------------------------------------------------------------------
# global problem
# ----------------------------------------------------------------------
@pytest.mark.parametrize("condense", [False, True])
@pytest.mark.parametrize("k", [1, 2, 3, 4])
@pytest.mark.parametrize("name", list(MESHES))
def test_patch_test(name, k, condense):
    mesh = MESHES[name]()
    exact = polynomial_solution(k, seed=k)
    sol = solve_serendipity(mesh, k, PoissonProblem(exact),
                            condense=condense)
    rec = compute_errors(sol, exact)
    assert rec.h1_rel < TOL[k]
    assert rec.l2_rel < TOL[k]
    assert rec.li_rel < TOL[k]


def test_condensation_gives_the_same_solution():
    mesh = quad_mesh(4, cmap=1, wx=0.1, wy=0.1)
    p = PoissonProblem(solution(31))
    a = solve_serendipity(mesh, 5, p)
    b = solve_serendipity(mesh, 5, p, condense=True)
    assert b.info["condensed"]
    assert b.info["n_system"] == SerendipityDofs(mesh, 5).n_skeleton
    assert np.allclose(a.u, b.u, atol=1e-10 * abs(a.u).max())


def test_no_condensation_without_moments():
    mesh = voronoi_mesh(12, seed=1, lloyd=5)
    sol = solve_serendipity(mesh, 3, PoissonProblem(solution(31)),
                            condense=True)
    assert not sol.info["condensed"]
    assert sol.n_dofs == sol.info["n_system"]


@pytest.mark.parametrize("k", [2, 3])
def test_convergence_on_squares(k):
    exact = solution(31)
    recs = [compute_errors(solve_serendipity(quad_mesh(n), k,
                                             PoissonProblem(exact)), exact)
            for n in (4, 8, 16)]
    h1 = convergence_rates(recs, "h1_rel")
    l2 = convergence_rates(recs, "l2_rel")
    assert h1[-1] > k - 0.2
    assert l2[-1] > k + 0.8


def test_csv_round_trip(tmp_path):
    exact = solution(31)
    recs = [compute_errors(solve_serendipity(voronoi_mesh(n, seed=1,
                                                          lloyd=5), 2,
                                             PoissonProblem(exact)), exact)
            for n in (8, 16)]
    path = tmp_path / "ser.csv"
    write_csv(path, recs)
    with open(path) as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 2
    assert int(rows[1]["n_dofs"]) == recs[1].n_dofs
    assert float(rows[1]["h1_rel"]) == pytest.approx(recs[1].h1_rel)
