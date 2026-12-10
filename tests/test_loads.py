import numpy as np
import pytest
from meshmanager.generators import quad_mesh, voronoi_mesh

from vemkit.errors import compute_errors
from vemkit.loads import load_vector, original_projection, solve_poisson_load
from vemkit.local2d import LocalElement
from vemkit.problems import PoissonProblem, polynomial_solution, solution
from vemkit.solve import solve_poisson


def const(c):
    return lambda x: np.full(len(x), c)


def test_k1_vertex_average_load():
    mesh = voronoi_mesh(6, seed=2)
    for r in range(mesh.n_region()):
        el = LocalElement(mesh, r, 1)
        fe = load_vector(el, const(3.0), "original")
        n = el.dofs.n_vertex
        assert np.allclose(fe[:n], 3.0 * el.area / n)


def test_k1_linear_source_mean_value():
    mesh = voronoi_mesh(5, seed=4)
    f = lambda x: 1.0 + 2.0 * x[:, 0] - x[:, 1]  # noqa: E731
    for r in range(mesh.n_region()):
        el = LocalElement(mesh, r, 1)
        xc = el.monomials.center
        fbar = 1.0 + 2.0 * xc[0] - xc[1]      # mean of a linear f
        fe = load_vector(el, f, "original")
        assert np.allclose(fe.sum(), el.area * fbar)


@pytest.mark.parametrize("k", [2, 3, 4])
def test_projection_reproduces_polynomials(k):
    mesh = voronoi_mesh(5, seed=1)
    p = polynomial_solution(k - 2, seed=k)
    for r in range(mesh.n_region()):
        el = LocalElement(mesh, r, k)
        v = el.dof_values(p.value)
        c = original_projection(el) @ v
        x = el.dofs.vertex_coords
        assert np.allclose(el.monomials.values(x)[:, :len(c)] @ c,
                           p.value(x), atol=1e-10)


@pytest.mark.parametrize("k", [2, 3])
def test_original_equals_enhanced_for_low_degree_source(k):
    mesh = voronoi_mesh(6, seed=5)
    f = polynomial_solution(k - 2, seed=11).value
    for r in range(mesh.n_region()):
        el = LocalElement(mesh, r, k)
        assert np.allclose(load_vector(el, f, "original"),
                           load_vector(el, f, "enhanced"), atol=1e-12)


@pytest.mark.parametrize("k", [2, 3])
def test_patch_test_original_load(k):
    mesh = voronoi_mesh(8, seed=7)
    u = polynomial_solution(k, seed=3)
    sol = solve_poisson_load(mesh, k, PoissonProblem(u), load="original")
    err = compute_errors(sol, u, l2="nabla")
    assert err.l2_rel < 1e-10 and err.h1_rel < 1e-10


@pytest.mark.parametrize("k", [1, 2])
def test_enhanced_load_matches_solve_poisson(k):
    mesh = quad_mesh(4)
    prob = PoissonProblem(solution(1))
    a = solve_poisson(mesh, k, prob).u
    b = solve_poisson_load(mesh, k, prob, load="enhanced").u
    assert np.allclose(a, b, atol=1e-12)


def test_k2_original_loses_one_order():
    prob = PoissonProblem(solution(30))
    e = []
    for n in (16, 32):
        sol = solve_poisson_load(voronoi_mesh(n, seed=1, lloyd=2), 2, prob,
                                 load="original")
        e.append(compute_errors(sol, prob.exact, l2="nabla"))
    rate = np.log(e[0].l2_abs / e[1].l2_abs) / np.log(
        e[0].h_max / e[1].h_max)
    assert 1.5 < rate < 2.3     # enhanced load: about 3.2


def test_unknown_kind():
    el = LocalElement(quad_mesh(2), 0, 1)
    with pytest.raises(ValueError):
        load_vector(el, const(1.0), "lumped")
    with pytest.raises(ValueError):
        original_projection(el)
