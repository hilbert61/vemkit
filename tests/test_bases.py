import numpy as np
import pytest
from meshmanager.generators import (
    builtin_mesh,
    nonconvex_octo_mesh,
    quad_mesh,
    tria_mesh,
    voronoi_mesh,
)

from vemkit.coefficients import permeability, reaction, velocity
from vemkit.diagnostics import global_condition_number, mesh_local_indicators
from vemkit.elliptic import gradient_projection, solve_elliptic
from vemkit.errors import compute_errors, convergence_rates
from vemkit.local2d import LocalElement
from vemkit.polynomials import ScaledMonomials, TransformedBasis, n_poly
from vemkit.problems import (
    EllipticProblem,
    PoissonProblem,
    polynomial_solution,
    solution,
)
from vemkit.solve import solve_poisson

COMBOS = [(m, p) for m in ("monomial", "orthonormal")
          for p in ("monomial", "orthonormal")]
MESHES = {
    "triangles": lambda: tria_mesh(2, topology=2),
    "remapped": lambda: quad_mesh(3, cmap=1, wx=0.1, wy=0.1),
    "voronoi": lambda: voronoi_mesh(12, seed=1, lloyd=2),
    "octagons": lambda: nonconvex_octo_mesh(2),
    "random-octagons": lambda: builtin_mesh(811, 8, wx=0.1, wy=0.1),
}


# ---------------------------------------------------------------------------
# TransformedBasis
# ---------------------------------------------------------------------------
def test_transformed_basis_identity_and_derivatives():
    m = ScaledMonomials([0.3, 0.4], 0.7, 4)
    x = np.random.default_rng(0).random((6, 2))
    ident = TransformedBasis(m)
    assert np.allclose(ident.values(x), m.values(x))
    assert np.allclose(ident.derivative_matrix(0), m.derivative_matrix(0))
    rng = np.random.default_rng(1)
    t = np.triu(rng.normal(size=(15, 15))) + 3 * np.eye(15)
    b = TransformedBasis(m, t)
    c = rng.normal(size=15)
    assert np.allclose(b.evaluate(c, x), m.evaluate(t @ c, x))
    assert np.allclose(b.to_monomials(c), t @ c)
    for s in range(2):
        d = b.derivative_matrix(s)
        g = b.gradients(x)
        lower = TransformedBasis(ScaledMonomials([0.3, 0.4], 0.7, 3),
                                 t[:10, :10])
        assert np.allclose(lower.evaluate(d @ c, x), g[:, :, s] @ c)
    lap = b.laplacian_matrix()
    low2 = TransformedBasis(ScaledMonomials([0.3, 0.4], 0.7, 2),
                            t[:6, :6])
    assert np.allclose(low2.evaluate(lap @ c, x), b.laplacians(x) @ c)
    assert np.allclose(b.hessians(x)[:, :, 0, 0] + b.hessians(x)[:, :, 1, 1],
                       b.laplacians(x))
    with pytest.raises(ValueError):
        TransformedBasis(m, rng.normal(size=(15, 15)))   # not triangular
    with pytest.raises(ValueError):
        TransformedBasis(m, np.eye(3))


# ---------------------------------------------------------------------------
# local element
# ---------------------------------------------------------------------------
def test_orthonormal_transform():
    mesh = voronoi_mesh(10, seed=4)
    el = LocalElement(mesh, 3, 4, moment_basis="orthonormal",
                      projection_basis="orthonormal")
    assert np.allclose(el.H / el.area, np.eye(el.n_poly), atol=1e-10)
    u = el.orthonormal_transform
    assert np.allclose(u, np.triu(u))
    ni = el.dofs.n_interior
    assert np.allclose(el.moment_transform, u[:ni, :ni])
    with pytest.raises(ValueError):
        LocalElement(mesh, 0, 2, moment_basis="legendre")


@pytest.mark.parametrize("k", range(1, 6))
@pytest.mark.parametrize("bases", COMBOS)
def test_projections_exact_on_polynomials(k, bases):
    mesh = voronoi_mesh(10, seed=4)
    tol = {1: 1e-13, 2: 1e-12, 3: 1e-10, 4: 1e-7, 5: 1e-4}[k]
    if bases[1] == "orthonormal":
        tol = {1: 1e-13, 2: 1e-12, 3: 1e-11, 4: 1e-10, 5: 1e-9}[k]
    for r in range(mesh.n_region()):
        el = LocalElement(mesh, r, k, moment_basis=bases[0],
                          projection_basis=bases[1])
        i = np.eye(el.n_poly)
        assert abs(el.pi_nabla_star @ el.D - i).max() < tol
        assert abs(el.pi_zero_star @ el.D - i).max() < tol
        assert abs(el.G - el.G_exact).max() < tol * abs(el.G).max()
        p = gradient_projection(el)
        for s in range(2):
            d = el.basis.derivative_matrix(s)
            assert abs(p[s] @ el.D - d).max() < tol * (1 + abs(d).max())


def test_orthonormal_projection_basis_improves_accuracy():
    mesh = voronoi_mesh(10, seed=4)
    err = {}
    for pb in ("monomial", "orthonormal"):
        err[pb] = max(
            abs(LocalElement(mesh, r, 5, projection_basis=pb).pi_nabla_star
                @ LocalElement(mesh, r, 5, projection_basis=pb).D
                - np.eye(21)).max() for r in range(mesh.n_region()))
    assert err["orthonormal"] < 1e-3 * err["monomial"]


def test_dof_values_in_moment_basis():
    mesh = voronoi_mesh(8, seed=1)
    u = polynomial_solution(3, seed=2)
    for mb, pb in COMBOS:
        el = LocalElement(mesh, 2, 3, moment_basis=mb, projection_basis=pb)
        c = el.pi_nabla_star @ el.dof_values(u.value)
        x = mesh.coords[:6]
        assert np.allclose(el.basis.evaluate(c, x), u.value(x))


# ---------------------------------------------------------------------------
# global problems
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("k", [1, 2, 3, 4])
@pytest.mark.parametrize("bases", COMBOS)
@pytest.mark.parametrize("name", sorted(MESHES))
def test_patch_test(k, bases, name):
    mesh = MESHES[name]()
    u = polynomial_solution(k, seed=k)
    sol = solve_poisson(mesh, k, PoissonProblem(u), moment_basis=bases[0],
                        projection_basis=bases[1])
    err = compute_errors(sol, u)
    assert max(err.l2_rel, err.h1_rel) < 1e-8
    assert sol.element(0).moment_basis == bases[0]


@pytest.mark.parametrize("k", [2, 3, 4])
def test_projection_basis_does_not_change_the_solution(k):
    mesh = voronoi_mesh(30, seed=1)
    pb = PoissonProblem(solution(3))
    for mb in ("monomial", "orthonormal"):
        a = solve_poisson(mesh, k, pb, moment_basis=mb)
        b = solve_poisson(mesh, k, pb, moment_basis=mb,
                          projection_basis="orthonormal")
        assert np.abs(a.u - b.u).max() < 1e-10 * np.abs(a.u).max()
        ea, eb = compute_errors(a, solution(3)), compute_errors(b,
                                                                solution(3))
        assert np.isclose(ea.l2_rel, eb.l2_rel, rtol=1e-8)


@pytest.mark.parametrize("k", [3, 4])
def test_moment_basis_keeps_vertex_values_close_and_rates(k):
    u = solution(3)
    recs = [compute_errors(
        solve_poisson(quad_mesh(n, cmap=1, wx=0.1, wy=0.1), k,
                      PoissonProblem(u), moment_basis="orthonormal",
                      projection_basis="orthonormal"), u)
            for n in (4, 8, 16)]
    assert abs(convergence_rates(recs, "l2_rel")[-1] - (k + 1)) < 0.2
    assert abs(convergence_rates(recs, "h1_rel")[-1] - k) < 0.2


def test_general_problem_and_condensation_with_orthonormal_bases():
    mesh = voronoi_mesh(20, seed=3)
    u = polynomial_solution(3, seed=4)
    from vemkit.coefficients import (
        constant_scalar,
        constant_tensor,
        constant_vector,
    )
    pe = EllipticProblem(u, constant_tensor([[2.0, 0.3], [0.3, 1.0]]),
                         constant_vector([1.0, 2.0]), constant_scalar(1.5))
    opts = dict(moment_basis="orthonormal", projection_basis="orthonormal")
    sol = solve_elliptic(mesh, 3, pe, **opts)
    err = compute_errors(sol, u)
    assert max(err.l2_rel, err.h1_rel) < 1e-10
    pv = EllipticProblem(solution(3), permeability(2), velocity(3, 1, 1),
                         reaction(3))
    a = solve_elliptic(mesh, 4, pv, **opts)
    b = solve_elliptic(mesh, 4, pv, condense=True, **opts)
    assert np.abs(a.u - b.u).max() < 1e-9 * np.abs(a.u).max()


def test_orthonormal_moments_improve_conditioning():
    mesh = voronoi_mesh(20, seed=2)
    mono = mesh_local_indicators(mesh, 4)["stiffness_ratio"].max()
    orth = mesh_local_indicators(mesh, 4, moment_basis="orthonormal",
                                 projection_basis="orthonormal"
                                 )["stiffness_ratio"].max()
    assert orth < 1e-2 * mono
    pb = PoissonProblem(solution(3))
    c_mono = global_condition_number(quad_mesh(8), 4, pb)
    c_orth = global_condition_number(quad_mesh(8), 4, pb,
                                     moment_basis="orthonormal")
    assert c_orth < 0.1 * c_mono
    assert n_poly(2) == 6
