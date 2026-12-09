import numpy as np
import pytest
from meshmanager.generators import (
    nonconvex_octo_mesh,
    quad_mesh,
    small_edge_mesh,
    tria_mesh,
    voronoi_mesh,
)

from vemkit.errors import convergence_rates
from vemkit.nonconforming import (
    NCGlobalDofs,
    NCLocalElement,
    compute_errors_nc,
    edge_moments,
    solve_poisson_nc,
)
from vemkit.polynomials import n_poly
from vemkit.problems import PoissonProblem, polynomial_solution, solution
from vemkit.quadrature import region_rule, stiffness_gram

MESHES = {
    "triangles": lambda: tria_mesh(2, topology=2),
    "quads": lambda: quad_mesh(3),
    "remapped": lambda: quad_mesh(3, cmap=1, wx=0.1, wy=0.1),
    "voronoi": lambda: voronoi_mesh(12, seed=1, lloyd=2),
    "octagons": lambda: nonconvex_octo_mesh(2),
    "small-edges": lambda: small_edge_mesh(4, 1e-3),
}
TOL = {1: 1e-11, 2: 1e-10, 3: 1e-9}


def left_side(x):
    return x[:, 0] < 1e-12


# ---------------------------------------------------------------------------
# local element
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("k", [1, 2, 3])
def test_dimensions(k):
    mesh = voronoi_mesh(8, seed=2)
    for r in range(mesh.n_region()):
        el = NCLocalElement(mesh, r, k)
        assert el.n_dofs == k * el.n_edge + n_poly(k - 2)
    g = NCGlobalDofs(mesh, k)
    assert g.n_dofs == k * mesh.n_face() + mesh.n_region() * n_poly(k - 2)
    # every global dof is used by some region
    used = np.unique(np.concatenate(
        [g.local_to_global(r) for r in range(mesh.n_region())]))
    assert np.array_equal(used, np.arange(g.n_dofs))


@pytest.mark.parametrize("name", list(MESHES))
@pytest.mark.parametrize("k", [1, 2, 3])
def test_projection_reproduces_polynomials(name, k):
    mesh = MESHES[name]()
    for r in range(mesh.n_region()):
        el = NCLocalElement(mesh, r, k)
        assert np.allclose(el.pi_nabla_star @ el.D, np.eye(el.n_poly),
                           atol=1e-9)


@pytest.mark.parametrize("k", [1, 2, 3])
def test_G_matches_polygon_integrals(k):  # noqa: N802
    mesh = voronoi_mesh(8, seed=4)
    for r in range(mesh.n_region()):
        el = NCLocalElement(mesh, r, k)
        g = stiffness_gram(el.monomials, el.vertex_coords)
        assert np.allclose(el.G[1:], g[1:], atol=1e-11 * abs(g).max())


@pytest.mark.parametrize("k", [1, 2, 3])
def test_projection_from_dofs_of_any_function(k):
    """Pi^nabla computed from the moments equals the exact projection."""
    mesh = voronoi_mesh(6, seed=5)
    u = solution(3)
    for r in range(mesh.n_region()):
        el = NCLocalElement(mesh, r, k)
        c = el.pi_nabla_star @ el.dof_values(u.value, 16, 12)
        x, w = region_rule(mesh, r, 16)
        rhs = np.einsum("n,nps,ns->p", w, el.monomials.gradients(x),
                        u.gradient(x))
        g = stiffness_gram(el.monomials, el.vertex_coords)
        g[0] = el.G[0]
        rhs[0] = el.B[0] @ el.dof_values(u.value, 16, 12)
        assert np.allclose(c, np.linalg.solve(g, rhs), atol=1e-8)


def test_stiffness_symmetric_constants_in_kernel():
    mesh = voronoi_mesh(8, seed=6)
    for k in (1, 2, 3):
        for r in range(mesh.n_region()):
            el = NCLocalElement(mesh, r, k)
            K = el.stiffness()  # noqa: N806
            assert np.allclose(K, K.T, atol=1e-12 * abs(K).max())
            one = el.dof_values(lambda x: np.ones(len(x)))
            assert np.abs(K @ one).max() < 1e-10 * abs(K).max()
            assert np.linalg.eigvalsh(K)[1] > 0


def test_edge_moments_orientation():
    p0, p1 = np.array([0.0, 0.0]), np.array([2.0, 1.0])

    def f(x):
        return x[:, 0]
    a = edge_moments(f, p0, p1, 3)
    b = edge_moments(f, p1, p0, 3)
    assert np.allclose(a * np.array([1, -1, 1]), b)
    assert np.isclose(a[0], 1.0)


# ---------------------------------------------------------------------------
# solver
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("basis", ["monomial", "legendre"])
@pytest.mark.parametrize("name", list(MESHES))
@pytest.mark.parametrize("k", [1, 2, 3])
def test_patch_test(name, k, basis):
    """Polynomial solutions of degree k are reproduced exactly."""
    mesh = MESHES[name]()
    exact = polynomial_solution(k)
    sol = solve_poisson_nc(mesh, k, PoissonProblem(exact),
                           edge_basis=basis)
    err = compute_errors_nc(sol, exact)
    assert err.h1_abs < TOL[k]
    assert err.l2_abs < TOL[k]


@pytest.mark.parametrize("k", [1, 2, 3])
def test_patch_test_mixed_conditions(k):
    mesh = voronoi_mesh(10, seed=7)
    exact = polynomial_solution(k)
    sol = solve_poisson_nc(mesh, k, PoissonProblem(exact, left_side))
    err = compute_errors_nc(sol, exact)
    assert err.h1_abs < TOL[k]


def _crouzeix_raviart(mesh, problem, quad_degree=6):
    """Hand-coded Crouzeix-Raviart method (edge means) on triangles."""
    nf = mesh.n_face()
    rows, cols, vals = [], [], []
    F = np.zeros(nf)  # noqa: N806
    for r in range(mesh.n_region()):
        vv = np.asarray(mesh.get_regn_vrtx(r))
        ff = np.asarray(mesh.get_regn_face(r))
        x = mesh.coords[vv]
        # barycentric gradients
        m = np.column_stack([np.ones(3), x])
        grad = np.linalg.inv(m)[1:].T              # (3, 2): grad lambda_i
        area = 0.5 * abs(np.linalg.det(m))
        # local edge e joins vertices e and e+1; opposite vertex e+2
        opp = [(e + 2) % 3 for e in range(3)]
        g = -2.0 * grad[opp]                        # grad (1 - 2 lambda)
        ke = area * g @ g.T
        xq, wq = region_rule(mesh, r, quad_degree)
        lam = np.column_stack([np.ones(len(xq)), xq]) @ np.linalg.inv(m)
        phi = 1.0 - 2.0 * lam[:, opp]
        fe = (wq * problem.f(xq)) @ phi
        rows.append(np.repeat(ff, 3))
        cols.append(np.tile(ff, 3))
        vals.append(ke.ravel())
        np.add.at(F, ff, fe)
    import scipy.sparse as sp
    import scipy.sparse.linalg as spla
    K = sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows),  # noqa: N806
                                              np.concatenate(cols))),
                      shape=(nf, nf)).tocsr()
    bf = np.asarray(mesh.bnd_face_list, dtype=np.int64)
    u = np.zeros(nf)
    fv = mesh.face_vrtx_array
    for f in bf:
        u[f] = edge_moments(problem.g_dirichlet, mesh.coords[fv[f, 0]],
                            mesh.coords[fv[f, 1]], 1)[0]
    free = np.setdiff1d(np.arange(nf), bf)
    rhs = F[free] - K[free][:, bf] @ u[bf]
    u[free] = spla.spsolve(K[free][:, free].tocsc(), rhs)
    return u


def test_crouzeix_raviart_on_triangles():
    mesh = tria_mesh(3, topology=2)
    problem = PoissonProblem(solution(3))
    sol = solve_poisson_nc(mesh, 1, problem, quad_degree=6,
                           load="original")
    u_cr = _crouzeix_raviart(mesh, problem, quad_degree=6)
    assert np.allclose(sol.u, u_cr, atol=1e-12)


@pytest.mark.parametrize("family", ["quads", "voronoi"])
@pytest.mark.parametrize("k", [1, 2, 3])
def test_convergence_rates(family, k):
    """Optimal rates with the Legendre edge basis (well scaled dofi)."""
    exact = solution(3)
    problem = PoissonProblem(exact)
    if family == "quads":
        meshes = [quad_mesh(n) for n in (8, 16, 32)]
    else:
        meshes = [voronoi_mesh(n, seed=11, lloyd=10) for n in (64, 256, 1024)]
    recs = [compute_errors_nc(solve_poisson_nc(m, k, problem,
                                               edge_basis="legendre"), exact)
            for m in meshes]
    r1 = convergence_rates(recs, "h1_rel")[-1]
    r0 = convergence_rates(recs, "l2_rel")[-1]
    assert r1 > k - 0.3
    assert r0 > k + 1 - 0.4


@pytest.mark.parametrize("k", [1, 2, 3])
def test_enhanced_load_equals_original_on_low_moments(k):
    """Pi^0_k phi has the moments of phi up to degree k - 2."""
    mesh = voronoi_mesh(8, seed=9)
    for r in range(mesh.n_region()):
        el = NCLocalElement(mesh, r, k)
        ni = el.n_interior
        assert np.allclose((el.H @ el.pi_zero_star)[:ni],
                           el.C[:ni], atol=1e-12)
        assert np.allclose(el.pi_zero_star @ el.D, np.eye(el.n_poly),
                           atol=1e-9)


def test_original_load_loses_l2_order_for_k2():
    """With Pi^0_0 f the L^2 rate drops to about 2 for k = 2."""
    exact = solution(3)
    problem = PoissonProblem(exact)
    recs = [compute_errors_nc(solve_poisson_nc(quad_mesh(n), 2, problem,
                                               load="original"), exact)
            for n in (8, 16, 32)]
    assert convergence_rates(recs, "l2_rel")[-1] < 2.4


@pytest.mark.parametrize("k", [1, 2, 3])
def test_edge_bases_same_projection(k):
    """The two edge bases span the same space: same projections."""
    mesh = voronoi_mesh(8, seed=12)
    u = solution(3)
    for r in range(mesh.n_region()):
        a = NCLocalElement(mesh, r, k, "monomial")
        b = NCLocalElement(mesh, r, k, "legendre")
        ca = a.pi_nabla_star @ a.dof_values(u.value, edge_points=12)
        cb = b.pi_nabla_star @ b.dof_values(u.value, edge_points=12)
        assert np.allclose(ca, cb, atol=1e-10)


def test_bad_edge_basis():
    with pytest.raises(ValueError):
        NCLocalElement(quad_mesh(2), 0, 2, edge_basis="chebyshev")
