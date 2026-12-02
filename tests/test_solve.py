import numpy as np
import pytest
from meshmanager.dual import dual_mesh
from meshmanager.generators import (
    builtin_mesh,
    nonconvex_octo_mesh,
    quad_mesh,
    tria_mesh,
    voronoi_mesh,
)
from meshmanager.refine import refine_by_quads

from vemkit.assembly import (
    assemble_poisson,
    face_dofs,
    lagrange_basis,
    neumann_load,
)
from vemkit.dofs import GlobalDofs
from vemkit.errors import compute_errors, convergence_rates
from vemkit.problems import PoissonProblem, polynomial_solution, solution
from vemkit.solve import dirichlet_dofs, solve_poisson

MESHES = {
    "triangles": lambda: tria_mesh(2, topology=2),
    "quads": lambda: quad_mesh(3),
    "remapped": lambda: quad_mesh(3, cmap=1, wx=0.1, wy=0.1),
    "voronoi": lambda: voronoi_mesh(12, seed=1, lloyd=2),
    "octagons": lambda: nonconvex_octo_mesh(2),
    "hanging": lambda: refine_by_quads(quad_mesh(2), [0])[0],
    "dual": lambda: dual_mesh(tria_mesh(2)),
    # cells not star-shaped from the centroid (quadrature fallback)
    "random-octagons": lambda: builtin_mesh(811, 8, wx=0.1, wy=0.1),
}
TOL = {1: 1e-12, 2: 1e-11, 3: 1e-10, 4: 1e-8}


def left_side(x):
    return x[:, 0] < 1e-12


# ---------------------------------------------------------------------------
# assembly
# ---------------------------------------------------------------------------
def test_lagrange_basis_is_cardinal():
    t = np.array([0.0, 0.2, 0.7, 1.0])
    assert np.allclose(lagrange_basis(t, t), np.eye(4))
    s = np.linspace(0, 1, 7)
    assert np.allclose(lagrange_basis(t, s).sum(axis=1), 1.0)


@pytest.mark.parametrize("k", [1, 2, 3])
def test_global_matrix(k):
    mesh = voronoi_mesh(10, seed=3)
    K, F, g = assemble_poisson(  # noqa: N806
        mesh, k, lambda x: np.ones(len(x)))
    assert K.shape == (g.n_dofs, g.n_dofs)
    assert abs(K - K.T).max() < 1e-12 * abs(K).max()
    # the constants (nodal values 1, moments of 1) are in the kernel
    one = np.zeros(g.n_dofs)
    one[:g.node_coords.shape[0]] = 1.0
    if k >= 2:
        one[g.interior(np.arange(mesh.n_region()), 0)] = 1.0
    assert abs(K @ one).max() < 1e-11
    # int_Omega 1 * 1 = |Omega|
    assert np.isclose(F @ one, 1.0)


@pytest.mark.parametrize("k", [1, 2, 3, 4])
def test_neumann_load_integrates_traces(k):
    mesh = quad_mesh(3, cmap=1, wx=0.1, wy=0.1)
    g = GlobalDofs(mesh, k)
    faces = np.asarray(mesh.bnd_face_list)
    # nodal values of x^k: the trace is exact, compare int_dO x^k n_x
    u = g.node_coords[:, 0] ** k
    full = np.zeros(g.n_dofs)
    full[:len(u)] = u
    b = neumann_load(mesh, g, faces, lambda x, n: np.full(len(x), n[0]))
    # int_dO x^k n_x = int_O k x^(k-1) = 1 on the unit square
    assert np.isclose(b @ full, 1.0)
    assert face_dofs(g, faces[0])[0] == mesh.face_vrtx_array[faces[0]][0]


def test_dirichlet_dofs():
    mesh = quad_mesh(2)
    g = GlobalDofs(mesh, 3)
    d = dirichlet_dofs(g, mesh.bnd_face_list)
    assert np.array_equal(d, g.boundary_dofs())
    assert dirichlet_dofs(g, []).size == 0


# ---------------------------------------------------------------------------
# patch test
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("k", [1, 2, 3, 4])
@pytest.mark.parametrize("name", sorted(MESHES))
@pytest.mark.parametrize("dirichlet", [None, left_side])
def test_patch_test(k, name, dirichlet):
    mesh = MESHES[name]()
    u = polynomial_solution(k, seed=k)
    sol = solve_poisson(mesh, k, PoissonProblem(u, dirichlet))
    err = compute_errors(sol, u)
    assert err.l2_rel < TOL[k]
    assert err.h1_rel < TOL[k]
    assert err.li_rel < TOL[k]
    assert sol.residual < 1e-12


@pytest.mark.parametrize("stab", ["dofi", "diagonal", "boundary"])
@pytest.mark.parametrize("projector", ["nabla", "zero"])
@pytest.mark.parametrize("k", [1, 3])
def test_patch_test_options(stab, projector, k):
    mesh = voronoi_mesh(12, seed=2)
    u = polynomial_solution(k, seed=7)
    sol = solve_poisson(mesh, k, PoissonProblem(u), stab=stab,
                        projector=projector, tau=2.0)
    for l2 in ("zero", "nabla"):
        for h1 in ("zero", "nabla"):
            e = compute_errors(sol, u, l2=l2, h1=h1)
            assert max(e.l2_rel, e.h1_rel) < TOL[k]


def test_boundary_mean_constant():
    mesh = voronoi_mesh(12, seed=2)
    u = polynomial_solution(1, seed=1)
    sol = solve_poisson(mesh, 1, PoissonProblem(u),
                        constant="boundary_mean")
    assert compute_errors(sol, u).h1_rel < 1e-12


def test_pure_neumann_is_rejected():
    pb = PoissonProblem(solution(31), dirichlet=lambda x: x[:, 0] > 5)
    with pytest.raises(ValueError):
        solve_poisson(quad_mesh(2), 1, pb)


def test_invalid_error_options():
    sol = solve_poisson(quad_mesh(2), 1, PoissonProblem(solution(31)))
    with pytest.raises(ValueError):
        compute_errors(sol, solution(31), l2="h1")
    with pytest.raises(ValueError):
        sol.projection(0, "other")
    assert np.allclose(sol.projection(0, "zero"),
                       sol.projection(0, "nabla"))


# ---------------------------------------------------------------------------
# convergence
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("k", [1, 2, 3])
def test_optimal_rates_remapped_quads(k):
    u = solution(31)
    recs = [compute_errors(
        solve_poisson(quad_mesh(n, cmap=1, wx=0.1, wy=0.1), k,
                      PoissonProblem(u, left_side)), u)
            for n in (4, 8, 16)]
    r0 = convergence_rates(recs, "l2_rel")
    r1 = convergence_rates(recs, "h1_rel")
    assert abs(r0[-1] - (k + 1)) < 0.2
    assert abs(r1[-1] - k) < 0.2
    rd = convergence_rates(recs, "h1_rel", against="dofs")
    assert abs(rd[-1] - k) < 0.2


@pytest.mark.parametrize("k", [1, 2])
def test_optimal_rates_voronoi(k):
    u = solution(3)
    recs = [compute_errors(
        solve_poisson(voronoi_mesh(n, seed=4, lloyd=20), k,
                      PoissonProblem(u)), u)
            for n in (64, 256, 1024)]
    rd0 = convergence_rates(recs, "l2_rel", against="dofs")
    rd1 = convergence_rates(recs, "h1_rel", against="dofs")
    assert abs(rd0[-1] - (k + 1)) < 0.25
    assert abs(rd1[-1] - k) < 0.25
