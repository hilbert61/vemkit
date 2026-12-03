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

from vemkit.assembly import assemble_global, poisson_local_systems
from vemkit.coefficients import permeability, reaction, velocity
from vemkit.condensation import condense, n_skeleton
from vemkit.dofs import GlobalDofs
from vemkit.elliptic import solve_elliptic
from vemkit.problems import (
    EllipticProblem,
    PoissonProblem,
    polynomial_solution,
    solution,
)
from vemkit.solve import solve_poisson

MESHES = {
    "triangles": lambda: tria_mesh(2, topology=2),
    "quads": lambda: quad_mesh(3),
    "remapped": lambda: quad_mesh(3, cmap=1, wx=0.1, wy=0.1),
    "voronoi": lambda: voronoi_mesh(12, seed=1, lloyd=2),
    "octagons": lambda: nonconvex_octo_mesh(2),
    "hanging": lambda: refine_by_quads(quad_mesh(2), [0])[0],
    "dual": lambda: dual_mesh(tria_mesh(2)),
    "random-octagons": lambda: builtin_mesh(811, 8, wx=0.1, wy=0.1),
}
TOL = {2: 1e-12, 3: 1e-11, 4: 1e-10, 5: 1e-8}


def left_side(x):
    return x[:, 0] < 1e-12


def test_n_skeleton():
    mesh = voronoi_mesh(10, seed=1)
    for k in range(1, 5):
        assert n_skeleton(mesh, k) == \
            mesh.n_vertex() + (k - 1) * mesh.n_face()


@pytest.mark.parametrize("k", [2, 3, 4])
def test_schur_complement_matches_dense_elimination(k):
    mesh = voronoi_mesh(8, seed=2)
    g = GlobalDofs(mesh, k)
    f = solution(31).source
    K, F = assemble_global(  # noqa: N806
        poisson_local_systems(mesh, k, f, g), g.n_dofs)
    cs = condense(poisson_local_systems(mesh, k, f, g),
                  n_skeleton(mesh, k), g.n_dofs)
    ns = cs.n_skeleton
    a = K.toarray()
    s = a[:ns, :ns] - a[:ns, ns:] @ np.linalg.solve(a[ns:, ns:],
                                                    a[ns:, :ns])
    fs = F[:ns] - a[:ns, ns:] @ np.linalg.solve(a[ns:, ns:], F[ns:])
    assert np.allclose(cs.K.toarray(), s, atol=1e-10 * abs(s).max())
    assert np.allclose(cs.F, fs, atol=1e-10 * abs(fs).max())
    # recovery: the full system is satisfied by the recovered vector
    us = np.random.default_rng(0).normal(size=ns)
    u = cs.recover(us)
    r = a @ u - F
    assert np.allclose(r[ns:], 0.0, atol=1e-10 * abs(F).max())


def test_k1_is_not_condensed():
    mesh = quad_mesh(3)
    sol = solve_poisson(mesh, 1, PoissonProblem(solution(3)),
                        condense=True)
    assert not sol.info["condensed"]
    assert sol.info["n_system"] == sol.n_dofs


@pytest.mark.parametrize("k", [2, 3, 4, 5])
@pytest.mark.parametrize("name", sorted(MESHES))
def test_condensed_poisson_equals_full(k, name):
    mesh = MESHES[name]()
    pb = PoissonProblem(solution(32), dirichlet=left_side)
    full = solve_poisson(mesh, k, pb)
    cond = solve_poisson(mesh, k, pb, condense=True)
    assert np.abs(full.u - cond.u).max() < TOL[k] * np.abs(full.u).max()
    assert cond.info["condensed"]
    assert cond.info["n_system"] == n_skeleton(mesh, k)
    assert cond.info["n_unknowns"] == full.info["n_unknowns"] - \
        mesh.n_region() * k * (k - 1) // 2
    assert cond.info["nnz"] < full.info["nnz"]
    assert cond.residual < 1e-10


@pytest.mark.parametrize("k", [2, 3, 4])
@pytest.mark.parametrize("dirichlet", [None, left_side])
def test_condensed_elliptic_equals_full(k, dirichlet):
    mesh = voronoi_mesh(20, seed=3)
    pb = EllipticProblem(solution(3), permeability(2),
                         velocity(3, 2.0, 1.0), reaction(3),
                         dirichlet=dirichlet)
    full = solve_elliptic(mesh, k, pb, advection_form="int")
    cond = solve_elliptic(mesh, k, pb, advection_form="int",
                          condense=True)
    assert np.abs(full.u - cond.u).max() < TOL[k] * np.abs(full.u).max()


@pytest.mark.parametrize("k", [2, 3])
def test_condensed_patch_test(k):
    mesh = voronoi_mesh(15, seed=5)
    u = polynomial_solution(k, seed=2)
    sol = solve_poisson(mesh, k, PoissonProblem(u), condense=True)
    g = sol.gdofs
    exact = u.value(g.node_coords)
    assert np.allclose(sol.u[:len(exact)], exact, atol=1e-10)
