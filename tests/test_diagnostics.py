import numpy as np
import pytest
import scipy.sparse as sp
from meshmanager.generators import quad_mesh, voronoi_mesh

from vemkit.coefficients import velocity
from vemkit.diagnostics import (
    condition_number,
    dof_counts,
    global_condition_number,
    local_indicators,
    mesh_local_indicators,
    reduced_matrix,
)
from vemkit.local2d import LocalElement
from vemkit.problems import EllipticProblem, PoissonProblem, solution
from vemkit.solve import solve_poisson

PB = PoissonProblem(solution(3))


@pytest.mark.parametrize("k", range(1, 6))
def test_dof_counts(k):
    mesh = voronoi_mesh(20, seed=1)
    c = dof_counts(mesh, k)
    assert c["total"] == mesh.n_vertex() + (k - 1) * mesh.n_face() \
        + mesh.n_region() * k * (k - 1) // 2
    assert c["skeleton"] + c["interior"] == c["total"]
    assert np.isclose(c["reduction"], 100 * c["interior"] / c["total"])
    sol = solve_poisson(mesh, k, PB)
    assert sol.n_dofs == c["total"]


def test_condition_number_dense_and_sparse():
    rng = np.random.default_rng(0)
    q, _ = np.linalg.qr(rng.normal(size=(40, 40)))
    w = np.linspace(1.0, 250.0, 40)
    a = (q * w) @ q.T
    assert np.isclose(condition_number(a), 250.0)
    assert np.isclose(condition_number(sp.csr_matrix(a), "sparse"), 250.0)
    b = rng.normal(size=(30, 30)) + 10 * np.eye(30)
    s = np.linalg.svd(b, compute_uv=False)
    ref = s.max() / s.min()
    assert np.isclose(condition_number(b), ref)
    assert np.isclose(condition_number(sp.csr_matrix(b), "sparse"), ref)
    with pytest.raises(ValueError):
        condition_number(a, "lapack")
    with pytest.raises(ValueError):
        condition_number(np.ones((2, 3)))


@pytest.mark.parametrize("k", [1, 2])
def test_condition_number_grows_like_h_minus_2(k):
    c = [global_condition_number(quad_mesh(n), k, PB) for n in (8, 16, 32)]
    rates = np.log2(np.array(c[1:]) / np.array(c[:-1]))
    assert np.allclose(rates, 2.0, atol=0.1)


def test_reduced_matrix_sizes():
    mesh = quad_mesh(4)
    k = 3
    full = reduced_matrix(mesh, k, PB)
    cond = reduced_matrix(mesh, k, PB, condense_interior=True)
    assert full.shape[0] - cond.shape[0] == mesh.n_region() * 3
    sol = solve_poisson(mesh, k, PB, condense=True)
    assert cond.shape[0] == sol.info["n_unknowns"]
    assert cond.nnz == sol.info["nnz"]
    pe = EllipticProblem(solution(3), advection=velocity(0, 3.0, 1.0))
    a = reduced_matrix(mesh, 2, pe, solver="elliptic")
    assert np.isclose(condition_number(a, "dense"),
                      condition_number(a, "sparse"))
    with pytest.raises(ValueError):
        reduced_matrix(mesh, 2, PB, solver="mixed")


def test_local_indicators():
    mesh = quad_mesh(2)
    el = LocalElement(mesh, 0, 2)
    ind = local_indicators(el)
    assert ind["cond_H"] >= 1.0 and ind["cond_G"] >= 1.0
    assert np.isclose(ind["stiffness_ratio"],
                      ind["lambda_max"] / ind["lambda_min"])
    allind = mesh_local_indicators(mesh, 2)
    assert allind["cond_H"].shape == (4,)
    # the four squares are congruent
    assert np.allclose(allind["stiffness_ratio"], ind["stiffness_ratio"])
    big = mesh_local_indicators(voronoi_mesh(10, seed=2), 4)
    small = mesh_local_indicators(voronoi_mesh(10, seed=2), 2)
    assert big["stiffness_ratio"].max() > small["stiffness_ratio"].max()
