"""Tests of ``vemkit.edge2d`` (book, Section 16.2 and Chapter 25)."""

import numpy as np
import pytest
import scipy.linalg as sl
from meshmanager.dual import dual_mesh
from meshmanager.generators import (
    builtin_mesh,
    nonconvex_octo_mesh,
    quad_mesh,
    tria_mesh,
    voronoi_mesh,
)

from vemkit.edge2d import (
    EdgeLocalElement2D,
    assemble_edge2d,
    discrete_gradient,
    edge_dimension,
    edge_global_map,
    edge_interpolant,
    nodal_dimension,
    nodal_free_dofs,
    nodal_interpolant,
)
from vemkit.polynomials import n_poly

MESHES = {
    "triangles": lambda: tria_mesh(2, topology=2),
    "quads": lambda: quad_mesh(2),
    "perturbed": lambda: builtin_mesh(102, 3, wx=0.5, wy=0.5),
    "voronoi": lambda: voronoi_mesh(9, seed=1, lloyd=20),
    "octagons": lambda: nonconvex_octo_mesh(2),
    "dual": lambda: dual_mesh(tria_mesh(2)),
}
KS = (1, 2, 3)


def elements(names=MESHES, ks=KS, eps=1.0, mu=1.0):
    for name in names:
        mesh = MESHES[name]()
        for k in ks:
            for r in (0, mesh.n_region() // 2):
                yield name, k, EdgeLocalElement2D(mesh, r, k, eps, mu)


def embedding(k):
    """Componentwise basis of [P_k]^2 inside that of [P_{k+1}]^2."""
    npk, npk1 = n_poly(k), n_poly(k + 1)
    e = np.zeros((2 * npk1, 2 * npk))
    e[:npk, :npk] = np.eye(npk)
    e[npk1:npk1 + npk, npk:] = np.eye(npk)
    return e


def test_dimensions():
    assert edge_dimension(1, 4) == 11
    assert edge_dimension(2, 5) == 15 + 6 + 3 - 1
    assert nodal_dimension(1, 4) == 8 + 3
    for _, k, el in elements(names=("voronoi",)):
        assert el.n_dofs == edge_dimension(k, el.n_edges)


def test_invalid_arguments():
    mesh = quad_mesh(2)
    with pytest.raises(ValueError):
        EdgeLocalElement2D(mesh, 0, 0)
    with pytest.raises(ValueError):
        EdgeLocalElement2D(mesh, 0, 1, eps=0.0)
    with pytest.raises(ValueError):
        assemble_edge2d(mesh, 1, mu=-1.0)


def test_split_matrix_invertible():
    for _, k, el in elements(names=("voronoi", "octagons")):
        for m in (k, k + 1):
            s = el.split_matrix(m)
            assert s.shape == (2 * n_poly(m), 2 * n_poly(m))
            assert np.linalg.cond(s) < 1e8


@pytest.mark.parametrize("name", list(MESHES))
def test_projections_reproduce_polynomials(name):
    for _, k, el in elements(names=(name,)):
        npk = n_poly(k)
        tol = 1e-9 * 10 ** k
        assert np.abs(el.pi_star @ el.D - np.eye(2 * npk)).max() < tol
        assert np.abs(el.pi_star_k1 @ el.D - embedding(k)).max() < tol


@pytest.mark.parametrize("name", list(MESHES))
def test_projections_are_nested(name):
    """``Pi^0_k (Pi^0_{k+1} v) = Pi^0_k v`` on the whole local space."""
    for _, k, el in elements(names=(name,)):
        cross = embedding(k).T @ el.H2(k + 1)
        nested = np.linalg.solve(el.H2(k), cross @ el.pi_star_k1)
        assert np.abs(nested - el.pi_star).max() < 1e-8 * 10 ** k


def test_rotation_of_polynomial_fields():
    """``rot`` of the interpolant of a field of [P_k]^2 is exact."""
    rng = np.random.default_rng(27)
    for _, k, el in elements(names=("voronoi", "dual", "octagons")):
        c = rng.standard_normal(2 * n_poly(k))
        npk = n_poly(k)
        m = el.monomials
        exact = (m.derivative_matrix(0, k) @ c[npk:]
                 - m.derivative_matrix(1, k) @ c[:npk])
        assert np.allclose(el.rot_star @ el.D @ c, exact, atol=1e-9)


def test_mass_consistency_on_polynomials():
    for _, k, el in elements(eps=2.5):
        for tau in (0.0, 1.0, 10.0):
            got = el.D.T @ el.mass(tau) @ el.D
            assert np.allclose(got, 2.5 * el.H2(k), rtol=1e-9,
                               atol=1e-12)


def test_mass_rank_and_definiteness():
    for _, k, el in elements(names=("voronoi", "perturbed", "octagons")):
        assert np.linalg.matrix_rank(el.mass(0.0)) == 2 * n_poly(k)
        assert sl.eigvalsh(el.mass(1.0)).min() > 0.0
        s = el.mass_stabilization()
        assert np.allclose(s, s.T)


def test_stabilization_scaling():
    """The local matrices scale like ``h^2`` under a dilation."""
    small = quad_mesh(4)
    large = quad_mesh(2)
    for k in (1, 2):
        a = EdgeLocalElement2D(small, 0, k)
        b = EdgeLocalElement2D(large, 0, k)
        ratio = b.mass(1.0) / np.where(a.mass(1.0) == 0, 1, a.mass(1.0))
        mask = np.abs(a.mass(1.0)) > 1e-12
        assert np.allclose(ratio[mask], 4.0, rtol=1e-8)
        assert np.allclose(b.stiffness(), a.stiffness(), atol=1e-10)


def test_orientation_of_shared_edges():
    """Neighbours write the same global unknowns of a smooth field."""
    def field(x):
        return np.column_stack([np.sin(x[:, 1]) + x[:, 0] ** 3,
                                np.cos(2 * x[:, 0]) * x[:, 1]])
    for name in ("voronoi", "perturbed", "dual"):
        mesh = MESHES[name]()
        for k in (1, 2):
            maps, n, _ = edge_global_map(mesh, k)
            values = [[] for _ in range(n)]
            for r in range(mesh.n_region()):
                el = EdgeLocalElement2D(mesh, r, k)
                for g, v in zip(maps[r], el.dof_signs * el.dof_values(field),
                                strict=True):
                    values[g].append(v)
            for vs in values:
                assert np.ptp(vs) < 1e-12 if vs else True


@pytest.mark.parametrize("name", ["voronoi", "perturbed", "octagons",
                                  "dual"])
def test_discrete_gradient_on_polynomials(name):
    mesh = MESHES[name]()
    for k in KS:
        def q(x, k=k):
            return x[:, 0] ** (k + 1) - 2 * x[:, 0] * x[:, 1] ** k + x[:, 1]

        def grad_q(x, k=k):
            return np.column_stack([
                (k + 1) * x[:, 0] ** k - 2 * x[:, 1] ** k,
                -2 * k * x[:, 0] * x[:, 1] ** (k - 1) + 1])
        g = discrete_gradient(mesh, k)
        got = g @ nodal_interpolant(mesh, k, q, grad_q)
        assert np.abs(got - edge_interpolant(mesh, k, grad_q)).max() < 1e-10


@pytest.mark.parametrize("name", ["voronoi", "perturbed", "octagons"])
def test_exact_sequence(name):
    """``K G = 0``, rank of ``G`` on ``V^n_{h,0}``, rank of ``K``."""
    mesh = MESHES[name]()
    for k in (1, 2):
        system = assemble_edge2d(mesh, k)
        g = discrete_gradient(mesh, k)
        assert abs(system.K @ g).max() < 1e-10
        nf = nodal_free_dofs(mesh, k)
        g0 = g[system.free][:, nf].toarray()
        assert np.abs(g[:, nf].toarray()).sum() == pytest.approx(
            np.abs(g0).sum())
        assert np.linalg.matrix_rank(g0) == len(nf)
        k0, _ = system.matrices()
        rank = np.linalg.matrix_rank(k0.toarray())
        assert rank == system.n_free - len(nf)
        assert rank == mesh.n_region() * n_poly(k - 1) - 1


@pytest.mark.parametrize("name", ["voronoi", "perturbed"])
def test_spectrum_counts(name):
    """Zero and positive eigenvalues as in ``eq:em-eigen-kernel``."""
    mesh = MESHES[name]()
    for k in (1, 2):
        system = assemble_edge2d(mesh, k)
        k0, m0 = system.matrices(1.0)
        w = sl.eigh(k0.toarray(), m0.toarray(), eigvals_only=True)
        zero = np.abs(w) < 1e-8 * np.pi ** 2
        assert zero.sum() == len(nodal_free_dofs(mesh, k))
        assert (w[~zero] > 0).all()


def test_first_eigenvalues_unit_square():
    """Twelve smallest positive eigenvalues near pi^2 (m^2 + n^2)."""
    exact = np.pi ** 2 * np.array([1, 1, 2, 4, 4, 5, 5, 8, 9, 9, 10, 10])
    mesh = builtin_mesh(102, 8, wx=0.5, wy=0.5)
    system = assemble_edge2d(mesh, 2)
    k0, m0 = system.matrices(1.0)
    w = sl.eigh(k0.toarray(), m0.toarray(), eigvals_only=True)
    pos = w[w > 1e-8 * np.pi ** 2][:12]
    assert (np.abs(pos - exact) / exact).max() < 0.01


def test_mass_monotone_in_tau():
    """Eigenvalues do not increase as ``tau`` grows."""
    mesh = voronoi_mesh(16, seed=1, lloyd=20)
    system = assemble_edge2d(mesh, 1)
    prev = None
    for tau in (0.1, 1.0, 10.0):
        k0, m0 = system.matrices(tau)
        w = sl.eigh(k0.toarray(), m0.toarray(), eigvals_only=True)
        pos = np.sort(w[w > 1e-8])
        if prev is not None:
            assert (pos <= prev * (1 + 1e-10)).all()
        prev = pos
