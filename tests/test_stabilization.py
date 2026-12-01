import numpy as np
import pytest
from meshmanager import build_mesh2d
from meshmanager.dual import dual_mesh
from meshmanager.generators import (
    nonconvex_octo_mesh,
    quad_mesh,
    tria_mesh,
    voronoi_mesh,
)
from meshmanager.refine import refine_by_quads

from vemkit.local2d import LocalElement
from vemkit.stabilization import (
    consistency_matrix,
    edge_stiffness_1d,
    stabilization_matrix,
)

RNG = np.random.default_rng(21)

MESHES = {
    "triangles": lambda: tria_mesh(2, topology=2),
    "remapped": lambda: quad_mesh(3, cmap=1, wx=0.1, wy=0.1),
    "voronoi": lambda: voronoi_mesh(8, seed=1, lloyd=2),
    "octagons": lambda: nonconvex_octo_mesh(2),
    "hanging": lambda: refine_by_quads(quad_mesh(2), [0])[0],
    "dual": lambda: dual_mesh(tria_mesh(2)),
}
STABS = ("dofi", "diagonal", "boundary")
TOL = {1: 1e-13, 2: 1e-12, 3: 1e-11, 4: 1e-9, 5: 1e-7}


def unit_square(scale=1.0, shift=(0.0, 0.0)):
    v = scale * np.array([(0, 0), (1, 0), (1, 1), (0, 1)], float) + shift
    return build_mesh2d(v, [[0, 1, 2, 3]])


def btilde(el):
    b = el.B.copy()
    b[0] = 0.0
    return b


# ---------------------------------------------------------------------------
# building blocks
# ---------------------------------------------------------------------------
def test_edge_stiffness_1d():
    assert np.allclose(edge_stiffness_1d(1), [[1, -1], [-1, 1]])
    assert np.allclose(3 * edge_stiffness_1d(2),
                       [[7, -8, 1], [-8, 16, -8], [1, -8, 7]])
    for k in range(1, 8):
        a = edge_stiffness_1d(k)
        assert np.allclose(a, a.T) and np.allclose(a.sum(axis=1), 0)
        # exact on the derivative of s^k: int_0^1 (k s^(k-1))^2
        from vemkit.quadrature import gauss_lobatto
        s, _ = gauss_lobatto(k + 1)
        v = s ** k
        assert v @ a @ v == pytest.approx(k ** 2 / (2 * k - 1))
    with pytest.raises(ValueError):
        edge_stiffness_1d(1)[0, 0] = 2.0


def test_consistency_is_projected_energy():
    mesh = voronoi_mesh(8, seed=2)
    for r in range(mesh.n_region()):
        el = LocalElement(mesh, r, 3)
        g = el.G.copy()
        g[0] = 0
        c = consistency_matrix(el)
        assert np.allclose(c, el.pi_nabla_star.T @ g @ el.pi_nabla_star)
        assert np.allclose(c, c.T)


# ---------------------------------------------------------------------------
# stiffness
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("k", range(1, 6))
@pytest.mark.parametrize("name", MESHES)
def test_stiffness_consistency_and_stability(name, k):
    mesh = MESHES[name]()
    tol = TOL[k]
    for r in range(mesh.n_region()):
        el = LocalElement(mesh, r, k)
        bt = btilde(el)
        for stab in STABS:
            for proj in ("nabla", "zero"):
                a = el.stiffness(stab, proj)
                scale = np.abs(a).max()
                assert np.allclose(a, a.T, atol=tol * scale)
                # exact on polynomials: a_h(phi_i, m_alpha) = a(phi_i, m_alpha)
                assert np.allclose(a @ el.D, bt.T, atol=tol * scale * 10)
                # kernel = constants
                w = np.linalg.eigvalsh(a)
                assert abs(w[0]) < tol * scale * 10
                # one-dimensional kernel; the spectrum is wide for large k
                # because of the scaled-monomial moments
                assert w[1] > 0.01 and w[1] > 1e3 * abs(w[0])


def constant_dofs(el):
    v = np.zeros(el.n_dofs)
    v[:el.dofs.n_nodes] = 1.0
    if el.k >= 2:
        v[el.dofs.n_nodes] = 1.0          # mean of 1; other moments of 1
        v[el.dofs.interior_dofs()] = el.H[:el.dofs.n_interior, 0] / el.area
    return v


@pytest.mark.parametrize("k", range(1, 5))
def test_constants_in_the_kernel(k):
    mesh = voronoi_mesh(8, seed=3)
    for r in range(mesh.n_region()):
        el = LocalElement(mesh, r, k)
        one = constant_dofs(el)
        assert np.allclose(one, el.D[:, 0])
        for stab in STABS:
            a = el.stiffness(stab)
            assert np.abs(a @ one).max() < 1e-12 * np.abs(a).max()


def test_unit_square_k1_book_matrix():
    # book, eq:square-stiffness
    el = LocalElement(unit_square(), 0, 1)
    cons = 0.5 * np.array([[1, 0, -1, 0], [0, 1, 0, -1], [-1, 0, 1, 0],
                           [0, -1, 0, 1]])
    hg = np.array([1, -1, 1, -1])
    assert np.allclose(el.consistency(), cons, atol=1e-15)
    assert np.allclose(el.stiffness(), cons + np.outer(hg, hg) / 4,
                       atol=1e-15)
    # on the square both projections give the same stabilizing term
    assert np.allclose(el.stiffness(projector="zero"), el.stiffness())


def test_cpp_formula():
    # Solver::stiffness_matrix_consistency + stiffness_matrix_stability_term
    mesh = voronoi_mesh(8, seed=4)
    for k in (1, 2, 3):
        for r in range(mesh.n_region()):
            el = LocalElement(mesh, r, k)
            gd = el.G.copy()
            gd[0] = 0
            ip0 = np.eye(el.n_dofs) - el.D @ el.pi_zero_star
            cpp = el.pi_nabla_star.T @ gd @ el.pi_nabla_star + ip0.T @ ip0
            assert np.allclose(el.stiffness("dofi", "zero"), cpp)


def test_stabilization_kinds():
    mesh = voronoi_mesh(8, seed=5)
    el = LocalElement(mesh, 0, 3)
    n = el.n_dofs
    assert np.array_equal(stabilization_matrix(el, "dofi"), np.eye(n))
    d = np.diag(consistency_matrix(el))
    s = stabilization_matrix(el, "diagonal")
    assert np.allclose(np.diag(s), np.maximum(1.0, d))
    assert np.allclose(np.diag(stabilization_matrix(el, "diagonal",
                                                    floor=0.0)), d)
    b = stabilization_matrix(el, "boundary")
    assert np.allclose(b, b.T)
    inner = el.dofs.interior_dofs()
    assert np.allclose(b[np.ix_(inner, inner)], np.eye(len(inner)))
    # boundary part: zero on constants along the boundary
    assert np.allclose(b[:el.dofs.n_nodes, :el.dofs.n_nodes].sum(axis=1),
                       0)
    with pytest.raises(ValueError, match="stab"):
        el.stiffness("other")
    with pytest.raises(ValueError, match="projector"):
        el.stiffness("dofi", "other")


def test_boundary_stabilization_value():
    # unit square, k = 1, v = x: h int_dE (d_t x)^2 = sqrt(2) * 2
    el = LocalElement(unit_square(), 0, 1)
    v = el.dofs.vertex_coords[:, 0]
    s = stabilization_matrix(el, "boundary")
    assert v @ s @ v == pytest.approx(np.sqrt(2) * 2)


@pytest.mark.parametrize("stab", STABS)
def test_scaling_invariance_of_stiffness(stab):
    for k in (1, 2, 3):
        a = LocalElement(unit_square(), 0, k)
        b = LocalElement(unit_square(0.01, (3.0, -2.0)), 0, k)
        sa, sb = a.stiffness(stab), b.stiffness(stab)
        assert np.allclose(sa, sb, rtol=1e-9, atol=1e-12 * np.abs(sa).max())


def test_tau():
    el = LocalElement(voronoi_mesh(8, seed=6), 1, 2)
    s = el.stiffness(tau=0.0)
    assert np.allclose(s, el.consistency())
    assert np.allclose(el.stiffness(tau=3.0) - s,
                       3 * (el.stiffness() - s))


# ---------------------------------------------------------------------------
# mass and load
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("k", range(1, 5))
@pytest.mark.parametrize("name", MESHES)
def test_mass(name, k):
    mesh = MESHES[name]()
    tol = TOL[k]
    for r in range(mesh.n_region()):
        el = LocalElement(mesh, r, k)
        m = el.mass()
        assert np.allclose(m, m.T, atol=tol * el.area)
        assert np.linalg.eigvalsh(m)[0] > 0
        # exact on polynomials: m_h(phi_i, m_alpha) = int Pi0 phi_i m_alpha
        assert np.allclose(m @ el.D, el.C.T, atol=tol * el.area * 10)


def test_mass_scaling():
    for k in (1, 2, 3):
        a = LocalElement(unit_square(), 0, k)
        b = LocalElement(unit_square(0.1, (1.0, 1.0)), 0, k)
        assert np.allclose(b.mass(), 0.01 * a.mass(), atol=1e-14)
    # unit square, k = 1: total mass is the area
    el = LocalElement(unit_square(), 0, 1)
    one = np.ones(4)
    assert one @ el.mass() @ one == pytest.approx(1.0)


@pytest.mark.parametrize("k", range(1, 5))
def test_load(k):
    mesh = voronoi_mesh(8, seed=7)
    for r in range(mesh.n_region()):
        el = LocalElement(mesh, r, k)
        c = RNG.normal(size=el.n_poly)
        f = el.load(lambda x, c=c, el=el: el.basis.evaluate(c, x))
        # f in P_k: int f Pi0 phi_i = (C^T H^-1 H c)_i = (C^T c)_i
        assert np.allclose(f, el.C.T @ c, atol=TOL[k] * 10 * el.area)
        # constant source: load(1) . dofs(q) = int_E q for q in P_k
        ld = el.load(lambda x: np.ones(len(x)))
        assert ld @ (el.D @ c) == pytest.approx(el.H[0] @ c, rel=1e-9,
                                                abs=1e-12)

def test_load_scaling_and_cpp_formula():
    a = LocalElement(unit_square(), 0, 2)
    b = LocalElement(unit_square(0.5), 0, 2)

    def one(x):
        return np.ones(len(x))

    assert np.allclose(b.load(one), 0.25 * a.load(one))
    # C++ compute_virtual_rhs: intg_loc^T P0s
    from vemkit.quadrature import region_rule
    x, w = region_rule(a.mesh, 0, 8)
    intg = (w * np.sin(x[:, 0] + 2 * x[:, 1])) @ a.basis.values(x)
    assert np.allclose(a.load(lambda p: np.sin(p[:, 0] + 2 * p[:, 1]),
                              quad_degree=8), intg @ a.pi_zero_star)
