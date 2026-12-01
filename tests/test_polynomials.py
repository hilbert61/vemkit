from itertools import combinations
from math import comb

import numpy as np
import pytest
from meshmanager.generators import quad_mesh, voronoi_mesh

from vemkit.polynomials import (
    ScaledMonomials,
    exponents,
    index,
    n_poly,
    orthonormalize,
)

RNG = np.random.default_rng(1234)

# test polygons (counterclockwise); the last one is elongated
POLYGONS = {
    "triangle": [(0.0, 0.0), (1.0, 0.0), (0.2, 0.9)],
    "square": [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)],
    "pentagon": [(0.0, 0.0), (1.0, 0.0), (1.25, 0.72), (0.55, 1.15),
                 (-0.15, 0.68)],
    "nonconvex": [(0.0, 0.0), (2.0, 0.0), (2.0, 2.0), (1.0, 0.7),
                  (0.0, 2.0)],
    "elongated": [(0.0, 0.0), (1.0, 0.0), (1.0, 0.1), (0.0, 0.1)],
}


# ---------------------------------------------------------------------------
# test-only helpers: geometry and exact integrals of polynomials
# ---------------------------------------------------------------------------
def geometry(poly):
    p = np.asarray(poly, dtype=float)
    x, y = p[:, 0], p[:, 1]
    xn, yn = np.roll(x, -1), np.roll(y, -1)
    cross = x * yn - xn * y
    area = 0.5 * cross.sum()
    cen = np.array([((x + xn) * cross).sum(),
                    ((y + yn) * cross).sum()]) / (6.0 * area)
    diam = max(np.linalg.norm(a - b) for a, b in combinations(p, 2))
    return area, cen, diam


def polygon_rule(poly, degree):
    """Quadrature exact for polynomials of the given degree.

    Fan of signed triangles from the first vertex, collapsed (Duffy)
    tensor Gauss rule on each triangle: exact, not an approximation, for
    polynomials of degree <= ``degree``.
    """
    p = np.asarray(poly, dtype=float)
    n = degree // 2 + 2
    s, w = np.polynomial.legendre.leggauss(n)
    s, w = (s + 1) / 2, w / 2
    u, v = np.meshgrid(s, s, indexing="ij")
    wu = np.outer(w, w)
    pts, wts = [], []
    for i in range(1, len(p) - 1):
        a, b, c = p[0], p[i], p[i + 1]
        det = (b - a)[0] * (c - a)[1] - (b - a)[1] * (c - a)[0]
        x = a + u[..., None] * (b - a) + (u * v)[..., None] * (c - b)
        pts.append(x.reshape(-1, 2))
        wts.append((wu * u * det).ravel())
    return np.vstack(pts), np.concatenate(wts)


def gram(basis, poly):
    x, w = polygon_rule(poly, 2 * basis.degree)
    m = basis.values(x)
    return (m * w[:, None]).T @ m


def rectangle_gram(basis, x0, x1, y0, y1):
    """Exact Gram matrix on a rectangle, in closed form."""
    cx, cy = basis.center
    h = basis.h

    def moment(e, a, b, c):
        lo, hi = (a - c) / h, (b - c) / h
        return h * (hi ** (e + 1) - lo ** (e + 1)) / (e + 1)

    exps = basis.exponents
    g = np.empty((basis.n_poly, basis.n_poly))
    for i, ai in enumerate(exps):
        for j, aj in enumerate(exps):
            g[i, j] = moment(ai[0] + aj[0], x0, x1, cx) \
                * moment(ai[1] + aj[1], y0, y1, cy)
    return g


def direct_value(alpha, center, h, x):
    return np.prod([((x[i] - center[i]) / h) ** a
                    for i, a in enumerate(alpha)])


def direct_derivative(alpha, center, h, x, i):
    if alpha[i] == 0:
        return 0.0
    beta = list(alpha)
    beta[i] -= 1
    return alpha[i] / h * direct_value(beta, center, h, x)


# ---------------------------------------------------------------------------
# counting and indexing
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("dim", [2, 3])
def test_counts(dim):
    assert n_poly(-1, dim) == 0
    for k in range(9):
        expected = (k + 1) * (k + 2) // 2 if dim == 2 else \
            (k + 1) * (k + 2) * (k + 3) // 6
        assert n_poly(k, dim) == expected
        e = exponents(k, dim)
        assert e.shape == (expected, dim)
        assert len({tuple(r) for r in e}) == expected
        assert np.all(np.diff(e.sum(axis=1)) >= 0)    # by degree
    assert exponents(-1, dim).shape == (0, dim)


def test_book_order_2d():
    assert exponents(2).tolist() == [[0, 0], [1, 0], [0, 1], [2, 0],
                                     [1, 1], [0, 2]]
    for i, (a, b) in enumerate(exponents(8)):
        d = a + b
        assert i == b + d * (d + 1) // 2           # C++ Poly2D::ab_to_ip


def test_order_3d():
    assert exponents(2, 3).tolist() == [
        [0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [2, 0, 0], [1, 1, 0],
        [1, 0, 1], [0, 2, 0], [0, 1, 1], [0, 0, 2]]
    deg3 = [tuple(r) for r in exponents(3, 3) if sum(r) == 3]
    assert deg3 == sorted(deg3, key=lambda a: (-a[0], -a[1]))


@pytest.mark.parametrize("dim", [2, 3])
def test_index_inverts_exponents(dim):
    for i, alpha in enumerate(exponents(7, dim)):
        assert index(alpha) == i
    with pytest.raises(ValueError):
        index((1, -1))
    with pytest.raises(ValueError):
        index((1, 2, 3, 4))


def test_hierarchy():
    for dim in (2, 3):
        e5 = exponents(5, dim)
        for k in range(5):
            assert np.array_equal(e5[:n_poly(k, dim)], exponents(k, dim))


# ---------------------------------------------------------------------------
# evaluation
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("dim", [2, 3])
def test_values_and_derivatives(dim):
    center, h, k = RNG.normal(size=dim), 0.7, 4
    m = ScaledMonomials(center, h, k)
    pts = center + RNG.uniform(-h, h, size=(7, dim))
    val, grd, hes = m.values(pts), m.gradients(pts), m.hessians(pts)
    assert val.shape == (7, m.n_poly)
    assert grd.shape == (7, m.n_poly, dim)
    assert hes.shape == (7, m.n_poly, dim, dim)
    for p, x in enumerate(pts):
        for j, alpha in enumerate(m.exponents):
            assert val[p, j] == pytest.approx(
                direct_value(alpha, center, h, x), rel=1e-13, abs=1e-15)
            for i in range(dim):
                assert grd[p, j, i] == pytest.approx(
                    direct_derivative(alpha, center, h, x, i),
                    rel=1e-13, abs=1e-14)
    # second derivatives by central differences of the gradients
    eps = 1e-6
    for i in range(dim):
        d = np.zeros(dim)
        d[i] = eps
        fd = (m.gradients(pts + d) - m.gradients(pts - d)) / (2 * eps)
        assert np.allclose(hes[:, :, :, i], fd, rtol=1e-6, atol=1e-6)
    assert np.allclose(m.laplacians(pts), np.trace(hes, axis1=2, axis2=3))
    assert m.values(pts[0]).shape == (1, m.n_poly)
    c = RNG.normal(size=m.n_poly)
    assert np.allclose(m.evaluate(c, pts), val @ c)


def test_constant_and_linear_monomials():
    m = ScaledMonomials([1.0, 2.0], 0.5, 1)
    x = np.array([[1.5, 1.75]])
    assert m.values(x).tolist() == [[1.0, 1.0, -0.5]]
    assert np.array_equal(m.gradients(x)[0], [[0, 0], [2, 0], [0, 2]])


@pytest.mark.parametrize("name", POLYGONS)
def test_bound_by_one(name):
    poly = np.array(POLYGONS[name])
    _, cen, diam = geometry(poly)
    m = ScaledMonomials(cen, diam, 6)
    lam = RNG.dirichlet(np.ones(len(poly)), 200)
    pts = np.vstack([poly, lam @ poly])
    assert np.abs(m.values(pts)).max() <= 1.0 + 1e-14


def test_translation_dilation_invariance():
    m = ScaledMonomials([0.2, -0.3], 0.8, 5)
    x0, lam = np.array([3.0, -7.0]), 2.5
    mm = ScaledMonomials(x0 + lam * m.center, lam * m.h, 5)
    pts = RNG.normal(size=(9, 2))
    assert np.allclose(m.values(pts), mm.values(x0 + lam * pts),
                       rtol=1e-12, atol=1e-13)
    assert np.allclose(m.gradients(pts),
                       lam * mm.gradients(x0 + lam * pts), rtol=1e-12)


# ---------------------------------------------------------------------------
# operations on coefficients
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("dim", [2, 3])
def test_derivative_and_laplacian_matrices(dim):
    k = 5
    m = ScaledMonomials(RNG.normal(size=dim), 1.3, k)
    pts = RNG.normal(size=(11, dim))
    c = RNG.normal(size=m.n_poly)
    lower = ScaledMonomials(m.center, m.h, k - 1)
    for i in range(dim):
        d = m.derivative_matrix(i)
        assert d.shape == (n_poly(k - 1, dim), n_poly(k, dim))
        assert np.allclose(lower.evaluate(d @ c, pts),
                           m.gradients(pts)[:, :, i] @ c)
    lap = m.laplacian_matrix()
    assert lap.shape == (n_poly(k - 2, dim), n_poly(k, dim))
    lower2 = ScaledMonomials(m.center, m.h, k - 2)
    assert np.allclose(lower2.evaluate(lap @ c, pts),
                       m.laplacians(pts) @ c)
    # restriction to a lower degree: leading block
    assert np.allclose(m.derivative_matrix(0, 2),
                       m.derivative_matrix(0)[:n_poly(1, dim),
                                              :n_poly(2, dim)])
    assert m.laplacian_matrix(0).shape == (0, 1)


def test_cpp_hessian_coefficients():
    # Poly2D::hessian: d2/dx2 m_(a,b) = a (a - 1) / h^2 m_(a-2,b)
    m = ScaledMonomials([0.0, 0.0], 2.0, 4)
    lap = m.laplacian_matrix()
    col = index((3, 1))
    assert lap[index((1, 1)), col] == pytest.approx(3 * 2 / 4.0)
    assert np.count_nonzero(lap[:, col]) == 1


@pytest.mark.parametrize("dim", [2, 3])
def test_change_basis(dim):
    m = ScaledMonomials(RNG.normal(size=dim), 0.6, 4)
    o = ScaledMonomials(RNG.normal(size=dim), 1.7, 5)
    t = m.change_basis(o)
    assert t.shape == (o.n_poly, m.n_poly)
    c = RNG.normal(size=(m.n_poly, 3))
    pts = RNG.normal(size=(8, dim))
    assert np.allclose(m.evaluate(c, pts), o.evaluate(t @ c, pts),
                       rtol=1e-11, atol=1e-11)
    # same basis: identity; inverse change: inverse matrix
    assert np.allclose(m.change_basis(m), np.eye(m.n_poly))
    back = ScaledMonomials(o.center, o.h, 4).change_basis(m)
    assert np.allclose(back @ t[:m.n_poly], np.eye(m.n_poly))
    # constant term of (xi + t)^a: binomial expansion
    one = ScaledMonomials(np.zeros(dim), 1.0, 3)
    shift = ScaledMonomials(np.ones(dim), 1.0, 3)
    col = index((3,) + (0,) * (dim - 1))
    assert one.change_basis(shift)[:, col][index((0,) * dim)] == \
        pytest.approx(comb(3, 0))


def test_from_region():
    mesh = voronoi_mesh(12, seed=3)
    for r in range(mesh.n_region()):
        m = ScaledMonomials.from_region(mesh, r, 3)
        assert np.array_equal(m.center, mesh.coords_R(r))
        assert m.h == mesh.h_regn(r)
        pts = mesh.coords[mesh.get_regn_vrtx(r)]
        assert np.abs(m.values(pts)).max() <= 1.0 + 1e-14
    q = ScaledMonomials.from_region(quad_mesh(2), 0, 1)
    assert np.allclose(q.center, [0.25, 0.25])
    assert q.h == pytest.approx(np.sqrt(0.5))


def test_errors():
    with pytest.raises(ValueError, match="dim"):
        ScaledMonomials([0.0], 1.0, 2)
    with pytest.raises(ValueError, match="positive"):
        ScaledMonomials([0.0, 0.0], 0.0, 2)
    with pytest.raises(ValueError, match="degree"):
        ScaledMonomials([0.0, 0.0], 1.0, -1)
    with pytest.raises(ValueError, match="degree"):
        n_poly(-2)
    m = ScaledMonomials([0.0, 0.0], 1.0, 2)
    with pytest.raises(ValueError, match="columns"):
        m.values(np.zeros((3, 3)))
    with pytest.raises(ValueError, match="direction"):
        m.derivative_matrix(2)
    with pytest.raises(ValueError, match="degree"):
        m.change_basis(ScaledMonomials([0.0, 0.0], 1.0, 1))
    with pytest.raises(ValueError, match="dimensions"):
        m.change_basis(ScaledMonomials([0.0, 0.0, 0.0], 1.0, 2))


# ---------------------------------------------------------------------------
# orthonormalization
# ---------------------------------------------------------------------------
def test_exact_integrals_helper():
    # area and first moments of the test polygons
    for poly in POLYGONS.values():
        area, cen, diam = geometry(poly)
        x, w = polygon_rule(poly, 2)
        assert w.sum() == pytest.approx(area)
        assert (w[:, None] * x).sum(axis=0) / area == \
            pytest.approx(cen)
    m = ScaledMonomials([0.3, 0.6], 0.9, 4)
    assert np.allclose(gram(m, POLYGONS["square"]),
                       rectangle_gram(m, 0, 1, 0, 1), rtol=1e-13)


@pytest.mark.parametrize("method", ["mgs2", "cholesky", "svd"])
@pytest.mark.parametrize("name", POLYGONS)
def test_orthonormalize(name, method):
    poly = POLYGONS[name]
    area, cen, diam = geometry(poly)
    k = 4 if name == "elongated" else 5
    m = ScaledMonomials(cen, diam, k)
    g = gram(m, poly) / area
    u = orthonormalize(g, method)
    # the eigenvalue route loses accuracy on the ill-conditioned matrix
    atol = 1e-5 if (method, name) == ("svd", "elongated") else 1e-10
    assert np.allclose(u.T @ g @ u, np.eye(m.n_poly), atol=atol)
    if method != "svd":
        assert np.allclose(u, np.triu(u))           # hierarchical
        assert np.all(np.diag(u) > 0)


def test_mgs2_on_rectangle_matches_cholesky():
    m = ScaledMonomials([0.5, 0.5], np.sqrt(2.0), 6)
    g = rectangle_gram(m, 0, 1, 0, 1)
    u1, u2 = orthonormalize(g), orthonormalize(g, "cholesky")
    assert np.allclose(u1, u2, rtol=1e-8, atol=1e-8)
    assert np.allclose(u1.T @ g @ u1, np.eye(m.n_poly), atol=1e-12)


def test_mgs2_reorthogonalization_on_ill_conditioned_gram():
    poly = POLYGONS["elongated"]
    area, cen, diam = geometry(poly)
    m = ScaledMonomials(cen, diam, 4)
    g = gram(m, poly) / area
    assert np.linalg.cond(g) > 1e10
    u = orthonormalize(g)
    loss = np.abs(u.T @ g @ u - np.eye(m.n_poly)).max()
    assert loss < 1e-12


def test_orthonormalize_errors():
    with pytest.raises(ValueError, match="square"):
        orthonormalize(np.ones((2, 3)))
    with pytest.raises(ValueError, match="symmetric"):
        orthonormalize([[1.0, 0.5], [0.0, 1.0]])
    with pytest.raises(ValueError, match="method"):
        orthonormalize(np.eye(2), "qr")
    singular = np.ones((2, 2))
    for method in ("mgs2", "cholesky", "svd"):
        with pytest.raises(ValueError):
            orthonormalize(singular, method)
