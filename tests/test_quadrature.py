from math import comb, factorial, sqrt

import numpy as np
import pytest
from meshmanager.generators import (
    builtin_mesh,
    nonconvex_octo_mesh,
    quad_mesh,
    tria_mesh,
    voronoi_mesh,
)

from vemkit.polynomials import ScaledMonomials, exponents, n_poly
from vemkit.quadrature import (
    ear_clipping,
    gauss_legendre,
    gauss_lobatto,
    gram_matrix,
    map_triangle,
    monomial_integrals,
    polygon_area_centroid,
    polygon_rule,
    region_rule,
    segment_rule,
    stiffness_gram,
    triangle_rule,
    triangulated_rule,
)

RNG = np.random.default_rng(7)

POLYGONS = {
    "triangle": [(0.0, 0.0), (1.0, 0.0), (0.2, 0.9)],
    "square": [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)],
    "pentagon": [(0.0, 0.0), (1.0, 0.0), (1.25, 0.72), (0.55, 1.15),
                 (-0.15, 0.68)],
    "hanging": [(0.0, 0.0), (0.5, 0.0), (1.0, 0.0), (1.0, 1.0),
                (0.0, 1.0)],
    "elongated": [(0.0, 0.0), (1.0, 0.0), (1.0, 0.1), (0.0, 0.1)],
}
NONSTAR = [(0.0, 0.0), (2.0, 0.0), (2.0, 2.0), (1.0, 0.7), (0.0, 2.0)]


def diameter(poly):
    p = np.asarray(poly, dtype=float)
    return max(np.linalg.norm(a - b) for a in p for b in p)


def basis_on(poly, k):
    _, cen = polygon_area_centroid(poly)
    return ScaledMonomials(cen, diameter(poly), k)


def signed_fan_integrals(basis, poly, degree):
    """Independent check: signed fan from vertex 0 (any simple polygon)."""
    p = np.asarray(poly, dtype=float)
    ref = triangle_rule(degree)
    m = ScaledMonomials(basis.center, basis.h, degree)
    total = np.zeros(m.n_poly)
    for i in range(1, len(p) - 1):
        x, w = map_triangle(ref, p[0], p[i], p[i + 1])
        total += w @ m.values(x)
    return total


# ---------------------------------------------------------------------------
# rules on [0, 1]
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("n", range(1, 12))
def test_gauss_legendre(n):
    s, w = gauss_legendre(n)
    assert np.all(np.diff(s) > 0) and 0 < s[0] and s[-1] < 1
    for d in range(2 * n):
        assert w @ s ** d == pytest.approx(1 / (d + 1), rel=1e-13)
    # not exact at the next degree (centred monomial, error ~ 4^-n)
    assert abs(w @ (2 * s - 1) ** (2 * n) - 1 / (2 * n + 1)) > 1e-7


@pytest.mark.parametrize("n", range(2, 12))
def test_gauss_lobatto(n):
    s, w = gauss_lobatto(n)
    assert s[0] == 0.0 and s[-1] == 1.0 and np.all(np.diff(s) > 0)
    assert np.allclose(s, 1 - s[::-1]) and np.allclose(w, w[::-1])
    for d in range(2 * n - 2):
        assert w @ s ** d == pytest.approx(1 / (d + 1), rel=1e-13)
    assert abs(w @ (2 * s - 1) ** (2 * n - 2) - 1 / (2 * n - 1)) > 1e-7


def test_gauss_lobatto_matches_cpp_set_face_dofs():
    # nodes (as fractions of the edge) and weights of VEM_Region::set_face_dofs
    s7, r5, r21 = sqrt(7.0), sqrt(5.0), sqrt(21.0)
    cpp = {
        1: ([0, 1], [1 / 2, 1 / 2]),
        2: ([0, 1 / 2, 1], [1 / 6, 4 / 6, 1 / 6]),
        3: ([0, (1 - r5 / 5) / 2, (1 + r5 / 5) / 2, 1],
            [1 / 12, 5 / 12, 5 / 12, 1 / 12]),
        4: ([0, (1 - r21 / 7) / 2, 1 / 2, (1 + r21 / 7) / 2, 1],
            [9 / 180, 49 / 180, 64 / 180, 49 / 180, 9 / 180]),
        5: ([0, (1 - sqrt((7 + 2 * s7) / 21)) / 2,
             (1 - sqrt((7 - 2 * s7) / 21)) / 2,
             (1 + sqrt((7 - 2 * s7) / 21)) / 2,
             (1 + sqrt((7 + 2 * s7) / 21)) / 2, 1],
            [2 / 60, (14 - s7) / 60, (14 + s7) / 60, (14 + s7) / 60,
             (14 - s7) / 60, 2 / 60]),
    }
    for k, (nodes, weights) in cpp.items():
        s, w = gauss_lobatto(k + 1)
        assert np.allclose(s, nodes, rtol=0, atol=1e-15)
        assert np.allclose(w, weights, rtol=0, atol=1e-15)


def test_segment_rule():
    p0, p1 = np.array([1.0, 2.0]), np.array([4.0, 6.0])
    x, w = segment_rule(p0, p1, gauss_legendre(3))
    assert w.sum() == pytest.approx(5.0)
    # int of x over the segment = length * midpoint x
    assert w @ x[:, 0] == pytest.approx(5.0 * 2.5)
    x, w = segment_rule(p0, p1, gauss_lobatto(4))
    assert np.allclose(x[0], p0) and np.allclose(x[-1], p1)
    x3, _ = segment_rule([0, 0, 0], [1, 1, 1], gauss_legendre(2))
    assert x3.shape == (2, 3)


def test_errors_segment():
    with pytest.raises(ValueError):
        gauss_legendre(0)
    with pytest.raises(ValueError):
        gauss_lobatto(1)


# ---------------------------------------------------------------------------
# triangles
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("degree", range(0, 16))
def test_triangle_rule_reference(degree):
    x, w = triangle_rule(degree)
    assert len(w) == (degree // 2 + 1) ** 2
    assert np.all(w > 0)
    assert np.all(x > 0) and np.all(x.sum(axis=1) < 1)
    for a in range(degree + 1):
        for b in range(degree + 1 - a):
            exact = factorial(a) * factorial(b) / factorial(a + b + 2)
            assert w @ (x[:, 0] ** a * x[:, 1] ** b) == \
                pytest.approx(exact, rel=1e-12, abs=1e-16)


def test_map_triangle():
    a, b, c = np.array([0.3, -0.2]), np.array([2.0, 0.5]), \
        np.array([-0.4, 1.7])
    area = 0.5 * ((b - a)[0] * (c - a)[1] - (b - a)[1] * (c - a)[0])
    x, w = map_triangle(triangle_rule(4), a, b, c)
    assert w.sum() == pytest.approx(area)
    assert (w @ x) / area == pytest.approx((a + b + c) / 3)
    _, wc = map_triangle(triangle_rule(4), a, c, b)
    assert wc.sum() == pytest.approx(-area)


# ---------------------------------------------------------------------------
# polygons
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("name", POLYGONS)
def test_area_centroid_and_rule(name):
    poly = POLYGONS[name]
    area, cen = polygon_area_centroid(poly)
    x, w = polygon_rule(poly, 3)
    assert np.all(w > 0)
    assert w.sum() == pytest.approx(area)
    assert (w @ x) / area == pytest.approx(cen)


@pytest.mark.parametrize("k", [1, 3, 5])
@pytest.mark.parametrize("name", POLYGONS)
def test_boundary_formula_matches_subtriangles(name, k):
    poly = POLYGONS[name]
    m = basis_on(poly, k)
    deg = 2 * k
    x, w = polygon_rule(poly, deg)
    big = ScaledMonomials(m.center, m.h, deg)
    ref = w @ big.values(x)
    mi = monomial_integrals(m, poly, deg)
    assert mi.shape == (n_poly(deg),)
    assert np.allclose(mi, ref, rtol=1e-12, atol=1e-15 * abs(ref[0]))
    area, _ = polygon_area_centroid(poly)
    assert mi[0] == pytest.approx(area)
    # first moments vanish at the centroid
    assert np.allclose(mi[1:3], 0, atol=1e-14)


def test_boundary_formula_nonconvex_and_any_center():
    m = ScaledMonomials([0.3, 1.9], 2.5, 6)     # centre outside E
    mi = monomial_integrals(m, NONSTAR)
    ref = signed_fan_integrals(m, NONSTAR, 6)
    assert np.allclose(mi, ref, rtol=1e-12, atol=1e-14)
    with pytest.raises(ValueError, match="star-shaped"):
        polygon_rule(NONSTAR, 2)
    x, w = triangulated_rule(NONSTAR, 6)
    assert np.all(w > 0)
    assert np.allclose(w @ m.values(x), ref, rtol=1e-12, atol=1e-14)


def test_ear_clipping():
    tris = ear_clipping(NONSTAR)
    assert tris.shape == (len(NONSTAR) - 2, 3)
    area, _ = polygon_area_centroid(NONSTAR)
    v = np.asarray(NONSTAR, dtype=float)
    d1, d2 = v[tris[:, 1]] - v[tris[:, 0]], v[tris[:, 2]] - v[tris[:, 0]]
    a = 0.5 * (d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0])
    assert np.all(a > 0) and np.isclose(a.sum(), area)
    with pytest.raises(ValueError, match="ear clipping"):
        ear_clipping(np.asarray(NONSTAR)[::-1])


def test_region_rule_falls_back_on_nonstar_cells():
    # random map on octagons: some cells are not star-shaped from the
    # centroid
    mesh = builtin_mesh(811, 8, wx=0.1, wy=0.1)
    fallback = 0
    for r in range(mesh.n_region()):
        verts = mesh.coords[mesh.get_regn_vrtx(r)]
        try:
            polygon_rule(verts, 2, mesh.coords_R(r))
        except ValueError:
            fallback += 1
        x, w = region_rule(mesh, r, 4)
        assert np.isclose(w.sum(), mesh.get_regn_measure(r))
        m = ScaledMonomials.from_region(mesh, r, 4)
        assert np.allclose(w @ m.values(x), monomial_integrals(m, verts),
                           rtol=1e-12, atol=1e-14)
    assert fallback > 0


def test_polygon_errors():
    with pytest.raises(ValueError, match="counterclockwise"):
        polygon_rule(POLYGONS["square"][::-1], 2)
    with pytest.raises(ValueError, match="shape"):
        polygon_rule([(0, 0), (1, 0)], 2)
    with pytest.raises(ValueError, match="2D"):
        monomial_integrals(ScaledMonomials([0, 0, 0], 1.0, 1),
                           POLYGONS["square"])


MESHES = {
    "voronoi": lambda: voronoi_mesh(20, seed=5, lloyd=1),
    "remapped": lambda: quad_mesh(4, cmap=1, wx=0.1, wy=0.1),
    "triangles": lambda: tria_mesh(3, topology=2),
    "octagons": lambda: nonconvex_octo_mesh(2),
}


@pytest.mark.parametrize("name", MESHES)
def test_mesh_regions(name):
    mesh = MESHES[name]()
    for r in range(mesh.n_region()):
        verts = mesh.coords[mesh.get_regn_vrtx(r)]
        m = ScaledMonomials.from_region(mesh, r, 3)
        mi = monomial_integrals(m, verts, 6)
        assert mi[0] == pytest.approx(mesh.get_regn_measure(r))
        assert np.allclose(mi[1:3], 0, atol=1e-14)   # centroid
        x, w = region_rule(mesh, r, 6)
        ref = w @ ScaledMonomials(m.center, m.h, 6).values(x)
        assert np.allclose(mi, ref, rtol=1e-11, atol=1e-15)


# ---------------------------------------------------------------------------
# Gram matrices
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("k", [0, 1, 2, 4])
@pytest.mark.parametrize("name", ["pentagon", "hanging", "elongated"])
def test_gram_matrices(name, k):
    poly = POLYGONS[name]
    m = basis_on(poly, k)
    x, w = polygon_rule(poly, 2 * k)
    val, grd = m.values(x), m.gradients(x)
    h_ref = (val * w[:, None]).T @ val
    g_ref = np.einsum("q,qis,qjs->ij", w, grd, grd)
    h, g = gram_matrix(m, poly), stiffness_gram(m, poly)
    assert np.allclose(h, h_ref, rtol=1e-12, atol=1e-16)
    assert np.allclose(g, g_ref, rtol=1e-12, atol=1e-14)
    assert np.allclose(h, h.T) and np.allclose(g, g.T)
    assert np.all(np.linalg.eigvalsh(h) > 0)
    if k > 0:
        # constants are in the kernel of G, nothing else
        assert np.allclose(g[0], 0) and np.allclose(g[:, 0], 0)
        assert np.all(np.linalg.eigvalsh(g[1:, 1:]) > 0)


def test_gram_on_unit_square_closed_form():
    m = ScaledMonomials([0.5, 0.5], 1.0, 3)
    h = gram_matrix(m, POLYGONS["square"])

    def mom(e):     # int_{-1/2}^{1/2} t^e dt
        return 0.0 if e % 2 else 2 * 0.5 ** (e + 1) / (e + 1)

    exps = exponents(3)
    ref = np.array([[mom(a[0] + b[0]) * mom(a[1] + b[1]) for b in exps]
                    for a in exps])
    assert np.allclose(h, ref, rtol=1e-14, atol=1e-16)
    assert comb(5, 2) == n_poly(3)
