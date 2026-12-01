"""Quadrature on segments, triangles and polygons.

Rules are returned as a pair ``(points, weights)`` of NumPy arrays.
Rules on ``[0, 1]`` have one-dimensional ``points``; rules on a segment,
a triangle or a polygon have ``points`` of shape ``(n, dim)``.

- ``gauss_legendre(n)``: Gauss-Legendre rule on ``[0, 1]``, exact for
  polynomials of degree ``2n - 1``.
- ``gauss_lobatto(n)``: Gauss-Lobatto rule on ``[0, 1]`` (end points
  included), exact for degree ``2n - 3``; it gives the edge nodes of the
  virtual element space of degree ``k = n - 1``.
- ``segment_rule``: a rule on ``[0, 1]`` mapped onto a segment.
- ``triangle_rule(degree)``: collapsed Gauss rule on the reference
  triangle, exact for the given degree.
- ``polygon_rule``, ``region_rule``: sub-triangles joining the centroid
  to the edges (the construction of the C++ code).
- ``monomial_integrals``, ``gram_matrix``, ``stiffness_gram``: exact
  integrals of scaled monomials over a polygon, computed on its boundary
  only (Euler's theorem on homogeneous functions).
"""

from __future__ import annotations

import numpy as np
import scipy.special

from .polynomials import ScaledMonomials, index

__all__ = [
    "ear_clipping",
    "gauss_legendre",
    "gauss_lobatto",
    "gram_matrix",
    "map_triangle",
    "monomial_integrals",
    "polygon_area_centroid",
    "polygon_rule",
    "region_rule",
    "segment_rule",
    "stiffness_gram",
    "triangle_rule",
    "triangulated_rule",
]


# ---------------------------------------------------------------------------
# rules on [0, 1]
# ---------------------------------------------------------------------------
def gauss_legendre(n: int):
    """Gauss-Legendre rule with ``n`` points on ``[0, 1]``.

    Exact for polynomials of degree at most ``2n - 1``.

    Returns
    -------
    points, weights : ndarray, shape (n,)
        Increasing points; the weights sum to 1.
    """
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    s, w = np.polynomial.legendre.leggauss(n)
    return (s + 1.0) / 2.0, w / 2.0


def gauss_lobatto(n: int):
    """Gauss-Lobatto rule with ``n`` points on ``[0, 1]``.

    The points are 0, 1 and the ``n - 2`` roots of the derivative of the
    Legendre polynomial of degree ``n - 1`` (mapped to ``[0, 1]``). The
    rule is exact for polynomials of degree at most ``2n - 3``. With
    ``n = k + 1`` it gives the edge nodes of the virtual element space
    of degree ``k`` (book, Chapter 3).

    Returns
    -------
    points, weights : ndarray, shape (n,)
        Increasing points; the weights sum to 1.
    """
    if n < 2:
        raise ValueError(f"n must be >= 2, got {n}")
    if n == 2:
        inner = np.zeros(0)
    else:
        # roots of P'_{n-1} = roots of the Jacobi polynomial P^{(1,1)}_{n-2}
        inner = np.sort(scipy.special.roots_jacobi(n - 2, 1.0, 1.0)[0])
    s = np.concatenate(([-1.0], inner, [1.0]))
    p = scipy.special.eval_legendre(n - 1, s)
    w = 2.0 / (n * (n - 1) * p ** 2)
    return (s + 1.0) / 2.0, w / 2.0


def segment_rule(p0, p1, rule):
    """Map a rule on ``[0, 1]`` onto the segment from ``p0`` to ``p1``.

    Parameters
    ----------
    p0, p1 : array_like, shape (dim,)
        End points; the rule runs from ``p0`` to ``p1``.
    rule : tuple of ndarray
        ``(points, weights)`` on ``[0, 1]``.

    Returns
    -------
    points : ndarray, shape (n, dim)
    weights : ndarray, shape (n,)
        Multiplied by the length of the segment.
    """
    p0 = np.asarray(p0, dtype=float)
    p1 = np.asarray(p1, dtype=float)
    s, w = (np.asarray(a, dtype=float) for a in rule)
    return p0 + s[:, None] * (p1 - p0), w * np.linalg.norm(p1 - p0)


# ---------------------------------------------------------------------------
# triangles
# ---------------------------------------------------------------------------
def triangle_rule(degree: int):
    """Rule on the reference triangle ``(0,0), (1,0), (0,1)``.

    Collapsed (Duffy) product rule: the triangle is the image of the unit
    square under ``(u, v) -> (u (1 - v), u v)``, whose Jacobian is ``u``.
    The factor ``u`` is absorbed in a Gauss-Jacobi rule, and both
    directions use ``degree // 2 + 1`` points, so that the rule is exact
    for polynomials of degree at most ``degree`` (in fact up to
    ``2 (degree // 2) + 1``). All weights are positive and all points are
    interior.

    Returns
    -------
    points : ndarray, shape ((degree // 2 + 1)**2, 2)
    weights : ndarray
        They sum to 1/2, the area of the reference triangle.
    """
    if degree < 0:
        raise ValueError(f"degree must be >= 0, got {degree}")
    n = degree // 2 + 1
    xu, wu = scipy.special.roots_jacobi(n, 0.0, 1.0)   # weight (1 + x)
    u, wu = (xu + 1.0) / 2.0, wu / 4.0                  # weight u on [0,1]
    v, wv = gauss_legendre(n)
    uu, vv = np.meshgrid(u, v, indexing="ij")
    pts = np.column_stack(((uu * (1.0 - vv)).ravel(), (uu * vv).ravel()))
    return pts, np.outer(wu, wv).ravel()


def map_triangle(rule, a, b, c):
    """Map a reference-triangle rule onto the triangle ``a, b, c``.

    The weights are multiplied by ``2 |T|`` with the signed area
    ``|T|``: they are negative if ``a, b, c`` is clockwise.

    Returns
    -------
    points : ndarray, shape (n, 2)
    weights : ndarray, shape (n,)
    """
    a, b, c = (np.asarray(p, dtype=float) for p in (a, b, c))
    ref, w = rule
    det = (b - a)[0] * (c - a)[1] - (b - a)[1] * (c - a)[0]
    pts = a + ref[:, :1] * (b - a) + ref[:, 1:2] * (c - a)
    return pts, w * det


# ---------------------------------------------------------------------------
# polygons
# ---------------------------------------------------------------------------
def _vertices(vertices):
    v = np.asarray(vertices, dtype=float)
    if v.ndim != 2 or v.shape[1] != 2 or v.shape[0] < 3:
        raise ValueError("vertices must be an array of shape (n, 2), "
                         f"n >= 3; got {v.shape}")
    return v


def polygon_area_centroid(vertices):
    """Signed area and centroid of a polygon (shoelace formulas).

    Returns
    -------
    area : float
        Positive for counterclockwise vertices.
    centroid : ndarray, shape (2,)
    """
    v = _vertices(vertices)
    x, y = v[:, 0], v[:, 1]
    xn, yn = np.roll(x, -1), np.roll(y, -1)
    cross = x * yn - xn * y
    area = 0.5 * cross.sum()
    cen = np.array([((x + xn) * cross).sum(),
                    ((y + yn) * cross).sum()]) / (6.0 * area)
    return area, cen


def polygon_rule(vertices, degree: int, center=None):
    """Rule on a polygon from the sub-triangles of a centre.

    The polygon is split into the triangles ``(center, V_i, V_{i+1})``
    and ``triangle_rule(degree)`` is used on each of them, as in the C++
    code (``Poly2D::compute_moment``). The rule is exact for polynomials
    of degree at most ``degree``.

    Parameters
    ----------
    vertices : array_like, shape (n, 2)
        Vertices in counterclockwise order.
    degree : int
    center : array_like, shape (2,), optional
        Default: the centroid (barycentre) of the polygon.

    Returns
    -------
    points : ndarray, shape (m, 2)
    weights : ndarray, shape (m,)
        All positive.

    Raises
    ------
    ValueError
        If the polygon is clockwise or is not star-shaped with respect
        to the centre (a sub-triangle has a nonpositive area).
    """
    v = _vertices(vertices)
    area, cen = polygon_area_centroid(v)
    if not area > 0:
        raise ValueError("the polygon must be counterclockwise")
    c = cen if center is None else np.asarray(center, dtype=float)
    ref = triangle_rule(degree)
    pts, wts = [], []
    for i in range(len(v)):
        p, w = map_triangle(ref, c, v[i], v[(i + 1) % len(v)])
        if not w.sum() > 1e-14 * area:
            raise ValueError("the polygon is not star-shaped with respect "
                             f"to the centre (sub-triangle {i})")
        pts.append(p)
        wts.append(w)
    return np.vstack(pts), np.concatenate(wts)


def ear_clipping(vertices) -> np.ndarray:
    """Triangulation of a simple polygon by ear clipping.

    Parameters
    ----------
    vertices : array_like, shape (n, 2)
        Vertices in counterclockwise order.

    Returns
    -------
    ndarray of int, shape (n - 2, 3)
        Counterclockwise triangles, as indices into ``vertices``.
    """
    v = _vertices(vertices)
    idx = list(range(len(v)))
    tris = []

    def cross(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    scale = np.ptp(v, axis=0).max() ** 2
    while len(idx) > 3:
        for j in range(len(idx)):
            i0, i1, i2 = idx[j - 1], idx[j], idx[(j + 1) % len(idx)]
            a, b, c = v[i0], v[i1], v[i2]
            if cross(a, b, c) <= 1e-14 * scale:
                continue                        # reflex or flat vertex
            inside = False
            for m in idx:
                if m in (i0, i1, i2):
                    continue
                p = v[m]
                if (cross(a, b, p) >= 0 and cross(b, c, p) >= 0
                        and cross(c, a, p) >= 0):
                    inside = True
                    break
            if not inside:
                tris.append((i0, i1, i2))
                idx.pop(j)
                break
        else:
            raise ValueError("ear clipping failed: the polygon is not "
                             "simple or not counterclockwise")
    tris.append(tuple(idx))
    return np.array(tris, dtype=np.int64)


def triangulated_rule(vertices, degree: int):
    """Rule on a simple polygon from an ear-clipping triangulation.

    Exact for polynomials of degree at most ``degree``; used when the
    polygon is not star-shaped with respect to its centroid.
    """
    v = _vertices(vertices)
    ref = triangle_rule(degree)
    pts, wts = [], []
    for t in ear_clipping(v):
        p, w = map_triangle(ref, *v[t])
        pts.append(p)
        wts.append(w)
    return np.vstack(pts), np.concatenate(wts)


def region_rule(mesh, region: int, degree: int):
    """``polygon_rule`` on a region of a ``meshmanager`` mesh.

    The centre is the centroid ``mesh.coords_R(region)``. If the region
    is not star-shaped with respect to its centroid, the rule falls
    back to ``triangulated_rule``.
    """
    verts = mesh.coords[mesh.get_regn_vrtx(region)]
    try:
        return polygon_rule(verts, degree, mesh.coords_R(region))
    except ValueError as err:
        if "star-shaped" not in str(err):
            raise
        return triangulated_rule(verts, degree)


def monomial_integrals(basis: ScaledMonomials, vertices,
                       degree: int | None = None) -> np.ndarray:
    """Exact integrals of the scaled monomials over a polygon.

    Every scaled monomial ``m_alpha`` is homogeneous of degree
    ``|alpha|`` in ``x - x_E``, so that
    ``div((x - x_E) m_alpha) = (2 + |alpha|) m_alpha``. By the
    divergence theorem,

    ``int_E m_alpha = 1 / (2 + |alpha|) * sum_e ((x_e - x_E) . n_e)
    int_e m_alpha``,

    where ``(x_e - x_E) . n_e`` is constant on each edge ``e``. The edge
    integrals use a Gauss-Legendre rule exact for the degree. The
    formula holds for any simple polygon, convex or not, and for any
    centre ``x_E``; no sub-triangulation is needed.

    Parameters
    ----------
    basis : ScaledMonomials
        Two-dimensional basis (centre and scaling length).
    vertices : array_like, shape (n, 2)
        Vertices in counterclockwise order.
    degree : int, optional
        Maximum degree of the monomials; default ``basis.degree``.

    Returns
    -------
    ndarray, shape (n_poly(degree),)
        ``int_E m_alpha`` in the order of ``exponents(degree)``.
    """
    if basis.dim != 2:
        raise ValueError("monomial_integrals is implemented in 2D only")
    v = _vertices(vertices)
    deg = basis.degree if degree is None else int(degree)
    if deg < 0:
        raise ValueError(f"degree must be >= 0, got {deg}")
    m = basis if deg == basis.degree else \
        ScaledMonomials(basis.center, basis.h, deg)
    s, w = gauss_legendre(deg // 2 + 1)
    xe = basis.center
    total = np.zeros(m.n_poly)
    for i in range(len(v)):
        p0, p1 = v[i], v[(i + 1) % len(v)]
        d = p1 - p0
        # ((x_e - x_E) . n_e) |e| with the outward normal (d_y, -d_x)/|e|
        flux = (p0 - xe) @ np.array([d[1], -d[0]])
        total += flux * (w @ m.values(p0 + s[:, None] * d))
    return total / (2.0 + m.exponents.sum(axis=1))


def gram_matrix(basis: ScaledMonomials, vertices) -> np.ndarray:
    """Matrix ``H`` of the ``L^2`` inner products of the scaled monomials.

    ``H[i, j] = int_E m_i m_j``. Since ``m_alpha m_beta = m_(alpha+beta)``,
    the entries are taken from ``monomial_integrals`` of degree ``2k``.
    This is the matrix ``matH`` of the C++ code
    (``|E| * compute_moment``).

    Returns
    -------
    ndarray, shape (basis.n_poly, basis.n_poly)
    """
    exps = basis.exponents
    ints = monomial_integrals(basis, vertices, 2 * basis.degree)
    idx = np.array([[index(a + b) for b in exps] for a in exps])
    return ints[idx]


def stiffness_gram(basis: ScaledMonomials, vertices) -> np.ndarray:
    """Matrix of the inner products of the gradients of the monomials.

    ``G[i, j] = int_E grad m_i . grad m_j`` (without the replacement of
    the first row used to fix the constants), computed exactly from
    ``monomial_integrals`` of degree ``2k - 2``.

    Returns
    -------
    ndarray, shape (basis.n_poly, basis.n_poly)
    """
    exps = basis.exponents
    npl = basis.n_poly
    g = np.zeros((npl, npl))
    if basis.degree == 0:
        return g
    ints = monomial_integrals(basis, vertices, 2 * basis.degree - 2)
    h2 = basis.h ** 2
    for s in range(2):
        e = np.zeros(2, dtype=int)
        e[s] = 1
        for i, a in enumerate(exps):
            if a[s] == 0:
                continue
            for j, b in enumerate(exps):
                if b[s] == 0:
                    continue
                g[i, j] += a[s] * b[s] / h2 * ints[index(a + b - 2 * e)]
    return g
