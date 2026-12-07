"""Auxiliary fine-mesh solver for the local problems of Chapter 9.

A virtual function of degree one is the harmonic function with a given
continuous, piecewise linear trace.  It is approximated here by linear
finite elements on a fan triangulation of the polygon, refined
uniformly.  The same construction produced Figure 3.2 of the book
(script ch03/figs/scripts/fig_basis_functions.py in the book sources).

This module is used only to draw figures; it is not part of vemkit.
"""

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


def fan(poly, x0):
    """Fan triangulation of poly from x0; checks that it is valid."""
    n = len(poly)
    pts = np.vstack([poly, x0])
    tris = np.array([(n, i, (i + 1) % n) for i in range(n)])
    a = pts[tris]
    area = 0.5 * ((a[:, 1, 0] - a[:, 0, 0]) * (a[:, 2, 1] - a[:, 0, 1])
                  - (a[:, 1, 1] - a[:, 0, 1]) * (a[:, 2, 0] - a[:, 0, 0]))
    if not (area > 0).all():
        raise ValueError("x0 does not see every vertex")
    return pts, tris


def refine(pts, tris):
    """Uniform red refinement: each triangle into four."""
    pts = [tuple(p) for p in pts]
    index = {p: i for i, p in enumerate(pts)}
    mid = {}

    def midpoint(i, j):
        key = (min(i, j), max(i, j))
        if key not in mid:
            p = tuple(0.5 * (np.array(pts[i]) + np.array(pts[j])))
            if p not in index:
                index[p] = len(pts)
                pts.append(p)
            mid[key] = index[p]
        return mid[key]

    new = []
    for a, b, c in tris:
        ab, bc, ca = midpoint(a, b), midpoint(b, c), midpoint(c, a)
        new += [(a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca)]
    return np.array(pts), np.array(new)


def hat_on_boundary(poly, v, x):
    """Hat function of vertex v of poly at the boundary points of x."""
    n = len(poly)
    val = np.zeros(len(x))
    on = np.zeros(len(x), dtype=bool)
    for i in range(n):
        p, q = poly[i], poly[(i + 1) % n]
        e = q - p
        t = ((x - p) @ e) / (e @ e)
        dist = np.abs((x[:, 0] - p[0]) * e[1] - (x[:, 1] - p[1]) * e[0])
        hit = (dist < 1e-10 * np.linalg.norm(e)) & (t > -1e-12) \
            & (t < 1 + 1e-12)
        if i == v:
            val[hit] = 1.0 - t[hit]
        elif (i + 1) % n == v:
            val[hit] = t[hit]
        on |= hit
    return val, on


def solve_basis(poly, x0, v, nref):
    """P1 approximation of the degree-one basis function of vertex v."""
    pts, tris = fan(poly, x0)
    for _ in range(nref):
        pts, tris = refine(pts, tris)
    g, bnd = hat_on_boundary(poly, v, pts)
    p = pts[tris]
    d = np.stack([p[:, 2] - p[:, 1], p[:, 0] - p[:, 2],
                  p[:, 1] - p[:, 0]], axis=1)
    area = 0.5 * (d[:, 0, 0] * d[:, 1, 1] - d[:, 0, 1] * d[:, 1, 0])
    stiff = np.einsum("tik,tjk->tij", d, d) / (4 * area[:, None, None])
    rows = np.repeat(tris, 3, axis=1).ravel()
    cols = np.tile(tris, (1, 3)).ravel()
    a = sp.csr_matrix((stiff.ravel(), (rows, cols)), shape=(len(pts),) * 2)
    u = g.copy()
    free = ~bnd
    rhs = -a[free][:, bnd] @ g[bnd]
    u[free] = spla.spsolve(a[free][:, free].tocsc(), rhs)
    return pts, tris, u


def gradients(pts, tris, u):
    """Constant gradient and area of u on each triangle."""
    p = pts[tris]
    e1, e2 = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
    det = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    du1, du2 = u[tris[:, 1]] - u[tris[:, 0]], u[tris[:, 2]] - u[tris[:, 0]]
    gx = (du1 * e2[:, 1] - du2 * e1[:, 1]) / det
    gy = (-du1 * e2[:, 0] + du2 * e1[:, 0]) / det
    return np.column_stack([gx, gy]), 0.5 * np.abs(det)
