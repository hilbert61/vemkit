"""Fine reconstruction of the local basis functions (Chapter 11).

The basis functions of the local virtual element space of degree ``k``
on a polygon are not known in closed form.  They are approximated here
by linear finite elements on a fan triangulation of the polygon,
refined uniformly, in order to compute their exact energies.

A basis function ``v`` of the original space ``V_k(E)`` is the solution
of

    -Lap v = q in E,   q in P_{k-2}(E),
    v = g on the boundary (polynomial of degree k on each edge),
    (1/|E|) int_E v m_a = dof_a,   |a| <= k - 2,

where ``q`` is the Lagrange multiplier of the moment conditions.  In the
enhanced space ``W_k(E)``, ``q`` lies in ``P_k(E)`` and the moments of
degree ``k - 1`` and ``k`` equal those of ``Pi^nabla_k v``.  The discrete
saddle-point problem is solved for all the basis functions at once.

This module is used only for the figures of the book; it is not part of
vemkit.  The functions ``fan`` and ``refine`` are those of
``book/ch09/fem_local.py``.
"""

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from vemkit.quadrature import gauss_lobatto

# Dunavant rule of degree 5 on the reference triangle (7 points):
# barycentric coordinates and weights (summing to 1).
_A1, _B1 = 0.059715871789770, 0.470142064105115
_A2, _B2 = 0.797426985353087, 0.101286507323456
_DUNAVANT5 = (
    np.array([[1 / 3, 1 / 3, 1 / 3],
              [_A1, _B1, _B1], [_B1, _A1, _B1], [_B1, _B1, _A1],
              [_A2, _B2, _B2], [_B2, _A2, _B2], [_B2, _B2, _A2]]),
    np.array([0.225] + [0.132394152788506] * 3
             + [0.125939180544827] * 3),
)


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


def _stiffness(pts, tris):
    """P1 stiffness matrix of the Laplacian."""
    p = pts[tris]
    d = np.stack([p[:, 2] - p[:, 1], p[:, 0] - p[:, 2],
                  p[:, 1] - p[:, 0]], axis=1)
    area = 0.5 * (d[:, 0, 0] * d[:, 1, 1] - d[:, 0, 1] * d[:, 1, 0])
    stiff = np.einsum("tik,tjk->tij", d, d) / (4 * area[:, None, None])
    rows = np.repeat(tris, 3, axis=1).ravel()
    cols = np.tile(tris, (1, 3)).ravel()
    return sp.csr_matrix((stiff.ravel(), (rows, cols)),
                         shape=(len(pts),) * 2)


def _moment_matrix(pts, tris, monomials, n_poly):
    """``M[a, j] = int_E m_a phi_j`` for the first n_poly monomials."""
    lam, w = _DUNAVANT5
    p = pts[tris]                                   # (nt, 3, 2)
    e1, e2 = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
    area = 0.5 * np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0])
    x = np.einsum("qi,tid->tqd", lam, p)            # (nt, nq, 2)
    m = monomials.values(x.reshape(-1, 2))[:, :n_poly]
    m = m.reshape(len(tris), len(w), n_poly)
    # int_T m_a phi_i = area * sum_q w_q m_a(x_q) lam_i(x_q)
    loc = np.einsum("t,q,tqa,qi->tai", area, w, m, lam)
    rows = np.repeat(np.arange(n_poly)[None, :, None], len(tris), 0)
    rows = np.broadcast_to(rows, loc.shape)
    cols = np.broadcast_to(tris[:, None, :], loc.shape)
    return sp.csr_matrix((loc.ravel(), (rows.ravel(), cols.ravel())),
                         shape=(n_poly, len(pts)))


def _boundary_trace(el, pts):
    """Matrix mapping the nodal dofs to the values at the boundary points.

    Returns the indices of the boundary points of ``pts`` and the matrix
    ``T`` of shape ``(n_boundary, n_dofs)``.
    """
    dofs = el.dofs
    poly = dofs.vertex_coords
    n, k = dofs.n_vertex, el.k
    s, _ = gauss_lobatto(k + 1)
    on = np.zeros(len(pts), dtype=bool)
    rows, vals = {}, {}
    for e in range(n):
        p, q = poly[e], poly[(e + 1) % n]
        d = q - p
        t = ((pts - p) @ d) / (d @ d)
        dist = np.abs((pts[:, 0] - p[0]) * d[1] - (pts[:, 1] - p[1]) * d[0])
        hit = (dist < 1e-10 * np.linalg.norm(d)) & (t > -1e-12) \
            & (t < 1 + 1e-12)
        idx = dofs.edge_dofs(e)
        for i in np.flatnonzero(hit):
            if i in rows:
                continue                            # a vertex, already set
            ell = np.ones(k + 1)                    # Lagrange basis at t_i
            for j in range(k + 1):
                for m in range(k + 1):
                    if m != j:
                        ell[j] *= (t[i] - s[m]) / (s[j] - s[m])
            row = np.zeros(dofs.n_dofs)
            row[idx] = ell
            rows[i], vals[i] = True, row
        on |= hit
    bnd = np.flatnonzero(on)
    return bnd, np.array([vals[i] for i in bnd])


def energy_matrix(el, nref: int, enhanced: bool = True,
                  x0=None) -> tuple[np.ndarray, dict]:
    """Exact energies of the local basis functions, by fine P1 elements.

    Parameters
    ----------
    el : vemkit.local2d.LocalElement
    nref : int
        Number of uniform refinements of the fan triangulation.
    enhanced : bool
        Enhanced space ``W_k`` (True) or original space ``V_k`` (False).
    x0 : array_like, optional
        Centre of the fan; the vertex average by default.

    Returns
    -------
    A : ndarray, shape (n_dofs, n_dofs)
        ``int_E grad phi_i . grad phi_j``.
    info : dict
        ``pts``, ``tris``, ``values`` (nodal values of the basis
        functions, shape ``(n_points, n_dofs)``) and ``moment_residual``.
    """
    dofs = el.dofs
    nd = dofs.n_dofs
    poly = dofs.vertex_coords
    x0 = poly.mean(axis=0) if x0 is None else np.asarray(x0, float)
    pts, tris = fan(poly, x0)
    for _ in range(nref):
        pts, tris = refine(pts, tris)
    a = _stiffness(pts, tris)
    bnd, trace = _boundary_trace(el, pts)
    free = np.setdiff1d(np.arange(len(pts)), bnd)

    # moment conditions: int_E v m_a = c_a(dofs) for |a| <= L
    n_low = dofs.n_interior                         # dim P_{k-2}
    c_low = np.zeros((n_low, nd))
    if n_low:
        c_low[:, dofs.interior_dofs()] = el.area * np.eye(n_low)
    if enhanced:
        n_mult = el.n_poly                          # dim P_k
        h_mon = el.H_monomials                      # int m_a m_b
        c_top = (h_mon @ el.pi_nabla_star)[n_low:]  # moments of Pi^nabla v
        c = np.vstack([c_low, c_top])
    else:
        n_mult, c = n_low, c_low
    values = np.zeros((len(pts), nd))
    values[bnd] = trace
    a_ff = a[free][:, free]
    rhs_v = -a[free][:, bnd] @ trace
    if n_mult == 0:
        values[free] = spla.splu(a_ff.tocsc()).solve(rhs_v)
        resid = 0.0
    else:
        m = _moment_matrix(pts, tris, el.monomials, n_mult)
        m_f, m_b = m[:, free], m[:, bnd]
        kkt = sp.bmat([[a_ff, -m_f.T], [m_f, None]]).tocsc()
        rhs = np.vstack([rhs_v, c - m_b @ trace])
        sol = spla.splu(kkt).solve(rhs)
        values[free] = sol[:len(free)]
        resid = float(np.abs(m @ values - c).max())
    energy = values.T @ (a @ values)
    return 0.5 * (energy + energy.T), {
        "pts": pts, "tris": tris, "values": values,
        "moment_residual": resid}
