"""Section 11.7: inf-sup constants of the stabilization-free methods.

For a space ``W(E)`` of (piecewise) polynomial vector fields that
contains ``[P_{k-1}(E)]^2``, let ``Q`` be the L2(E) projection onto
``W(E)``.  The local inf-sup constant of eq:stb-free-infsup is

    beta_E = inf_{v in V(E), grad v != 0}  ||Q grad v||_0 / |v|_1 .

``beta_E^2`` is the smallest generalized eigenvalue of the pair
``(K, A)`` on the degrees of freedom modulo the constants.  ``A`` is the
energy matrix of the local basis, ``K = B^T G^+ B``, ``G`` is the Gram
matrix of a basis ``{w_f}`` of ``W(E)``, and

    B[f, j] = int_E grad phi_j . w_f
            = - int_E phi_j div w_f + int_{dE} phi_j w_f . n ,

as in the method itself: the boundary integral uses the trace of
``phi_j`` (a polynomial of degree k on each edge, Gauss-Lobatto nodal
values), and the interior integral uses the moments of ``phi_j``, which
are degrees of freedom up to degree k - 2 and equal those of
``Pi^nabla_k phi_j`` for degrees k - 1 and k (enhanced space).  ``B`` and
``G`` are therefore exact.  Only ``A`` is approximated, by the fine
reconstruction of ``virtual_fem.py`` (enhanced space ``W_k(E)``, linear
elements on the fan triangulation from the vertex average, refined
``LEVELS`` times); ``beta_E^2`` is extrapolated as
``fine + (fine - coarse) / 3``, and its relative change between the two
levels is reported.

Spaces (Section 11.7):

- ``curl``: ``(x - x_E) P_{k-2}(E) + curl P_{k+l}(E)``
  (eq:stb-free-space-A).  ``l_count`` is the smallest ``l >= 0`` with
  ``(k + l + 1)(k + l + 2) >= 2 k N`` (eq:stb-free-count); ``l_rank``
  is the smallest ``l >= l_count`` with ``beta_E > 0`` (relative
  threshold ``RANK_TOL`` on ``beta_E^2``), which is the degree chosen by
  the rank test of Berrone, Borio and Marcon.  The constant is reported
  for ``l_rank``, ``l_rank + 1`` and ``l_rank + 2``;
- ``macro``: the fields that are in ``[P_k(T)]^2`` on each triangle
  ``T`` of the fan, have a continuous normal component across the
  interior sides, and a divergence in ``P_{k-1}(E)``
  (eq:stb-free-space-B, enhanced space).  The fan is the one of the
  reconstruction (vertex average).  Its dimension is checked against
  ``dim P_{k-1} + dim S_{k+1} - 1``, where ``S_{k+1}`` is the space of
  continuous piecewise polynomials of degree ``k + 1`` on the fan, and
  the residual of the projection of ``[P_k]^2`` onto it is reported.

Elements: regular N-gons, N = 4, ..., 12 (circumradius one); the
regular hexagon stretched by a = 1, 2, 4, 8 along x; the unit square
with the corner (1, 1) cut by a short edge of length eps = 1e-1,
1e-2, 1e-3, 1e-4.  Degrees k = 1, 2.

On the cut squares, the fan triangle over the short edge is a needle,
and its uniform refinement does not resolve the energy near that edge.
For these elements ``A`` is computed instead on two Delaunay meshes
graded towards the midpoint of the short edge, with spacing
``min(s_max, max(s_min, gamma r))`` and the parameters ``GRADED``
(the second mesh halves the three of them); the two meshes take the
place of the two refinement levels.  At eps = 1e-1 the result agrees
with the fan reconstruction to five digits.

Run from book/ch11:  python run_stabfree.py
Output: output/stabfree.txt.
"""

import platform
import time
from pathlib import Path

import meshmanager
import numpy as np
import scipy
import scipy.linalg as sl
import scipy.sparse
import scipy.sparse.linalg
from fig_stability_constants import regular
from meshmanager.build2d import build_mesh2d
from scipy.spatial import Delaunay
from virtual_fem import (
    _boundary_trace,
    _moment_matrix,
    _stiffness,
    energy_matrix,
)

import vemkit
from vemkit.local2d import LocalElement
from vemkit.quadrature import gauss_legendre, gauss_lobatto, triangle_rule

HERE = Path(__file__).parent
OUT = HERE / "output" / "stabfree.txt"
LEVELS = (7, 8)
DEGREES = (1, 2)
POLYGONS = tuple(range(4, 13))
ASPECTS = (1, 2, 4, 8)
EPSILONS = (1e-1, 1e-2, 1e-3, 1e-4)
RANK_TOL = 1e-10
# graded reconstruction of the cut squares: (s_min / eps, gamma, s_max)
GRADED = ((1 / 16, 0.05, 1 / 128), (1 / 32, 0.025, 1 / 256))
MAX_EXTRA = 12


# ---------------------------------------------------------------------------
# scaled monomials and polynomial vector fields
# ---------------------------------------------------------------------------
def exponents(deg: int):
    """Exponents (a, b) of the monomials of degree <= deg (vemkit order)."""
    return [(d - j, j) for d in range(deg + 1) for j in range(d + 1)]


def n_mon(deg: int) -> int:
    """Dimension of P_deg (zero for deg < 0)."""
    return (deg + 1) * (deg + 2) // 2 if deg >= 0 else 0


def monomials(x, center, h, deg):
    """Values of the scaled monomials at the points x, shape (n, m)."""
    s = (x - center) / h
    return np.stack([s[:, 0] ** a * s[:, 1] ** b
                     for a, b in exponents(deg)], axis=1)


def divergence(coef, deg, h):
    """Coefficients of div w (degree deg - 1) for w of degree deg."""
    pos = {e: n for n, e in enumerate(exponents(deg - 1))}
    out = np.zeros(n_mon(deg - 1))
    for n, (a, b) in enumerate(exponents(deg)):
        if a:
            out[pos[(a - 1, b)]] += a / h * coef[0, n]
        if b:
            out[pos[(a, b - 1)]] += b / h * coef[1, n]
    return out


def curl_fields(k, ell):
    """Coefficients (nf, 2, n_mon(k + l)) of the space A_l."""
    deg = k + ell
    pos = {e: n for n, e in enumerate(exponents(deg))}
    out = []
    for a, b in (exponents(k - 2) if k >= 2 else []):   # (x - x_E) m
        c = np.zeros((2, n_mon(deg)))
        c[0, pos[(a + 1, b)]] = 1.0
        c[1, pos[(a, b + 1)]] = 1.0
        out.append(c)
    for a, b in exponents(deg)[1:]:                     # curl m
        c = np.zeros((2, n_mon(deg)))
        if b:
            c[0, pos[(a, b - 1)]] = b
        if a:
            c[1, pos[(a - 1, b)]] = -a
        out.append(c)
    return np.array(out)


def macro_space(vc, center_fan, k, center, h):
    """Null-space basis of the macro space, per-triangle coefficients.

    The unknowns are the coefficients of ``[P_k]^2`` on each fan
    triangle ``i = (x0, v_i, v_{i+1})``, x components first.  Returns
    ``C`` (columns = basis fields) and the expected dimension.
    """
    n = len(vc)
    m = n_mon(k)
    nu = 2 * m * n
    rows = []
    gl, _ = gauss_legendre(k + 1)
    for i in range(n):                 # side x0 -> v_i, triangles i-1, i
        j = (i - 1) % n
        d = vc[i] - center_fan
        nrm = np.array([d[1], -d[0]]) / np.linalg.norm(d)
        vals = monomials(center_fan + np.asarray(gl)[:, None] * d,
                         center, h, k)
        for q in range(len(gl)):
            row = np.zeros(nu)
            for tri, sign in ((i, 1.0), (j, -1.0)):
                base = 2 * m * tri
                row[base:base + m] += sign * nrm[0] * vals[q]
                row[base + m:base + 2 * m] += sign * nrm[1] * vals[q]
            rows.append(row)

    def div_rows(tri):
        out = np.zeros((n_mon(k - 1), nu))
        for col in range(2 * m):
            e = np.zeros((2, m))
            e[col // m, col % m] = 1.0
            out[:, 2 * m * tri + col] = divergence(e, k, h)
        return out
    d0 = div_rows(0)
    for tri in range(1, n):
        rows.extend(div_rows(tri) - d0)
    c = sl.null_space(np.array(rows), rcond=1e-11)
    n_lag = (n + 1) + 2 * n * k + n * k * (k - 1) // 2
    return c, n_mon(k - 1) + n_lag - 1


# ---------------------------------------------------------------------------
# exact matrices B and G
# ---------------------------------------------------------------------------
class Element:
    """Geometry, trace and moment data of a polygon for degree k."""

    def __init__(self, poly, k):
        mesh = build_mesh2d(poly, [list(range(len(poly)))])
        self.el = el = LocalElement(mesh, 0, k)
        self.k = k
        self.vc = el.dofs.vertex_coords
        self.n = len(self.vc)
        self.center, self.h = el.monomials.center, el.monomials.h
        self.fan_center = self.vc.mean(axis=0)
        self.fan = np.array([[self.fan_center, self.vc[i],
                              self.vc[(i + 1) % self.n]]
                             for i in range(self.n)])
        nd = el.dofs.n_dofs
        # moments int_E phi_j m_a for |a| <= k (enhanced space)
        mom = (el.H_monomials @ el.pi_nabla_star).copy()
        mom[:n_mon(k - 2)] = 0.0
        if n_mon(k - 2):
            mom[:n_mon(k - 2), el.dofs.interior_dofs()] = \
                el.area * np.eye(n_mon(k - 2))
        self.mom = mom
        self.nd = nd

    def b_matrix(self, coefs, deg, per_triangle=False):
        """B for fields given by coefficients (nf, 2, n_mon(deg)).

        With ``per_triangle``, ``coefs`` has shape (nf, n, 2, n_mon(deg))
        and edge i uses the coefficients of fan triangle i; the
        divergence is taken from triangle 0.
        """
        k, el = self.k, self.el
        nf = len(coefs)
        b = np.zeros((nf, self.nd))
        for f in range(nf):
            c0 = coefs[f, 0] if per_triangle else coefs[f]
            dv = divergence(c0, deg, self.h)
            scale = np.abs(c0).max() / self.h
            if np.abs(dv).max() > 1e-12 * scale:
                if np.abs(dv[n_mon(k):]).max(initial=0.0) > 1e-12 * scale:
                    raise ValueError("divergence of too high a degree")
                dv = dv[:n_mon(k)]
                b[f] -= dv @ self.mom[:len(dv)]
        s_lob, _ = gauss_lobatto(k + 1)
        t, w = gauss_legendre((k + deg) // 2 + 2)
        t, w = np.asarray(t), np.asarray(w)
        lag = np.ones((len(t), k + 1))
        for j in range(k + 1):
            for m in range(k + 1):
                if m != j:
                    lag[:, j] *= (t - s_lob[m]) / (s_lob[j] - s_lob[m])
        for e in range(self.n):
            p, q = self.vc[e], self.vc[(e + 1) % self.n]
            d = q - p
            length = np.linalg.norm(d)
            nrm = np.array([d[1], -d[0]]) / length
            mv = monomials(p + t[:, None] * d, self.center, self.h, deg)
            idx = el.dofs.edge_dofs(e)
            for f in range(nf):
                c = coefs[f, e] if per_triangle else coefs[f]
                wn = mv @ (nrm[0] * c[0] + nrm[1] * c[1])
                b[f, idx] += length * (w * wn) @ lag
        return b

    def g_matrix(self, coefs, deg, per_triangle=False):
        """Gram matrix of the fields, exact on the fan triangles."""
        ref, w = triangle_rule(2 * deg)
        g = 0.0
        for i, (a, b, c) in enumerate(self.fan):
            x = a + ref[:, :1] * (b - a) + ref[:, 1:] * (c - a)
            det = abs((b - a)[0] * (c - a)[1] - (b - a)[1] * (c - a)[0])
            mv = monomials(x, self.center, self.h, deg)
            cf = coefs[:, i] if per_triangle else coefs
            val = np.einsum("qm,fcm->qfc", mv, cf)
            g = g + np.einsum("q,qfc,qgc->fg", det * w, val, val)
        return g


def beta_squared(a, g, b):
    """Smallest eigenvalue of (B^T G^+ B, A) modulo the constants."""
    lam, vec = np.linalg.eigh(a)
    z = vec[:, lam > 1e-10 * lam.max()]
    mu, u = np.linalg.eigh(g)
    keep = mu > 1e-13 * mu.max()
    half = (u[:, keep] / np.sqrt(mu[keep])).T @ b       # G^{-1/2} B
    k_mat = half.T @ half
    ev = sl.eigh(z.T @ k_mat @ z, z.T @ a @ z, eigvals_only=True)
    return float(ev.min()), float(ev.max())


# ---------------------------------------------------------------------------
# graded reconstruction (elements with a short edge)
# ---------------------------------------------------------------------------
def graded_mesh(poly, center, s_min, gamma, s_max):
    """Delaunay mesh of a convex polygon graded towards ``center``.

    The spacing is ``s(x) = min(s_max, max(s_min, gamma |x - center|))``.
    """
    poly = np.asarray(poly, float)
    n = len(poly)

    def spacing(r):
        return np.minimum(s_max, np.maximum(s_min, gamma * r))

    pts = [p for p in poly]
    for e in range(n):                          # boundary points
        p, q = poly[e], poly[(e + 1) % n]
        length = np.linalg.norm(q - p)
        t = 0.0
        while True:
            x = p + t * (q - p)
            t += spacing(np.linalg.norm(x - center)) / length
            if t >= 1.0 - 0.5 * spacing(np.linalg.norm(q - center)) / length:
                break
            pts.append(p + t * (q - p))
    normals = []
    for e in range(n):
        d = poly[(e + 1) % n] - poly[e]
        nrm = np.array([d[1], -d[0]]) / np.linalg.norm(d)
        normals.append((nrm, nrm @ poly[e]))
    r_max = np.linalg.norm(poly - center, axis=1).max()
    r = s_min
    while r < r_max:                            # rings around center
        s = spacing(r)
        m = max(8, int(np.ceil(2 * np.pi * r / s)))
        th = 2 * np.pi * (np.arange(m) + 0.5 * (len(pts) % 2)) / m
        ring = center + r * np.column_stack([np.cos(th), np.sin(th)])
        for x in ring:                          # keep away from the edges
            if all(c - nrm @ x > 0.5 * s for nrm, c in normals):
                pts.append(x)
        r += s
    pts = np.array(pts)
    tri = Delaunay(pts)
    tris = tri.simplices
    a = pts[tris]
    area = 0.5 * ((a[:, 1, 0] - a[:, 0, 0]) * (a[:, 2, 1] - a[:, 0, 1])
                  - (a[:, 1, 1] - a[:, 0, 1]) * (a[:, 2, 0] - a[:, 0, 0]))
    tris = np.where(area[:, None] > 0, tris, tris[:, [0, 2, 1]])
    keep = np.abs(area) > 1e-14 * s_min ** 2
    tris = tris[keep]
    x, y = poly[:, 0], poly[:, 1]
    poly_area = 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)
    if abs(np.abs(area[keep]).sum() - poly_area) > 1e-10 * poly_area:
        raise ValueError("the triangulation does not cover the polygon")
    if len(np.unique(tris)) != len(pts):
        raise ValueError("some points are not in the triangulation")
    return pts, tris


def energy_on_mesh(el, pts, tris):
    """Energy matrix of the enhanced basis on a given fine mesh.

    Same saddle-point problem as ``virtual_fem.energy_matrix``.
    """
    dofs = el.dofs
    nd = dofs.n_dofs
    a = _stiffness(pts, tris)
    bnd, trace = _boundary_trace(el, pts)
    free = np.setdiff1d(np.arange(len(pts)), bnd)
    n_low = dofs.n_interior
    c_low = np.zeros((n_low, nd))
    if n_low:
        c_low[:, dofs.interior_dofs()] = el.area * np.eye(n_low)
    c_top = (el.H_monomials @ el.pi_nabla_star)[n_low:]
    c = np.vstack([c_low, c_top])
    values = np.zeros((len(pts), nd))
    values[bnd] = trace
    m = _moment_matrix(pts, tris, el.monomials, el.n_poly)
    m_f, m_b = m[:, free], m[:, bnd]
    a_ff = a[free][:, free]
    kkt = scipy.sparse.bmat([[a_ff, -m_f.T], [m_f, None]]).tocsc()
    rhs = np.vstack([-a[free][:, bnd] @ trace, c - m_b @ trace])
    sol = scipy.sparse.linalg.splu(kkt).solve(rhs)
    values[free] = sol[:len(free)]
    energy = values.T @ (a @ values)
    return 0.5 * (energy + energy.T), len(pts)


# ---------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------
def ell_count(k, n):
    """Smallest l >= 0 with (k + l + 1)(k + l + 2) >= 2 k N."""
    ell = 0
    while (k + ell + 1) * (k + ell + 2) < 2 * k * n:
        ell += 1
    return ell


def cut_square(eps):
    """Return the unit square with the corner (1, 1) cut by a short edge."""
    d = eps / np.sqrt(2.0)
    return np.array([[0, 0], [1, 0], [1, 1 - d], [1 - d, 1], [0, 1.0]])


def element_values(poly, k, graded=None):
    """beta^2 (min, max) at each level for every space; checks.

    With ``graded = (center, eps)``, the energy matrix is computed on the
    graded meshes ``GRADED`` instead of the refined fan.
    """
    ob = Element(poly, k)
    res = {"n": ob.n}
    if graded is None:
        amat = {lev: energy_matrix(ob.el, lev, enhanced=True)[0]
                for lev in LEVELS}
    else:
        center, eps = graded
        amat, res["points"] = {}, []
        for lev, (smin, gam, smax) in zip(LEVELS, GRADED, strict=True):
            pts, tris = graded_mesh(ob.vc, center, smin * eps, gam, smax)
            amat[lev], npts = energy_on_mesh(ob.el, pts, tris)
            res["points"].append(npts)
    # divergence-free family
    l0 = ell_count(k, ob.n)
    res["l_count"] = l0
    ell, l_rank, found = l0, None, []
    while len(found) < 3 and ell <= l0 + MAX_EXTRA:
        cf = curl_fields(k, ell)
        g = ob.g_matrix(cf, k + ell)
        b = ob.b_matrix(cf, k + ell)
        vals = {lev: beta_squared(amat[lev], g, b) for lev in LEVELS}
        if l_rank is None and vals[LEVELS[1]][0] > RANK_TOL:
            l_rank = ell
        if l_rank is not None:
            found.append(ell)
            for lev in LEVELS:
                res["curl", ell, lev] = vals[lev]
        ell += 1
    res["l_rank"], res["curl_l"] = l_rank, found
    # macro family
    c, expected = macro_space(ob.vc, ob.fan_center, k, ob.center, ob.h)
    m = n_mon(k)
    cf = c.T.reshape(c.shape[1], ob.n, 2, m)
    g = ob.g_matrix(cf, k, per_triangle=True)
    b = ob.b_matrix(cf, k, per_triangle=True)
    for lev in LEVELS:
        res["macro", lev] = beta_squared(amat[lev], g, b)
    full = np.zeros((2 * m * ob.n, 2 * m))
    for t in range(ob.n):
        full[2 * m * t:2 * m * (t + 1)] = np.eye(2 * m)
    res["macro_dim"], res["macro_expected"] = c.shape[1], expected
    res["macro_poly_resid"] = float(np.abs(full - c @ (c.T @ full)).max())
    return res


def summarize(res, key):
    """Extrapolated beta, relative change of beta^2, max ratio."""
    lo, hi = res[key + (LEVELS[0],)], res[key + (LEVELS[1],)]
    ext = hi[0] + (hi[0] - lo[0]) / 3.0
    change = abs(hi[0] - lo[0]) / abs(hi[0])
    return np.sqrt(max(ext, 0.0)), change, max(lo[1], hi[1])


def header() -> str:
    """Return the comment line with versions and date."""
    return (f"# python {platform.python_version()}, numpy {np.__version__},"
            f" scipy {scipy.__version__}, vemkit {vemkit.__version__}, "
            f"meshmanager {meshmanager.__version__}, "
            f"{time.strftime('%Y-%m-%d %H:%M')}")


def main():
    """Compute all the constants and write output/stabfree.txt."""
    cases = [("polygon", f"N={n}", regular(n)) for n in POLYGONS]
    cases += [("hexagon", f"a={a}", regular(6, a)) for a in ASPECTS]
    cases += [("cut", f"eps={e:.0e}", cut_square(e)) for e in EPSILONS]
    graded = {f"eps={e:.0e}": (np.array([1 - e / np.sqrt(8)] * 2), e)
              for e in EPSILONS}
    lines = [header(),
             "Inf-sup constants beta_E of Section 11.7, enhanced space",
             f"A: refinements {LEVELS[0]} and {LEVELS[1]} of the fan from"
             " the vertex average; B and G exact (Green's formula on the"
             " dofs); beta = sqrt(extrapolated beta^2), extrapolation"
             " fine + (fine - coarse)/3",
             "columns: family  case  k  space  beta  rel.change(beta^2)"
             "  largest ratio ||Q grad v||^2/|v|^2 (must be <= 1)",
             f"l_count: degree count eq:stb-free-count; l_rank: first l"
             f" with beta^2 > {RANK_TOL:.0e}", ""]
    checks = []
    for fam, label, poly in cases:
        for k in DEGREES:
            t0 = time.time()
            res = element_values(poly, k, graded.get(label)
                                 if fam == "cut" else None)
            extra = (f" graded mesh, {res['points'][0]} and "
                     f"{res['points'][1]} points" if "points" in res else "")
            lines.append(f"{fam:8s} {label:9s} k={k} l_count={res['l_count']}"
                         f" l_rank={res['l_rank']}{extra}")
            for ell in res["curl_l"]:
                b, ch, mx = summarize(res, ("curl", ell))
                lines.append(f"{fam:8s} {label:9s} k={k} curl l={ell:<2d}"
                             f"  {b:.4e}  {ch:.1e}  {mx:.6f}")
            b, ch, mx = summarize(res, ("macro",))
            lines.append(f"{fam:8s} {label:9s} k={k} macro      "
                         f"  {b:.4e}  {ch:.1e}  {mx:.6f}")
            checks.append(f"{fam} {label} k={k}: macro dim "
                          f"{res['macro_dim']} (expected "
                          f"{res['macro_expected']}), [P_k]^2 residual "
                          f"{res['macro_poly_resid']:.1e}")
            print("\n".join(lines[-(len(res['curl_l']) + 2):]),
                  f"({time.time() - t0:.0f} s)", flush=True)
    lines += ["", "checks of the macro space:"] + checks
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text("\n".join(lines) + "\n")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
