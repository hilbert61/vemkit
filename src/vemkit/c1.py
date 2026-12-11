"""C^1 virtual elements for the clamped plate in two dimensions.

Book, Chapter 18, Sections 18.2 and 18.4. Problem: ``Delta^2 u = f`` in
a polygon, with ``u`` and ``grad u`` prescribed on the boundary (clamped
plate; homogeneous for the tests of the book, nonhomogeneous for the
patch test).

Spaces (``r`` is the degree of the traces):

- ``r = 2``: the element of minimal degree (``eq:reg-minimal``),
  enhanced: degrees of freedom (C1) only, cubic traces, linear normal
  derivatives, moments against ``P_2`` equal to those of the Hessian
  projection; it reproduces ``P_2``;
- ``r >= 3``: the family (``eq:reg-space``) in its enhanced form
  (``eq:reg-enhanced``), degrees of freedom (C1)-(C4); it reproduces
  ``P_r``.

Local degrees of freedom, in this order:

- (C1) for each vertex ``V`` (local order): ``v(V)``,
  ``h_V dv/dx(V)``, ``h_V dv/dy(V)``, where ``h_V`` is the average
  diameter of the elements that share ``V`` (``vertex_lengths``);
- for each edge (local order), in the *global* orientation of the edge
  (tangent ``tau`` from its first to its second vertex, normal
  ``nu = (tau_y, -tau_x)``, parameter ``xi`` in ``[-1, 1]``):
  (C2) ``(1/|E|) int_E v xi^j``, ``j = 0 .. r-4``; then
  (C3) ``int_E d_nu v xi^j``, ``j = 0 .. r-3``;
- (C4) ``(1/|P|) int_P v m_a``, ``|a| <= r-4``, scaled monomials of the
  element.

The edge functionals are the global ones, so that the assembly needs no
sign; the book's (C3) uses the outward normal, which differs from
``nu`` by a sign per element and edge.

Local construction: the trace (degree ``max(r, 3)``) and the normal
derivative (degree ``max(r-1, 1)``) on each edge are reconstructed from
the degrees of freedom; Green's formula

    a(v, q) = int_P v Delta^2 q
              + sum_E int_E ( grad v . (D^2 q n) - v d_n Delta q )

gives the Hessian projection, with the kernel ``P_1`` fixed by the
vertex averages of ``v`` and ``grad v`` (``eq:reg-projection``). The
tangential part of ``grad v`` is the derivative of the trace, so that
no corner term appears. The ``L^2`` projection onto ``P_l``, ``l = r-2``
(``l = 2`` for ``r = 2``), uses (C4) and the moments of the Hessian
projection (enhancement). Local form: ``eq:reg-discrete-form`` with the
dofi stabilization ``h_P^{-2} (I - D Pi)^T (I - D Pi)``; load
``int_P f Pi^0_l v`` (Lemma ``lem:reg-load``). The option
``stab="diagonal"`` replaces the identity by the "D-recipe"
``diag(max(h_P^{-2}, K_ii))``, ``K`` the consistency matrix, as
``"diagonal"`` in ``vemkit.stabilization``.
"""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass, field
from functools import cached_property

import numpy as np
import scipy.sparse.linalg as spla

from .assembly import assemble_global
from .polynomials import ScaledMonomials, n_poly
from .quadrature import region_rule

STABILIZATIONS = ("dofi", "diagonal")

__all__ = [
    "STABILIZATIONS",
    "C1Dofs",
    "C1Element",
    "C1ErrorRecord",
    "C1Solution",
    "PlateProblem",
    "PolynomialPlate",
    "SineSquared",
    "compute_c1_errors",
    "interpolate",
    "solve_plate",
    "vertex_lengths",
    "write_c1_csv",
]


def _check_r(r: int) -> int:
    r = int(r)
    if r < 2:
        raise ValueError(f"r must be >= 2, got {r}")
    return r


def vertex_lengths(mesh) -> np.ndarray:
    """Average diameter ``h_V`` of the elements that share each vertex."""
    out = np.empty(mesh.n_vertex())
    for v in range(mesh.n_vertex()):
        regions = mesh.get_vrtx_regn(v)
        out[v] = np.mean([mesh.h_regn(int(r)) for r in regions])
    return out


def _edge_counts(r: int) -> tuple[int, int]:
    """Numbers of moments (C2) and (C3) on an edge."""
    return (max(r - 3, 0), max(r - 2, 0)) if r >= 3 else (0, 0)


def _cell_count(r: int) -> int:
    return n_poly(r - 4) if r >= 4 else 0


# ----------------------------------------------------------------------
# exact solutions
# ----------------------------------------------------------------------
class SineSquared:
    """``u = sin^2(pi x) sin^2(pi y)``, clamped on the unit square."""

    @staticmethod
    def _s(t):
        p = np.pi
        return (np.sin(p * t) ** 2, p * np.sin(2 * p * t),
                2 * p ** 2 * np.cos(2 * p * t),
                -4 * p ** 3 * np.sin(2 * p * t),
                -8 * p ** 4 * np.cos(2 * p * t))

    def u(self, x):
        """Values."""
        x = np.atleast_2d(x)
        return self._s(x[:, 0])[0] * self._s(x[:, 1])[0]

    def grad(self, x):
        """Gradients, shape ``(n, 2)``."""
        x = np.atleast_2d(x)
        a, b = self._s(x[:, 0]), self._s(x[:, 1])
        return np.column_stack((a[1] * b[0], a[0] * b[1]))

    def hess(self, x):
        """Hessians, shape ``(n, 2, 2)``."""
        x = np.atleast_2d(x)
        a, b = self._s(x[:, 0]), self._s(x[:, 1])
        h = np.empty((len(x), 2, 2))
        h[:, 0, 0] = a[2] * b[0]
        h[:, 1, 1] = a[0] * b[2]
        h[:, 0, 1] = h[:, 1, 0] = a[1] * b[1]
        return h

    def f(self, x):
        """``Delta^2 u``."""
        x = np.atleast_2d(x)
        a, b = self._s(x[:, 0]), self._s(x[:, 1])
        return a[4] * b[0] + 2 * a[2] * b[2] + a[0] * b[4]


class PolynomialPlate:
    """Random polynomial of a given degree (patch test).

    Scaled monomials centred at ``(0.5, 0.5)`` with ``h = 1``, standard
    normal coefficients from ``numpy.random.default_rng(seed)``.
    """

    def __init__(self, degree: int, seed: int = 0) -> None:
        self.degree = int(degree)
        self.basis = ScaledMonomials((0.5, 0.5), 1.0, self.degree)
        self.coeffs = np.random.default_rng(seed).normal(
            size=self.basis.n_poly)
        lap = self.basis.laplacian_matrix()
        if self.degree >= 4:
            self._bilap = self.basis.laplacian_matrix(self.degree - 2) \
                @ lap @ self.coeffs
            self._low = ScaledMonomials((0.5, 0.5), 1.0, self.degree - 4)
        else:
            self._bilap = None

    def u(self, x):
        """Values."""
        return self.basis.values(np.atleast_2d(x)) @ self.coeffs

    def grad(self, x):
        """Gradients."""
        return np.einsum("npd,p->nd", self.basis.gradients(
            np.atleast_2d(x)), self.coeffs)

    def hess(self, x):
        """Hessians."""
        return np.einsum("npij,p->nij", self.basis.hessians(
            np.atleast_2d(x)), self.coeffs)

    def f(self, x):
        """``Delta^2 u``."""
        x = np.atleast_2d(x)
        if self._bilap is None:
            return np.zeros(len(x))
        return self._low.values(x) @ self._bilap


@dataclass
class PlateProblem:
    """Clamped plate ``Delta^2 u = f`` with the data of ``exact``.

    ``exact`` provides ``u``, ``grad``, ``hess`` and ``f``; the boundary
    degrees of freedom are those of ``exact`` (zero for ``SineSquared``
    on the unit square).
    """

    exact: object

    def f(self, x):
        """Source term."""
        return self.exact.f(x)


# ----------------------------------------------------------------------
# local element
# ----------------------------------------------------------------------
class C1Element:
    """Local C^1 element of degree ``r`` on one region.

    Parameters
    ----------
    mesh : meshmanager.Mesh2D
    region : int
    r : int
        ``r = 2`` (element of minimal degree) or ``r >= 3``.
    hv : ndarray, optional
        ``vertex_lengths(mesh)``; computed if omitted.

    Attributes
    ----------
    m : int
        Degree of the reproduced polynomials (``2`` or ``r``).
    ell : int
        Degree of the ``L^2`` projection of the load.
    n_dofs : int
        ``(2r - 2) N + dim P_{r-4}`` (``3 N`` for ``r = 2``).
    basis : ScaledMonomials
        Scaled monomials of degree ``m`` of the element.
    """

    def __init__(self, mesh, region: int, r: int, hv=None) -> None:
        self.mesh = mesh
        self.region = int(region)
        self.r = _check_r(r)
        self.m = 2 if self.r == 2 else self.r
        self.ell = 2 if self.r == 2 else self.r - 2
        self.hv_all = vertex_lengths(mesh) if hv is None else hv
        self.vertices = np.asarray(mesh.get_regn_vrtx(self.region))
        self.faces = np.asarray(mesh.get_regn_face(self.region))
        self.coords = mesh.coords[self.vertices]
        self.hv = self.hv_all[self.vertices]
        self.area = mesh.get_regn_measure(self.region)
        self.h = mesh.h_regn(self.region)
        self.basis = ScaledMonomials.from_region(mesh, self.region, self.m)
        self.n_vertex = len(self.vertices)
        self.n_c2, self.n_c3 = _edge_counts(self.r)
        self.n_edge = self.n_c2 + self.n_c3
        self.n_cell = _cell_count(self.r)
        self.n_dofs = 3 * self.n_vertex + self.n_vertex * self.n_edge \
            + self.n_cell
        self.n_poly = self.basis.n_poly

    # ------------------------------------------------------------------
    # layout
    # ------------------------------------------------------------------
    def vertex_dofs(self, i: int) -> np.ndarray:
        """Local indices of (C1) at local vertex ``i``."""
        return 3 * i + np.arange(3)

    def edge_dofs(self, e: int) -> np.ndarray:
        """Local indices of (C2) and (C3) on local edge ``e``."""
        start = 3 * self.n_vertex + e * self.n_edge
        return start + np.arange(self.n_edge)

    def cell_dofs(self) -> np.ndarray:
        """Local indices of (C4)."""
        return np.arange(self.n_dofs - self.n_cell, self.n_dofs)

    def edge_geometry(self, e: int):
        """Global orientation of local edge ``e``.

        Returns ``(ia, ib, a, b, length, tau, nu, sign)``: local indices
        and coordinates of the first and second vertex of the global
        edge, its length, tangent, normal ``nu = (tau_y, -tau_x)`` and
        the sign of ``nu`` with respect to the outward normal.
        """
        fv = np.asarray(self.mesh.get_face_vrtx(int(self.faces[e])))
        loc = {int(g): i for i, g in enumerate(self.vertices)}
        ia, ib = loc[int(fv[0])], loc[int(fv[1])]
        a, b = self.coords[ia], self.coords[ib]
        length = float(np.linalg.norm(b - a))
        tau = (b - a) / length
        nu = np.array([tau[1], -tau[0]])
        sign = 1.0 if self.mesh.ok_regn_face(self.region, e) else -1.0
        return ia, ib, a, b, length, tau, nu, sign

    # ------------------------------------------------------------------
    # edge reconstruction
    # ------------------------------------------------------------------
    @cached_property
    def edge_maps(self) -> list:
        """Trace and normal-derivative maps of each edge.

        For edge ``e``, ``(T, Nn)``: ``T @ dofs`` gives the coefficients
        in ``xi^j`` (``j = 0 .. max(r, 3)``) of the trace, and
        ``Nn @ dofs`` those (``j = 0 .. max(r - 1, 1)``) of the normal
        derivative ``d_nu v``.
        """
        pt, pn = max(self.r, 3), max(self.r - 1, 1)
        xg, wg = np.polynomial.legendre.leggauss(self.r + 3)
        maps = []
        for e in range(self.n_vertex):
            ia, ib, _, _, length, tau, nu, _ = self.edge_geometry(e)
            ed = self.edge_dofs(e)
            # trace
            a = np.zeros((pt + 1, pt + 1))
            s = np.zeros((pt + 1, self.n_dofs))
            j = np.arange(pt + 1)
            a[0], a[1] = (-1.0) ** j, 1.0
            a[2] = j * (-1.0) ** np.maximum(j - 1, 0)
            a[3] = j.astype(float)
            s[0, 3 * ia] = 1.0
            s[1, 3 * ib] = 1.0
            s[2, 3 * ia + 1:3 * ia + 3] = 0.5 * length * tau / self.hv[ia]
            s[3, 3 * ib + 1:3 * ib + 3] = 0.5 * length * tau / self.hv[ib]
            for q in range(self.n_c2):
                a[4 + q] = 0.5 * (wg * xg ** q) @ (xg[:, None] ** j)
                s[4 + q, ed[q]] = 1.0
            t_map = np.linalg.solve(a, s)
            # normal derivative
            jn = np.arange(pn + 1)
            an = np.zeros((pn + 1, pn + 1))
            sn = np.zeros((pn + 1, self.n_dofs))
            an[0], an[1] = (-1.0) ** jn, 1.0
            sn[0, 3 * ia + 1:3 * ia + 3] = nu / self.hv[ia]
            sn[1, 3 * ib + 1:3 * ib + 3] = nu / self.hv[ib]
            for q in range(self.n_c3):
                an[2 + q] = 0.5 * length * (wg * xg ** q) @ (xg[:, None] ** jn)
                sn[2 + q, ed[self.n_c2 + q]] = 1.0
            maps.append((t_map, np.linalg.solve(an, sn)))
        return maps

    # ------------------------------------------------------------------
    # functionals
    # ------------------------------------------------------------------
    def dof_values_of(self, fval, fgrad) -> np.ndarray:
        """Degrees of freedom of one or more functions.

        ``fval(x)`` returns ``(n,)`` or ``(n, c)``, ``fgrad(x)``
        ``(n, 2)`` or ``(n, c, 2)``. Returns ``(n_dofs,)`` or
        ``(n_dofs, c)``.
        """
        def val(x):
            v = np.asarray(fval(x), dtype=float)
            return v[:, None] if v.ndim == 1 else v

        def grd(x):
            g = np.asarray(fgrad(x), dtype=float)
            return g[:, None, :] if g.ndim == 2 else g

        vv, gv = val(self.coords), grd(self.coords)
        out = np.zeros((self.n_dofs, vv.shape[1]))
        for i in range(self.n_vertex):
            d = self.vertex_dofs(i)
            out[d[0]] = vv[i]
            out[d[1:]] = self.hv[i] * gv[i].T
        xg, wg = np.polynomial.legendre.leggauss(self.r + 3)
        for e in range(self.n_vertex):
            if not self.n_edge:
                break
            _, _, a, b, length, _, nu, _ = self.edge_geometry(e)
            pts = 0.5 * (a + b) + 0.5 * xg[:, None] * (b - a)
            ve, ge = val(pts), grd(pts)
            dn = ge @ nu
            ed = self.edge_dofs(e)
            for q in range(self.n_c2):
                out[ed[q]] = 0.5 * (wg * xg ** q) @ ve
            for q in range(self.n_c3):
                out[ed[self.n_c2 + q]] = 0.5 * length * (wg * xg ** q) @ dn
        if self.n_cell:
            x, w = region_rule(self.mesh, self.region, 2 * self.r + 4)
            mm = self.basis.values(x)[:, :self.n_cell]
            out[self.cell_dofs()] = (mm * w[:, None]).T @ val(x) / self.area
        return out[:, 0] if out.shape[1] == 1 else out

    def dof_values(self, exact) -> np.ndarray:
        """Degrees of freedom of ``exact`` (``u`` and ``grad``)."""
        return self.dof_values_of(exact.u, exact.grad)

    @cached_property
    def D(self) -> np.ndarray:  # noqa: N802
        """Degrees of freedom of the scaled monomials, ``n_dofs x npoly``."""
        return self.dof_values_of(self.basis.values, self.basis.gradients)

    # ------------------------------------------------------------------
    # projections
    # ------------------------------------------------------------------
    @cached_property
    def H(self) -> np.ndarray:  # noqa: N802
        """``int_P m_a m_b``, ``|a|, |b| <= m``."""
        x, w = region_rule(self.mesh, self.region, 2 * self.m)
        v = self.basis.values(x)
        return (v * w[:, None]).T @ v

    @cached_property
    def G(self) -> np.ndarray:  # noqa: N802
        """``int_P D^2 m_a : D^2 m_b``."""
        x, w = region_rule(self.mesh, self.region,
                           max(2 * (self.m - 2), 1))
        hs = self.basis.hessians(x).reshape(len(x), self.n_poly, 4)
        return np.einsum("q,qai,qbi->ab", w, hs, hs)

    @cached_property
    def B(self) -> np.ndarray:  # noqa: N802
        """``a(phi_i, m_a)`` by Green's formula, ``npoly x n_dofs``."""
        m = self.m
        b = np.zeros((self.n_poly, self.n_dofs))
        # interior term int v Delta^2 q, with (C4)
        if m >= 4:
            bil = self.basis.laplacian_matrix(m - 2) \
                @ self.basis.laplacian_matrix(m)
            b[:, self.cell_dofs()] += self.area * bil.T[:, :self.n_cell]
        lap = self.basis.laplacian_matrix(m)
        low = ScaledMonomials(self.basis.center, self.basis.h, max(m - 2, 0))
        xg, wg = np.polynomial.legendre.leggauss(self.r + 3)
        pt, pn = max(self.r, 3), max(self.r - 1, 1)
        for e in range(self.n_vertex):
            _, _, a, bb, length, tau, nu, sign = self.edge_geometry(e)
            t_map, n_map = self.edge_maps[e]
            pts = 0.5 * (a + bb) + 0.5 * xg[:, None] * (bb - a)
            ds = 0.5 * length * wg
            vt = (xg[:, None] ** np.arange(pt + 1)) @ t_map
            jt = np.arange(pt + 1)
            dvt = (jt * xg[:, None] ** np.maximum(jt - 1, 0)) @ t_map \
                * (2.0 / length)
            dvn = (xg[:, None] ** np.arange(pn + 1)) @ n_map
            hs = self.basis.hessians(pts)                # (g, p, 2, 2)
            hnn = np.einsum("i,gpij,j->gp", nu, hs, nu)
            htn = np.einsum("i,gpij,j->gp", tau, hs, nu)
            if m >= 3:
                glap = np.einsum("gld,lp->gpd", low.gradients(pts), lap)
                dlap = glap @ nu
            else:
                dlap = np.zeros_like(hnn)
            b += sign * (np.einsum("g,gp,gi->pi", ds, hnn, dvn)
                         + np.einsum("g,gp,gi->pi", ds, htn, dvt)
                         - np.einsum("g,gp,gi->pi", ds, dlap, vt))
        return b

    @cached_property
    def pi_star(self) -> np.ndarray:
        """Hessian projection in the monomial basis, ``npoly x n_dofs``."""
        g, b = self.G.copy(), self.B.copy()
        c = self.basis.values(self.coords)              # (N, p)
        dc = self.basis.gradients(self.coords)          # (N, p, 2)
        g[0] = c.mean(axis=0)
        g[1] = dc[:, :, 0].mean(axis=0)
        g[2] = dc[:, :, 1].mean(axis=0)
        b[:3] = 0.0
        n = self.n_vertex
        for i in range(n):
            d = self.vertex_dofs(i)
            b[0, d[0]] = 1.0 / n
            b[1, d[1]] = 1.0 / (n * self.hv[i])
            b[2, d[2]] = 1.0 / (n * self.hv[i])
        return np.linalg.solve(g, b)

    @cached_property
    def pi(self) -> np.ndarray:
        """Hessian projection in the basis of the degrees of freedom."""
        return self.D @ self.pi_star

    @cached_property
    def pi_zero_star(self) -> np.ndarray:
        """``L^2`` projection onto ``P_ell``, ``n_poly(ell) x n_dofs``."""
        nl = n_poly(self.ell)
        mom = self.H[:nl] @ self.pi_star             # int m_a (Pi^D v)
        if self.n_cell:
            mom[:self.n_cell] = 0.0
            mom[:self.n_cell, self.cell_dofs()] = self.area * np.eye(
                self.n_cell)
        return np.linalg.solve(self.H[:nl, :nl], mom)

    # ------------------------------------------------------------------
    # forms
    # ------------------------------------------------------------------
    def consistency(self) -> np.ndarray:
        """``a(Pi^D phi_i, Pi^D phi_j)``."""
        return self.pi_star.T @ self.G @ self.pi_star

    def stabilization(self, stab: str = "dofi") -> np.ndarray:
        """Stabilization ``(I - Pi)^T S0 (I - Pi)``.

        ``stab="dofi"``: ``S0 = h_P^{-2} I`` (``eq:reg-stabilization``);
        ``stab="diagonal"``: ``S0 = diag(max(h_P^{-2}, K_ii))``, ``K``
        the consistency matrix.
        """
        q = np.eye(self.n_dofs) - self.pi
        if stab == "dofi":
            return (q.T @ q) / self.h ** 2
        if stab == "diagonal":
            d = np.maximum(np.diag(self.consistency()), 1.0 / self.h ** 2)
            return q.T @ (d[:, None] * q)
        raise ValueError(f"stab must be one of {STABILIZATIONS}")

    def stiffness(self, tau: float = 1.0, stab: str = "dofi"
                  ) -> np.ndarray:
        """Local stiffness matrix."""
        return self.consistency() + tau * self.stabilization(stab)

    def load(self, f, quad_degree: int | None = None) -> np.ndarray:
        """``int_P f Pi^0_ell phi_i`` (rule of degree ``2 r + 4``)."""
        deg = 2 * self.r + 4 if quad_degree is None else int(quad_degree)
        x, w = region_rule(self.mesh, self.region, deg)
        nl = n_poly(self.ell)
        mom = (w * np.asarray(f(x), dtype=float)) \
            @ self.basis.values(x)[:, :nl]
        return self.pi_zero_star.T @ mom


# ----------------------------------------------------------------------
# global numbering
# ----------------------------------------------------------------------
class C1Dofs:
    """Global numbering: vertices, edges, cells.

    ``3 nV`` unknowns at the vertices, then ``2r - 5`` per edge
    ((C2) then (C3), none for ``r = 2``), then ``dim P_{r-4}`` per cell.
    """

    def __init__(self, mesh, r: int) -> None:
        self.mesh = mesh
        self.r = _check_r(r)
        self.hv = vertex_lengths(mesh)
        n_c2, n_c3 = _edge_counts(self.r)
        self.n_edge = n_c2 + n_c3
        self.n_cell = _cell_count(self.r)
        self.n_vertex = mesh.n_vertex()
        self.n_face = mesh.n_face()
        self.n_region = mesh.n_region()
        self.edge_start = 3 * self.n_vertex
        self.cell_start = self.edge_start + self.n_edge * self.n_face
        self.n_dofs = self.cell_start + self.n_cell * self.n_region

    def local_to_global(self, region: int) -> np.ndarray:
        """Global indices of the local degrees of freedom."""
        v = np.asarray(self.mesh.get_regn_vrtx(int(region)))
        f = np.asarray(self.mesh.get_regn_face(int(region)))
        parts = [(3 * v[:, None] + np.arange(3)).ravel()]
        if self.n_edge:
            parts.append((self.edge_start + self.n_edge * f[:, None]
                          + np.arange(self.n_edge)).ravel())
        if self.n_cell:
            parts.append(self.cell_start + self.n_cell * int(region)
                         + np.arange(self.n_cell))
        return np.concatenate(parts)

    def boundary_dofs(self) -> np.ndarray:
        """All the unknowns of the boundary vertices and edges."""
        out = [3 * v + np.arange(3) for v in range(self.n_vertex)
               if self.mesh.is_boundary_vrtx(v)]
        if self.n_edge:
            out += [self.edge_start + self.n_edge * f
                    + np.arange(self.n_edge) for f in range(self.n_face)
                    if self.mesh.is_boundary_face(f)]
        return np.unique(np.concatenate(out)).astype(np.int64)

    def element(self, region: int) -> C1Element:
        """Local element of a region."""
        return C1Element(self.mesh, region, self.r, self.hv)


def interpolate(mesh, r: int, exact, gdofs: C1Dofs | None = None
                ) -> np.ndarray:
    """Global degrees of freedom of ``exact`` (``u`` and ``grad``)."""
    gdofs = C1Dofs(mesh, r) if gdofs is None else gdofs
    out = np.zeros(gdofs.n_dofs)
    for reg in range(mesh.n_region()):
        out[gdofs.local_to_global(reg)] = \
            gdofs.element(reg).dof_values(exact)
    return out


# ----------------------------------------------------------------------
# solver
# ----------------------------------------------------------------------
@dataclass
class C1Solution:
    """Discrete solution of the clamped plate."""

    mesh: object
    r: int
    gdofs: C1Dofs
    u: np.ndarray
    info: dict = field(default_factory=dict)

    @property
    def n_dofs(self) -> int:
        """Number of global unknowns."""
        return self.gdofs.n_dofs

    def element(self, region: int) -> C1Element:
        """Local element of a region."""
        return self.gdofs.element(region)

    def local_dofs(self, region: int) -> np.ndarray:
        """Local degrees of freedom of the solution."""
        return self.u[self.gdofs.local_to_global(region)]

    def vertex_values(self) -> np.ndarray:
        """Values at the vertices."""
        return self.u[0:3 * self.gdofs.n_vertex:3]


def solve_plate(mesh, r: int, problem: PlateProblem, *, tau: float = 1.0,
                stab: str = "dofi", quad_degree: int | None = None
                ) -> C1Solution:
    """Solve the clamped plate with the C^1 VEM of degree ``r``.

    The boundary unknowns are those of ``problem.exact``; the reduced
    system is solved by a sparse direct method. ``stab`` and ``tau`` as
    in ``C1Element.stiffness``. ``info`` holds ``stab``, ``tau``,
    ``n_unknowns`` (free unknowns), ``nnz`` and ``residual``.
    """
    gdofs = C1Dofs(mesh, r)
    systems = []
    for reg in range(mesh.n_region()):
        el = gdofs.element(reg)
        systems.append((gdofs.local_to_global(reg), el.stiffness(tau, stab),
                        el.load(problem.f, quad_degree)))
    k, f = assemble_global(systems, gdofs.n_dofs)
    k = k.tocsr()
    bd = gdofs.boundary_dofs()
    free = np.setdiff1d(np.arange(gdofs.n_dofs), bd)
    u = np.zeros(gdofs.n_dofs)
    u[bd] = interpolate(mesh, r, problem.exact, gdofs)[bd]
    rhs = f[free] - k[free][:, bd] @ u[bd]
    kff = k[free][:, free].tocsc()
    u[free] = spla.spsolve(kff, rhs)
    info = dict(stab=stab, tau=tau, n_unknowns=len(free),
                nnz=int(kff.nnz),
                residual=float(np.linalg.norm(kff @ u[free] - rhs)
                               / max(np.linalg.norm(rhs), 1e-300)))
    return C1Solution(mesh, gdofs.r, gdofs, u, info)


# ----------------------------------------------------------------------
# errors
# ----------------------------------------------------------------------
@dataclass
class C1ErrorRecord:
    """Relative errors of ``Pi^D u_h``."""

    r: int
    n_region: int
    n_dofs: int
    h_max: float
    h2_rel: float
    h1_rel: float
    l2_rel: float
    vertex_rel: float

    def as_dict(self) -> dict:
        """Fields as a dictionary."""
        return asdict(self)


def compute_c1_errors(sol: C1Solution, exact,
                      quad_degree: int | None = None) -> C1ErrorRecord:
    """Relative errors of the Hessian projection of the solution.

    ``|u - Pi^D u_h|_{2,h}``, ``|u - Pi^D u_h|_{1,h}`` and
    ``||u - Pi^D u_h||_0``, each divided by the norm of ``u``, and the
    largest error at the vertices divided by ``max |u(V)|``.
    """
    mesh = sol.mesh
    deg = 2 * sol.r + 4 if quad_degree is None else int(quad_degree)
    e = np.zeros(3)
    n = np.zeros(3)
    for reg in range(mesh.n_region()):
        el = sol.element(reg)
        c = el.pi_star @ sol.local_dofs(reg)
        x, w = region_rule(mesh, reg, deg)
        bs = el.basis
        du = exact.u(x) - bs.values(x) @ c
        dg = exact.grad(x) - np.einsum("npd,p->nd", bs.gradients(x), c)
        dh = exact.hess(x) - np.einsum("npij,p->nij", bs.hessians(x), c)
        e += [w @ (dh ** 2).sum(axis=(1, 2)), w @ (dg ** 2).sum(axis=1),
              w @ du ** 2]
        n += [w @ (exact.hess(x) ** 2).sum(axis=(1, 2)),
              w @ (exact.grad(x) ** 2).sum(axis=1), w @ exact.u(x) ** 2]
    uv = exact.u(mesh.coords[:mesh.n_vertex()])
    vrel = np.abs(uv - sol.vertex_values()).max() / max(np.abs(uv).max(),
                                                        1e-300)
    rel = np.sqrt(e / np.maximum(n, 1e-300))
    return C1ErrorRecord(sol.r, mesh.n_region(), sol.n_dofs,
                         float(mesh.h_max()), float(rel[0]), float(rel[1]),
                         float(rel[2]), float(vrel))


def write_c1_csv(path, records) -> None:
    """Write error records to a CSV file (one row per record)."""
    names = list(C1ErrorRecord.__dataclass_fields__)
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(names)
        for rec in records:
            d = rec.as_dict()
            w.writerow([repr(float(d[k])) if isinstance(d[k], float)
                        else d[k] for k in names])
