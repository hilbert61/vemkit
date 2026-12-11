"""Virtual elements with curved edges: mapped polynomial traces.

Book, Chapter 19, Section 19.2 (Beirao da Veiga, Russo and Vacca). On a
curved edge, image of ``t in [0, 1]`` by a map ``gamma``, the traces are
the polynomials of degree ``k`` in ``t``; the nodes are the images of
the Gauss-Lobatto nodes of ``[0, 1]``; the energy projection uses the
boundary integrals of Green's formula, computed in the parameter, and
the integrals over the curved element. The space does not contain
``P_k`` on a curved element (Remark 19.2), so the matrix ``G`` is the
exact Gram matrix of the gradients of the monomials, not ``B D``.

The module provides:

- ``CircleArc`` and ``SegmentArc``: edge maps on ``[0, 1]``;
- ``disc_mesh``: a polar mesh of a disc (central regular polygon and
  rings of quadrilaterals), with the circular boundary edges marked;
- ``CurvedElement``: the local element on a region with one or more
  curved edges (all the edges are treated through their maps, straight
  edges by ``SegmentArc``);
- ``fan_rule``: quadrature on a region bounded by curved edges, by a fan
  of curved triangles from the vertex average;
- ``solve_disc``: the Poisson problem on the disc, ``method="curved"``
  (exact boundary, curved elements on the boundary ring) or
  ``method="straight"`` (polygonal domain with the same vertices,
  Dirichlet data transferred by radial projection, standard
  ``LocalElement``);
- ``DiscSolution``, ``compute_curved_errors``, ``write_curved_csv``.
"""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass, field
from functools import cached_property

import numpy as np
import scipy.sparse.linalg as spla
from meshmanager import build_mesh2d

from .assembly import assemble_global
from .dofs import GlobalDofs, LocalDofs
from .local2d import LocalElement
from .polynomials import ScaledMonomials
from .quadrature import gauss_lobatto, region_rule

__all__ = [
    "METHODS",
    "CircleArc",
    "CurvedElement",
    "CurvedErrorRecord",
    "CurvedSolution",
    "DiscExact",
    "DiscMesh",
    "SegmentArc",
    "compute_curved_errors",
    "disc_mesh",
    "fan_rule",
    "solve_disc",
    "write_curved_csv",
]

METHODS = ("curved", "straight")


# ----------------------------------------------------------------------
# edge maps
# ----------------------------------------------------------------------
@dataclass(frozen=True)
class SegmentArc:
    """The segment from ``a`` to ``b``, ``gamma(t) = a + t (b - a)``."""

    a: tuple
    b: tuple

    def point(self, t):
        """Return the points ``gamma(t)``, shape ``(n, 2)``."""
        t = np.atleast_1d(np.asarray(t, dtype=float))
        a, b = np.asarray(self.a, float), np.asarray(self.b, float)
        return a + t[:, None] * (b - a)

    def tangent(self, t):
        """Return the derivatives ``gamma'(t)``."""
        t = np.atleast_1d(np.asarray(t, dtype=float))
        d = np.asarray(self.b, float) - np.asarray(self.a, float)
        return np.tile(d, (len(t), 1))


@dataclass(frozen=True)
class CircleArc:
    """Arc of a circle.

    ``gamma(t) = c + R (cos th, sin th)``, ``th = theta0 + t dtheta``.
    """

    center: tuple
    radius: float
    theta0: float
    dtheta: float

    def point(self, t):
        """Return the points ``gamma(t)``, shape ``(n, 2)``."""
        th = self.theta0 + np.atleast_1d(np.asarray(t, float)) * self.dtheta
        return np.asarray(self.center, float) + self.radius * np.column_stack(
            (np.cos(th), np.sin(th)))

    def tangent(self, t):
        """Return the derivatives ``gamma'(t)``."""
        th = self.theta0 + np.atleast_1d(np.asarray(t, float)) * self.dtheta
        return self.radius * self.dtheta * np.column_stack(
            (-np.sin(th), np.cos(th)))

    @classmethod
    def through(cls, center, radius, a, b):
        """Shorter arc from ``a`` to ``b`` on the circle."""
        c = np.asarray(center, float)
        ta = np.arctan2(a[1] - c[1], a[0] - c[0])
        tb = np.arctan2(b[1] - c[1], b[0] - c[0])
        d = (tb - ta + np.pi) % (2 * np.pi) - np.pi
        return cls(tuple(c), float(radius), float(ta), float(d))


class _Reversed:
    """An edge map run backwards, ``t -> gamma(1 - t)``."""

    def __init__(self, arc) -> None:
        self.arc = arc

    def point(self, t):
        return self.arc.point(1.0 - np.atleast_1d(np.asarray(t, float)))

    def tangent(self, t):
        return -self.arc.tangent(1.0 - np.atleast_1d(np.asarray(t, float)))


# ----------------------------------------------------------------------
# disc mesh
# ----------------------------------------------------------------------
@dataclass
class DiscMesh:
    """A mesh of a disc with its curved boundary edges.

    ``arcs[f]`` is the ``CircleArc`` of the boundary face ``f``, run
    from the first to the second vertex of the face.
    """

    mesh: object
    center: tuple
    radius: float
    arcs: dict = field(default_factory=dict)

    def curved_faces(self, region: int) -> list:
        """Local indices of the curved edges of a region."""
        faces = self.mesh.get_regn_face(int(region))
        return [e for e, f in enumerate(faces) if int(f) in self.arcs]


def disc_mesh(n_rings: int, n_sectors: int | None = None,
              radius: float = 1.0, center=(0.0, 0.0)) -> DiscMesh:
    """Polar mesh of a disc.

    A central regular polygon with ``n_sectors`` vertices on the circle
    of radius ``radius / n_rings``, and ``n_rings - 1`` rings of
    quadrilaterals between the radii ``j radius / n_rings``. Default
    ``n_sectors = 4 n_rings``. The outer ring has one circular edge per
    element. ``n_rings = 1`` gives one polygon.
    """
    if n_rings < 1:
        raise ValueError("n_rings must be >= 1")
    ns = 4 * n_rings if n_sectors is None else int(n_sectors)
    if ns < 3:
        raise ValueError("n_sectors must be >= 3")
    c = np.asarray(center, float)
    th = 2 * np.pi * np.arange(ns) / ns
    coords, cells = [], []
    for j in range(1, n_rings + 1):
        r = radius * j / n_rings
        coords.extend(c + r * np.column_stack((np.cos(th), np.sin(th))))

    def vid(j, i):          # ring j = 1..n_rings, sector i
        return (j - 1) * ns + i % ns

    cells.append([vid(1, i) for i in range(ns)])
    for j in range(1, n_rings):
        for i in range(ns):
            cells.append([vid(j, i), vid(j + 1, i), vid(j + 1, i + 1),
                          vid(j, i + 1)])
    mesh = build_mesh2d(np.array(coords), cells,
                        name=f"disc-{n_rings}x{ns}")
    arcs = {}
    for f in range(mesh.n_face()):
        if not mesh.is_boundary_face(f):
            continue
        a, b = mesh.coords[mesh.get_face_vrtx(f)]
        arcs[f] = CircleArc.through(c, radius, a, b)
    return DiscMesh(mesh, tuple(c), float(radius), arcs)


# ----------------------------------------------------------------------
# quadrature on curved regions
# ----------------------------------------------------------------------
def fan_rule(edges, center, degree: int, curved=()):
    """Quadrature on a region bounded by edge maps.

    The region is the union of the curved triangles
    ``x(s, t) = c + s (gamma_e(t) - c)``, ``s, t in [0, 1]``, one per
    edge, so it must be star-shaped with respect to ``c``. Gauss-Legendre
    in ``s`` and ``t``; for the edges listed in ``curved`` six more points
    in ``t``. Exact for polynomials of degree ``degree`` on straight
    edges.

    Returns ``points (n, 2)`` and ``weights (n,)``.
    """
    c = np.asarray(center, float)
    ns = degree // 2 + 2
    s, ws = np.polynomial.legendre.leggauss(ns)
    s, ws = 0.5 * (s + 1), 0.5 * ws
    pts, wts = [], []
    for e, arc in enumerate(edges):
        nt = degree // 2 + 2 + (6 if e in curved else 0)
        t, wt = np.polynomial.legendre.leggauss(nt)
        t, wt = 0.5 * (t + 1), 0.5 * wt
        g, dg = arc.point(t), arc.tangent(t)
        r = g - c
        jac = np.abs(r[:, 0] * dg[:, 1] - r[:, 1] * dg[:, 0])
        x = c + s[:, None, None] * r[None, :, :]
        w = (ws * s)[:, None] * (wt * jac)[None, :]
        pts.append(x.reshape(-1, 2))
        wts.append(w.ravel())
    return np.vstack(pts), np.concatenate(wts)


# ----------------------------------------------------------------------
# local element
# ----------------------------------------------------------------------
class CurvedElement:
    """Local element with mapped polynomial traces on its edges.

    Parameters
    ----------
    mesh : meshmanager.Mesh2D
    region : int
    k : int
    arcs : dict
        Global face index -> edge map (``CircleArc``), run from the first
        to the second vertex of the face; the other edges are segments.

    Attributes
    ----------
    dofs : LocalDofs
        Layout of the degrees of freedom (as ``LocalElement``).
    edges : list
        Edge maps in the local (counterclockwise) direction.
    curved : list of int
        Local indices of the curved edges.
    node_coords : ndarray
        Coordinates of the nodal degrees of freedom (curved nodes on the
        curve).
    area, centroid, h
        Measure, centroid and diameter of the curved region.
    basis : ScaledMonomials
        Scaled monomials of degree ``k`` at ``centroid`` with ``h``.
    """

    def __init__(self, mesh, region: int, k: int, arcs: dict) -> None:
        self.mesh = mesh
        self.region = int(region)
        self.dofs = LocalDofs(mesh, region, k)
        self.k = self.dofs.k
        self.n_dofs = self.dofs.n_dofs
        verts = self.dofs.vertices
        coords = self.dofs.vertex_coords
        n = len(verts)
        self.edges, self.curved = [], []
        for e, f in enumerate(self.dofs.faces):
            f = int(f)
            if f in arcs:
                fv = mesh.get_face_vrtx(f)
                arc = arcs[f] if int(fv[0]) == int(verts[e]) \
                    else _Reversed(arcs[f])
                self.edges.append(arc)
                self.curved.append(e)
            else:
                self.edges.append(SegmentArc(tuple(coords[e]),
                                             tuple(coords[(e + 1) % n])))
        self.fan_center = coords.mean(axis=0)
        x, w = self.rule(2)
        self.area = float(w.sum())
        self.centroid = (w @ x) / self.area
        samp = np.vstack([a.point(np.linspace(0, 1, 9)) for a in self.edges])
        self.h = float(np.max(np.linalg.norm(samp[:, None] - samp[None],
                                             axis=2)))
        self.basis = ScaledMonomials(self.centroid, self.h, self.k)
        self.n_poly = self.basis.n_poly

    # ------------------------------------------------------------------
    def rule(self, degree: int):
        """Quadrature on the curved region (``fan_rule``)."""
        return fan_rule(self.edges, self.fan_center, degree, self.curved)

    @cached_property
    def node_coords(self) -> np.ndarray:
        """Vertices, then the edge nodes (images of Gauss-Lobatto)."""
        d = self.dofs
        out = np.empty((d.n_nodes, 2))
        out[:d.n_vertex] = d.vertex_coords
        s, _ = gauss_lobatto(self.k + 1)
        for e, arc in enumerate(self.edges):
            out[d.edge_node_dofs(e)] = arc.point(s[1:-1])
        return out

    @cached_property
    def H(self) -> np.ndarray:  # noqa: N802
        """``int_E m_a m_b``."""
        x, w = self.rule(2 * self.k)
        v = self.basis.values(x)
        return (v * w[:, None]).T @ v

    @cached_property
    def G_exact(self) -> np.ndarray:  # noqa: N802
        """``int_E grad m_a . grad m_b``."""
        x, w = self.rule(max(2 * self.k - 2, 1))
        g = self.basis.gradients(x)
        return np.einsum("q,qad,qbd->ab", w, g, g)

    @cached_property
    def _moments(self) -> np.ndarray:
        """``int_E v m_a``, ``|a| <= k - 2``, from the interior dofs."""
        d = self.dofs
        out = np.zeros((d.n_interior, self.n_dofs))
        if d.n_interior:
            out[:, d.interior_dofs()] = self.area * np.eye(d.n_interior)
        return out

    def _constant_row(self) -> np.ndarray:
        row = np.zeros(self.n_dofs)
        if self.k >= 2:
            row[:] = self._moments[0] / self.area
        else:
            row[:self.dofs.n_vertex] = 1.0 / self.dofs.n_vertex
        return row

    @cached_property
    def D(self) -> np.ndarray:  # noqa: N802
        """Degrees of freedom of the scaled monomials."""
        d = self.dofs
        out = np.empty((self.n_dofs, self.n_poly))
        out[:d.n_nodes] = self.basis.values(self.node_coords)
        out[d.n_nodes:] = self.H[:d.n_interior] / self.area
        return out

    @cached_property
    def B(self) -> np.ndarray:  # noqa: N802
        """``int_E grad phi_j . grad m_a`` by Green's formula.

        Edge integrals in the parameter ``t`` (Gauss-Legendre with
        ``k + 6`` points), with the trace as the Lagrange polynomial in
        ``t`` on the Gauss-Lobatto nodes; row 0: the constant condition.
        """
        k = self.k
        b = np.zeros((self.n_poly, self.n_dofs))
        s, _ = gauss_lobatto(k + 1)
        t, wt = np.polynomial.legendre.leggauss(k + 6)
        t, wt = 0.5 * (t + 1), 0.5 * wt
        # Lagrange basis on the Gauss-Lobatto nodes at the points t
        vand = np.vander(s, k + 1, increasing=True)
        lag = np.linalg.solve(vand.T, np.vander(t, k + 1,
                                                increasing=True).T).T
        for e, arc in enumerate(self.edges):
            g, dg = arc.point(t), arc.tangent(t)
            normal = np.column_stack((dg[:, 1], -dg[:, 0]))  # |gamma'| n
            dn = np.einsum("qad,qd->qa", self.basis.gradients(g), normal)
            idx = self.dofs.edge_dofs(e)
            b[:, idx] += (dn * wt[:, None]).T @ lag
        if k >= 2:
            lap = self.basis.laplacian_matrix()
            b -= lap.T @ self._moments
        b[0] = self._constant_row()
        return b

    @cached_property
    def G(self) -> np.ndarray:  # noqa: N802
        """``G_exact`` with row 0 replaced by the constant condition."""
        g = self.G_exact.copy()
        if self.k >= 2:
            g[0] = self.H[0] / self.area
        else:
            g[0] = self.basis.values(self.dofs.vertex_coords).mean(axis=0)
        return g

    @cached_property
    def pi_nabla_star(self) -> np.ndarray:
        """Energy projection in the monomial basis."""
        return np.linalg.solve(self.G, self.B)

    @cached_property
    def pi_nabla(self) -> np.ndarray:
        """Energy projection in the dof basis."""
        return self.D @ self.pi_nabla_star

    @cached_property
    def pi_zero_star(self) -> np.ndarray:
        """Enhanced ``L^2`` projection in the monomial basis.

        The moments of degree ``k - 1`` and ``k`` are those of
        ``Pi^nabla``.
        """
        ni = self.dofs.n_interior
        c = self.H @ self.pi_nabla_star
        c[:ni] = self._moments
        return np.linalg.solve(self.H, c)

    def consistency(self) -> np.ndarray:
        """``int_E grad Pi phi_i . grad Pi phi_j``."""
        p = self.pi_nabla_star
        return p.T @ self.G_exact @ p

    def stiffness(self, tau: float = 1.0) -> np.ndarray:
        """Consistency plus ``tau (I - Pi)^T (I - Pi)`` (dofi)."""
        q = np.eye(self.n_dofs) - self.pi_nabla
        return self.consistency() + tau * q.T @ q

    def load(self, f, quad_degree: int | None = None) -> np.ndarray:
        """``int_E f Pi^0_k phi_i`` (rule of degree ``2 k + 4``)."""
        deg = 2 * self.k + 4 if quad_degree is None else int(quad_degree)
        x, w = self.rule(deg)
        return self.pi_zero_star.T @ ((w * f(x)) @ self.basis.values(x))


# ----------------------------------------------------------------------
# problem, solver, errors
# ----------------------------------------------------------------------
class DiscExact:
    """``u = (1 - x^2 - y^2) e^x`` on the unit disc (zero on the circle).

    ``f = -Delta u = e^x (x^2 + y^2 + 4 x + 3)``.
    """

    def value(self, x):
        """Values."""
        x = np.atleast_2d(x)
        return (1 - (x ** 2).sum(axis=1)) * np.exp(x[:, 0])

    def gradient(self, x):
        """Gradients, shape ``(n, 2)``."""
        x = np.atleast_2d(x)
        e = np.exp(x[:, 0])
        r2 = (x ** 2).sum(axis=1)
        return np.column_stack((e * (1 - r2 - 2 * x[:, 0]),
                                -2 * x[:, 1] * e))

    def source(self, x):
        """``-Delta u``."""
        x = np.atleast_2d(x)
        return np.exp(x[:, 0]) * ((x ** 2).sum(axis=1) + 4 * x[:, 0] + 3)


@dataclass
class CurvedSolution:
    """Discrete solution on a disc mesh."""

    disc: DiscMesh
    k: int
    method: str
    gdofs: GlobalDofs
    u: np.ndarray
    info: dict = field(default_factory=dict)

    @property
    def n_dofs(self) -> int:
        """Number of global unknowns."""
        return self.gdofs.n_dofs

    def element(self, region: int):
        """Return the local element of a region.

        ``CurvedElement`` on the boundary ring for ``method="curved"``,
        ``LocalElement`` otherwise.
        """
        return _element(self.disc, region, self.k, self.method)

    def local_dofs(self, region: int) -> np.ndarray:
        """Local degrees of freedom of the solution."""
        return self.u[self.gdofs.local_to_global(region)]


def _element(disc: DiscMesh, region: int, k: int, method: str):
    if method == "curved" and disc.curved_faces(region):
        return CurvedElement(disc.mesh, region, k, disc.arcs)
    return LocalElement(disc.mesh, region, k)


def _node_coords(el) -> np.ndarray:
    return el.node_coords if isinstance(el, CurvedElement) \
        else el.dofs.node_coords


def solve_disc(disc: DiscMesh, k: int, exact, method: str = "curved",
               tau: float = 1.0) -> CurvedSolution:
    """Solve ``-Delta u = f`` on the disc with Dirichlet data.

    ``method="curved"``: exact boundary; the elements of the boundary
    ring are ``CurvedElement`` and the boundary nodes lie on the circle,
    where the data ``exact.value`` are imposed. ``method="straight"``:
    the polygonal domain with the same vertices and the standard
    ``LocalElement``; the data at a boundary node ``x`` are those of the
    circle at its radial projection, ``exact.value(c + R (x - c)/|x - c|)``
    (the data are known on the true boundary only). Dofi stabilization,
    load with the enhanced ``L^2`` projection, sparse direct solver.
    """
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")
    mesh = disc.mesh
    gdofs = GlobalDofs(mesh, k)
    coords = np.zeros((gdofs.n_dofs, 2))
    systems = []
    for reg in range(mesh.n_region()):
        el = _element(disc, reg, k, method)
        g = gdofs.local_to_global(reg)
        nn = el.dofs.n_nodes
        coords[g[:nn]] = _node_coords(el)
        ke = el.stiffness(tau=tau)
        systems.append((g, ke, el.load(exact.source)))
    kk, f = assemble_global(systems, gdofs.n_dofs)
    kk = kk.tocsr()
    bd = gdofs.boundary_dofs()
    x = coords[bd]
    if method == "straight":
        c = np.asarray(disc.center)
        r = np.linalg.norm(x - c, axis=1)[:, None]
        x = c + disc.radius * (x - c) / r
    u = np.zeros(gdofs.n_dofs)
    u[bd] = exact.value(x)
    free = np.setdiff1d(np.arange(gdofs.n_dofs), bd)
    rhs = f[free] - kk[free][:, bd] @ u[bd]
    u[free] = spla.spsolve(kk[free][:, free].tocsc(), rhs)
    return CurvedSolution(disc, k, method, gdofs, u,
                          dict(tau=tau, n_unknowns=len(free)))


@dataclass
class CurvedErrorRecord:
    """Relative errors on the domain of the method (disc or polygon)."""

    k: int
    method: str
    n_region: int
    n_dofs: int
    h_max: float
    h1_rel: float
    l2_rel: float
    area: float

    def as_dict(self) -> dict:
        """Fields as a dictionary."""
        return asdict(self)


def compute_curved_errors(sol: CurvedSolution, exact,
                          quad_degree: int | None = None
                          ) -> CurvedErrorRecord:
    """Compute the relative errors of the projections.

    ``|u - Pi^nabla u_h|_{1,h}`` and ``||u - Pi^0 u_h||_0``.

    Integrals over the domain of the method: the disc (curved elements
    by ``fan_rule``) or the polygon (``region_rule``); ``area`` is its
    measure.
    """
    deg = 2 * sol.k + 6 if quad_degree is None else int(quad_degree)
    mesh = sol.disc.mesh
    e1 = e0 = n1 = n0 = area = 0.0
    for reg in range(mesh.n_region()):
        el = sol.element(reg)
        ul = sol.local_dofs(reg)
        if isinstance(el, CurvedElement):
            x, w = el.rule(deg)
        else:
            x, w = region_rule(mesh, reg, deg)
        cg, c0 = el.pi_nabla_star @ ul, el.pi_zero_star @ ul
        b = el.basis
        gu, uu = exact.gradient(x), exact.value(x)
        dg = gu - np.einsum("qad,a->qd", b.gradients(x), cg)
        d0 = uu - b.values(x) @ c0
        e1 += w @ (dg ** 2).sum(axis=1)
        e0 += w @ d0 ** 2
        n1 += w @ (gu ** 2).sum(axis=1)
        n0 += w @ uu ** 2
        area += w.sum()
    return CurvedErrorRecord(sol.k, sol.method, mesh.n_region(),
                             sol.n_dofs, float(mesh.h_max()),
                             float(np.sqrt(e1 / n1)), float(np.sqrt(e0 / n0)),
                             float(area))


def write_curved_csv(path, records) -> None:
    """Write error records to a CSV file."""
    names = list(CurvedErrorRecord.__dataclass_fields__)
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(names)
        for rec in records:
            d = rec.as_dict()
            w.writerow([repr(float(d[k])) if isinstance(d[k], float)
                        else d[k] for k in names])
