"""Nodal serendipity virtual element space in two dimensions.

Book, Chapter 17, Sections 17.2-17.4. The starting space is the
enlarged space with Laplacian in ``P_k`` and the full degrees of
freedom: vertex values (D1), edge nodes (D2) and the scaled moments
``(1/|E|) int_E v m_a`` for ``|a| <= k``. The reduced degrees of
freedom ``Xi`` keep (D1), (D2) and the moments against the scaled
monomials of degree at most ``k - eta_E``, where ``eta_E`` is the
number of distinct lines that carry the edges (``eq:ser-eta``); there
are none when ``k < eta_E``.

On each element:

- ``D`` (``S x npoly``): the reduced degrees of freedom of the scaled
  monomials of degree at most ``k``; property (S) is the full column
  rank of ``D``, measured by its smallest singular value ``sigma_D``;
- ``pi_s_star`` (``npoly x S``): the serendipity projection, the
  least-squares solution of ``D c = Xi(v)`` (``eq:ser-normal-equations``),
  computed by a QR factorization of ``D``;
- the moments of degree at most ``k`` that are not reduced degrees of
  freedom are those of ``Pi^S v`` (``eq:ser-space``);
- ``lift`` (``T``): the degrees of freedom of the standard space of
  Chapter 6 (``LocalElement``) as functions of ``Xi``, so that
  ``pi_nabla_star = LocalElement.pi_nabla_star @ T``;
- ``pi_zero_star``: the ``L^2`` projection from all moments of degree at
  most ``k``;
- stiffness ``pi_nabla_star^T G~ pi_nabla_star + tau (I - P)^T (I - P)``
  with ``P = D pi_nabla_star`` (dofi stabilization on ``Xi``), load
  ``int_E f Pi^0_k phi_i`` (``eq:ser-discrete-form``).

Global numbering: the skeleton unknowns (vertices, edge nodes) as in
``GlobalDofs``, then the moments of each element, element after element,
so that ``vemkit.condensation`` applies unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np

from .dofs import GlobalDofs, LocalDofs, _check_degree
from .local2d import LocalElement
from .polynomials import n_poly
from .quadrature import region_rule
from .solve import DiscreteSolution, solve_local_systems
from .stabilization import consistency_matrix

__all__ = [
    "SIGMA_MIN",
    "SerendipityDofs",
    "SerendipityElement",
    "SerendipitySolution",
    "count_lines",
    "serendipity_counts",
    "solve_serendipity",
]

SIGMA_MIN = 1e-8
"""Default lower bound of ``sigma_D`` below which property (S) fails."""

_ROUNDOFF = 1e-10


def count_lines(mesh, region: int, theta0: float | None = None) -> int:
    """Return the number ``eta_E`` of lines that carry the edges.

    Parameters
    ----------
    mesh : meshmanager.Mesh2D
    region : int
    theta0 : float, optional
        Angle threshold (radians) of the "stingy" count (book,
        Remark 17.10): two adjacent edges whose directions form an angle
        of at most ``theta0`` count as one line. With ``None`` only
        edges on the same line, up to round-off, count once.

    Returns
    -------
    int
    """
    v = mesh.coords[np.asarray(mesh.get_regn_vrtx(int(region)))]
    n = len(v)
    p0, p1 = v, np.roll(v, -1, axis=0)
    t = p1 - p0
    length = np.linalg.norm(t, axis=1)
    t = t / length[:, None]
    h = float(np.max(np.linalg.norm(v[:, None] - v[None], axis=2)))
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i, j):
        parent[find(i)] = find(j)

    normal = np.column_stack((-t[:, 1], t[:, 0]))
    for i in range(n):
        for j in range(i + 1, n):
            sin = abs(t[i, 0] * t[j, 1] - t[i, 1] * t[j, 0])
            dist = max(abs(normal[i] @ (p0[j] - p0[i])),
                       abs(normal[i] @ (p1[j] - p0[i])))
            if sin <= _ROUNDOFF and dist <= _ROUNDOFF * h:
                union(i, j)
    if theta0 is not None:
        for i in range(n):
            j = (i + 1) % n
            cos = float(np.clip(t[i] @ t[j], -1.0, 1.0))
            if np.arccos(cos) <= theta0:
                union(i, j)
    return len({find(i) for i in range(n)})


class SerendipityElement:
    """Local serendipity element of degree ``k`` on one region.

    Parameters
    ----------
    mesh : meshmanager.Mesh2D
    region : int
    k : int
        Degree, ``k >= 1``.
    theta0 : float, optional
        Angle threshold of ``count_lines``.
    sigma_min : float
        Lower bound of ``sigma_D``; a smaller value raises
        ``ValueError`` (property (S) fails on the element).

    Attributes
    ----------
    base : LocalElement
        Element of the standard space of degree ``k`` (scaled monomials
        for the moments and the projections).
    eta : int
        Number of lines ``eta_E``.
    n_moments : int
        ``dim P_{k - eta_E}`` (0 if ``k < eta_E``).
    n_dofs : int
        ``S = k N + n_moments``.
    """

    def __init__(self, mesh, region: int, k: int, *,
                 theta0: float | None = None,
                 sigma_min: float = SIGMA_MIN) -> None:
        self.mesh = mesh
        self.region = int(region)
        self.k = _check_degree(k)
        self.theta0 = theta0
        self.base = LocalElement(mesh, self.region, self.k)
        self.dofs = self.base.dofs
        self.basis = self.base.basis
        self.area = self.base.area
        self.eta = count_lines(mesh, self.region, theta0)
        self.n_moments = n_poly(self.k - self.eta) \
            if self.k >= self.eta else 0
        self.n_dofs = self.dofs.n_nodes + self.n_moments
        if self.sigma_D < sigma_min:
            raise ValueError(
                f"property (S) fails on region {self.region}: sigma_D = "
                f"{self.sigma_D:.3e} < {sigma_min:.1e} (eta = {self.eta},"
                f" k = {self.k})")

    @property
    def n_poly(self) -> int:
        """``dim P_k``."""
        return self.base.n_poly

    def moment_dofs(self) -> np.ndarray:
        """Local indices of the reduced moments."""
        return np.arange(self.dofs.n_nodes, self.n_dofs)

    @cached_property
    def _scaled_moments(self) -> np.ndarray:
        """``(1/|E|) int_E m_a m_b`` for ``|a|, |b| <= k``."""
        return self.base.H_monomials / self.area

    @cached_property
    def D(self) -> np.ndarray:  # noqa: N802
        """Reduced degrees of freedom of the scaled monomials."""
        d = np.empty((self.n_dofs, self.n_poly))
        nn = self.dofs.n_nodes
        d[:nn] = self.base.D[:nn]
        d[nn:] = self._scaled_moments[:self.n_moments]
        return d

    @cached_property
    def sigma_D(self) -> float:  # noqa: N802
        """Smallest singular value of ``D``."""
        return float(np.linalg.svd(self.D, compute_uv=False)[-1])

    @cached_property
    def pi_s_star(self) -> np.ndarray:
        """Serendipity projection, ``npoly x S`` (least squares by QR)."""
        q, r = np.linalg.qr(self.D)
        return np.linalg.solve(r, q.T)

    @cached_property
    def moments(self) -> np.ndarray:
        """Scaled moments ``(1/|E|) int_E v m_a``, ``|a| <= k``.

        Shape ``(npoly, S)``: the reduced moments are copied, the others
        are those of ``Pi^S v``.
        """
        m = self._scaled_moments[self.n_moments:] @ self.pi_s_star
        out = np.zeros((self.n_poly, self.n_dofs))
        out[:self.n_moments, self.moment_dofs()] = np.eye(self.n_moments)
        out[self.n_moments:] = m
        return out

    @cached_property
    def lift(self) -> np.ndarray:
        """Degrees of freedom of ``LocalElement`` from ``Xi``.

        Shape ``(base.n_dofs, S)``: identity on (D1)-(D2), the moments of
        degree at most ``k - 2`` below.
        """
        nn = self.dofs.n_nodes
        t = np.zeros((self.base.n_dofs, self.n_dofs))
        t[:nn, :nn] = np.eye(nn)
        t[nn:] = self.moments[:self.dofs.n_interior]
        return t

    @property
    def G(self) -> np.ndarray:  # noqa: N802
        """``G`` of the energy projection (``LocalElement.G``)."""
        return self.base.G

    @property
    def H(self) -> np.ndarray:  # noqa: N802
        """``int_E m_a m_b``."""
        return self.base.H

    @cached_property
    def pi_nabla_star(self) -> np.ndarray:
        """Energy projection in the monomial basis, ``npoly x S``."""
        return self.base.pi_nabla_star @ self.lift

    @cached_property
    def pi_nabla(self) -> np.ndarray:
        """Energy projection in the basis of ``Xi``, ``D pi_nabla_star``."""
        return self.D @ self.pi_nabla_star

    @cached_property
    def pi_zero_star(self) -> np.ndarray:
        """``L^2`` projection in the monomial basis, ``npoly x S``."""
        return np.linalg.solve(self.H, self.area * self.moments)

    @cached_property
    def pi_zero(self) -> np.ndarray:
        """``L^2`` projection in the basis of ``Xi``."""
        return self.D @ self.pi_zero_star

    def dof_values(self, func, quad_degree: int | None = None
                   ) -> np.ndarray:
        """Reduced degrees of freedom ``Xi`` of a function.

        ``func(points)`` with ``points`` of shape ``(m, 2)``; the moments
        use the sub-triangle rule of degree ``2 k`` (default).
        """
        out = np.empty(self.n_dofs)
        out[:self.dofs.n_nodes] = func(self.dofs.node_coords)
        if self.n_moments:
            deg = 2 * self.k if quad_degree is None else int(quad_degree)
            x, w = region_rule(self.mesh, self.region, deg)
            vals = self.base.monomials.values(x)[:, :self.n_moments]
            out[self.dofs.n_nodes:] = (w * func(x)) @ vals / self.area
        return out

    def consistency(self) -> np.ndarray:
        """``int_E grad Pi phi_i . grad Pi phi_j``."""
        return consistency_matrix(self)

    def stabilization(self) -> np.ndarray:
        """Dofi stabilization ``(I - P)^T (I - P)``, ``P = pi_nabla``."""
        q = np.eye(self.n_dofs) - self.pi_nabla
        return q.T @ q

    def stiffness(self, tau: float = 1.0) -> np.ndarray:
        """Local stiffness matrix of the Laplacian."""
        return self.consistency() + tau * self.stabilization()

    def load(self, f, quad_degree: int | None = None) -> np.ndarray:
        """Local load vector ``int_E f Pi^0_k phi_i``.

        As ``LocalElement.load`` (default rule of degree ``2 k + 4``).
        """
        deg = 2 * self.k + 4 if quad_degree is None else int(quad_degree)
        x, w = region_rule(self.mesh, self.region, deg)
        mom = (w * np.asarray(f(x), dtype=float)) @ self.basis.values(x)
        return self.pi_zero_star.T @ mom


class SerendipityDofs(GlobalDofs):
    """Global numbering of the serendipity degrees of freedom.

    Skeleton unknowns as in ``GlobalDofs``, then the reduced moments of
    the elements, element after element.

    Parameters
    ----------
    mesh : meshmanager.Mesh2D
    k : int
    theta0 : float, optional
        As in ``count_lines``.

    Attributes
    ----------
    eta : ndarray of int, shape (nR,)
    n_moments : ndarray of int, shape (nR,)
    offset : ndarray of int, shape (nR + 1,)
        Global index of the first moment of each region (the last entry
        is ``n_dofs``).
    """

    def __init__(self, mesh, k: int, theta0: float | None = None) -> None:
        super().__init__(mesh, k)
        self.theta0 = theta0
        self.eta = np.array([count_lines(mesh, r, theta0)
                             for r in range(self.n_region)], dtype=np.int64)
        self.n_moments = np.array(
            [n_poly(self.k - e) if self.k >= e else 0 for e in self.eta],
            dtype=np.int64)
        start = self.n_vertex + (self.k - 1) * self.n_face
        self.offset = start + np.concatenate(
            ([0], np.cumsum(self.n_moments)))

    @property
    def n_dofs(self) -> int:
        """``nV + (k - 1) nF + sum_E dim P_{k - eta_E}``."""
        return int(self.offset[-1])

    @property
    def n_skeleton(self) -> int:
        """``nV + (k - 1) nF``."""
        return int(self.offset[0])

    def interior(self, region: int, alpha: int) -> int:
        """Global index of the reduced moment ``alpha`` of a region."""
        if not 0 <= alpha < self.n_moments[region]:
            raise IndexError(f"region {region} has "
                             f"{self.n_moments[region]} moments")
        return int(self.offset[region] + alpha)

    def local_to_global(self, region: int) -> np.ndarray:
        """Global indices of the reduced degrees of freedom of a region."""
        region = int(region)
        if region in self._cache:
            return self._cache[region]
        mesh, k = self.mesh, self.k
        loc = LocalDofs(mesh, region, k)
        nm = int(self.n_moments[region])
        out = np.empty(loc.n_nodes + nm, dtype=np.int64)
        out[:loc.n_vertex] = loc.vertices
        for e, f in enumerate(loc.faces):
            levels = np.arange(1, k)
            if not mesh.ok_regn_face(region, e):
                levels = levels[::-1]
            out[loc.edge_node_dofs(e)] = \
                self.n_vertex + self.n_face * (levels - 1) + f
        out[loc.n_nodes:] = self.offset[region] + np.arange(nm)
        self._cache[region] = out
        return out


@dataclass
class SerendipitySolution(DiscreteSolution):
    """Serendipity solution; as ``DiscreteSolution``.

    ``element(region)`` returns a ``SerendipityElement``, so that
    ``vemkit.errors.compute_errors`` applies unchanged.
    """

    def element(self, region: int) -> SerendipityElement:
        """Local serendipity element of a region."""
        return SerendipityElement(self.mesh, region, self.k,
                                  theta0=self.options.get("theta0"))


def serendipity_local_systems(mesh, k: int, f, gdofs: SerendipityDofs, *,
                              tau: float = 1.0,
                              quad_degree: int | None = None):
    """Local systems of the Poisson problem on the serendipity space.

    Yields ``(g, ke, fe)`` as ``vemkit.assembly.poisson_local_systems``.
    """
    for r in range(mesh.n_region()):
        el = SerendipityElement(mesh, r, k, theta0=gdofs.theta0)
        ke = el.stiffness(tau)
        fe = el.load(f, quad_degree) if f is not None \
            else np.zeros(el.n_dofs)
        yield gdofs.local_to_global(r), ke, fe


def solve_serendipity(mesh, k: int, problem, *, condense: bool = False,
                      theta0: float | None = None, tau: float = 1.0,
                      quad_degree: int | None = None
                      ) -> SerendipitySolution:
    """Solve ``-Delta u = f`` with the serendipity VEM of degree ``k``.

    Parameters
    ----------
    mesh : meshmanager.Mesh2D
    k : int
    problem : vemkit.problems.PoissonProblem
    condense : bool
        Eliminate the reduced moments by static condensation.
    theta0 : float, optional
        As in ``count_lines``.
    tau, quad_degree
        Factor of the stabilization and degree of the load rule.

    Returns
    -------
    SerendipitySolution
        ``info`` as ``DiscreteSolution.info``.
    """
    gdofs = SerendipityDofs(mesh, k, theta0)
    systems = serendipity_local_systems(mesh, k, problem.f, gdofs, tau=tau,
                                        quad_degree=quad_degree)
    u, res, info = solve_local_systems(mesh, gdofs, systems, problem,
                                       condense)
    options = dict(theta0=theta0, tau=tau, stab="dofi")
    return SerendipitySolution(mesh, gdofs.k, gdofs, u, res, options, info)


def serendipity_counts(mesh, k: int, theta0: float | None = None) -> dict:
    """Unknowns of the enhanced and of the serendipity space.

    Returns
    -------
    dict
        ``n_skeleton`` (vertices and edge nodes, the size of both
        condensed systems), ``n_enhanced`` and ``n_serendipity`` (all
        unknowns), ``moments_enhanced`` and ``moments_serendipity``
        (interior unknowns), ``local_enhanced`` and
        ``local_serendipity`` (sum over the elements of the squared
        local sizes, the number of entries of the local matrices),
        ``eta_min`` and ``eta_max``.
    """
    std = GlobalDofs(mesh, k)
    ser = SerendipityDofs(mesh, k, theta0)
    nn = np.array([k * len(mesh.get_regn_vrtx(r))
                   for r in range(mesh.n_region())], dtype=np.int64)
    ns = ser.n_skeleton
    return dict(
        n_skeleton=ns,
        n_enhanced=std.n_dofs,
        n_serendipity=ser.n_dofs,
        moments_enhanced=std.n_dofs - ns,
        moments_serendipity=ser.n_dofs - ns,
        local_enhanced=int(((nn + n_poly(k - 2)) ** 2).sum()),
        local_serendipity=int(((nn + ser.n_moments) ** 2).sum()),
        eta_min=int(ser.eta.min()),
        eta_max=int(ser.eta.max()),
    )
