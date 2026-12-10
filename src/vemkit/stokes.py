"""Virtual elements for the Stokes problem in 2D.

Book, Chapter 22. Two local elements (step 16a):

- ``DivFreeLocalElement``: the divergence-free space of Beirao da
  Veiga, Lovadina and Vacca (2017), Section 22.2 (``eq:fl-space``),
  degree ``k >= 2``;
- ``ComponentwiseStokesElement``: each velocity component in the scalar
  space of Chapter 4 (``vemkit.local2d.LocalElement``), divergence
  projected onto ``P_{k-1}`` (Section 22.3, ``eq:fl-bh``).

Both use discontinuous pressures of degree ``k - 1`` written in the
scaled monomials, and both return ``b(v, q) = -int_E q Pi^0_{k-1} div v``
through ``divergence_matrix`` (for the divergence-free space the
projection is the identity).

Divergence-free element
-----------------------
Local unknowns, in this order:

- (D1)-(D2): the values of the first component at the vertices and at
  the ``k - 1`` Gauss-Lobatto nodes of each edge (local numbering of
  ``vemkit.dofs.LocalDofs``), then the same for the second component;
- (D3): ``(1/|E|) int_E v . g_j``, ``g_j`` a basis of
  ``G_{k-2}^perp``, the ``L^2(E)``-orthogonal complement of
  ``grad P_{k-1}`` in ``[P_{k-2}]^2``, orthonormal for
  ``(1/|E|) int_E``; empty for ``k = 2``;
- (D4): ``(h_E/|E|) int_E div v m_a``, ``1 <= a < n_poly(k - 1)``.

Counts: ``2 k N + (k - 1)(k - 2)/2 + k (k + 1)/2 - 1`` (``eq:fl-dim``).

Matrices (vector polynomials written componentwise, ``(m_a, 0)`` then
``(0, m_a)``):

- ``div_star`` (``n_poly(k-1) x ndof``): the divergence, a polynomial
  of degree ``k - 1``, from (D4) and the boundary flux;
- ``M`` (``2 n_poly(k-2) x ndof``): ``int_E v . q`` for ``q`` in
  ``[P_{k-2}]^2``, from the split ``q = grad phi + g``
  (``eq:fl-green``);
- ``D``, ``B_green``, ``B``, ``G = B D``, ``pi_star = G^{-1} B``,
  ``pi = D pi_star``: the energy projection onto ``[P_k]^2``
  (``eq:fl-projection``), the constants fixed by the cell means of the
  two components;
- ``pi0_star = H_2^{-1} M``: the ``L^2`` projection onto
  ``[P_{k-2}]^2``, used by the load (``eq:fl-Vh``-``eq:fl-discrete``).

Local form (``eq:fl-ah``): ``nu (pi_star^T G_k pi_star + tau (I - pi)^T
(I - pi))``, dofi stabilization.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from functools import cached_property

import numpy as np
import scipy.linalg
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .dofs import GlobalDofs, LocalDofs
from .elasticity import ElasticLocalElement
from .polynomials import ScaledMonomials, n_poly
from .quadrature import (
    gauss_legendre,
    gram_matrix,
    region_rule,
    segment_rule,
    stiffness_gram,
)
from .stabilization import stabilizing_term

__all__ = [
    "CONSISTENCIES",
    "METHODS",
    "ComponentwiseStokesElement",
    "DivFreeLocalElement",
    "PolynomialPressure",
    "SinePressure",
    "StokesErrorRecord",
    "StokesProblem",
    "StokesSolution",
    "StreamVelocity",
    "ZeroVelocity",
    "boundary_velocity_dofs",
    "componentwise_dof_map",
    "compute_stokes_errors",
    "divfree_dimension",
    "pressure_mean_row",
    "solve_saddle",
    "solve_stokes",
    "stokes_local_systems",
    "write_stokes_csv",
]

CONSISTENCIES = ("gradient", "nabla")


def divfree_dimension(k: int, n_edges: int) -> int:
    """Dimension of the divergence-free space (``eq:fl-dim``)."""
    return (2 * k * n_edges + (k - 1) * (k - 2) // 2
            + k * (k + 1) // 2 - 1)


def _blockdiag2(a: np.ndarray) -> np.ndarray:
    z = np.zeros_like(a)
    return np.block([[a, z], [z, a]])


class DivFreeLocalElement:
    """Local divergence-free virtual element of degree ``k >= 2``.

    Parameters
    ----------
    mesh : meshmanager.Mesh2D
    region : int
    k : int
        Degree, ``k >= 2``.
    nu : float
        Viscosity, ``nu > 0``.
    """

    def __init__(self, mesh, region: int, k: int, nu: float = 1.0) -> None:
        k = int(k)
        if k < 2:
            raise ValueError(f"the divergence-free space needs k >= 2, "
                             f"got {k}")
        if nu <= 0.0:
            raise ValueError("need nu > 0")
        self.mesh = mesh
        self.region = int(region)
        self.k = k
        self.nu = float(nu)
        self.dofs = LocalDofs(mesh, region, k)
        self.monomials = ScaledMonomials.from_region(mesh, region, k)
        self.area = float(mesh.get_regn_measure(region))
        self.h = float(self.monomials.h)

    # ------------------------------------------------------------------
    # sizes and local numbering
    # ------------------------------------------------------------------
    @property
    def n_nodes(self) -> int:
        """Nodal values of one component, ``k N``."""
        return self.dofs.n_nodes

    @property
    def n_gperp(self) -> int:
        """Number of (D3), ``dim G_{k-2}^perp = (k-1)(k-2)/2``."""
        return (self.k - 1) * (self.k - 2) // 2

    @property
    def n_divmom(self) -> int:
        """Number of (D4), ``n_poly(k-1) - 1``."""
        return n_poly(self.k - 1) - 1

    @property
    def n_dofs(self) -> int:
        """Number of local unknowns (``eq:fl-dim``)."""
        return 2 * self.n_nodes + self.n_gperp + self.n_divmom

    @property
    def n_pressure(self) -> int:
        """Local pressure unknowns, ``n_poly(k - 1)``."""
        return n_poly(self.k - 1)

    def component_nodes(self, c: int) -> np.ndarray:
        """Local indices of the nodal values of component ``c``."""
        return c * self.n_nodes + np.arange(self.n_nodes)

    def gperp_dofs(self) -> np.ndarray:
        """Local indices of (D3)."""
        s = 2 * self.n_nodes
        return np.arange(s, s + self.n_gperp)

    def divmom_dofs(self) -> np.ndarray:
        """Local indices of (D4)."""
        s = 2 * self.n_nodes + self.n_gperp
        return np.arange(s, s + self.n_divmom)

    # ------------------------------------------------------------------
    # polynomial matrices
    # ------------------------------------------------------------------
    @cached_property
    def H_monomials(self) -> np.ndarray:  # noqa: N802
        """``int_E m_a m_b``, ``|a|, |b| <= k``."""
        return gram_matrix(self.monomials, self.dofs.vertex_coords)

    def _H(self, d1: int, d2: int | None = None) -> np.ndarray:  # noqa: N802
        d2 = d1 if d2 is None else d2
        return self.H_monomials[:n_poly(d1), :n_poly(d2)]

    @cached_property
    def _grad_low(self) -> np.ndarray:
        """Gradients of ``m_a`` in ``[P_{k-2}]^2``.

        ``1 <= a < n_poly(k-1)``, componentwise coefficients.
        """
        m, k = self.monomials, self.k
        g = np.vstack([m.derivative_matrix(0, k - 1),
                       m.derivative_matrix(1, k - 1)])
        return g[:, 1:]

    @cached_property
    def H2(self) -> np.ndarray:  # noqa: N802
        """``int_E q . r`` on ``[P_{k-2}]^2``."""
        return _blockdiag2(self._H(self.k - 2))

    @cached_property
    def gperp_basis(self) -> np.ndarray:
        """Basis of ``G_{k-2}^perp`` (columns, componentwise coefficients).

        ``L^2(E)``-orthogonal to ``grad P_{k-1}``, orthonormal for
        ``(1/|E|) int_E``.
        """
        n2 = 2 * n_poly(self.k - 2)
        if self.n_gperp == 0:
            return np.zeros((n2, 0))
        z = scipy.linalg.null_space(self._grad_low.T @ self.H2)
        if z.shape[1] != self.n_gperp:
            raise RuntimeError("unexpected dimension of G_{k-2}^perp")
        a = z.T @ self.H2 @ z / self.area
        lo = np.linalg.cholesky(a)
        return z @ np.linalg.inv(lo).T

    # ------------------------------------------------------------------
    # boundary
    # ------------------------------------------------------------------
    def _edges(self):
        """Edge data, counterclockwise.

        Per edge: Gauss-Lobatto points, weights, scalar local indices,
        outward unit normal.
        """
        for e in range(self.dofs.n_vertex):
            pts, w, idx = self.dofs.edge_rule(e)
            t = pts[-1] - pts[0]
            t = t / np.linalg.norm(t)
            yield pts, w, idx, np.array([t[1], -t[0]])

    @cached_property
    def _flux_moments(self) -> np.ndarray:
        """``int_dE (v . n) m_a``, ``|a| <= k - 1``.

        Exact (degree ``2k - 1``); shape ``(n_poly(k-1), ndof)``.
        """
        m1, nn = n_poly(self.k - 1), self.n_nodes
        out = np.zeros((m1, self.n_dofs))
        for pts, w, idx, nor in self._edges():
            vals = self.monomials.values(pts)[:, :m1]
            for c in range(2):
                out[:, c * nn + idx] += (w[:, None] * vals * nor[c]).T
        return out

    # ------------------------------------------------------------------
    # divergence and moments
    # ------------------------------------------------------------------
    @cached_property
    def div_star(self) -> np.ndarray:
        """Coefficients of ``div v`` in ``P_{k-1}`` (scaled monomials)."""
        m1 = n_poly(self.k - 1)
        mom = np.zeros((m1, self.n_dofs))
        mom[0] = self._flux_moments[0]
        mom[1:, self.divmom_dofs()] = self.area / self.h * np.eye(m1 - 1)
        return np.linalg.solve(self._H(self.k - 1), mom)

    @cached_property
    def M(self) -> np.ndarray:  # noqa: N802
        """``int_E v . q`` for ``q`` in ``[P_{k-2}]^2``.

        ``q = grad phi + g`` with ``phi`` in ``P_{k-1}`` and ``g`` in
        ``G_{k-2}^perp``; ``int v . grad phi = -int phi div v +
        int_dE phi v . n``.
        """
        gr, h2 = self._grad_low, self.H2
        n2 = h2.shape[0]
        phi = np.linalg.solve(gr.T @ h2 @ gr, gr.T @ h2)   # (m1-1, n2)
        rem = np.eye(n2) - gr @ phi
        w = self.gperp_basis
        cg = w.T @ h2 @ rem / self.area                     # (n3, n2)
        phi_full = np.vstack([np.zeros((1, n2)), phi])      # (m1, n2)
        out = phi_full.T @ (self._flux_moments
                            - self._H(self.k - 1) @ self.div_star)
        if self.n_gperp:
            out[:, self.gperp_dofs()] += self.area * cg.T
        return out

    @cached_property
    def pi0_star(self) -> np.ndarray:
        """``L^2`` projection onto ``[P_{k-2}]^2`` (componentwise)."""
        return np.linalg.solve(self.H2, self.M)

    # ------------------------------------------------------------------
    # energy projection
    # ------------------------------------------------------------------
    @property
    def n_vpoly(self) -> int:
        """Dimension of ``[P_k]^2``."""
        return 2 * n_poly(self.k)

    @cached_property
    def D(self) -> np.ndarray:  # noqa: N802
        """Unknowns of the componentwise basis of ``[P_k]^2``."""
        k, nn = self.k, self.n_nodes
        npk = n_poly(k)
        d = np.zeros((self.n_dofs, 2 * npk))
        vals = self.monomials.values(self.dofs.node_coords)
        d[:nn, :npk] = vals
        d[nn:2 * nn, npk:] = vals
        if self.n_gperp:
            hk = _blockdiag2(self._H(k - 2, k))
            d[self.gperp_dofs()] = self.gperp_basis.T @ hk / self.area
        m = self.monomials
        div = np.hstack([m.derivative_matrix(0, k),
                         m.derivative_matrix(1, k)])
        d[self.divmom_dofs()] = (self.h / self.area) * (
            self._H(k - 1) @ div)[1:]
        return d

    @cached_property
    def G_exact(self) -> np.ndarray:  # noqa: N802
        """``int_E grad p : grad q`` on ``[P_k]^2`` (polygon integrals)."""
        return _blockdiag2(stiffness_gram(self.monomials,
                                          self.dofs.vertex_coords))

    @cached_property
    def B_green(self) -> np.ndarray:  # noqa: N802
        """``int_E grad p : grad v`` by Green's formula, every row."""
        k, nn = self.k, self.n_nodes
        npk = n_poly(k)
        b = np.zeros((2 * npk, self.n_dofs))
        for pts, w, idx, nor in self._edges():
            dn = self.monomials.gradients(pts) @ nor        # (k+1, npk)
            for c in range(2):
                b[c * npk:(c + 1) * npk, c * nn + idx] += (w[:, None]
                                                            * dn).T
        lap = _blockdiag2(self.monomials.laplacian_matrix(k))
        return b - lap.T @ self.M

    @cached_property
    def B(self) -> np.ndarray:  # noqa: N802
        """``B_green`` with the rows of the constants replaced.

        The new rows are the cell means of the two components.
        """
        npk, n2 = n_poly(self.k), n_poly(self.k - 2)
        b = self.B_green.copy()
        b[0] = self.M[0] / self.area
        b[npk] = self.M[n2] / self.area
        return b

    @cached_property
    def G(self) -> np.ndarray:  # noqa: N802
        """``G = B D``."""
        return self.B @ self.D

    @cached_property
    def pi_star(self) -> np.ndarray:
        """Energy projection in the componentwise basis, ``G^{-1} B``."""
        return np.linalg.solve(self.G, self.B)

    @cached_property
    def pi(self) -> np.ndarray:
        """Energy projection in the local unknowns, ``D G^{-1} B``."""
        return self.D @ self.pi_star

    # ------------------------------------------------------------------
    # local forms
    # ------------------------------------------------------------------
    def consistency(self) -> np.ndarray:
        """``int_E grad Pi phi_i : grad Pi phi_j``."""
        p = self.pi_star
        return p.T @ self.G_exact @ p

    def stabilization(self) -> np.ndarray:
        """``(I - Pi)^T (I - Pi)`` (dofi)."""
        q = np.eye(self.n_dofs) - self.pi
        return q.T @ q

    def stiffness(self, tau: float = 1.0) -> np.ndarray:
        """``a_h^E`` (``eq:fl-ah``), dofi stabilization times ``tau``."""
        return self.nu * (self.consistency() + tau * self.stabilization())

    def divergence_matrix(self) -> np.ndarray:
        """``b(v, m_a) = -int_E m_a div v``, shape ``(n_poly(k-1), ndof)``."""
        return -self._H(self.k - 1) @ self.div_star

    def load(self, f, quad_degree: int | None = None) -> np.ndarray:
        """``int_E f . Pi^0_{k-2} v`` (``f(points) -> (m, 2)``)."""
        deg = 2 * self.k + 4 if quad_degree is None else int(quad_degree)
        x, w = region_rule(self.mesh, self.region, deg)
        fx = np.asarray(f(x), dtype=float)
        vals = self.monomials.values(x)[:, :n_poly(self.k - 2)]
        mom = np.concatenate([(w * fx[:, 0]) @ vals, (w * fx[:, 1]) @ vals])
        return self.pi0_star.T @ mom

    # ------------------------------------------------------------------
    # reduced space (Proposition 22.11)
    # ------------------------------------------------------------------
    @property
    def n_reduced(self) -> int:
        """Unknowns of the reduced space: nodal values and (D3)."""
        return 2 * self.n_nodes + self.n_gperp

    @cached_property
    def reduction_matrix(self) -> np.ndarray:
        """Map from the reduced unknowns to all the unknowns.

        In the reduced space ``div v`` is constant on the element, equal
        to the boundary flux over ``|E|``; (D4) are then
        ``(h_E/|E|) int m_a flux/|E|``. Shape ``(n_dofs, n_reduced)``.
        """
        nr = self.n_reduced
        r = np.zeros((self.n_dofs, nr))
        r[:nr, :nr] = np.eye(nr)
        flux = self._flux_moments[0, :nr]
        m1 = n_poly(self.k - 1)
        t = self.h * self.H_monomials[1:m1, 0] / self.area ** 2
        r[self.divmom_dofs()] = np.outer(t, flux)
        return r

    # ------------------------------------------------------------------
    # interpolation
    # ------------------------------------------------------------------
    def dof_values(self, func, quad_degree: int | None = None
                   ) -> np.ndarray:
        """Unknowns of a vector function ``func(points) -> (m, 2)``.

        (D3) by a region rule; (D4) by Green's formula,
        ``int div v m = -int v . grad m + int_dE (v . n) m``, with a
        region rule and Gauss-Legendre on the edges.
        """
        k, nn = self.k, self.n_nodes
        deg = 2 * k + 4 if quad_degree is None else int(quad_degree)
        out = np.zeros(self.n_dofs)
        vals = np.asarray(func(self.dofs.node_coords), dtype=float)
        out[:nn] = vals[:, 0]
        out[nn:2 * nn] = vals[:, 1]
        x, w = region_rule(self.mesh, self.region, deg)
        fx = np.asarray(func(x), dtype=float)
        if self.n_gperp:
            m2 = self.monomials.values(x)[:, :n_poly(k - 2)]
            mom = np.concatenate([(w * fx[:, 0]) @ m2,
                                  (w * fx[:, 1]) @ m2])
            out[self.gperp_dofs()] = self.gperp_basis.T @ mom / self.area
        m1 = n_poly(k - 1)
        grads = self.monomials.gradients(x)[:, :m1, :]     # (p, m1, 2)
        mom = -np.einsum("p,pi,pai->a", w, fx, grads)
        v = self.dofs.vertex_coords
        rule = gauss_legendre((deg + 2) // 2)
        for e in range(self.dofs.n_vertex):
            p0, p1 = v[e], v[(e + 1) % len(v)]
            pts, we = segment_rule(p0, p1, rule)
            t = (p1 - p0) / np.linalg.norm(p1 - p0)
            nor = np.array([t[1], -t[0]])
            fn = np.asarray(func(pts), dtype=float) @ nor
            mom += (we * fn) @ self.monomials.values(pts)[:, :m1]
        out[self.divmom_dofs()] = (self.h / self.area) * mom[1:]
        return out


class ComponentwiseStokesElement:
    """Stokes element on the componentwise scalar space (Section 22.3).

    Each velocity component lies in the conforming space of degree
    ``k`` of ``vemkit.local2d.LocalElement``; the local unknowns are
    those of ``vemkit.elasticity.ElasticLocalElement`` (first component,
    then second). The divergence is projected onto ``P_{k-1}``
    (``eq:fl-bh``).

    Parameters
    ----------
    mesh : meshmanager.Mesh2D
    region : int
    k : int
        Degree, ``k >= 1`` (the inf-sup condition needs ``k >= 2``).
    nu : float
        Viscosity.
    consistency : {"gradient", "nabla"}
        ``"gradient"`` (default, as in Manzini and Mazzia):
        ``int_E Pi^0_{k-1} grad u : Pi^0_{k-1} grad v``;
        ``"nabla"``: ``int_E grad Pi^nabla u : grad Pi^nabla v``. Both
        with the dofi stabilization on ``(I - Pi^nabla)``.
    """

    def __init__(self, mesh, region: int, k: int, nu: float = 1.0,
                 consistency: str = "gradient") -> None:
        if consistency not in CONSISTENCIES:
            raise ValueError(f"consistency must be one of {CONSISTENCIES}, "
                             f"got {consistency!r}")
        if nu <= 0.0:
            raise ValueError("need nu > 0")
        self.elastic = ElasticLocalElement(mesh, region, k, 0.0, 1.0)
        self.scalar = self.elastic.scalar
        self.mesh = mesh
        self.region = int(region)
        self.k = self.elastic.k
        self.nu = float(nu)
        self.consistency_kind = consistency
        self.monomials = self.scalar.monomials
        self.area = self.scalar.area

    @property
    def n_scalar(self) -> int:
        """Unknowns of one component."""
        return self.scalar.n_dofs

    @property
    def n_dofs(self) -> int:
        """Local velocity unknowns."""
        return 2 * self.scalar.n_dofs

    @property
    def n_pressure(self) -> int:
        """Local pressure unknowns, ``n_poly(k - 1)``."""
        return n_poly(self.k - 1)

    @cached_property
    def _H_low(self) -> np.ndarray:  # noqa: N802
        m = n_poly(self.k - 1)
        return self.scalar.H_monomials[:m, :m]

    @cached_property
    def grad_star(self) -> tuple[np.ndarray, np.ndarray]:
        """``Pi^0_{k-1}`` of ``d_x v`` and ``d_y v`` for one component.

        ``int_E d_i v m_b = -int_E v d_i m_b + int_dE v n_i m_b``;
        shapes ``(n_poly(k-1), n_scalar)``.
        """
        k, sc = self.k, self.scalar
        m1 = n_poly(k - 1)
        out = []
        for i in range(2):
            rhs = np.zeros((m1, sc.n_dofs))
            for e in range(sc.dofs.n_vertex):
                pts, w, idx = sc.dofs.edge_rule(e)
                t = pts[-1] - pts[0]
                t = t / np.linalg.norm(t)
                nor = np.array([t[1], -t[0]])
                vals = self.monomials.values(pts)[:, :m1]
                rhs[:, idx] += (w[:, None] * vals * nor[i]).T
            if k >= 2:
                di = self.monomials.derivative_matrix(i, k - 1)
                rhs -= di.T @ sc._monomial_moments
            out.append(np.linalg.solve(self._H_low, rhs))
        return out[0], out[1]

    def consistency(self) -> np.ndarray:
        """Consistency part of ``a_h^E`` for one viscosity unit."""
        n = self.n_scalar
        if self.consistency_kind == "nabla":
            c = self.scalar.consistency()
        else:
            gx, gy = self.grad_star
            c = gx.T @ self._H_low @ gx + gy.T @ self._H_low @ gy
        out = np.zeros((2 * n, 2 * n))
        out[:n, :n] = c
        out[n:, n:] = c
        return out

    def stabilization(self) -> np.ndarray:
        """Stabilization: dofi on ``(I - Pi^nabla)``, each component."""
        n = self.n_scalar
        s = stabilizing_term(self.scalar, "dofi", "nabla")
        out = np.zeros((2 * n, 2 * n))
        out[:n, :n] = s
        out[n:, n:] = s
        return out

    def stiffness(self, tau: float = 1.0) -> np.ndarray:
        """``a_h^E``."""
        return self.nu * (self.consistency() + tau * self.stabilization())

    @property
    def pi_div_star(self) -> np.ndarray:
        """``Pi^0_{k-1} div v`` (scaled monomials)."""
        return self.elastic.pi_div_star

    def divergence_matrix(self) -> np.ndarray:
        """``b(v, m_a) = -int_E m_a Pi^0_{k-1} div v``."""
        return -self._H_low @ self.pi_div_star

    def load(self, f, load: str = "low",
             quad_degree: int | None = None) -> np.ndarray:
        """Load vector, as ``ElasticLocalElement.load``.

        ``"low"``: ``Pi^0_{max(k-2, 0)}``, vertex average for ``k = 1``;
        ``"enhanced"``: ``Pi^0_k`` of each component.
        """
        return self.elastic.load(f, load, quad_degree)

    def dof_values(self, func, quad_degree: int | None = None
                   ) -> np.ndarray:
        """Unknowns of a vector function."""
        return self.elastic.dof_values(func, quad_degree)


def componentwise_dof_map(el: DivFreeLocalElement) -> np.ndarray:
    """Map ``L`` of Proposition 22.12 (``eq:fl-dof-map``).

    Writes the unknowns of the componentwise element (nodal values and
    moments ``(1/|E|) int v_c m_a``, ``|a| <= k - 2``, component by
    component) in terms of the unknowns of the divergence-free element.
    Square and invertible; shape ``(2 (k N + n_poly(k-2)), n_dofs)``.
    """
    nn, n2 = el.n_nodes, n_poly(el.k - 2)
    ns = nn + n2
    out = np.zeros((2 * ns, el.n_dofs))
    for c in range(2):
        out[c * ns:c * ns + nn, c * nn:(c + 1) * nn] = np.eye(nn)
        out[c * ns + nn:(c + 1) * ns] = el.M[c * n2:(c + 1) * n2] \
            / el.area
    return out

# ----------------------------------------------------------------------
# exact solutions (step 16b); domain: the unit square
# ----------------------------------------------------------------------
class StreamVelocity:
    """``u = (d_y psi, -d_x psi)``, ``psi = s(x) s(y)``, ``s = sin^2(pi t)``.

    Divergence free, zero on the boundary of the unit square.
    """

    name = "stream"

    @staticmethod
    def _s(t, n):
        pi = np.pi
        if n == 0:
            return np.sin(pi * t) ** 2
        if n == 1:
            return pi * np.sin(2 * pi * t)
        if n == 2:
            return 2 * pi ** 2 * np.cos(2 * pi * t)
        return -4 * pi ** 3 * np.sin(2 * pi * t)

    def value(self, x) -> np.ndarray:
        """``(m, 2)``."""
        s = self._s
        a, b = x[:, 0], x[:, 1]
        return np.column_stack([s(a, 0) * s(b, 1), -s(a, 1) * s(b, 0)])

    def gradient(self, x) -> np.ndarray:
        """``g[:, c, i] = d_i u_c``, shape ``(m, 2, 2)``."""
        s = self._s
        a, b = x[:, 0], x[:, 1]
        g = np.empty((len(x), 2, 2))
        g[:, 0, 0] = s(a, 1) * s(b, 1)
        g[:, 0, 1] = s(a, 0) * s(b, 2)
        g[:, 1, 0] = -s(a, 2) * s(b, 0)
        g[:, 1, 1] = -s(a, 1) * s(b, 1)
        return g

    def laplacian(self, x) -> np.ndarray:
        """``(m, 2)``."""
        s = self._s
        a, b = x[:, 0], x[:, 1]
        return np.column_stack([
            s(a, 2) * s(b, 1) + s(a, 0) * s(b, 3),
            -s(a, 3) * s(b, 0) - s(a, 1) * s(b, 2)])


class ZeroVelocity:
    """``u = 0`` (hydrostatic problems)."""

    name = "zero"

    def value(self, x) -> np.ndarray:
        """``(m, 2)``."""
        return np.zeros((len(x), 2))

    def gradient(self, x) -> np.ndarray:
        """``(m, 2, 2)``."""
        return np.zeros((len(x), 2, 2))

    def laplacian(self, x) -> np.ndarray:
        """``(m, 2)``."""
        return np.zeros((len(x), 2))


class SinePressure:
    """``p = A sin(2 pi x) cos(2 pi y)``, zero mean on the unit square."""

    def __init__(self, amplitude: float = 1.0) -> None:
        self.amplitude = float(amplitude)
        self.name = f"sine(A={self.amplitude:g})"

    def value(self, x) -> np.ndarray:
        """``(m,)``."""
        a = 2 * np.pi
        return self.amplitude * np.sin(a * x[:, 0]) * np.cos(a * x[:, 1])

    def gradient(self, x) -> np.ndarray:
        """``(m, 2)``."""
        a = 2 * np.pi
        c = self.amplitude * a
        return np.column_stack([
            c * np.cos(a * x[:, 0]) * np.cos(a * x[:, 1]),
            -c * np.sin(a * x[:, 0]) * np.sin(a * x[:, 1])])


class PolynomialPressure:
    """``p = A (x^d + y^d - 2/(d+1))``, zero mean on the unit square."""

    def __init__(self, degree: int = 1, amplitude: float = 1.0) -> None:
        self.degree = int(degree)
        if self.degree < 1:
            raise ValueError("need degree >= 1")
        self.amplitude = float(amplitude)
        self.name = f"poly(d={self.degree}, A={self.amplitude:g})"

    def value(self, x) -> np.ndarray:
        """``(m,)``."""
        d = self.degree
        return self.amplitude * (x[:, 0] ** d + x[:, 1] ** d
                                 - 2.0 / (d + 1))

    def gradient(self, x) -> np.ndarray:
        """``(m, 2)``."""
        d = self.degree
        return self.amplitude * d * np.column_stack(
            [x[:, 0] ** (d - 1), x[:, 1] ** (d - 1)])


class StokesProblem:
    """``-nu Lap u + grad p = f``, ``div u = 0``, ``u = g`` on the boundary.

    Parameters
    ----------
    velocity : StreamVelocity or ZeroVelocity (or any object with
        ``value``, ``gradient``, ``laplacian``)
    pressure : SinePressure or PolynomialPressure (``value``,
        ``gradient``); its mean on the domain must be zero.
    nu : float
        Viscosity.
    """

    def __init__(self, velocity, pressure, nu: float = 1.0) -> None:
        if nu <= 0.0:
            raise ValueError("need nu > 0")
        self.velocity = velocity
        self.pressure = pressure
        self.nu = float(nu)

    def f(self, x) -> np.ndarray:
        """Body force, ``(m, 2)``."""
        return -self.nu * self.velocity.laplacian(x) \
            + self.pressure.gradient(x)

    def g_dirichlet(self, x) -> np.ndarray:
        """Boundary velocity, ``(m, 2)``."""
        return self.velocity.value(x)


# ----------------------------------------------------------------------
# global solver
# ----------------------------------------------------------------------
METHODS = ("divfree", "componentwise")
LOADS_CW = ("low", "enhanced")


@dataclass
class StokesSolution:
    """Discrete velocity and pressure.

    ``u``: global velocity unknowns; ``p``: pressure coefficients, region
    ``r`` at ``p[r n_p : (r + 1) n_p]`` (scaled monomials of degree
    ``k - 1``, or the constant if ``reduced``).
    """

    mesh: object
    k: int
    method: str
    nu: float
    u: np.ndarray
    p: np.ndarray
    n_nodes: int
    residual: float = 0.0
    options: dict = field(default_factory=dict)
    info: dict = field(default_factory=dict)

    @property
    def n_p(self) -> int:
        """Pressure unknowns per region."""
        return len(self.p) // self.mesh.n_region()

    def element(self, region: int):
        """Local element of a region."""
        if self.method == "divfree":
            return DivFreeLocalElement(self.mesh, region, self.k, self.nu)
        return ComponentwiseStokesElement(
            self.mesh, region, self.k, self.nu,
            self.options.get("consistency", "gradient"))

    def local_to_global(self, region: int) -> np.ndarray:
        """Global velocity indices of the (full) local unknowns."""
        if "_gdofs" not in self.info:
            self.info["_gdofs"] = GlobalDofs(self.mesh, self.k)
        return _velocity_map(self.info["_gdofs"], self.method, region,
                             self.options.get("reduced", False))

    def local_velocity(self, region: int) -> np.ndarray:
        """All local velocity unknowns of a region (reduced: expanded)."""
        loc = self.u[self.local_to_global(region)]
        if self.method == "divfree" and self.options.get("reduced"):
            return self.element(region).reduction_matrix @ loc
        return loc

    def local_pressure(self, region: int) -> np.ndarray:
        """Pressure coefficients of a region."""
        n = self.n_p
        return self.p[region * n:(region + 1) * n]


def _nodal_count(mesh, k: int) -> int:
    return mesh.n_vertex() + (k - 1) * mesh.n_face()


def _velocity_map(gd: GlobalDofs, method: str, region: int,
                  reduced: bool = False) -> np.ndarray:
    """Global velocity indices of the local unknowns of a region."""
    mesh, k = gd.mesh, gd.k
    g = gd.local_to_global(region)
    if method == "componentwise":
        return np.concatenate([g, g + gd.n_dofs])
    nn = _nodal_count(mesh, k)
    nloc = LocalDofs(mesh, region, k).n_nodes
    gn = g[:nloc]
    n3 = (k - 1) * (k - 2) // 2
    ni = n3 if reduced else n3 + n_poly(k - 1) - 1
    inner = 2 * nn + region * ni + np.arange(ni)
    return np.concatenate([gn, gn + nn, inner])


def _velocity_size(mesh, k: int, method: str, reduced: bool) -> int:
    if method == "componentwise":
        return 2 * GlobalDofs(mesh, k).n_dofs
    n3 = (k - 1) * (k - 2) // 2
    ni = n3 if reduced else n3 + n_poly(k - 1) - 1
    return 2 * _nodal_count(mesh, k) + mesh.n_region() * ni


def boundary_velocity_dofs(mesh, k: int, method: str) -> np.ndarray:
    """Global velocity indices of the nodal unknowns on the boundary."""
    gd = GlobalDofs(mesh, k)
    nodes = gd.boundary_dofs()
    shift = gd.n_dofs if method == "componentwise" else \
        _nodal_count(mesh, k)
    return nodes, np.concatenate([nodes, nodes + shift])


def solve_saddle(systems, n_u: int, n_p: int, fixed, fixed_values,
                 mean_row=None):
    """Assemble and solve the velocity-pressure system.

    Parameters
    ----------
    systems : iterable of ``(gu, gp, ke, be, fe)``
        Global velocity and pressure indices, local stiffness, local
        divergence matrix (``b(v, q)``, shape ``(len(gp), len(gu))``),
        local load.
    n_u, n_p : int
        Global velocity and pressure sizes.
    fixed, fixed_values : arrays
        Velocity unknowns with prescribed values.
    mean_row : ndarray, optional
        ``int_Omega p_h`` as a row on the pressure unknowns; with it the
        pressure mean is set to zero by a Lagrange multiplier.

    Returns
    -------
    u, p, residual, info
    """
    ru, cu, vu, rb, cb, vb = [], [], [], [], [], []
    F = np.zeros(n_u)  # noqa: N806
    for gu, gp, ke, be, fe in systems:
        ru.append(np.repeat(gu, len(gu)))
        cu.append(np.tile(gu, len(gu)))
        vu.append(np.asarray(ke).ravel())
        rb.append(np.repeat(gp, len(gu)))
        cb.append(np.tile(gu, len(gp)))
        vb.append(np.asarray(be).ravel())
        np.add.at(F, gu, fe)
    A = sp.coo_matrix((np.concatenate(vu), (np.concatenate(ru),  # noqa: N806
                                             np.concatenate(cu))),
                      shape=(n_u, n_u)).tocsr()
    B = sp.coo_matrix((np.concatenate(vb), (np.concatenate(rb),  # noqa: N806
                                             np.concatenate(cb))),
                      shape=(n_p, n_u)).tocsr()
    u = np.zeros(n_u)
    fixed = np.asarray(fixed, dtype=np.int64)
    u[fixed] = fixed_values
    free = np.setdiff1d(np.arange(n_u), fixed)
    a_ff = A[free][:, free]
    b_f = B[:, free]
    rhs_u = F[free] - A[free][:, fixed] @ u[fixed]
    rhs_p = -B[:, fixed] @ u[fixed]
    blocks = [[a_ff, b_f.T], [b_f, None]]
    rhs = [rhs_u, rhs_p]
    if mean_row is not None:
        c = sp.csr_matrix(np.asarray(mean_row, dtype=float)[None, :])
        blocks = [[a_ff, b_f.T, None], [b_f, None, c.T],
                  [None, c, None]]
        rhs.append(np.zeros(1))
    K = sp.bmat(blocks, format="csc")  # noqa: N806
    rhs = np.concatenate(rhs)
    sol = spla.spsolve(K, rhs)
    nf = len(free)
    u[free] = sol[:nf]
    p = sol[nf:nf + n_p]
    nrm = np.linalg.norm(rhs)
    res = float(np.linalg.norm(K @ sol - rhs))
    info = dict(n_velocity=n_u, n_pressure=n_p, n_unknowns=K.shape[0],
                n_free_velocity=nf, nnz=int(K.nnz))
    return u, p, (res / nrm if nrm > 0 else res), info


def stokes_local_systems(mesh, k: int, problem, method: str, *,
                         tau: float = 1.0, consistency: str = "gradient",
                         load: str = "low", reduced: bool = False,
                         quad_degree: int | None = None):
    """Local systems ``(gu, gp, ke, be, fe)``, region by region."""
    n_pl = 1 if reduced else n_poly(k - 1)
    gd = GlobalDofs(mesh, k)
    for r in range(mesh.n_region()):
        gu = _velocity_map(gd, method, r, reduced)
        gp = r * n_pl + np.arange(n_pl)
        if method == "divfree":
            el = DivFreeLocalElement(mesh, r, k, problem.nu)
            ke = el.stiffness(tau)
            be = el.divergence_matrix()
            fe = el.load(problem.f, quad_degree)
            if reduced:
                rm = el.reduction_matrix
                ke, be, fe = rm.T @ ke @ rm, (be @ rm)[:1], rm.T @ fe
        else:
            el = ComponentwiseStokesElement(mesh, r, k, problem.nu,
                                            consistency)
            ke = el.stiffness(tau)
            be = el.divergence_matrix()
            fe = el.load(problem.f, load, quad_degree)
        yield gu, gp, ke, be, fe


def pressure_mean_row(mesh, k: int, reduced: bool = False) -> np.ndarray:
    """``int_E m_a`` for every region and pressure coefficient."""
    n_pl = 1 if reduced else n_poly(k - 1)
    row = np.zeros(mesh.n_region() * n_pl)
    for r in range(mesh.n_region()):
        m = ScaledMonomials.from_region(mesh, r, max(k - 1, 1))
        h = gram_matrix(m, mesh.coords[mesh.get_regn_vrtx(r)])
        row[r * n_pl:(r + 1) * n_pl] = h[0, :n_pl]
    return row


def solve_stokes(mesh, k: int, problem, *, method: str = "divfree",
                 tau: float = 1.0, consistency: str = "gradient",
                 load: str = "low", reduced: bool = False,
                 quad_degree: int | None = None) -> StokesSolution:
    """Solve the Stokes problem with Dirichlet data on the whole boundary.

    Parameters
    ----------
    method : {"divfree", "componentwise"}
    tau : float
        Factor of the stabilizing term.
    consistency : {"gradient", "nabla"}
        Componentwise method only.
    load : {"low", "enhanced"}
        Componentwise method only; the divergence-free method uses
        ``Pi^0_{k-2}``.
    reduced : bool
        Divergence-free method only: reduced problem of Proposition
        22.11 (divergence constant on each element, piecewise constant
        pressure).

    The pressure mean is set to zero by a Lagrange multiplier.
    """
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, "
                         f"got {method!r}")
    if load not in LOADS_CW:
        raise ValueError(f"load must be one of {LOADS_CW}, got {load!r}")
    if reduced and method != "divfree":
        raise ValueError("reduced applies to the divergence-free method")
    if method == "divfree" and k < 2:
        raise ValueError("the divergence-free space needs k >= 2")
    n_u = _velocity_size(mesh, k, method, reduced)
    n_pl = 1 if reduced else n_poly(k - 1)
    n_p = mesh.n_region() * n_pl
    nodes, fixed = boundary_velocity_dofs(mesh, k, method)
    g = problem.g_dirichlet(GlobalDofs(mesh, k).node_coords[nodes])
    u, p, res, info = solve_saddle(
        stokes_local_systems(mesh, k, problem, method, tau=tau,
                             consistency=consistency, load=load,
                             reduced=reduced, quad_degree=quad_degree),
        n_u, n_p, fixed, np.concatenate([g[:, 0], g[:, 1]]),
        pressure_mean_row(mesh, k, reduced))
    opts = dict(tau=tau, consistency=consistency, load=load,
                reduced=reduced)
    return StokesSolution(mesh, k, method, problem.nu, u, p,
                          _nodal_count(mesh, k), res, opts, info)


# ----------------------------------------------------------------------
# errors
# ----------------------------------------------------------------------
@dataclass
class StokesErrorRecord:
    """Errors of one Stokes run.

    - ``h1``: ``||grad u - grad Pi^nabla_k u_h||``;
    - ``l2``: ``||u - Pi^nabla_k u_h||``;
    - ``pressure``: ``||p - p_h||``;
    - ``div``: ``||div u_h||`` for the divergence-free method (exact),
      ``||div Pi^nabla_k u_h||`` for the componentwise method.

    The relative errors divide by the norm of the exact field; for a
    zero velocity the absolute value is repeated.
    """

    method: str
    k: int
    nu: float
    n_region: int
    n_velocity: int
    n_pressure: int
    n_unknowns: int
    h_max: float
    residual: float
    h1_abs: float
    h1_rel: float
    l2_abs: float
    l2_rel: float
    pressure_abs: float
    pressure_rel: float
    div: float

    def as_dict(self) -> dict:
        """Return the record as a dictionary."""
        return asdict(self)


def _projected_field(el, uh):
    """Componentwise coefficients of ``Pi^nabla_k u_h`` in ``[P_k]^2``."""
    if isinstance(el, DivFreeLocalElement):
        return el.pi_star @ uh
    n = el.n_scalar
    ps = el.scalar.pi_nabla_star
    t = el.scalar.basis.T
    return np.concatenate([t @ (ps @ uh[:n]), t @ (ps @ uh[n:])])


def compute_stokes_errors(sol: StokesSolution, problem,
                          quad_degree: int | None = None
                          ) -> StokesErrorRecord:
    """Errors of a discrete solution against the exact solution."""
    mesh, k = sol.mesh, sol.k
    deg = 2 * k + 4 if quad_degree is None else int(quad_degree)
    acc = dict(e1=0.0, n1=0.0, e0=0.0, n0=0.0, ep=0.0, np_=0.0, dv=0.0)
    npk = n_poly(k)
    for r in range(mesh.n_region()):
        el = sol.element(r)
        x, w = region_rule(mesh, r, deg)
        uh = sol.local_velocity(r)
        coef = _projected_field(el, uh)
        m = el.monomials
        vals = m.values(x)
        grads = m.gradients(x)
        u0 = np.column_stack([vals @ coef[:npk], vals @ coef[npk:]])
        g0 = np.stack([np.einsum("pas,a->ps", grads, coef[:npk]),
                       np.einsum("pas,a->ps", grads, coef[npk:])], axis=1)
        u = problem.velocity.value(x)
        g = problem.velocity.gradient(x)
        acc["e1"] += w @ ((g - g0) ** 2).sum(axis=(1, 2))
        acc["n1"] += w @ (g ** 2).sum(axis=(1, 2))
        acc["e0"] += w @ ((u - u0) ** 2).sum(axis=1)
        acc["n0"] += w @ (u ** 2).sum(axis=1)
        pc = sol.local_pressure(r)
        ph = vals[:, :len(pc)] @ pc
        pe = problem.pressure.value(x)
        acc["ep"] += w @ (pe - ph) ** 2
        acc["np_"] += w @ pe ** 2
        if sol.method == "divfree":
            dv = vals[:, :n_poly(k - 1)] @ (el.div_star @ uh)
        else:
            dv = g0[:, 0, 0] + g0[:, 1, 1]
        acc["dv"] += w @ dv ** 2

    def pair(e, nrm):
        a = float(np.sqrt(acc[e]))
        b = float(np.sqrt(acc[nrm]))
        return a, (a / b if b > 0 else a)

    return StokesErrorRecord(
        sol.method, k, sol.nu, mesh.n_region(), sol.info["n_velocity"],
        sol.info["n_pressure"], sol.info["n_unknowns"],
        float(mesh.h_max()), float(sol.residual),
        *pair("e1", "n1"), *pair("e0", "n0"), *pair("ep", "np_"),
        float(np.sqrt(acc["dv"])))


def write_stokes_csv(path, records) -> None:
    """Write ``StokesErrorRecord`` objects to a CSV file."""
    names = list(StokesErrorRecord.__dataclass_fields__)
    with open(path, "w") as out:
        out.write(",".join(names) + "\n")
        for r in records:
            d = r.as_dict()
            out.write(",".join(repr(d[n]) if isinstance(d[n], float)
                               else str(d[n]) for n in names) + "\n")
