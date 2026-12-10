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

from functools import cached_property

import numpy as np
import scipy.linalg

from .dofs import LocalDofs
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
    "ComponentwiseStokesElement",
    "DivFreeLocalElement",
    "divfree_dimension",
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
