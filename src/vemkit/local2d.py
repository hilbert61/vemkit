"""Local matrices and projections of the 2D virtual element of degree k.

Notation of the book (Chapters 3-5) and of the C++ class ``VEM_Region``.
The polynomial basis ``p`` of the projections is the scaled monomials
(default) or the orthonormal basis (``projection_basis``); the interior
moments are taken against the scaled monomials of degree ``k - 2``
(default) or the orthonormal basis of ``P_{k-2}`` (``moment_basis``).

- ``D`` (``ndof x npoly``): degrees of freedom of the basis ``p``;
- ``B`` (``npoly x ndof``): right-hand side of the energy projection
  (``eq:green-projection-k``, ``eq:edge-term-gl``), first row replaced
  by the condition that fixes the constant
  (``eq:constant-condition-k``);
- ``G = B D`` (``npoly x npoly``);
- ``pi_nabla_star = G^{-1} B`` and ``pi_nabla = D pi_nabla_star``: the
  energy projection in the basis ``p`` and in the dof basis;
- ``H`` (``npoly x npoly``): ``int_E p_alpha p_beta``;
- ``C`` (``npoly x ndof``): ``int_E phi_j p_alpha`` in the enhanced space
  (moments of degree ``<= k-2``, those of ``Pi^nabla phi_j`` against the
  monomials of degree ``k-1`` and ``k`` otherwise);
- ``pi_zero_star = H^{-1} C`` and ``pi_zero = D pi_zero_star``: the
  enhanced ``L^2`` projection.

Local forms (``stiffness``, ``mass``, ``load``):

- ``K = pi_nabla_star^T G~ pi_nabla_star + tau (I - P)^T S0 (I - P)``
  (``eq:discrete-form-k``), with ``P = pi_nabla`` (default) or
  ``pi_zero`` (C++ code) and ``S0`` from ``vemkit.stabilization``;
- ``M = pi_zero_star^T H pi_zero_star + tau |E| (I - pi_zero)^T
  (I - pi_zero)``;
- ``F_i = int_E f Pi^0_k phi_i = (pi_zero_star^T int_E f m)_i``.
"""

from __future__ import annotations

from functools import cached_property

import numpy as np

from .dofs import LocalDofs, dof_values
from .polynomials import (
    ScaledMonomials,
    TransformedBasis,
    n_poly,
    orthonormalize,
)
from .quadrature import gram_matrix, region_rule, stiffness_gram
from .stabilization import consistency_matrix, stabilizing_term

__all__ = ["BASES", "CONSTANT_CONDITIONS", "LocalElement"]

CONSTANT_CONDITIONS = ("vertex_average", "boundary_mean")
BASES = ("monomial", "orthonormal")


class LocalElement:
    """Local virtual element of degree ``k`` on one region.

    Parameters
    ----------
    mesh : meshmanager.Mesh2D
    region : int
    k : int
        Degree, ``k >= 1``.
    constant : {"vertex_average", "boundary_mean"}
        Condition that fixes the constant of the energy projection for
        ``k = 1`` (book, ``eq:constant-condition-k`` and the remark on
        the constant condition in Section 4.4). For ``k >= 2`` the cell
        mean is always used and only the default is accepted.
    moment_basis : {"monomial", "orthonormal"}
        Polynomials of the interior moments (D3): the scaled monomials
        of degree ``k - 2`` (default) or the basis of ``P_{k-2}``
        orthonormal for ``(1/|E|) int_E p q`` (modified Gram-Schmidt
        twice). Changes the stabilization and the discrete solution.
    projection_basis : {"monomial", "orthonormal"}
        Basis of ``P_k`` in which the projections are written (``basis``,
        ``D``, ``B``, ``G``, ``H``, ``C``, ``pi_*_star``). Changes only
        the round-off.
    """

    def __init__(self, mesh, region: int, k: int,
                 constant: str = "vertex_average",
                 moment_basis: str = "monomial",
                 projection_basis: str = "monomial") -> None:
        for name, val in (("moment_basis", moment_basis),
                          ("projection_basis", projection_basis)):
            if val not in BASES:
                raise ValueError(f"{name} must be one of {BASES}, "
                                 f"got {val!r}")
        if constant not in CONSTANT_CONDITIONS:
            raise ValueError(f"constant must be one of "
                             f"{CONSTANT_CONDITIONS}, got {constant!r}")
        if k >= 2 and constant != "vertex_average":
            raise ValueError("for k >= 2 the constant is fixed by the "
                             "cell mean; 'boundary_mean' applies to k = 1")
        self.mesh = mesh
        self.region = int(region)
        self.dofs = LocalDofs(mesh, region, k)
        self.k = self.dofs.k
        self.constant = constant
        self.moment_basis = moment_basis
        self.projection_basis = projection_basis
        self.monomials = ScaledMonomials.from_region(mesh, region, self.k)
        self.area = float(mesh.get_regn_measure(region))
        self.basis = TransformedBasis(
            self.monomials, self.orthonormal_transform
            if projection_basis == "orthonormal" else None)

    @property
    def n_dofs(self) -> int:
        """Number of local degrees of freedom."""
        return self.dofs.n_dofs

    @property
    def n_poly(self) -> int:
        """Dimension of ``P_k``."""
        return self.basis.n_poly

    # ------------------------------------------------------------------
    # polynomial matrices
    # ------------------------------------------------------------------
    @cached_property
    def H_monomials(self) -> np.ndarray:  # noqa: N802
        """``int_E m_a m_b`` for the scaled monomials."""
        return gram_matrix(self.monomials, self.dofs.vertex_coords)

    @cached_property
    def orthonormal_transform(self) -> np.ndarray:
        """``U`` with ``(1/|E|) U^T H_monomials U = I`` (MGS twice).

        Upper triangular: the first ``n_poly(d)`` columns span ``P_d``.
        """
        return orthonormalize(self.H_monomials / self.area, "mgs2")

    @cached_property
    def moment_transform(self) -> np.ndarray:
        """``S`` (``n_interior x n_interior``): the moment polynomials.

        The interior dofs are ``(1/|E|) int_E v q_b`` with
        ``q_b = sum_a S[a, b] m_a``; ``S = I`` for the scaled monomials,
        the leading block of ``orthonormal_transform`` otherwise.
        """
        ni = self.dofs.n_interior
        if self.moment_basis == "monomial":
            return np.eye(ni)
        return self.orthonormal_transform[:ni, :ni].copy()

    @cached_property
    def _monomial_moments(self) -> np.ndarray:
        """``int_E v m_a`` (``|a| <= k - 2``) from the interior dofs.

        Shape ``(n_interior, n_dofs)``: ``|E| S^{-T}`` on the interior
        columns.
        """
        dofs = self.dofs
        out = np.zeros((dofs.n_interior, dofs.n_dofs))
        if dofs.n_interior:
            out[:, dofs.interior_dofs()] = self.area * np.linalg.inv(
                self.moment_transform).T
        return out

    @cached_property
    def H(self) -> np.ndarray:  # noqa: N802
        """``H[a, b] = int_E p_a p_b`` in the projection basis."""
        t = self.basis.T
        return t.T @ self.H_monomials @ t

    @cached_property
    def D(self) -> np.ndarray:  # noqa: N802
        """Degrees of freedom of the projection basis."""
        dofs = self.dofs
        d = np.empty((dofs.n_dofs, self.n_poly))
        d[:dofs.n_nodes] = self.basis.values(dofs.node_coords)
        ni = dofs.n_interior
        d[dofs.n_nodes:] = self.moment_transform.T @ \
            (self.H_monomials[:ni] @ self.basis.T) / self.area
        return d

    def _constant_row(self) -> np.ndarray:
        """Coefficients of the constant-fixing functional on the dofs."""
        dofs = self.dofs
        row = np.zeros(dofs.n_dofs)
        n = dofs.n_vertex
        if self.k >= 2:                             # cell mean
            row[:] = self._monomial_moments[0] / self.area
        elif self.constant == "vertex_average":
            row[:n] = 1.0 / n
        else:                                       # boundary mean
            v = dofs.vertex_coords
            lengths = np.linalg.norm(np.roll(v, -1, axis=0) - v, axis=1)
            row[:n] = 0.5 * (lengths + np.roll(lengths, 1)) / lengths.sum()
        return row

    @cached_property
    def B(self) -> np.ndarray:  # noqa: N802
        """Right-hand side of the energy projection.

        Rows ``1 ..``: ``int_E grad m_a . grad phi_j`` by Green's formula
        (Gauss-Lobatto on the edges, exact; ``-|E|`` times the Laplacian
        matrix on the moments). Row 0: the constant condition.
        """
        dofs, basis = self.dofs, self.basis
        b = np.zeros((self.n_poly, dofs.n_dofs))
        for e in range(dofs.n_vertex):
            pts, w, idx = dofs.edge_rule(e)
            t = pts[-1] - pts[0]
            normal = np.array([t[1], -t[0]]) / np.linalg.norm(t)
            dn = basis.gradients(pts) @ normal          # (k + 1, npoly)
            b[:, idx] += (w[:, None] * dn).T
        if self.k >= 2:
            # -int_E v Lap p_a, Lap p_a in P_{k-2} (monomial coefficients)
            lap = self.monomials.laplacian_matrix() @ basis.T
            b -= lap.T @ self._monomial_moments
        b[0] = self._constant_row()
        return b

    @cached_property
    def G(self) -> np.ndarray:  # noqa: N802
        """``G = B D``."""
        return self.B @ self.D

    @cached_property
    def G_exact(self) -> np.ndarray:  # noqa: N802
        """``int_E grad m_a . grad m_b`` with row 0 = constant condition.

        Computed directly from the polygon integrals; equal to ``G`` up
        to round-off (used as a check).
        """
        t = self.basis.T
        g = t.T @ stiffness_gram(self.monomials, self.dofs.vertex_coords) @ t
        g[0] = self._constant_row() @ self.D
        return g

    @cached_property
    def pi_nabla_star(self) -> np.ndarray:
        """Energy projection in the monomial basis, ``G^{-1} B``."""
        return np.linalg.solve(self.G, self.B)

    @cached_property
    def pi_nabla(self) -> np.ndarray:
        """Energy projection in the dof basis, ``D G^{-1} B``."""
        return self.D @ self.pi_nabla_star

    @cached_property
    def C(self) -> np.ndarray:  # noqa: N802
        """``int_E phi_j p_a`` in the enhanced space.

        The enhancement prescribes the moments against the scaled
        monomials of degree ``k - 1`` and ``k`` (those of
        ``Pi^nabla phi_j``); the result is rewritten in the projection
        basis, so the enhanced space does not depend on the basis.
        """
        ni = self.dofs.n_interior
        t = self.basis.T
        cm = np.empty((self.n_poly, self.n_dofs))
        cm[:ni] = self._monomial_moments
        cm[ni:] = (self.H_monomials @ t @ self.pi_nabla_star)[ni:]
        return t.T @ cm

    @cached_property
    def pi_zero_star(self) -> np.ndarray:
        """Enhanced ``L^2`` projection in the monomial basis, ``H^{-1} C``."""
        return np.linalg.solve(self.H, self.C)

    @cached_property
    def pi_zero(self) -> np.ndarray:
        """Enhanced ``L^2`` projection in the dof basis."""
        return self.D @ self.pi_zero_star

    def dof_values(self, func, quad_degree: int | None = None
                   ) -> np.ndarray:
        """Degrees of freedom of a function, in this element's moments.

        As ``vemkit.dofs.dof_values``, with the interior moments taken
        against the moment basis (``moment_basis``).
        """
        out = dof_values(func, self.mesh, self.region, self.k, quad_degree)
        n = self.dofs.n_nodes
        out[n:] = self.moment_transform.T @ out[n:]
        return out

    def degree_slice(self, degree: int) -> slice:
        """Coefficients of the monomials of degree at most ``degree``."""
        return slice(0, n_poly(degree))

    # ------------------------------------------------------------------
    # local forms
    # ------------------------------------------------------------------
    def consistency(self) -> np.ndarray:
        """``int_E grad Pi phi_i . grad Pi phi_j`` (first term of K)."""
        return consistency_matrix(self)

    def stiffness(self, stab: str = "dofi", projector: str = "nabla",
                  tau: float = 1.0, floor: float = 1.0) -> np.ndarray:
        """Local stiffness matrix of the Laplacian.

        Parameters
        ----------
        stab : {"dofi", "diagonal", "boundary"}
            Stabilization (``vemkit.stabilization``).
        projector : {"nabla", "zero"}
            Projection in the stabilizing term: ``I - Pi^nabla``
            (default, "Basic principles") or ``I - Pi^0`` (C++ code).
        tau : float
            Factor of the stabilizing term (C++: ``uR = 1``).
        floor : float
            Floor of the diagonal for ``stab="diagonal"``.

        Returns
        -------
        ndarray, shape (n_dofs, n_dofs)
        """
        return self.consistency() + tau * stabilizing_term(
            self, stab, projector, floor)

    def mass(self, tau: float = 1.0) -> np.ndarray:
        """Local mass matrix (enhanced ``L^2`` projection).

        ``pi_zero_star^T H pi_zero_star + tau |E| (I - pi_zero)^T
        (I - pi_zero)``; the stabilization is the Euclidean product of
        the dofs scaled by the area (book, Section 11.6).
        """
        p = self.pi_zero_star
        return p.T @ self.H @ p + tau * self.area * stabilizing_term(
            self, "dofi", "zero")

    def load(self, f, quad_degree: int | None = None) -> np.ndarray:
        """Local load vector ``int_E f Pi^0_k phi_i``.

        Parameters
        ----------
        f : callable
            ``f(points)`` with ``points`` of shape ``(m, 2)``.
        quad_degree : int, optional
            Degree of the centroid sub-triangle rule (default
            ``2 k + 4``); exact when ``f`` is a polynomial of degree at
            most ``quad_degree - k``.

        Returns
        -------
        ndarray, shape (n_dofs,)
        """
        deg = 2 * self.k + 4 if quad_degree is None else int(quad_degree)
        x, w = region_rule(self.mesh, self.region, deg)
        moments = (w * np.asarray(f(x), dtype=float)) @ \
            self.basis.values(x)
        return self.pi_zero_star.T @ moments
