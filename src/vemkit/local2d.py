"""Local matrices and projections of the 2D virtual element of degree k.

Notation of the book (Chapters 3-5) and of the C++ class ``VEM_Region``:

- ``D`` (``ndof x npoly``): degrees of freedom of the scaled monomials;
- ``B`` (``npoly x ndof``): right-hand side of the energy projection
  (``eq:green-projection-k``, ``eq:edge-term-gl``), first row replaced
  by the condition that fixes the constant
  (``eq:constant-condition-k``);
- ``G = B D`` (``npoly x npoly``);
- ``pi_nabla_star = G^{-1} B`` and ``pi_nabla = D pi_nabla_star``: the
  energy projection in the monomial basis and in the dof basis;
- ``H`` (``npoly x npoly``): ``int_E m_alpha m_beta``;
- ``C`` (``npoly x ndof``): ``int_E phi_j m_alpha`` in the enhanced space
  (moments for ``|alpha| <= k-2``, ``H pi_nabla_star`` otherwise);
- ``pi_zero_star = H^{-1} C`` and ``pi_zero = D pi_zero_star``: the
  enhanced ``L^2`` projection.
"""

from __future__ import annotations

from functools import cached_property

import numpy as np

from .dofs import LocalDofs
from .polynomials import ScaledMonomials, n_poly
from .quadrature import gram_matrix, stiffness_gram

__all__ = ["CONSTANT_CONDITIONS", "LocalElement"]

CONSTANT_CONDITIONS = ("vertex_average", "boundary_mean")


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
    """

    def __init__(self, mesh, region: int, k: int,
                 constant: str = "vertex_average") -> None:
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
        self.basis = ScaledMonomials.from_region(mesh, region, self.k)
        self.area = float(mesh.get_regn_measure(region))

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
    def H(self) -> np.ndarray:  # noqa: N802
        """``H[a, b] = int_E m_a m_b``."""
        return gram_matrix(self.basis, self.dofs.vertex_coords)

    @cached_property
    def D(self) -> np.ndarray:  # noqa: N802
        """Degrees of freedom of the scaled monomials."""
        dofs = self.dofs
        d = np.empty((dofs.n_dofs, self.n_poly))
        d[:dofs.n_nodes] = self.basis.values(dofs.node_coords)
        ni = dofs.n_interior
        d[dofs.n_nodes:] = self.H[:ni] / self.area
        return d

    def _constant_row(self) -> np.ndarray:
        """Coefficients of the constant-fixing functional on the dofs."""
        dofs = self.dofs
        row = np.zeros(dofs.n_dofs)
        n = dofs.n_vertex
        if self.k >= 2:
            row[dofs.n_nodes] = 1.0                 # cell mean, alpha = 0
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
            lap = basis.laplacian_matrix()               # (npoly2, npoly)
            b[:, dofs.interior_dofs()] -= self.area * lap.T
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
        g = stiffness_gram(self.basis, self.dofs.vertex_coords)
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
        """``int_E phi_j m_a`` in the enhanced space."""
        dofs = self.dofs
        ni = dofs.n_interior
        c = np.zeros((self.n_poly, dofs.n_dofs))
        c[:ni, dofs.interior_dofs()] = self.area * np.eye(ni)
        c[ni:] = (self.H @ self.pi_nabla_star)[ni:]
        return c

    @cached_property
    def pi_zero_star(self) -> np.ndarray:
        """Enhanced ``L^2`` projection in the monomial basis, ``H^{-1} C``."""
        return np.linalg.solve(self.H, self.C)

    @cached_property
    def pi_zero(self) -> np.ndarray:
        """Enhanced ``L^2`` projection in the dof basis."""
        return self.D @ self.pi_zero_star

    def degree_slice(self, degree: int) -> slice:
        """Coefficients of the monomials of degree at most ``degree``."""
        return slice(0, n_poly(degree))
