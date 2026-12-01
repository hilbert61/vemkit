"""Stabilizations of the virtual element bilinear forms.

A stabilization is a symmetric matrix ``S0`` on the local degrees of
freedom. It enters the local forms through ``(I - P)^T S0 (I - P)``,
where ``P`` is the matrix of a projection onto ``P_k`` in the dof basis
(``pi_nabla`` by default, ``pi_zero`` as in the C++ code), so that it
vanishes on the polynomials of degree ``k``.

Kinds of ``S0`` (book, Chapters 3, 4, 7 and 11):

- ``"dofi"``: the identity, i.e. the Euclidean product of the degrees of
  freedom (``eq:stabilization-dofi-k``);
- ``"diagonal"``: ``diag(max(floor, K_ii))`` with the consistency matrix
  ``K`` (the "D-recipe" of Beirao da Veiga, Dassi and Russo);
- ``"boundary"``: ``h_E int_{dE} d_t v d_t w`` (tangential derivatives
  along the boundary, computed exactly from the edge nodes), plus the
  Euclidean product of the interior moments for ``k >= 2``.
"""

from __future__ import annotations

from functools import cache

import numpy as np

from .quadrature import gauss_legendre, gauss_lobatto

__all__ = [
    "PROJECTORS",
    "STABILIZATIONS",
    "consistency_matrix",
    "edge_stiffness_1d",
    "projector_matrix",
    "stabilization_matrix",
    "stabilizing_term",
]

STABILIZATIONS = ("dofi", "diagonal", "boundary")
PROJECTORS = ("nabla", "zero")


def consistency_matrix(el) -> np.ndarray:
    """Consistency part of the local stiffness matrix.

    ``pi_nabla_star^T G~ pi_nabla_star``, where ``G~`` is ``G`` with the
    first row set to zero (C++ ``stiffness_matrix_consistency``); its
    entries are ``int_E grad Pi phi_i . grad Pi phi_j``.
    """
    g = el.G.copy()
    g[0] = 0.0
    p = el.pi_nabla_star
    return p.T @ g @ p


@cache
def edge_stiffness_1d(k: int) -> np.ndarray:
    """One-dimensional stiffness matrix on the Gauss-Lobatto nodes.

    ``int_0^1 l_i'(s) l_j'(s) ds`` for the Lagrange basis on the
    ``k + 1`` Gauss-Lobatto nodes of ``[0, 1]``, computed exactly
    (Gauss-Legendre with ``k`` points for degree ``2k - 2``).
    Returns a read-only array of shape ``(k + 1, k + 1)``.
    """
    nodes, _ = gauss_lobatto(k + 1)
    t = 2.0 * nodes - 1.0
    vander = np.polynomial.legendre.legvander(t, k)        # (k+1, k+1)
    coef = np.linalg.inv(vander)       # columns: Lagrange basis in P_n
    s, w = gauss_legendre(max(k, 1))
    dvals = np.empty((len(s), k + 1))
    for j in range(k + 1):
        dcoef = np.polynomial.legendre.legder(coef[:, j])
        dvals[:, j] = 2.0 * np.polynomial.legendre.legval(2 * s - 1, dcoef)
    out = (dvals * w[:, None]).T @ dvals
    out.setflags(write=False)
    return out


def stabilization_matrix(el, kind: str = "dofi",
                         floor: float = 1.0) -> np.ndarray:
    """Matrix ``S0`` of a stabilization, on the local dofs.

    Parameters
    ----------
    el : LocalElement
    kind : {"dofi", "diagonal", "boundary"}
    floor : float
        Lower bound of the diagonal for ``"diagonal"``: ``S0 =
        diag(max(floor, K_ii))``; ``floor = 0`` gives ``diag(K_ii)``.
    """
    n = el.n_dofs
    if kind == "dofi":
        return np.eye(n)
    if kind == "diagonal":
        return np.diag(np.maximum(floor, np.diag(consistency_matrix(el))))
    if kind == "boundary":
        dofs = el.dofs
        s0 = np.zeros((n, n))
        a1 = edge_stiffness_1d(el.k)
        v = dofs.vertex_coords
        lengths = np.linalg.norm(np.roll(v, -1, axis=0) - v, axis=1)
        for e in range(dofs.n_vertex):
            idx = dofs.edge_dofs(e)
            s0[np.ix_(idx, idx)] += el.basis.h / lengths[e] * a1
        inner = dofs.interior_dofs()
        s0[inner, inner] += 1.0
        return s0
    raise ValueError(f"stab must be one of {STABILIZATIONS}, got {kind!r}")


def projector_matrix(el, projector: str = "nabla") -> np.ndarray:
    """``pi_nabla`` or ``pi_zero`` of the element, in the dof basis."""
    if projector == "nabla":
        return el.pi_nabla
    if projector == "zero":
        return el.pi_zero
    raise ValueError(f"projector must be one of {PROJECTORS}, "
                     f"got {projector!r}")


def stabilizing_term(el, kind: str = "dofi", projector: str = "nabla",
                     floor: float = 1.0) -> np.ndarray:
    """``(I - P)^T S0 (I - P)`` for a stabilization and a projector."""
    q = np.eye(el.n_dofs) - projector_matrix(el, projector)
    return q.T @ stabilization_matrix(el, kind, floor) @ q
