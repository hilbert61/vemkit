"""Load terms of the original virtual element space.

Book, Chapter 3 (Section 3.6), Chapter 4 (Section 4.3) and Chapter 10
(Section 10.3, Lemma 10.7 and Table 10.1).

In the original space the ``L^2`` projection of degree ``k`` is not
computable, and the load term uses what is available:

- ``k = 1``: the mean value of ``f`` times the vertex average of the
  test function, ``F_h(v) = sum_E |E| fbar_E <v>_E`` (``eq:load-k1``);
- ``k >= 2``: the projection onto the polynomials of degree ``k - 2``,
  computed from the interior moments,
  ``F_h(v) = sum_E int_E f Pi^0_{k-2} v`` (``eq:load-original-k``).

The stiffness matrix is the same in the original and in the enhanced
space, because the energy projection is computed from the degrees of
freedom by the same formulas. A solution in the original space is
therefore obtained by changing only the load vector.
"""

from __future__ import annotations

import numpy as np

from .assembly import poisson_local_systems
from .dofs import GlobalDofs
from .local2d import LocalElement
from .quadrature import region_rule
from .solve import DiscreteSolution, solve_local_systems

__all__ = [
    "LOADS",
    "load_vector",
    "original_projection",
    "solve_poisson_load",
]

LOADS = ("enhanced", "original")


def original_projection(el: LocalElement) -> np.ndarray:
    """``Pi^0_{k-2}`` of the basis functions, in the scaled monomials.

    Returns
    -------
    ndarray, shape (n_poly(k - 2), n_dofs)
        Column ``j``: coefficients of ``Pi^0_{k-2} phi_j`` in the scaled
        monomials of degree ``<= k - 2``. Requires ``k >= 2``.
    """
    if el.k < 2:
        raise ValueError("Pi^0_{k-2} requires k >= 2")
    ni = el.dofs.n_interior
    # int_E phi_j m_a (|a| <= k - 2) from the interior dofs
    return np.linalg.solve(el.H_monomials[:ni, :ni], el._monomial_moments)


def load_vector(el: LocalElement, f, kind: str = "enhanced",
                quad_degree: int | None = None) -> np.ndarray:
    """Local load vector of the enhanced or of the original space.

    Parameters
    ----------
    el : LocalElement
    f : callable
        ``f(points)`` with ``points`` of shape ``(m, 2)``.
    kind : {"enhanced", "original"}
        ``"enhanced"``: ``int_E f Pi^0_k phi_i`` (``LocalElement.load``);
        ``"original"``: ``|E| fbar_E / N_E`` on the vertex dofs for
        ``k = 1``, ``int_E f Pi^0_{k-2} phi_i`` for ``k >= 2``.
    quad_degree : int, optional
        Degree of the element rule (default ``2 k + 4``).

    Returns
    -------
    ndarray, shape (n_dofs,)
    """
    if kind not in LOADS:
        raise ValueError(f"kind must be one of {LOADS}, got {kind!r}")
    if kind == "enhanced":
        return el.load(f, quad_degree)
    deg = 2 * el.k + 4 if quad_degree is None else int(quad_degree)
    x, w = region_rule(el.mesh, el.region, deg)
    fx = np.asarray(f(x), dtype=float)
    out = np.zeros(el.n_dofs)
    if el.k == 1:
        n = el.dofs.n_vertex
        out[:n] = (w @ fx) / n          # |E| fbar_E / N_E
        return out
    ni = el.dofs.n_interior
    fm = (w * fx) @ el.monomials.values(x)[:, :ni]  # int_E f m_a
    return original_projection(el).T @ fm


def solve_poisson_load(mesh, k: int, problem, *, load: str = "enhanced",
                       stab: str = "dofi", projector: str = "nabla",
                       tau: float = 1.0, floor: float = 1.0,
                       quad_degree: int | None = None) -> DiscreteSolution:
    """Solve ``-Delta u = f`` with the chosen load term.

    The stiffness matrix is ``LocalElement.stiffness`` in both cases;
    only the load vector depends on ``load``. With
    ``load="enhanced"`` the result equals ``solve_poisson``.

    Returns
    -------
    DiscreteSolution
        ``options["load"]`` records the load term.
    """
    options = dict(stab=stab, projector=projector, tau=tau, floor=floor,
                   constant="vertex_average", moment_basis="monomial",
                   projection_basis="monomial")
    gdofs = GlobalDofs(mesh, k)

    def systems():
        for (g, ke, _), r in zip(
                poisson_local_systems(mesh, k, None, gdofs, **options),
                range(mesh.n_region()), strict=True):
            el = LocalElement(mesh, r, k)
            yield g, ke, load_vector(el, problem.f, load, quad_degree)

    u, res, info = solve_local_systems(mesh, gdofs, systems(), problem)
    return DiscreteSolution(mesh, k, gdofs, u, res,
                            dict(options, load=load), info)
