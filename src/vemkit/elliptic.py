"""General second-order elliptic problems (book, Section 4.6).

The problem ``-div(K grad u) + b . grad u + c u = f`` is discretized
with the local forms (book, ``eq:general-forms``)

- diffusion: ``int_E K Pi0_{k-1} grad u . Pi0_{k-1} grad v
  + nu_E tau S((I - P) u, (I - P) v)``;
- advection: ``int_E (b . Pi0_{k-1} grad u) Pi0_k v`` (``"ext"``,
  default) or ``int_E (b . grad Pi0_k u) Pi0_k v`` (``"int"``, the
  variant of the first papers);
- reaction: ``int_E c Pi0_k u Pi0_k v``, with an optional stabilizing
  term ``c_E |E| (I - Pi0)^T (I - Pi0)``;
- load: ``int_E f Pi0_k v``.

``Pi0_{k-1} grad`` is the ``L^2`` projection of the gradient onto
``[P_{k-1}(E)]^2``, computable from the degrees of freedom by Green's
formula (book, ``eq:gradient-projection-original``), as in
``VEM_Region::vem_setup_matCx_matCy`` and ``vem_setup_matPi0_k1`` of the
C++ code (gradient-projector version). The scaling ``nu_E`` of the
stabilization is the mean eigenvalue ``(1 / (2 |E|)) int_E tr K``
(``stab_scaling="trace"``, equal to 1 for ``K = I``) or 1
(``"none"``, as in the C++ code).
"""

from __future__ import annotations

import numpy as np

from .assembly import assemble_global
from .dofs import GlobalDofs
from .local2d import LocalElement
from .polynomials import n_poly
from .quadrature import region_rule
from .solve import DiscreteSolution, solve_local_systems
from .stabilization import stabilizing_term

__all__ = [
    "ADVECTION_FORMS",
    "STAB_SCALINGS",
    "advection_matrix",
    "assemble_elliptic",
    "diffusion_matrix",
    "elliptic_local_systems",
    "gradient_projection",
    "reaction_matrix",
    "solve_elliptic",
    "weighted_gram",
]

ADVECTION_FORMS = ("ext", "int")
STAB_SCALINGS = ("trace", "none")


def gradient_projection(el: LocalElement) -> np.ndarray:
    """``Pi0_{k-1} grad`` in the scaled monomials of degree ``k - 1``.

    Returns
    -------
    ndarray, shape (2, n_poly(k - 1), n_dofs)
        ``P[s] @ dofs`` are the coefficients of the ``L^2`` projection
        onto ``P_{k-1}(E)`` of the derivative in direction ``s``.
    """
    dofs, basis, k = el.dofs, el.basis, el.k
    n1 = n_poly(k - 1)
    c = np.zeros((2, n1, dofs.n_dofs))
    # boundary term: int_e v m_alpha n_s (Gauss-Lobatto, exact)
    for e in range(dofs.n_vertex):
        pts, w, idx = dofs.edge_rule(e)
        t = pts[-1] - pts[0]
        normal = np.array([t[1], -t[0]]) / np.linalg.norm(t)
        m = basis.values(pts)[:, :n1]                # (k + 1, n1)
        for s in range(2):
            c[s][:, idx] += (w[:, None] * m * normal[s]).T
    # volume term: -int_E v d_s p_alpha, with d_s p_alpha in P_{k-2};
    # the moments int_E v p_beta (|beta| <= k - 2) are the first rows
    # of C
    if k >= 2:
        n2 = n_poly(k - 2)
        for s in range(2):
            d = basis.derivative_matrix(s, degree=k - 1)    # (n2, n1)
            c[s] -= d.T @ el.C[:n2]
    h1 = el.H[:n1, :n1]
    return np.stack([np.linalg.solve(h1, c[s]) for s in range(2)])


def weighted_gram(el: LocalElement, weight, degree_a: int, degree_b: int,
                  quad_degree: int | None = None) -> np.ndarray:
    """Weighted Gram matrix ``int_E w m_alpha m_beta``.

    ``|alpha| <= degree_a``, ``|beta| <= degree_b``.

    Parameters
    ----------
    weight : callable
        ``weight(x) -> (m,)`` or ``(m, ...)``; the extra axes come
        first in the result.
    quad_degree : int, optional
        Default ``2 k + 4``.
    """
    deg = 2 * el.k + 4 if quad_degree is None else int(quad_degree)
    x, w = region_rule(el.mesh, el.region, deg)
    m = el.basis.values(x)
    ma, mb = m[:, :n_poly(degree_a)], m[:, :n_poly(degree_b)]
    wx = np.asarray(weight(x), dtype=float)
    return np.einsum("q,q...,qa,qb->...ab", w, wx, ma, mb)


def _stab_scaling(el, tensor, scaling, quad_degree):
    if scaling == "none":
        return 1.0
    if tensor.constant:
        return 0.5 * float(tensor.trace(el.basis.center[None])[0])
    deg = 2 * el.k + 4 if quad_degree is None else int(quad_degree)
    x, w = region_rule(el.mesh, el.region, deg)
    return 0.5 * float(w @ tensor.trace(x)) / el.area


def diffusion_matrix(el: LocalElement, tensor, *, stab: str = "dofi",
                     projector: str = "nabla", tau: float = 1.0,
                     floor: float = 1.0, stab_scaling: str = "trace",
                     quad_degree: int | None = None) -> np.ndarray:
    """Local matrix of ``-div(K grad u)``.

    ``sum_st P_s^T int_E K_st m m P_t + nu_E tau (I - P)^T S0 (I - P)``,
    with ``P_s = gradient_projection(el)[s]``.
    """
    if stab_scaling not in STAB_SCALINGS:
        raise ValueError(f"stab_scaling must be one of {STAB_SCALINGS}")
    k = el.k
    p = gradient_projection(el)
    kg = weighted_gram(el, tensor.value,
                       k - 1, k - 1, quad_degree)       # (2, 2, n1, n1)
    a = np.einsum("sai,stab,tbj->ij", p, kg, p)
    nu = _stab_scaling(el, tensor, stab_scaling, quad_degree)
    return a + nu * tau * stabilizing_term(el, stab, projector, floor)


def advection_matrix(el: LocalElement, field, form: str = "ext",
                     quad_degree: int | None = None) -> np.ndarray:
    """Local matrix of ``b . grad u`` (rows: test functions)."""
    if form not in ADVECTION_FORMS:
        raise ValueError(f"form must be one of {ADVECTION_FORMS}")
    k = el.k
    # W[s, alpha, gamma] = int_E b_s m_alpha m_gamma, |gamma| <= k - 1
    wg = weighted_gram(el, field.value, k, k - 1,
                       quad_degree)
    p0 = el.pi_zero_star
    if form == "ext":
        g = gradient_projection(el)
    else:
        g = np.stack([el.basis.derivative_matrix(s) @ p0
                      for s in range(2)])
    return p0.T @ np.einsum("sag,sgj->aj", wg, g)


def reaction_matrix(el: LocalElement, field, stabilize: bool = False,
                    quad_degree: int | None = None) -> np.ndarray:
    """Local matrix of ``c u``.

    ``Pi0*^T int_E c m m Pi0*``; with ``stabilize``, plus
    ``c_E |E| (I - Pi0)^T (I - Pi0)``, ``c_E`` the mean of ``c``.
    """
    k = el.k
    p0 = el.pi_zero_star
    out = p0.T @ weighted_gram(el, field.value, k, k, quad_degree) @ p0
    if stabilize:
        deg = 2 * k + 4 if quad_degree is None else int(quad_degree)
        x, w = region_rule(el.mesh, el.region, deg)
        cmean = float(w @ field.value(x)) / el.area
        out = out + cmean * el.area * stabilizing_term(el, "dofi", "zero")
    return out


def assemble_elliptic(mesh, k: int, problem, *, stab: str = "dofi",
                      projector: str = "nabla", tau: float = 1.0,
                      floor: float = 1.0, stab_scaling: str = "trace",
                      advection_form: str = "ext",
                      reaction_stab: bool = False,
                      constant: str = "vertex_average",
                      quad_degree: int | None = None,
                      moment_basis: str = "monomial",
                      projection_basis: str = "monomial"):
    """Global matrix and load vector of the general problem.

    Parameters
    ----------
    mesh : meshmanager.Mesh2D
    k : int
    problem : vemkit.problems.EllipticProblem
    stab, projector, tau, floor
        Stabilization of the diffusion term (``LocalElement.stiffness``).
    stab_scaling : {"trace", "none"}
    advection_form : {"ext", "int"}
    reaction_stab : bool
    constant, moment_basis, projection_basis : str
        As in ``LocalElement``.
    quad_degree : int, optional
        Degree of the element rule for coefficients and load (default
        ``2 k + 4``).

    Returns
    -------
    K : scipy.sparse.csr_matrix
    F : ndarray
    gdofs : GlobalDofs
    """
    gdofs = GlobalDofs(mesh, k)
    K, F = assemble_global(  # noqa: N806
        elliptic_local_systems(
            mesh, k, problem, gdofs, stab=stab, projector=projector,
            tau=tau, floor=floor, stab_scaling=stab_scaling,
            advection_form=advection_form, reaction_stab=reaction_stab,
            constant=constant, quad_degree=quad_degree,
            moment_basis=moment_basis, projection_basis=projection_basis),
        gdofs.n_dofs)
    return K, F, gdofs


def elliptic_local_systems(mesh, k: int, problem, gdofs: GlobalDofs, *,
                           stab: str = "dofi", projector: str = "nabla",
                           tau: float = 1.0, floor: float = 1.0,
                           stab_scaling: str = "trace",
                           advection_form: str = "ext",
                           reaction_stab: bool = False,
                           constant: str = "vertex_average",
                           quad_degree: int | None = None,
                           moment_basis: str = "monomial",
                           projection_basis: str = "monomial"):
    """Local systems of the general problem, element by element.

    Yields ``(g, ke, fe)`` as ``vemkit.assembly.poisson_local_systems``.
    """
    for r in range(mesh.n_region()):
        el = LocalElement(mesh, r, k, constant=constant,
                          moment_basis=moment_basis,
                          projection_basis=projection_basis)
        ke = diffusion_matrix(el, problem.diffusion, stab=stab,
                              projector=projector, tau=tau, floor=floor,
                              stab_scaling=stab_scaling,
                              quad_degree=quad_degree)
        if problem.advection is not None:
            ke = ke + advection_matrix(el, problem.advection,
                                       advection_form, quad_degree)
        if problem.reaction is not None:
            ke = ke + reaction_matrix(el, problem.reaction, reaction_stab,
                                      quad_degree)
        yield (gdofs.local_to_global(r), ke,
               el.load(problem.f, quad_degree))


def solve_elliptic(mesh, k: int, problem, *, condense: bool = False,
                   **options) -> DiscreteSolution:
    """Solve the general problem with the conforming VEM of degree ``k``.

    Parameters
    ----------
    mesh, k, problem
        As in ``assemble_elliptic``; at least one boundary face must be
        Dirichlet. The Neumann data is ``problem.g_neumann`` (conormal
        flux).
    condense : bool
        Eliminate the interior moments by static condensation.
    **options
        Keyword options of ``assemble_elliptic``.

    Returns
    -------
    DiscreteSolution
    """
    gdofs = GlobalDofs(mesh, k)
    systems = elliptic_local_systems(mesh, k, problem, gdofs, **options)
    u, res, info = solve_local_systems(mesh, gdofs, systems, problem,
                                       condense)
    return DiscreteSolution(mesh, k, gdofs, u, res, dict(options), info)
