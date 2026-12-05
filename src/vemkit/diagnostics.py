"""Degree-of-freedom counts and condition numbers (book, Sections 7.3-7.4).

The counts split the unknowns of the conforming space into vertex
values (D1), edge nodes (D2) and interior moments (D3), and compare the
size of the full system with that of the skeleton system left by static
condensation. The condition number is the ratio of the extreme
eigenvalues of the global matrix after the elimination of the Dirichlet
unknowns (of the extreme singular values when the matrix is not
symmetric, as with advection terms). The local indicators measure the
conditioning of the element matrices H and G and the spread of the
spectrum of the local stiffness matrix.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .assembly import assemble_global, poisson_local_systems
from .condensation import condense, n_skeleton
from .dofs import GlobalDofs
from .local2d import LocalElement
from .solve import dirichlet_dofs

__all__ = [
    "condition_number",
    "dof_counts",
    "global_condition_number",
    "local_indicators",
    "mesh_local_indicators",
    "reduced_matrix",
]


def dof_counts(mesh, k: int) -> dict:
    """Unknowns of the conforming space of degree ``k`` on a mesh.

    Returns
    -------
    dict
        ``vertex`` (n_V), ``edge`` ((k - 1) n_F), ``interior``
        (n_R k (k - 1) / 2), ``total``, ``skeleton`` (vertex + edge),
        ``reduction`` (percentage of unknowns removed by condensation).
    """
    nv, nf, nr = mesh.n_vertex(), mesh.n_face(), mesh.n_region()
    vertex, edge, interior = nv, (k - 1) * nf, nr * k * (k - 1) // 2
    total = vertex + edge + interior
    return dict(vertex=vertex, edge=edge, interior=interior, total=total,
                skeleton=vertex + edge,
                reduction=100.0 * interior / total)


def _local_systems(mesh, k, problem, gdofs, solver, options):
    if solver == "poisson":
        return poisson_local_systems(mesh, k, problem.f, gdofs, **options)
    if solver == "elliptic":
        from .elliptic import elliptic_local_systems
        return elliptic_local_systems(mesh, k, problem, gdofs, **options)
    raise ValueError("solver must be 'poisson' or 'elliptic'")


def reduced_matrix(mesh, k: int, problem, *, solver: str = "poisson",
                   condense_interior: bool = False, **options):
    """Global matrix with the Dirichlet unknowns removed.

    Parameters
    ----------
    mesh, k, problem
        As in ``solve_poisson`` or ``solve_elliptic``.
    solver : {"poisson", "elliptic"}
        Which local forms to use.
    condense_interior : bool
        Return the condensed skeleton matrix.
    **options
        Options of the local forms (``stab``, ``projector``, ...).

    Returns
    -------
    scipy.sparse.csr_matrix
    """
    gdofs = GlobalDofs(mesh, k)
    systems = _local_systems(mesh, k, problem, gdofs, solver, options)
    ns = n_skeleton(mesh, k)
    if condense_interior and ns < gdofs.n_dofs:
        K = condense(systems, ns, gdofs.n_dofs).K  # noqa: N806
    else:
        K, _ = assemble_global(systems, gdofs.n_dofs)  # noqa: N806
    fixed = dirichlet_dofs(gdofs, problem.dirichlet_faces(mesh))
    free = np.setdiff1d(np.arange(K.shape[0]), fixed)
    return K[free][:, free].tocsr()


def _is_symmetric(a) -> bool:
    d = a - a.T
    scale = abs(a).max()
    dmax = abs(d).max() if sp.issparse(d) else np.abs(d).max()
    return dmax <= 1e-12 * scale


def condition_number(a, method: str = "auto",
                     dense_max: int = 3000) -> float:
    """Spectral condition number of a nonsingular square matrix.

    For a symmetric matrix: ``max |lambda| / min |lambda|``; otherwise
    the ratio of the extreme singular values.

    Parameters
    ----------
    a : ndarray or scipy.sparse matrix
    method : {"auto", "dense", "sparse"}
        ``dense``: all eigenvalues (or singular values) with LAPACK;
        ``sparse``: Lanczos/Arnoldi for the largest value and
        shift-invert (sparse LU) for the smallest; ``auto``: dense up to
        ``dense_max`` unknowns.
    """
    if method not in ("auto", "dense", "sparse"):
        raise ValueError("method must be 'auto', 'dense' or 'sparse'")
    n = a.shape[0]
    if a.shape != (n, n):
        raise ValueError("the matrix must be square")
    if method == "auto":
        method = "dense" if n <= dense_max else "sparse"
    symmetric = _is_symmetric(a)
    if method == "dense":
        m = a.toarray() if sp.issparse(a) else np.asarray(a, dtype=float)
        if symmetric:
            w = np.abs(np.linalg.eigvalsh(m))
        else:
            w = np.linalg.svd(m, compute_uv=False)
        return float(w.max() / w.min())
    a = sp.csc_matrix(a)
    if symmetric:
        big = abs(spla.eigsh(a, 1, which="LM",
                             return_eigenvectors=False)[0])
        small = abs(spla.eigsh(a, 1, sigma=0.0, which="LM",
                               return_eigenvectors=False)[0])
        return float(big / small)
    lu = spla.splu(a)
    inv = spla.LinearOperator(
        (n, n), matvec=lu.solve, rmatvec=lambda x: lu.solve(x, trans="T"),
        dtype=float)
    big = spla.svds(a, 1, return_singular_vectors=False)[0]
    inv_big = spla.svds(inv, 1, return_singular_vectors=False)[0]
    return float(big * inv_big)


def global_condition_number(mesh, k: int, problem, *,
                            solver: str = "poisson",
                            condense_interior: bool = False,
                            method: str = "auto", **options) -> float:
    """Condition number of ``reduced_matrix(...)``."""
    a = reduced_matrix(mesh, k, problem, solver=solver,
                       condense_interior=condense_interior, **options)
    return condition_number(a, method)


def local_indicators(el: LocalElement, stiffness=None) -> dict:
    """Conditioning indicators of one element.

    Parameters
    ----------
    el : LocalElement
    stiffness : ndarray, optional
        Local matrix; default ``el.stiffness()``.

    Returns
    -------
    dict
        ``cond_H`` and ``cond_G`` (2-norm condition numbers of the Gram
        matrix of the scaled monomials and of the matrix G with its
        first row fixing the constant), ``stiffness_ratio`` (largest
        over smallest nonzero eigenvalue of the symmetric part of the
        local matrix, whose kernel is the constants), ``lambda_max`` and
        ``lambda_min`` (these two eigenvalues).
    """
    k_loc = el.stiffness() if stiffness is None else np.asarray(stiffness)
    w = np.linalg.eigvalsh(0.5 * (k_loc + k_loc.T))
    return dict(cond_H=float(np.linalg.cond(el.H)),
                cond_G=float(np.linalg.cond(el.G)),
                lambda_max=float(w[-1]), lambda_min=float(w[1]),
                stiffness_ratio=float(w[-1] / w[1]))


def mesh_local_indicators(mesh, k: int,
                          constant: str = "vertex_average",
                          moment_basis: str = "monomial",
                          projection_basis: str = "monomial",
                          **stiffness_options) -> dict:
    """``local_indicators`` on every element of a mesh.

    Returns
    -------
    dict of ndarray, shape (n_R,)
        One array per key of ``local_indicators``.
    """
    out: dict[str, list] = {}
    for r in range(mesh.n_region()):
        el = LocalElement(mesh, r, k, constant=constant,
                          moment_basis=moment_basis,
                          projection_basis=projection_basis)
        ind = local_indicators(el, el.stiffness(**stiffness_options))
        for key, val in ind.items():
            out.setdefault(key, []).append(val)
    return {key: np.array(val) for key, val in out.items()}
