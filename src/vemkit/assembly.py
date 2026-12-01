"""Global assembly of the 2D Poisson problem.

The local stiffness matrices and load vectors of
``vemkit.local2d.LocalElement`` are summed into a sparse global matrix
through the global numbering of ``vemkit.dofs.GlobalDofs``. The Neumann
boundary term ``int_F g_N v`` uses the trace of ``v`` on the face, the
polynomial of degree ``k`` that interpolates the ``k + 1``
Gauss-Lobatto nodal values of the face.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from .dofs import GlobalDofs
from .local2d import LocalElement
from .quadrature import gauss_legendre, gauss_lobatto

__all__ = [
    "assemble_poisson",
    "face_dofs",
    "lagrange_basis",
    "neumann_load",
]


def lagrange_basis(nodes, s) -> np.ndarray:
    """Lagrange basis on ``nodes`` evaluated at ``s``.

    Returns
    -------
    ndarray, shape (len(s), len(nodes))
    """
    nodes = np.asarray(nodes, dtype=float)
    s = np.asarray(s, dtype=float)
    out = np.ones((len(s), len(nodes)))
    for j, xj in enumerate(nodes):
        for i, xi in enumerate(nodes):
            if i != j:
                out[:, j] *= (s - xi) / (xj - xi)
    return out


def face_dofs(gdofs: GlobalDofs, face: int) -> np.ndarray:
    """Global indices of the ``k + 1`` nodes of a face.

    In the direction of the face: vertex 0, edge nodes of levels
    ``1 .. k-1``, vertex 1.
    """
    v0, v1 = gdofs.mesh.face_vrtx_array[face]
    inner = [gdofs.edge_node(face, q) for q in range(1, gdofs.k)]
    return np.array([v0, *inner, v1], dtype=np.int64)


def neumann_load(mesh, gdofs: GlobalDofs, faces, g_neumann,
                 quad_points: int | None = None) -> np.ndarray:
    """Global vector of ``int_F g_N v`` over the given faces.

    Parameters
    ----------
    mesh : meshmanager.Mesh2D
    gdofs : GlobalDofs
    faces : array_like of int
        Boundary faces with Neumann conditions.
    g_neumann : callable
        ``g_neumann(points, normal)``: ``points`` of shape ``(m, 2)``,
        ``normal`` the unit outward normal, shape ``(2,)``.
    quad_points : int, optional
        Number of Gauss-Legendre points per face (default ``k + 3``).
    """
    k = gdofs.k
    out = np.zeros(gdofs.n_dofs)
    n = k + 3 if quad_points is None else int(quad_points)
    s, w = gauss_legendre(n)
    t, _ = gauss_lobatto(k + 1)
    phi = lagrange_basis(t, s)
    for f in np.asarray(faces, dtype=np.int64):
        v0, v1 = mesh.face_vrtx_array[f]
        p0, p1 = mesh.coords[v0], mesh.coords[v1]
        length = np.linalg.norm(p1 - p0)
        normal = np.asarray(mesh.face_nor_array[f], dtype=float)
        x = p0 + s[:, None] * (p1 - p0)
        g = np.asarray(g_neumann(x, normal), dtype=float)
        np.add.at(out, face_dofs(gdofs, f), length * (w * g) @ phi)
    return out


def assemble_poisson(mesh, k: int, f=None, *, stab: str = "dofi",
                     projector: str = "nabla", tau: float = 1.0,
                     floor: float = 1.0, constant: str = "vertex_average",
                     quad_degree: int | None = None):
    """Global stiffness matrix and load vector of ``-Delta u = f``.

    Parameters
    ----------
    mesh : meshmanager.Mesh2D
    k : int
        Degree of the space.
    f : callable, optional
        Source; ``None`` gives a zero load vector.
    stab, projector, tau, floor
        As in ``LocalElement.stiffness``.
    constant : str
        As in ``LocalElement``.
    quad_degree : int, optional
        As in ``LocalElement.load``.

    Returns
    -------
    K : scipy.sparse.csr_matrix, shape (N, N)
    F : ndarray, shape (N,)
    gdofs : GlobalDofs
    """
    gdofs = GlobalDofs(mesh, k)
    rows, cols, vals = [], [], []
    F = np.zeros(gdofs.n_dofs)  # noqa: N806
    for r in range(mesh.n_region()):
        el = LocalElement(mesh, r, k, constant=constant)
        g = gdofs.local_to_global(r)
        ke = el.stiffness(stab=stab, projector=projector, tau=tau,
                          floor=floor)
        rows.append(np.repeat(g, len(g)))
        cols.append(np.tile(g, len(g)))
        vals.append(ke.ravel())
        if f is not None:
            np.add.at(F, g, el.load(f, quad_degree))
    K = sp.coo_matrix(  # noqa: N806
        (np.concatenate(vals), (np.concatenate(rows),
                                np.concatenate(cols))),
        shape=(gdofs.n_dofs, gdofs.n_dofs)).tocsr()
    K.sum_duplicates()
    return K, F, gdofs
