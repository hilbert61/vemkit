"""Static condensation of the interior moments (book, Section 7.4).

For ``k >= 2`` the interior moments (D3) of an element are coupled only
with the degrees of freedom of the same element. In the global
numbering of ``vemkit.dofs.GlobalDofs`` they come after the skeleton
unknowns (vertices and edge nodes), so the global system has the block
form

    [ A_ss  A_si ] [ u_s ]   [ F_s ]
    [ A_is  A_ii ] [ u_i ] = [ F_i ]

with ``A_ii`` block diagonal, one block of size ``k (k - 1) / 2`` per
element. The interior unknowns are eliminated element by element: each
local matrix is replaced by its Schur complement on the skeleton
unknowns,

    S_E = K_ss - K_si K_ii^{-1} K_is,   g_E = F_s - K_si K_ii^{-1} F_i,

the complements are assembled into the skeleton system, which is solved
with the boundary conditions, and the interior unknowns are recovered
element by element, ``u_i = K_ii^{-1} (F_i - K_is u_s)``. The local
block ``K_ii`` is invertible because the kernel of the local stiffness
contains only the constants, which have nonzero vertex values. The
construction does not require symmetry, so it also applies to the
advection terms of ``vemkit.elliptic``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp

__all__ = ["CondensedSystem", "condense", "n_skeleton"]


def n_skeleton(mesh, k: int) -> int:
    """Return the number of skeleton unknowns, ``n_V + (k - 1) n_F``."""
    return mesh.n_vertex() + (k - 1) * mesh.n_face()


@dataclass
class CondensedSystem:
    """Skeleton system and the data to recover the interior unknowns.

    Attributes
    ----------
    K : scipy.sparse.csr_matrix, shape (n_s, n_s)
        Assembled Schur complements.
    F : ndarray, shape (n_s,)
        Condensed load vector.
    n_dofs : int
        Size of the full system.
    blocks : list of tuple
        ``(g_i, g_s, X, y)`` per element: global interior and skeleton
        indices, ``X = K_ii^{-1} K_is`` and ``y = K_ii^{-1} F_i``.
    """

    K: sp.csr_matrix
    F: np.ndarray
    n_dofs: int
    blocks: list = field(default_factory=list)

    @property
    def n_skeleton(self) -> int:
        """Size of the skeleton system."""
        return self.K.shape[0]

    def recover(self, u_skeleton) -> np.ndarray:
        """Full vector of unknowns from the skeleton unknowns."""
        u_skeleton = np.asarray(u_skeleton, dtype=float)
        u = np.zeros(self.n_dofs)
        u[:self.n_skeleton] = u_skeleton
        for gi, gs, x, y in self.blocks:
            u[gi] = y - x @ u_skeleton[gs]
        return u


def condense(local_systems, n_skeleton: int, n_dofs: int
             ) -> CondensedSystem:
    """Condense the interior unknowns of a sequence of local systems.

    Parameters
    ----------
    local_systems : iterable of (g, ke, fe)
        As yielded by ``vemkit.assembly.poisson_local_systems`` or
        ``vemkit.elliptic.elliptic_local_systems``.
    n_skeleton : int
        Number of skeleton unknowns; global indices ``>= n_skeleton``
        are interior moments.
    n_dofs : int
        Size of the full system.

    Returns
    -------
    CondensedSystem
    """
    rows, cols, vals, blocks = [], [], [], []
    F = np.zeros(n_skeleton)  # noqa: N806
    for g, ke, fe in local_systems:
        g = np.asarray(g)
        ke = np.asarray(ke, dtype=float)
        fe = np.asarray(fe, dtype=float)
        s = np.flatnonzero(g < n_skeleton)
        i = np.flatnonzero(g >= n_skeleton)
        if i.size:
            sol = np.linalg.solve(ke[np.ix_(i, i)],
                                  np.column_stack((ke[np.ix_(i, s)],
                                                   fe[i])))
            x, y = sol[:, :-1], sol[:, -1]
            ks = ke[np.ix_(s, s)] - ke[np.ix_(s, i)] @ x
            fs = fe[s] - ke[np.ix_(s, i)] @ y
            blocks.append((g[i], g[s], x, y))
        else:
            ks, fs = ke, fe
        gs = g[s]
        rows.append(np.repeat(gs, len(gs)))
        cols.append(np.tile(gs, len(gs)))
        vals.append(ks.ravel())
        np.add.at(F, gs, fs)
    K = sp.coo_matrix(  # noqa: N806
        (np.concatenate(vals), (np.concatenate(rows),
                                np.concatenate(cols))),
        shape=(n_skeleton, n_skeleton)).tocsr()
    K.sum_duplicates()
    return CondensedSystem(K, F, n_dofs, blocks)
