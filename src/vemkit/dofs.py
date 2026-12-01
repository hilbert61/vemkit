"""Degrees of freedom of the conforming virtual element space.

The degrees of freedom of the space of degree ``k`` on a polygon ``E``
with ``n`` vertices are (book, Chapters 3 and 4):

- (D1) the values at the ``n`` vertices;
- (D2) the values at the ``k - 1`` interior Gauss-Lobatto nodes of each
  edge;
- (D3) the scaled moments ``(1/|E|) int_E v m_alpha``, ``|alpha| <= k-2``.

Local numbering (as in ``VEM_Region::set_face_dofs`` of the C++ code):
vertices ``0 .. n-1`` (vertex ``i`` is the first vertex of edge ``i``),
then the edge nodes ``n + i (k-1) + q``, ``q = 0 .. k-2``, running
counterclockwise as seen from the cell, then the moments ``k n + alpha``.

Global numbering (as in ``Solver::vem_set_gdof``): vertices first; the
edge node of level ``q = 1 .. k-1`` of face ``F``, counted from vertex 0
to vertex 1 of the face, is ``nV + nF (q-1) + F``; the moment ``alpha``
of region ``E`` is ``nV + (k-1) nF + nR alpha + E``.
"""

from __future__ import annotations

from functools import cached_property

import numpy as np

from .polynomials import ScaledMonomials, n_poly
from .quadrature import gauss_lobatto, region_rule

__all__ = ["GlobalDofs", "LocalDofs", "dof_values"]


def _check_degree(k: int) -> int:
    k = int(k)
    if k < 1:
        raise ValueError(f"degree must be >= 1, got {k}")
    return k


class LocalDofs:
    """Degrees of freedom of one region.

    Parameters
    ----------
    mesh : meshmanager.Mesh2D
    region : int
    k : int
        Degree of the space, ``k >= 1``.
    """

    def __init__(self, mesh, region: int, k: int) -> None:
        self.mesh = mesh
        self.region = int(region)
        self.k = _check_degree(k)
        self.vertices = np.asarray(mesh.get_regn_vrtx(self.region))
        self.faces = np.asarray(mesh.get_regn_face(self.region))
        self.n_vertex = len(self.vertices)

    @property
    def n_edge_nodes(self) -> int:
        """Number of edge nodes, ``n (k - 1)``."""
        return self.n_vertex * (self.k - 1)

    @property
    def n_interior(self) -> int:
        """Number of interior moments, ``dim P_{k-2}``."""
        return n_poly(self.k - 2)

    @property
    def n_dofs(self) -> int:
        """Number of local degrees of freedom, ``k n + k (k - 1) / 2``."""
        return self.k * self.n_vertex + self.n_interior

    @property
    def n_nodes(self) -> int:
        """Number of nodal degrees of freedom (vertices and edges)."""
        return self.k * self.n_vertex

    def vertex_dofs(self) -> np.ndarray:
        """Local indices of (D1)."""
        return np.arange(self.n_vertex)

    def edge_node_dofs(self, edge: int | None = None) -> np.ndarray:
        """Local indices of (D2), all edges or one edge."""
        if edge is None:
            return np.arange(self.n_vertex, self.n_nodes)
        start = self.n_vertex + edge * (self.k - 1)
        return np.arange(start, start + self.k - 1)

    def interior_dofs(self) -> np.ndarray:
        """Local indices of (D3)."""
        return np.arange(self.n_nodes, self.n_dofs)

    def edge_dofs(self, edge: int) -> np.ndarray:
        """Local indices of the ``k + 1`` nodes of an edge, in order.

        The first and last are the vertices of the edge (counterclockwise
        as seen from the region), as ``ilV`` in ``set_face_dofs``.
        """
        n = self.n_vertex
        return np.concatenate(([edge], self.edge_node_dofs(edge),
                               [(edge + 1) % n]))

    @cached_property
    def vertex_coords(self) -> np.ndarray:
        """Coordinates of the vertices, shape ``(n, 2)``."""
        return self.mesh.coords[self.vertices]

    def edge_rule(self, edge: int):
        """Gauss-Lobatto rule on an edge, counterclockwise.

        Returns
        -------
        points : ndarray, shape (k + 1, 2)
        weights : ndarray, shape (k + 1,)
            Multiplied by the length of the edge.
        dofs : ndarray of int, shape (k + 1,)
            Local indices of the degrees of freedom at the points.
        """
        v = self.vertex_coords
        p0, p1 = v[edge], v[(edge + 1) % self.n_vertex]
        s, w = gauss_lobatto(self.k + 1)
        pts = p0 + s[:, None] * (p1 - p0)
        return pts, w * np.linalg.norm(p1 - p0), self.edge_dofs(edge)

    @cached_property
    def node_coords(self) -> np.ndarray:
        """Coordinates of the nodal degrees of freedom (D1) and (D2).

        Shape ``(k n, 2)``, in the local order.
        """
        out = np.empty((self.n_nodes, 2))
        out[:self.n_vertex] = self.vertex_coords
        for e in range(self.n_vertex):
            pts, _, _ = self.edge_rule(e)
            out[self.edge_node_dofs(e)] = pts[1:-1]
        return out


class GlobalDofs:
    """Global numbering of the degrees of freedom of a mesh.

    Parameters
    ----------
    mesh : meshmanager.Mesh2D
    k : int
        Degree of the space, ``k >= 1``.
    """

    def __init__(self, mesh, k: int) -> None:
        self.mesh = mesh
        self.k = _check_degree(k)
        self.n_vertex = mesh.n_vertex()
        self.n_face = mesh.n_face()
        self.n_region = mesh.n_region()
        self._cache: dict[int, np.ndarray] = {}

    @property
    def n_dofs(self) -> int:
        """``nV + (k - 1) nF + nR k (k - 1) / 2``."""
        return self.n_vertex + (self.k - 1) * self.n_face \
            + self.n_region * n_poly(self.k - 2)

    def edge_node(self, face: int, level: int) -> int:
        """Global index of the edge node of a given level on a face.

        ``level = 1 .. k-1``, counted from vertex 0 to vertex 1 of the
        face.
        """
        return self.n_vertex + self.n_face * (level - 1) + face

    def interior(self, region: int, alpha: int) -> int:
        """Global index of moment ``alpha`` of a region."""
        return self.n_vertex + (self.k - 1) * self.n_face \
            + self.n_region * alpha + region

    def local_to_global(self, region: int) -> np.ndarray:
        """Global indices of the local degrees of freedom of a region."""
        region = int(region)
        if region in self._cache:
            return self._cache[region]
        mesh, k = self.mesh, self.k
        loc = LocalDofs(mesh, region, k)
        out = np.empty(loc.n_dofs, dtype=np.int64)
        out[:loc.n_vertex] = loc.vertices
        for e, f in enumerate(loc.faces):
            nodes = loc.edge_node_dofs(e)
            levels = np.arange(1, k)
            if not mesh.ok_regn_face(region, e):
                levels = levels[::-1]
            out[nodes] = self.n_vertex + self.n_face * (levels - 1) + f
        out[loc.interior_dofs()] = [self.interior(region, a)
                                    for a in range(loc.n_interior)]
        self._cache[region] = out
        return out

    @cached_property
    def node_coords(self) -> np.ndarray:
        """Coordinates of the nodal global degrees of freedom.

        Shape ``(nV + (k - 1) nF, 2)``: vertices, then edge nodes level
        by level (face direction).
        """
        mesh, k = self.mesh, self.k
        s, _ = gauss_lobatto(k + 1)
        out = np.empty((self.n_vertex + (k - 1) * self.n_face, 2))
        out[:self.n_vertex] = mesh.coords
        fv = mesh.face_vrtx_array
        p0, p1 = mesh.coords[fv[:, 0]], mesh.coords[fv[:, 1]]
        for q in range(1, k):
            start = self.n_vertex + self.n_face * (q - 1)
            out[start:start + self.n_face] = p0 + s[q] * (p1 - p0)
        return out

    def boundary_dofs(self) -> np.ndarray:
        """Sorted global indices of the nodal dofs on the boundary."""
        bv = np.asarray(self.mesh.bnd_vrtx_list, dtype=np.int64)
        bf = np.asarray(self.mesh.bnd_face_list, dtype=np.int64)
        edge = [self.edge_node(bf, q) for q in range(1, self.k)]
        return np.sort(np.concatenate([bv, *edge])) if edge \
            else np.sort(bv)


def dof_values(func, mesh, region: int, k: int,
               quad_degree: int | None = None) -> np.ndarray:
    """Degrees of freedom of a function on a region.

    Parameters
    ----------
    func : callable
        ``func(points)`` with ``points`` of shape ``(m, 2)`` returns the
        values, shape ``(m,)``.
    mesh, region, k
        As in ``LocalDofs``.
    quad_degree : int, optional
        Degree of the rule for the moments (default ``2 k``).

    Returns
    -------
    ndarray, shape (n_dofs,)
        Vertex and edge-node values, then the scaled moments
        ``(1/|E|) int_E func m_alpha``.
    """
    loc = LocalDofs(mesh, region, k)
    out = np.empty(loc.n_dofs)
    out[:loc.n_nodes] = func(loc.node_coords)
    if loc.n_interior:
        deg = 2 * k if quad_degree is None else int(quad_degree)
        x, w = region_rule(mesh, region, deg)
        m = ScaledMonomials.from_region(mesh, region, k - 2)
        out[loc.n_nodes:] = (w * func(x)) @ m.values(x) \
            / mesh.get_regn_measure(region)
    return out
