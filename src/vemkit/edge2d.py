"""Two-dimensional edge virtual elements and the discrete gradient.

Book, Chapter 16, Section 16.2 (``eq:cur-nodal-2d``, ``eq:cur-edge-2d``)
and Chapter 25 (``eq:em-form-2d``, ``eq:em-stab-2d``,
``eq:em-form-tau``). The local edge space of degree ``k >= 1`` is::

    V^e_k(E) = { v : v . t in P_k(e) on every edge e,
                 div v in P_k(E), rot v in P_{k-1}(E) },

with ``rot v = d_1 v_2 - d_2 v_1`` and dimension
``(k + 1) N + n_poly(k) + n_poly(k - 1) - 1``. The nodal space of degree
``k + 1`` (``eq:cur-nodal-2d``) has dimension ``N + k N + n_poly(k)``.

Local unknowns of the edge space, in this order
(``eq:cur-edge-dofs``, scaled):

- (E1) ``(1/|e|) int_e v . t s^b``, ``0 <= b <= k``, edge by edge in the
  order of ``mesh.get_regn_face``; ``t`` is the counterclockwise unit
  tangent of the element and ``s = (x - x_e) . t / |e|``;
- (E2) ``(1/(h_E |E|)) int_E v . x* m_a``, ``|a| <= k``, with
  ``x* = x - x_E`` and ``x_E`` the centroid;
- (E3) ``(h_E/|E|) int_E rot v m_a``, ``1 <= |a| <= k - 1``.

The mean of ``rot v`` is ``int_{boundary} v . t``, known from (E1); the
rotation is therefore a computable polynomial of degree ``k - 1``. The
``L^2`` projections onto ``[P_m]^2``, ``m = k`` and ``m = k + 1``, use
the Koszul decomposition ``[P_m]^2 = ROT P_{m+1} + x* P_{m-1}``
(``eq:em-koszul-2d``), with ``ROT q = (d_2 q, -d_1 q)``, and the Green
formula (``eq:em-green-2d``)::

    int_E v . ROT q = int_E rot v q - int_{boundary} (v . t) q.

Global unknowns of the edge space: ``k + 1`` per mesh face, defined with
the tangent of the face from its first to its second vertex, then the
interior unknowns element by element. A local (E1) unknown of degree
``b`` equals the global one times ``sigma^(b + 1)``, ``sigma = +1`` if
the element is the left region of the face (``mesh.ok_regn_face``), as
in ``vemkit.mixed``.

Global unknowns of the nodal space: the vertex values, then ``k``
moments ``(1/|e|) int_e q s^b``, ``0 <= b <= k - 1``, per face (``s``
along the face tangent), then ``n_poly(k)`` interior moments
``(1/|E|) int_E grad q . x* m_a`` per element.

The permittivity ``eps`` and the permeability ``mu`` are positive
constants. The local matrices are symmetrized, ``(A + A^T)/2``, to remove
round-off.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np
import scipy.sparse as sp

from .polynomials import ScaledMonomials, exponents, index, n_poly
from .quadrature import gauss_legendre, gram_matrix, region_rule

__all__ = [
    "EdgeLocalElement2D",
    "EdgeSystem2D",
    "assemble_edge2d",
    "discrete_gradient",
    "edge_dimension",
    "edge_global_map",
    "edge_interpolant",
    "nodal_dimension",
    "nodal_free_dofs",
    "nodal_interpolant",
]


def edge_dimension(k: int, n_edges: int) -> int:
    """Dimension of the local edge space ``V^e_k(E)``."""
    return (k + 1) * n_edges + n_poly(k) + n_poly(k - 1) - 1


def nodal_dimension(k: int, n_edges: int) -> int:
    """Dimension of the local nodal space ``V^n_{k+1}(E)``."""
    return (k + 1) * n_edges + n_poly(k)


def _check(k: int, eps: float, mu: float) -> int:
    k = int(k)
    if k < 1:
        raise ValueError(f"degree must be >= 1, got {k}")
    if not (eps > 0 and mu > 0):
        raise ValueError("eps and mu must be positive")
    return k


# ----------------------------------------------------------------------
# local element
# ----------------------------------------------------------------------
class EdgeLocalElement2D:
    """Local edge virtual element of degree ``k >= 1``.

    Parameters
    ----------
    mesh : meshmanager.Mesh2D
    region : int
    k : int
        Degree, ``k >= 1``.
    eps, mu : float, optional
        Constant permittivity and permeability (default 1).
    """

    def __init__(self, mesh, region: int, k: int, eps: float = 1.0,
                 mu: float = 1.0) -> None:
        self.k = _check(k, eps, mu)
        self.eps = float(eps)
        self.mu = float(mu)
        self.mesh = mesh
        self.region = int(region)
        self.monomials = ScaledMonomials.from_region(mesh, region,
                                                     self.k + 2)
        self.center = self.monomials.center
        self.h = float(self.monomials.h)
        self.area = float(mesh.get_regn_measure(region))
        self.vertices = np.asarray(mesh.coords[mesh.get_regn_vrtx(region)],
                                   dtype=float)
        self.faces = np.asarray(mesh.get_regn_face(region))
        self.n_edges = len(self.faces)

    # ------------------------------------------------------------------
    # sizes and numbering
    # ------------------------------------------------------------------
    @property
    def n_edge_dofs(self) -> int:
        """Number of (E1) unknowns."""
        return (self.k + 1) * self.n_edges

    @property
    def n_e2(self) -> int:
        """Number of (E2) unknowns, ``n_poly(k)``."""
        return n_poly(self.k)

    @property
    def n_e3(self) -> int:
        """Number of (E3) unknowns, ``n_poly(k - 1) - 1``."""
        return n_poly(self.k - 1) - 1

    @property
    def n_interior(self) -> int:
        """Number of interior unknowns, (E2) and (E3)."""
        return self.n_e2 + self.n_e3

    @property
    def n_dofs(self) -> int:
        """Dimension of ``V^e_k(E)``."""
        return self.n_edge_dofs + self.n_interior

    def edge_slice(self, edge: int) -> slice:
        """Local (E1) unknowns of edge ``edge``."""
        return slice((self.k + 1) * edge, (self.k + 1) * (edge + 1))

    @cached_property
    def edge_signs(self) -> np.ndarray:
        """``sigma`` of each edge (``+1`` if the face points the same way)."""
        return np.array([1.0 if self.mesh.ok_regn_face(self.region, e)
                         else -1.0 for e in range(self.n_edges)])

    @cached_property
    def dof_signs(self) -> np.ndarray:
        """Local unknown = sign * global unknown (1 for the interior)."""
        s = np.ones(self.n_dofs)
        b = np.arange(self.k + 1)
        for e, sig in enumerate(self.edge_signs):
            s[self.edge_slice(e)] = sig ** (b + 1)
        return s

    # ------------------------------------------------------------------
    # geometry of the edges
    # ------------------------------------------------------------------
    def edge_frame(self, edge: int):
        """``p0, p1``, midpoint, length and counterclockwise tangent."""
        p0 = self.vertices[edge]
        p1 = self.vertices[(edge + 1) % self.n_edges]
        d = p1 - p0
        length = float(np.linalg.norm(d))
        return p0, p1, 0.5 * (p0 + p1), length, d / length

    def edge_rule(self, edge: int, n_points: int):
        """Gauss-Legendre points, weights (summing to ``|e|``), ``s``."""
        p0, p1, mid, length, t = self.edge_frame(edge)
        r, w = gauss_legendre(n_points)
        x = p0 + r[:, None] * (p1 - p0)
        return x, w * length, (x - mid) @ t / length

    @cached_property
    def edge_gram(self) -> np.ndarray:
        """``(1/|e|) int_e s^b s^c``, the same on every edge."""
        r, w = gauss_legendre(self.k + 1)
        v = (r - 0.5)[:, None] ** np.arange(self.k + 1)[None, :]
        return (w[:, None] * v).T @ v

    # ------------------------------------------------------------------
    # polynomial algebra
    # ------------------------------------------------------------------
    @cached_property
    def H_full(self) -> np.ndarray:  # noqa: N802
        """``int_E m_a m_b`` for ``|a|, |b| <= k + 2``."""
        return gram_matrix(self.monomials, self.vertices)

    def H(self, m: int) -> np.ndarray:  # noqa: N802
        """``int_E m_a m_b`` for ``|a|, |b| <= m``."""
        n = n_poly(m)
        return self.H_full[:n, :n]

    def H2(self, m: int) -> np.ndarray:  # noqa: N802
        """Gram matrix of the componentwise basis of ``[P_m]^2``."""
        h = self.H(m)
        z = np.zeros_like(h)
        return np.block([[h, z], [z, h]])

    def _rot_coeffs(self, g: int, m: int) -> np.ndarray:
        """``ROT m_g`` in the componentwise basis of ``[P_m]^2``."""
        npm = n_poly(m)
        out = np.zeros(2 * npm)
        d0 = self.monomials.derivative_matrix(0, m + 1)[:, g]
        d1 = self.monomials.derivative_matrix(1, m + 1)[:, g]
        out[:npm] = d1
        out[npm:] = -d0
        return out

    def _xstar_coeffs(self, a: int, m: int) -> np.ndarray:
        """``x* m_a`` in the componentwise basis of ``[P_m]^2``."""
        npm = n_poly(m)
        alpha = exponents(m)[a]
        out = np.zeros(2 * npm)
        out[index(alpha + np.array([1, 0]))] = self.h
        out[npm + index(alpha + np.array([0, 1]))] = self.h
        return out

    def split_matrix(self, m: int) -> np.ndarray:
        """Basis of the Koszul split of ``[P_m]^2``, as columns.

        Columns ``ROT m_g`` (``1 <= |g| <= m+1``) and ``x* m_a``
        (``|a| <= m-1``) in the componentwise basis of ``[P_m]^2``.
        Square of size ``2 n_poly(m)``, invertible (``eq:em-koszul-2d``).
        """
        cols = [self._rot_coeffs(g, m) for g in range(1, n_poly(m + 1))]
        cols += [self._xstar_coeffs(a, m) for a in range(n_poly(m - 1))]
        return np.array(cols).T

    # ------------------------------------------------------------------
    # rotation and boundary moments
    # ------------------------------------------------------------------
    @cached_property
    def rot_moments(self) -> np.ndarray:
        """``int_E rot v m_a``, ``|a| <= k - 1``; shape (n, ndof)."""
        out = np.zeros((n_poly(self.k - 1), self.n_dofs))
        for e in range(self.n_edges):
            out[0, (self.k + 1) * e] = self.edge_frame(e)[3]
        r0 = self.n_edge_dofs + self.n_e2
        for j in range(self.n_e3):
            out[j + 1, r0 + j] = self.area / self.h
        return out

    @cached_property
    def rot_star(self) -> np.ndarray:
        """Coefficients of ``rot v`` in the monomials of degree k - 1."""
        return np.linalg.solve(self.H(self.k - 1), self.rot_moments)

    @cached_property
    def boundary_moments(self) -> np.ndarray:
        """``sum_e int_e (v . t) m_g``, ``|g| <= k + 2``."""
        out = np.zeros((n_poly(self.k + 2), self.n_dofs))
        ginv = np.linalg.inv(self.edge_gram)
        for e in range(self.n_edges):
            x, w, s = self.edge_rule(e, self.k + 3)
            sb = s[:, None] ** np.arange(self.k + 1)[None, :]
            ints = (w[:, None] * self.monomials.values(x)).T @ sb
            out[:, self.edge_slice(e)] = ints @ ginv
        return out

    @cached_property
    def edge_trace_gram(self) -> np.ndarray:
        """``sum_e int_e (v . t)(w . t)`` on the unknowns."""
        out = np.zeros((self.n_dofs, self.n_dofs))
        ginv = np.linalg.inv(self.edge_gram)
        for e in range(self.n_edges):
            sl = self.edge_slice(e)
            out[sl, sl] = self.edge_frame(e)[3] * ginv
        return out

    # ------------------------------------------------------------------
    # projections
    # ------------------------------------------------------------------
    def vector_moments(self, m: int) -> np.ndarray:
        """``int_E v . q`` for the componentwise basis of ``[P_m]^2``.

        ``m`` is ``k`` or ``k + 1``; shape ``(2 n_poly(m), ndof)``.
        """
        if m not in (self.k, self.k + 1):
            raise ValueError("m must be k or k + 1")
        rot_ints = self.H_full[:n_poly(self.k - 1), :].T @ self.rot_star
        rows = [rot_ints[g] - self.boundary_moments[g]
                for g in range(1, n_poly(m + 1))]
        r0 = self.n_edge_dofs
        for a in range(n_poly(m - 1)):
            r = np.zeros(self.n_dofs)
            r[r0 + a] = self.h * self.area
            rows.append(r)
        return np.linalg.solve(self.split_matrix(m).T, np.array(rows))

    @cached_property
    def pi_star(self) -> np.ndarray:
        """``Pi^0_k`` in the componentwise basis of ``[P_k]^2``."""
        return np.linalg.solve(self.H2(self.k), self.vector_moments(self.k))

    @cached_property
    def pi_star_k1(self) -> np.ndarray:
        """``Pi^0_{k+1}`` in the componentwise basis of ``[P_{k+1}]^2``."""
        return np.linalg.solve(self.H2(self.k + 1),
                               self.vector_moments(self.k + 1))

    @cached_property
    def D(self) -> np.ndarray:  # noqa: N802
        """Unknowns of the componentwise basis of ``[P_k]^2``."""
        npk = n_poly(self.k)
        mono = ScaledMonomials(self.center, self.h, self.k)
        cols = []
        for i in range(2):
            for a in range(npk):
                def field(x, i=i, a=a):
                    v = np.zeros((len(x), 2))
                    v[:, i] = mono.values(x)[:, a]
                    return v
                cols.append(self.dof_values(field))
        return np.array(cols).T

    @cached_property
    def pi(self) -> np.ndarray:
        """``Pi^0_k`` in the dof basis."""
        return self.D @ self.pi_star

    # ------------------------------------------------------------------
    # local forms
    # ------------------------------------------------------------------
    def stiffness(self) -> np.ndarray:
        """``int_E mu^{-1} rot v rot w`` (exact)."""
        a = self.rot_star.T @ self.H(self.k - 1) @ self.rot_star / self.mu
        return 0.5 * (a + a.T)

    def stabilization_form(self) -> np.ndarray:
        """``S^E_e`` of ``eq:em-stab-2d`` on the unknowns."""
        rot = self.rot_star.T @ self.H(self.k - 1) @ self.rot_star
        proj = self.pi_star_k1.T @ self.H2(self.k + 1) @ self.pi_star_k1
        a = self.h * self.edge_trace_gram + self.h ** 2 * rot + proj
        return 0.5 * (a + a.T)

    def mass_consistency(self) -> np.ndarray:
        """``int_E eps Pi^0_k v . Pi^0_k w``."""
        a = self.eps * self.pi_star.T @ self.H2(self.k) @ self.pi_star
        return 0.5 * (a + a.T)

    def mass_stabilization(self) -> np.ndarray:
        """``eps S^E_e((I - Pi^0_k) v, (I - Pi^0_k) w)``."""
        r = np.eye(self.n_dofs) - self.pi
        a = self.eps * r.T @ self.stabilization_form() @ r
        return 0.5 * (a + a.T)

    def mass(self, tau: float = 1.0) -> np.ndarray:
        """Local matrix of ``[.,.]^tau_eps`` (``eq:em-form-tau``)."""
        return self.mass_consistency() + float(tau) * \
            self.mass_stabilization()

    # ------------------------------------------------------------------
    # data
    # ------------------------------------------------------------------
    def dof_values(self, field, quad_degree: int | None = None
                   ) -> np.ndarray:
        """Unknowns (E1)-(E3) of a vector field (the interpolant).

        ``field(x)`` returns an array of shape ``(n, 2)``. The (E3)
        moments use the Green formula, so that only values of the field
        are needed.
        """
        deg = 2 * self.k + 6 if quad_degree is None else int(quad_degree)
        out = np.zeros(self.n_dofs)
        npk1 = n_poly(self.k - 1)
        bnd = np.zeros(npk1)
        for e in range(self.n_edges):
            x, w, s = self.edge_rule(e, deg // 2 + 1)
            length, t = self.edge_frame(e)[3], self.edge_frame(e)[4]
            vt = np.asarray(field(x), dtype=float) @ t
            sb = s[:, None] ** np.arange(self.k + 1)[None, :]
            out[self.edge_slice(e)] = (w * vt) @ sb / length
            bnd += (w * vt) @ self.monomials.values(x)[:, :npk1]
        x, w = region_rule(self.mesh, self.region, deg)
        v = np.asarray(field(x), dtype=float)
        xs = x - self.center
        mk = self.monomials.values(x)[:, :self.n_e2]
        r0 = self.n_edge_dofs
        out[r0:r0 + self.n_e2] = np.einsum(
            "q,qi,qi,qa->a", w, v, xs, mk) / (self.h * self.area)
        if self.n_e3:
            g = self.monomials.gradients(x)[:, 1:npk1, :]
            rotq = np.stack([g[..., 1], -g[..., 0]], axis=-1)
            ints = np.einsum("q,qi,qai->a", w, v, rotq) + bnd[1:]
            out[r0 + self.n_e2:] = self.h * ints / self.area
        return out


# ----------------------------------------------------------------------
# global numbering and assembly
# ----------------------------------------------------------------------
def edge_global_map(mesh, k: int):
    """Global numbering of the edge unknowns.

    Returns
    -------
    maps : list of ndarray
        Global unknowns of the local unknowns of each element.
    n_global : int
    boundary : ndarray
        Global unknowns on the boundary faces.
    """
    k = int(k)
    nf = mesh.n_face()
    n_int = n_poly(k) + n_poly(k - 1) - 1
    maps = []
    for r in range(mesh.n_region()):
        faces = np.asarray(mesh.get_regn_face(r))
        edge = (faces[:, None] * (k + 1)
                + np.arange(k + 1)[None, :]).ravel()
        start = (k + 1) * nf + r * n_int
        maps.append(np.concatenate([edge, start + np.arange(n_int)]))
    bfaces = np.asarray(sorted(int(f) for f in mesh.bnd_face_list))
    boundary = (bfaces[:, None] * (k + 1)
                + np.arange(k + 1)[None, :]).ravel()
    return maps, (k + 1) * nf + mesh.n_region() * n_int, boundary


@dataclass
class EdgeSystem2D:
    """Global matrices of the edge space.

    ``K`` is the stiffness matrix of ``int mu^{-1} rot rot``; ``Mc`` and
    ``Ms`` are the consistency and stabilization parts of the mass
    matrix, ``M(tau) = Mc + tau Ms``. ``free`` holds the unknowns of
    ``V^e_{h,0}`` (zero tangential trace).
    """

    mesh: object
    k: int
    K: sp.csr_matrix
    Mc: sp.csr_matrix
    Ms: sp.csr_matrix
    free: np.ndarray
    maps: list
    elements: list

    @property
    def n_global(self) -> int:
        """Number of global unknowns, boundary ones included."""
        return self.K.shape[0]

    @property
    def n_free(self) -> int:
        """``dim V^e_{h,0}``."""
        return len(self.free)

    def matrices(self, tau: float = 1.0):
        """``K`` and ``M(tau)`` restricted to ``V^e_{h,0}``."""
        f = self.free
        K0 = self.K[f][:, f]  # noqa: N806
        M0 = (self.Mc + float(tau) * self.Ms)[f][:, f]  # noqa: N806
        return K0.tocsr(), M0.tocsr()


def assemble_edge2d(mesh, k: int, eps: float = 1.0, mu: float = 1.0
                    ) -> EdgeSystem2D:
    """Assemble the stiffness and the two parts of the mass matrix."""
    k = _check(k, eps, mu)
    maps, n, boundary = edge_global_map(mesh, k)
    rows, cols, vk, vc, vs = [], [], [], [], []
    elements = []
    for r in range(mesh.n_region()):
        el = EdgeLocalElement2D(mesh, r, k, eps, mu)
        elements.append(el)
        s = el.dof_signs
        sgn = s[:, None] * s[None, :]
        g = maps[r]
        rows.append(np.repeat(g, len(g)))
        cols.append(np.tile(g, len(g)))
        vk.append((sgn * el.stiffness()).ravel())
        vc.append((sgn * el.mass_consistency()).ravel())
        vs.append((sgn * el.mass_stabilization()).ravel())
    ri, ci = np.concatenate(rows), np.concatenate(cols)

    def build(v):
        return sp.coo_matrix((np.concatenate(v), (ri, ci)),
                             shape=(n, n)).tocsr()

    free = np.setdiff1d(np.arange(n), boundary)
    return EdgeSystem2D(mesh, k, build(vk), build(vc), build(vs), free,
                        maps, elements)


def edge_interpolant(mesh, k: int, field, elements=None) -> np.ndarray:
    """Global unknowns of the interpolant of ``field``.

    The local unknowns of each element are mapped to the global ones
    with ``dof_signs``; shared faces are written by each neighbour.
    """
    maps, n, _ = edge_global_map(mesh, k)
    out = np.zeros(n)
    for r in range(mesh.n_region()):
        el = (EdgeLocalElement2D(mesh, r, k) if elements is None
              else elements[r])
        out[maps[r]] = el.dof_signs * el.dof_values(field)
    return out


# ----------------------------------------------------------------------
# nodal space and discrete gradient
# ----------------------------------------------------------------------
def _nodal_offsets(mesh, k: int):
    nv, nf = mesh.n_vertex(), mesh.n_face()
    return nv, nv + k * nf, nv + k * nf + mesh.n_region() * n_poly(k)


def nodal_free_dofs(mesh, k: int) -> np.ndarray:
    """Global nodal unknowns of ``V^n_{h,0}`` (boundary ones removed)."""
    k = int(k)
    nv, nfe, n = _nodal_offsets(mesh, k)
    bv = np.asarray(sorted(int(v) for v in mesh.bnd_vrtx_list))
    bf = np.asarray(sorted(int(f) for f in mesh.bnd_face_list))
    bnd = np.concatenate([bv, (nv + bf[:, None] * k
                               + np.arange(k)[None, :]).ravel()])
    return np.setdiff1d(np.arange(n), bnd)


def nodal_interpolant(mesh, k: int, q, grad_q,
                      quad_degree: int | None = None) -> np.ndarray:
    """Global nodal unknowns of a scalar function ``q``.

    ``q(x)`` returns shape ``(n,)`` and ``grad_q(x)`` shape ``(n, 2)``.
    """
    k = int(k)
    deg = 2 * k + 6 if quad_degree is None else int(quad_degree)
    nv, nfe, n = _nodal_offsets(mesh, k)
    out = np.zeros(n)
    out[:nv] = q(np.asarray(mesh.coords, dtype=float))
    r, w = gauss_legendre(deg // 2 + 1)
    for f in range(mesh.n_face()):
        v0, v1 = mesh.get_face_vrtx(f)
        p0, p1 = mesh.coords[v0], mesh.coords[v1]
        x = p0 + r[:, None] * (p1 - p0)
        s = r - 0.5
        out[nv + k * f:nv + k * (f + 1)] = \
            (w * q(x)) @ (s[:, None] ** np.arange(k)[None, :])
    npk = n_poly(k)
    for reg in range(mesh.n_region()):
        mono = ScaledMonomials.from_region(mesh, reg, k)
        x, wq = region_rule(mesh, reg, deg)
        val = np.einsum("qi,qi->q", grad_q(x), x - mono.center)
        out[nfe + reg * npk:nfe + (reg + 1) * npk] = \
            (wq * val) @ mono.values(x) / mesh.get_regn_measure(reg)
    return out


def discrete_gradient(mesh, k: int) -> sp.csr_matrix:
    """Matrix of the gradient from the nodal to the edge unknowns.

    Global numbering on both sides. On a face of length ``L`` with the
    tangent of the face and ``s`` in ``[-1/2, 1/2]``, integration by
    parts gives::

        (1/L) int_e d_t q s^b = (1/L) [q(p1) (1/2)^b - q(p0) (-1/2)^b]
                                - (b/L) (1/L) int_e q s^(b-1).

    The (E2) unknown of ``grad q`` is ``1/h_E`` times the interior
    nodal unknown; the (E3) unknowns vanish, since ``rot grad q = 0``.
    """
    k = int(k)
    nv, nfe, n_nodal = _nodal_offsets(mesh, k)
    _, n_edge, _ = edge_global_map(mesh, k)
    rows, cols, vals = [], [], []
    for f in range(mesh.n_face()):
        v0, v1 = mesh.get_face_vrtx(f)
        length = float(mesh.get_face_measure(f))
        for b in range(k + 1):
            row = (k + 1) * f + b
            rows += [row, row]
            cols += [int(v1), int(v0)]
            vals += [0.5 ** b / length, -(-0.5) ** b / length]
            if b > 0:
                rows.append(row)
                cols.append(nv + k * f + b - 1)
                vals.append(-b / length)
    npk = n_poly(k)
    n_int = npk + n_poly(k - 1) - 1
    e0 = (k + 1) * mesh.n_face()
    for r in range(mesh.n_region()):
        h = float(mesh.h_regn(r))
        for a in range(npk):
            rows.append(e0 + r * n_int + a)
            cols.append(nfe + r * npk + a)
            vals.append(1.0 / h)
    return sp.coo_matrix((vals, (rows, cols)),
                         shape=(n_edge, n_nodal)).tocsr()
