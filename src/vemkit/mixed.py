"""Mixed virtual elements for the Darcy problem in 2D.

Book, Chapter 15. The local space of Beirao da Veiga, Brezzi, Marini and
Russo (M2AN 2016), ``eq:mix-local-space``::

    V_k(E) = { v : v . n in P_k(e) on every edge e,
               div v in P_k(E), rot v in P_{k-1}(E) },   k >= 0,

with dimension ``(k + 1) N + (k + 1)^2 - 1`` (``eq:mix-dim``), and the
discontinuous pressures of degree ``k``.

Local unknowns, in this order (``eq:mix-dofs-F1``-``eq:mix-dofs-F3``):

- (F1) ``(1/|e|) int_e v . n_e m^e_b``, ``0 <= b <= k``, edge by edge in
  the order of ``mesh.get_regn_face``; ``n_e`` is the outward normal of
  the element and ``m^e_b = s^b`` with ``s = (x - x_e) . t_e / |e|``,
  ``t_e`` the tangent in the counterclockwise direction of the element;
- (F2) ``(h_E/|E|) int_E v . grad m_a``, ``1 <= |a| <= k``;
- (F3) ``(1/(h_E |E|)) int_E v . x_perp m_a``, ``|a| <= k - 1``, with
  ``x_perp = (-(y - y_E), x - x_E)`` (``eq:mix-xperp``).

Polynomial fields of ``[P_k]^2`` are written componentwise in the scaled
monomials: ``(m_a, 0)`` for ``a < n_poly(k)``, then ``(0, m_a)``.

Matrices of ``MixedLocalElement``:

- ``div_star`` (``n_poly(k) x ndof``): the divergence, a polynomial of
  degree ``k``, from (F1) and (F2) by Green's formula
  (``lem:mix-div``, ``eq:mix-div-moments``);
- ``M`` (``2 n_poly(k) x ndof``): ``int_E v . q`` for the componentwise
  basis of ``[P_k]^2``, from the split ``[P_k]^2 = grad P_{k+1} + x_perp
  P_{k-1}`` (``eq:mix-split``) and ``eq:mix-projection-moments``;
- ``pi_star = H_2^{-1} M`` and ``pi = D pi_star``: the ``L^2``
  projection onto ``[P_k]^2`` in the componentwise basis and in the dof
  basis; ``D`` holds the dofs of the componentwise basis;
- ``stiffness``: ``pi_star^T A_K pi_star + nu_E |E| (I - pi)^T
  (I - pi)``, with ``A_K = int_E K^{-1} p . q`` and ``nu_E`` the mean
  eigenvalue of ``K^{-1}`` (``eq:mix-stab-dofi``);
- ``divergence``: ``b(v, q) = -int_E div v q`` on the monomials of
  degree ``k`` (shape ``n_poly(k) x ndof``).

Global unknowns: ``k + 1`` flux unknowns per mesh face, oriented by the
face (normal ``(t_y, -t_x)`` of the face tangent from its first to its
second vertex, edge polynomials in the same direction), then the
interior unknowns element by element, then the pressures, ``n_poly(k)``
per element. A local edge unknown of degree ``b`` equals the global one
times ``sigma^(b + 1)``, ``sigma = +1`` if the element is the left
region of the face (``mesh.ok_regn_face``) and ``-1`` otherwise.

The permeability ``K`` is a constant symmetric positive definite
matrix. The pressure is prescribed on the boundary (natural condition,
``-int_{boundary} g v . n`` on the right-hand side).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import cached_property

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .polynomials import ScaledMonomials, exponents, index, n_poly
from .quadrature import gauss_legendre, gram_matrix, region_rule

__all__ = [
    "MixedErrorRecord",
    "MixedLocalElement",
    "MixedProblem",
    "MixedSolution",
    "PolynomialPressure",
    "SinePressure",
    "compute_mixed_errors",
    "mixed_dimension",
    "mixed_global_map",
    "solve_mixed",
    "write_mixed_csv",
]


def mixed_dimension(k: int, n_edges: int) -> int:
    """Dimension of ``V_k(E)`` (``eq:mix-dim``)."""
    return (k + 1) * n_edges + (k + 1) ** 2 - 1


def _check_tensor(K) -> np.ndarray:  # noqa: N803
    K = np.asarray(K, dtype=float)  # noqa: N806
    if K.shape != (2, 2) or not np.allclose(K, K.T):
        raise ValueError("K must be a symmetric 2 x 2 matrix")
    if np.linalg.eigvalsh(K)[0] <= 0.0:
        raise ValueError("K must be positive definite")
    return K


class MixedLocalElement:
    """Local mixed virtual element of degree ``k >= 0``.

    Parameters
    ----------
    mesh : meshmanager.Mesh2D
    region : int
    k : int
        Degree, ``k >= 0``.
    K : array_like, shape (2, 2), optional
        Constant permeability (default the identity).
    """

    def __init__(self, mesh, region: int, k: int, K=None) -> None:  # noqa: N803
        k = int(k)
        if k < 0:
            raise ValueError(f"degree must be >= 0, got {k}")
        self.mesh = mesh
        self.region = int(region)
        self.k = k
        self.K = _check_tensor(np.eye(2) if K is None else K)
        self.Kinv = np.linalg.inv(self.K)
        self.monomials = ScaledMonomials.from_region(mesh, region, k + 1)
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
    def n_poly(self) -> int:
        """``dim P_k``."""
        return n_poly(self.k)

    @property
    def n_edge_dofs(self) -> int:
        """Number of (F1) unknowns."""
        return (self.k + 1) * self.n_edges

    @property
    def n_f2(self) -> int:
        """Number of (F2) unknowns."""
        return n_poly(self.k) - 1

    @property
    def n_f3(self) -> int:
        """Number of (F3) unknowns."""
        return n_poly(self.k - 1)

    @property
    def n_interior(self) -> int:
        """Number of interior unknowns, (F2) and (F3)."""
        return self.n_f2 + self.n_f3

    @property
    def n_dofs(self) -> int:
        """Dimension of ``V_k(E)``."""
        return self.n_edge_dofs + self.n_interior

    def edge_slice(self, edge: int) -> slice:
        """Local (F1) unknowns of edge ``edge``."""
        return slice((self.k + 1) * edge, (self.k + 1) * (edge + 1))

    @cached_property
    def edge_signs(self) -> np.ndarray:
        """``sigma`` of each edge (``+1`` if the face points outward)."""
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
        """``p0, p1``, midpoint, length, unit tangent and outward normal."""
        p0 = self.vertices[edge]
        p1 = self.vertices[(edge + 1) % self.n_edges]
        d = p1 - p0
        length = float(np.linalg.norm(d))
        t = d / length
        return p0, p1, 0.5 * (p0 + p1), length, t, np.array([t[1], -t[0]])

    def edge_rule(self, edge: int, n_points: int):
        """Gauss-Legendre points, weights (summing to ``|e|``), ``s``."""
        p0, p1, mid, length, t, _ = self.edge_frame(edge)
        r, w = gauss_legendre(n_points)
        x = p0 + r[:, None] * (p1 - p0)
        return x, w * length, (x - mid) @ t / length

    @cached_property
    def edge_gram(self) -> np.ndarray:
        """``(1/|e|) int_e s^b s^c``, the same on every edge."""
        r, w = gauss_legendre(self.k + 1)
        s = r - 0.5
        v = s[:, None] ** np.arange(self.k + 1)[None, :]
        return (w[:, None] * v).T @ v

    # ------------------------------------------------------------------
    # polynomial algebra
    # ------------------------------------------------------------------
    @cached_property
    def H_full(self) -> np.ndarray:  # noqa: N802
        """``int_E m_a m_b`` for ``|a|, |b| <= k + 1``."""
        return gram_matrix(self.monomials, self.vertices)

    @cached_property
    def H(self) -> np.ndarray:  # noqa: N802
        """``int_E m_a m_b`` for ``|a|, |b| <= k``."""
        n = self.n_poly
        return self.H_full[:n, :n]

    def _grad_coeffs(self, gamma: int) -> np.ndarray:
        """``grad m_gamma`` in the componentwise basis of degree k + 1."""
        npk1 = n_poly(self.k + 1)
        out = np.zeros(2 * npk1)
        for i in range(2):
            d = self.monomials.derivative_matrix(i, self.k + 1)[:, gamma]
            out[i * npk1:i * npk1 + len(d)] = d
        return out

    def _xperp_coeffs(self, alpha: int) -> np.ndarray:
        """``x_perp m_alpha`` in the componentwise basis of degree k + 1."""
        npk1 = n_poly(self.k + 1)
        a = exponents(self.k + 1)[alpha]
        out = np.zeros(2 * npk1)
        out[index(a + np.array([0, 1]))] = -self.h
        out[npk1 + index(a + np.array([1, 0]))] = self.h
        return out

    def _component_coeffs(self) -> np.ndarray:
        """Componentwise basis of ``[P_k]^2`` in that of degree k + 1."""
        npk, npk1 = self.n_poly, n_poly(self.k + 1)
        out = np.zeros((2 * npk1, 2 * npk))
        for i in range(2):
            out[i * npk1:i * npk1 + npk, i * npk:(i + 1) * npk] = np.eye(npk)
        return out

    @cached_property
    def _vector_gram(self) -> np.ndarray:
        z = np.zeros_like(self.H_full)
        return np.block([[self.H_full, z], [z, self.H_full]])

    @cached_property
    def split_matrix(self) -> np.ndarray:
        """Matrix of the split of ``[P_k]^2`` (``eq:mix-split``).

        Columns: ``grad m_g`` (``1 <= |g| <= k+1``) and ``x_perp m_a``
        (``|a| <= k-1``), in the componentwise basis of ``[P_k]^2``.
        Square of size ``2 n_poly(k)`` and invertible (``eq:mix-split``).
        """
        cols = [self._grad_coeffs(g) for g in range(1, n_poly(self.k + 1))]
        cols += [self._xperp_coeffs(a) for a in range(self.n_f3)]
        full = np.array(cols).T
        sel = self._component_coeffs()
        return sel.T @ full

    # ------------------------------------------------------------------
    # degrees of freedom of polynomial fields
    # ------------------------------------------------------------------
    @cached_property
    def D(self) -> np.ndarray:  # noqa: N802
        """Unknowns of the componentwise basis, ``ndof x 2 n_poly(k)``."""
        npk = self.n_poly
        out = np.zeros((self.n_dofs, 2 * npk))
        m = ScaledMonomials(self.center, self.h, self.k)
        for e in range(self.n_edges):
            x, w, s = self.edge_rule(e, self.k + 2)
            n = self.edge_frame(e)[5]
            length = self.edge_frame(e)[3]
            mv = m.values(x)
            sb = s[:, None] ** np.arange(self.k + 1)[None, :]
            for i in range(2):
                out[self.edge_slice(e), i * npk:(i + 1) * npk] = \
                    (w[:, None] * sb).T @ (n[i] * mv) / length
        comp = self._component_coeffs()
        vg = self._vector_gram
        r0 = self.n_edge_dofs
        for j, g in enumerate(range(1, npk)):
            out[r0 + j] = (self.h / self.area) * (
                self._grad_coeffs(g) @ vg @ comp)
        r0 += self.n_f2
        for a in range(self.n_f3):
            out[r0 + a] = self._xperp_coeffs(a) @ vg @ comp / (
                self.h * self.area)
        return out

    # ------------------------------------------------------------------
    # divergence and moments from the unknowns
    # ------------------------------------------------------------------
    @cached_property
    def boundary_moments(self) -> np.ndarray:
        """``sum_e int_e v . n m_g`` for ``|g| <= k + 1``.

        Shape ``(n_poly(k+1), ndof)``; ``v . n`` on each edge is the
        polynomial of degree ``k`` with the (F1) moments.
        """
        out = np.zeros((n_poly(self.k + 1), self.n_dofs))
        ginv = np.linalg.inv(self.edge_gram)
        for e in range(self.n_edges):
            x, w, s = self.edge_rule(e, self.k + 2)
            sb = s[:, None] ** np.arange(self.k + 1)[None, :]
            ints = (w[:, None] * self.monomials.values(x)).T @ sb
            out[:, self.edge_slice(e)] = ints @ ginv
        return out

    @cached_property
    def grad_moments(self) -> np.ndarray:
        """``int_E v . grad m_a`` for ``|a| <= k`` from (F2)."""
        out = np.zeros((self.n_poly, self.n_dofs))
        r0 = self.n_edge_dofs
        for j in range(self.n_f2):
            out[j + 1, r0 + j] = self.area / self.h
        return out

    @cached_property
    def div_moments(self) -> np.ndarray:
        """``int_E div v m_a``, ``|a| <= k`` (Green's formula)."""
        return self.boundary_moments[:self.n_poly] - self.grad_moments

    @cached_property
    def div_star(self) -> np.ndarray:
        """Coefficients of ``div v`` in the monomials of degree ``k``."""
        return np.linalg.solve(self.H, self.div_moments)

    @cached_property
    def divergence(self) -> np.ndarray:
        """``b(v, q) = -int_E div v q``, rows the monomials of P_k."""
        return -self.div_moments

    @cached_property
    def split_moments(self) -> np.ndarray:
        """``int_E v . w`` for the columns of ``split_matrix``."""
        npk1 = n_poly(self.k + 1)
        rows = []
        # gradients of degree <= k from (F2), of degree k + 1 by Green
        green = self.boundary_moments - (
            self.H_full[:, :self.n_poly] @ self.div_star)
        for g in range(1, npk1):
            rows.append(self.grad_moments[g] if g < self.n_poly
                        else green[g])
        r0 = self.n_edge_dofs + self.n_f2
        for a in range(self.n_f3):
            r = np.zeros(self.n_dofs)
            r[r0 + a] = self.h * self.area
            rows.append(r)
        return np.array(rows).reshape(len(rows), self.n_dofs)

    @cached_property
    def M(self) -> np.ndarray:  # noqa: N802
        """``int_E v . q`` for the componentwise basis of ``[P_k]^2``."""
        return np.linalg.solve(self.split_matrix.T, self.split_moments)

    @cached_property
    def H2(self) -> np.ndarray:  # noqa: N802
        """Gram matrix of the componentwise basis of ``[P_k]^2``."""
        z = np.zeros_like(self.H)
        return np.block([[self.H, z], [z, self.H]])

    @cached_property
    def pi_star(self) -> np.ndarray:
        """``L^2`` projection onto ``[P_k]^2``, componentwise basis."""
        return np.linalg.solve(self.H2, self.M)

    @cached_property
    def pi(self) -> np.ndarray:
        """``L^2`` projection onto ``[P_k]^2`` in the dof basis."""
        return self.D @ self.pi_star

    # ------------------------------------------------------------------
    # local forms
    # ------------------------------------------------------------------
    @cached_property
    def A_K(self) -> np.ndarray:  # noqa: N802
        """``int_E K^{-1} p . q`` on the componentwise basis."""
        return np.kron(self.Kinv, self.H)

    @property
    def nu(self) -> float:
        """Mean eigenvalue of ``K^{-1}``."""
        return 0.5 * float(np.trace(self.Kinv))

    def consistency(self) -> np.ndarray:
        """``int_E K^{-1} Pi u . Pi v``."""
        return self.pi_star.T @ self.A_K @ self.pi_star

    def stabilization(self) -> np.ndarray:
        """``nu_E |E| (I - pi)^T (I - pi)`` (``eq:mix-stab-dofi``)."""
        r = np.eye(self.n_dofs) - self.pi
        return self.nu * self.area * (r.T @ r)

    def stiffness(self) -> np.ndarray:
        """Local matrix of ``a_h`` (``eq:mix-local-form``)."""
        return self.consistency() + self.stabilization()

    # ------------------------------------------------------------------
    # data
    # ------------------------------------------------------------------
    def dof_values(self, field, quad_degree: int | None = None
                   ) -> np.ndarray:
        """Unknowns (F1)-(F3) of a vector field (the interpolant).

        ``field(x)`` returns an array of shape ``(n, 2)``.
        """
        deg = 2 * self.k + 6 if quad_degree is None else int(quad_degree)
        out = np.zeros(self.n_dofs)
        for e in range(self.n_edges):
            x, w, s = self.edge_rule(e, deg // 2 + 1)
            n, length = self.edge_frame(e)[5], self.edge_frame(e)[3]
            vn = np.asarray(field(x), dtype=float) @ n
            sb = s[:, None] ** np.arange(self.k + 1)[None, :]
            out[self.edge_slice(e)] = (w * vn) @ sb / length
        x, w = region_rule(self.mesh, self.region, deg)
        v = np.asarray(field(x), dtype=float)
        if self.n_interior:
            g = self.monomials.gradients(x)[:, 1:self.n_poly, :]
            out[self.n_edge_dofs:self.n_edge_dofs + self.n_f2] = \
                (self.h / self.area) * np.einsum("q,qi,qai->a", w, v, g)
            mk = self.monomials.values(x)[:, :self.n_f3]
            xp = np.column_stack([-(x[:, 1] - self.center[1]),
                                  x[:, 0] - self.center[0]])
            out[self.n_edge_dofs + self.n_f2:] = np.einsum(
                "q,qi,qi,qa->a", w, v, xp, mk) / (self.h * self.area)
        return out

    def pressure_load(self, f, quad_degree: int | None = None
                      ) -> np.ndarray:
        """``-int_E f m_a``, ``|a| <= k`` (``eq:mix-discrete``)."""
        deg = 2 * self.k + 6 if quad_degree is None else int(quad_degree)
        x, w = region_rule(self.mesh, self.region, deg)
        return -(w * np.asarray(f(x), dtype=float)) @ \
            self.monomials.values(x)[:, :self.n_poly]

    def boundary_load(self, edge: int, g, n_points: int | None = None
                      ) -> np.ndarray:
        """``-int_e g v . n`` on the (F1) unknowns of ``edge``."""
        x, w, s = self.edge_rule(edge, self.k + 4 if n_points is None
                                 else int(n_points))
        sb = s[:, None] ** np.arange(self.k + 1)[None, :]
        gm = (w * np.asarray(g(x), dtype=float)) @ sb
        return -np.linalg.solve(self.edge_gram, gm)

    def pressure_projection(self, p, quad_degree: int | None = None
                            ) -> np.ndarray:
        """Coefficients of ``Pi^0_k p`` in the monomials of degree k."""
        deg = 2 * self.k + 6 if quad_degree is None else int(quad_degree)
        x, w = region_rule(self.mesh, self.region, deg)
        rhs = (w * np.asarray(p(x), dtype=float)) @ \
            self.monomials.values(x)[:, :self.n_poly]
        return np.linalg.solve(self.H, rhs)


# ----------------------------------------------------------------------
# problems
# ----------------------------------------------------------------------
@dataclass
class MixedProblem:
    """Darcy problem with a known exact pressure.

    ``u = -K grad p``, ``div u = f``, ``p = g`` on the boundary.
    ``pressure(x)``, ``gradient(x)`` (shape ``(n, 2)``) and
    ``hessian(x)`` (shape ``(n, 2, 2)``) describe ``p``; ``K`` is
    constant.
    """

    name: str
    pressure: object
    gradient: object
    hessian: object
    K: np.ndarray

    def __post_init__(self) -> None:
        """Check the permeability."""
        self.K = _check_tensor(self.K)

    def flux(self, x) -> np.ndarray:
        """``u = -K grad p``."""
        return -np.asarray(self.gradient(x)) @ self.K.T

    def source(self, x) -> np.ndarray:
        """``f = div u = -K : hess p``."""
        return -np.einsum("ij,qij->q", self.K, np.asarray(self.hessian(x)))


def SinePressure(K=None) -> MixedProblem:  # noqa: N802, N803
    """``p = sin(pi x) sin(pi y)`` on the unit square (zero boundary)."""
    pi = np.pi

    def p(x):
        return np.sin(pi * x[:, 0]) * np.sin(pi * x[:, 1])

    def grad(x):
        return pi * np.column_stack(
            [np.cos(pi * x[:, 0]) * np.sin(pi * x[:, 1]),
             np.sin(pi * x[:, 0]) * np.cos(pi * x[:, 1])])

    def hess(x):
        s = np.sin(pi * x[:, 0]) * np.sin(pi * x[:, 1])
        c = np.cos(pi * x[:, 0]) * np.cos(pi * x[:, 1])
        out = np.empty((len(x), 2, 2))
        out[:, 0, 0] = out[:, 1, 1] = -pi ** 2 * s
        out[:, 0, 1] = out[:, 1, 0] = pi ** 2 * c
        return out

    return MixedProblem("sine", p, grad, hess,
                        np.eye(2) if K is None else K)


def PolynomialPressure(degree: int, K=None, seed: int = 0  # noqa: N802, N803
                       ) -> MixedProblem:
    """Random polynomial pressure of the given degree (patch tests).

    Monomials of ``x - 1/2`` with standard normal coefficients.
    """
    rng = np.random.default_rng(seed)
    m = ScaledMonomials([0.5, 0.5], 1.0, degree)
    c = rng.standard_normal(m.n_poly)

    def p(x):
        return m.values(x) @ c

    def grad(x):
        return np.einsum("qai,a->qi", m.gradients(x), c)

    def hess(x):
        return np.einsum("qaij,a->qij", m.hessians(x), c)

    return MixedProblem(f"poly{degree}", p, grad, hess,
                        np.eye(2) if K is None else K)


# ----------------------------------------------------------------------
# global system
# ----------------------------------------------------------------------
def mixed_global_map(mesh, k: int):
    """Global numbering of the flux and pressure unknowns.

    Returns
    -------
    flux_maps : list of ndarray
        Global flux unknowns of the local unknowns of each element.
    n_flux, n_pressure : int
    """
    k = int(k)
    nf = mesh.n_face()
    n_int = n_poly(k) - 1 + n_poly(k - 1)
    maps = []
    for r in range(mesh.n_region()):
        faces = np.asarray(mesh.get_regn_face(r))
        edge = (faces[:, None] * (k + 1)
                + np.arange(k + 1)[None, :]).ravel()
        start = (k + 1) * nf + r * n_int
        maps.append(np.concatenate([edge, start + np.arange(n_int)]))
    return maps, (k + 1) * nf + mesh.n_region() * n_int, \
        mesh.n_region() * n_poly(k)


@dataclass
class MixedSolution:
    """Discrete flux and pressure with the local elements."""

    mesh: object
    k: int
    flux: np.ndarray
    pressure: np.ndarray
    elements: list
    flux_maps: list
    residual: float

    def local_flux(self, region: int) -> np.ndarray:
        """Local unknowns of the flux on ``region``."""
        el = self.elements[region]
        return el.dof_signs * self.flux[self.flux_maps[region]]

    def local_pressure(self, region: int) -> np.ndarray:
        """Coefficients of ``p_h`` on ``region`` (monomials of P_k)."""
        n = n_poly(self.k)
        return self.pressure[region * n:(region + 1) * n]


def solve_mixed(mesh, k: int, problem: MixedProblem) -> MixedSolution:
    """Assemble and solve the mixed problem ``eq:mix-discrete``.

    The pressure ``problem.pressure`` is prescribed on the boundary.
    The saddle-point system ``eq:mix-matrix`` is solved by a sparse LU
    factorization.
    """
    maps, n_u, n_p = mixed_global_map(mesh, k)
    bnd = set(int(f) for f in mesh.bnd_face_list)
    npk = n_poly(k)
    ra, ca, va, rb, cb, vb = [], [], [], [], [], []
    G = np.zeros(n_u)  # noqa: N806
    F = np.zeros(n_p)  # noqa: N806
    elements = []
    for r in range(mesh.n_region()):
        el = MixedLocalElement(mesh, r, k, problem.K)
        elements.append(el)
        s = el.dof_signs
        gu = maps[r]
        a = s[:, None] * el.stiffness() * s[None, :]
        b = el.divergence * s[None, :]
        gp = r * npk + np.arange(npk)
        ra.append(np.repeat(gu, len(gu)))
        ca.append(np.tile(gu, len(gu)))
        va.append(a.ravel())
        rb.append(np.repeat(gp, len(gu)))
        cb.append(np.tile(gu, len(gp)))
        vb.append(b.ravel())
        F[gp] += el.pressure_load(problem.source)
        for e, f in enumerate(el.faces):
            if int(f) in bnd:
                sl = el.edge_slice(e)
                G[gu[sl]] += s[sl] * el.boundary_load(e, problem.pressure)
    A = sp.coo_matrix((np.concatenate(va), (np.concatenate(ra),  # noqa: N806
                                             np.concatenate(ca))),
                      shape=(n_u, n_u))
    B = sp.coo_matrix((np.concatenate(vb), (np.concatenate(rb),  # noqa: N806
                                             np.concatenate(cb))),
                      shape=(n_p, n_u))
    S = sp.bmat([[A, B.T], [B, None]], format="csc")  # noqa: N806
    rhs = np.concatenate([G, F])
    x = spla.spsolve(S, rhs)
    res = float(np.linalg.norm(S @ x - rhs) / max(np.linalg.norm(rhs),
                                                   1e-300))
    return MixedSolution(mesh, int(k), x[:n_u], x[n_u:], elements, maps,
                         res)


# ----------------------------------------------------------------------
# errors
# ----------------------------------------------------------------------
@dataclass
class MixedErrorRecord:
    """Errors of one mixed run.

    - ``flux``: ``||u - Pi^0_k u_h||``;
    - ``div``: ``||f - div u_h||``;
    - ``pressure``: ``||p - p_h||``;
    - ``pressure_proj``: ``||Pi^0_k p - p_h||`` (superconvergence).

    The relative errors divide by the norm of the exact field.
    """

    problem: str
    k: int
    n_region: int
    n_flux: int
    n_pressure: int
    h_max: float
    residual: float
    flux_abs: float
    flux_rel: float
    div_abs: float
    div_rel: float
    pressure_abs: float
    pressure_rel: float
    pressure_proj_abs: float
    pressure_proj_rel: float

    def as_dict(self) -> dict:
        """Return the record as a dictionary."""
        return asdict(self)


def compute_mixed_errors(sol: MixedSolution, problem: MixedProblem,
                         quad_degree: int | None = None
                         ) -> MixedErrorRecord:
    """Errors of ``sol`` against the exact solution of ``problem``."""
    k = sol.k
    deg = 2 * k + 8 if quad_degree is None else int(quad_degree)
    sq = dict(u=0.0, un=0.0, d=0.0, dn=0.0, p=0.0, pn=0.0, pp=0.0)
    for r, el in enumerate(sol.elements):
        x, w = region_rule(sol.mesh, r, deg)
        m = el.monomials.values(x)[:, :el.n_poly]
        uh = sol.local_flux(r)
        ph = m @ sol.local_pressure(r)
        c = el.pi_star @ uh
        pu = np.column_stack([m @ c[:el.n_poly], m @ c[el.n_poly:]])
        u = problem.flux(x)
        f = problem.source(x)
        p = problem.pressure(x)
        pproj = m @ el.pressure_projection(problem.pressure, deg)
        sq["u"] += w @ np.sum((u - pu) ** 2, axis=1)
        sq["un"] += w @ np.sum(u ** 2, axis=1)
        sq["d"] += w @ (f - m @ (el.div_star @ uh)) ** 2
        sq["dn"] += w @ f ** 2
        sq["p"] += w @ (p - ph) ** 2
        sq["pn"] += w @ p ** 2
        sq["pp"] += w @ (pproj - ph) ** 2
    rt = {key: float(np.sqrt(v)) for key, v in sq.items()}

    def rel(a, b):
        return a / b if b > 0 else a

    return MixedErrorRecord(
        problem.name, k, sol.mesh.n_region(), len(sol.flux),
        len(sol.pressure), float(sol.mesh.h_max()), float(sol.residual),
        rt["u"], rel(rt["u"], rt["un"]), rt["d"], rel(rt["d"], rt["dn"]),
        rt["p"], rel(rt["p"], rt["pn"]), rt["pp"], rel(rt["pp"], rt["pn"]))


def write_mixed_csv(path, records) -> None:
    """Write ``MixedErrorRecord`` objects to a CSV file."""
    names = list(MixedErrorRecord.__dataclass_fields__)
    with open(path, "w") as out:
        out.write(",".join(names) + "\n")
        for r in records:
            d = r.as_dict()
            out.write(",".join(repr(d[n]) if isinstance(d[n], float)
                               else str(d[n]) for n in names) + "\n")
