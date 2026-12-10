"""Local virtual element of degree k for plane linear elasticity.

Book, Chapter 20, Sections 20.2-20.3. The displacement space is the
componentwise space ``[V_k(E)]^2`` of Chapter 4 (``eq:ela-local-space``),
with the degrees of freedom of ``vemkit.local2d.LocalElement`` for each
component. The local unknowns are ordered component by component: the
``n`` dofs of the first component, then the ``n`` dofs of the second.

Vector polynomial basis of ``[P_k]^2`` (``nv = 2 n_poly(k)`` fields):

- 0, 1: the translations ``(1, 0)`` and ``(0, 1)``;
- 2: the rotation ``(m_y, -m_x)`` (``m`` scaled monomials);
- then ``(m_a, 0)`` for ``|a| >= 1`` and ``(0, m_a)`` for ``|a| >= 1``,
  ``a != (1, 0)``.

``T`` (``nv x nv``) writes this basis in the component basis
``(m_a, 0), (0, m_a)``. Matrices (notation of ``LocalElement``):

- ``D`` (``2n x nv``): dofs of the basis fields;
- ``B(energy)`` (``nv x 2n``): ``int_E eps(q_A) : eps(v)`` by Green's
  formula (``eq:ela-green``) for ``energy="eps"``, or ``int_E C eps(q_A)
  : eps(v) = 2 mu (...) + lambda int_E div q_A div v`` for
  ``energy="C"``; rows 0-2 replaced by the conditions that fix the rigid
  motion (boundary means of the two components and of the tangential
  component, Section 20.2);
- ``G(energy) = B D``; ``pi_star(energy) = G^{-1} B`` and ``pi(energy) =
  D pi_star``: the projection ``Pi^eps`` (``eq:ela-projection``) or
  ``Pi^C``, orthogonal for the elastic energy;
- ``pi_div_star`` (``n_poly(k-1) x 2n``): the ``L^2`` projection of the
  divergence onto ``P_{k-1}`` (``eq:ela-div-proj``).

Local forms:

- ``form="standard"`` (``eq:ela-local-form``, ``eq:ela-stab``):
  ``pi_star(C)^T G_C pi_star(C) + tau (2 mu + lambda) (I - pi(C))^T
  (I - pi(C))``, with ``G_C = int_E C eps(q_A) : eps(q_B)``. The
  projection must be ``Pi^C``: with ``Pi^eps`` the volumetric term is
  not exact on ``[P_k]^2`` for ``k >= 3`` (test
  ``test_strain_projection_breaks_consistency_of_standard_form``);
- ``form="split"`` (``eq:ela-split-form``): ``2 mu (pi_star(eps)^T
  G_eps pi_star(eps) + tau (I - pi(eps))^T (I - pi(eps))) + lambda
  pi_div_star^T H_{k-1} pi_div_star``; the shear part is exact on
  ``[P_k]^2`` with ``Pi^eps``, the volumetric part because the
  divergence of ``[P_k]^2`` lies in ``P_{k-1}``.
"""

from __future__ import annotations

from functools import cached_property

import numpy as np

from .local2d import LocalElement
from .polynomials import index, n_poly
from .quadrature import region_rule

__all__ = ["ENERGIES", "FORMS", "LOADS", "ElasticLocalElement",
           "lame_from_young"]

FORMS = ("standard", "split")
ENERGIES = ("eps", "C")
LOADS = ("low", "enhanced")


def lame_from_young(young: float, poisson: float) -> tuple[float, float]:
    """Lame parameters ``(lambda, mu)`` of an isotropic material.

    Plane strain: ``lambda = E nu / ((1 + nu)(1 - 2 nu))``,
    ``mu = E / (2 (1 + nu))``; ``nu`` must lie in ``(-1, 1/2)``.
    """
    if not -1.0 < poisson < 0.5:
        raise ValueError("Poisson's ratio must lie in (-1, 1/2)")
    lam = young * poisson / ((1.0 + poisson) * (1.0 - 2.0 * poisson))
    mu = young / (2.0 * (1.0 + poisson))
    return lam, mu


class ElasticLocalElement:
    """Local virtual element of degree ``k`` for plane elasticity.

    Parameters
    ----------
    mesh : meshmanager.Mesh2D
    region : int
    k : int
        Degree, ``k >= 1``.
    lam, mu : float
        Lame parameters, ``mu > 0`` and ``lam >= 0``.
    """

    def __init__(self, mesh, region: int, k: int, lam: float,
                 mu: float) -> None:
        if mu <= 0.0 or lam < 0.0:
            raise ValueError("need mu > 0 and lam >= 0")
        self.scalar = LocalElement(mesh, region, k)
        self.mesh = mesh
        self.region = int(region)
        self.k = self.scalar.k
        self.lam = float(lam)
        self.mu = float(mu)
        self.monomials = self.scalar.monomials
        self.area = self.scalar.area
        self._proj = {}

    # ------------------------------------------------------------------
    # sizes
    # ------------------------------------------------------------------
    @property
    def n_scalar(self) -> int:
        """Number of dofs of one component."""
        return self.scalar.n_dofs

    @property
    def n_dofs(self) -> int:
        """Number of local dofs, ``2 n_scalar``."""
        return 2 * self.scalar.n_dofs

    @property
    def n_vpoly(self) -> int:
        """Dimension of ``[P_k]^2``."""
        return 2 * n_poly(self.k)

    def component_dofs(self, c: int) -> slice:
        """Local indices of the dofs of component ``c`` (0 or 1)."""
        n = self.n_scalar
        return slice(c * n, (c + 1) * n)

    # ------------------------------------------------------------------
    # vector polynomial basis
    # ------------------------------------------------------------------
    @cached_property
    def T(self) -> np.ndarray:  # noqa: N802
        """Vector basis in the component basis (columns)."""
        npk = n_poly(self.k)
        ix, iy = index((1, 0)), index((0, 1))
        cols = []

        def field(cx=None, cy=None):
            col = np.zeros(2 * npk)
            for a, v in (cx or {}).items():
                col[a] = v
            for a, v in (cy or {}).items():
                col[npk + a] = v
            cols.append(col)

        field({0: 1.0})
        field(cy={0: 1.0})
        field({iy: 1.0}, {ix: -1.0})
        for a in range(1, npk):
            field({a: 1.0})
        for a in range(1, npk):
            if a != ix:
                field(cy={a: 1.0})
        return np.array(cols).T

    @cached_property
    def _strain_operators(self):
        """Strain and divergence operators on the component basis.

        Coefficients (degree ``k - 1``) of ``eps_11, eps_22, eps_12``
        and ``div``.
        """
        dx = self.monomials.derivative_matrix(0)
        dy = self.monomials.derivative_matrix(1)
        z = np.zeros_like(dx)
        e11 = np.hstack([dx, z])
        e22 = np.hstack([z, dy])
        e12 = 0.5 * np.hstack([dy, dx])
        div = np.hstack([dx, dy])
        return e11, e22, e12, div

    @cached_property
    def _H_low(self) -> np.ndarray:  # noqa: N802
        """``int_E m_a m_b`` for ``|a|, |b| <= k - 1``."""
        m = n_poly(self.k - 1)
        return self.scalar.H_monomials[:m, :m]

    @cached_property
    def G_eps(self) -> np.ndarray:  # noqa: N802
        """``int_E eps(q_A) : eps(q_B)`` in the vector basis (exact)."""
        e11, e22, e12, _ = self._strain_operators
        h = self._H_low
        g = e11.T @ h @ e11 + e22.T @ h @ e22 + 2.0 * e12.T @ h @ e12
        return self.T.T @ g @ self.T

    @cached_property
    def G_div(self) -> np.ndarray:  # noqa: N802
        """``int_E div q_A div q_B`` in the vector basis (exact)."""
        div = self._strain_operators[3]
        return self.T.T @ div.T @ self._H_low @ div @ self.T

    @cached_property
    def G_C(self) -> np.ndarray:  # noqa: N802
        """``int_E C eps(q_A) : eps(q_B) = 2 mu G_eps + lambda G_div``."""
        return 2.0 * self.mu * self.G_eps + self.lam * self.G_div

    # ------------------------------------------------------------------
    # dofs, Green's formula and the projections
    # ------------------------------------------------------------------
    @cached_property
    def D(self) -> np.ndarray:  # noqa: N802
        """Dofs of the vector basis, shape ``(2n, nv)``."""
        ds = self.scalar.D
        n, npk = ds.shape
        dc = np.zeros((2 * n, 2 * npk))
        dc[:n, :npk] = ds
        dc[n:, npk:] = ds
        return dc @ self.T

    def _edges(self):
        """Edge data, counterclockwise.

        Per edge: points, weights, local dof indices, unit normal and
        unit tangent.
        """
        dofs = self.scalar.dofs
        for e in range(dofs.n_vertex):
            pts, w, idx = dofs.edge_rule(e)
            t = pts[-1] - pts[0]
            t = t / np.linalg.norm(t)
            yield pts, w, idx, np.array([t[1], -t[0]]), t

    @cached_property
    def boundary_length(self) -> float:
        """Perimeter of the element."""
        return float(sum(w.sum() for _, w, _, _, _ in self._edges()))

    @cached_property
    def R(self) -> np.ndarray:  # noqa: N802
        """Rigid-motion conditions on the dofs, shape ``(3, 2n)``.

        Boundary means of the two components and of the tangential
        component (Section 20.2).
        """
        n = self.n_scalar
        r = np.zeros((3, 2 * n))
        for _, w, idx, _, t in self._edges():
            r[0, idx] += w
            r[1, n + idx] += w
            r[2, idx] += w * t[0]
            r[2, n + idx] += w * t[1]
        return r / self.boundary_length

    @cached_property
    def B_green(self) -> np.ndarray:  # noqa: N802
        """``int_E eps(q_A) : eps(v)`` for every row (``eq:ela-green``).

        Boundary term by Gauss-Lobatto (exact, degree ``2k - 1``);
        interior term ``-int_E v . div eps(q_A)`` from the moments.
        """
        k, n = self.k, self.n_scalar
        e11, e22, e12, _ = self._strain_operators
        m1 = n_poly(k - 1)
        b = np.zeros((2 * n_poly(k), 2 * n))
        for pts, w, idx, nor, _ in self._edges():
            vals = self.monomials.values(pts)[:, :m1]     # (k+1, m1)
            s11, s22, s12 = vals @ e11, vals @ e22, vals @ e12
            tx = s11 * nor[0] + s12 * nor[1]               # (k+1, 2npk)
            ty = s12 * nor[0] + s22 * nor[1]
            b[:, idx] += (w[:, None] * tx).T
            b[:, n + idx] += (w[:, None] * ty).T
        if k >= 2:
            dx1 = self.monomials.derivative_matrix(0, k - 1)
            dy1 = self.monomials.derivative_matrix(1, k - 1)
            divx = dx1 @ e11 + dy1 @ e12                   # (m2, 2npk)
            divy = dx1 @ e12 + dy1 @ e22
            mm = self.scalar._monomial_moments             # (m2, n)
            b[:, :n] -= divx.T @ mm
            b[:, n:] -= divy.T @ mm
        return self.T.T @ b

    @cached_property
    def B_div(self) -> np.ndarray:  # noqa: N802
        """``int_E div q_A div v`` for every row (from ``pi_div_star``)."""
        div = self._strain_operators[3] @ self.T
        return div.T @ self._H_low @ self.pi_div_star

    def B(self, energy: str = "eps") -> np.ndarray:  # noqa: N802
        """Right-hand side of the projection, rows 0-2 replaced by ``R``.

        ``energy="eps"``: ``int_E eps(q_A) : eps(v)`` (split form);
        ``energy="C"``: ``int_E C eps(q_A) : eps(v)`` (standard form).
        """
        if energy == "eps":
            b = self.B_green.copy()
        elif energy == "C":
            b = 2.0 * self.mu * self.B_green + self.lam * self.B_div
        else:
            raise ValueError(f"energy must be one of {ENERGIES}, "
                             f"got {energy!r}")
        b[:3] = self.R
        return b

    def _projection(self, energy: str):
        if energy not in self._proj:
            b = self.B(energy)
            g = b @ self.D
            star = np.linalg.solve(g, b)
            self._proj[energy] = (g, star, self.D @ star)
        return self._proj[energy]

    def G(self, energy: str = "eps") -> np.ndarray:  # noqa: N802
        """``G = B D``."""
        return self._projection(energy)[0]

    def pi_star(self, energy: str = "eps") -> np.ndarray:
        """Projection in the vector basis, ``G^{-1} B``.

        ``energy="eps"``: the strain-energy projection
        ``eq:ela-projection``; ``energy="C"``: the projection orthogonal
        for the elastic energy ``int_E C eps : eps`` (Beirao da Veiga,
        Brezzi and Marini, 2013). The rigid motion is fixed by ``R`` in
        both cases.
        """
        return self._projection(energy)[1]

    def pi(self, energy: str = "eps") -> np.ndarray:
        """Projection in the dof basis, ``D G^{-1} B``."""
        return self._projection(energy)[2]

    @cached_property
    def pi_div_star(self) -> np.ndarray:
        """``L^2`` projection of ``div v`` onto ``P_{k-1}``.

        ``int_E div v m_b = -int_E v . grad m_b + int_dE (v . n) m_b``
        (``eq:ela-div-proj``); shape ``(n_poly(k - 1), 2n)``, scaled
        monomial coefficients.
        """
        k, n = self.k, self.n_scalar
        m1 = n_poly(k - 1)
        rhs = np.zeros((m1, 2 * n))
        for pts, w, idx, nor, _ in self._edges():
            vals = self.monomials.values(pts)[:, :m1]
            rhs[:, idx] += (w[:, None] * vals * nor[0]).T
            rhs[:, n + idx] += (w[:, None] * vals * nor[1]).T
        if k >= 2:
            mm = self.scalar._monomial_moments
            for c in range(2):
                dc = self.monomials.derivative_matrix(c, k - 1)
                rhs[:, c * n:(c + 1) * n] -= dc.T @ mm
        return np.linalg.solve(self._H_low, rhs)

    # ------------------------------------------------------------------
    # local forms
    # ------------------------------------------------------------------
    def _stab(self, energy: str) -> np.ndarray:
        q = np.eye(self.n_dofs) - self.pi(energy)
        return q.T @ q

    def stiffness(self, form: str = "standard",
                  tau: float = 1.0) -> np.ndarray:
        """Local stiffness matrix.

        Parameters
        ----------
        form : {"standard", "split"}
            ``"standard"``: ``eq:ela-local-form`` with the projection
            orthogonal for the elastic energy and the stabilization
            ``eq:ela-stab`` (dofi, factor ``2 mu + lambda``).
            ``"split"``: ``eq:ela-split-form``, strain-energy projection,
            dofi on the shear part only (factor ``2 mu``), projected
            divergence.
        tau : float
            Factor of the stabilizing term.
        """
        if form == "standard":
            p = self.pi_star("C")
            return p.T @ self.G_C @ p + tau * (
                2.0 * self.mu + self.lam) * self._stab("C")
        if form == "split":
            p = self.pi_star("eps")
            pd = self.pi_div_star
            return 2.0 * self.mu * (p.T @ self.G_eps @ p
                                    + tau * self._stab("eps")) \
                + self.lam * pd.T @ self._H_low @ pd
        raise ValueError(f"form must be one of {FORMS}, got {form!r}")

    def load(self, f, load: str = "low",
             quad_degree: int | None = None) -> np.ndarray:
        """Local load vector.

        Parameters
        ----------
        f : callable
            ``f(points)`` with ``points`` of shape ``(m, 2)`` returns an
            array of shape ``(m, 2)``.
        load : {"low", "enhanced"}
            ``"low"`` (book, ``eq:ela-load``): ``int_E f . Pi^0_{k~} v``,
            ``k~ = max(k - 2, 0)``, vertex average for ``k = 1``;
            ``"enhanced"``: the enhanced ``L^2`` projection onto
            ``P_k`` of each component.
        quad_degree : int, optional
            Degree of the region rule (default ``2 k + 4``).
        """
        if load not in LOADS:
            raise ValueError(f"load must be one of {LOADS}, got {load!r}")
        n = self.n_scalar
        out = np.zeros(2 * n)
        if load == "enhanced":
            for c in range(2):
                out[c * n:(c + 1) * n] = self.scalar.load(
                    lambda x, c=c: np.asarray(f(x))[:, c], quad_degree)
            return out
        deg = 2 * self.k + 4 if quad_degree is None else int(quad_degree)
        x, w = region_rule(self.mesh, self.region, deg)
        fx = np.asarray(f(x), dtype=float)
        if self.k == 1:
            nv = self.scalar.dofs.n_vertex
            for c in range(2):
                out[c * n:c * n + nv] = (w @ fx[:, c]) / nv
            return out
        m2 = n_poly(self.k - 2)
        h2 = self.scalar.H_monomials[:m2, :m2]
        coef = np.linalg.solve(h2, self.scalar._monomial_moments)
        vals = self.monomials.values(x)[:, :m2]
        for c in range(2):
            out[c * n:(c + 1) * n] = ((w * fx[:, c]) @ vals) @ coef
        return out

    # ------------------------------------------------------------------
    # interpolation and postprocessing
    # ------------------------------------------------------------------
    def dof_values(self, func, quad_degree: int | None = None
                   ) -> np.ndarray:
        """Dofs of a vector function ``func(points) -> (m, 2)``."""
        return np.concatenate([
            self.scalar.dof_values(
                lambda x, c=c: np.asarray(func(x))[:, c], quad_degree)
            for c in range(2)])

    def projected_strain(self, u_local, points,
                         energy: str = "eps") -> np.ndarray:
        """``eps(Pi u)`` at points: columns ``eps_11, eps_22, eps_12``.

        ``Pi`` is the projection of ``pi_star(energy)``.
        """
        coef = self.T @ (self.pi_star(energy) @ np.asarray(u_local))
        e11, e22, e12, _ = self._strain_operators
        vals = self.monomials.values(np.atleast_2d(points))[
            :, :n_poly(self.k - 1)]
        return np.column_stack([vals @ (e11 @ coef), vals @ (e22 @ coef),
                                vals @ (e12 @ coef)])

    def projected_stress(self, u_local, points,
                         form: str = "standard") -> np.ndarray:
        """Stress from the projected strain.

        Columns ``sigma_11, sigma_22, sigma_12``.

        ``form="standard"``: ``2 mu eps + lambda tr(eps) I`` with
        ``eps = eps(Pi^C u)``; ``form="split"``: ``eps = eps(Pi^eps u)``
        and the volumetric part uses ``Pi^0_{k-1} div u`` (Section 20.3).
        """
        if form not in FORMS:
            raise ValueError(f"form must be one of {FORMS}, got {form!r}")
        eps = self.projected_strain(
            u_local, points, "C" if form == "standard" else "eps")
        if form == "standard":
            vol = eps[:, 0] + eps[:, 1]
        else:
            vals = self.monomials.values(np.atleast_2d(points))[
                :, :n_poly(self.k - 1)]
            vol = vals @ (self.pi_div_star @ np.asarray(u_local))
        two_mu = 2.0 * self.mu
        return np.column_stack([two_mu * eps[:, 0] + self.lam * vol,
                                two_mu * eps[:, 1] + self.lam * vol,
                                two_mu * eps[:, 2]])
