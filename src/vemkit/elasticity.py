"""Virtual elements of degree k for plane linear elasticity.

The first part of the module is the local element (step 14a); the
second part holds exact displacement fields, the problem, the global
solver and the errors (step 14b). The global unknowns are ordered by
component, ``u[c N_s + i]`` with ``N_s`` the scalar dofs of
``vemkit.dofs.GlobalDofs``; the Dirichlet data are imposed strongly on
the nodal dofs, the traction ``sigma(u) n`` through
``vemkit.assembly.neumann_load`` on each component.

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

from dataclasses import asdict, dataclass, field
from functools import cached_property

import numpy as np
import scipy.sparse.linalg as spla

from .assembly import assemble_global, neumann_load
from .dofs import GlobalDofs
from .local2d import LocalElement
from .polynomials import index, n_poly
from .quadrature import region_rule
from .solve import dirichlet_dofs

__all__ = [
    "ENERGIES",
    "FORMS",
    "LOADS",
    "ElasticErrorRecord",
    "ElasticLocalElement",
    "ElasticProblem",
    "ElasticSolution",
    "SeparableField",
    "compute_elastic_errors",
    "elastic_local_systems",
    "lame_from_young",
    "polynomial_field",
    "smooth_field",
    "solve_elasticity",
    "write_elastic_csv",
]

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


# ----------------------------------------------------------------------
# exact displacement fields
# ----------------------------------------------------------------------
def _poly1d(c):
    """``t^c`` and its derivatives: ``f(t, n)``."""
    def f(t, n):
        if n > c:
            return np.zeros_like(t)
        coef = float(np.prod(np.arange(c - n + 1, c + 1))) if n else 1.0
        return coef * t ** (c - n)
    return f


def _sin(a, w):
    """``sin(w t + a)`` and its derivatives."""
    def f(t, n):
        return w ** n * np.sin(w * t + a + 0.5 * np.pi * n)
    return f


def _sin2(w):
    """``sin(w t)^2 = (1 - cos(2 w t)) / 2`` and its derivatives."""
    def f(t, n):
        if n == 0:
            return np.sin(w * t) ** 2
        return -0.5 * (2 * w) ** n * np.cos(2 * w * t + 0.5 * np.pi * n)
    return f


class SeparableField:
    """Vector field ``u_c = sum coef g(x) h(y)`` with exact derivatives.

    Parameters
    ----------
    terms : list of (c, coef, g, h)
        Component ``c`` (0 or 1), coefficient, and the 1D functions
        ``g(t, n)``, ``h(t, n)`` returning the ``n``-th derivative.
    name : str
    """

    def __init__(self, terms, name: str = "field") -> None:
        self.terms = list(terms)
        self.name = name

    def derivative(self, x, a: int, b: int) -> np.ndarray:
        """``d^a/dx^a d^b/dy^b u`` at points, shape ``(m, 2)``."""
        x = np.atleast_2d(np.asarray(x, dtype=float))
        out = np.zeros((len(x), 2))
        for c, coef, g, h in self.terms:
            out[:, c] += coef * g(x[:, 0], a) * h(x[:, 1], b)
        return out

    def value(self, x) -> np.ndarray:
        """``u``, shape ``(m, 2)``."""
        return self.derivative(x, 0, 0)

    def gradient(self, x) -> np.ndarray:
        """``G[:, i, j] = d u_i / d x_j``, shape ``(m, 2, 2)``."""
        return np.stack([self.derivative(x, 1, 0),
                         self.derivative(x, 0, 1)], axis=2)

    def divergence(self, x) -> np.ndarray:
        """``div u``."""
        return self.derivative(x, 1, 0)[:, 0] + \
            self.derivative(x, 0, 1)[:, 1]

    def strain(self, x) -> np.ndarray:
        """``eps_11, eps_22, eps_12``, shape ``(m, 3)``."""
        g = self.gradient(x)
        return np.column_stack([g[:, 0, 0], g[:, 1, 1],
                                0.5 * (g[:, 0, 1] + g[:, 1, 0])])

    def laplacian(self, x) -> np.ndarray:
        """``Delta u``, shape ``(m, 2)``."""
        return self.derivative(x, 2, 0) + self.derivative(x, 0, 2)

    def grad_div(self, x) -> np.ndarray:
        """``grad div u``, shape ``(m, 2)``."""
        dxx, dyy = self.derivative(x, 2, 0), self.derivative(x, 0, 2)
        dxy = self.derivative(x, 1, 1)
        return np.column_stack([dxx[:, 0] + dxy[:, 1],
                                dxy[:, 0] + dyy[:, 1]])


def polynomial_field(k: int, seed: int = 0) -> SeparableField:
    """Random vector polynomial of degree ``k`` (exact for ``V_k``)."""
    rng = np.random.default_rng(seed)
    terms = []
    for c in range(2):
        for a in range(k + 1):
            for b in range(k + 1 - a):
                terms.append((c, float(rng.uniform(-1, 1)), _poly1d(a),
                              _poly1d(b)))
    return SeparableField(terms, f"poly{k}")


def smooth_field(lam: float, mu: float) -> SeparableField:
    """``u = curl psi + c grad phi`` on the unit square.

    ``psi = sin(pi x)^2 sin(pi y)^2`` (``curl psi`` vanishes on the
    boundary of the unit square), ``phi = sin(pi x) sin(pi y)``,
    ``c = mu / (mu + lambda)``. The pressure ``lambda div u =
    lambda mu / (mu + lambda) Delta phi`` and the load stay bounded as
    ``lambda -> infinity``.
    """
    w = np.pi
    c = mu / (mu + lam)
    s2, s = _sin2(w), _sin(0.0, w)

    def d(f, n):                 # n-th derivative of a 1D function
        return lambda t, m: f(t, m + n)

    terms = [
        (0, 1.0, s2, d(s2, 1)),          # d psi / dy
        (1, -1.0, d(s2, 1), s2),         # -d psi / dx
        (0, c, d(s, 1), s),              # c d phi / dx
        (1, c, s, d(s, 1)),              # c d phi / dy
    ]
    return SeparableField(terms, "curl+grad")


# ----------------------------------------------------------------------
# problem
# ----------------------------------------------------------------------
class ElasticProblem:
    """Plane elasticity ``-div sigma(u) = f`` with given exact solution.

    Parameters
    ----------
    exact : SeparableField
    lam, mu : float
    dirichlet : callable, optional
        ``dirichlet(midpoints) -> bool array`` selects the Dirichlet
        boundary faces; default: the whole boundary. The other boundary
        faces carry the traction ``sigma(u) n``.
    """

    def __init__(self, exact, lam: float, mu: float,
                 dirichlet=None) -> None:
        self.exact = exact
        self.lam = float(lam)
        self.mu = float(mu)
        self.dirichlet = dirichlet

    def f(self, x) -> np.ndarray:
        """``-mu Delta u - (lambda + mu) grad div u``, shape ``(m, 2)``."""
        return -self.mu * self.exact.laplacian(x) \
            - (self.lam + self.mu) * self.exact.grad_div(x)

    def stress(self, x) -> np.ndarray:
        """``sigma_11, sigma_22, sigma_12``, shape ``(m, 3)``."""
        e = self.exact.strain(x)
        tr = e[:, 0] + e[:, 1]
        return np.column_stack([2 * self.mu * e[:, 0] + self.lam * tr,
                                2 * self.mu * e[:, 1] + self.lam * tr,
                                2 * self.mu * e[:, 2]])

    def pressure(self, x) -> np.ndarray:
        """``p = lambda div u``."""
        return self.lam * self.exact.divergence(x)

    def g_dirichlet(self, x) -> np.ndarray:
        """Dirichlet data, shape ``(m, 2)``."""
        return self.exact.value(x)

    def traction(self, x, normal) -> np.ndarray:
        """``sigma(u) n``, shape ``(m, 2)``."""
        s = self.stress(x)
        n = np.asarray(normal, dtype=float)
        return np.column_stack([s[:, 0] * n[0] + s[:, 2] * n[1],
                                s[:, 2] * n[0] + s[:, 1] * n[1]])

    def dirichlet_faces(self, mesh) -> np.ndarray:
        """Boundary faces with Dirichlet conditions."""
        bf = np.asarray(mesh.bnd_face_list, dtype=np.int64)
        if self.dirichlet is None:
            return bf
        mid = mesh.face_mid_array[bf]
        return bf[np.asarray(self.dirichlet(mid), dtype=bool)]

    def neumann_faces(self, mesh) -> np.ndarray:
        """Boundary faces with traction conditions."""
        bf = np.asarray(mesh.bnd_face_list, dtype=np.int64)
        return np.setdiff1d(bf, self.dirichlet_faces(mesh))


# ----------------------------------------------------------------------
# global solver
# ----------------------------------------------------------------------
@dataclass
class ElasticSolution:
    """Virtual element solution of a plane elasticity problem.

    The global unknowns are ordered by component: ``u[c N_s + i]`` is
    component ``c`` of the scalar dof ``i`` of ``gdofs``
    (``N_s = gdofs.n_dofs``).
    """

    mesh: object
    k: int
    gdofs: GlobalDofs
    lam: float
    mu: float
    u: np.ndarray
    residual: float = 0.0
    options: dict = field(default_factory=dict)
    info: dict = field(default_factory=dict)

    @property
    def n_dofs(self) -> int:
        """Number of global unknowns, ``2 N_s``."""
        return 2 * self.gdofs.n_dofs

    def local_to_global(self, region: int) -> np.ndarray:
        """Global indices of the local dofs of a region."""
        g = self.gdofs.local_to_global(region)
        return np.concatenate([g, g + self.gdofs.n_dofs])

    def local_dofs(self, region: int) -> np.ndarray:
        """Local dofs of the solution on a region."""
        return self.u[self.local_to_global(region)]

    def element(self, region: int) -> ElasticLocalElement:
        """Local element of a region."""
        return ElasticLocalElement(self.mesh, region, self.k, self.lam,
                                   self.mu)

    def vertex_values(self) -> np.ndarray:
        """Displacement at the mesh vertices, shape ``(nV, 2)``."""
        nv, ns = self.mesh.n_vertex(), self.gdofs.n_dofs
        return np.column_stack([self.u[:nv], self.u[ns:ns + nv]])


def elastic_local_systems(mesh, k: int, problem, gdofs: GlobalDofs, *,
                          form: str = "standard", tau: float = 1.0,
                          load: str = "low",
                          quad_degree: int | None = None):
    """Local systems of the elasticity problem, element by element.

    Yields ``(g, ke, fe)`` as ``vemkit.assembly.poisson_local_systems``.
    """
    ns = gdofs.n_dofs
    for r in range(mesh.n_region()):
        el = ElasticLocalElement(mesh, r, k, problem.lam, problem.mu)
        g = gdofs.local_to_global(r)
        yield (np.concatenate([g, g + ns]), el.stiffness(form, tau),
               el.load(problem.f, load, quad_degree))


def solve_elasticity(mesh, k: int, problem, *, form: str = "standard",
                     tau: float = 1.0, load: str = "low",
                     quad_degree: int | None = None) -> ElasticSolution:
    """Solve plane elasticity with the virtual element method.

    Parameters
    ----------
    mesh : meshmanager.Mesh2D
    k : int
    problem : ElasticProblem
        At least one Dirichlet face is required.
    form : {"standard", "split"}
        As in ``ElasticLocalElement.stiffness``.
    tau : float
        Factor of the stabilizing term.
    load : {"low", "enhanced"}
        As in ``ElasticLocalElement.load``.
    quad_degree : int, optional
        Degree of the region rule of the load.

    Returns
    -------
    ElasticSolution
    """
    gdofs = GlobalDofs(mesh, k)
    ns = gdofs.n_dofs
    n = 2 * ns
    K, F = assemble_global(  # noqa: N806
        elastic_local_systems(mesh, k, problem, gdofs, form=form, tau=tau,
                              load=load, quad_degree=quad_degree), n)
    d_faces = problem.dirichlet_faces(mesh)
    if len(d_faces) == 0:
        raise ValueError("pure traction problems are not supported; "
                         "select at least one Dirichlet face")
    n_faces = problem.neumann_faces(mesh)
    if len(n_faces):
        for c in range(2):
            F[c * ns:(c + 1) * ns] += neumann_load(
                mesh, gdofs, n_faces,
                lambda x, nor, c=c: problem.traction(x, nor)[:, c])
    nodes = dirichlet_dofs(gdofs, d_faces)
    values = problem.g_dirichlet(gdofs.node_coords[nodes])
    fixed = np.concatenate([nodes, nodes + ns])
    u = np.zeros(n)
    u[fixed] = np.concatenate([values[:, 0], values[:, 1]])
    free = np.setdiff1d(np.arange(n), fixed)
    rhs = F[free] - K[free][:, fixed] @ u[fixed]
    A = K[free][:, free].tocsc()  # noqa: N806
    u[free] = spla.spsolve(A, rhs)
    nrm = np.linalg.norm(rhs)
    res = np.linalg.norm(A @ u[free] - rhs)
    info = dict(n_dofs=n, n_unknowns=len(free), nnz=int(A.nnz))
    return ElasticSolution(mesh, k, gdofs, problem.lam, problem.mu, u,
                           float(res / nrm if nrm > 0 else res),
                           dict(form=form, tau=tau, load=load), info)


# ----------------------------------------------------------------------
# errors
# ----------------------------------------------------------------------
@dataclass
class ElasticErrorRecord:
    """Errors of one elasticity run.

    The relative errors divide by the same norm of the exact solution.
    """

    n_region: int
    n_face: int
    n_vertex: int
    n_dofs: int
    h_max: float
    residual: float
    h1_abs: float
    h1_rel: float
    l2_abs: float
    l2_rel: float
    stress_abs: float
    stress_rel: float
    pressure_abs: float
    pressure_rel: float

    def as_dict(self) -> dict:
        """Return the record as a dictionary."""
        return asdict(self)


def compute_elastic_errors(sol: ElasticSolution, problem,
                           quad_degree: int | None = None
                           ) -> ElasticErrorRecord:
    """Errors of a discrete solution against the exact solution.

    - ``h1``: ``||grad u - grad Pi u_h||`` with the projection of the
      form (``Pi^C`` standard, ``Pi^eps`` split);
    - ``l2``: ``||u - Pi^0_k u_h||``, enhanced ``L^2`` projection of each
      component;
    - ``stress``: ``||sigma(u) - sigma_h||``, with ``sigma_h`` from
      ``ElasticLocalElement.projected_stress`` (Frobenius norm);
    - ``pressure``: ``||lambda div u - p_h||`` with ``p_h = lambda
      Pi^0_{k-1} div u_h`` (split) or ``lambda div Pi^C u_h``
      (standard).
    """
    mesh, k = sol.mesh, sol.k
    form = sol.options.get("form", "standard")
    energy = "C" if form == "standard" else "eps"
    deg = 2 * k + 4 if quad_degree is None else int(quad_degree)
    acc = dict(e1=0.0, n1=0.0, e0=0.0, n0=0.0, es=0.0, nss=0.0, ep=0.0,
               np_=0.0)
    for r in range(mesh.n_region()):
        el = sol.element(r)
        x, w = region_rule(mesh, r, deg)
        uh = sol.local_dofs(r)
        m = el.monomials
        coef = el.T @ (el.pi_star(energy) @ uh)
        npk = n_poly(k)
        grads = m.gradients(x)                              # (q, npk, 2)
        gh = np.stack([np.einsum("pas,a->ps", grads, coef[:npk]),
                       np.einsum("pas,a->ps", grads, coef[npk:])], axis=1)
        g = problem.exact.gradient(x)
        acc["e1"] += w @ ((g - gh) ** 2).sum(axis=(1, 2))
        acc["n1"] += w @ (g ** 2).sum(axis=(1, 2))
        n = el.n_scalar
        vals = el.scalar.basis.values(x)
        uh0 = np.column_stack([vals @ (el.scalar.pi_zero_star @ uh[:n]),
                               vals @ (el.scalar.pi_zero_star @ uh[n:])])
        u = problem.exact.value(x)
        acc["e0"] += w @ ((u - uh0) ** 2).sum(axis=1)
        acc["n0"] += w @ (u ** 2).sum(axis=1)
        s = problem.stress(x)
        sh = el.projected_stress(uh, x, form)
        ds = s - sh
        wts = np.array([1.0, 1.0, 2.0])
        acc["es"] += w @ ((ds ** 2) @ wts)
        acc["nss"] += w @ ((s ** 2) @ wts)
        p = problem.pressure(x)
        if form == "split":
            ph = sol.lam * (m.values(x)[:, :n_poly(k - 1)]
                            @ (el.pi_div_star @ uh))
        else:
            ph = sol.lam * (gh[:, 0, 0] + gh[:, 1, 1])
        acc["ep"] += w @ (p - ph) ** 2
        acc["np_"] += w @ p ** 2

    def pair(e, nrm):
        a = float(np.sqrt(acc[e]))
        b = float(np.sqrt(acc[nrm]))
        return a, (a / b if b > 0 else a)

    return ElasticErrorRecord(
        mesh.n_region(), mesh.n_face(), mesh.n_vertex(), sol.n_dofs,
        float(mesh.h_max()), float(sol.residual),
        *pair("e1", "n1"), *pair("e0", "n0"), *pair("es", "nss"),
        *pair("ep", "np_"))


def write_elastic_csv(path, records) -> None:
    """Write ``ElasticErrorRecord`` objects to a CSV file."""
    names = list(ElasticErrorRecord.__dataclass_fields__)
    with open(path, "w") as out:
        out.write(",".join(names) + "\n")
        for r in records:
            d = r.as_dict()
            out.write(",".join(repr(d[n]) if isinstance(d[n], float)
                               else str(d[n]) for n in names) + "\n")
