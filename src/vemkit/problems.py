"""Model problems: exact solutions, Poisson and general elliptic problems.

The catalogue ports the solutions of the C++ code
(``SRC-PBLMS/diff_soln_base.hh`` and ``singular.hh``), with the same
flags (``soln_flag`` in ``data.lap``) and the same parameters ``a``,
``b``, ``c``, ``m`` (and ``kxx``, ``kyy`` for the anisotropic
solutions 4, 40, 5 and the boundary-layer solution 7).

Every solution provides its value, gradient and Hessian at an array of
points of shape ``(n, 2)``. The source of the Poisson problem
``-Delta u = f`` is ``f = -trace(Hessian)``; the source of the general
problem ``-div(K grad u) + b . grad u + c u = f`` is built by
``EllipticProblem`` from the Hessian, the tensor ``K`` and the
divergence of its rows (as ``ProblemBase::flux_source`` of the C++
code).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .coefficients import Tensor, identity_tensor
from .polynomials import ScaledMonomials

__all__ = [
    "FLAGS",
    "EllipticProblem",
    "PoissonProblem",
    "Solution",
    "lshape_solution",
    "polynomial_solution",
    "solution",
]

Field = Callable[[np.ndarray], np.ndarray]


@dataclass(frozen=True)
class Solution:
    """An exact solution ``u`` of a model problem.

    Attributes
    ----------
    name : str
        Short description.
    value, gradient, hessian : callable
        ``value(x) -> (n,)``, ``gradient(x) -> (n, 2)``,
        ``hessian(x) -> (n, 2, 2)`` for points ``x`` of shape ``(n, 2)``.
    flag : int or None
        Flag of the C++ catalogue, if any.
    """

    name: str
    value: Field
    gradient: Field
    hessian: Field
    flag: int | None = None

    def laplacian(self, x) -> np.ndarray:
        """Trace of the Hessian."""
        h = self.hessian(np.asarray(x, dtype=float))
        return h[:, 0, 0] + h[:, 1, 1]

    def source(self, x) -> np.ndarray:
        """``f = -Laplacian(u)``."""
        return -self.laplacian(x)

    def __add__(self, other: Solution) -> Solution:
        """Sum of two solutions."""
        return Solution(
            f"{self.name} + {other.name}",
            lambda x: self.value(x) + other.value(x),
            lambda x: self.gradient(x) + other.gradient(x),
            lambda x: self.hessian(x) + other.hessian(x))


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _xy(x):
    x = np.asarray(x, dtype=float)
    return x[:, 0], x[:, 1]


def _vec(gx, gy):
    return np.column_stack((gx, gy))


def _mat(hxx, hxy, hyy):
    hxx, hxy, hyy = np.broadcast_arrays(hxx, hxy, hyy)
    out = np.empty((len(hxx), 2, 2))
    out[:, 0, 0], out[:, 0, 1], out[:, 1, 0], out[:, 1, 1] = \
        hxx, hxy, hxy, hyy
    return out


def _product(name, u, v):
    """Product of two solutions."""
    def hess(x):
        gu, gv = u.gradient(x), v.gradient(x)
        outer = gu[:, :, None] * gv[:, None, :]
        return (u.hessian(x) * v.value(x)[:, None, None]
                + u.value(x)[:, None, None] * v.hessian(x)
                + outer + outer.transpose(0, 2, 1))
    return Solution(
        name,
        lambda x: u.value(x) * v.value(x),
        lambda x: u.gradient(x) * v.value(x)[:, None]
        + u.value(x)[:, None] * v.gradient(x),
        hess)


def _separable(name, f, fs, fss, g, gs, gss):
    """``u = f(x) g(y)`` from the 1D functions and their derivatives."""
    def hess(x):
        X, Y = _xy(x)  # noqa: N806
        return _mat(fss(X) * g(Y), fs(X) * gs(Y), f(X) * gss(Y))
    return Solution(
        name,
        lambda x: f(_xy(x)[0]) * g(_xy(x)[1]),
        lambda x: _vec(fs(_xy(x)[0]) * g(_xy(x)[1]),
                       f(_xy(x)[0]) * gs(_xy(x)[1])),
        hess)


def _power(n):
    """``s^n`` and its first two derivatives (``n >= 0``)."""
    def p(s):
        return s ** n if n > 0 else np.ones_like(s)

    def dp(s):
        return n * s ** (n - 1) if n > 0 else np.zeros_like(s)

    def ddp(s):
        return n * (n - 1) * s ** (n - 2) if n > 1 else np.zeros_like(s)

    return p, dp, ddp


# ---------------------------------------------------------------------------
# catalogue (each builder takes the parameter dictionary p)
# ---------------------------------------------------------------------------
def _linear(p):
    a, b, c = p["a"], p["b"], p["c"]
    return Solution(
        f"{a} x + {b} y + {c}",
        lambda x: a * _xy(x)[0] + b * _xy(x)[1] + c,
        lambda x: np.tile([a, b], (len(x), 1)).astype(float),
        lambda x: np.zeros((len(x), 2, 2)))


def _paraboloid(p):
    a, b, c = p["a"], p["b"], p["c"]
    return Solution(
        f"{a} x^2 + {b} y^2 + {c}",
        lambda x: a * _xy(x)[0] ** 2 + b * _xy(x)[1] ** 2 + c,
        lambda x: _vec(2 * a * _xy(x)[0], 2 * b * _xy(x)[1]),
        lambda x: _mat(np.full(len(x), 2.0 * a), 0.0, 2.0 * b))


def _bivariate(p):
    a, b, c, m = p["a"], p["b"], p["c"], int(p["m"])
    if m <= 0:
        raise ValueError("m must be positive")
    q, dq, ddq = _power(m)
    return Solution(
        f"{a} x^{m} + {b} y^{m} + {c}",
        lambda x: a * q(_xy(x)[0]) + b * q(_xy(x)[1]) + c,
        lambda x: _vec(a * dq(_xy(x)[0]), b * dq(_xy(x)[1])),
        lambda x: _mat(a * ddq(_xy(x)[0]), 0.0, b * ddq(_xy(x)[1])))


def _monomial(p):
    # C++ MonomialSolution: a x^b y^c (b and c are the exponents)
    a, mx, my = p["a"], int(p["b"]), int(p["c"])
    px, dpx, ddpx = _power(mx)
    py, dpy, ddpy = _power(my)
    return _separable(f"{a} x^{mx} y^{my}",
                      lambda s: a * px(s), lambda s: a * dpx(s),
                      lambda s: a * ddpx(s), py, dpy, ddpy)


def _bell(p):
    def g(s):
        return 4.0 * s * (1.0 - s)

    def gs(s):
        return 4.0 * (1.0 - 2.0 * s)

    def gss(s):
        return np.full_like(s, -8.0)

    return _separable("16 x (1-x) y (1-y)", g, gs, gss, g, gs, gss)


def _atan_ramp(a, b, c):
    # arctan(a x + b y + c)
    w = np.array([a, b], dtype=float)

    def r(x):
        return a * _xy(x)[0] + b * _xy(x)[1] + c

    def fs(s):
        return 1.0 / (1.0 + s ** 2)

    return Solution(
        f"arctan({a} x + {b} y + {c})",
        lambda x: np.arctan(r(x)),
        lambda x: fs(r(x))[:, None] * w,
        lambda x: (-2.0 * r(x) * fs(r(x)) ** 2)[:, None, None]
        * np.outer(w, w))


def _rbs_atan(p):
    # C++ RBS_ATAN_Solution uses fixed a = 5, b = 3, c = -5
    return _product("16 x (1-x) y (1-y) arctan(5 x + 3 y - 5)",
                    _bell(p), _atan_ramp(5.0, 3.0, -5.0))


def _sinsin(freq):
    w = freq * np.pi
    return _separable(f"sin({freq} pi x) sin({freq} pi y)",
                      lambda s: np.sin(w * s), lambda s: w * np.cos(w * s),
                      lambda s: -w * w * np.sin(w * s),
                      lambda s: np.sin(w * s), lambda s: w * np.cos(w * s),
                      lambda s: -w * w * np.sin(w * s))


def _coscos(p):
    w = 2.0 * np.pi
    return _separable("cos(2 pi x) cos(2 pi y)",
                      lambda s: np.cos(w * s), lambda s: -w * np.sin(w * s),
                      lambda s: -w * w * np.cos(w * s),
                      lambda s: np.cos(w * s), lambda s: -w * np.sin(w * s),
                      lambda s: -w * w * np.cos(w * s))


def _expexp(p):
    def e(x):
        return np.exp(_xy(x)[0] + _xy(x)[1])
    return Solution("exp(x + y)", e, lambda x: _vec(e(x), e(x)),
                    lambda x: _mat(e(x), e(x), e(x)))


def _logpoly(p):
    def f(x):
        return (1 + _xy(x)[0]) ** 2 + (1 + _xy(x)[1]) ** 2

    def value(x):
        X, Y = _xy(x)  # noqa: N806
        return np.log(f(x)) - X * Y ** 3 + X ** 3 * Y

    def gradient(x):
        X, Y = _xy(x)  # noqa: N806
        return _vec(2 * (1 + X) / f(x) - Y ** 3 + 3 * X ** 2 * Y,
                    2 * (1 + Y) / f(x) - 3 * X * Y ** 2 + X ** 3)

    def hessian(x):
        X, Y = _xy(x)  # noqa: N806
        ff = f(x)
        fx, fy = 2 * (1 + X), 2 * (1 + Y)
        return _mat(2 / ff - (fx / ff) ** 2 + 6 * X * Y,
                    -fx * fy / ff ** 2 - 3 * Y ** 2 + 3 * X ** 2,
                    2 / ff - (fy / ff) ** 2 - 6 * X * Y)

    return Solution("log((1+x)^2 + (1+y)^2) - x y^3 + x^3 y", value,
                    gradient, hessian)


_EPS = 1e-20


def _mild_singular(p):
    # r^2 [log(r) sin(2 theta) + theta cos(2 theta)], harmonic
    def parts(x):
        X, Y = _xy(x)  # noqa: N806
        X = X + _EPS  # noqa: N806
        return X, Y, np.log(X * X + Y * Y), np.arctan2(Y, X)

    def value(x):
        X, Y, lg, th = parts(x)  # noqa: N806
        return X * Y * lg + th * (X * X - Y * Y)

    def gradient(x):
        X, Y, lg, th = parts(x)  # noqa: N806
        return _vec(Y * lg + 2 * th * X + Y, X * lg - 2 * th * Y + X)

    def hessian(x):
        _, _, lg, th = parts(x)
        return _mat(2 * th, lg + 3.0, -2 * th)

    return Solution("r^2 [log(r) sin(2 theta) + theta cos(2 theta)]",
                    value, gradient, hessian)


def _radial(p, alpha=0.6):
    def rad(x):
        return np.sqrt((np.asarray(x) ** 2).sum(axis=1)) + _EPS

    def hessian(x):
        X, Y = _xy(x)  # noqa: N806
        s = alpha * rad(x) ** (alpha - 4.0)
        return _mat(s * ((alpha - 1) * X * X + Y * Y),
                    s * (alpha - 2) * X * Y,
                    s * (X * X + (alpha - 1) * Y * Y))

    return Solution(
        f"r^{alpha}",
        lambda x: rad(x) ** alpha,
        lambda x: (alpha * rad(x) ** (alpha - 2.0))[:, None]
        * np.asarray(x, dtype=float),
        hessian)


def _lshape(p):
    # Im((i z)^(2/3)) = r^(2/3) sin(2/3 phi), phi = atan2(y, x) + pi/2,
    # harmonic; the Hessian is (Im F'', Re F''; Re F'', -Im F'')
    def polar(x):
        X, Y = _xy(x)  # noqa: N806
        return (np.sqrt(X * X + Y * Y) + _EPS,
                np.arctan2(Y, X + _EPS) + np.pi / 2.0)

    def value(x):
        r, phi = polar(x)
        return r ** (2.0 / 3.0) * np.sin(2.0 / 3.0 * phi)

    def gradient(x):
        r, phi = polar(x)
        s = 2.0 / 3.0 * r ** (-1.0 / 3.0)
        return _vec(s * np.cos(phi / 3.0), s * np.sin(phi / 3.0))

    def hessian(x):
        r, phi = polar(x)
        s = 2.0 / 9.0 * r ** (-4.0 / 3.0)
        im, re = -s * np.sin(4.0 * phi / 3.0), s * np.cos(4.0 * phi / 3.0)
        return _mat(im, re, -im)

    return Solution("r^(2/3) sin(2/3 theta) (L-shape)", value, gradient,
                    hessian)


def _loglog(p):
    def parts(x):
        x = np.asarray(x, dtype=float)
        r2 = (x ** 2).sum(axis=1) + _EPS
        return x, r2, np.log(2.0 / (np.sqrt(r2) + _EPS))

    def value(x):
        return np.log(parts(x)[2])

    def gradient(x):
        x, r2, ell = parts(x)
        return -x / (r2 * ell)[:, None]

    def hessian(x):
        x, r2, ell = parts(x)
        a = -1.0 / (r2 * ell)
        b = (2 * ell - 1) / (r2 * ell) ** 2
        out = b[:, None, None] * x[:, :, None] * x[:, None, :]
        out[:, 0, 0] += a
        out[:, 1, 1] += a
        return out

    return Solution("log log (2 / r)", value, gradient, hessian)


def _babuska(p):
    # C++ BabuskaSinExpSolution: exp(-2 pi t y) sin(2 pi x),
    # t = sqrt(kxx / kyy); harmonic for K = diag(kxx, kyy)
    w, t = 2.0 * np.pi, np.sqrt(p["kxx"] / p["kyy"])
    return _separable(
        "exp(-2 pi sqrt(kxx/kyy) y) sin(2 pi x)",
        lambda s: np.sin(w * s), lambda s: w * np.cos(w * s),
        lambda s: -w * w * np.sin(w * s),
        lambda s: np.exp(-w * t * s), lambda s: -w * t * np.exp(-w * t * s),
        lambda s: (w * t) ** 2 * np.exp(-w * t * s))


def _babuska_jcp(p):
    # C++ BabuskaSinExpSolution_JCP_MP: exp(-2 pi t x) sin(2 pi y),
    # t = sqrt(kyy / kxx); harmonic for K = diag(kxx, kyy)
    w, t = 2.0 * np.pi, np.sqrt(p["kyy"] / p["kxx"])
    return _separable(
        "exp(-2 pi sqrt(kyy/kxx) x) sin(2 pi y)",
        lambda s: np.exp(-w * t * s), lambda s: -w * t * np.exp(-w * t * s),
        lambda s: (w * t) ** 2 * np.exp(-w * t * s),
        lambda s: np.sin(w * s), lambda s: w * np.cos(w * s),
        lambda s: -w * w * np.sin(w * s))


def _two_layers(p):
    # C++ TwoBndLayerSolution (Rapin and Lube, M3AS 2004, Example 5.2),
    # for the velocity (2, 3) and K = diag(kxx, kyy)
    kxx, kyy, vx, vy = p["kxx"], p["kyy"], 2.0, 3.0

    def ex(s):
        return np.exp(vx * (s - 1.0) / kxx)

    def ey(s):
        return np.exp(vy * (s - 1.0) / kyy)

    return _separable(
        "(x - exp(2 (x-1)/kxx)) (y^2 - exp(3 (y-1)/kyy))",
        lambda s: s - ex(s), lambda s: 1.0 - vx / kxx * ex(s),
        lambda s: -(vx / kxx) ** 2 * ex(s),
        lambda s: s * s - ey(s), lambda s: 2.0 * s - vy / kyy * ey(s),
        lambda s: 2.0 - (vy / kyy) ** 2 * ey(s))


def _sum(*parts):
    def build(p):
        out = parts[0](p)
        for q in parts[1:]:
            out = out + q(p)
        return out
    return build


def _prod(name, first, second):
    def build(p):
        return _product(name, first(p), second(p))
    return build


def _sinsin2(p):
    return _sinsin(2.0)


FLAGS = {
    0: ("a x + b y + c", _linear),
    1: ("a x^2 + b y^2 + c", _paraboloid),
    10: ("a x^m + b y^m + c", _bivariate),
    11: ("a x^b y^c", _monomial),
    2: ("16 x (1-x) y (1-y)", _bell),
    20: ("16 x (1-x) y (1-y) arctan(5 x + 3 y - 5)", _rbs_atan),
    3: ("sin(2 pi x) sin(2 pi y)", _sinsin2),
    30: ("sin(pi x) sin(pi y)", lambda p: _sinsin(1.0)),
    31: ("exp(x + y)", _expexp),
    32: ("log((1+x)^2 + (1+y)^2) - x y^3 + x^3 y", _logpoly),
    33: ("cos(2 pi x) cos(2 pi y)", _coscos),
    4: ("exp(-2 pi sqrt(kxx/kyy) y) sin(2 pi x)", _babuska),
    40: ("exp(-2 pi sqrt(kxx/kyy) y) sin(2 pi x) + a x^2 + b y^2 + c",
         _sum(_babuska, _paraboloid)),
    5: ("exp(-2 pi sqrt(kyy/kxx) x) sin(2 pi y)", _babuska_jcp),
    6: ("sin(2 pi x) sin(2 pi y) + a x^2 + b y^2 + c",
        _sum(_sinsin2, _paraboloid)),
    60: ("sin(2 pi x) sin(2 pi y) + a x^m + b y^m + c",
         _sum(_sinsin2, _bivariate)),
    7: ("(x - exp(2 (x-1)/kxx)) (y^2 - exp(3 (y-1)/kyy))", _two_layers),
    8: ("r^2 [log(r) sin(2 theta) + theta cos(2 theta)]", _mild_singular),
    80: ("r^0.6", _radial),
    81: ("r^0.6 + sin(2 pi x) sin(2 pi y)", _sum(_radial, _sinsin2)),
    82: ("r^0.6 sin(2 pi x) sin(2 pi y)",
         _prod("r^0.6 sin(2 pi x) sin(2 pi y)", _radial, _sinsin2)),
    83: ("r^0.6 cos(2 pi x) cos(2 pi y)",
         _prod("r^0.6 cos(2 pi x) cos(2 pi y)", _radial, _coscos)),
    9: ("r^(2/3) sin(2/3 theta) (L-shape)", _lshape),
    90: ("log log (2 / r)", _loglog),
}


def solution(flag: int, a: float = 1.0, b: float = 1.0, c: float = 1.0,
             m: int = 2, kxx: float = 1.0, kyy: float = 1.0) -> Solution:
    """Exact solution of the C++ catalogue with the given flag.

    Parameters
    ----------
    flag : int
        One of ``FLAGS``.
    a, b, c, m
        Parameters of the C++ ``RPars`` (``soln_a``, ``soln_b``,
        ``soln_c``, ``soln_m``), used by flags 0, 1, 10, 11, 40, 6, 60.
    kxx, kyy
        Diagonal of the diffusion tensor (``perm_kxx``, ``perm_kyy``),
        used by flags 4, 40, 5 and 7.
    """
    if flag not in FLAGS:
        raise ValueError(f"unknown solution flag {flag}; available: "
                         f"{sorted(FLAGS)}")
    if kxx <= 0 or kyy <= 0:
        raise ValueError("kxx and kyy must be positive")
    name, build = FLAGS[flag]
    p = dict(a=float(a), b=float(b), c=float(c), m=m, kxx=float(kxx),
             kyy=float(kyy))
    sol = build(p)
    return Solution(name, sol.value, sol.gradient, sol.hessian, flag)


def lshape_solution() -> Solution:
    """Corner singularity of the L-shaped domain of ``meshmanager``.

    ``u = r^(2/3) sin(2 theta / 3)`` with ``theta`` in ``[0, 2 pi)``
    measured from the positive x-axis. It is harmonic and vanishes on
    the two edges at the reentrant corner of
    ``meshmanager.generators.lshaped_domain_mesh``, whose domain is
    ``(-1, 1)^2`` minus ``[0, 1] x [-1, 0]``; it belongs to
    ``H^(1+t)`` only for ``t < 2/3``. (The catalogue solution of flag 9
    is the same function for the L-shape without the third quadrant.)

    Returns
    -------
    Solution
    """
    def polar(x):
        X, Y = _xy(x)  # noqa: N806
        return (np.sqrt(X * X + Y * Y) + _EPS,
                np.mod(np.arctan2(Y, X), 2.0 * np.pi))

    def value(x):
        r, t = polar(x)
        return r ** (2.0 / 3.0) * np.sin(2.0 / 3.0 * t)

    def gradient(x):
        r, t = polar(x)
        s = 2.0 / 3.0 * r ** (-1.0 / 3.0)
        return _vec(-s * np.sin(t / 3.0), s * np.cos(t / 3.0))

    def hessian(x):
        r, t = polar(x)
        s = 2.0 / 9.0 * r ** (-4.0 / 3.0)
        hxx, hxy = s * np.sin(4.0 * t / 3.0), -s * np.cos(4.0 * t / 3.0)
        return _mat(hxx, hxy, -hxx)

    return Solution("r^(2/3) sin(2/3 theta) (meshmanager L-shape)", value,
                    gradient, hessian)


def polynomial_solution(k: int, seed: int = 0) -> Solution:
    """Return a random polynomial of degree ``k`` (patch test).

    The polynomial is written in the scaled monomials centred at
    ``(0.5, 0.5)`` with scaling length 1, with random coefficients.
    """
    basis = ScaledMonomials([0.5, 0.5], 1.0, k)
    coef = np.random.default_rng(seed).normal(size=basis.n_poly)
    return Solution(
        f"random polynomial of degree {k}",
        lambda x: basis.evaluate(coef, x),
        lambda x: np.einsum("nps,p->ns", basis.gradients(x), coef),
        lambda x: np.einsum("npst,p->nst", basis.hessians(x), coef))


class PoissonProblem:
    """The problem ``-Delta u = f`` with Dirichlet and Neumann data.

    Parameters
    ----------
    exact : Solution
        Exact solution; it gives ``f = -Delta u``, the Dirichlet data
        ``u`` and the Neumann data ``grad u . n``.
    dirichlet : callable, optional
        ``dirichlet(midpoints) -> bool array`` selects the boundary faces
        with Dirichlet conditions from their midpoints, shape ``(n, 2)``.
        Default: the whole boundary. The other boundary faces have
        Neumann conditions.
    """

    def __init__(self, exact: Solution, dirichlet=None) -> None:
        self.exact = exact
        self.dirichlet = dirichlet

    def f(self, x) -> np.ndarray:
        """Source term."""
        return self.exact.source(x)

    def g_dirichlet(self, x) -> np.ndarray:
        """Dirichlet data."""
        return self.exact.value(np.asarray(x, dtype=float))

    def g_neumann(self, x, normal) -> np.ndarray:
        """Neumann data ``grad u . n`` (``normal``: unit outward normal)."""
        return self.exact.gradient(np.asarray(x, dtype=float)) @ \
            np.asarray(normal, dtype=float)

    def dirichlet_faces(self, mesh) -> np.ndarray:
        """Boundary faces with Dirichlet conditions."""
        bf = np.asarray(mesh.bnd_face_list, dtype=np.int64)
        if self.dirichlet is None:
            return bf
        mid = mesh.face_mid_array[bf]
        return bf[np.asarray(self.dirichlet(mid), dtype=bool)]

    def neumann_faces(self, mesh) -> np.ndarray:
        """Boundary faces with Neumann conditions."""
        bf = np.asarray(mesh.bnd_face_list, dtype=np.int64)
        return np.setdiff1d(bf, self.dirichlet_faces(mesh))


class EllipticProblem(PoissonProblem):
    """The problem ``-div(K grad u) + b . grad u + c u = f``.

    Parameters
    ----------
    exact : Solution
    diffusion : vemkit.coefficients.Tensor, optional
        ``K``; default: the identity.
    advection : vemkit.coefficients.VectorField, optional
        ``b``; default: none.
    reaction : vemkit.coefficients.ScalarField, optional
        ``c``; default: none.
    dirichlet : callable, optional
        As in ``PoissonProblem``. The Neumann data is the conormal flux
        ``K grad u . n``.
    """

    def __init__(self, exact: Solution, diffusion: Tensor | None = None,
                 advection=None, reaction=None, dirichlet=None) -> None:
        super().__init__(exact, dirichlet)
        self.diffusion = identity_tensor() if diffusion is None \
            else diffusion
        self.advection = advection
        self.reaction = reaction

    def f(self, x) -> np.ndarray:
        """``-div(K grad u) + b . grad u + c u``."""
        x = np.asarray(x, dtype=float)
        g = self.exact.gradient(x)
        div = np.einsum("nij,nij->n", self.diffusion.value(x),
                        self.exact.hessian(x)) \
            + (self.diffusion.divergence(x) * g).sum(axis=1)
        out = -div
        if self.advection is not None:
            out = out + (self.advection.value(x) * g).sum(axis=1)
        if self.reaction is not None:
            out = out + self.reaction.value(x) * self.exact.value(x)
        return out

    def g_neumann(self, x, normal) -> np.ndarray:
        """Conormal flux ``K grad u . n``."""
        x = np.asarray(x, dtype=float)
        flux = np.einsum("nij,nj->ni", self.diffusion.value(x),
                         self.exact.gradient(x))
        return flux @ np.asarray(normal, dtype=float)
