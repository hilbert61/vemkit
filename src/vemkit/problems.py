"""Model problems: exact solutions and the Poisson problem.

The catalogue ports the solutions of the C++ code
(``SRC-PBLMS/diff_soln_base.hh`` and ``singular.hh``), with the same
flags (``soln_flag`` in ``data.lap``) and the same parameters ``a``,
``b``, ``c``, ``m``. The anisotropic solutions (flags 4, 40, 5) and the
advection solution (flag 7) are not included here (variable
coefficients, Step 8).

Every solution provides its value, gradient and Laplacian at an array
of points of shape ``(n, 2)``; the source of the Poisson problem
``-Delta u = f`` is ``f = -Laplacian``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .polynomials import ScaledMonomials

__all__ = [
    "FLAGS",
    "PoissonProblem",
    "Solution",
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
    value, gradient, laplacian : callable
        ``value(x) -> (n,)``, ``gradient(x) -> (n, 2)``,
        ``laplacian(x) -> (n,)`` for points ``x`` of shape ``(n, 2)``.
    flag : int or None
        Flag of the C++ catalogue, if any.
    """

    name: str
    value: Field
    gradient: Field
    laplacian: Field
    flag: int | None = None

    def source(self, x) -> np.ndarray:
        """``f = -Laplacian(u)``."""
        return -self.laplacian(np.asarray(x, dtype=float))

    def __add__(self, other: Solution) -> Solution:
        """Sum of two solutions."""
        return Solution(
            f"{self.name} + {other.name}",
            lambda x: self.value(x) + other.value(x),
            lambda x: self.gradient(x) + other.gradient(x),
            lambda x: self.laplacian(x) + other.laplacian(x))


def _xy(x):
    x = np.asarray(x, dtype=float)
    return x[:, 0], x[:, 1]


def _stack(gx, gy):
    return np.column_stack((gx, gy))


def _product(name, u, v):
    """Product of two solutions (value, gradient, Laplacian)."""
    def lap(x):
        gu, gv = u.gradient(x), v.gradient(x)
        return (u.laplacian(x) * v.value(x) + u.value(x) * v.laplacian(x)
                + 2.0 * (gu * gv).sum(axis=1))
    return Solution(
        name,
        lambda x: u.value(x) * v.value(x),
        lambda x: u.gradient(x) * v.value(x)[:, None]
        + u.value(x)[:, None] * v.gradient(x),
        lap)


# ---------------------------------------------------------------------------
# catalogue
# ---------------------------------------------------------------------------
def _linear(a, b, c, m):
    return Solution(
        f"{a} x + {b} y + {c}",
        lambda x: a * _xy(x)[0] + b * _xy(x)[1] + c,
        lambda x: np.tile([a, b], (len(x), 1)).astype(float),
        lambda x: np.zeros(len(x)))


def _paraboloid(a, b, c, m):
    return Solution(
        f"{a} x^2 + {b} y^2 + {c}",
        lambda x: a * _xy(x)[0] ** 2 + b * _xy(x)[1] ** 2 + c,
        lambda x: _stack(2 * a * _xy(x)[0], 2 * b * _xy(x)[1]),
        lambda x: np.full(len(x), 2.0 * (a + b)))


def _bivariate(a, b, c, m):
    m = int(m)
    if m <= 0:
        raise ValueError("m must be positive")
    return Solution(
        f"{a} x^{m} + {b} y^{m} + {c}",
        lambda x: a * _xy(x)[0] ** m + b * _xy(x)[1] ** m + c,
        lambda x: _stack(m * a * _xy(x)[0] ** (m - 1),
                         m * b * _xy(x)[1] ** (m - 1)),
        lambda x: m * (m - 1) * (a * _xy(x)[0] ** max(m - 2, 0)
                                 + b * _xy(x)[1] ** max(m - 2, 0))
        * (m >= 2))


def _monomial(a, b, c, m):
    # C++ MonomialSolution: a x^b y^c (b and c are the exponents)
    mx, my = int(b), int(c)

    def p(s, n):
        return s ** n if n > 0 else np.ones_like(s)

    def dp(s, n):
        return n * s ** (n - 1) if n > 0 else np.zeros_like(s)

    def ddp(s, n):
        return n * (n - 1) * s ** (n - 2) if n > 1 else np.zeros_like(s)

    return Solution(
        f"{a} x^{mx} y^{my}",
        lambda x: a * p(_xy(x)[0], mx) * p(_xy(x)[1], my),
        lambda x: a * _stack(dp(_xy(x)[0], mx) * p(_xy(x)[1], my),
                             p(_xy(x)[0], mx) * dp(_xy(x)[1], my)),
        lambda x: a * (ddp(_xy(x)[0], mx) * p(_xy(x)[1], my)
                       + p(_xy(x)[0], mx) * ddp(_xy(x)[1], my)))


def _bell(a, b, c, m):
    def g(s):
        return 4.0 * s * (1.0 - s)

    def gs(s):
        return 4.0 * (1.0 - 2.0 * s)

    return Solution(
        "16 x (1-x) y (1-y)",
        lambda x: g(_xy(x)[0]) * g(_xy(x)[1]),
        lambda x: _stack(gs(_xy(x)[0]) * g(_xy(x)[1]),
                         g(_xy(x)[0]) * gs(_xy(x)[1])),
        lambda x: -8.0 * (g(_xy(x)[0]) + g(_xy(x)[1])))


def _atan_ramp(a, b, c):
    # arctan(a x + b y + c)
    def r(x):
        return a * _xy(x)[0] + b * _xy(x)[1] + c

    def fs(s):
        return 1.0 / (1.0 + s ** 2)

    return Solution(
        f"arctan({a} x + {b} y + {c})",
        lambda x: np.arctan(r(x)),
        lambda x: fs(r(x))[:, None] * np.array([a, b]),
        lambda x: -2.0 * r(x) * fs(r(x)) ** 2 * (a * a + b * b))


def _rbs_atan(a, b, c, m):
    # C++ RBS_ATAN_Solution uses fixed a = 5, b = 3, c = -5
    return _product("16 x (1-x) y (1-y) arctan(5 x + 3 y - 5)",
                    _bell(a, b, c, m), _atan_ramp(5.0, 3.0, -5.0))


def _sinsin(freq):
    w = freq * np.pi
    return Solution(
        f"sin({freq} pi x) sin({freq} pi y)",
        lambda x: np.sin(w * _xy(x)[0]) * np.sin(w * _xy(x)[1]),
        lambda x: w * _stack(np.cos(w * _xy(x)[0]) * np.sin(w * _xy(x)[1]),
                             np.sin(w * _xy(x)[0]) * np.cos(w * _xy(x)[1])),
        lambda x: -2.0 * w * w * np.sin(w * _xy(x)[0])
        * np.sin(w * _xy(x)[1]))


def _coscos(a, b, c, m):
    w = 2.0 * np.pi
    return Solution(
        "cos(2 pi x) cos(2 pi y)",
        lambda x: np.cos(w * _xy(x)[0]) * np.cos(w * _xy(x)[1]),
        lambda x: -w * _stack(np.sin(w * _xy(x)[0]) * np.cos(w * _xy(x)[1]),
                              np.cos(w * _xy(x)[0])
                              * np.sin(w * _xy(x)[1])),
        lambda x: -2.0 * w * w * np.cos(w * _xy(x)[0])
        * np.cos(w * _xy(x)[1]))


def _expexp(a, b, c, m):
    def e(x):
        return np.exp(_xy(x)[0] + _xy(x)[1])
    return Solution("exp(x + y)", e, lambda x: _stack(e(x), e(x)),
                    lambda x: 2.0 * e(x))


def _logpoly(a, b, c, m):
    def f(x):
        return (1 + _xy(x)[0]) ** 2 + (1 + _xy(x)[1]) ** 2

    def value(x):
        X, Y = _xy(x)  # noqa: N806
        return np.log(f(x)) - X * Y ** 3 + X ** 3 * Y

    def gradient(x):
        X, Y = _xy(x)  # noqa: N806
        return _stack(2 * (1 + X) / f(x) - Y ** 3 + 3 * X ** 2 * Y,
                      2 * (1 + Y) / f(x) - 3 * X * Y ** 2 + X ** 3)

    def laplacian(x):
        X, Y = _xy(x)  # noqa: N806
        ff = f(x)
        return (4.0 / ff - 4 * ((1 + X) ** 2 + (1 + Y) ** 2) / ff ** 2
                + 6 * X * Y - 6 * X * Y)

    return Solution("log((1+x)^2 + (1+y)^2) - x y^3 + x^3 y", value,
                    gradient, laplacian)


_EPS = 1e-20


def _mild_singular(a, b, c, m):
    # r^2 [log(r) sin(2 theta) + theta cos(2 theta)], harmonic
    def value(x):
        X, Y = _xy(x)  # noqa: N806
        X = X + _EPS  # noqa: N806
        return X * Y * np.log(X * X + Y * Y) \
            + np.arctan2(Y, X) * (X * X - Y * Y)

    def gradient(x):
        X, Y = _xy(x)  # noqa: N806
        X = X + _EPS  # noqa: N806
        lg, th = np.log(X * X + Y * Y), np.arctan2(Y, X)
        return _stack(Y * lg + 2 * th * X + Y, X * lg - 2 * th * Y + X)

    return Solution("r^2 [log(r) sin(2 theta) + theta cos(2 theta)]",
                    value, gradient, lambda x: np.zeros(len(x)))


def _radial(a, b, c, m, alpha=0.6):
    def rad(x):
        return np.sqrt((np.asarray(x) ** 2).sum(axis=1)) + _EPS

    return Solution(
        f"r^{alpha}",
        lambda x: rad(x) ** alpha,
        lambda x: (alpha * rad(x) ** (alpha - 2.0))[:, None]
        * np.asarray(x, dtype=float),
        lambda x: alpha * alpha * rad(x) ** (alpha - 2.0))


def _lshape(a, b, c, m):
    # r^(2/3) sin(2/3 (atan2(y, x) + pi/2)), harmonic
    def th(x):
        X, Y = _xy(x)  # noqa: N806
        return 2.0 / 3.0 * (np.arctan2(Y, X + _EPS) + np.pi / 2.0)

    def value(x):
        X, Y = _xy(x)  # noqa: N806
        return (X * X + Y * Y) ** (1.0 / 3.0) * np.sin(th(x))

    def gradient(x):
        X, Y = _xy(x)  # noqa: N806
        d = _EPS + (X * X + Y * Y) ** (2.0 / 3.0)
        s, co = np.sin(th(x)), np.cos(th(x))
        return 2.0 / 3.0 * _stack((s * X - co * Y) / d, (s * Y + co * X) / d)

    return Solution("r^(2/3) sin(2/3 theta) (L-shape)", value, gradient,
                    lambda x: np.zeros(len(x)))


def _loglog(a, b, c, m):
    def rad2(x):
        return (np.asarray(x) ** 2).sum(axis=1) + _EPS

    def l2r(x):
        return np.log(2.0 / (np.sqrt(rad2(x) - _EPS) + _EPS))

    def value(x):
        return np.log(l2r(x))

    def gradient(x):
        return -np.asarray(x, dtype=float) / (rad2(x) * l2r(x))[:, None]

    def laplacian(x):
        X, Y = _xy(x)  # noqa: N806
        den2 = (rad2(x) * l2r(x)) ** 2
        lx = ((X * X - Y * Y) * l2r(x) - X * X) / den2
        ly = ((Y * Y - X * X) * l2r(x) - Y * Y) / den2
        return lx + ly

    return Solution("log log (2 / r)", value, gradient, laplacian)


def _sum(*parts):
    def build(a, b, c, m):
        out = parts[0](a, b, c, m)
        for p in parts[1:]:
            out = out + p(a, b, c, m)
        return out
    return build


def _prod(name, first, second):
    def build(a, b, c, m):
        return _product(name, first(a, b, c, m), second(a, b, c, m))
    return build


FLAGS = {
    0: ("a x + b y + c", _linear),
    1: ("a x^2 + b y^2 + c", _paraboloid),
    10: ("a x^m + b y^m + c", _bivariate),
    11: ("a x^b y^c", _monomial),
    2: ("16 x (1-x) y (1-y)", _bell),
    20: ("16 x (1-x) y (1-y) arctan(5 x + 3 y - 5)", _rbs_atan),
    3: ("sin(2 pi x) sin(2 pi y)", lambda a, b, c, m: _sinsin(2.0)),
    30: ("sin(pi x) sin(pi y)", lambda a, b, c, m: _sinsin(1.0)),
    31: ("exp(x + y)", _expexp),
    32: ("log((1+x)^2 + (1+y)^2) - x y^3 + x^3 y", _logpoly),
    33: ("cos(2 pi x) cos(2 pi y)", _coscos),
    6: ("sin(2 pi x) sin(2 pi y) + a x^2 + b y^2 + c",
        _sum(lambda a, b, c, m: _sinsin(2.0), _paraboloid)),
    60: ("sin(2 pi x) sin(2 pi y) + a x^m + b y^m + c",
         _sum(lambda a, b, c, m: _sinsin(2.0), _bivariate)),
    8: ("r^2 [log(r) sin(2 theta) + theta cos(2 theta)]", _mild_singular),
    80: ("r^0.6", _radial),
    81: ("r^0.6 + sin(2 pi x) sin(2 pi y)",
         _sum(_radial, lambda a, b, c, m: _sinsin(2.0))),
    82: ("r^0.6 sin(2 pi x) sin(2 pi y)",
         _prod("r^0.6 sin(2 pi x) sin(2 pi y)", _radial,
               lambda a, b, c, m: _sinsin(2.0))),
    83: ("r^0.6 cos(2 pi x) cos(2 pi y)",
         _prod("r^0.6 cos(2 pi x) cos(2 pi y)", _radial, _coscos)),
    9: ("r^(2/3) sin(2/3 theta) (L-shape)", _lshape),
    90: ("log log (2 / r)", _loglog),
}


def solution(flag: int, a: float = 1.0, b: float = 1.0, c: float = 1.0,
             m: int = 2) -> Solution:
    """Exact solution of the C++ catalogue with the given flag.

    Parameters
    ----------
    flag : int
        One of ``FLAGS``.
    a, b, c, m
        Parameters of the C++ ``RPars`` (``soln_a``, ``soln_b``,
        ``soln_c``, ``soln_m``), used by flags 0, 1, 10, 11, 6, 60.
    """
    if flag not in FLAGS:
        raise ValueError(f"unknown solution flag {flag}; available: "
                         f"{sorted(FLAGS)}")
    name, build = FLAGS[flag]
    sol = build(float(a), float(b), float(c), m)
    return Solution(name, sol.value, sol.gradient, sol.laplacian, flag)


def polynomial_solution(k: int, seed: int = 0) -> Solution:
    """Return a random polynomial of degree ``k`` (patch test).

    The polynomial is written in the scaled monomials centred at
    ``(0.5, 0.5)`` with scaling length 1, with random coefficients.
    """
    basis = ScaledMonomials([0.5, 0.5], 1.0, k)
    coef = np.random.default_rng(seed).normal(size=basis.n_poly)
    lap = basis.laplacian_matrix() @ coef
    lower = ScaledMonomials([0.5, 0.5], 1.0, max(k - 2, 0))
    return Solution(
        f"random polynomial of degree {k}",
        lambda x: basis.evaluate(coef, x),
        lambda x: np.einsum("nps,p->ns", basis.gradients(x), coef),
        lambda x: lower.evaluate(lap, x) if k >= 2 else np.zeros(len(x)))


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
