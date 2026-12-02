"""Approximation errors and convergence tables.

The virtual element solution ``u_h`` is not known in closed form inside
the elements, so the errors are measured on its polynomial projections
(book, Chapter 6):

- ``L^2`` error: ``||u - Pi^0_k u_h||_{0,E}`` summed over the elements
  (default, ``l2="zero"``), or with ``Pi^nabla_k`` (``l2="nabla"``);
- ``H^1`` seminorm error: ``||grad u - grad Pi^nabla_k u_h||_{0,E}``
  (default, ``h1="nabla"``), or with ``Pi^0_k`` (``h1="zero"``, as in
  the C++ code);
- maximum error at the vertices, ``max_V |u(V) - u_h(V)|``.

The relative errors divide by the same norm of ``u``. The text writer
``write_err_dat`` produces the columns of the file ``err.dat`` of the
C++ code: ``nR nF nV ndofs h_max resd H1_abs H1_rel L2_abs L2_rel
Li_abs Li_rel``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from .quadrature import region_rule

__all__ = [
    "ErrorRecord",
    "compute_errors",
    "convergence_rates",
    "format_table",
    "write_csv",
    "write_err_dat",
]


@dataclass
class ErrorRecord:
    """Errors of one run."""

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
    li_abs: float
    li_rel: float

    def as_dict(self) -> dict:
        """Return the record as a dictionary."""
        return asdict(self)


def compute_errors(sol, exact, l2: str = "zero", h1: str = "nabla",
                   quad_degree: int | None = None) -> ErrorRecord:
    """Errors of a discrete solution against an exact solution.

    Parameters
    ----------
    sol : vemkit.solve.DiscreteSolution
    exact : vemkit.problems.Solution
    l2, h1 : {"zero", "nabla"}
        Projection of ``u_h`` used in the ``L^2`` and ``H^1`` errors.
    quad_degree : int, optional
        Degree of the element rule (default ``2 k + 4``).

    Returns
    -------
    ErrorRecord
    """
    for name, kind in (("l2", l2), ("h1", h1)):
        if kind not in ("zero", "nabla"):
            raise ValueError(f"{name} must be 'zero' or 'nabla'")
    mesh, k = sol.mesh, sol.k
    deg = 2 * k + 4 if quad_degree is None else int(quad_degree)
    e0 = n0 = e1 = n1 = 0.0
    for r in range(mesh.n_region()):
        el = sol.element(r)
        x, w = region_rule(mesh, r, deg)
        uh = sol.local_dofs(r)
        c0 = (el.pi_zero_star if l2 == "zero" else el.pi_nabla_star) @ uh
        c1 = (el.pi_zero_star if h1 == "zero" else el.pi_nabla_star) @ uh
        u = exact.value(x)
        gu = exact.gradient(x)
        d0 = u - el.basis.values(x) @ c0
        d1 = gu - np.einsum("nps,p->ns", el.basis.gradients(x), c1)
        e0 += w @ d0 ** 2
        n0 += w @ u ** 2
        e1 += w @ (d1 ** 2).sum(axis=1)
        n1 += w @ (gu ** 2).sum(axis=1)
    uv = exact.value(mesh.coords)
    li = np.abs(uv - sol.vertex_values()).max()
    mu = np.abs(uv).max()

    def rel(a, b):
        return a / b if b > 0 else a

    return ErrorRecord(
        mesh.n_region(), mesh.n_face(), mesh.n_vertex(), sol.n_dofs,
        float(mesh.h_max()), float(sol.residual),
        float(np.sqrt(e1)), float(rel(np.sqrt(e1), np.sqrt(n1))),
        float(np.sqrt(e0)), float(rel(np.sqrt(e0), np.sqrt(n0))),
        float(li), float(rel(li, mu)))


def convergence_rates(records, error: str = "l2_rel",
                      against: str = "h") -> np.ndarray:
    """Rates of convergence between consecutive runs.

    Parameters
    ----------
    records : sequence of ErrorRecord
    error : str
        Field of ``ErrorRecord``.
    against : {"h", "dofs"}
        ``h``: ``log(e_i / e_{i-1}) / log(h_i / h_{i-1})``;
        ``dofs``: with ``h`` replaced by ``N_dofs^{-1/2}``.

    Returns
    -------
    ndarray, shape (len(records),)
        ``nan`` for the first run.
    """
    e = np.array([getattr(r, error) for r in records], dtype=float)
    if against == "h":
        h = np.array([r.h_max for r in records], dtype=float)
    elif against == "dofs":
        h = np.array([r.n_dofs for r in records], dtype=float) ** -0.5
    else:
        raise ValueError("against must be 'h' or 'dofs'")
    out = np.full(len(e), np.nan)
    out[1:] = np.log(e[1:] / e[:-1]) / np.log(h[1:] / h[:-1])
    return out


def format_table(records, against: str = "h") -> str:
    """Plain-text convergence table (relative errors and rates)."""
    lines = [f"{'nR':>7} {'ndofs':>8} {'h':>10} "
             f"{'L2_rel':>10} {'rate':>5} {'H1_rel':>10} {'rate':>5} "
             f"{'Li_rel':>10} {'rate':>5}"]
    rates = {e: convergence_rates(records, e, against)
             for e in ("l2_rel", "h1_rel", "li_rel")}

    def fr(x):
        return f"{'-':>5}" if np.isnan(x) else f"{x:5.2f}"

    for i, r in enumerate(records):
        lines.append(
            f"{r.n_region:7d} {r.n_dofs:8d} {r.h_max:10.3e} "
            f"{r.l2_rel:10.3e} {fr(rates['l2_rel'][i])} "
            f"{r.h1_rel:10.3e} {fr(rates['h1_rel'][i])} "
            f"{r.li_rel:10.3e} {fr(rates['li_rel'][i])}")
    return "\n".join(lines)


def write_csv(path, records) -> None:
    """Write the records to a CSV file with a header line."""
    names = list(ErrorRecord.__dataclass_fields__)
    with open(path, "w") as out:
        out.write(",".join(names) + "\n")
        for r in records:
            d = r.as_dict()
            out.write(",".join(repr(d[n]) if isinstance(d[n], float)
                               else str(d[n]) for n in names) + "\n")


def write_err_dat(path, records) -> None:
    """Write the records in the format of the C++ ``err.dat``.

    One line per run, columns ``nR nF nV ndofs h_max resd H1_abs H1_rel
    L2_abs L2_rel Li_abs Li_rel``. The absolute errors of the C++ code
    differ by a constant factor (see the reference documentation);
    the relative errors are directly comparable.
    """
    with open(path, "w") as out:
        for r in records:
            out.write(
                f"{r.n_region:8d} {r.n_face:8d} {r.n_vertex:8d} "
                f"{r.n_dofs:8d} {r.h_max:14.6e} {r.residual:14.6e} "
                f"{r.h1_abs:14.6e} {r.h1_rel:14.6e} "
                f"{r.l2_abs:14.6e} {r.l2_rel:14.6e} "
                f"{r.li_abs:14.6e} {r.li_rel:14.6e}\n")
