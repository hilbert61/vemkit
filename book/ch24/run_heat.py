"""Chapter 24, Section 24.7: runs of the heat-equation solver.

Usage (from ``book/ch24``)::

    python run_heat.py space
    python run_heat.py time
    python run_heat.py mass
    python run_heat.py explicit
    python run_heat.py summary

Common settings: unit square, exact solution ``u = exp(-t) sin(pi x)
sin(pi y)`` (``vemkit.parabolic.heat_sine_problem``), homogeneous
Dirichlet data, final time T = 1, initial value by the discrete elliptic
projection; dofi stabilization of the stiffness with tau = 1; mass
stabilization with factor ``tau_mass`` (default 1). Errors at T through
``vemkit.errors.compute_errors`` (L2 error of Pi^0_k u_h, H1 seminorm
error of Pi^nabla_k u_h). Mesh families of Sections 5.7 and 20.9:
``voronoi`` (n^2 cells, generator seed 1, 20 Lloyd iterations) and
``quads`` (n x n quadrilaterals with interior vertices moved at random,
MeshManager flag 102, wx = wy = 0.5).

space
    Crank-Nicolson, n = 4, 8, 16, 32, k = 1, 2, 3, both families. Time
    step dt = 1/N_t with N_t the smallest power of two not below
    4 n^((k+1)/2), so that the time error (order dt^2) stays below the
    spatial L2 error (order h^(k+1)). Check: on the finest mesh the run
    is repeated with dt/2, and the relative change of the errors is
    written to ``output/space_check.csv``.
    Output: ``output/space_<family>_k<k>.csv``.

time
    Voronoi mesh n = 16, k = 3; backward Euler and Crank-Nicolson with
    dt = 1/2, 1/4, ..., 1/256. Two errors at T: against the exact
    solution, and against a reference on the same mesh (Crank-Nicolson,
    dt = 1/16384), in the mass norm m_h(d, d)^(1/2) and the energy
    norm a_h(d, d)^(1/2) of the difference d of the degrees of freedom
    (time error alone). Output: ``output/time_<scheme>.csv``.

mass
    tau_mass = 0 and 1, both families, k = 1, 2, 3, n = 4, 8, 16, 32:
    largest eigenvalue lambda_max of (A, M) on the interior unknowns,
    lambda_max h_max^2 and lambda_max h_min^2 (h = element diameter),
    and the Crank-Nicolson errors at T with the time step of ``space``.
    Output: ``output/mass_<family>_k<k>.csv``.

explicit
    Explicit Euler (theta = 0), Voronoi n = 8, 16, k = 1, 2, 3,
    tau_mass = 1: N_t = ceil(lambda_max / (2c)) steps (dt = 1/N_t <=
    2c/lambda_max) for c = 0.9, 0.99, and N_t = floor(lambda_max / (2c))
    (dt >= 2c/lambda_max) for c = 1.01, 1.1. Errors at T (inf when the
    solution overflows). Output: ``output/explicit.csv``.

summary
    Rates (with respect to N_dofs^(-1/2), from the unrounded values) and
    the quantities quoted in the book: ``output/summary.txt``.

Each output file starts with a comment line giving the software
versions and the date.
"""

import csv
import math
import platform
import sys
import time
import warnings
from pathlib import Path

import meshmanager
import numpy as np
import scipy
from meshmanager.generators import builtin_mesh, voronoi_mesh

import vemkit
from vemkit.errors import compute_errors
from vemkit.parabolic import (
    heat_matrices,
    heat_sine_problem,
    pencil_max_eigenvalue,
    solve_heat,
)

OUT = Path(__file__).parent / "output"
SIZES = (4, 8, 16, 32)
DEGREES = (1, 2, 3)
FAMILIES = ("voronoi", "quads")
PROBLEM = heat_sine_problem()
T_STEPS = (2, 4, 8, 16, 32, 64, 128, 256)
T_REF = 16384
EXPLICIT_C = (0.9, 0.99, 1.01, 1.1)


def header() -> str:
    """Return the comment line with versions and date."""
    return (f"# python {platform.python_version()}, numpy {np.__version__},"
            f" scipy {scipy.__version__}, vemkit {vemkit.__version__}, "
            f"meshmanager {meshmanager.__version__}, "
            f"{time.strftime('%Y-%m-%d %H:%M')}")


def build(family: str, n: int):
    """Return a mesh of the unit square."""
    if family == "voronoi":
        return voronoi_mesh(n * n, seed=1, lloyd=20)
    if family == "quads":
        return builtin_mesh(102, n, wx=0.5, wy=0.5)
    raise ValueError(family)


def space_steps(n: int, k: int) -> int:
    """Return the number of time steps of the ``space`` runs."""
    target = 4.0 * n ** ((k + 1) / 2.0)
    return 2 ** math.ceil(math.log2(target))


def write_rows(path, rows) -> None:
    """Write a list of dictionaries to a CSV file."""
    with open(path, "w", newline="") as fh:
        fh.write(header() + "\n")
        w = csv.writer(fh)
        keys = list(rows[0])
        w.writerow(keys)
        for r in rows:
            w.writerow([repr(r[c]) if isinstance(r[c], float) else r[c]
                        for c in keys])


def read_rows(path):
    """Read a CSV file written by ``write_rows``."""
    with open(path) as fh:
        lines = [ln for ln in fh if not ln.startswith("#")]
    rd = csv.DictReader(lines)
    out = []
    for r in rd:
        d = {}
        for c, v in r.items():
            try:
                d[c] = int(v)
            except ValueError:
                try:
                    d[c] = float(v)
                except ValueError:
                    d[c] = v
        out.append(d)
    return out


def errors_row(mesh, res, extra) -> dict:
    """Errors of a run at the final time, with extra columns."""
    e = compute_errors(res.solution, PROBLEM.exact(res.t_final))
    row = dict(extra)
    row.update(n_region=mesh.n_region(), n_dofs=res.info["n_dofs"],
               n_unknowns=res.info["n_unknowns"],
               h_max=float(mesh.h_max()), dt=res.dt, n_steps=res.n_steps,
               h1_abs=e.h1_abs, h1_rel=e.h1_rel, l2_abs=e.l2_abs,
               l2_rel=e.l2_rel)
    return row


def space() -> None:
    """Refinement in space with Crank-Nicolson."""
    checks = []
    for family in FAMILIES:
        for k in DEGREES:
            rows = []
            for n in SIZES:
                mesh = build(family, n)
                mats = heat_matrices(mesh, k)
                nt = space_steps(n, k)
                t0 = time.perf_counter()
                res = solve_heat(mesh, k, PROBLEM, theta=0.5, dt=1.0 / nt,
                                 n_steps=nt, mats=mats)
                sec = time.perf_counter() - t0
                rows.append(errors_row(mesh, res, dict(n=n))
                            | dict(seconds=round(sec, 3)))
                if n == SIZES[-1]:
                    half = solve_heat(mesh, k, PROBLEM, theta=0.5,
                                      dt=0.5 / nt, n_steps=2 * nt,
                                      mats=mats)
                    h = errors_row(mesh, half, dict(n=n))
                    checks.append(dict(
                        family=family, k=k, n=n, n_steps=nt,
                        l2_rel=rows[-1]["l2_rel"], l2_rel_half=h["l2_rel"],
                        h1_rel=rows[-1]["h1_rel"], h1_rel_half=h["h1_rel"]))
            write_rows(OUT / f"space_{family}_k{k}.csv", rows)
            print(family, k, [f"{r['l2_rel']:.3e}" for r in rows],
                  flush=True)
    write_rows(OUT / "space_check.csv", checks)


def _norms(mats, d):
    """Mass and energy norms of a vector of degrees of freedom."""
    return (float(np.sqrt(max(d @ (mats.M @ d), 0.0))),
            float(np.sqrt(max(d @ (mats.A @ d), 0.0))))


def time_convergence() -> None:
    """Refinement in time on a fixed mesh."""
    mesh, k = build("voronoi", 16), 3
    mats = heat_matrices(mesh, k)
    ref = solve_heat(mesh, k, PROBLEM, theta=0.5, dt=1.0 / T_REF,
                     n_steps=T_REF, mats=mats).solution.u
    for name, theta in (("be", 1.0), ("cn", 0.5)):
        rows = []
        for nt in T_STEPS:
            res = solve_heat(mesh, k, PROBLEM, theta=theta, dt=1.0 / nt,
                             n_steps=nt, mats=mats)
            m_err, a_err = _norms(mats, res.solution.u - ref)
            m_ref, a_ref = _norms(mats, ref)
            rows.append(errors_row(mesh, res, dict(scheme=name))
                        | dict(time_mass_rel=m_err / m_ref,
                               time_energy_rel=a_err / a_ref))
        write_rows(OUT / f"time_{name}.csv", rows)
        print(name, [f"{r['time_mass_rel']:.3e}" for r in rows], flush=True)


def mass() -> None:
    """Pencil eigenvalue and accuracy with and without mass stabilization."""
    for family in FAMILIES:
        for k in DEGREES:
            rows = []
            for n in SIZES:
                mesh = build(family, n)
                diam = np.asarray(mesh.regn_diam_array, dtype=float)
                for tau_mass in (0.0, 1.0):
                    mats = heat_matrices(mesh, k, tau_mass=tau_mass)
                    lam = pencil_max_eigenvalue(mats.A, mats.M, mats.free)
                    nt = space_steps(n, k)
                    res = solve_heat(mesh, k, PROBLEM, theta=0.5,
                                     dt=1.0 / nt, n_steps=nt, mats=mats)
                    rows.append(errors_row(mesh, res, dict(
                        n=n, tau_mass=tau_mass))
                        | dict(h_min=float(diam.min()), lambda_max=lam,
                               lam_hmax2=lam * float(diam.max()) ** 2,
                               lam_hmin2=lam * float(diam.min()) ** 2))
            write_rows(OUT / f"mass_{family}_k{k}.csv", rows)
            print(family, k, [f"{r['lam_hmax2']:.3g}" for r in rows],
                  flush=True)


def explicit() -> None:
    """Explicit Euler below and above the limit 2 / lambda_max."""
    rows = []
    for n in (8, 16):
        mesh = build("voronoi", n)
        for k in DEGREES:
            mats = heat_matrices(mesh, k)
            lam = pencil_max_eigenvalue(mats.A, mats.M, mats.free)
            for c in EXPLICIT_C:
                nt = (math.ceil(lam / (2 * c)) if c < 1
                      else math.floor(lam / (2 * c)))
                with warnings.catch_warnings(), np.errstate(all="ignore"):
                    warnings.simplefilter("ignore")
                    res = solve_heat(mesh, k, PROBLEM, theta=0.0,
                                     dt=1.0 / nt, n_steps=nt, mats=mats)
                    row = errors_row(mesh, res, dict(n=n, k=k, c=c))
                for key in ("h1_abs", "h1_rel", "l2_abs", "l2_rel"):
                    if not np.isfinite(row[key]):
                        row[key] = float("inf")
                row |= dict(lambda_max=lam, dt_ratio=(1.0 / nt) * lam / 2)
                rows.append(row)
                print(n, k, c, nt, f"{row['l2_rel']:.3e}", flush=True)
    write_rows(OUT / "explicit.csv", rows)


def _rate(rows, key):
    """Last rate with respect to N_dofs^(-1/2)."""
    a, b = rows[-2], rows[-1]
    return -2.0 * math.log(b[key] / a[key]) / math.log(
        b["n_dofs"] / a["n_dofs"])


def summary() -> None:
    """Write ``output/summary.txt``."""
    lines = [header(), ""]
    lines.append("space: Crank-Nicolson, last rates w.r.t. N^(-1/2) "
                 "and finest relative errors")
    for family in FAMILIES:
        for k in DEGREES:
            rows = read_rows(OUT / f"space_{family}_k{k}.csv")
            f = rows[-1]
            lines.append(
                f"  {family:8s} k={k}: N={f['n_dofs']:6d} n_steps="
                f"{f['n_steps']:5d} H1 rate {_rate(rows, 'h1_abs'):.2f} "
                f"L2 rate {_rate(rows, 'l2_abs'):.2f} H1_rel "
                f"{f['h1_rel']:.4e} L2_rel {f['l2_rel']:.4e}")
    lines.append("space check (finest mesh, dt halved): relative change")
    for c in read_rows(OUT / "space_check.csv"):
        dl2 = abs(c["l2_rel_half"] - c["l2_rel"]) / c["l2_rel"]
        dh1 = abs(c["h1_rel_half"] - c["h1_rel"]) / c["h1_rel"]
        lines.append(f"  {c['family']:8s} k={c['k']}: L2 {dl2:.2e} "
                     f"H1 {dh1:.2e}")
    lines.append("")
    lines.append("time: Voronoi n=16, k=3; rates between consecutive dt "
                 "of the time error (mass norm, vs reference dt=1/16384)")
    for name in ("be", "cn"):
        rows = read_rows(OUT / f"time_{name}.csv")
        tm = [r["time_mass_rel"] for r in rows]
        rates = [math.log2(tm[i] / tm[i + 1]) for i in range(len(tm) - 1)]
        lines.append(f"  {name}: errors " + " ".join(f"{v:.3e}" for v in tm))
        lines.append("      rates  " + " ".join(f"{v:.3f}" for v in rates))
        lines.append("      L2_rel vs exact " + " ".join(
            f"{r['l2_rel']:.3e}" for r in rows))
    lines.append("")
    lines.append("mass: lambda_max h_max^2 for n = 4, 8, 16, 32 "
                 "(tau_mass = 1 | 0), and L2_rel ratio tau0/tau1 "
                 "at n = 32")
    for family in FAMILIES:
        for k in DEGREES:
            rows = read_rows(OUT / f"mass_{family}_k{k}.csv")
            s1 = [r["lam_hmax2"] for r in rows if r["tau_mass"] == 1.0]
            s0 = [r["lam_hmax2"] for r in rows if r["tau_mass"] == 0.0]
            e1 = [r for r in rows if r["tau_mass"] == 1.0][-1]
            e0 = [r for r in rows if r["tau_mass"] == 0.0][-1]
            lines.append(
                f"  {family:8s} k={k}: " + " ".join(f"{v:.4g}" for v in s1)
                + " | " + " ".join(f"{v:.4g}" for v in s0)
                + f" | L2 ratio {e0['l2_rel'] / e1['l2_rel']:.4f}"
                + f" H1 ratio {e0['h1_rel'] / e1['h1_rel']:.4f}")
    lines.append("mass: lambda_max h_min^2 (h_min = smallest element "
                 "diameter), tau_mass = 1, n = 4, 8, 16, 32")
    for family in FAMILIES:
        for k in DEGREES:
            rows = read_rows(OUT / f"mass_{family}_k{k}.csv")
            s1 = [r["lam_hmin2"] for r in rows if r["tau_mass"] == 1.0]
            lines.append(f"  {family:8s} k={k}: "
                         + " ".join(f"{v:.4g}" for v in s1))
    lines.append("")
    lines.append("explicit: Voronoi, tau_mass = 1, dt*lambda_max/2 and "
                 "L2_rel at T")
    for r in read_rows(OUT / "explicit.csv"):
        lines.append(f"  n={r['n']:2d} k={r['k']} c={r['c']:<5g} "
                     f"lambda={r['lambda_max']:.6g} n_steps="
                     f"{r['n_steps']:7d} dt*lam/2={r['dt_ratio']:.5f} "
                     f"L2_rel={r['l2_rel']:.4e}")
    (OUT / "summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


COMMANDS = dict(space=space, time=time_convergence, mass=mass,
                explicit=explicit, summary=summary)

if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for arg in sys.argv[1:] or list(COMMANDS):
        COMMANDS[arg]()
