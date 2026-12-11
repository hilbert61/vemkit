"""Chapter 17, Section 17.7: serendipity and enhanced spaces in 2D.

Usage (from ``book/ch17``)::

    python run_serendipity.py convergence
    python run_serendipity.py counts
    python run_serendipity.py timing

Spaces: ``enhanced``, the space of Chapter 6 (``solve_poisson``), and
``serendipity``, the nodal serendipity space of Sections 17.2-17.4
(``vemkit.serendipity``, moments against P_{k - eta_E}, no stingy
threshold). Both with the dofi stabilization (tau = 1), the load rule of
degree 2k + 4 and a sparse direct solver.

Problem (Section 5.7): -Delta u = f on the unit square,
u = sin(2 pi x) sin(2 pi y), Dirichlet data on the whole boundary
(catalogue flag 3).

Meshes: ``voronoi`` (n^2 cells, seed 1, 20 Lloyd iterations) and
``quads`` (n x n quadrilaterals with the interior vertices moved at
random, MeshManager flag 102, wx = wy = 0.5), as in Chapter 15;
n = 4, 8, 16, 32, 64; k = 2, 3, 4.

``convergence``: errors E_1 = |u - Pi^nabla_k u_h|_1 and
E_0 = ||u - Pi^0_k u_h||_0 (``compute_errors``) for both spaces, one CSV
file per family, degree and space, ``output/conv_<family>_k<k>_<space>.csv``.
Summary ``output/serendipity_summary.txt``: patch test (polynomial of
degree k, n = 8, both spaces); orders between consecutive meshes from
the unrounded relative errors, against h_max and against N^(-1/2)
(N the number of cells); ratio of the serendipity error to the enhanced
error on each mesh; informal verdict ("orders as expected" when every
order on the last two meshes is within 0.2 of k for E_1 and k + 1 for
E_0), given separately against h_max and against N^(-1/2).

``counts``: n = 64, both families, k = 2, 3, 4: ``serendipity_counts``
(all unknowns, interior moments, skeleton, sum of the squared local
sizes, range of eta_E), and the size and the number of nonzeros of the
solved matrix (Dirichlet unknowns removed) for both spaces, without and
with static condensation. Output ``output/counts.txt``.

``timing``: n = 64, both families, k = 2, 3, 4, four configurations
(enhanced or serendipity, full or condensed). Three stages, timed
separately: (a) local matrices and load vectors; (b) global matrix,
that is, assembly of the local matrices (full) or static condensation
and assembly of the Schur complements (condensed); (c) elimination of
the Dirichlet unknowns and sparse direct solve, plus the recovery of
the moments when condensed. One warm-up run, then 5 repetitions;
median and range of the elapsed time (``time.perf_counter``) and of the
processor time (``time.process_time``). BLAS and OpenMP threads are set
to 1 before numpy is imported. Output ``output/timing.txt`` and
``output/timing.csv`` (every repetition); the log records the thread
settings and the processor.

Each output file starts with a comment line giving the software
versions and the date.
"""

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_var] = "1"

import csv  # noqa: E402
import platform  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import meshmanager  # noqa: E402
import numpy as np  # noqa: E402
import scipy  # noqa: E402
from meshmanager.generators import builtin_mesh, voronoi_mesh  # noqa: E402

import vemkit  # noqa: E402
from vemkit.assembly import (  # noqa: E402
    assemble_global,
    poisson_local_systems,
)
from vemkit.condensation import condense  # noqa: E402
from vemkit.dofs import GlobalDofs  # noqa: E402
from vemkit.errors import ErrorRecord, compute_errors  # noqa: E402
from vemkit.problems import (  # noqa: E402
    PoissonProblem,
    polynomial_solution,
    solution,
)
from vemkit.serendipity import (  # noqa: E402
    SerendipityDofs,
    serendipity_counts,
    serendipity_local_systems,
    solve_serendipity,
)
from vemkit.solve import (  # noqa: E402
    solve_poisson,
    solve_with_boundary_conditions,
)

OUT = Path(__file__).parent / "output"
SIZES = (4, 8, 16, 32, 64)
DEGREES = (2, 3, 4)
FAMILIES = ("voronoi", "quads")
SPACES = ("enhanced", "serendipity")
ERRORS = ("h1_rel", "l2_rel")
TOLERANCE = 0.2
REPEATS = 5
N_FINE = 64


def header() -> str:
    """Return the comment line with versions and date."""
    return (f"# python {platform.python_version()}, numpy {np.__version__},"
            f" scipy {scipy.__version__}, vemkit {vemkit.__version__}, "
            f"meshmanager {meshmanager.__version__}, "
            f"{time.strftime('%Y-%m-%d %H:%M')}")


def processor() -> str:
    """Return the processor model, from /proc/cpuinfo if available."""
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def build(family: str, n: int):
    """Return a mesh of the unit square."""
    if family == "voronoi":
        return voronoi_mesh(n * n, seed=1, lloyd=20)
    if family == "quads":
        return builtin_mesh(102, n, wx=0.5, wy=0.5)
    raise ValueError(family)


def solve(space: str, mesh, k: int, problem, condense_: bool = False):
    """Solve with one of the two spaces."""
    if space == "enhanced":
        return solve_poisson(mesh, k, problem, condense=condense_)
    return solve_serendipity(mesh, k, problem, condense=condense_)


def expected(k: int) -> dict:
    """Return the expected orders of the relative errors."""
    return {"h1_rel": k, "l2_rel": k + 1}


def orders(records, error: str, against: str = "h_max") -> np.ndarray:
    """Orders between consecutive meshes against h_max or N^{-1/2}."""
    e = np.array([getattr(r, error) for r in records])
    if against == "h_max":
        h = np.array([r.h_max for r in records])
    else:
        h = np.array([r.n_region for r in records], dtype=float) ** -0.5
    return np.log(e[1:] / e[:-1]) / np.log(h[1:] / h[:-1])


def write_records(path, records, extra) -> None:
    """Write error records plus extra columns to a CSV file."""
    names = list(ErrorRecord.__dataclass_fields__)
    keys = list(extra[0])
    with open(path, "w", newline="") as fh:
        fh.write(header() + "\n")
        w = csv.writer(fh)
        w.writerow(keys + names + ["seconds"])
        for (r, sec), ex in zip(records, extra, strict=True):
            d = r.as_dict()
            w.writerow([ex[k] for k in keys]
                       + [repr(d[n]) if isinstance(d[n], float) else d[n]
                          for n in names] + [f"{sec:.3f}"])


def patch_test(meshes) -> list:
    """Largest relative errors of the polynomial patch test."""
    lines = []
    for family in FAMILIES:
        for k in DEGREES:
            exact = polynomial_solution(k, seed=k)
            for space in SPACES:
                r = compute_errors(solve(space, meshes[family][8], k,
                                         PoissonProblem(exact)), exact)
                worst = max(r.h1_rel, r.l2_rel, r.li_rel)
                lines.append(f"patch {family} k={k} {space}: largest "
                             f"relative error {worst:.2e}, residual "
                             f"{r.residual:.2e}")
    return lines


def convergence() -> None:
    """Convergence of both spaces on both mesh families."""
    OUT.mkdir(exist_ok=True)
    meshes = {f: {n: build(f, n) for n in SIZES} for f in FAMILIES}
    exact = solution(3)
    problem = PoissonProblem(exact)
    summary = [header(), "", "Patch test (n = 8, u of degree k)"]
    summary += patch_test(meshes)
    summary += ["", "Orders of the relative errors between consecutive "
                "meshes (n = 4 -> 8 -> 16 -> 32 -> 64), against h_max "
                "and against N^(-1/2), N the number of cells"]
    for family in FAMILIES:
        for k in DEGREES:
            runs = {}
            for space in SPACES:
                recs, extra = [], []
                for n in SIZES:
                    t0 = time.perf_counter()
                    sol = solve(space, meshes[family][n], k, problem)
                    sec = time.perf_counter() - t0
                    r = compute_errors(sol, exact)
                    recs.append((r, sec))
                    extra.append(dict(family=family, n=n, space=space))
                    print(f"{family} k={k} {space} n={n}: N_dofs "
                          f"{r.n_dofs} E1 {r.h1_rel:.3e} E0 "
                          f"{r.l2_rel:.3e} ({sec:.2f} s)", flush=True)
                write_records(OUT / f"conv_{family}_k{k}_{space}.csv",
                              recs, extra)
                runs[space] = [r for r, _ in recs]
            for space in SPACES:
                rr = runs[space]
                summary.append("")
                summary.append(f"{family} k={k} {space}: finest mesh "
                               f"{rr[-1].n_region} cells, h_max "
                               f"{rr[-1].h_max:.3e}, unknowns "
                               f"{rr[-1].n_dofs}")
                for against in ("h_max", "cells"):
                    label = "h_max" if against == "h_max" else "N^(-1/2)"
                    summary.append(f"  against {label}")
                    ok = True
                    for e in ERRORS:
                        o = orders(rr, e, against)
                        ok &= bool(np.all(np.abs(o[-2:] - expected(k)[e])
                                          <= TOLERANCE))
                        summary.append(
                            f"    {e:7s} finest {getattr(rr[-1], e):.3e}"
                            f"  orders " + " ".join(f"{x:5.2f}" for x in o)
                            + f"  (expected {expected(k)[e]})")
                    summary.append(f"    verdict (against {label}): " + (
                        "orders as expected" if ok else
                        "some order differs by more than 0.2 on the last "
                        "two meshes"))
            summary.append(f"{family} k={k}: ratio serendipity/enhanced "
                           "of the relative errors, n = 4 .. 64")
            for e in ERRORS:
                ratio = [getattr(s_, e) / getattr(e_, e)
                         for s_, e_ in zip(runs["serendipity"],
                                           runs["enhanced"], strict=True)]
                summary.append(f"    {e:7s} " + " ".join(f"{x:5.2f}"
                                                         for x in ratio))
            dofs = [s_.n_dofs / e_.n_dofs
                    for s_, e_ in zip(runs["serendipity"], runs["enhanced"],
                                      strict=True)]
            summary.append("    unknowns " + " ".join(f"{x:5.2f}"
                                                      for x in dofs))
    (OUT / "serendipity_summary.txt").write_text("\n".join(summary) + "\n")


def staged_solve(space: str, mesh, k: int, problem, condensed: bool):
    """Solve in three separately timed stages.

    Returns the solution vector, the elapsed and processor times of the
    stages (a), (b), (c), and the statistics of the solved matrix.
    """
    clocks = (time.perf_counter, time.process_time)
    t = [[c() for c in clocks]]
    if space == "enhanced":
        gdofs = GlobalDofs(mesh, k)
        systems = list(poisson_local_systems(mesh, k, problem.f, gdofs))
    else:
        gdofs = SerendipityDofs(mesh, k)
        systems = list(serendipity_local_systems(mesh, k, problem.f, gdofs))
    t.append([c() for c in clocks])
    ns = gdofs.n_vertex + (k - 1) * gdofs.n_face
    if condensed and ns < gdofs.n_dofs:
        cs = condense(systems, ns, gdofs.n_dofs)
        K, F = cs.K, cs.F  # noqa: N806
    else:
        cs = None
        K, F = assemble_global(systems, gdofs.n_dofs)  # noqa: N806
    t.append([c() for c in clocks])
    u, _, stats = solve_with_boundary_conditions(mesh, K, F, gdofs, problem)
    if cs is not None:
        u = cs.recover(u)
    t.append([c() for c in clocks])
    t = np.array(t)
    return u, t[1:] - t[:-1], stats


def counts() -> None:
    """Count unknowns and nonzeros on the finest meshes."""
    OUT.mkdir(exist_ok=True)
    problem = PoissonProblem(solution(3))
    lines = [header(), "", f"n = {N_FINE}; solved matrix = global matrix "
             "with the Dirichlet unknowns removed"]
    for family in FAMILIES:
        mesh = build(family, N_FINE)
        lines += ["", f"{family}: {mesh.n_region()} cells, "
                  f"{mesh.n_face()} edges, {mesh.n_vertex()} vertices"]
        for k in DEGREES:
            c = serendipity_counts(mesh, k)
            lines.append(f"  k={k}: eta_E in [{c['eta_min']}, "
                         f"{c['eta_max']}]")
            fewer = 100 * (1 - c["n_serendipity"] / c["n_enhanced"])
            local = c["local_serendipity"] / c["local_enhanced"]
            lines.append(f"    unknowns: enhanced {c['n_enhanced']}, "
                         f"serendipity {c['n_serendipity']} "
                         f"({fewer:.1f}% fewer), skeleton "
                         f"{c['n_skeleton']}")
            lines.append(f"    interior moments: enhanced "
                         f"{c['moments_enhanced']}, serendipity "
                         f"{c['moments_serendipity']}")
            lines.append(f"    sum of squared local sizes: enhanced "
                         f"{c['local_enhanced']}, serendipity "
                         f"{c['local_serendipity']} (ratio {local:.3f})")
            for space in SPACES:
                for condensed in (False, True):
                    _, _, st = staged_solve(space, mesh, k, problem,
                                            condensed)
                    tag = "condensed" if condensed else "full"
                    lines.append(f"    solved matrix {space:11s} {tag:9s}: "
                                 f"size {st['n_unknowns']}, nonzeros "
                                 f"{st['nnz']}")
            print(f"counts {family} k={k} done", flush=True)
    (OUT / "counts.txt").write_text("\n".join(lines) + "\n")


def timing() -> None:
    """Time the three stages on the finest meshes."""
    OUT.mkdir(exist_ok=True)
    problem = PoissonProblem(solution(3))
    threads = ", ".join(f"{v}={os.environ.get(v)}"
                        for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                  "MKL_NUM_THREADS"))
    lines = [header(), f"# processor: {processor()}; threads: {threads}",
             f"# n = {N_FINE}; one warm-up run, then {REPEATS} repetitions;"
             " median [min, max] in seconds",
             "# stages: (a) local matrices and loads, (b) assembly or "
             "condensation, (c) Dirichlet elimination, solve, recovery", ""]
    rows = []
    for family in FAMILIES:
        mesh = build(family, N_FINE)
        for k in DEGREES:
            for space in SPACES:
                ref = None
                for condensed in (False, True):
                    tag = "condensed" if condensed else "full"
                    staged_solve(space, mesh, k, problem, condensed)
                    reps = []
                    for rep in range(REPEATS):
                        u, dt, _ = staged_solve(space, mesh, k, problem,
                                                condensed)
                        reps.append(dt)
                        for s, name in enumerate("abc"):
                            rows.append([family, k, space, tag, rep, name,
                                         f"{dt[s, 0]:.6f}",
                                         f"{dt[s, 1]:.6f}"])
                    nv = mesh.n_vertex()
                    if ref is None:
                        ref = u[:nv]
                    diff = np.abs(u[:nv] - ref).max() / np.abs(ref).max()
                    reps = np.array(reps)            # (REPEATS, 3, 2)
                    parts = []
                    for s, name in enumerate("abc"):
                        el, cpu = reps[:, s, 0], reps[:, s, 1]
                        parts.append(
                            f"({name}) {np.median(el):.3f} [{el.min():.3f}, "
                            f"{el.max():.3f}] cpu {np.median(cpu):.3f}")
                    tot = reps[:, :, 0].sum(axis=1)
                    lines.append(f"{family} k={k} {space:11s} {tag:9s}: "
                                 + "  ".join(parts)
                                 + f"  total {np.median(tot):.3f}"
                                 + f"  (vertex values vs full system "
                                 f"{diff:.1e})")
                    print(lines[-1], flush=True)
        lines.append("")
    (OUT / "timing.txt").write_text("\n".join(lines) + "\n")
    with open(OUT / "timing.csv", "w", newline="") as fh:
        fh.write(header() + "\n")
        w = csv.writer(fh)
        w.writerow(["family", "k", "space", "system", "repetition",
                    "stage", "elapsed", "cpu"])
        w.writerows(rows)


def main(argv) -> int:
    """Entry point."""
    commands = {"convergence": convergence, "counts": counts,
                "timing": timing}
    if len(argv) != 2 or argv[1] not in commands:
        print(__doc__)
        return 1
    commands[argv[1]]()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
