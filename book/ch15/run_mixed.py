"""Chapter 15: convergence runs of the mixed virtual element method.

Usage (from ``book/ch15``)::

    python run_mixed.py convergence

Method: ``vemkit.mixed`` (Sections 15.2-15.3), space V_k(E) with the
degrees of freedom (F1)-(F3), dofi stabilization scaled by |E| and the
mean eigenvalue of K^{-1}, discontinuous pressures of degree k,
pressure prescribed on the boundary, sparse direct solver.

Problem: unit square, p = sin(pi x) sin(pi y) (zero on the boundary),
u = -K grad p, f = div u, with two constant permeabilities:
``iso`` (K = I) and ``aniso`` (K = R diag(10, 1) R^T, R the rotation by
pi/6, approximately [[7.750, 3.897], [3.897, 3.250]]).

Meshes: the families of Section 5.7, ``voronoi`` (n^2 cells, seed 1,
20 Lloyd iterations) and ``quads`` (n x n quadrilaterals with the
interior vertices moved at random, MeshManager flag 102,
wx = wy = 0.5); n = 4, 8, 16, 32, 64; k = 0, 1.

Errors (``compute_mixed_errors``), absolute and relative:
``flux`` = ||u - Pi^0_k u_h|| (the discrete flux is known inside the
elements only through its projection), ``div`` = ||f - div u_h||,
``pressure`` = ||p - p_h||, ``pressure_proj`` = ||Pi^0_k p - p_h||.
Expected orders (thm:mix-flux, thm:mix-pressure,
rem:mix-superconvergence): k + 1, and k + 2 for ``pressure_proj``.

Sanity check: for each family, degree and permeability, a polynomial
pressure of degree k + 1 (``PolynomialPressure``, seed k) on the mesh
with n = 8; the method must reproduce the flux and the projected
pressure up to round-off.

Output:

- ``output/conv_<family>_k<k>_<K>.csv``, one row per mesh;
- ``output/mixed_summary.txt``: orders between consecutive meshes,
  computed from the unrounded relative errors, against h_max and
  against N^{-1/2} (N the number of cells); largest patch-test error;
  for each run and each measure, an informal verdict ("orders as
  expected" when every order on the last two meshes is within 0.2 of
  its expected value). On the Voronoi meshes the ratio h_max N^{1/2}
  varies irregularly from mesh to mesh (1.55 to 1.79), which shifts the
  orders against h_max.

Each output file starts with a comment line giving the software
versions and the date.
"""

import csv
import platform
import sys
import time
from pathlib import Path

import meshmanager
import numpy as np
import scipy
from meshmanager.generators import builtin_mesh, voronoi_mesh

import vemkit
from vemkit.mixed import (
    MixedErrorRecord,
    PolynomialPressure,
    SinePressure,
    compute_mixed_errors,
    solve_mixed,
)

OUT = Path(__file__).parent / "output"
SIZES = (4, 8, 16, 32, 64)
DEGREES = (0, 1)
FAMILIES = ("voronoi", "quads")


def anisotropic_tensor() -> np.ndarray:
    """Return R diag(10, 1) R^T, R the rotation by pi/6."""
    c, s = np.cos(np.pi / 6), np.sin(np.pi / 6)
    rot = np.array([[c, -s], [s, c]])
    return rot @ np.diag([10.0, 1.0]) @ rot.T


TENSORS = {"iso": np.eye(2), "aniso": anisotropic_tensor()}
ERRORS = ("flux_rel", "div_rel", "pressure_rel", "pressure_proj_rel")
TOLERANCE = 0.2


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


def expected(k: int) -> dict:
    """Return the expected orders of the relative errors."""
    return {"flux_rel": k + 1, "div_rel": k + 1, "pressure_rel": k + 1,
            "pressure_proj_rel": k + 2}


def orders(records, error: str, against: str = "h_max") -> np.ndarray:
    """Orders between consecutive meshes against h_max or N^{-1/2}."""
    e = np.array([getattr(r, error) for r in records])
    if against == "h_max":
        h = np.array([r.h_max for r in records])
    elif against == "cells":
        h = np.array([r.n_region for r in records], dtype=float) ** -0.5
    else:
        raise ValueError(against)
    return np.log(e[1:] / e[:-1]) / np.log(h[1:] / h[:-1])


def write_records(path, records, extra) -> None:
    """Write error records plus extra columns to a CSV file."""
    names = list(MixedErrorRecord.__dataclass_fields__)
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
            for tname, K in TENSORS.items():  # noqa: N806
                pb = PolynomialPressure(k + 1, K, seed=k)
                r = compute_mixed_errors(
                    solve_mixed(meshes[family][8], k, pb), pb)
                worst = max(r.flux_rel, r.div_rel, r.pressure_proj_rel)
                lines.append(f"patch {family} k={k} {tname}: largest "
                             f"relative error {worst:.2e}, residual "
                             f"{r.residual:.2e}")
    return lines


def convergence() -> None:
    """Convergence on Voronoi and perturbed quadrilateral meshes."""
    OUT.mkdir(exist_ok=True)
    meshes = {f: {n: build(f, n) for n in SIZES} for f in FAMILIES}
    summary = [header(), "", "Patch test (n = 8, p of degree k + 1)"]
    summary += patch_test(meshes)
    summary += ["", "Orders of the relative errors between consecutive "
                "meshes (n = 4 -> 8 -> 16 -> 32 -> 64), against h_max "
                "and against N^(-1/2), N the number of cells"]
    for family in FAMILIES:
        for k in DEGREES:
            for tname, K in TENSORS.items():  # noqa: N806
                pb = SinePressure(K)
                recs, extra = [], []
                for n in SIZES:
                    t0 = time.perf_counter()
                    sol = solve_mixed(meshes[family][n], k, pb)
                    sec = time.perf_counter() - t0
                    r = compute_mixed_errors(sol, pb)
                    recs.append((r, sec))
                    extra.append(dict(family=family, n=n, tensor=tname))
                    print(f"{family} k={k} {tname} n={n}: "
                          f"flux {r.flux_rel:.3e} p {r.pressure_rel:.3e} "
                          f"({sec:.2f} s)", flush=True)
                write_records(OUT / f"conv_{family}_k{k}_{tname}.csv",
                              recs, extra)
                rr = [r for r, _ in recs]
                summary.append("")
                summary.append(f"{family} k={k} {tname}: finest mesh "
                               f"{rr[-1].n_region} cells, h_max "
                               f"{rr[-1].h_max:.3e}")
                for against in ("h_max", "cells"):
                    label = "h_max" if against == "h_max" else "N^(-1/2)"
                    summary.append(f"  against {label}")
                    ok = True
                    for e in ERRORS:
                        o = orders(rr, e, against)
                        ok &= bool(np.all(np.abs(o[-2:] - expected(k)[e])
                                          <= TOLERANCE))
                        summary.append(
                            f"    {e:18s} finest {getattr(rr[-1], e):.3e}"
                            f"  orders " + " ".join(f"{x:5.2f}" for x in o)
                            + f"  (expected {expected(k)[e]})")
                    summary.append("    verdict: " + (
                        "orders as expected" if ok else
                        "some order differs by more than 0.2 on the last "
                        "two meshes"))
    (OUT / "mixed_summary.txt").write_text("\n".join(summary) + "\n")


def main(argv) -> int:
    """Entry point."""
    if len(argv) != 2 or argv[1] != "convergence":
        print(__doc__)
        return 1
    convergence()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
