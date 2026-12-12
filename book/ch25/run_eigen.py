"""Chapter 25: the two-dimensional Maxwell eigenproblem.

Usage (from ``book/ch25``)::

    python run_eigen.py convergence
    python run_eigen.py tau
    python run_eigen.py summary

Method: ``vemkit.edge2d`` (Section 16.2 and Sections 25.1, 25.3), edge
space of degree k with zero tangential trace, stiffness
``int rot E rot F`` (exact), mass of ``eq:em-form-tau`` with the
stabilization of Beirao da Veiga, Mascotto and Meng multiplied by tau;
eps = mu = 1.

Problem: unit square, ``rot rot E = lambda E``, ``E x n = 0``; exact
positive eigenvalues ``pi^2 (m^2 + n^2)`` (``eq:em-eigen-square``). The
twelve smallest, with multiplicity, are pi^2 times
1, 1, 2, 4, 4, 5, 5, 8, 9, 9, 10, 10.

Eigensolver: ``scipy.sparse.linalg.eigsh`` in shift-invert mode with
shift sigma = 5.5 pi^2 and ``N_REQ`` requested values. Every eigenvalue
in (0, 11 pi^2) is closer to sigma than the zero eigenvalue. Hence, if
at least one zero eigenvalue (below 1e-8 pi^2) is returned, all
positive eigenvalues below 11 pi^2 have been found; otherwise the
number of requested values is doubled; the Krylov subspace has
``4 N_REQ`` vectors. On the meshes with n = 4 and 8 a
dense generalized eigensolve (``scipy.linalg.eigh``) is compared with
the sparse one on the eigenvalues below 11 pi^2, gives the counts of
zero and positive eigenvalues (``eq:em-eigen-kernel``), and provides the
twelve reported eigenvalues (on the coarsest meshes some of them lie
above 11 pi^2, outside the certified window of the sparse solve). If
ARPACK does not converge on these meshes, the failure is recorded
(``n_requested = -1``) and the dense values are kept.

Meshes: ``voronoi`` (n^2 cells, seed 1, 20 Lloyd iterations) and
``quads`` (n x n quadrilaterals with the interior vertices moved at
random, MeshManager flag 102, wx = wy = 0.5), as in Chapters 15 and 17.

Runs:

- ``convergence``: n = 4, 8, 16, 32, 64, k = 1, 2, tau = 1; output
  ``output/conv_<family>_k<k>.csv``;
- ``tau``: n = 16, k = 1, 2, tau = 1e-3 ... 1e3; output
  ``output/tau_<family>_k<k>.csv``, with the number of discrete
  eigenvalues below 10.5 pi^2 (12 without spurious values) and a check
  that each of the twelve smallest positive eigenvalues does not
  increase with tau;
- ``summary``: ``output/eigen_summary.txt``, orders of the relative
  errors between consecutive meshes, computed from the unrounded
  values, against h_max and against N^{-1/2}, N = dim V^e_{h,0}.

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
import scipy.linalg as sl
import scipy.sparse.linalg as spla
from meshmanager.generators import builtin_mesh, voronoi_mesh

import vemkit
from vemkit.edge2d import assemble_edge2d, nodal_free_dofs
from vemkit.polynomials import n_poly

OUT = Path(__file__).parent / "output"
SIZES = (4, 8, 16, 32, 64)
DENSE_SIZES = (4, 8)
DEGREES = (1, 2)
FAMILIES = ("voronoi", "quads")
TAUS = (1e-3, 1e-2, 1e-1, 1.0, 1e1, 1e2, 1e3)
TAU_SIZE = 16
EXACT = np.pi ** 2 * np.array([1, 1, 2, 4, 4, 5, 5, 8, 9, 9, 10, 10],
                              dtype=float)
SIGMA = 5.5 * np.pi ** 2
ZERO = 1e-8 * np.pi ** 2
WINDOW = 10.5 * np.pi ** 2
N_REQ = 30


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


def sparse_eigenvalues(K, M):  # noqa: N803
    """Eigenvalues near SIGMA; returns (sorted values, number requested).

    The request is doubled until at least one zero eigenvalue is
    returned, which certifies that every eigenvalue in (0, 11 pi^2)
    has been found.
    """
    nreq = N_REQ
    while True:
        nreq = min(nreq, K.shape[0] - 2)
        ncv = min(K.shape[0] - 1, 4 * nreq)
        w = spla.eigsh(K, k=nreq, M=M, sigma=SIGMA, which="LM", ncv=ncv,
                       return_eigenvectors=False)
        w = np.sort(w)
        if (w < ZERO).any() or nreq >= K.shape[0] - 2:
            return w, nreq
        nreq *= 2


def solve(mesh, k: int, system=None, tau: float = 1.0, dense=False):
    """Return a dict with the eigenvalue data of one run."""
    t0 = time.time()
    if system is None:
        system = assemble_edge2d(mesh, k)
    K, M = system.matrices(tau)  # noqa: N806
    try:
        w, nreq = sparse_eigenvalues(K, M)
    except spla.ArpackNoConvergence:
        if not dense:
            raise
        w, nreq = np.zeros(0), -1
    pos = w[w > ZERO]
    out = {"n_free": system.n_free,
           "dim_nodal0": len(nodal_free_dofs(mesh, k)),
           "n_pos_expected": mesh.n_region() * n_poly(k - 1) - 1,
           "n_requested": nreq,
           "certified": bool((w < ZERO).any()),
           "n_below_window": int((pos < WINDOW).sum()),
           "lam": pos[:12]}
    if dense:
        wd = sl.eigh(K.toarray(), M.toarray(), eigvals_only=True)
        zero = np.abs(wd) < ZERO
        posd = wd[~zero]
        out["dense_zero"] = int(zero.sum())
        out["dense_pos"] = int(len(posd))
        out["dense_min"] = float(wd.min())
        common = pos[pos < 11 * np.pi ** 2]
        out["dense_diff"] = float(np.abs(posd[:len(common)] - common).max()
                                  / EXACT.min()) if len(common) else 0.0
        out["lam"] = posd[:12]
    if len(out["lam"]) < 12:
        raise RuntimeError("fewer than twelve positive eigenvalues found")
    out["seconds"] = time.time() - t0
    return out


def convergence() -> None:
    """Convergence runs, tau = 1."""
    OUT.mkdir(exist_ok=True)
    for family in FAMILIES:
        for k in DEGREES:
            rows = []
            for n in SIZES:
                mesh = build(family, n)
                d = solve(mesh, k, dense=n in DENSE_SIZES)
                rel = np.abs(d["lam"] - EXACT) / EXACT
                rows.append({
                    "n": n, "n_region": mesh.n_region(),
                    "h_max": repr(float(mesh.h_max())),
                    "n_free": d["n_free"], "dim_nodal0": d["dim_nodal0"],
                    "n_pos_expected": d["n_pos_expected"],
                    "n_requested": d["n_requested"],
                    "certified": d["certified"],
                    "n_below_window": d["n_below_window"],
                    "dense_zero": d.get("dense_zero", ""),
                    "dense_pos": d.get("dense_pos", ""),
                    "dense_min": repr(d["dense_min"]) if "dense_min" in d
                    else "",
                    "dense_diff": repr(d["dense_diff"]) if "dense_diff" in d
                    else "",
                    **{f"lam{i + 1}": repr(float(v))
                       for i, v in enumerate(d["lam"])},
                    **{f"rel{i + 1}": repr(float(v))
                       for i, v in enumerate(rel)},
                    "rel_max": repr(float(rel.max())),
                    "seconds": f"{d['seconds']:.1f}"})
                print(family, k, n, f"N={d['n_free']}",
                      f"max rel {rel.max():.3e}",
                      f"{d['seconds']:.1f} s", flush=True)
            write(OUT / f"conv_{family}_k{k}.csv", rows)


def tau_scan() -> None:
    """Scan of the stabilization factor on the meshes with n = 16."""
    OUT.mkdir(exist_ok=True)
    for family in FAMILIES:
        mesh = build(family, TAU_SIZE)
        for k in DEGREES:
            system = assemble_edge2d(mesh, k)
            rows, prev = [], None
            for tau in TAUS:
                d = solve(mesh, k, system=system, tau=tau)
                lam = d["lam"]
                mono = "" if prev is None else bool(
                    (lam <= prev * (1 + 1e-10)).all())
                prev = lam
                rel = (lam - EXACT) / EXACT
                rows.append({
                    "tau": repr(tau), "n": TAU_SIZE, "n_free": d["n_free"],
                    "n_requested": d["n_requested"],
                    "certified": d["certified"],
                    "n_below_window": d["n_below_window"],
                    "nonincreasing": mono,
                    **{f"lam{i + 1}": repr(float(v))
                       for i, v in enumerate(lam)},
                    **{f"signed_rel{i + 1}": repr(float(v))
                       for i, v in enumerate(rel)},
                    "seconds": f"{d['seconds']:.1f}"})
                print(family, k, tau, d["n_below_window"],
                      f"rel1 {rel[0]:+.3e} rel12 {rel[-1]:+.3e}",
                      flush=True)
            write(OUT / f"tau_{family}_k{k}.csv", rows)


def write(path, rows) -> None:
    """Write rows (dicts with the same keys) to a CSV file."""
    with open(path, "w", newline="") as fh:
        fh.write(header() + "\n")
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def read(path) -> list:
    """Read a CSV file written by ``write``."""
    with open(path) as fh:
        first = fh.readline().strip()
        return first, list(csv.DictReader(fh))


def orders(err, h) -> np.ndarray:
    """Orders between consecutive meshes."""
    return np.log(err[1:] / err[:-1]) / np.log(h[1:] / h[:-1])


def summary() -> None:
    """Orders and checks from the CSV files."""
    lines = []
    for family in FAMILIES:
        for k in DEGREES:
            head, rows = read(OUT / f"conv_{family}_k{k}.csv")
            lines.append(f"== convergence {family} k = {k}  ({head[2:]})")
            n = np.array([int(r["n"]) for r in rows])
            h = np.array([float(r["h_max"]) for r in rows])
            nf = np.array([int(r["n_free"]) for r in rows], dtype=float)
            rel = np.array([[float(r[f"rel{i}"]) for i in range(1, 13)]
                            for r in rows])
            rmax = rel.max(axis=1)
            for r in rows:
                checks = (f"certified={r['certified']}, below 10.5 pi^2: "
                          f"{r['n_below_window']}")
                if r["dense_zero"]:
                    checks += (f", dense zeros {r['dense_zero']} (dim "
                               f"V^n_h0 {r['dim_nodal0']}), dense "
                               f"positives {r['dense_pos']} (expected "
                               f"{r['n_pos_expected']}), dense-sparse "
                               f"{float(r['dense_diff']):.1e}")
                lines.append(f"  n = {r['n']:>2}: N = {r['n_free']:>6}, "
                             f"h_max = {float(r['h_max']):.4f}, max rel "
                             f"err = {float(r['rel_max']):.4e}; {checks}")
            for name, x in (("h_max", h), ("N^-1/2", nf ** -0.5)):
                o = orders(rmax, x)
                lines.append(f"  orders of max rel err vs {name}: "
                             + ", ".join(f"{v:.2f}" for v in o))
            for i in (0, 11):
                o = orders(rel[:, i], nf ** -0.5)
                lines.append(f"  orders of rel err of lambda_{i + 1} vs "
                             f"N^-1/2: " + ", ".join(f"{v:.2f}" for v in o))
            lines.append(f"  meshes n = {[int(v) for v in n]}")
    for family in FAMILIES:
        for k in DEGREES:
            head, rows = read(OUT / f"tau_{family}_k{k}.csv")
            lines.append(f"== tau scan {family} k = {k}, n = {TAU_SIZE} "
                         f"({head[2:]})")
            for r in rows:
                lines.append(
                    f"  tau = {float(r['tau']):8.0e}: below 10.5 pi^2: "
                    f"{r['n_below_window']:>3}, certified={r['certified']}, "
                    f"nonincreasing={r['nonincreasing']}, rel lambda_1 = "
                    f"{float(r['signed_rel1']):+.3e}, rel lambda_12 = "
                    f"{float(r['signed_rel12']):+.3e}")
    (OUT / "eigen_summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main(argv) -> int:
    """Entry point."""
    tasks = {"convergence": convergence, "tau": tau_scan,
             "summary": summary}
    if len(argv) != 2 or argv[1] not in tasks:
        print(__doc__)
        return 1
    tasks[argv[1]]()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
