"""Chapter 20, Section 20.9: figure and summary of the numerical results.

Reads the output of ``run_elasticity.py`` and writes

- ``figs/elasticity.pdf``: three panels.
  (a) Relative error |u - Pi u_h|_{1,h} / |u|_1 against the number of
  unknowns, lambda = mu = 1, split form, enhanced load; Voronoi meshes
  (solid) and perturbed quadrilaterals (dashed), k = 1, 2, 3.
  (b) Same error against lambda (mu = 1) on the Voronoi mesh with 256
  cells, k = 1, 2, standard form (dashed) and split form (solid); the
  split form with k = 1 on the triangulation with one diagonal per
  cell (dotted).
  (c) Cook's membrane: vertical displacement of the vertex (48, 60)
  against the number of unknowns, k = 1, 2, 3, standard (dashed) and
  split (solid); horizontal line: the reference value.
- ``output/summary.txt``: errors and rates (with respect to
  N_dofs^(-1/2), from the unrounded values) of every run, the ratios
  of the errors at lambda = 1e8 and lambda = 1 for the sweep, and the
  Cook displacements with their relative difference from the
  reference.
"""

import csv
from pathlib import Path

import numpy as np
from _style import TEXTWIDTH_IN, plt

HERE = Path(__file__).parent
OUT = HERE / "output"
FIGS = HERE / "figs"
MARKERS = {1: "o", 2: "s", 3: "^"}


def load(name: str) -> dict:
    """Return the columns of a CSV file (comment line skipped)."""
    with open(OUT / name) as fh:
        rows = list(csv.DictReader(ln for ln in fh if not ln.startswith("#")))
    out = {}
    for key in rows[0]:
        try:
            out[key] = np.array([float(r[key]) for r in rows])
        except ValueError:
            out[key] = np.array([r[key] for r in rows])
    return out


def rates(e, n) -> np.ndarray:
    """Rates between consecutive meshes with respect to n^(-1/2)."""
    return np.log(e[1:] / e[:-1]) / np.log(np.sqrt(n[:-1] / n[1:]))


def fmt(a, f="{:.2f}") -> str:
    """Format an array."""
    return " ".join(f.format(x) for x in a)


def cook_reference() -> float:
    """Return the reference tip displacement."""
    line = (OUT / "cook_reference.txt").read_text().splitlines()[-1]
    return float(line.split()[2])


def summary() -> str:
    """Return the text of output/summary.txt."""
    out = ["# convergence, lambda = mu = 1, split form: relative errors on "
           "the finest mesh; rates w.r.t. N^(-1/2)"]
    for family in ("voronoi", "quads"):
        for k in (1, 2, 3):
            loads = ("enhanced", "low") if k == 2 else ("enhanced",)
            for ld in loads:
                d = load(f"conv_{family}_k{k}_{ld}.csv")
                n = d["n_dofs"]
                out.append(f"{family} k={k} load={ld} N={int(n[-1])}")
                for e in ("h1_rel", "l2_rel", "stress_rel", "pressure_rel"):
                    out.append(f"  {e:13s} {d[e][-1]:.4e}  rates "
                               f"{fmt(rates(d[e], n))}")
    out.append("# lambda sweep (mu = 1), n = 16: h1_rel at lambda = 1, "
               "1e4, 1e8; ratio h1_rel(1e8) / h1_rel(1)")
    for family in ("voronoi", "quads", "triangles"):
        for k in (1, 2):
            for form in ("standard", "split"):
                d = load(f"locking_{family}_k{k}_{form}.csv")
                e = d["h1_rel"]
                out.append(f"{family:9s} k={k} {form:8s} "
                           f"{e[0]:.4e} {e[4]:.4e} {e[8]:.4e} "
                           f"ratio {e[8] / e[0]:.4f}")
    out.append("# refinement at lambda = 1e8, split form: h1_rel; rates")
    for family in ("voronoi", "triangles"):
        for k in (1, 2):
            d = load(f"locking_refine_{family}_k{k}.csv")
            out.append(f"{family:9s} k={k} N={fmt(d['n_dofs'], '{:.0f}')} "
                       f"h1_rel {fmt(d['h1_rel'], '{:.4e}')} rates "
                       f"{fmt(rates(d['h1_rel'], d['n_dofs']))} "
                       f"pressure_rel {fmt(d['pressure_rel'], '{:.4e}')}")
    ref = cook_reference()
    out.append(f"# Cook's membrane, reference {ref!r}; tip, relative "
               "difference from the reference")
    d = load("cook.csv")
    for i in range(len(d["k"])):
        tip = d["tip"][i]
        out.append(f"n={int(d['n'][i]):3d} k={int(d['k'][i])} "
                   f"{d['form'][i]:8s} N={int(d['n_dofs'][i]):6d} "
                   f"tip={tip:.6f} diff={(tip - ref) / ref:+.4e}")
    return "\n".join(out) + "\n"


def figure() -> None:
    """Write figs/elasticity.pdf."""
    fig, ax = plt.subplots(1, 3, figsize=(TEXTWIDTH_IN, 0.36 * TEXTWIDTH_IN),
                           constrained_layout=True)
    for family, ls in (("voronoi", "-"), ("quads", "--")):
        for k in (1, 2, 3):
            d = load(f"conv_{family}_k{k}_enhanced.csv")
            ax[0].loglog(d["n_dofs"], d["h1_rel"], ls, marker=MARKERS[k],
                         ms=3, lw=0.8, color=f"C{k - 1}",
                         label=f"$k={k}$" if family == "voronoi" else None)
    ax[0].set_xlabel("unknowns")
    ax[0].set_ylabel("relative $H^1$ error")
    ax[0].legend(frameon=False, fontsize=7)
    ax[0].set_title("(a)", fontsize=8)
    for k in (1, 2):
        for form, ls in (("standard", "--"), ("split", "-")):
            d = load(f"locking_voronoi_k{k}_{form}.csv")
            ax[1].loglog(d["lambda"], d["h1_rel"], ls, marker=MARKERS[k],
                         ms=3, lw=0.8, color=f"C{k - 1}",
                         label=f"$k={k}$" if form == "split" else None)
    d = load("locking_triangles_k1_split.csv")
    ax[1].loglog(d["lambda"], d["h1_rel"], ":", marker="x", ms=3, lw=0.8,
                 color="k", label="$k=1$, triangles")
    ax[1].set_xlabel(r"$\lambda/\mu$")
    ax[1].set_ylim(1e-4, 2.0)
    ax[1].legend(frameon=False, fontsize=6, loc="lower right",
                 bbox_to_anchor=(1.0, -0.02))
    ax[1].set_title("(b)", fontsize=8)
    d = load("cook.csv")
    for k in (1, 2, 3):
        for form, ls in (("standard", "--"), ("split", "-")):
            sel = (d["k"] == k) & (d["form"] == form)
            ax[2].semilogx(d["n_dofs"][sel], d["tip"][sel], ls,
                           marker=MARKERS[k], ms=3, lw=0.8, color=f"C{k - 1}",
                           label=f"$k={k}$" if form == "split" else None)
    ax[2].axhline(cook_reference(), color="0.5", lw=0.6)
    ax[2].set_xlabel("unknowns")
    ax[2].set_ylabel("tip displacement")
    ax[2].legend(frameon=False, fontsize=6, loc="lower right",
                 bbox_to_anchor=(1.0, 0.25))
    ax[2].set_title("(c)", fontsize=8)
    FIGS.mkdir(exist_ok=True)
    fig.savefig(FIGS / "elasticity.pdf")


if __name__ == "__main__":
    (OUT / "summary.txt").write_text(summary())
    figure()
    print((OUT / "summary.txt").read_text())
