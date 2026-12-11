"""Chapter 18, Section 18.4: figure and table of the numerical test.

Reads the output of ``run_c1.py`` and writes

- ``figs/c1.pdf``: two panels.
  (a) Discrete deflection on the Voronoi mesh with n = 16 (256 cells,
  seed 1, 20 Lloyd iterations), r = 3, dofi stabilization,
  u = sin^2(pi x) sin^2(pi y): the Hessian projection Pi^D u_h of each
  cell, evaluated on a fan of triangles from the centroid, with the
  mesh edges (computed here, not read from a file); the colour map is
  rasterized at 400 dpi, the rest of the figure is vector.
  (b) Relative errors |u - Pi^D u_h|_{2,h} / |u|_2 (solid, filled
  markers) and ||u - Pi^D u_h||_0 / ||u||_0 (dashed, open markers)
  against h_max, dofi stabilization, r = 2 (circles), 3 (squares) and 4
  (triangles), Voronoi meshes (dark) and perturbed quadrilaterals
  (light). One legend below the panels.
- ``output/c1_table.txt``: for every series of ``run_c1.py``, the number
  of global unknowns N and the four relative errors on the finest mesh,
  with the rates between the last two meshes with respect to h_max
  (r_h) and to N^(-1/2) (r_N), from the unrounded values.
"""

import csv
from pathlib import Path

import numpy as np
from _style import TEXTWIDTH_IN, plt
from matplotlib.ticker import NullFormatter
from matplotlib.tri import Triangulation
from meshmanager.generators import voronoi_mesh

from vemkit.c1 import PlateProblem, SineSquared, solve_plate

HERE = Path(__file__).parent
OUT = HERE / "output"
FIGS = HERE / "figs"
FAMILIES = ("voronoi", "quads")
DEGREES = (2, 3, 4)
STABS = ("dofi", "diagonal")
ERRORS = ("h2_rel", "h1_rel", "l2_rel", "vertex_rel")
MARKERS = {2: "o", 3: "s", 4: "^"}
COLORS = {"voronoi": "0.1", "quads": "0.6"}
NAMES = {"voronoi": "Voronoi", "quads": "perturbed quads"}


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


def rate(e, h) -> float:
    """Return the rate between the last two meshes."""
    return float(np.log(e[-1] / e[-2]) / np.log(h[-1] / h[-2]))


def table() -> None:
    """Write ``output/c1_table.txt``."""
    lines = ["Finest mesh (n = 64) and rates between the last two meshes "
             "(n = 32 -> 64).",
             "r_h: with respect to h_max; r_N: with respect to N^(-1/2), "
             "N = number of global unknowns.", ""]
    head = f"{'family':8s} {'r':>1s} {'stab':8s} {'N':>6s}"
    for e in ERRORS:
        head += f"  {e[:-4]:>10s} {'r_h':>5s} {'r_N':>5s}"
    lines.append(head)
    for family in FAMILIES:
        for r in DEGREES:
            for s in STABS:
                d = load(f"conv_{family}_r{r}_{s}.csv")
                n = d["n_dofs"]
                row = f"{family:8s} {r:1d} {s:8s} {int(n[-1]):6d}"
                for e in ERRORS:
                    row += (f"  {d[e][-1]:10.3e} {rate(d[e], d['h_max']):5.2f}"
                            f" {rate(d[e], n ** -0.5):5.2f}")
                lines.append(row)
    (OUT / "c1_table.txt").write_text("\n".join(lines) + "\n")


def deflection_panel(ax, fig) -> None:
    """Panel (a): Pi^D u_h on a fan of each cell."""
    mesh = voronoi_mesh(16 * 16, seed=1, lloyd=20)
    sol = solve_plate(mesh, 3, PlateProblem(SineSquared()))
    pts, vals, tris = [], [], []
    m = 4
    for reg in range(mesh.n_region()):
        el = sol.element(reg)
        c = el.pi_star @ sol.local_dofs(reg)
        cen = mesh.coords_R(reg)
        v = el.coords
        nv = len(v)
        for i in range(nv):
            a, b = v[i], v[(i + 1) % nv]
            base = len(pts)
            loc = {}
            for p in range(m + 1):
                for q in range(m + 1 - p):
                    loc[(p, q)] = len(pts)
                    pts.append(cen + (p * (a - cen) + q * (b - cen)) / m)
            for p in range(m):
                for q in range(m - p):
                    tris.append([loc[(p, q)], loc[(p + 1, q)],
                                 loc[(p, q + 1)]])
                    if p + q < m - 1:
                        tris.append([loc[(p + 1, q)], loc[(p + 1, q + 1)],
                                     loc[(p, q + 1)]])
            seg = np.array(pts[base:])
            vals.extend(el.basis.values(seg) @ c)
    pts = np.array(pts)
    tri = Triangulation(pts[:, 0], pts[:, 1], np.array(tris))
    tc = ax.tripcolor(tri, np.array(vals), shading="gouraud",
                      cmap="viridis", rasterized=True)
    for reg in range(mesh.n_region()):
        v = mesh.coords[mesh.get_regn_vrtx(reg)]
        v = np.vstack((v, v[:1]))
        ax.plot(v[:, 0], v[:, 1], color="0.35", lw=0.25)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.set_xticks([0, 0.5, 1])
    ax.set_yticks([0, 0.5, 1])
    cb = fig.colorbar(tc, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label(r"$\Pi^{\mathrm{D}}_{3}u_h$")
    cb.ax.tick_params(labelsize=7)
    ax.set_title("(a)", fontsize=8)


def error_panel(ax) -> None:
    """Panel (b): relative errors against h_max (dofi)."""
    for family in FAMILIES:
        for r in DEGREES:
            d = load(f"conv_{family}_r{r}_dofi.csv")
            col, mk = COLORS[family], MARKERS[r]
            ax.loglog(d["h_max"], d["h2_rel"], "-", color=col, marker=mk,
                      ms=3.5, lw=0.8,
                      label=f"$H^2$, {NAMES[family]}, $r={r}$")
            ax.loglog(d["h_max"], d["l2_rel"], "--", color=col, marker=mk,
                      ms=4, mfc="white", lw=0.8,
                      label=f"$L^2$, {NAMES[family]}, $r={r}$")
    ax.set_xticks([0.03, 0.1, 0.3])
    ax.set_xticklabels(["0.03", "0.1", "0.3"])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel(r"$h_{\max}$")
    ax.set_ylabel("relative error")
    ax.grid(True, which="major", lw=0.3, color="0.85")
    ax.set_title("(b)", fontsize=8)


def main() -> None:
    """Write the figure and the table."""
    FIGS.mkdir(exist_ok=True)
    table()
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(TEXTWIDTH_IN, 0.60 * TEXTWIDTH_IN),
        gridspec_kw={"width_ratios": [1.0, 1.05]})
    deflection_panel(ax1, fig)
    error_panel(ax2)
    handles, labels = ax2.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=6,
               frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.25, 1, 1))
    fig.savefig(FIGS / "c1.pdf", dpi=400)


if __name__ == "__main__":
    main()
