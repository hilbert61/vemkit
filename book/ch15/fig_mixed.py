"""Chapter 15, Section 15.9: figure and table of the numerical test.

Reads the output of ``run_mixed.py`` and writes

- ``figs/mixed.pdf``: two panels.
  (a) Discrete solution on the Voronoi mesh with n = 16 (256 cells,
  seed 1, 20 Lloyd iterations), k = 1, anisotropic K of ``run_mixed.py``,
  p = sin(pi x) sin(pi y): the cell value of p_h at the centroid as a
  colour map, and the projected flux Pi^0_1 u_h at the centroids as
  arrows (computed here, not read from a file).
  (b) Relative errors ||u - Pi^0_k u_h|| / ||u|| (solid, filled
  markers) and ||Pi^0_k p - p_h|| / ||p|| (dashed, open markers)
  against h_max, anisotropic K, k = 0 (circles) and k = 1 (squares),
  Voronoi meshes (dark) and perturbed quadrilaterals (light). One
  legend below the panels.
- ``output/mixed_table.txt``: for every run of ``run_mixed.py``, the
  number of unknowns N (flux and pressure) and the relative errors on
  the finest mesh, with the rates between the last two meshes with
  respect to h_max (r_h) and to N^(-1/2) (r_N), from the unrounded
  values; the projection error ||p - Pi^0_k p||, obtained from the
  L2-orthogonal split p - p_h = (p - Pi^0_k p) + (Pi^0_k p - p_h) on
  each element, with its rates r_N and the share of the second part on
  the finest mesh.
"""

import csv
from pathlib import Path

import numpy as np
from _style import TEXTWIDTH_IN, plt
from matplotlib.collections import PolyCollection
from matplotlib.ticker import NullFormatter
from meshmanager.generators import voronoi_mesh
from run_mixed import anisotropic_tensor

from vemkit.mixed import SinePressure, solve_mixed

HERE = Path(__file__).parent
OUT = HERE / "output"
FIGS = HERE / "figs"
FAMILIES = ("voronoi", "quads")
TENSORS = ("iso", "aniso")
DEGREES = (0, 1)
ERRORS = ("flux_rel", "div_rel", "pressure_rel", "pressure_proj_rel")
MARKERS = {0: "o", 1: "s"}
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
    """Rate between the last two meshes."""
    return float(np.log(e[-1] / e[-2]) / np.log(h[-1] / h[-2]))


def table() -> None:
    """Write ``output/mixed_table.txt``."""
    lines = ["Finest mesh (n = 64) and rates between the last two meshes "
             "(n = 32 -> 64).",
             "r_h: with respect to h_max; r_N: with respect to N^(-1/2), "
             "N = number of flux and pressure unknowns.", ""]
    head = f"{'family':8s} {'K':5s} {'k':>1s} {'N':>6s}"
    for e in ERRORS:
        head += f"  {e[:-4]:>13s} {'r_h':>5s} {'r_N':>5s}"
    lines.append(head)
    for family in FAMILIES:
        for k in DEGREES:
            for t in TENSORS:
                d = load(f"conv_{family}_k{k}_{t}.csv")
                n = d["n_flux"] + d["n_pressure"]
                row = f"{family:8s} {t:5s} {k:1d} {int(n[-1]):6d}"
                for e in ERRORS:
                    row += (f"  {d[e][-1]:13.3e} {rate(d[e], d['h_max']):5.2f}"
                            f" {rate(d[e], n ** -0.5):5.2f}")
                lines.append(row)
    lines += ["", "Pressure error split element by element into orthogonal "
              "parts: ||p - Pi p|| = (||p - p_h||^2 - ||Pi p - p_h||^2)^(1/2)"
              " (absolute errors); its rates r_N between consecutive meshes, "
              "and the share ||Pi p - p_h|| / ||p - p_h|| on the finest mesh.",
              ""]
    for family in FAMILIES:
        for k in DEGREES:
            for t in TENSORS:
                d = load(f"conv_{family}_k{k}_{t}.csv")
                n = d["n_flux"] + d["n_pressure"]
                proj = np.sqrt(d["pressure_abs"] ** 2
                               - d["pressure_proj_abs"] ** 2)
                r = np.log(proj[1:] / proj[:-1]) / np.log(
                    np.sqrt(n[:-1] / n[1:]))
                share = d["pressure_proj_abs"][-1] / d["pressure_abs"][-1]
                lines.append(f"{family:8s} {t:5s} {k:1d}  r_N "
                             + " ".join(f"{x:5.2f}" for x in r)
                             + f"  share {share:4.2f}")
    (OUT / "mixed_table.txt").write_text("\n".join(lines) + "\n")


def field_panel(ax, fig) -> None:
    """Panel (a): pressure colour map and flux arrows."""
    mesh = voronoi_mesh(16 * 16, seed=1, lloyd=20)
    sol = solve_mixed(mesh, 1, SinePressure(anisotropic_tensor()))
    polys, pval, cen, flux = [], [], [], []
    for r, el in enumerate(sol.elements):
        polys.append(el.vertices)
        pval.append(sol.local_pressure(r)[0])
        c = el.pi_star @ sol.local_flux(r)
        cen.append(el.center)
        flux.append([c[0], c[el.n_poly]])
    pc = PolyCollection(polys, array=np.array(pval), cmap="viridis",
                        edgecolors="0.35", linewidths=0.25)
    ax.add_collection(pc)
    cen, flux = np.array(cen), np.array(flux)
    ax.quiver(cen[:, 0], cen[:, 1], flux[:, 0], flux[:, 1], color="white",
              scale=140.0, width=0.004, headwidth=3.5)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.set_xticks([0, 0.5, 1])
    ax.set_yticks([0, 0.5, 1])
    cb = fig.colorbar(pc, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label(r"$p_h$")
    cb.ax.tick_params(labelsize=7)
    ax.set_title("(a)", fontsize=8)


def error_panel(ax) -> None:
    """Panel (b): relative errors against h_max."""
    for family in FAMILIES:
        for k in DEGREES:
            d = load(f"conv_{family}_k{k}_aniso.csv")
            col, mk = COLORS[family], MARKERS[k]
            ax.loglog(d["h_max"], d["flux_rel"], "-", color=col, marker=mk,
                      ms=3.5, lw=0.8,
                      label=f"flux, {NAMES[family]}, $k={k}$")
            ax.loglog(d["h_max"], d["pressure_proj_rel"], "--", color=col,
                      marker=mk, ms=4, mfc="white", lw=0.8,
                      label=f"projected pressure, {NAMES[family]}, $k={k}$")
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
        1, 2, figsize=(TEXTWIDTH_IN, 0.56 * TEXTWIDTH_IN),
        gridspec_kw={"width_ratios": [1.0, 1.05]})
    field_panel(ax1, fig)
    error_panel(ax2)
    handles, labels = ax2.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, fontsize=6.5,
               frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.25, 1, 1))
    fig.savefig(FIGS / "mixed.pdf")


if __name__ == "__main__":
    main()
