"""Chapter 22, Section 22.9: figure and summary of the numerical results.

Reads the output of ``run_stokes.py`` and writes

- ``figs/stokes.pdf``: two panels.
  (a) Relative error |u - Pi u_h|_{1,h} / |u|_1 against the number of
  unknowns on the Voronoi meshes, k = 2, 3: divergence-free method
  (solid, small filled markers), its reduced form (dotted) and
  componentwise method (dashed, large open markers; the two methods
  have the same number of unknowns and nearly equal errors, so their
  markers are concentric).
  (b) Hydrostatic problem with p = sin(2 pi x) cos(2 pi y): velocity
  error |Pi u_h|_{1,h} against nu on the Voronoi mesh with 1024 cells,
  k = 2, 3, both methods; the thin line has slope -1. One legend for
  both panels, below them.
- ``output/summary.txt``: errors and rates (with respect to
  N^(-1/2), N the number of unknowns, from the unrounded values) of
  every convergence run; the ratio of the errors of the two methods;
  the hydrostatic errors and their ratios to the nu = 1 value; the
  polynomial hydrostatic errors.
"""

import csv
from pathlib import Path

import numpy as np
from _style import TEXTWIDTH_IN, plt

HERE = Path(__file__).parent
OUT = HERE / "output"
FIGS = HERE / "figs"
MARKERS = {2: "o", 3: "s"}
STYLE = {"divfree": "-", "reduced": ":", "componentwise": "--"}
LABEL = {"divfree": "div-free", "reduced": "div-free, reduced",
         "componentwise": "componentwise"}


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


def summary() -> str:
    """Return the text of output/summary.txt."""
    lines = ["Convergence (nu = 1; rates w.r.t. N^(-1/2))", ""]
    for family in ("voronoi", "quads"):
        for k in (2, 3):
            for m in ("divfree", "reduced", "componentwise"):
                d = load(f"conv_{family}_k{k}_{m}.csv")
                n = d["n_unknowns"]
                lines.append(f"{family} k={k} {m}")
                lines.append("  n            " + fmt(d["n"], "{:.0f}"))
                lines.append("  N            " + fmt(n, "{:.0f}"))
                for key in ("h1_rel", "l2_rel", "pressure_rel", "div"):
                    lines.append(f"  {key:<13}" + fmt(d[key], "{:.4e}"))
                    if key != "div":
                        lines.append("  rate         "
                                     + fmt(rates(d[key], n)))
            a = load(f"conv_{family}_k{k}_divfree.csv")
            b = load(f"conv_{family}_k{k}_componentwise.csv")
            r = load(f"conv_{family}_k{k}_reduced.csv")
            lines.append(f"{family} k={k} componentwise/divfree: h1 "
                         + fmt(b["h1_rel"] / a["h1_rel"], "{:.4f}")
                         + "; pressure "
                         + fmt(b["pressure_rel"] / a["pressure_rel"],
                               "{:.4f}"))
            lines.append(f"{family} k={k} unknowns reduced/full: "
                         + fmt(r["n_unknowns"] / a["n_unknowns"],
                               "{:.3f}")
                         + "; componentwise/divfree: "
                         + fmt(b["n_unknowns"] / a["n_unknowns"],
                               "{:.3f}"))
            lines.append(f"{family} k={k} reduced h1 - full h1 (rel): "
                         + fmt(np.abs(r["h1_rel"] - a["h1_rel"])
                               / a["h1_rel"], "{:.1e}"))
            lines.append("")
    lines += ["Hydrostatic, p = sin(2 pi x) cos(2 pi y): |Pi u_h|_1,h", ""]
    for k in (2, 3):
        for m in ("divfree", "componentwise"):
            d = load(f"hydro_sine_k{k}_{m}.csv")
            for nu in np.unique(d["nu"])[::-1]:
                s = d["nu"] == nu
                lines.append(f"k={k} {m} nu={nu:g}: n "
                             + fmt(d["n"][s], "{:.0f}") + "; err "
                             + fmt(d["h1_abs"][s], "{:.4e}")
                             + "; rate " + fmt(rates(d["h1_abs"][s],
                                                     d["n_unknowns"][s])))
            one = d["h1_abs"][d["nu"] == 1.0]
            for nu in (1e-2, 1e-4):
                lines.append(f"k={k} {m} err(nu={nu:g})/err(1): "
                             + fmt(d["h1_abs"][d["nu"] == nu] / one,
                                   "{:.6g}"))
            lines.append(f"k={k} {m} pressure_rel (nu = 1e-4): "
                         + fmt(d["pressure_rel"][d["nu"] == 1e-4],
                               "{:.4e}"))
        a = load(f"hydro_sine_k{k}_divfree.csv")
        b = load(f"hydro_sine_k{k}_componentwise.csv")
        lines.append(f"k={k} componentwise/divfree: "
                     + fmt(b["h1_abs"] / a["h1_abs"], "{:.4f}"))
        lines.append("")
    d = load("hydro_poly.csv")
    lines.append("Hydrostatic, p = x^(k-1) + y^(k-1) - 2/k, nu = 1e-4, "
                 "Voronoi n = 16")
    for i in range(len(d["k"])):
        lines.append(f"k={d['k'][i]:.0f} {d['variant'][i]}: "
                     f"|Pi u_h|_1 {d['h1_abs'][i]:.3e}, "
                     f"pressure_rel {d['pressure_rel'][i]:.3e}")
    return "\n".join(lines) + "\n"


def figure() -> None:
    """Write figs/stokes.pdf."""
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(TEXTWIDTH_IN, 0.56 * TEXTWIDTH_IN))
    for k in (2, 3):
        for m in ("divfree", "reduced", "componentwise"):
            d = load(f"conv_voronoi_k{k}_{m}.csv")
            ax1.loglog(d["n_unknowns"], d["h1_rel"], STYLE[m],
                       marker=MARKERS[k], lw=0.8, color="k",
                       ms=6 if m == "componentwise" else 3,
                       zorder=2 if m == "componentwise" else 3,
                       mfc="w" if m == "componentwise" else "k",
                       label=f"{LABEL[m]}, k={k}")
    ax1.set_xlabel("number of unknowns")
    ax1.set_ylabel(r"$|u-\Pi u_h|_{1,h}/|u|_1$")
    ax1.set_title("(a)", fontsize=8)
    for k in (2, 3):
        for m in ("divfree", "componentwise"):
            d = load(f"hydro_sine_k{k}_{m}.csv")
            s = d["n"] == 32
            ax2.loglog(d["nu"][s], d["h1_abs"][s], STYLE[m],
                       marker=MARKERS[k], lw=0.8, color="k",
                       ms=6 if m == "componentwise" else 3,
                       zorder=2 if m == "componentwise" else 3,
                       mfc="w" if m == "componentwise" else "k",
                       label=f"{LABEL[m]}, k={k}")
    nu = np.array([1e-4, 1.0])
    d = load("hydro_sine_k2_divfree.csv")
    y0 = d["h1_abs"][(d["n"] == 32) & (d["nu"] == 1.0)][0]
    ax2.loglog(nu, 3 * y0 / nu, color="0.5", lw=0.5)
    ax2.set_xlabel(r"$\nu$")
    ax2.set_ylabel(r"$|\Pi u_h|_{1,h}$")
    ax2.set_title("(b)", fontsize=8)
    handles, labels = ax1.get_legend_handles_labels()
    order = [0, 3, 1, 4, 2, 5]
    fig.legend([handles[i] for i in order], [labels[i] for i in order],
               loc="lower center", ncol=3, fontsize=6, frameon=False)
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    FIGS.mkdir(exist_ok=True)
    fig.savefig(FIGS / "stokes.pdf")


if __name__ == "__main__":
    (OUT / "summary.txt").write_text(summary())
    figure()
