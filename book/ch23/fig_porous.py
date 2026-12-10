"""Chapter 23, Section 23.7: figure and summary of the layered runs.

Reads ``output/layers_<family>.csv`` written by ``run_porous.py`` and
writes

- ``figs/porous.pdf``: four panels.
  (a) The layered Voronoi mesh with 16 cells per layer (seed 1, 20
  Lloyd iterations), cells shaded by layer (dark: permeability 10**p),
  interfaces as thick lines, hanging nodes (interface vertices that are
  straight angles of a cell) as dots.
  (b) Relative K-weighted energy error against the number of unknowns
  N on the layered Voronoi meshes, scaled stabilization, k = 1, 2, 3
  (markers), contrasts 10**p, p = 0, 2, 4, 6 (line styles); the four
  curves of each k nearly coincide.
  (c), (d) Largest relative energy error over the four layers on the
  finest mesh against the contrast 10**p, scaled (solid, filled
  markers) and unscaled (dashed, open markers) stabilization, k = 1, 2,
  3; (c) layered Voronoi, (d) perturbed layered quadrilaterals.
- ``output/summary.txt``: for every family, degree, contrast and
  scaling, the errors on the finest mesh, the rates (with respect to
  N^(-1/2), from the unrounded values) between the last two meshes,
  the ratio of the finest-mesh errors to those with p = 0, and the
  ratio unscaled/scaled.
"""

import csv
from pathlib import Path

import numpy as np
from _style import TEXTWIDTH_IN, plt
from matplotlib.collections import PolyCollection
from meshmanager.generators import layered_voronoi_mesh

HERE = Path(__file__).parent
OUT = HERE / "output"
FIGS = HERE / "figs"
FAMILIES = ("voronoi", "quads")
NAME = {"voronoi": "layered Voronoi", "quads": "perturbed layered quads"}
DEGREES = (1, 2, 3)
POWERS = (0, 2, 4, 6)
MARK = {1: "o", 2: "s", 3: "^"}
LS = {0: "-", 2: "--", 4: "-.", 6: ":"}
LAYERS = 4


def load(family: str) -> list[dict]:
    """Rows of a CSV file (comment line skipped), numbers converted."""
    with open(OUT / f"layers_{family}.csv") as fh:
        rows = list(csv.DictReader(ln for ln in fh if not ln.startswith("#")))
    out = []
    for r in rows:
        d = {}
        for key, v in r.items():
            try:
                d[key] = float(v)
            except ValueError:
                d[key] = v
        out.append(d)
    return out


def select(rows, k, p, sc):
    """Rows of one degree, contrast and scaling, by increasing N."""
    s = [r for r in rows if r["k"] == k and r["p"] == p
         and r["scaling"] == sc]
    return sorted(s, key=lambda r: r["ndofs"])


def layer_max(r) -> float:
    """Largest relative error over the layers."""
    return max(r[f"layer{j}_rel"] for j in range(LAYERS))


def rate(e1, e2, n1, n2) -> float:
    """Rate with respect to N^(-1/2) between two meshes."""
    return float(np.log(e2 / e1) / np.log(np.sqrt(n1 / n2)))


def summary(data) -> str:
    """Text of ``output/summary.txt``."""
    lines = ["Chapter 23, Section 23.7: layered Darcy problem, four layers,",
             "kappa = (1, 10^p, 1, 10^p); errors with Pi^nabla_k u_h;",
             "rates w.r.t. N^(-1/2) between the last two meshes.", ""]
    for fam in FAMILIES:
        rows = data[fam]
        lines.append(f"== {NAME[fam]}")
        for k in DEGREES:
            for sc in ("trace", "none"):
                base = select(rows, k, 0, sc)[-1]
                for p in POWERS:
                    s = select(rows, k, p, sc)
                    a, b = s[-2], s[-1]
                    lays = [b[f"layer{j}_rel"] for j in range(LAYERS)]
                    rw = rate(a["weighted_rel"], b["weighted_rel"],
                              a["ndofs"], b["ndofs"])
                    rm = rate(layer_max(a), layer_max(b), a["ndofs"],
                              b["ndofs"])
                    qw = b["weighted_rel"] / base["weighted_rel"]
                    qm = layer_max(b) / layer_max(base)
                    lines.append(
                        f"k={k} {sc:5s} p={p}: N={int(b['ndofs'])} "
                        f"weighted {b['weighted_rel']:.4e} "
                        f"(rate {rw:.2f}, /p0 {qw:.4f}); layers "
                        + " ".join(f"{v:.4e}" for v in lays)
                        + f" (max rate {rm:.2f}, /p0 {qm:.4f})")
            for p in POWERS:
                sc_, un = select(rows, k, p, "trace")[-1], \
                    select(rows, k, p, "none")[-1]
                lines.append(
                    f"k={k} p={p}: unscaled/scaled weighted "
                    f"{un['weighted_rel'] / sc_['weighted_rel']:.4f}, "
                    f"layer max {layer_max(un) / layer_max(sc_):.4f}")
        lines.append("")
    return "\n".join(lines) + "\n"


def mesh_panel(ax) -> None:
    """Panel (a): the layered Voronoi mesh with 16 cells per layer."""
    m = layered_voronoi_mesh(16, LAYERS, seed=1, lloyd=20)
    polys, shade = [], []
    for r in range(m.n_region()):
        polys.append(m.coords[m.get_regn_vrtx(r)])
        shade.append("0.72" if m.get_fR(r) % 2 else "0.94")
    ax.add_collection(PolyCollection(polys, facecolors=shade,
                                     edgecolors="0.3", linewidths=0.35))
    for y in (0.25, 0.5, 0.75):
        ax.plot([0, 1], [y, y], color="k", lw=1.1)
    hx, hy = [], []
    for r in range(m.n_region()):
        p = m.coords[m.get_regn_vrtx(r)]
        a, b = np.roll(p, 1, axis=0) - p, np.roll(p, -1, axis=0) - p
        cr = b[:, 0] * a[:, 1] - b[:, 1] * a[:, 0]
        for i in np.flatnonzero(np.abs(cr) < 1e-14):
            hx.append(p[i, 0])
            hy.append(p[i, 1])
    ax.plot(hx, hy, "o", ms=1.6, color="k")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for j in range(LAYERS):
        ax.text(1.03, (j + 0.5) / LAYERS,
                "$10^p$" if j % 2 else "$1$", va="center", fontsize=7)
    ax.set_title("(a) layered Voronoi mesh", fontsize=8)


def main() -> None:
    """Write the summary and the figure."""
    data = {fam: load(fam) for fam in FAMILIES}
    (OUT / "summary.txt").write_text(summary(data))
    FIGS.mkdir(exist_ok=True)
    fig, axs = plt.subplots(2, 2, figsize=(TEXTWIDTH_IN,
                                           0.86 * TEXTWIDTH_IN))
    mesh_panel(axs[0, 0])
    ax = axs[0, 1]
    rows = data["voronoi"]
    for k in DEGREES:
        for p in POWERS:
            s = select(rows, k, p, "trace")
            ax.loglog([r["ndofs"] for r in s],
                      [r["weighted_rel"] for r in s],
                      ls=LS[p], marker=MARK[k], ms=3.5, lw=0.8,
                      color="k", mfc="white" if p else "k")
    ax.set_xlabel("number of unknowns $N$")
    ax.set_ylabel(r"relative weighted error")
    ax.set_title("(b) scaled, $p = 0, 2, 4, 6$", fontsize=8)
    for ax, fam in ((axs[1, 0], "voronoi"), (axs[1, 1], "quads")):
        rows = data[fam]
        for k in DEGREES:
            for sc, ls, fill in (("trace", "-", "k"), ("none", "--", "white")):
                e = [layer_max(select(rows, k, p, sc)[-1]) for p in POWERS]
                ax.semilogy([10.0 ** p for p in POWERS], e, ls=ls,
                            marker=MARK[k], ms=3.5, lw=0.8, color="k",
                            mfc=fill)
        ax.set_xscale("log")
        ax.set_xlabel(r"contrast $10^p$")
        ax.set_ylabel("largest layer error")
        title = ("(c) layered Voronoi, finest" if fam == "voronoi"
                 else "(d) layered quads, finest")
        ax.set_title(title, fontsize=8)
    handles = [plt.Line2D([], [], color="k", marker=MARK[k], ls="none",
                          ms=3.5, label=f"$k = {k}$") for k in DEGREES]
    handles += [plt.Line2D([], [], color="k", ls="-", lw=0.8,
                           label="scaled"),
                plt.Line2D([], [], color="k", ls="--", lw=0.8,
                           label="unscaled (c, d)")]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False,
               fontsize=7)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(FIGS / "porous.pdf")


if __name__ == "__main__":
    main()
