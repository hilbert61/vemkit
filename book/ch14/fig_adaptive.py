"""Chapter 14, Section 14.6: figure and summary of the adaptive runs.

Reads the output of ``run_adaptive.py`` and writes

- ``figs/adaptive.pdf``: four panels.
  (a) k = 1, (b) k = 2: error |u - Pi^nabla_k u_h|_{1,h} (solid) and
  estimator eta (dashed) against the number of unknowns, adaptive
  (circles) and uniform (squares) refinement, with the reference
  slopes N^(-k/2) and N^(-1/3).
  (c) The adaptive mesh of k = 1 with about 2000 unknowns.
  (d) Zoom of the same mesh on the square of side 1/16 centred at
  the reentrant corner.
- ``output/summary.txt``: for each strategy and degree, the number of
  solves, the last numbers of elements and unknowns, the last error and
  estimator, the rates with respect to N^(-1/2) (least squares over the
  last four solves for the adaptive runs, last two solves for the
  uniform runs), the range of the effectivity index, the share of the
  three parts of the estimator at the last solve and the longest run of
  collinear vertices. All numbers are computed from the unrounded values
  of the output files.
"""

import csv
from pathlib import Path

import numpy as np
from _style import TEXTWIDTH_IN, plt
from matplotlib.collections import PolyCollection

HERE = Path(__file__).parent
OUT = HERE / "output"
FIGS = HERE / "figs"
DEGREES = (1, 2)
STRATEGIES = ("adaptive", "uniform")
MARKERS = {"adaptive": "o", "uniform": "s"}
ZOOM = 1.0 / 32.0


def load(strategy: str, k: int) -> dict:
    """Return the columns of a run CSV file as float arrays."""
    with open(OUT / f"{strategy}_k{k}.csv") as fh:
        rows = list(csv.DictReader(ln for ln in fh if not ln.startswith("#")))
    return {key: np.array([float(r[key]) for r in rows]) for key in rows[0]}


def load_mesh() -> tuple:
    """Return the vertices and polygons of the adaptive mesh."""
    lines = [ln for ln in (OUT / "mesh_adaptive_k1.txt").read_text()
             .splitlines() if not ln.startswith("#")]
    nv = int(lines[0].split()[1])
    xy = np.array([[float(t) for t in ln.split()] for ln in lines[1:nv + 1]])
    polys = [[int(t) for t in ln.split()] for ln in lines[nv + 2:]]
    return xy, polys


def rate(e, n, last: int) -> float:
    """Least-squares rate over the last solves, w.r.t. n^(-1/2)."""
    x, y = np.log(n[-last:]), np.log(e[-last:])
    return -2.0 * np.polyfit(x, y, 1)[0]


def summary() -> str:
    """Return the text of output/summary.txt."""
    out = ["# rates with respect to N^(-1/2): least squares over the last "
           "4 solves (adaptive), last 2 solves (uniform)",
           "# strategy k solves n_region n_dofs error eta rate_error "
           "rate_eta eff_min eff_max share_r share_j share_s max_hanging"]
    for k in DEGREES:
        for s in STRATEGIES:
            d = load(s, k)
            last = 4 if s == "adaptive" else 2
            e, eta, n = d["h1_abs"], d["eta"], d["n_dofs"]
            parts = np.array([d["eta_r"][-1], d["eta_j"][-1],
                              d["eta_s"][-1]]) ** 2 / eta[-1] ** 2
            out.append(
                f"{s} {k} {len(n)} {int(d['n_region'][-1])} {int(n[-1])} "
                f"{e[-1]:.4e} {eta[-1]:.4e} {rate(e, n, last):.3f} "
                f"{rate(eta, n, last):.3f} {d['effectivity'].min():.3f} "
                f"{d['effectivity'].max():.3f} {parts[0]:.3f} "
                f"{parts[1]:.3f} {parts[2]:.3f} "
                f"{int(d['max_hanging'].max())}")
    for k in DEGREES:
        a, u = load("adaptive", k), load("uniform", k)
        ratio = u["h1_abs"][-1] / np.interp(
            np.log(u["n_dofs"][-1]), np.log(a["n_dofs"]), a["h1_abs"])
        out.append(f"# k = {k}: uniform error / adaptive error at "
                   f"{int(u['n_dofs'][-1])} unknowns (adaptive "
                   f"interpolated in log N): {ratio:.2f}")
    return "\n".join(out) + "\n"


def slope(ax, n0, e0, p, label) -> None:
    """Draw a reference line e0 (n / n0)^(-p) over one decade."""
    n = np.array([n0, 10.0 * n0])
    ax.plot(n, e0 * (n / n0) ** (-p), color="0.4", lw=0.6)
    ax.text(n[1] * 1.08, e0 * 10.0 ** (-p), label, fontsize=7,
            va="center")


def convergence(ax, k: int, tag: str) -> None:
    """Panel with error and estimator against the number of unknowns."""
    for s in STRATEGIES:
        d = load(s, k)
        ax.loglog(d["n_dofs"], d["h1_abs"], "-", marker=MARKERS[s], ms=3,
                  lw=0.8, color="k", mfc="white",
                  label=f"error, {s}")
        ax.loglog(d["n_dofs"], d["eta"], "--", marker=MARKERS[s], ms=3,
                  lw=0.8, color="C0", mfc="white",
                  label=f"estimator, {s}")
    a = load("adaptive", k)
    slope(ax, 300.0, 0.4 * a["h1_abs"][-1] * (a["n_dofs"][-1] / 300.0)
          ** (k / 2.0), k / 2.0, r"$N^{-1/2}$" if k == 1 else r"$N^{-1}$")
    u = load("uniform", k)
    slope(ax, 300.0, 2.5 * u["h1_abs"][-1] * (u["n_dofs"][-1] / 300.0)
          ** (1.0 / 3.0), 1.0 / 3.0, r"$N^{-1/3}$")
    ax.set_xlabel("number of unknowns $N$")
    ax.set_title(f"({tag}) $k={k}$", fontsize=8)
    ax.grid(True, which="major", lw=0.3, color="0.85")


def mesh_panel(ax, xy, polys, box, tag: str) -> None:
    """Panel with the adaptive mesh clipped to a square box."""
    pc = PolyCollection([xy[p] for p in polys], facecolors="none",
                        edgecolors="k", linewidths=0.25)
    ax.add_collection(pc)
    ax.set_xlim(-box, box)
    ax.set_ylim(-box, box)
    ax.set_aspect("equal")
    ax.set_xticks([-box, 0.0, box])
    ax.set_yticks([-box, 0.0, box])
    if box < 1.0:
        lab = [rf"$-{box:g}$", "0", rf"${box:g}$"]
        ax.set_xticklabels(lab)
        ax.set_yticklabels(lab)
    ax.tick_params(labelsize=7)
    ax.set_title(f"({tag})", fontsize=8)


def figure() -> None:
    """Write figs/adaptive.pdf."""
    FIGS.mkdir(exist_ok=True)
    fig, axs = plt.subplots(2, 2, figsize=(TEXTWIDTH_IN,
                                           0.95 * TEXTWIDTH_IN))
    convergence(axs[0, 0], 1, "a")
    convergence(axs[0, 1], 2, "b")
    axs[0, 0].set_ylabel("error and estimator")
    h, lab = axs[0, 0].get_legend_handles_labels()
    xy, polys = load_mesh()
    mesh_panel(axs[1, 0], xy, polys, 1.0, "c")
    mesh_panel(axs[1, 1], xy, polys, ZOOM, "d")
    fig.legend(h, lab, loc="upper center", ncol=2, fontsize=7,
               frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(FIGS / "adaptive.pdf")


def main() -> None:
    """Write the summary and the figure."""
    text = summary()
    (OUT / "summary.txt").write_text(text)
    print(text, end="")
    figure()


if __name__ == "__main__":
    main()
