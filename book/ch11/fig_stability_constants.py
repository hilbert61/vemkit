"""Figure 11.1: computed constants of the dofi stabilization.

For a polygon E and a degree k, the best constants of

    c_* a(w, w) <= S(w, w) <= c^* a(w, w)   for w with Pi^nabla_k w = 0,

where S is the Euclidean product of the degrees of freedom (dofi), are
the extreme values of S(w, w) / a(w, w) on the kernel of Pi^nabla_k.
The exact energy a(w, w) of the virtual functions is computed by the
fine reconstruction of ``virtual_fem.py`` at two refinement levels, and
the values are extrapolated (Richardson, second order).

Panel (a): regular pentagon, square and regular octagon, k = 1, ..., 4.
Panel (b): regular hexagon stretched by the factor a along x,
a = 1, 2, 4, 8, k = 1, 2, 3.

The plotted values are those of the enhanced space W_k(E).  The output
file also lists the original space V_k(E), the constants on the kernel
of Pi^0_k (two-projector lemma of Section 11.1), the raw values at both
levels and their relative change.

Run from book/ch11:  python fig_stability_constants.py
"""

from pathlib import Path

import numpy as np
import scipy.linalg as sl
from _style import TEXTWIDTH_IN, plt
from matplotlib.ticker import NullFormatter
from meshmanager.build2d import build_mesh2d
from virtual_fem import energy_matrix

from vemkit.local2d import LocalElement

HERE = Path(__file__).parent
FIG = HERE / "figs" / "stability-constants.pdf"
OUT = HERE / "output" / "stability_constants.txt"
LEVELS = (7, 8)                       # refinements of the fan triangulation
SHAPES = {"pentagon": 5, "square": 4, "octagon": 8}
DEGREES_A = (1, 2, 3, 4)
ASPECTS = (1, 2, 4, 8)
DEGREES_B = (1, 2, 3)


def regular(n: int, stretch: float = 1.0) -> np.ndarray:
    """Regular n-gon of circumradius 1, stretched along x."""
    t = 2 * np.pi * np.arange(n) / n
    if n == 4:
        t = t + np.pi / 4
    return np.column_stack([stretch * np.cos(t), np.sin(t)])


def extreme(a: np.ndarray, kernel: np.ndarray) -> tuple[float, float]:
    """Smallest and largest S / a on the span of ``kernel`` (orthonormal)."""
    mu = np.linalg.eigvalsh(kernel.T @ a @ kernel)
    return 1.0 / mu.max(), 1.0 / mu.min()


def constants(poly: np.ndarray, k: int) -> dict:
    """Raw and extrapolated constants for one polygon and degree."""
    mesh = build_mesh2d(poly, [list(range(len(poly)))])
    el = LocalElement(mesh, 0, k)
    kernels = {"nabla": sl.null_space(el.pi_nabla_star),
               "zero": sl.null_space(el.pi_zero_star)}
    raw = {}
    for space, enhanced in (("W", True), ("V", False)):
        for level in LEVELS:
            a, _ = energy_matrix(el, level, enhanced=enhanced)
            for proj, z in kernels.items():
                if space == "V" and proj == "zero":
                    continue              # Pi^0_k is not computable in V_k
                raw[space, proj, level] = extreme(a, z)
    res = {}
    for key in {(s, p) for s, p, _ in raw}:
        lo, hi = (np.array(raw[key + (lev,)]) for lev in LEVELS)
        ext = hi + (hi - lo) / 3.0
        change = np.abs(hi - lo) / np.abs(hi)
        res[key] = {"coarse": lo, "fine": hi, "extrapolated": ext,
                    "change": change}
    return res


def run():
    """Compute all the constants and write the output file."""
    table_a = {(s, k): constants(regular(n), k)
               for s, n in SHAPES.items() for k in DEGREES_A}
    table_b = {(a, k): constants(regular(6, a), k)
               for a in ASPECTS for k in DEGREES_B}
    lines = [
        "Constants of the dofi stabilization, Section 11.2 (Figure 11.1)",
        f"fan triangulation refined {LEVELS[0]} and {LEVELS[1]} times;"
        " extrapolated = fine + (fine - coarse) / 3",
        "columns: c_*  c^*  (extrapolated), then relative change"
        " coarse -> fine of c_* and c^*",
        "W = enhanced space, V = original space;"
        " nabla = kernel of Pi^nabla_k, zero = kernel of Pi^0_k",
        ""]
    for title, table in (("(a) regular polygons", table_a),
                         ("(b) stretched hexagon (aspect ratio a)",
                          table_b)):
        lines.append(title)
        for (name, k), res in table.items():
            for key in (("W", "nabla"), ("W", "zero"), ("V", "nabla")):
                r = res[key]
                lo, hi = r["extrapolated"]
                d_lo, d_hi = r["change"]
                lines.append(
                    f"  {str(name):9s} k={k} {key[0]} {key[1]:5s}"
                    f"  {lo:9.4f} {hi:9.4f}   {d_lo:7.4f} {d_hi:7.4f}")
        lines.append("")
    OUT.write_text("\n".join(lines))
    return table_a, table_b


def plot(table_a, table_b):
    """Two-panel figure of c_* and c^* (enhanced space)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(TEXTWIDTH_IN,
                                                  0.56 * TEXTWIDTH_IN))
    markers = {"pentagon": "o", "square": "s", "octagon": "^"}
    for name in SHAPES:
        lo = [table_a[name, k]["W", "nabla"]["extrapolated"][0]
              for k in DEGREES_A]
        hi = [table_a[name, k]["W", "nabla"]["extrapolated"][1]
              for k in DEGREES_A]
        ax1.semilogy(DEGREES_A, hi, "-" + markers[name], color="0.2",
                     ms=4, lw=0.8, label=f"$c^*$, {name}")
        ax1.semilogy(DEGREES_A, lo, "--" + markers[name], color="0.2",
                     ms=4, lw=0.8, mfc="white", label=f"$c_*$, {name}")
    ax1.set_xticks(DEGREES_A)
    ax1.set_xlabel("degree $k$")
    ax1.set_title("(a) regular polygons", fontsize=8)
    ax1.legend(fontsize=6, frameon=False, ncol=2, loc="upper center",
               bbox_to_anchor=(0.5, -0.32))
    markers_b = {1: "o", 2: "s", 3: "^"}
    for k in DEGREES_B:
        lo = [table_b[a, k]["W", "nabla"]["extrapolated"][0]
              for a in ASPECTS]
        hi = [table_b[a, k]["W", "nabla"]["extrapolated"][1]
              for a in ASPECTS]
        ax2.loglog(ASPECTS, hi, "-" + markers_b[k], color="0.2", ms=4,
                   lw=0.8, label=f"$c^*$, $k={k}$")
        ax2.loglog(ASPECTS, lo, "--" + markers_b[k], color="0.2", ms=4,
                   lw=0.8, mfc="white", label=f"$c_*$, $k={k}$")
    ax2.set_xticks(ASPECTS)
    ax2.set_xticklabels([str(a) for a in ASPECTS])
    ax2.xaxis.set_minor_formatter(NullFormatter())
    ax2.set_xlabel("aspect ratio $a$")
    ax2.set_title("(b) stretched hexagon", fontsize=8)
    ax2.legend(fontsize=6, frameon=False, ncol=2, loc="upper center",
               bbox_to_anchor=(0.5, -0.32))
    fig.tight_layout()
    fig.savefig(FIG)


if __name__ == "__main__":
    plot(*run())
