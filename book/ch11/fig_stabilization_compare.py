"""Figure 11.2: computed constants of three stabilizations.

For the dofi, diagonal and boundary stabilizations of Section 7.2, the
best constants of

    c_* a(w, w) <= S(w, w) <= c^* a(w, w)   for w with Pi^nabla_k w = 0

are the extreme generalized eigenvalues of the pair (S, a) on the
kernel of Pi^nabla_k.  The exact energies come from the fine
reconstruction of ``virtual_fem.py`` (enhanced space), at two refinement
levels, with second-order Richardson extrapolation, as in
``fig_stability_constants.py``.

Panel (a): regular pentagon, k = 1, ..., 4.
Panel (b): regular hexagon stretched by a = 1, 2, 4, 8 along x, k = 2.

Run from book/ch11:  python fig_stabilization_compare.py
"""

from pathlib import Path

import numpy as np
import scipy.linalg as sl
from _style import TEXTWIDTH_IN, plt
from fig_stability_constants import LEVELS, regular
from matplotlib.ticker import NullFormatter
from meshmanager.build2d import build_mesh2d
from virtual_fem import energy_matrix

from vemkit.local2d import LocalElement
from vemkit.stabilization import stabilization_matrix

HERE = Path(__file__).parent
FIG = HERE / "figs" / "stabilization-compare.pdf"
OUT = HERE / "output" / "stabilization_compare.txt"
KINDS = ("dofi", "diagonal", "boundary")
DEGREES = (1, 2, 3, 4)
ASPECTS = (1, 2, 4, 8)
K_B = 2


def extreme(a: np.ndarray, s: np.ndarray) -> tuple[float, float]:
    """Smallest and largest S / a for the pair (a, s)."""
    mu = sl.eigh(a, s, eigvals_only=True)          # a = mu s
    return 1.0 / mu.max(), 1.0 / mu.min()


def constants(poly: np.ndarray, k: int) -> dict:
    """Extrapolated constants and relative changes, per stabilization."""
    mesh = build_mesh2d(poly, [list(range(len(poly)))])
    el = LocalElement(mesh, 0, k)
    z = sl.null_space(el.pi_nabla_star)
    stabs = {kind: z.T @ stabilization_matrix(el, kind) @ z
             for kind in KINDS}
    raw = {}
    for level in LEVELS:
        a, _ = energy_matrix(el, level, enhanced=True)
        a_z = z.T @ a @ z
        for kind, s_z in stabs.items():
            raw[kind, level] = np.array(extreme(a_z, s_z))
    res = {}
    for kind in KINDS:
        lo, hi = raw[kind, LEVELS[0]], raw[kind, LEVELS[1]]
        res[kind] = {"extrapolated": hi + (hi - lo) / 3.0,
                     "change": np.abs(hi - lo) / np.abs(hi)}
    return res


def run():
    """Compute the constants and write the output file."""
    table_a = {k: constants(regular(5), k) for k in DEGREES}
    table_b = {a: constants(regular(6, a), K_B) for a in ASPECTS}
    lines = [
        "Constants of three stabilizations, Section 11.3-11.4"
        " (Figure 11.2)",
        f"enhanced space, kernel of Pi^nabla_k; refinements {LEVELS[0]}"
        f" and {LEVELS[1]}; extrapolated = fine + (fine - coarse) / 3",
        "columns: c_*  c^*  c^*/c_*  (extrapolated), then relative"
        " change coarse -> fine of c_* and c^*",
        ""]
    for title, table, label in (
            ("(a) regular pentagon", table_a, "k"),
            (f"(b) stretched hexagon, k = {K_B} (aspect ratio a)",
             table_b, "a")):
        lines.append(title)
        for key, res in table.items():
            for kind in KINDS:
                lo, hi = res[kind]["extrapolated"]
                d_lo, d_hi = res[kind]["change"]
                lines.append(
                    f"  {label}={key:<2d} {kind:9s} {lo:9.4f} {hi:9.4f}"
                    f" {hi / lo:9.2f}   {d_lo:7.4f} {d_hi:7.4f}")
        lines.append("")
    OUT.write_text("\n".join(lines))
    return table_a, table_b


def plot(table_a, table_b):
    """Two-panel figure of c_* and c^* for the three stabilizations."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(TEXTWIDTH_IN,
                                                  0.56 * TEXTWIDTH_IN))
    markers = {"dofi": "o", "diagonal": "s", "boundary": "^"}
    for ax, table, xs in ((ax1, table_a, DEGREES),
                          (ax2, table_b, ASPECTS)):
        for kind in KINDS:
            lo = [table[x][kind]["extrapolated"][0] for x in xs]
            hi = [table[x][kind]["extrapolated"][1] for x in xs]
            ax.plot(xs, hi, "-" + markers[kind], color="0.2", ms=4,
                    lw=0.8, label=f"$c^*$, {kind}")
            ax.plot(xs, lo, "--" + markers[kind], color="0.2", ms=4,
                    lw=0.8, mfc="white", label=f"$c_*$, {kind}")
        ax.set_yscale("log")
        ax.legend(fontsize=6, frameon=False, ncol=2, loc="upper center",
                  bbox_to_anchor=(0.5, -0.32))
    ax1.set_xticks(DEGREES)
    ax1.set_xlabel("degree $k$")
    ax1.set_title("(a) regular pentagon", fontsize=8)
    ax2.set_xscale("log")
    ax2.set_xticks(ASPECTS)
    ax2.set_xticklabels([str(a) for a in ASPECTS])
    ax2.xaxis.set_minor_formatter(NullFormatter())
    ax2.set_xlabel("aspect ratio $a$")
    ax2.set_title(f"(b) stretched hexagon, $k={K_B}$", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG)


if __name__ == "__main__":
    plot(*run())
