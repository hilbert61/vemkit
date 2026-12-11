"""Chapter 19: figure of the error against the degree.

Reads ``output/degree.csv`` of ``run_curved.py`` and writes
``figs/curved.pdf``: two panels, (a) the relative error
|u - Pi^nabla u_h|_{1,h} / |u|_1 and (b) the relative error
||u - Pi^0 u_h||_0 / ||u||_0, against the degree k = 1, ..., 6, on the
disc mesh with n = 4 (49 cells), for the curved boundary (mapped traces,
exact disc; dark, filled markers) and the straight boundary (polygon,
datum transferred from the circle; light, open markers).
"""

import csv
from pathlib import Path

from _style import TEXTWIDTH_IN, plt

HERE = Path(__file__).parent
OUT = HERE / "output"
FIGS = HERE / "figs"
STYLE = {"curved": dict(color="0.1", marker="o", mfc="0.1",
                        label="curved boundary"),
         "straight": dict(color="0.55", marker="s", mfc="white",
                          label="straight boundary")}


def load() -> dict:
    """Return the errors by method, ordered by degree."""
    with open(OUT / "degree.csv") as fh:
        rows = list(csv.DictReader(ln for ln in fh if not ln.startswith("#")))
    out = {}
    for m in STYLE:
        rr = sorted((r for r in rows if r["method"] == m),
                    key=lambda r: int(r["k"]))
        out[m] = {key: [float(r[key]) for r in rr]
                  for key in ("k", "h1_rel", "l2_rel")}
    return out


def main() -> None:
    """Write the figure."""
    FIGS.mkdir(exist_ok=True)
    data = load()
    fig, axes = plt.subplots(1, 2, figsize=(TEXTWIDTH_IN,
                                            0.42 * TEXTWIDTH_IN))
    for ax, key, title in zip(axes, ("h1_rel", "l2_rel"),
                              ("(a) $H^1$ seminorm", "(b) $L^2$ norm"),
                              strict=True):
        for m, st in STYLE.items():
            ax.semilogy(data[m]["k"], data[m][key], "-", ms=4, lw=0.8, **st)
        ax.set_xlabel("degree $k$")
        ax.set_xticks(range(1, 7))
        ax.set_ylim(1e-9, 1)
        ax.grid(True, which="major", lw=0.3, color="0.85")
        ax.set_title(title, fontsize=8)
    axes[0].set_ylabel("relative error")
    axes[0].legend(fontsize=7, frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(FIGS / "curved.pdf")


if __name__ == "__main__":
    main()
