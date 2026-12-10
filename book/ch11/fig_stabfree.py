"""Figure 11.3: inf-sup constants of the stabilization-free methods.

Reads ``output/stabfree.txt`` (written by ``run_stabfree.py``) and draws
two panels, for k = 1, 2:

(a) beta_E against N on the regular N-gons;
(b) beta_E against the length eps of the short edge on the unit square
    with a cut corner.

Solid lines: divergence-free enrichment at the degree l_rank chosen by
the rank test; dashed lines: macro-element space.  Black: k = 1; grey:
k = 2.

Run from book/ch11:  python fig_stabfree.py
"""

from pathlib import Path

from _style import TEXTWIDTH_IN, plt

HERE = Path(__file__).parent
DATA = HERE / "output" / "stabfree.txt"
FIG = HERE / "figs" / "stabfree.pdf"


def read():
    """Return {(family, case, k, space): beta} at l_rank and macro."""
    beta, rank = {}, {}
    for line in DATA.read_text().splitlines():
        f = line.split()
        if (len(f) < 4 or f[0] not in ("polygon", "hexagon", "cut")
                or f[2].endswith(":")):
            continue
        fam, case, k = f[0], f[1], int(f[2][2:])
        if f[3].startswith("l_count"):
            rank[fam, case, k] = int(f[4].split("=")[1])
        elif f[3] == "curl" and int(f[4][2:]) == rank[fam, case, k]:
            beta[fam, case, k, "curl"] = float(f[5])
        elif f[3] == "macro":
            beta[fam, case, k, "macro"] = float(f[4])
    return beta


def plot(beta):
    """Draw the two panels."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(TEXTWIDTH_IN,
                                                  0.5 * TEXTWIDTH_IN))
    ns = list(range(4, 13))
    eps = [1e-1, 1e-2, 1e-3, 1e-4]
    styles = {"curl": ("-", "o", "divergence-free, $\\ell_{\\mathrm{rank}}$"),
              "macro": ("--", "s", "macro-element")}
    colors = {1: "0.0", 2: "0.55"}
    for k in (1, 2):
        for space, (ls, mk, name) in styles.items():
            kw = dict(ls=ls, marker=mk, color=colors[k], ms=3.5, lw=0.8,
                      mfc="white" if space == "macro" else colors[k],
                      label=f"{name}, $k={k}$")
            ax1.plot(ns, [beta["polygon", f"N={n}", k, space]
                          for n in ns], **kw)
            ax2.plot(eps, [beta["cut", f"eps={e:.0e}", k, space]
                           for e in eps], **kw)
    ax1.set_xlabel("number of edges $N$")
    ax1.set_ylabel(r"$\beta_{\mathrm{E}}$")
    ax1.set_ylim(0.5, 1.05)
    ax1.set_xticks(ns)
    ax1.set_title("(a) regular polygons", fontsize=8)
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.invert_xaxis()
    ax2.set_xlabel(r"length $\varepsilon$ of the short edge")
    ax2.set_title("(b) square with a short edge", fontsize=8)
    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=6, frameon=False, ncol=2,
               loc="lower center")
    fig.tight_layout(rect=(0, 0.17, 1, 1))
    FIG.parent.mkdir(exist_ok=True)
    fig.savefig(FIG)
    print(f"wrote {FIG}")


if __name__ == "__main__":
    plot(read())
