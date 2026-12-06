"""Chapter 5, figure: the four mesh families of Section 5.7, level 1.

Output: book/ch05/figs/mesh-families.pdf.
"""

from pathlib import Path

from _style import TEXTWIDTH_IN, plt
from matplotlib.collections import LineCollection
from meshes import FAMILIES, build

OUT = Path(__file__).parent / "figs" / "mesh-families.pdf"


def draw(ax, mesh):
    """Draw the edges of a mesh."""
    segs = mesh.coords[mesh.face_vrtx_array]
    ax.add_collection(LineCollection(segs, colors="k", linewidths=0.4))
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.01, 1.01)
    ax.set_aspect("equal")
    ax.axis("off")


def main():
    """Draw the figure and write it to OUT."""
    fig, axes = plt.subplots(1, 4, figsize=(TEXTWIDTH_IN,
                                            0.30 * TEXTWIDTH_IN))
    for ax, fam, tag in zip(axes, FAMILIES, "abcd", strict=True):
        draw(ax, build(fam, 1))
        ax.set_title(f"({tag})", fontsize=8, pad=3)
    fig.subplots_adjust(wspace=0.08, left=0.01, right=0.99)
    OUT.parent.mkdir(exist_ok=True)
    fig.savefig(OUT, bbox_inches="tight", pad_inches=0.02)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
