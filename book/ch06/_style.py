"""Common settings of the Chapter 6 figures (svmono text width)."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

TEXTWIDTH_IN = 332.89723 / 72.27      # svmono text width in inches
plt.rcParams.update({"font.family": "serif", "font.size": 8,
                     "pdf.fonttype": 42, "axes.linewidth": 0.6})

# convex pentagon of Figures 1.6 and 3.2
PENTAGON = [(0.0, 0.0), (1.0, 0.0), (1.25, 0.72), (0.55, 1.15),
            (-0.15, 0.68)]

# pentagonal prism of Figures 6.1-6.2: the pentagon above, height 1
PRISM_HEIGHT = 1.0


def prism():
    """Return vertices (10, 3) and faces (lists of vertex indices).

    Vertices 0-4: bottom pentagon (z = 0); 5-9: top pentagon. Faces are
    listed with outward counterclockwise orientation: bottom, top, then
    the five lateral quadrilaterals.
    """
    import numpy as np
    p = np.array(PENTAGON)
    bottom = np.column_stack([p, np.zeros(5)])
    top = np.column_stack([p, np.full(5, PRISM_HEIGHT)])
    verts = np.vstack([bottom, top])
    faces = [[4, 3, 2, 1, 0], [5, 6, 7, 8, 9]]
    faces += [[i, (i + 1) % 5, 5 + (i + 1) % 5, 5 + i] for i in range(5)]
    return verts, faces
